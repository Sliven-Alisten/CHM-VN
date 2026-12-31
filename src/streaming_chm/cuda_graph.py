"""CUDA-graph accelerated single-frame training step for CHM-VN.

One captured callable performs the complete per-frame training computation
(SENSE adjoint, all unrolled cascades with CHM/decoder/CG, shared-encoder
history feature computation, loss and backward) for a fixed input shape and
CHM selection mode.  Replaying the captured graph removes the Python/kernel
launch bottleneck that otherwise leaves an RTX-class GPU heavily underutilised
at batch size 1.
"""

from __future__ import annotations

import gc

import torch
import torch.nn as nn

from .cg import complex_cg, relative_residual
from .fft_sense import sense_adjoint
from .losses import streaming_chm_loss
from .model import CG_LAMBDA, _no_autocast

_CHM_STAT_KEYS = (
    'similarity_mean', 'best_similarity_mean', 'best_similarity_p10',
    'best_similarity_p50', 'best_similarity_p90', 'selected_count_mean',
    'zero_match_ratio', 'match_confidence_mean', 'attention_entropy',
    'history_injection_ratio',
)
_CASCADE_STAT_KEYS = _CHM_STAT_KEYS + ('gate_mean', 'gate_std')
_LOSS_KEYS = (
    'l1_loss', 'ssim_loss', 'dc_loss', 'gradient_loss',
    'weighted_l1_loss', 'weighted_ssim_loss', 'weighted_dc_loss',
    'weighted_gradient_loss', 'total_loss',
)


class FrameGraphModule(nn.Module):
    """Stateless per-frame CHM-VN step + loss, captured as one CUDA graph.

    ``forward`` returns detached per-frame tensors except for ``scaled_loss``
    (first output, differentiable).  History FIFO buffers are updated by
    ``update_history`` after the backward pass has been enqueued, so the
    captured backward graph always reads the history features of its own frame.
    """

    def __init__(
            self,
            model,
            height: int,
            width: int,
            selection_mode: str,
            similarity_type: str,
            l1_weight: float,
            ssim_weight: float,
            lambda_dc: float,
            lambda_grad: float,
            device: torch.device,
            collect_diagnostics: bool = True,
    ):
        super().__init__()
        self.model = model
        self.height = int(height)
        self.width = int(width)
        self.selection_mode = str(selection_mode)
        self.similarity_type = str(similarity_type)
        self.l1_weight = float(l1_weight)
        self.ssim_weight = float(ssim_weight)
        self.lambda_dc = float(lambda_dc)
        self.lambda_grad = float(lambda_grad)
        self.device = device
        self.collect_diagnostics = bool(collect_diagnostics)
        self.history_enabled = bool(model.history_enabled)
        self.cap = int(model.history_length) if self.history_enabled else 0
        pools = int(model.num_pool_layers)
        hb, wb = self.height, self.width
        for _ in range(pools):
            hb = hb // 2
            wb = wb // 2
        self.hb, self.wb = hb, wb
        channels = int(model.bottleneck_channels)
        if self.cap > 0:
            history_shape = ((self.cap, 1, 1, self.height, self.width) if model.history_is_image
                             else (self.cap, 1, channels, hb, wb))
            self.register_buffer(
                'hist_feats',
                torch.zeros(history_shape, dtype=torch.complex64 if model.history_is_image else torch.float32,
                            device=device),
                persistent=False,
            )
            self.register_buffer(
                'hist_valid',
                torch.zeros((self.cap, 1), dtype=torch.bool, device=device),
                persistent=False,
            )
        else:
            self.hist_feats = None
            self.hist_valid = None
        self.use_fast_sense = (self.height % 2 == 0) and (self.width % 2 == 0)
        if self.use_fast_sense:
            self.phase, self.sign = model._get_sense_phase_plan(
                self.height, self.width, device,
            )
        else:
            self.phase = None
            self.sign = 0.0
        if self.history_enabled and model._chm_map:
            self.active_chms = [(k, model._chm_map[k]) for k in sorted(model._chm_map.keys())]
        else:
            self.active_chms = []
        self.num_active = len(self.active_chms)

    @torch.no_grad()
    def reset_history(self) -> None:
        if self.cap > 0:
            self.hist_feats.zero_()
            self.hist_valid.zero_()

    @torch.no_grad()
    def update_history(self, final_feat: torch.Tensor) -> None:
        if self.cap <= 0:
            return
        for i in range(self.cap - 1):
            self.hist_feats[i].copy_(self.hist_feats[i + 1])
            self.hist_valid[i].copy_(self.hist_valid[i + 1])
        self.hist_feats[self.cap - 1].copy_(final_feat)
        self.hist_valid[self.cap - 1].fill_(True)

    def forward(self, y_t, mask_t, sens_t, target_t, threshold_t, blend_t, loss_scale_t):
        model = self.model
        batch = int(y_t.shape[0])
        mask_f = mask_t.to(dtype=y_t.real.dtype)
        if self.use_fast_sense:
            phase, sign = self.phase, self.sign
            sens_p = phase * sens_t
            sens_conj_n = phase * sens_t.conj()
            sens_conj_adj = sens_conj_n * sign
            mask_phase = mask_f * phase
            ahy = (torch.fft.ifft2(y_t * mask_phase, norm=model.fft_norm) * sens_conj_adj).sum(dim=-3)

            def normal_op(v: torch.Tensor) -> torch.Tensor:
                coil_images = sens_p * v.unsqueeze(-3)
                kspace = torch.fft.fft2(coil_images, norm=model.fft_norm) * mask_f
                coil_back = torch.fft.ifft2(kspace, norm=model.fft_norm)
                return (coil_back * sens_conj_n).sum(dim=-3) + CG_LAMBDA * v
        else:
            ahy = sense_adjoint(y_t, sens_t, mask_f, norm=model.fft_norm)
            sens_conj = sens_t.conj()

            def normal_op(v: torch.Tensor) -> torch.Tensor:
                coil_images = sens_t * v.unsqueeze(-3)
                kspace = torch.fft.fft2(coil_images, norm=model.fft_norm) * mask_f
                coil_back = torch.fft.ifft2(kspace, norm=model.fft_norm)
                return (coil_back * sens_conj).sum(dim=-3) + CG_LAMBDA * v

        scale = (
            ahy.abs().square().mean(dim=(-2, -1), keepdim=True)
            .sqrt().clamp_min(1e-6).detach().unsqueeze(1).to(torch.float32)
        )
        if self.cap > 0:
            slots = (
                [self.hist_feats[i] for i in range(self.cap)],
                [self.hist_valid[i] for i in range(self.cap)],
            )
        else:
            slots = None
        chm_kwargs = {
            'selection_mode': self.selection_mode,
            'similarity_type': self.similarity_type,
            'similarity_threshold': threshold_t if self.selection_mode == 'adaptive_threshold' else None,
            'relative_margin': model.relative_margin,
            'max_candidates': model.max_candidates,
            'temperature': model.temperature,
            'confidence_blend': blend_t,
        }
        x = ahy.to(torch.complex64)
        last_z = x
        chm_stats_by_cascade: dict[int, dict] = {}
        for k in range(model.num_cascades):
            enc_input = model._cascade_encoder_input(x, scale, slots)
            bottleneck, skips = model.encoder(enc_input)
            feat = bottleneck
            if slots is not None and k in model._chm_map:
                chm = model._chm_map[k]
                with _no_autocast(y_t.device):
                    if self.collect_diagnostics:
                        feat, chm_stats = chm(bottleneck, slots[0], slots[1], return_stats=True, **chm_kwargs)
                        chm_stats_by_cascade[k] = chm_stats
                    else:
                        feat = chm(bottleneck, slots[0], slots[1], **chm_kwargs)
            delta = model.decoders[k](feat, skips)
            with _no_autocast(y_t.device):
                if model.image_representation == 'complex_ri':
                    scale_b = scale.to(torch.float32).view(batch, 1, 1)
                    delta_re = delta[:, 0].to(torch.float32)
                    delta_im = delta[:, 1].to(torch.float32)
                    x_re = x.real.to(torch.float32)
                    x_im = x.imag.to(torch.float32)
                    z = torch.complex(
                        x_re + delta_re * scale_b, x_im + delta_im * scale_b,
                    ).to(torch.complex64)
                else:
                    mag = x.abs().to(torch.float32).unsqueeze(1)
                    delta_mag = delta.to(torch.float32) * scale
                    mag_z = (mag + delta_mag).clamp_min(0.0)
                    z = (
                        mag_z[:, 0] * x.to(torch.complex64)
                        / (x.abs().to(torch.float32) + model.phase_eps)
                    ).to(torch.complex64)
                rhs = (ahy + CG_LAMBDA * z).to(torch.complex64)
                x = complex_cg(normal_op, rhs=rhs, x0=z, steps=model.cg_iterations, check=False)
                last_z = z
        if self.cap > 0:
            with torch.no_grad():
                final_feat = model._history_feature(x.detach(), scale).detach()
        else:
            final_feat = torch.zeros((1, 1, 1, 1), dtype=torch.float32, device=y_t.device)

        if self.collect_diagnostics:
            lin_res = relative_residual(normal_op, x, ahy + CG_LAMBDA * last_z, check=False)
            lin_res_mean = lin_res.float().mean()
        else:
            lin_res_mean = torch.zeros((), dtype=torch.float32, device=y_t.device)
        if self.collect_diagnostics and self.num_active > 0:
            agg_vals = []
            for key in _CHM_STAT_KEYS:
                vals = [chm_stats_by_cascade[k][key].detach().to(torch.float32) for k, _ in self.active_chms]
                agg_vals.append(torch.stack(vals).mean())
            top_stats = torch.stack(agg_vals)
            gate_means = []
            gate_seconds = []
            rows = []
            for k, _ in self.active_chms:
                st = chm_stats_by_cascade[k]
                gm = st['gate_mean'].detach().to(torch.float32)
                gs = st['gate_std'].detach().to(torch.float32)
                gate_means.append(gm)
                gate_seconds.append(gm.square() + gs.square())
                rows.append(torch.stack([st[key].detach().to(torch.float32) for key in _CASCADE_STAT_KEYS]))
            gm_stack = torch.stack(gate_means)
            gate_seconds_stack = torch.stack(gate_seconds)
            gate_mean_f = gm_stack.mean()
            gate_var = (gate_seconds_stack.mean() - gate_mean_f.square()).clamp_min(0.0)
            gate_std_f = gate_var.sqrt()
            cascade_mat = torch.stack(rows, dim=0)
        else:
            top_stats = torch.zeros(len(_CHM_STAT_KEYS), dtype=torch.float32, device=y_t.device)
            gate_mean_f = torch.zeros((), dtype=torch.float32, device=y_t.device)
            gate_std_f = torch.zeros((), dtype=torch.float32, device=y_t.device)
            cascade_mat = torch.zeros((0, len(_CASCADE_STAT_KEYS)), dtype=torch.float32, device=y_t.device)

        loss_parts = streaming_chm_loss(
            x, target_t, y_t, mask_f, sens_t, valid_mask=None,
            l1_weight=self.l1_weight, ssim_weight=self.ssim_weight,
            lambda_dc=self.lambda_dc, lambda_grad=self.lambda_grad, fft_norm=model.fft_norm,
        )
        loss_vec = torch.stack([
            loss_parts[key].detach().to(torch.float32).reshape(()) for key in _LOSS_KEYS
        ])
        res_meas = torch.stack([
            loss_parts['residual_energy'].detach().to(torch.float32).reshape(()),
            loss_parts['measured_energy'].detach().to(torch.float32).reshape(()),
        ])
        scaled_loss = loss_parts['total_loss'] * loss_scale_t
        return (
            scaled_loss,
            loss_vec,
            res_meas,
            lin_res_mean.detach(),
            top_stats.detach(),
            gate_mean_f.detach(),
            gate_std_f.detach(),
            cascade_mat.detach(),
            final_feat.detach(),
        )


class CudaGraphFrameRunner:
    """Manage CUDA-graph captured :class:`FrameGraphModule` instances."""

    def __init__(self, model, cfg: dict, device: torch.device):
        self.model = model
        self.cfg = cfg
        self.device = device
        trainer = cfg['trainer']
        self.l1_weight = float(trainer['l1_weight'])
        self.ssim_weight = float(trainer['ssim_weight'])
        self.lambda_dc = float(trainer['lambda_dc'])
        self.lambda_grad = float(trainer.get('lambda_grad', 0.0))
        self.collect_diagnostics = bool(trainer.get('debug_logging', False))
        self.wrappers: dict[tuple[int, int, int], nn.Module] = {}
        self.stage_key: tuple[str, str] | None = None
        self.failed = False

    def _sample_args(self, shape: tuple[int, int, int]):
        channels, height, width = shape
        device = self.device
        gen = torch.Generator(device='cpu').manual_seed(1234)
        re = torch.randn((1, channels, height, width), generator=gen).to(device)
        im = torch.randn((1, channels, height, width), generator=gen).to(device)
        y = torch.complex(re, im).contiguous()
        sens = torch.complex(
            torch.randn((1, channels, height, width), generator=gen).to(device),
            torch.randn((1, channels, height, width), generator=gen).to(device),
        ).contiguous()
        mask = (torch.randn((1, 1, height, width), generator=gen).to(device) > 0.0)
        target = torch.rand((1, height, width), generator=gen).to(device)
        threshold = torch.tensor(0.0, dtype=torch.float32, device=device)
        blend = torch.tensor(0.0, dtype=torch.float32, device=device)
        loss_scale = torch.tensor(1.0, dtype=torch.float32, device=device)
        return y, mask, sens, target, threshold, blend, loss_scale

    def drop_wrappers(self) -> None:
        self.wrappers = {}
        self.stage_key = None
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    def activate_stage(self, schedule: dict, shapes: list[tuple[int, int, int]]) -> bool:
        """(Re)capture graphs for every accelerated shape for this schedule stage."""
        if self.failed or not shapes:
            return False
        key = (str(schedule['selection_mode']), str(schedule['similarity_type']))
        if key == self.stage_key and self.wrappers:
            return True
        self.drop_wrappers()
        wrappers = []
        captured_shapes = []
        sample_args = []
        for shape in shapes:
            channels, height, width = shape
            try:
                wrapper = FrameGraphModule(
                    self.model, height, width,
                    key[0], key[1],
                    self.l1_weight, self.ssim_weight, self.lambda_dc, self.lambda_grad,
                    self.device,
                    collect_diagnostics=self.collect_diagnostics,
                )
                args = self._sample_args(shape)
            except Exception as exc:  # pragma: no cover - defensive
                print(f'[warn] CUDA graph wrapper init failed for {shape}: {exc}', flush=True)
                continue
            wrappers.append(wrapper)
            captured_shapes.append(shape)
            sample_args.append(args)
        if not wrappers:
            self.failed = True
            return False
        try:
            graphed = torch.cuda.make_graphed_callables(
                tuple(wrappers), tuple(sample_args), allow_unused_input=True,
            )
        except Exception as exc:  # pragma: no cover - defensive
            print(f'[warn] CUDA graph capture failed; falling back to eager training: {exc}', flush=True)
            self.wrappers = {}
            self.stage_key = None
            self.failed = True
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            return False
        self.wrappers = {shape: g for shape, g in zip(captured_shapes, graphed)}
        self.stage_key = key
        return True

    def get(self, shape: tuple[int, int, int]):
        return self.wrappers.get(shape)


class FrameInferGraph:
    """Forward-only CUDA graph for normal streaming inference.

    History FIFO buffers are maintained inside the captured graph (safe because
    there is no backward pass).  ``step`` copies inputs into static buffers,
    replays the graph and returns a cloned reconstruction tensor.
    """

    def __init__(
            self,
            model,
            shape: tuple[int, int, int],
            selection_mode: str,
            similarity_type: str,
            threshold_value: float | None,
            blend_value: float,
            bypass_chm: bool,
            history_lag: int,
            device: torch.device,
    ):
        self.model = model
        self.shape = tuple(int(v) for v in shape)
        channels, height, width = self.shape
        self.height = height
        self.width = width
        self.selection_mode = str(selection_mode)
        self.similarity_type = str(similarity_type)
        self.bypass_chm = bool(bypass_chm)
        self.device = device
        self.history_enabled = bool(model.history_enabled and not self.bypass_chm)
        self.capacity = int(model.history_length) if self.history_enabled else 0
        self.lag = int(history_lag) if self.history_enabled else 0
        self.store_capacity = self.capacity + self.lag
        pools = int(model.num_pool_layers)
        hb, wb = height, width
        for _ in range(pools):
            hb //= 2
            wb //= 2
        self.hb, self.wb = hb, wb
        bn_channels = int(model.bottleneck_channels)
        if self.store_capacity > 0:
            history_shape = ((self.store_capacity, 1, 1, height, width) if model.history_is_image
                             else (self.store_capacity, 1, bn_channels, hb, wb))
            self.hist_feats = torch.zeros(
                history_shape, dtype=torch.complex64 if model.history_is_image else torch.float32,
                device=device,
            )
            self.hist_valid = torch.zeros(
                (self.store_capacity, 1), dtype=torch.bool, device=device,
            )
        else:
            self.hist_feats = None
            self.hist_valid = None
        self.use_fast_sense = (height % 2 == 0) and (width % 2 == 0)
        if self.use_fast_sense:
            self.phase, self.sign = model._get_sense_phase_plan(height, width, device)
        else:
            self.phase = None
            self.sign = 0.0
        self.buf_y = torch.zeros((1, channels, height, width), dtype=torch.complex64, device=device)
        self.buf_sens = torch.zeros((1, channels, height, width), dtype=torch.complex64, device=device)
        self.buf_mask = torch.zeros((1, 1, height, width), dtype=torch.float32, device=device)
        self.buf_threshold = torch.tensor(
            0.0 if threshold_value is None else float(threshold_value),
            dtype=torch.float32, device=device,
        )
        self.buf_blend = torch.tensor(float(blend_value), dtype=torch.float32, device=device)
        self.out_x = torch.zeros((1, height, width), dtype=torch.complex64, device=device)
        output_shape = (1, 1, height, width) if model.history_is_image else (1, bn_channels, hb, wb)
        self.out_feat = torch.zeros(output_shape, dtype=torch.complex64 if model.history_is_image else torch.float32,
                                    device=device)
        self.graph = None
        if self.history_enabled and model._chm_map:
            self.active_chms = [(k, model._chm_map[k]) for k in sorted(model._chm_map.keys())]
        else:
            self.active_chms = []
        self._capture()

    def reset_history(self) -> None:
        if self.store_capacity > 0:
            self.hist_feats.zero_()
            self.hist_valid.zero_()

    def _run_once(self) -> None:
        model = self.model
        y_t = self.buf_y
        mask_f = self.buf_mask
        sens_t = self.buf_sens
        if self.use_fast_sense:
            phase, sign = self.phase, self.sign
            sens_p = phase * sens_t
            sens_conj_n = phase * sens_t.conj()
            sens_conj_adj = sens_conj_n * sign
            mask_phase = mask_f * phase
            ahy = (torch.fft.ifft2(y_t * mask_phase, norm=model.fft_norm) * sens_conj_adj).sum(dim=-3)

            def normal_op(v: torch.Tensor) -> torch.Tensor:
                coil_images = sens_p * v.unsqueeze(-3)
                kspace = torch.fft.fft2(coil_images, norm=model.fft_norm) * mask_f
                coil_back = torch.fft.ifft2(kspace, norm=model.fft_norm)
                return (coil_back * sens_conj_n).sum(dim=-3) + CG_LAMBDA * v
        else:
            ahy = sense_adjoint(y_t, sens_t, mask_f, norm=model.fft_norm)
            sens_conj = sens_t.conj()

            def normal_op(v: torch.Tensor) -> torch.Tensor:
                coil_images = sens_t * v.unsqueeze(-3)
                kspace = torch.fft.fft2(coil_images, norm=model.fft_norm) * mask_f
                coil_back = torch.fft.ifft2(kspace, norm=model.fft_norm)
                return (coil_back * sens_conj).sum(dim=-3) + CG_LAMBDA * v

        scale = (
            ahy.abs().square().mean(dim=(-2, -1), keepdim=True)
            .sqrt().clamp_min(1e-6).detach().unsqueeze(1).to(torch.float32)
        )
        if self.capacity > 0:
            slots = (
                [self.hist_feats[i] for i in range(self.capacity)],
                [self.hist_valid[i] for i in range(self.capacity)],
            )
        else:
            slots = None
        chm_kwargs = {
            'selection_mode': self.selection_mode,
            'similarity_type': self.similarity_type,
            'similarity_threshold': (
                self.buf_threshold if self.selection_mode == 'adaptive_threshold' else None
            ),
            'relative_margin': model.relative_margin,
            'max_candidates': model.max_candidates,
            'temperature': model.temperature,
            'confidence_blend': self.buf_blend,
        }
        x = ahy.to(torch.complex64)
        for k in range(model.num_cascades):
            enc_input = model._cascade_encoder_input(x, scale, slots)
            bottleneck, skips = model.encoder(enc_input)
            feat = bottleneck
            if slots is not None and k in model._chm_map:
                feat = model._chm_map[k](bottleneck, slots[0], slots[1], **chm_kwargs)
            delta = model.decoders[k](feat, skips)
            if model.image_representation == 'complex_ri':
                scale_b = scale.to(torch.float32).view(1, 1, 1)
                delta_re = delta[:, 0].to(torch.float32)
                delta_im = delta[:, 1].to(torch.float32)
                x_re = x.real.to(torch.float32)
                x_im = x.imag.to(torch.float32)
                z = torch.complex(
                    x_re + delta_re * scale_b, x_im + delta_im * scale_b,
                ).to(torch.complex64)
            else:
                mag = x.abs().to(torch.float32).unsqueeze(1)
                delta_mag = delta.to(torch.float32) * scale
                mag_z = (mag + delta_mag).clamp_min(0.0)
                z = (
                    mag_z[:, 0] * x.to(torch.complex64)
                    / (x.abs().to(torch.float32) + model.phase_eps)
                ).to(torch.complex64)
            rhs = (ahy + CG_LAMBDA * z).to(torch.complex64)
            x = complex_cg(normal_op, rhs=rhs, x0=z, steps=model.cg_iterations, check=False)
        if self.store_capacity > 0:
            final_feat = model._history_feature(x, scale)
            self.out_feat.copy_(final_feat)
            for i in range(self.store_capacity - 1):
                self.hist_feats[i].copy_(self.hist_feats[i + 1])
                self.hist_valid[i].copy_(self.hist_valid[i + 1])
            self.hist_feats[self.store_capacity - 1].copy_(final_feat)
            self.hist_valid[self.store_capacity - 1].fill_(True)
        self.out_x.copy_(x)

    def _capture(self) -> None:
        self.reset_history()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            with torch.no_grad():
                for _ in range(3):
                    self._run_once()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        self.reset_history()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            with torch.no_grad():
                self._run_once()
        self.graph = graph
        self.reset_history()

    def step(self, y_t, mask_t, sens_t):
        self.buf_y.copy_(y_t)
        self.buf_sens.copy_(sens_t)
        self.buf_mask.copy_(mask_t)
        self.graph.replay()
        return self.out_x.clone()


class CudaGraphInferRunner:
    """Cache of forward-only :class:`FrameInferGraph` instances."""

    def __init__(self, model, cfg: dict, device: torch.device):
        self.model = model
        self.cfg = cfg
        self.device = device
        self.graphs: dict[tuple, FrameInferGraph] = {}
        self.failed_keys: set[tuple] = set()
        self.failed = False

    def get(
            self,
            shape: tuple[int, int, int],
            schedule: dict,
            bypass_chm: bool = False,
            history_lag: int = 0,
    ):
        if self.failed:
            return None
        key = (
            tuple(int(v) for v in shape),
            str(schedule['selection_mode']),
            str(schedule['similarity_type']),
            bool(bypass_chm),
            int(history_lag),
        )
        if key in self.failed_keys:
            return None
        existing = self.graphs.get(key)
        if existing is not None:
            return existing
        try:
            gc.collect()
            torch.cuda.synchronize()
            graph = FrameInferGraph(
                self.model,
                shape,
                key[1], key[2],
                schedule.get('effective_similarity_threshold'),
                schedule.get('confidence_blend', 1.0),
                key[3], key[4],
                self.device,
            )
        except Exception as exc:  # pragma: no cover - defensive fallback
            print(f'[warn] CUDA inference graph capture failed for {key}: {exc}', flush=True)
            self.failed_keys.add(key)
            return None
        self.graphs[key] = graph
        return graph
