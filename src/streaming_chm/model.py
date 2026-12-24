"""StreamingCHM: causal per-frame MRI reconstruction with bottleneck CHM + CG DC."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from .cg import CG_DTYPE, complex_cg, relative_residual
from .chm import CausalHistoryModel
from .fft_sense import sense_adjoint, sense_forward
from .history import StreamingState
from .unet import BOTTLENECK_CHANNELS, SingleChannelDecoder, SingleChannelEncoder


CG_LAMBDA = 0.1  # fixed, non-learnable CG regularization weight
MAX_CG_ITERATIONS = 5


class StreamingCHM(nn.Module):
    """Causal streaming reconstruction model described in README.

    Each Cascade:
      1. magnitude |x_t^k| -> shared historyless single-channel encoder
         (1->16->24->32->48, two residual blocks at the 48-ch bottleneck)
      2. bottleneck feature -> cascade-specific CHM reading the same raw
         bottleneck FIFO history of completed frames (each CHM has its own
         history projection P_k and Q/K/V/router/gate parameters)
      3. independent decoder -> single-channel delta magnitude -> scale
         restored, phase-preserving complex z_t^k
      4. complex CG solve (A^H A + 0.1 I) u = A^H y_t + 0.1 z_t^k, u0 = z_t^k,
         at most `cg_iterations` (<=5) steps.

    The shared encoder also encodes the final CG output magnitude (normalized
    by the current measurement RMS scale) under no_grad to produce the single
    detached bottleneck feature pushed once into the per-sample FIFO.
    """

    BOTTLENECK_CHANNELS = BOTTLENECK_CHANNELS

    def __init__(
            self,
            num_cascades: int = 10,
            cg_iterations: int = 5,
            history_length: int = 2,
            use_chm: bool = True,
            input_channels: int = 1,
            output_channels: int = 1,
            patch_size: int = 3,
            search_window: int = 5,
            topk: int = 3,
            gate_alpha_init: float = 0.01,
            fft_norm: str = 'ortho',
            use_local_align: bool = True,
            use_temporal_router: bool = True,
            use_gate: bool = True,
            phase_eps: float = 1e-8,
    ):
        super().__init__()
        if not isinstance(num_cascades, int) or num_cascades < 1:
            raise ValueError(f'num_cascades must be an integer >= 1, got {num_cascades!r}')
        if not isinstance(cg_iterations, int) or cg_iterations < 0 or cg_iterations > MAX_CG_ITERATIONS:
            raise ValueError(f'cg_iterations must be an integer in [0, {MAX_CG_ITERATIONS}], got {cg_iterations!r}')
        if not isinstance(history_length, int) or history_length < 0:
            raise ValueError(f'history_length must be a non-negative integer, got {history_length!r}')
        if input_channels != 1:
            raise ValueError('input_channels must be 1: U-Net consumes current-frame magnitude only')
        if output_channels != 1:
            raise ValueError('output_channels must be 1: U-Net predicts single-channel delta magnitude')
        if use_chm and history_length < 1:
            raise ValueError('history_length must be >= 1 when use_chm=True')
        if not isinstance(patch_size, int) or patch_size < 1:
            raise ValueError(f'patch_size must be a positive integer, got {patch_size!r}')
        if not isinstance(search_window, int) or search_window < 1 or search_window % 2 == 0:
            raise ValueError(f'search_window must be a positive odd integer, got {search_window!r}')
        if not isinstance(topk, int) or topk < 1 or topk > search_window ** 2:
            raise ValueError(f'topk must be in [1, search_window^2={search_window ** 2}], got {topk!r}')
        if fft_norm != 'ortho':
            raise ValueError(f"Only orthonormal FFT ('ortho') is supported, got fft_norm={fft_norm!r}")
        if float(gate_alpha_init) < 0 or not torch.isfinite(torch.tensor(float(gate_alpha_init))):
            raise ValueError(f'gate_alpha_init must be finite and >= 0, got {gate_alpha_init!r}')
        if float(phase_eps) <= 0:
            raise ValueError(f'phase_eps must be > 0, got {phase_eps!r}')

        self.num_cascades = num_cascades
        self.cg_iterations = cg_iterations
        self.history_length = history_length
        self.use_chm = bool(use_chm)
        self.input_channels = 1
        self.output_channels = 1
        self.patch_size = patch_size
        self.search_window = search_window
        self.topk = topk
        self.gate_alpha_init = float(gate_alpha_init)
        self.fft_norm = fft_norm
        self.phase_eps = float(phase_eps)
        self.cg_lambda = CG_LAMBDA
        self.use_local_align = bool(use_local_align)
        self.use_temporal_router = bool(use_temporal_router)
        self.use_gate = bool(use_gate)

        # One shared encoder, independent decoder per cascade.
        self.encoder = SingleChannelEncoder()
        self.decoders = nn.ModuleList([SingleChannelDecoder() for _ in range(num_cascades)])

        # Independent CHM per cascade (history read happens only at the bottleneck).
        if self.use_chm:
            self.chms: nn.ModuleList | None = nn.ModuleList([
                CausalHistoryModel(
                    dim=self.BOTTLENECK_CHANNELS,
                    patch_size=patch_size,
                    search_window=search_window,
                    topk=topk,
                    history_length=history_length,
                    use_local_align=self.use_local_align,
                    use_temporal_router=self.use_temporal_router,
                    use_gate=self.use_gate,
                    gate_alpha_init=self.gate_alpha_init,
                )
                for _ in range(num_cascades)
            ])
        else:
            self.chms = None

    @staticmethod
    def _normal_operator(
            v: torch.Tensor, sens_t: torch.Tensor, mask_t: torch.Tensor, fft_norm: str = 'ortho',
    ) -> torch.Tensor:
        return sense_adjoint(
            sense_forward(v, sens_t, mask_t, norm=fft_norm), sens_t, mask_t, norm=fft_norm,
        ) + CG_LAMBDA * v

    def linear_system_residual(
            self,
            x: torch.Tensor,
            ahy: torch.Tensor,
            z: torch.Tensor,
            sens_t: torch.Tensor,
            mask_t: torch.Tensor,
    ) -> torch.Tensor:
        """Per-sample relative residual of the fixed-lambda CG linear system."""
        rhs = ahy + CG_LAMBDA * z
        return relative_residual(
            lambda v: self._normal_operator(v, sens_t, mask_t, self.fft_norm), x, rhs,
        )

    def _normalize_valid(self, valid, batch: int, device: torch.device) -> torch.Tensor:
        if isinstance(valid, bool):
            return torch.full((batch,), valid, dtype=torch.bool, device=device)
        if isinstance(valid, int):
            return torch.full((batch,), bool(valid), dtype=torch.bool, device=device)
        t = torch.as_tensor(valid, device=device)
        if t.ndim == 0:
            t = t.view(1).expand(batch)
        if t.shape != (batch,):
            raise ValueError(f'valid must be a bool or have shape [B={batch}], got {tuple(t.shape)}')
        return t.to(dtype=torch.bool)

    def _normalize_sequence_ids(self, sequence_id, batch: int) -> list[int]:
        if sequence_id is None:
            return [0] * batch
        if isinstance(sequence_id, int):
            return [int(sequence_id)] * batch
        if torch.is_tensor(sequence_id):
            ids = [int(v) for v in sequence_id.reshape(-1).tolist()]
        elif isinstance(sequence_id, (list, tuple)):
            ids = [int(v) for v in sequence_id]
        else:
            raise TypeError(f'Unsupported sequence_id type: {type(sequence_id).__name__}')
        if len(ids) != batch:
            raise ValueError(f'sequence_id length {len(ids)} does not match batch size {batch}')
        return ids

    def _build_history_slots(
            self,
            snapshot: StreamingState,
            capacity: int,
            batch: int,
            device: torch.device,
    ):
        """Build fixed-length right-aligned history slots shared by all cascades.

        Returns (features, valids) where features is a list of L tensors
        [B, C, H, W] (zeros where a sample has no item in that slot) and valids
        is a list of L bool tensors [B].  Missing older slots have valid=False.
        Returns None when no sample has any history.
        """
        if capacity <= 0 or snapshot is None:
            return None
        if not any(len(q) > 0 for q in snapshot.histories):
            return None
        first = next(item.feature for q in snapshot.histories for item in q)
        if first.ndim != 3:
            raise ValueError(f'Stored history feature must be [C,H,W], got {tuple(first.shape)}')
        channels, height, width = first.shape
        dtype = first.dtype
        features: list[torch.Tensor] = []
        valids: list[torch.Tensor] = []
        for slot in range(capacity):
            feat = torch.zeros((batch, channels, height, width), dtype=dtype, device=device)
            valid = torch.zeros((batch,), dtype=torch.bool, device=device)
            for i, queue in enumerate(snapshot.histories):
                idx = slot - (capacity - len(queue))
                if 0 <= idx < len(queue):
                    stored = queue[idx].feature
                    if stored.shape != (channels, height, width):
                        raise ValueError(
                            f'History feature shape mismatch: expected {(channels, height, width)}, '
                            f'got {tuple(stored.shape)}'
                        )
                    feat[i] = stored.to(device=device, dtype=dtype)
                    valid[i] = True
            features.append(feat)
            valids.append(valid)
        return features, valids

    def step(
            self,
            y_t: torch.Tensor,
            mask_t: torch.Tensor,
            sens_t: torch.Tensor,
            state: StreamingState | None = None,
            frame_id: int = 0,
            valid: bool | torch.Tensor = True,
            sequence_id: int | list[int] | torch.Tensor = 0,
            return_diagnostics: bool = False,
    ) -> tuple:
        """Reconstruct one frame given the FIFO snapshot of completed frames.

        Args:
            y_t: Measured k-space [B, C, H, W] complex64.
            mask_t: Sampling mask [B, 1, H, W] or broadcastable real tensor.
            sens_t: Coil sensitivity maps [B, C, H, W] complex64.
            state: Read-only FIFO snapshot; not mutated. None starts empty.
            frame_id: Frame index in the sequence.
            valid: Bool or bool tensor [B]; invalid samples are computed but
                never pushed into the FIFO.
            sequence_id: Scalar or per-sample sequence ids; changing a sample's
                sequence id clears its FIFO before this frame.
            return_diagnostics: If True, also return a dict of detached scalars
                (last-cascade CG linear-system relative residual, gate mean/std
                when gate was active, alpha mean/std). Default False is unchanged.

        Returns:
            (x_t, new_state) normally, or (x_t, new_state, diagnostics) when
            `return_diagnostics=True`.
        """
        if y_t.ndim != 4 or not torch.is_complex(y_t):
            raise ValueError(f'y_t must be complex [B, C, H, W], got {tuple(y_t.shape)} dtype={y_t.dtype}')
        if y_t.dtype != CG_DTYPE:
            raise TypeError(f'y_t must be complex64 for CG, got {y_t.dtype}')
        if not torch.is_complex(sens_t) or sens_t.shape != y_t.shape:
            raise ValueError('sens_t must be complex with the same [B, C, H, W] shape as y_t')
        if sens_t.dtype != CG_DTYPE:
            raise TypeError(f'sens_t must be complex64, got {sens_t.dtype}')
        if mask_t.is_complex():
            raise TypeError('mask_t must be real-valued')
        if mask_t.ndim == 3:
            mask_t = mask_t.unsqueeze(1)
        if mask_t.ndim != 4 or mask_t.shape[0] != y_t.shape[0] or mask_t.shape[-2:] != y_t.shape[-2:]:
            raise ValueError(
                f'mask_t must be [B,1,H,W] compatible with y_t {tuple(y_t.shape)}, got {tuple(mask_t.shape)}'
            )
        if mask_t.shape[1] not in (1, y_t.shape[1]):
            raise ValueError(f'mask_t channel dim must be 1 or C={y_t.shape[1]}, got {mask_t.shape[1]}')
        if (y_t.device != sens_t.device) or (y_t.device != mask_t.device):
            raise ValueError('y_t, mask_t and sens_t must be on the same device')
        if mask_t.dtype != torch.bool and not torch.isfinite(mask_t).all():
            raise ValueError('mask_t contains non-finite values')
        mask_f = mask_t.to(dtype=y_t.real.dtype)

        batch = y_t.shape[0]
        valid_flags = self._normalize_valid(valid, batch, y_t.device)
        seq_ids = self._normalize_sequence_ids(sequence_id, batch)

        capacity = self.history_length if self.use_chm else 0
        if self.use_chm:
            if state is None:
                state = StreamingState(capacity=capacity)
            if state.batch_size not in (0, batch):
                raise ValueError(
                    f'State batch size {state.batch_size} does not match current batch size {batch}'
                )
            if state.capacity != capacity:
                raise ValueError(
                    f'State capacity {state.capacity} does not match model history_length {capacity}'
                )
            snapshot = state.snapshot(batch, seq_ids, capacity=capacity)
            slots = self._build_history_slots(snapshot, capacity, batch, y_t.device)
        else:
            snapshot = StreamingState(
                capacity=self.history_length,
                histories=[[] for _ in range(batch)],
                sequence_ids=list(seq_ids),
            )
            slots = None

        ahy = sense_adjoint(y_t, sens_t, mask_f, norm=self.fft_norm)  # [B, H, W]
        # Measurement RMS scale, reduced per sample over spatial dims and detached.
        scale = (
            ahy.abs().square().mean(dim=(-2, -1), keepdim=True)
            .sqrt()
            .clamp_min(1e-6)
            .detach()
            .unsqueeze(1)
        )  # [B, 1, 1, 1]

        x = ahy
        gate_first_moments: list[float] = []
        gate_second_moments: list[float] = []
        for k in range(self.num_cascades):
            mag = x.abs().unsqueeze(1)  # [B, 1, H, W]
            bottleneck, skips = self.encoder(mag / scale)
            feat = bottleneck
            if self.use_chm and slots is not None:
                if return_diagnostics:
                    feat, chm_stats = self.chms[k](bottleneck, slots[0], slots[1], return_stats=True)  # type: ignore[index]
                    gate_t = chm_stats.get('gate')
                    if gate_t is not None:
                        g_f = gate_t.detach().float()
                        gate_first_moments.append(float(g_f.mean()))
                        gate_second_moments.append(float(g_f.square().mean()))
                else:
                    feat = self.chms[k](bottleneck, slots[0], slots[1])  # type: ignore[index]
            delta_mag = self.decoders[k](feat, skips) * scale
            mag_z = (mag + delta_mag).clamp_min(0.0)
            z = mag_z[:, 0] * x / (x.abs() + self.phase_eps)
            rhs = ahy + CG_LAMBDA * z
            x = complex_cg(
                lambda v: self._normal_operator(v, sens_t, mask_f, self.fft_norm),
                rhs=rhs,
                x0=z,
                steps=self.cg_iterations,
            )

        if self.use_chm and capacity > 0:
            if bool(valid_flags.any()):
                # Shared encoder history write: no_grad, one detached bottleneck
                # feature per frame, pushed once per valid sample.
                with torch.no_grad():
                    final_mag = x.detach().abs().unsqueeze(1) / scale
                    final_feat = self.encoder.encode_bottleneck(final_mag)
                final_feat = final_feat.detach()
                new_state = snapshot
                for i in range(batch):
                    if bool(valid_flags[i]):
                        new_state = new_state.push_sample(
                            i, int(frame_id), seq_ids[i], final_feat[i].detach(),
                        )
            else:
                new_state = snapshot
        else:
            new_state = snapshot

        if return_diagnostics:
            with torch.no_grad():
                lin_res = self.linear_system_residual(x, ahy, z, sens_t, mask_f)  # [B] detached
                lin_res_mean = float(lin_res.float().mean())
            alphas = [float(chm.alpha.detach().cpu()) for chm in self.chms] if self.chms is not None else []
            if alphas:
                alpha_mean = sum(alphas) / len(alphas)
                alpha_std = math.sqrt(sum((a - alpha_mean) ** 2 for a in alphas) / len(alphas))
            else:
                alpha_mean = None
                alpha_std = None
            if gate_first_moments:
                n_g = len(gate_first_moments)
                gate_mean = sum(gate_first_moments) / n_g
                gate_var = max(sum(gate_second_moments) / n_g - gate_mean * gate_mean, 0.0)
                gate_std = math.sqrt(gate_var)
            else:
                gate_mean = None
                gate_std = None
            diag = {
                'linear_system_relative_residual': lin_res,
                'linear_system_relative_residual_mean': lin_res_mean,
                'gate_mean': gate_mean,
                'gate_std': gate_std,
                'alpha_mean': alpha_mean,
                'alpha_std': alpha_std,
                'gate_alpha': alphas,
            }
            return x, new_state, diag

        return x, new_state

    def forward_sequence(
            self,
            y: torch.Tensor,
            mask: torch.Tensor,
            sens: torch.Tensor,
            sequence_id: int | list[int] | torch.Tensor = 0,
            valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Reconstruct a full sequence strictly in causal order via repeated `step`.

        Args:
            y: [B, T, C, H, W] complex64 measured k-space.
            mask: [B, T, 1, H, W] (or [B, T, H, W]) real sampling mask.
            sens: [B, T, C, H, W] complex64 coil sensitivities.
            sequence_id: Scalar or per-sample sequence identifiers.
            valid_mask: Optional bool [B, T]; invalid frames do not enter FIFO.

        Returns:
            Complex reconstruction [B, T, H, W].
        """
        if y.ndim != 5:
            raise ValueError(f'y must be [B, T, C, H, W], got {tuple(y.shape)}')
        if sens.shape != y.shape:
            raise ValueError('sens must have the same [B, T, C, H, W] shape as y')
        if mask.ndim == 4:
            mask = mask.unsqueeze(2)
        if mask.ndim != 5 or mask.shape[:2] != y.shape[:2] or mask.shape[-2:] != y.shape[-2:]:
            raise ValueError(f'Invalid mask shape {tuple(mask.shape)} for y {tuple(y.shape)}')

        b, t = y.shape[0], y.shape[1]
        if valid_mask is None:
            valid_mask = torch.ones((b, t), dtype=torch.bool, device=y.device)
        else:
            valid_mask = torch.as_tensor(valid_mask, device=y.device, dtype=torch.bool)
            if valid_mask.shape != (b, t):
                raise ValueError(f'valid_mask must be [B,T]={(b, t)}, got {tuple(valid_mask.shape)}')
        seq_ids = self._normalize_sequence_ids(sequence_id, b)

        state: StreamingState | None = None
        outputs = []
        for ti in range(t):
            x_t, state = self.step(
                y_t=y[:, ti],
                mask_t=mask[:, ti],
                sens_t=sens[:, ti],
                state=state,
                frame_id=ti,
                valid=valid_mask[:, ti],
                sequence_id=seq_ids,
            )
            outputs.append(x_t)
        return torch.stack(outputs, dim=1)
