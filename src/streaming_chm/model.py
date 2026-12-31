"""StreamingCHM: causal per-frame MRI reconstruction with bottleneck CHM + CG DC.

Supports two image representations:
  * ``complex_ri``: dual-channel real/imaginary normalized U-Net input/output,
    predicting a normalized complex residual ``z = x + delta_complex * scale``.
  * ``magnitude``: legacy single-channel normalized magnitude residual with
    phase preservation (kept for fair ablations).

The spatial U-Net depth/channels are configurable (default CineVN-style
``[16, 32, 64]`` with 2 pooling layers; legacy ``[16, 24, 32, 48]`` with
3 pooling layers is reproducible through config).  Each cascade executes
5 fixed-lambda (0.1) complex CG steps.  CHM is applied only at the bottleneck
of enabled cascades (``chm_cascade_indices``) with adaptive candidate selection,
explicit match confidence, and threshold warmup during training.
"""

from __future__ import annotations

import math
from contextlib import contextmanager

import torch
import torch.nn as nn

from .cg import CG_DTYPE, complex_cg, relative_residual
from .chm import CausalHistoryModel, _validate_common
from .fft_sense import fft2c, ifft2c, sense_adjoint, sense_forward
from .history import StreamingState
from .unet import (
    UNetDecoder, UNetEncoder, canonical_activation, canonical_normalization, validate_unet_config,
)


CG_LAMBDA = 0.1  # fixed, non-learnable CG regularization weight
MAX_CG_ITERATIONS = 5
_CHM_STAT_KEYS = (
    'similarity_mean', 'best_similarity_mean', 'best_similarity_p10',
    'best_similarity_p50', 'best_similarity_p90', 'selected_count_mean',
    'zero_match_ratio', 'match_confidence_mean', 'attention_entropy',
    'history_injection_ratio',
)


@contextmanager
def _no_autocast(device: torch.device):
    """Keep complex conversion / CG in float32/complex64 even under AMP."""
    if device.type == 'cuda' and torch.cuda.is_available():
        with torch.cuda.amp.autocast(enabled=False):
            yield
    else:
        yield


class StreamingCHM(nn.Module):
    """Causal streaming reconstruction model described in README."""

    def __init__(
            self,
            num_cascades: int = 10,
            cg_iterations: int = 5,
            history_length: int = 2,
            use_chm: bool = True,
            image_representation: str = 'complex_ri',
            encoder_channels=(16, 32, 64),
            num_pool_layers: int = 2,
            input_channels: int = 2,
            output_channels: int = 2,
            normalization: str = 'groupnorm',
            activation: str = 'silu',
            chm_cascade_indices: list[int] | tuple[int, ...] | None = None,
            patch_size: int = 3,
            search_window: int = 5,
            topk: int = 3,
            similarity_type: str = 'cosine',
            selection_mode: str = 'adaptive_threshold',
            similarity_threshold: float = 0.60,
            relative_margin: float = 0.10,
            max_candidates: int = 4,
            temperature: float = 0.10,
            confidence_temperature: float = 0.10,
            use_match_confidence: bool = True,
            gate_alpha_init: float = 0.01,
            threshold_warmup_enabled: bool = True,
            threshold_warmup_start_ratio: float = 0.05,
            threshold_warmup_end_ratio: float = 0.20,
            threshold_warmup_start_threshold: float = 0.0,
            patch_chunk_size: int | None = 128,
            fft_norm: str = 'ortho',
            use_local_align: bool = True,
            use_temporal_router: bool = True,
            use_gate: bool = True,
            phase_eps: float = 1e-8,
    ):
        super().__init__()
        if not isinstance(num_cascades, int) or isinstance(num_cascades, bool) or num_cascades < 1:
            raise ValueError(f'num_cascades must be an integer >= 1, got {num_cascades!r}')
        if not isinstance(cg_iterations, int) or isinstance(cg_iterations, bool) or not (
                0 <= cg_iterations <= MAX_CG_ITERATIONS):
            raise ValueError(f'cg_iterations must be an integer in [0, {MAX_CG_ITERATIONS}], got {cg_iterations!r}')
        if not isinstance(history_length, int) or isinstance(history_length, bool) or history_length < 0:
            raise ValueError(f'history_length must be a non-negative integer, got {history_length!r}')
        if image_representation not in ('magnitude', 'complex_ri'):
            raise ValueError(
                f"image_representation must be 'magnitude' or 'complex_ri', got {image_representation!r}"
            )
        if image_representation == 'complex_ri':
            if input_channels != 2 or output_channels != 2:
                raise ValueError(
                    "complex_ri requires input_channels=2 and output_channels=2, got "
                    f'{input_channels}/{output_channels}'
                )
        else:
            if input_channels != 1 or output_channels != 1:
                raise ValueError(
                    "magnitude representation requires input_channels=1 and output_channels=1, got "
                    f'{input_channels}/{output_channels}'
                )
        encoder_channels, num_pool_layers = validate_unet_config(
            encoder_channels, num_pool_layers, input_channels, output_channels,
        )
        normalization = canonical_normalization(normalization)
        activation = canonical_activation(activation)
        if use_chm and history_length < 1:
            raise ValueError('history_length must be >= 1 when use_chm=True')
        if not isinstance(patch_size, int) or isinstance(patch_size, bool) or patch_size < 1:
            raise ValueError(f'patch_size must be a positive integer, got {patch_size!r}')
        if not isinstance(search_window, int) or isinstance(search_window, bool) or \
                search_window < 1 or search_window % 2 == 0:
            raise ValueError(f'search_window must be a positive odd integer, got {search_window!r}')
        _validate_common(
            dim=encoder_channels[-1], patch_size=patch_size, search_window=search_window,
            topk=topk, history_length=max(1, history_length),
            max_candidates=max_candidates, similarity_type=similarity_type,
            selection_mode=selection_mode, temperature=temperature,
            confidence_temperature=confidence_temperature, relative_margin=relative_margin,
            patch_chunk_size=patch_chunk_size,
        )
        if similarity_type == 'cosine' and not (-1.0 <= float(similarity_threshold) <= 1.0):
            raise ValueError(
                f'similarity_threshold must be in [-1, 1] for cosine similarity, got {similarity_threshold}'
            )
        if not math.isfinite(float(similarity_threshold)):
            raise ValueError(f'similarity_threshold must be finite, got {similarity_threshold!r}')
        if not math.isfinite(float(gate_alpha_init)) or float(gate_alpha_init) < 0:
            raise ValueError(f'gate_alpha_init must be finite and >= 0, got {gate_alpha_init!r}')
        if fft_norm != 'ortho':
            raise ValueError(f"Only orthonormal FFT ('ortho') is supported, got fft_norm={fft_norm!r}")
        if float(phase_eps) <= 0:
            raise ValueError(f'phase_eps must be > 0, got {phase_eps!r}')
        if not isinstance(threshold_warmup_enabled, bool):
            raise ValueError('threshold_warmup_enabled must be boolean')
        start_ratio = float(threshold_warmup_start_ratio)
        end_ratio = float(threshold_warmup_end_ratio)
        if not (0.0 <= start_ratio < 1.0) or not (0.0 < end_ratio <= 1.0) or start_ratio >= end_ratio:
            raise ValueError(
                'threshold warmup ratios must satisfy 0 <= start_ratio < end_ratio <= 1, '
                f'got {start_ratio}, {end_ratio}'
            )
        start_thr = float(threshold_warmup_start_threshold)
        if not math.isfinite(start_thr):
            raise ValueError('threshold_warmup_start_threshold must be finite')
        if similarity_type == 'cosine' and not (-1.0 <= start_thr <= 1.0):
            raise ValueError('threshold_warmup_start_threshold must be in [-1, 1] for cosine similarity')

        if chm_cascade_indices is None:
            active_indices = list(range(num_cascades))
            resolved_indices = None
        else:
            if not isinstance(chm_cascade_indices, (list, tuple)):
                raise ValueError('chm_cascade_indices must be null or a list of cascade indices')
            seen: set[int] = set()
            for idx in chm_cascade_indices:
                if isinstance(idx, bool) or not isinstance(idx, int):
                    raise ValueError(f'chm_cascade_indices entries must be integers, got {chm_cascade_indices!r}')
                if idx < 0 or idx >= num_cascades:
                    raise ValueError(
                        f'chm_cascade_indices entry {idx} out of range [0, {num_cascades - 1}]'
                    )
                if idx in seen:
                    raise ValueError(f'Duplicate cascade index {idx} in chm_cascade_indices')
                seen.add(idx)
            active_indices = sorted(seen)
            resolved_indices = list(active_indices)

        self.num_cascades = num_cascades
        self.cg_iterations = cg_iterations
        self.history_length = history_length
        self.use_chm = bool(use_chm)
        self.image_representation = image_representation
        self.encoder_channels = tuple(encoder_channels)
        self.num_pool_layers = int(num_pool_layers)
        self.input_channels = int(input_channels)
        self.output_channels = int(output_channels)
        self.normalization = normalization
        self.activation = activation
        self.chm_cascade_indices = resolved_indices
        self.active_chm_cascades = active_indices if self.use_chm else []
        self.patch_size = patch_size
        self.search_window = search_window
        self.topk = topk
        self.similarity_type = similarity_type
        self.selection_mode = selection_mode
        self.similarity_threshold = float(similarity_threshold)
        self.relative_margin = float(relative_margin)
        self.max_candidates = int(max_candidates)
        self.temperature = float(temperature)
        self.confidence_temperature = float(confidence_temperature)
        self.use_match_confidence = bool(use_match_confidence)
        self.gate_alpha_init = float(gate_alpha_init)
        self.threshold_warmup_enabled = bool(threshold_warmup_enabled)
        self.threshold_warmup_start_ratio = start_ratio
        self.threshold_warmup_end_ratio = end_ratio
        self.threshold_warmup_start_threshold = start_thr
        self.patch_chunk_size = patch_chunk_size
        self.fft_norm = fft_norm
        self.phase_eps = float(phase_eps)
        self.cg_lambda = CG_LAMBDA
        self.use_local_align = bool(use_local_align)
        self.use_temporal_router = bool(use_temporal_router)
        self.use_gate = bool(use_gate)

        self.bottleneck_channels = int(self.encoder_channels[-1])
        self.decoder_channels = tuple(
            self.encoder_channels[level] for level in range(self.num_pool_layers - 1, -1, -1)
        )

        # Shared encoder, independent decoder per cascade.
        self._sense_phase_cache: dict = {}
        self.encoder = UNetEncoder(
            input_channels=self._encoder_input_channels(),
            encoder_channels=self.encoder_channels,
            num_pool_layers=self.num_pool_layers,
            normalization=self.normalization,
            activation=self.activation,
        )
        self.decoders = nn.ModuleList([
            UNetDecoder(
                encoder_channels=self.encoder_channels,
                num_pool_layers=self.num_pool_layers,
                output_channels=self.output_channels,
                normalization=self.normalization,
                activation=self.activation,
            )
            for _ in range(num_cascades)
        ])

        # Independent CHM only for active cascades.
        if self.use_chm and self.active_chm_cascades:
            self.chms: nn.ModuleList | None = nn.ModuleList([
                CausalHistoryModel(
                    dim=self.bottleneck_channels,
                    patch_size=patch_size,
                    search_window=search_window,
                    topk=topk,
                    history_length=history_length,
                    similarity_type=similarity_type,
                    selection_mode=selection_mode,
                    similarity_threshold=similarity_threshold,
                    relative_margin=relative_margin,
                    max_candidates=max_candidates,
                    temperature=temperature,
                    confidence_temperature=confidence_temperature,
                    use_match_confidence=use_match_confidence,
                    patch_chunk_size=patch_chunk_size,
                    use_local_align=self.use_local_align,
                    use_temporal_router=self.use_temporal_router,
                    use_gate=self.use_gate,
                    gate_alpha_init=self.gate_alpha_init,
                )
                for _ in self.active_chm_cascades
            ])
            self._chm_map = {idx: chm for idx, chm in zip(self.active_chm_cascades, self.chms)}
        else:
            self.chms = None
            self._chm_map = {}

    @property
    def history_enabled(self) -> bool:
        return bool(self.use_chm and self.active_chm_cascades)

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

    def _get_sense_phase_plan(self, height: int, width: int, device: torch.device):
        """Cache the centered-FFT -> phase-folded equivalence plan for even H/W."""
        plan_key = (int(height), int(width), device)
        plan = self._sense_phase_cache.get(plan_key)
        if plan is None:
            ii = torch.arange(height, device=device, dtype=torch.float32).view(height, 1)
            jj = torch.arange(width, device=device, dtype=torch.float32).view(1, width)
            phase = ((((ii + jj) % 2) == 0).to(torch.float32) * 2.0 - 1.0).view(1, 1, height, width)
            sign = 1.0 if ((height // 2 + width // 2) % 2 == 0) else -1.0
            plan = (phase, sign)
            self._sense_phase_cache[plan_key] = plan
        return plan

    def resolve_chm_schedule(self, progress: float | None = None) -> dict:
        """Resolve effective CHM selection/confidence schedule for a step.

        ``progress=None`` (validation, inference) always uses the configured
        target selection policy.  During training, ``progress`` in [0, 1] maps
        to: fixed cosine Top-K before ``threshold_warmup_start_ratio``; linear
        threshold/confidence ramp until ``threshold_warmup_end_ratio``; target
        policy afterwards.
        """
        base = {
            'selection_mode': self.selection_mode,
            'similarity_type': self.similarity_type,
            'selection_threshold': (
                self.similarity_threshold if self.selection_mode == 'adaptive_threshold' else None
            ),
            'confidence_blend': 1.0 if self.use_match_confidence else 0.0,
            'effective_similarity_threshold': (
                self.similarity_threshold if self.selection_mode == 'adaptive_threshold' else None
            ),
            'stage': 'target' if self.selection_mode == 'adaptive_threshold' else 'fixed_topk',
        }
        if progress is None or not self.threshold_warmup_enabled or \
                self.selection_mode != 'adaptive_threshold':
            return base
        p = max(0.0, min(1.0, float(progress)))
        start = self.threshold_warmup_start_ratio
        end = self.threshold_warmup_end_ratio
        if p <= start:
            return {
                'selection_mode': 'fixed_topk',
                'similarity_type': 'cosine' if self.similarity_type == 'cosine' else self.similarity_type,
                'selection_threshold': None,
                'confidence_blend': 0.0,
                'effective_similarity_threshold': None,
                'stage': 'warmup_fixed_topk',
            }
        if p < end:
            frac = (p - start) / (end - start)
            thr = self.threshold_warmup_start_threshold + frac * (
                self.similarity_threshold - self.threshold_warmup_start_threshold
            )
            return {
                'selection_mode': 'adaptive_threshold',
                'similarity_type': self.similarity_type,
                'selection_threshold': float(thr),
                'confidence_blend': float(frac) if self.use_match_confidence else 0.0,
                'effective_similarity_threshold': float(thr),
                'stage': 'warmup_ramp',
            }
        return {**base, 'stage': 'target'}

    def _build_history_slots(
            self,
            snapshot: StreamingState,
            capacity: int,
            batch: int,
            device: torch.device,
            lag: int = 0,
    ):
        """Build right-aligned history slots shared by all cascades.

        ``lag > 0`` is used only by the offline wrong-history negative-control
        diagnostic: the newest ``lag`` completed frames are skipped, so only
        strictly older (stale) past frames are exposed as history.
        """
        if capacity <= 0 or snapshot is None:
            return None
        if not any(len(q) > 0 for q in snapshot.histories):
            return None
        usable_queues = [
            (queue[:-lag] if lag > 0 else queue) for queue in snapshot.histories
        ]
        if not any(len(q) > 0 for q in usable_queues):
            return None
        first = next(item.feature for q in usable_queues for item in q)
        if first.ndim != 3:
            raise ValueError(f'Stored history feature must be [C,H,W], got {tuple(first.shape)}')
        channels, height, width = first.shape
        if channels != self.bottleneck_channels:
            raise ValueError(
                f'Stored history feature has {channels} channels, expected {self.bottleneck_channels}'
            )
        dtype = first.dtype
        features: list[torch.Tensor] = []
        valids: list[torch.Tensor] = []
        for slot in range(capacity):
            feat = torch.zeros((batch, channels, height, width), dtype=dtype, device=device)
            valid = torch.zeros((batch,), dtype=torch.bool, device=device)
            for i, queue in enumerate(usable_queues):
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

    def _build_encoder_input(self, x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        """Build the normalized U-Net input with the configured representation."""
        batch = x.shape[0]
        scale_f = scale.to(torch.float32)
        if self.image_representation == 'complex_ri':
            scale_b = scale_f.view(batch, 1, 1)
            return torch.stack(
                [x.real.to(torch.float32) / scale_b, x.imag.to(torch.float32) / scale_b],
                dim=1,
            )
        mag = x.abs().to(torch.float32).unsqueeze(1)
        return mag / scale_f

    @property
    def history_is_image(self) -> bool:
        return False

    def _encoder_input_channels(self) -> int:
        return self.input_channels

    def _cascade_encoder_input(self, x, scale, slots):
        return self._build_encoder_input(x, scale)

    def _history_feature(self, x, scale):
        return self.encoder.encode_bottleneck(self._build_encoder_input(x, scale))

    @staticmethod
    def state_has_usable_history(state: StreamingState | None, lag: int = 0) -> bool:
        if state is None or not state.histories:
            return False
        return any(len(queue) - int(lag) > 0 for queue in state.histories)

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
            warmup_progress: float | None = None,
            bypass_chm: bool = False,
            history_lag: int = 0,
    ) -> tuple:
        """Reconstruct one frame given the FIFO snapshot of completed frames.

        Extra diagnostic options:
          * ``bypass_chm=True`` forces the same checkpoint to skip CHM injection
            and history writes (offline bypass diagnostic).
          * ``history_lag > 0`` skips the newest completed frames when building
            history slots (offline wrong/stale-history negative control; only
            strictly causal past frames are ever used).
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
        if not isinstance(history_lag, int) or isinstance(history_lag, bool) or history_lag < 0:
            raise ValueError(f'history_lag must be a non-negative integer, got {history_lag!r}')
        mask_f = mask_t.to(dtype=y_t.real.dtype)

        batch = y_t.shape[0]
        if isinstance(valid, (bool, int)):
            valid_list = [bool(valid)] * batch
        else:
            valid_flags = self._normalize_valid(valid, batch, y_t.device)
            valid_list = [bool(v) for v in valid_flags.detach().to('cpu').tolist()]
        seq_ids = self._normalize_sequence_ids(sequence_id, batch)
        use_history = bool(self.history_enabled and not bypass_chm)
        use_chm_effective = bool(self.use_chm and use_history)
        capacity = self.history_length if use_history else 0
        lag = int(history_lag) if use_history else 0
        store_capacity = capacity + lag if use_history else 0

        if use_history:
            if state is None:
                state = StreamingState(capacity=store_capacity)
            if state.batch_size not in (0, batch):
                raise ValueError(
                    f'State batch size {state.batch_size} does not match current batch size {batch}'
                )
            if state.capacity != store_capacity:
                raise ValueError(
                    f'State capacity {state.capacity} does not match model storage capacity '
                    f'{store_capacity} (history_length={capacity}, lag={lag})'
                )
            snapshot = state.snapshot(batch, seq_ids, capacity=store_capacity)
            slots = self._build_history_slots(
                snapshot, capacity, batch, y_t.device, lag=lag,
            )
        else:
            snapshot = StreamingState(
                capacity=self.history_length,
                histories=[[] for _ in range(batch)],
                sequence_ids=list(seq_ids),
            )
            slots = None

        height, width = y_t.shape[-2], y_t.shape[-1]
        use_fast_sense = (height % 2 == 0) and (width % 2 == 0)
        if use_fast_sense:
            # Centered ortho FFT can be expressed with (-1)^(i+j) phase factors:
            # F_c(x) = sign * phase_k * F_uncentered(phase_n * x).  Folding the
            # spatial phase into the sensitivity maps removes all fftshift rolls
            # from the hot CG normal operator (exactly equivalent for even H/W).
            phase, sign = self._get_sense_phase_plan(height, width, y_t.device)
            sens_p = phase * sens_t
            sens_conj_n = phase * sens_t.conj()
            sens_conj_adj = sens_conj_n * sign
            mask_phase = mask_f * phase
            ahy = (
                torch.fft.ifft2(y_t * mask_phase, norm=self.fft_norm) * sens_conj_adj
            ).sum(dim=-3)

            def normal_op(v: torch.Tensor) -> torch.Tensor:
                coil_images = sens_p * v.unsqueeze(-3)
                kspace = torch.fft.fft2(coil_images, norm=self.fft_norm) * mask_f
                coil_back = torch.fft.ifft2(kspace, norm=self.fft_norm)
                return (coil_back * sens_conj_n).sum(dim=-3) + CG_LAMBDA * v
        else:
            ahy = sense_adjoint(y_t, sens_t, mask_f, norm=self.fft_norm)  # [B, H, W] complex64
            sens_conj = sens_t.conj()

            def normal_op(v: torch.Tensor) -> torch.Tensor:
                coil_images = sens_t * v.unsqueeze(-3)
                kspace = fft2c(coil_images, norm=self.fft_norm) * mask_f
                coil_back = ifft2c(kspace, norm=self.fft_norm)
                return (coil_back * sens_conj).sum(dim=-3) + CG_LAMBDA * v

        # Measurement RMS scale, reduced per sample over H/W, shared by real/imag.
        scale = (
            ahy.abs().square().mean(dim=(-2, -1), keepdim=True)
            .sqrt()
            .clamp_min(1e-6)
            .detach()
            .unsqueeze(1)
            .to(torch.float32)
        )  # [B, 1, 1, 1]

        schedule = self.resolve_chm_schedule(warmup_progress)
        sel_thr = schedule['selection_threshold']
        threshold_t = (
            None if sel_thr is None else torch.tensor(
                float(sel_thr), device=y_t.device, dtype=torch.float32
            )
        )
        blend_t = torch.tensor(
            float(schedule['confidence_blend']), device=y_t.device, dtype=torch.float32
        )
        chm_kwargs = {
            'selection_mode': schedule['selection_mode'],
            'similarity_type': schedule['similarity_type'],
            'similarity_threshold': threshold_t,
            'relative_margin': self.relative_margin,
            'max_candidates': self.max_candidates,
            'temperature': self.temperature,
            'confidence_blend': blend_t,
        }
        x = ahy.to(torch.complex64)
        chm_stats_by_cascade: dict[int, dict] = {}
        last_z = x
        for k in range(self.num_cascades):
            enc_input = self._cascade_encoder_input(x, scale, slots)
            bottleneck, skips = self.encoder(enc_input)
            feat = bottleneck
            if use_chm_effective and slots is not None and k in self._chm_map:
                chm = self._chm_map[k]
                if return_diagnostics:
                    with _no_autocast(y_t.device):
                        feat, chm_stats = chm(
                            bottleneck, slots[0], slots[1], return_stats=True, **chm_kwargs,
                        )
                    chm_stats_by_cascade[k] = chm_stats
                else:
                    with _no_autocast(y_t.device):
                        feat = chm(bottleneck, slots[0], slots[1], **chm_kwargs)
            delta = self.decoders[k](feat, skips)
            with _no_autocast(y_t.device):
                if self.image_representation == 'complex_ri':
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
                        / (x.abs().to(torch.float32) + self.phase_eps)
                    ).to(torch.complex64)
                rhs = (ahy + CG_LAMBDA * z).to(torch.complex64)
                x = complex_cg(normal_op, rhs=rhs, x0=z, steps=self.cg_iterations)
                last_z = z

        if use_history and capacity > 0:
            if any(valid_list):
                # Shared encoder history write: final CG output encoded with the
                # same representation and normalization, detached, pushed once.
                with torch.no_grad():
                    final_feat = self._history_feature(x.detach(), scale)
                final_feat = final_feat.detach()
                new_state = snapshot
                for i in range(batch):
                    if valid_list[i]:
                        new_state = new_state.push_sample(
                            i, int(frame_id), seq_ids[i], final_feat[i].detach(),
                        )
            else:
                new_state = snapshot
        else:
            new_state = snapshot

        if return_diagnostics:
            with torch.no_grad():
                lin_res = relative_residual(normal_op, x, ahy + CG_LAMBDA * last_z)
                lin_res_mean_t = lin_res.float().mean()
                if self.chms is not None and len(self.chms) > 0:
                    alphas_t = torch.stack([
                        chm.alpha.detach().to(torch.float32) for chm in self.chms
                    ])
                    alpha_mean_t = alphas_t.mean()
                    alpha_std_t = alphas_t.std(unbiased=False)
                else:
                    alphas_t = None
                    alpha_mean_t = None
                    alpha_std_t = None
                gate_means = []
                gate_seconds = []
                for st in chm_stats_by_cascade.values():
                    gm = st.get('gate_mean')
                    gs = st.get('gate_std')
                    if gm is not None and gs is not None:
                        gm = gm.detach().to(torch.float32)
                        gs = gs.detach().to(torch.float32)
                        gate_means.append(gm)
                        gate_seconds.append(gm.square() + gs.square())
                if gate_means:
                    gm_stack = torch.stack(gate_means)
                    gs_stack = torch.stack(gate_seconds)
                    gate_mean_t = gm_stack.mean()
                    gate_var_t = (gs_stack.mean() - gate_mean_t.square()).clamp_min(0.0)
                    gate_std_t = gate_var_t.sqrt()
                else:
                    gate_mean_t = None
                    gate_std_t = None
                # Gather all legacy diagnostic scalars in one GPU->CPU transfer.
                scalar_parts = [lin_res_mean_t.reshape(1)]
                if gate_mean_t is not None:
                    scalar_parts.extend([gate_mean_t.reshape(1), gate_std_t.reshape(1)])
                if alpha_mean_t is not None:
                    scalar_parts.extend([alpha_mean_t.reshape(1), alpha_std_t.reshape(1)])
                if alphas_t is not None:
                    scalar_parts.append(alphas_t.reshape(-1))
                scalar_vals = torch.cat(scalar_parts).detach().to('cpu').tolist()
                pos = 0
                lin_res_mean = float(scalar_vals[pos]); pos += 1
                if gate_mean_t is not None:
                    gate_mean = float(scalar_vals[pos]); gate_std = float(scalar_vals[pos + 1]); pos += 2
                else:
                    gate_mean = None; gate_std = None
                if alpha_mean_t is not None:
                    alpha_mean = float(scalar_vals[pos]); alpha_std = float(scalar_vals[pos + 1]); pos += 2
                else:
                    alpha_mean = None; alpha_std = None
                if alphas_t is not None:
                    n_alpha = int(alphas_t.numel())
                    gate_alpha = [float(v) for v in scalar_vals[pos:pos + n_alpha]]
                    pos += n_alpha
                else:
                    gate_alpha = []
            aggregated: dict[str, object] = {}
            cascade_stats: dict[str, dict] = {}
            for k, st in chm_stats_by_cascade.items():
                entry = {}
                for key in _CHM_STAT_KEYS + ('gate_mean', 'gate_std'):
                    value = st.get(key)
                    entry[key] = (
                        None if value is None else value.detach().to(torch.float32)
                    )
                entry['effective_similarity_threshold'] = schedule['effective_similarity_threshold']
                cascade_stats[str(k)] = entry
            for key in _CHM_STAT_KEYS:
                vals = [st.get(key) for st in chm_stats_by_cascade.values() if st.get(key) is not None]
                if vals:
                    aggregated[key] = torch.stack(
                        [v.detach().to(torch.float32) for v in vals]
                    ).mean()
                else:
                    aggregated[key] = None
            diag = {
                'linear_system_relative_residual': lin_res,
                'linear_system_relative_residual_mean': lin_res_mean,
                'gate_mean': gate_mean,
                'gate_std': gate_std,
                'alpha_mean': alpha_mean,
                'alpha_std': alpha_std,
                'gate_alpha': gate_alpha,
                'effective_similarity_threshold': schedule['effective_similarity_threshold'],
                'chm_stage': schedule['stage'],
                'warmup_progress': None if warmup_progress is None else float(warmup_progress),
                'chm_cascade_stats': cascade_stats,
                **aggregated,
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
            warmup_progress: float | None = None,
    ) -> torch.Tensor:
        """Reconstruct a full sequence strictly in causal order via repeated `step`."""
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
                warmup_progress=warmup_progress,
            )
            outputs.append(x_t)
        return torch.stack(outputs, dim=1)
