"""StreamingCHM: causal per-frame MRI reconstruction with bottleneck CHM + CG DC."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cg import complex_cg
from .chm import CausalHistoryModel
from .fft_sense import estimate_sens_from_kspace, sense_adjoint, sense_forward
from .history import StreamingState
from .unet import SingleChannelDecoder, SingleChannelEncoder


class StreamingCHM(nn.Module):
    """Causal streaming reconstruction model described in README.

    Each Cascade:
      1. magnitude |x_t^k| -> historyless single-channel U-Net encoder (Stem 1->16,
         Down1 16->24, Down2 24->32, 32-channel bottleneck)
      2. bottleneck feature F_t^k -> cascade-specific CHM_k reading past
         bottleneck features of the same cascade from a FIFO queue
      3. decoder -> single-channel delta magnitude -> phase-preserving complex z_t^k
      4. Complex CG solve (A^H A + lambda_k I) u = A^H y_t + lambda_k z_t^k, u0 = z_t^k

    All cascades of one frame read the same FIFO snapshot; the completed frame
    (K detached bottleneck features) is pushed exactly once after the last cascade.
    """

    BOTTLENECK_CHANNELS = 32

    def __init__(
            self,
            num_cascades: int = 10,
            cg_iterations: int = 3,
            history_length: int = 2,
            use_chm: bool = True,
            input_channels: int = 1,
            output_channels: int = 1,
            patch_size: int = 8,
            search_window: int = 5,
            topk: int = 5,
            chm_position: str = 'bottleneck',
            share_chm_across_cascades: bool = False,
            lambda_init: float = 0.1,
            fft_norm: str = 'ortho',
            chm_heads: int = 4,
            share_encoder: bool = True,
            use_state_align: bool = True,
            use_fhr: bool = True,
            lambda_eps: float = 1e-4,
            phase_eps: float = 1e-8,
    ):
        super().__init__()
        if num_cascades < 1:
            raise ValueError(f'num_cascades must be >= 1, got {num_cascades}')
        if cg_iterations < 0:
            raise ValueError(f'cg_iterations must be >= 0, got {cg_iterations}')
        if history_length < 0:
            raise ValueError(f'history_length must be >= 0, got {history_length}')
        if input_channels != 1:
            raise ValueError('input_channels must be 1: U-Net consumes current-frame magnitude only')
        if output_channels != 1:
            raise ValueError('output_channels must be 1: U-Net predicts a single-channel delta magnitude')
        if chm_position.lower() != 'bottleneck':
            raise ValueError("chm_position must be 'bottleneck' (CHM is placed only at the bottleneck)")
        if share_chm_across_cascades:
            raise ValueError('share_chm_across_cascades=True is not allowed: every Cascade owns an independent CHM')
        if use_chm and history_length == 0:
            raise ValueError('history_length must be positive when use_chm=True')
        if lambda_init <= lambda_eps:
            raise ValueError(f'lambda_init ({lambda_init}) must be greater than lambda_eps ({lambda_eps})')
        if fft_norm not in ('ortho', 'backward', 'forward'):
            raise ValueError(f'Unsupported fft_norm: {fft_norm}')

        self.num_cascades = num_cascades
        self.cg_iterations = cg_iterations
        self.history_length = history_length
        self.use_chm = use_chm
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.patch_size = patch_size
        self.search_window = search_window
        self.topk = topk
        self.chm_position = chm_position.lower()
        self.lambda_init = lambda_init
        self.fft_norm = fft_norm
        self.chm_heads = chm_heads
        self.share_encoder = share_encoder
        self.use_state_align = use_state_align
        self.use_fhr = use_fhr
        self.lambda_eps = lambda_eps
        self.phase_eps = phase_eps

        # U-Net encoders (optionally shared; historyless, single-channel input)
        n_encoders = 1 if share_encoder else num_cascades
        self.encoders = nn.ModuleList([SingleChannelEncoder() for _ in range(n_encoders)])
        # Decoders are independent per cascade
        self.decoders = nn.ModuleList([SingleChannelDecoder() for _ in range(num_cascades)])

        # CHMs: strictly independent per cascade
        if use_chm:
            self.chms: nn.ModuleList | None = nn.ModuleList([
                CausalHistoryModel(
                    dim=self.BOTTLENECK_CHANNELS,
                    patch_size=patch_size,
                    search_window=search_window,
                    topk=topk,
                    history_length=max(history_length, 1),
                    num_heads=chm_heads,
                    use_state_align=use_state_align,
                    use_fhr=use_fhr,
                )
                for _ in range(num_cascades)
            ])
        else:
            self.chms = None

        # Data-consistency weights lambda_k = softplus(rho_k) + eps, independent per cascade
        target = lambda_init - lambda_eps
        rho_init = math.log(math.expm1(target))
        self.rho = nn.ParameterList([
            nn.Parameter(torch.full((), float(rho_init))) for _ in range(num_cascades)
        ])

    def dc_weights(self) -> list[torch.Tensor]:
        """Current positive data-consistency weights lambda_k (one per cascade)."""
        return [F.softplus(rho) + self.lambda_eps for rho in self.rho]

    def _encoder(self, cascade_idx: int) -> SingleChannelEncoder:
        return self.encoders[0 if self.share_encoder else cascade_idx]

    def _sense_normal_op(self, v: torch.Tensor, sens_t: torch.Tensor, mask_t: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
        return sense_adjoint(
            sense_forward(v, sens_t, mask_t, norm=self.fft_norm), sens_t, mask_t, norm=self.fft_norm,
        ) + lam * v

    def step(
            self,
            y_t: torch.Tensor,
            mask_t: torch.Tensor,
            sens_t: torch.Tensor,
            state: StreamingState | None = None,
            frame_id: int = 0,
            valid: bool = True,
            sequence_id: int = 0,
    ) -> tuple[torch.Tensor, StreamingState]:
        """Reconstruct one frame given the FIFO snapshot of completed frames.

        Args:
            y_t: Measured k-space [B, C, H, W] complex.
            mask_t: Sampling mask [B, 1, H, W] or broadcastable [B, C, H, W].
            sens_t: Coil sensitivity maps [B, C, H, W] complex.
            state: FIFO history state (read-only snapshot; not mutated).
            frame_id: Frame index in the sequence.
            valid: Padded/invalid frames are computed but never pushed into the FIFO.
            sequence_id: Sequence/volume identifier; changing it clears history.

        Returns:
            (x_t, new_state): complex image [B, H, W] and updated FIFO state.
        """
        if y_t.ndim != 4 or not torch.is_complex(y_t):
            raise ValueError(f'y_t must be complex [B, C, H, W], got {tuple(y_t.shape)} dtype={y_t.dtype}')
        if not torch.is_complex(sens_t) or sens_t.shape != y_t.shape:
            raise ValueError('sens_t must be complex with the same [B, C, H, W] shape as y_t')
        if mask_t.ndim == 5:
            raise ValueError('mask_t should be [B, 1, H, W] for a single frame')
        if mask_t.is_complex():
            raise TypeError('mask_t must be real-valued')
        if mask_t.shape[-2:] != y_t.shape[-2:]:
            raise ValueError(f'mask spatial shape {tuple(mask_t.shape)} does not match y_t {tuple(y_t.shape)}')

        if state is None:
            state = StreamingState(capacity=self.history_length, sequence_id=sequence_id)
        # Read-only snapshot for this frame; sequence switches clear history.
        snapshot = state.start_sequence(sequence_id, capacity=self.history_length)

        seq_id = 0 if sequence_id is None else sequence_id
        ahy = sense_adjoint(y_t, sens_t, mask_t, norm=self.fft_norm)  # [B, H, W]
        x = ahy
        current_features: list[torch.Tensor] = []

        for k in range(self.num_cascades):
            mag = x.abs().unsqueeze(1)  # [B, 1, H, W]
            encoder = self._encoder(k)
            bottleneck, skips = encoder(mag)
            current_features.append(bottleneck)

            fused = bottleneck
            if self.use_chm and len(snapshot.items) > 0:
                history_k = snapshot.history_for_cascade(k)
                fused = self.chms[k](bottleneck, history_k)  # type: ignore[index]

            delta_mag = self.decoders[k](fused, skips)  # [B, 1, H, W]
            mag_z = (mag + delta_mag).clamp_min(0.0)
            z = mag_z[:, 0] * x / (x.abs() + self.phase_eps)

            lam = F.softplus(self.rho[k]) + self.lambda_eps
            rhs = ahy + lam * z
            x = complex_cg(
                lambda v: self._sense_normal_op(v, sens_t, mask_t, lam),
                rhs=rhs,
                x0=z,
                steps=self.cg_iterations,
            )

        if valid:
            new_state = snapshot.push(
                frame_id=frame_id,
                sequence_id=seq_id,
                features=[feat.detach() for feat in current_features],
                capacity=self.history_length,
            )
        else:
            new_state = snapshot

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
            y: [B, T, C, H, W] complex measured k-space.
            mask: [B, T, 1, H, W] or [B, T, H, W] real sampling mask.
            sens: [B, T, C, H, W] complex coil sensitivities.
            sequence_id: Sequence identifier (scalar or per-batch list/tensor).
            valid_mask: Optional bool [B, T]; invalid frames do not enter the FIFO.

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
            valid_mask = valid_mask.to(device=y.device, dtype=torch.bool)
            if valid_mask.shape != (b, t):
                raise ValueError(f'valid_mask must be [B, T]={(b, t)}, got {tuple(valid_mask.shape)}')

        if isinstance(sequence_id, int):
            seq_ids = [sequence_id] * b
        elif isinstance(sequence_id, torch.Tensor):
            seq_ids = [int(v) for v in sequence_id.reshape(-1).tolist()]
        else:
            seq_ids = [int(v) for v in sequence_id]
            if len(seq_ids) != b:
                raise ValueError('sequence_id list length must equal batch size')

        outputs = []
        for bi in range(b):
            state = StreamingState(capacity=self.history_length, sequence_id=None)
            frames = []
            for ti in range(t):
                x_t, state = self.step(
                    y_t=y[bi:bi + 1, ti],
                    mask_t=mask[bi:bi + 1, ti],
                    sens_t=sens[bi:bi + 1, ti],
                    state=state,
                    frame_id=ti,
                    valid=bool(valid_mask[bi, ti].item()),
                    sequence_id=seq_ids[bi],
                )
                frames.append(x_t[0])
            outputs.append(torch.stack(frames, dim=0))
        return torch.stack(outputs, dim=0)

    @torch.no_grad()
    def reconstruct_with_sens_estimation(
            self,
            y: torch.Tensor,
            mask: torch.Tensor,
            sens: torch.Tensor | None = None,
            sequence_id: int = 0,
            valid_mask: torch.Tensor | None = None,
            calib_lines: int | None = 16,
            smooth_sigma: float = 2.0,
            sens_eps: float = 1e-6,
    ) -> torch.Tensor:
        """Inference helper; estimates sensitivities from measured data if not provided."""
        if sens is None:
            # vectorised over [B, T] leading dims; mask [B, T, 1, H, W]
            m = mask.unsqueeze(2) if mask.ndim == 4 else mask
            sens = estimate_sens_from_kspace(
                y, m[:, :, 0:1], calib_lines=calib_lines, smooth_sigma=smooth_sigma, eps=sens_eps,
            )
        return self.forward_sequence(y, mask, sens, sequence_id=sequence_id, valid_mask=valid_mask)
