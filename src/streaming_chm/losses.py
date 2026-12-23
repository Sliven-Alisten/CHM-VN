"""Training loss and physical consistency monitoring for StreamingCHM."""

from __future__ import annotations

import torch

from .fft_sense import sense_forward


def per_frame_magnitude_l1(
        pred_complex: torch.Tensor,
        target_mag: torch.Tensor,
        normalize: bool = True,
        eps: float = 1e-8,
) -> torch.Tensor:
    """L1 between |pred| and target magnitude, per frame [..., H, W] -> [...].

    With normalize=True each frame is divided by its own target max, matching the
    CineVN `normalize_for_loss` convention while keeping the model input unnormalized.
    """
    pred_mag = pred_complex.abs()
    if pred_mag.shape != target_mag.shape:
        raise ValueError(f'pred magnitude shape {tuple(pred_mag.shape)} != target {tuple(target_mag.shape)}')
    if normalize:
        scale = target_mag.flatten(-2).amax(dim=-1).clamp_min(eps)
        pred_mag = pred_mag / scale[..., None, None]
        target_mag = target_mag / scale[..., None, None]
    return (pred_mag - target_mag).abs().mean(dim=(-2, -1))


def magnitude_l1_loss(
        pred_complex: torch.Tensor,
        target_mag: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        normalize: bool = True,
) -> torch.Tensor:
    """Supervised magnitude L1 averaged over valid frames.

    pred_complex [B, T, H, W] (or [B, H, W]), target_mag same shape without complex.
    valid_mask [B, T] excludes padded/invalid frames.
    """
    per_frame = per_frame_magnitude_l1(pred_complex, target_mag, normalize=normalize)
    if valid_mask is not None:
        valid = valid_mask.to(device=per_frame.device, dtype=torch.bool)
        if valid.shape != per_frame.shape:
            raise ValueError(f'valid_mask shape {tuple(valid.shape)} != per-frame shape {tuple(per_frame.shape)}')
        denom = valid.sum().clamp_min(1)
        return (per_frame * valid.to(per_frame.dtype)).sum() / denom
    return per_frame.mean()


def kspace_residual_terms(
        pred_complex: torch.Tensor,
        y_meas: torch.Tensor,
        mask: torch.Tensor,
        sens: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        fft_norm: str = 'ortho',
        eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-frame squared residual and measurement energy, plus normalized residual.

    pred_complex [B, T, H, W] (or [B, H, W]); y_meas/sens [..., C, H, W]; mask [...].
    Returns:
        (normalized_residual, residual_sq_per_frame, y_sq_per_frame)
        normalized_residual = sum_t ||A x_t - y_t||^2 / (sum_t ||y_t||^2 + eps)
        over valid frames.
    """
    ax = sense_forward(pred_complex, sens, mask, norm=fft_norm)
    diff_sq = (ax - y_meas).abs().pow(2).sum(dim=(-3, -2, -1))
    y_sq = y_meas.abs().pow(2).sum(dim=(-3, -2, -1))
    if valid_mask is not None:
        valid = valid_mask.to(device=diff_sq.device, dtype=diff_sq.dtype)
        diff_sq = diff_sq * valid
        y_sq = y_sq * valid
    ratio = diff_sq.sum() / (y_sq.sum() + eps)
    return ratio, diff_sq, y_sq


def streaming_chm_loss(
        pred_complex: torch.Tensor,
        target_mag: torch.Tensor,
        y_meas: torch.Tensor,
        mask: torch.Tensor,
        sens: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        normalize_for_loss: bool = True,
        lambda_dc: float = 0.1,
        fft_norm: str = 'ortho',
) -> dict[str, torch.Tensor]:
    """Combined training loss: normalized magnitude L1 + weighted k-space DC loss.

    `pred_complex` must be the raw complex prediction (not magnitude-normalized) so the
    k-space residual shares the physical scale and FFT normalization of `y_meas`.
    The DC term reuses `kspace_residual_terms`, which only evaluates sampled k-space
    positions through `sense_forward` and excludes padded frames via `valid_mask`.

    Returns:
        Dict with graph-connected tensors: mag_loss, dc_loss, weighted_dc_loss, total_loss.
    """
    if lambda_dc < 0:
        raise ValueError(f'lambda_dc must be >= 0, got {lambda_dc}')
    mag_loss = magnitude_l1_loss(
        pred_complex, target_mag, valid_mask=valid_mask, normalize=normalize_for_loss,
    )
    dc_loss, _, _ = kspace_residual_terms(
        pred_complex, y_meas, mask, sens, valid_mask=valid_mask, fft_norm=fft_norm,
    )
    weighted_dc_loss = lambda_dc * dc_loss
    total_loss = mag_loss + weighted_dc_loss
    return {
        'mag_loss': mag_loss,
        'dc_loss': dc_loss,
        'weighted_dc_loss': weighted_dc_loss,
        'total_loss': total_loss,
    }
