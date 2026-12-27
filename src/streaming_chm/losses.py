"""Training supervision losses and physical data-consistency diagnostics.

Default total loss:
    L = 0.8 * L1_norm + 0.2 * SSIM_loss + lambda_dc * L_DC
        + lambda_grad * Gradient_Loss
where:
  * predictions and targets are both normalized per frame by that frame's GT
    maximum (clamped at eps); GT scale is used only for supervision/evaluation
    and never enters the model;
  * L1 and SSIM are equal-weighted averages over valid frames;
  * SSIM uses a differentiable 7x7 uniform window with data_range=1;
  * L_DC is the equal-frame average of ||A_t x_t - y_t||_2^2 /
    (||y_t||_2^2 + eps) computed in physical scale;
  * kspace_residual is a separately reported global energy-weighted residual
    sum(||A_t x_t - y_t||^2) / (sum(||y_t||^2) + eps), not mixed with L_DC.
"""

from __future__ import annotations

import torch

from .fft_sense import sense_forward
from .metrics import ssim_index


def per_frame_magnitude_l1(
        pred_complex: torch.Tensor,
        target_mag: torch.Tensor,
        eps: float = 1e-8,
) -> torch.Tensor:
    """Per-frame normalized magnitude L1: both pred and target divided by GT max."""
    pred_mag = pred_complex.abs()
    if pred_mag.shape != target_mag.shape:
        raise ValueError(f'pred magnitude shape {tuple(pred_mag.shape)} != target {tuple(target_mag.shape)}')
    scale = target_mag.flatten(-2).amax(dim=-1).clamp_min(eps)
    pred_norm = pred_mag / scale.unsqueeze(-1).unsqueeze(-1)
    target_norm = target_mag / scale.unsqueeze(-1).unsqueeze(-1)
    return (pred_norm - target_norm).abs().mean(dim=(-2, -1))


def magnitude_l1_loss(
        pred_complex: torch.Tensor,
        target_mag: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Equal-frame average of normalized magnitude L1 over valid frames."""
    per_frame = per_frame_magnitude_l1(pred_complex, target_mag)
    if valid_mask is None:
        return per_frame.mean()
    valid = valid_mask.to(device=per_frame.device, dtype=torch.bool)
    if valid.shape != per_frame.shape:
        raise ValueError(f'valid_mask shape {tuple(valid.shape)} != per-frame shape {tuple(per_frame.shape)}')
    denom = valid.sum().clamp_min(1)
    return (per_frame * valid.to(per_frame.dtype)).sum() / denom


def per_frame_gradient_l1(
        pred_complex: torch.Tensor,
        target_mag: torch.Tensor,
        eps: float = 1e-8,
) -> torch.Tensor:
    """Per-frame normalized gradient L1: |dx(pred)-dx(gt)| + |dy(pred)-dy(gt)|.

    Uses the same per-frame GT-max normalization as the L1/SSIM image losses.
    Returns tensor with leading shape of pred_complex (leading dims preserved).
    """
    pred_mag = pred_complex.abs()
    if pred_mag.shape != target_mag.shape:
        raise ValueError(f'pred magnitude shape {tuple(pred_mag.shape)} != target {tuple(target_mag.shape)}')
    scale = target_mag.flatten(-2).amax(dim=-1).clamp_min(eps)
    pred_norm = pred_mag / scale.unsqueeze(-1).unsqueeze(-1)
    target_norm = target_mag / scale.unsqueeze(-1).unsqueeze(-1)
    if pred_norm.shape[-2] > 1:
        dy_pred = pred_norm[..., 1:, :] - pred_norm[..., :-1, :]
        dy_tgt = target_norm[..., 1:, :] - target_norm[..., :-1, :]
        dy = (dy_pred - dy_tgt).abs().mean(dim=(-2, -1))
    else:
        dy = torch.zeros_like(scale)
    if pred_norm.shape[-1] > 1:
        dx_pred = pred_norm[..., :, 1:] - pred_norm[..., :, :-1]
        dx_tgt = target_norm[..., :, 1:] - target_norm[..., :, :-1]
        dx = (dx_pred - dx_tgt).abs().mean(dim=(-2, -1))
    else:
        dx = torch.zeros_like(scale)
    return dx + dy


def gradient_l1_loss(
        pred_complex: torch.Tensor,
        target_mag: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Equal-frame average of normalized gradient L1 over valid frames."""
    per_frame = per_frame_gradient_l1(pred_complex, target_mag)
    if valid_mask is None:
        return per_frame.mean()
    valid = valid_mask.to(device=per_frame.device, dtype=torch.bool)
    if valid.shape != per_frame.shape:
        raise ValueError(f'valid_mask shape {tuple(valid.shape)} != per-frame shape {tuple(per_frame.shape)}')
    denom = valid.sum().clamp_min(1)
    return (per_frame * valid.to(per_frame.dtype)).sum() / denom


def per_frame_ssim(
        pred_complex: torch.Tensor,
        target_mag: torch.Tensor,
        eps: float = 1e-8,
) -> torch.Tensor:
    """Per-frame SSIM with both images normalized by per-frame GT max, data_range=1."""
    pred_mag = pred_complex.abs()
    if pred_mag.shape != target_mag.shape:
        raise ValueError(f'pred magnitude shape {tuple(pred_mag.shape)} != target {tuple(target_mag.shape)}')
    if pred_mag.ndim < 3:
        raise ValueError(f'Expected at least [..., H, W], got {tuple(pred_mag.shape)}')
    leading = pred_mag.shape[:-2]
    h, w = pred_mag.shape[-2:]
    scale = target_mag.flatten(-2).amax(dim=-1).clamp_min(eps)
    pred_norm = (pred_mag / scale.unsqueeze(-1).unsqueeze(-1)).reshape(-1, 1, h, w)
    target_norm = (target_mag / scale.unsqueeze(-1).unsqueeze(-1)).reshape(-1, 1, h, w)
    sim = ssim_index(pred_norm.float(), target_norm.float(), data_range=1.0)
    return sim.reshape(*leading)


def ssim_loss(
        pred_complex: torch.Tensor,
        target_mag: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Equal-frame average of (1 - SSIM) over valid frames."""
    per_frame = 1.0 - per_frame_ssim(pred_complex, target_mag)
    if valid_mask is None:
        return per_frame.mean()
    valid = valid_mask.to(device=per_frame.device, dtype=torch.bool)
    if valid.shape != per_frame.shape:
        raise ValueError(f'valid_mask shape {tuple(valid.shape)} != per-frame shape {tuple(per_frame.shape)}')
    denom = valid.sum().clamp_min(1)
    return (per_frame * valid.to(per_frame.dtype)).sum() / denom


def per_frame_dc_terms(
        pred_complex: torch.Tensor,
        y_meas: torch.Tensor,
        mask: torch.Tensor,
        sens: torch.Tensor,
        fft_norm: str = 'ortho',
        eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-frame physical-scale DC residual ratio and energy terms.

    Returns (ratio, residual_energy, measured_energy), each with the leading
    batch/frame shape of pred_complex (no channel/spatial dims):
        ratio = ||A_t x_t - y_t||_2^2 / (||y_t||_2^2 + eps)
    """
    ax = sense_forward(pred_complex, sens, mask, norm=fft_norm)
    diff_sq = (ax - y_meas).abs().pow(2).sum(dim=(-3, -2, -1))
    y_sq = y_meas.abs().pow(2).sum(dim=(-3, -2, -1))
    ratio = diff_sq / (y_sq + eps)
    return ratio, diff_sq, y_sq


def per_frame_dc_loss(
        pred_complex: torch.Tensor,
        y_meas: torch.Tensor,
        mask: torch.Tensor,
        sens: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        fft_norm: str = 'ortho',
) -> torch.Tensor:
    """Equal-frame average physical-scale DC loss over valid frames."""
    ratio, _, _ = per_frame_dc_terms(pred_complex, y_meas, mask, sens, fft_norm=fft_norm)
    if valid_mask is None:
        return ratio.mean()
    valid = valid_mask.to(device=ratio.device, dtype=torch.bool)
    if valid.shape != ratio.shape:
        raise ValueError(f'valid_mask shape {tuple(valid.shape)} != per-frame shape {tuple(ratio.shape)}')
    denom = valid.sum().clamp_min(1)
    return (ratio * valid.to(ratio.dtype)).sum() / denom


def kspace_residual_terms(
        pred_complex: torch.Tensor,
        y_meas: torch.Tensor,
        mask: torch.Tensor,
        sens: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        fft_norm: str = 'ortho',
        eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Global energy-weighted measurement residual and per-frame energy terms.

    Returns (ratio, diff_sq, y_sq) where
        ratio = sum_valid ||A_t x_t - y_t||^2 / (sum_valid ||y_t||^2 + eps).
    """
    ax = sense_forward(pred_complex, sens, mask, norm=fft_norm)
    diff_sq = (ax - y_meas).abs().pow(2).sum(dim=(-3, -2, -1))
    y_sq = y_meas.abs().pow(2).sum(dim=(-3, -2, -1))
    if valid_mask is not None:
        valid = valid_mask.to(device=diff_sq.device, dtype=diff_sq.dtype)
        if valid.shape != diff_sq.shape:
            raise ValueError(f'valid_mask shape {tuple(valid.shape)} != per-frame shape {tuple(diff_sq.shape)}')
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
        l1_weight: float = 0.8,
        ssim_weight: float = 0.2,
        lambda_dc: float = 1.0,
        lambda_grad: float = 0.0,
        fft_norm: str = 'ortho',
        eps: float = 1e-12,
) -> dict[str, torch.Tensor]:
    """Combined streaming loss with equal valid-frame averaging.

    `pred_complex` is the physical-scale reconstruction [B, T, H, W] (or
    [B, H, W]); GT scale only normalizes L1/SSIM supervision.  DC is evaluated
    in physical scale with the fixed FFT normalization.  `lambda_dc=0` removes
    only the explicit DC loss term; it does not change the fixed CG lambda.
    """
    for name, value in (
        ('l1_weight', l1_weight), ('ssim_weight', ssim_weight),
        ('lambda_dc', lambda_dc), ('lambda_grad', lambda_grad),
    ):
        if value < 0:
            raise ValueError(f'{name} must be >= 0, got {value}')

    l1_loss = magnitude_l1_loss(pred_complex, target_mag, valid_mask=valid_mask)
    ssim_l = ssim_loss(pred_complex, target_mag, valid_mask=valid_mask)
    grad_l = gradient_l1_loss(pred_complex, target_mag, valid_mask=valid_mask)
    ratio, diff_sq, y_sq = per_frame_dc_terms(pred_complex, y_meas, mask, sens, fft_norm=fft_norm, eps=eps)
    if valid_mask is not None:
        valid = valid_mask.to(device=ratio.device, dtype=torch.bool)
        if valid.shape != ratio.shape:
            raise ValueError(f'valid_mask shape {tuple(valid.shape)} != per-frame shape {tuple(ratio.shape)}')
        dc_loss = (ratio * valid.to(ratio.dtype)).sum() / valid.sum().clamp_min(1)
        diff_valid = diff_sq * valid.to(diff_sq.dtype)
        y_valid = y_sq * valid.to(y_sq.dtype)
    else:
        dc_loss = ratio.mean()
        diff_valid = diff_sq
        y_valid = y_sq

    residual_energy = diff_valid.detach().sum()
    measured_energy = y_valid.detach().sum()
    kspace_residual = residual_energy / (measured_energy + eps)

    weighted_l1 = l1_weight * l1_loss
    weighted_ssim = ssim_weight * ssim_l
    weighted_dc = lambda_dc * dc_loss
    weighted_grad = lambda_grad * grad_l
    total_loss = weighted_l1 + weighted_ssim + weighted_dc + weighted_grad
    return {
        'l1_loss': l1_loss,
        'ssim_loss': ssim_l,
        'dc_loss': dc_loss,
        'gradient_loss': grad_l,
        'weighted_l1_loss': weighted_l1,
        'weighted_ssim_loss': weighted_ssim,
        'weighted_dc_loss': weighted_dc,
        'weighted_gradient_loss': weighted_grad,
        'total_loss': total_loss,
        'kspace_residual': kspace_residual,
        'residual_energy': residual_energy,
        'measured_energy': measured_energy,
    }
