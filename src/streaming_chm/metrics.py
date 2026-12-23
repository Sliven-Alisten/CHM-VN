"""Magnitude-domain metrics for streaming reconstruction evaluation."""

from __future__ import annotations

import torch
from torchmetrics.functional.image import structural_similarity_index_measure as _ssim

SSIM_KERNEL_SIZE = 7


def ssim_index(pred_mag: torch.Tensor, target_mag: torch.Tensor, data_range: float) -> torch.Tensor:
    """Differentiable 7x7 uniform-window SSIM for [N, 1, H, W] magnitude frames.

    Small images are explicitly rejected so the same legal 7x7 uniform window
    is used consistently by training loss and evaluation metrics.
    """
    if pred_mag.ndim != 4 or pred_mag.shape[1] != 1:
        raise ValueError(f'ssim_index expects [N,1,H,W], got {tuple(pred_mag.shape)}')
    if pred_mag.shape != target_mag.shape:
        raise ValueError(f'SSIM shape mismatch: {tuple(pred_mag.shape)} vs {tuple(target_mag.shape)}')
    if pred_mag.shape[-2] < SSIM_KERNEL_SIZE or pred_mag.shape[-1] < SSIM_KERNEL_SIZE:
        raise ValueError(
            f'SSIM with 7x7 uniform window requires H,W >= 7, got {tuple(pred_mag.shape[-2:])}'
        )
    return _ssim(
        pred_mag, target_mag, data_range=data_range, gaussian_kernel=False,
        kernel_size=SSIM_KERNEL_SIZE, reduction='none',
    )


@torch.no_grad()
def per_frame_metrics(pred_complex: torch.Tensor, target_mag: torch.Tensor) -> dict[str, torch.Tensor]:
    """Compute per-frame L1 / PSNR / SSIM / NRMSE for [B, T, H, W] predictions.

    Existing evaluation protocol: PSNR and SSIM use each frame's target max as
    data_range while predictions/targets remain in physical magnitude units.
    Returns dict of tensors with leading shape [B, T].
    """
    pred = pred_complex.abs().float()
    tgt = target_mag.float()
    if pred.shape != tgt.shape:
        raise ValueError(f'pred shape {tuple(pred.shape)} != target {tuple(tgt.shape)}')
    eps = 1e-12
    l1 = (pred - tgt).abs().mean(dim=(-2, -1))
    mse = (pred - tgt).pow(2).mean(dim=(-2, -1))
    nrmse = (pred - tgt).pow(2).sum(dim=(-2, -1)).sqrt() / (tgt.pow(2).sum(dim=(-2, -1)).sqrt() + eps)
    maxval = tgt.flatten(-2).amax(dim=-1).clamp_min(eps)
    psnr = 20.0 * torch.log10(maxval) - 10.0 * torch.log10(mse + eps)

    flat_pred = pred.flatten(0, 1)[:, None]  # [B*T, 1, H, W]
    flat_tgt = tgt.flatten(0, 1)[:, None]
    flat_range = maxval.flatten(0, 1)
    ssim_vals = []
    for i in range(flat_pred.shape[0]):
        ssim_vals.append(ssim_index(
            flat_pred[i:i + 1].to(torch.float64), flat_tgt[i:i + 1].to(torch.float64),
            data_range=float(flat_range[i].to(torch.float64)),
        ).squeeze())
    ssim = torch.stack(ssim_vals).to(pred.dtype).reshape(pred.shape[0], pred.shape[1])
    return {'mag_l1': l1, 'psnr': psnr, 'ssim': ssim, 'nrmse': nrmse}


@torch.no_grad()
def summarize_metrics(
        pred_complex: torch.Tensor,
        target_mag: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
) -> dict[str, float]:
    """Equal-frame average of metrics over valid frames."""
    metrics = per_frame_metrics(pred_complex, target_mag)
    out: dict[str, float] = {}
    for name, values in metrics.items():
        if valid_mask is not None:
            valid = valid_mask.to(device=values.device, dtype=values.dtype)
            if valid.shape != values.shape:
                raise ValueError(f'valid_mask shape {tuple(valid.shape)} != metrics shape {tuple(values.shape)}')
            out[name] = float((values * valid).sum() / valid.sum().clamp_min(1))
        else:
            out[name] = float(values.mean())
    return out
