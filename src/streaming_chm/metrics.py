"""Magnitude-domain metrics for streaming reconstruction evaluation."""

from __future__ import annotations

import torch
from torchmetrics.functional.image import structural_similarity_index_measure as _ssim


@torch.no_grad()
def per_frame_metrics(pred_complex: torch.Tensor, target_mag: torch.Tensor) -> dict[str, torch.Tensor]:
    """Compute per-frame L1 / PSNR / SSIM / NRMSE for [B, T, H, W] predictions.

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
        ssim_vals.append(_ssim(
            flat_pred[i:i + 1].to(torch.float64), flat_tgt[i:i + 1].to(torch.float64),
            data_range=flat_range[i].to(torch.float64), gaussian_kernel=False, kernel_size=7,
        ).squeeze())
    ssim = torch.stack(ssim_vals).to(pred.dtype).reshape(pred.shape[0], pred.shape[1])
    return {'mag_l1': l1, 'psnr': psnr, 'ssim': ssim, 'nrmse': nrmse}


@torch.no_grad()
def summarize_metrics(pred_complex: torch.Tensor, target_mag: torch.Tensor, valid_mask: torch.Tensor | None = None) -> dict[str, float]:
    metrics = per_frame_metrics(pred_complex, target_mag)
    out: dict[str, float] = {}
    for name, values in metrics.items():
        if valid_mask is not None:
            valid = valid_mask.to(device=values.device, dtype=values.dtype)
            out[name] = float((values * valid).sum() / valid.sum().clamp_min(1))
        else:
            out[name] = float(values.mean())
    return out
