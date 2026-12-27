"""Magnitude-domain metrics for streaming reconstruction evaluation."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

SSIM_KERNEL_SIZE = 7
HFEN_LOG_KERNEL_SIZE = 15
HFEN_LOG_SIGMA = 1.5
HFEN_LOG_NORMALIZATION = 'zero_mean_l1'
HFEN_FILTER_SPEC = {
    'filter': 'Laplacian of Gaussian (LoG)',
    'kernel_size': HFEN_LOG_KERNEL_SIZE,
    'sigma': HFEN_LOG_SIGMA,
    'normalization': HFEN_LOG_NORMALIZATION,
    'zero_padding': True,
}

_LOG_KERNEL_CACHE: dict = {}
_SSIM_KERNEL_CACHE: dict = {}


def _ssim_kernel(channel: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    key = (int(channel), int(SSIM_KERNEL_SIZE), dtype, str(device))
    kernel = _SSIM_KERNEL_CACHE.get(key)
    if kernel is None:
        size = SSIM_KERNEL_SIZE
        kernel = torch.ones((int(channel), 1, size, size), dtype=dtype, device=device) / float(size * size)
        _SSIM_KERNEL_CACHE[key] = kernel
    return kernel


def _log_kernel(kernel_size: int = HFEN_LOG_KERNEL_SIZE, sigma: float = HFEN_LOG_SIGMA) -> torch.Tensor:
    key = (int(kernel_size), float(sigma))
    if key not in _LOG_KERNEL_CACHE:
        k = int(kernel_size)
        half = k // 2
        coords = torch.arange(k, dtype=torch.float64) - float(half)
        yy, xx = torch.meshgrid(coords, coords, indexing='ij')
        r2 = yy * yy + xx * xx
        s2 = float(sigma) ** 2
        kernel = ((r2 - 2.0 * s2) / (s2 ** 2)) * torch.exp(-r2 / (2.0 * s2))
        kernel = kernel - kernel.mean()
        kernel = kernel / kernel.abs().sum().clamp_min(1e-12)
        _LOG_KERNEL_CACHE[key] = kernel.to(torch.float32)
    return _LOG_KERNEL_CACHE[key]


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
    pad = SSIM_KERNEL_SIZE // 2
    preds = F.pad(pred_mag, (pad, pad, pad, pad), mode='reflect')
    target = F.pad(target_mag, (pad, pad, pad, pad), mode='reflect')
    c1 = float(0.01 * data_range) ** 2
    c2 = float(0.03 * data_range) ** 2
    channel = int(pred_mag.shape[1])
    kernel = _ssim_kernel(channel, pred_mag.dtype, pred_mag.device)
    stacked = torch.cat((preds, target, preds * preds, target * target, preds * target))
    conv = F.conv2d(stacked, kernel, groups=channel)
    mu_pred, mu_target, pred_sq, target_sq, pred_target = conv.split(pred_mag.shape[0])
    mu_pred_sq = mu_pred.pow(2)
    mu_target_sq = mu_target.pow(2)
    mu_pred_target = mu_pred * mu_target
    sigma_pred_sq = torch.clamp(pred_sq - mu_pred_sq, min=0.0)
    sigma_target_sq = torch.clamp(target_sq - mu_target_sq, min=0.0)
    sigma_pred_target = pred_target - mu_pred_target
    upper = 2.0 * sigma_pred_target + c2
    lower = (sigma_pred_sq + sigma_target_sq) + c2
    ssim_map = ((2.0 * mu_pred_target + c1) * upper) / ((mu_pred_sq + mu_target_sq + c1) * lower)
    return ssim_map.reshape(ssim_map.shape[0], -1).mean(dim=-1)


def hfen_index(pred_mag: torch.Tensor, target_mag: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Per-frame HFEN = ||LoG(pred) - LoG(gt)||_2 / (||LoG(gt)||_2 + eps).

    Inputs are normalized per-frame by the target max for scale consistency
    (LoG is linear so the ratio is scale invariant).  Uses the unified LoG
    filter documented in ``HFEN_FILTER_SPEC``.
    """
    if pred_mag.shape != target_mag.shape:
        raise ValueError(f'HFEN shape mismatch: {tuple(pred_mag.shape)} vs {tuple(target_mag.shape)}')
    scale = target_mag.flatten(-2).amax(dim=-1).clamp_min(eps)
    p = pred_mag / scale.unsqueeze(-1).unsqueeze(-1)
    g = target_mag / scale.unsqueeze(-1).unsqueeze(-1)
    leading = p.shape[:-2]
    h, w = p.shape[-2:]
    k = _log_kernel(HFEN_LOG_KERNEL_SIZE, HFEN_LOG_SIGMA).to(device=p.device, dtype=torch.float32)
    kernel = k.view(1, 1, HFEN_LOG_KERNEL_SIZE, HFEN_LOG_KERNEL_SIZE)
    pad = HFEN_LOG_KERNEL_SIZE // 2
    pf = p.float().reshape(-1, 1, h, w)
    gf = g.float().reshape(-1, 1, h, w)
    lp = F.conv2d(pf, kernel, padding=pad)
    lg = F.conv2d(gf, kernel, padding=pad)
    num = (lp - lg).flatten(1).norm(dim=1)
    den = lg.flatten(1).norm(dim=1).clamp_min(eps)
    return (num / den).reshape(*leading)


def gradient_mae_index(pred_mag: torch.Tensor, target_mag: torch.Tensor) -> torch.Tensor:
    """Per-frame gradient MAE in physical magnitude units.

    grad_mae = 0.5 * (mean|dx(pred)-dx(gt)| + mean|dy(pred)-dy(gt)|).
    """
    if pred_mag.shape != target_mag.shape:
        raise ValueError(
            f'Gradient MAE shape mismatch: {tuple(pred_mag.shape)} vs {tuple(target_mag.shape)}'
        )
    if pred_mag.shape[-2] > 1:
        dy = (pred_mag[..., 1:, :] - pred_mag[..., :-1, :]
              - (target_mag[..., 1:, :] - target_mag[..., :-1, :])).abs().mean(dim=(-2, -1))
    else:
        dy = torch.zeros_like(pred_mag[..., 0, 0])
    if pred_mag.shape[-1] > 1:
        dx = (pred_mag[..., :, 1:] - pred_mag[..., :, :-1]
              - (target_mag[..., :, 1:] - target_mag[..., :, :-1])).abs().mean(dim=(-2, -1))
    else:
        dx = torch.zeros_like(pred_mag[..., 0, 0])
    return 0.5 * (dx + dy)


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
    nmse = (pred - tgt).pow(2).sum(dim=(-2, -1)) / (tgt.pow(2).sum(dim=(-2, -1)) + eps)
    hfen = hfen_index(pred, tgt, eps=eps)
    gradient_mae = gradient_mae_index(pred, tgt)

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
    return {
        'mag_l1': l1, 'psnr': psnr, 'ssim': ssim, 'nrmse': nrmse,
        'nmse': nmse, 'hfen': hfen, 'gradient_mae': gradient_mae,
    }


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
