"""Centered ortho FFT, multi-coil SENSE operators and coil sensitivity estimation.

Conventions follow the CineVN data layout used in this repository:
  k-space / image tensors are complex tensors with spatial dims (..., H, W),
  kData [B, Z, H, W, C] -> permute to [B, Z, C, H, W],
  FFT is applied only along the last two (in-plane) dimensions with norm='ortho'.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def fft2c(x: torch.Tensor, norm: str = 'ortho') -> torch.Tensor:
    """Centered 2D FFT over the last two dimensions (complex input)."""
    if not torch.is_complex(x):
        raise TypeError('fft2c expects a complex tensor')
    dims = (-2, -1)
    return torch.fft.fftshift(
        torch.fft.fftn(torch.fft.ifftshift(x, dim=dims), dim=dims, norm=norm),
        dim=dims,
    )


def ifft2c(x: torch.Tensor, norm: str = 'ortho') -> torch.Tensor:
    """Centered inverse 2D FFT over the last two dimensions (complex input)."""
    if not torch.is_complex(x):
        raise TypeError('ifft2c expects a complex tensor')
    dims = (-2, -1)
    return torch.fft.fftshift(
        torch.fft.ifftn(torch.fft.ifftshift(x, dim=dims), dim=dims, norm=norm),
        dim=dims,
    )


def _check_shapes(x: torch.Tensor, sens: torch.Tensor, mask: torch.Tensor) -> None:
    if x.ndim < 2 or sens.ndim != x.ndim + 1:
        raise ValueError(f'Expected x [..., H, W] and sens [..., C, H, W], got {tuple(x.shape)} and {tuple(sens.shape)}')
    if x.shape[:-2] != sens.shape[:-3] or x.shape[-2:] != sens.shape[-2:]:
        raise ValueError('Leading/spatial shapes of x and sens do not match')
    if mask.shape[-2:] != x.shape[-2:]:
        raise ValueError(f'Mask spatial shape {tuple(mask.shape)} does not match image {tuple(x.shape[-2:])}')


def sense_forward(
        x: torch.Tensor,
        sens: torch.Tensor,
        mask: torch.Tensor,
        norm: str = 'ortho',
) -> torch.Tensor:
    """Multi-coil SENSE forward operator A(x) = M * F(S * x).

    Args:
        x: Complex image [..., H, W].
        sens: Complex coil sensitivity maps [..., C, H, W].
        mask: Real-valued sampling mask broadcastable to [..., C, H, W] or [..., 1, H, W].
        norm: FFT normalization.

    Returns:
        Complex undersampled k-space [..., C, H, W].
    """
    _check_shapes(x, sens, mask)
    if mask.is_complex():
        raise TypeError('mask must be real-valued')
    coil_images = sens * x.unsqueeze(-3)
    kspace = fft2c(coil_images, norm=norm)
    return kspace * mask


def sense_adjoint(
        y: torch.Tensor,
        sens: torch.Tensor,
        mask: torch.Tensor,
        norm: str = 'ortho',
) -> torch.Tensor:
    """Hermitian adjoint A^H(y) = sum_c conj(S_c) * F^{-1}(M * y_c).

    Args:
        y: Complex k-space [..., C, H, W].
        sens: Complex coil sensitivity maps [..., C, H, W].
        mask: Real-valued sampling mask broadcastable to [..., C, H, W] or [..., 1, H, W].
        norm: FFT normalization.

    Returns:
        Complex coil-combined image [..., H, W].
    """
    if y.ndim < 3 or sens.shape != y.shape:
        raise ValueError(f'Expected y and sens with identical [..., C, H, W] shape, got {tuple(y.shape)} / {tuple(sens.shape)}')
    if mask.is_complex():
        raise TypeError('mask must be real-valued')
    if mask.shape[-2:] != y.shape[-2:]:
        raise ValueError(f'Mask spatial shape {tuple(mask.shape)} does not match k-space {tuple(y.shape[-2:])}')
    coil_images = ifft2c(y * mask, norm=norm)
    return (coil_images * sens.conj()).sum(dim=-3)


def _gaussian_blur_complex(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Depthwise Gaussian smoothing on the last two dims of a complex tensor [..., C, H, W]."""
    if sigma <= 0:
        return x
    c = x.shape[-3]
    h, w = x.shape[-2:]
    leading = x.shape[:-3]
    radius = max(1, int(math.ceil(3.0 * sigma)))
    size = 2 * radius + 1
    real_dtype = torch.float32 if x.dtype == torch.complex64 else torch.float64
    coords = torch.arange(size, device=x.device, dtype=real_dtype)
    kernel_1d = torch.exp(-0.5 * ((coords - radius) / sigma) ** 2)
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel = torch.outer(kernel_1d, kernel_1d)

    flat = x.reshape(-1, c, h, w)
    real_imag = torch.cat([flat.real, flat.imag], dim=1)  # [N, 2C, H, W]
    weight = kernel.view(1, 1, size, size).repeat(2 * c, 1, 1, 1)
    blurred = F.conv2d(real_imag, weight, padding=radius, groups=2 * c)
    blurred = blurred.reshape(-1, 2, c, h, w)
    out = torch.complex(blurred[:, 0].contiguous(), blurred[:, 1].contiguous())
    return out.reshape(*leading, c, h, w)


def estimate_sens_from_kspace(
        y_meas: torch.Tensor,
        mask: torch.Tensor,
        calib_lines: int | None = 16,
        smooth_sigma: float = 2.0,
        eps: float = 1e-6,
) -> torch.Tensor:
    """Estimate coil sensitivities from the current frame's undersampled measurement.

    Only the measured k-space is used (no reference image / future frames). Central
    calibration lines along the last spatial axis (phase encoding, W) are selected,
    transformed to a low-resolution coil image, optionally smoothed and RSS-normalized.

    Args:
        y_meas: Complex undersampled k-space [..., C, H, W] (already masked or not).
        mask: Real sampling mask broadcastable to [..., C, H, W] / [..., 1, H, W].
        calib_lines: Number of central calibration lines along W. None/<=0 keeps all
            measured lines.
        smooth_sigma: Gaussian smoothing sigma in pixels; <=0 disables smoothing.
        eps: Relative/absolute protection for the RSS denominator.

    Returns:
        Complex sensitivity maps [..., C, H, W] normalized to unit RSS where signal is present.
    """
    if not torch.is_complex(y_meas):
        raise TypeError('y_meas must be complex')
    if mask.is_complex():
        raise TypeError('mask must be real-valued')
    w = y_meas.shape[-1]
    kspace = y_meas * mask
    if calib_lines is not None and calib_lines > 0 and calib_lines < w:
        cal = torch.zeros(w, device=y_meas.device, dtype=torch.float32)
        start = (w - calib_lines) // 2
        cal[start:start + calib_lines] = 1.0
        kspace = kspace * cal.to(dtype=mask.dtype)

    lowres = ifft2c(kspace)  # [..., C, H, W]
    if smooth_sigma and smooth_sigma > 0:
        lowres = _gaussian_blur_complex(lowres, smooth_sigma)

    rss_sq = (lowres.abs() ** 2).sum(dim=-3, keepdim=True)  # [..., 1, H, W]
    scale = rss_sq.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
    denom = torch.sqrt(rss_sq + (eps * scale) ** 2 + eps ** 2)
    return lowres / denom
