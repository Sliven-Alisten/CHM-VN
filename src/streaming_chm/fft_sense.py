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


def acs_sampling_coverage(
        mask: torch.Tensor,
        calib_lines: int | None = 16,
        sampling_mode: str = 'gro_acs',
        configured_acceleration: int | None = 8,
        acs_lines: int = 16,
) -> dict:
    """Per-frame central ACS coverage and actual acceleration (never adds lines).

    A phase-encode line (column along W) counts as sampled when it is sampled at
    least one spatial row. `total_lines / sampled_lines` is reported alongside
    per-frame acceleration statistics.
    """
    m = torch.as_tensor(mask).detach()
    if m.is_complex():
        raise TypeError('mask must be real-valued')
    m = m.float().cpu()
    if m.ndim == 2:
        m = m.unsqueeze(0).unsqueeze(0)
    elif m.ndim == 3:
        m = m.unsqueeze(1)
    elif m.ndim == 5:
        m = m.reshape(-1, m.shape[-3], m.shape[-2], m.shape[-1])
    elif m.ndim != 4:
        raise ValueError(f'acs coverage expects mask [..., 1, H, W] or [..., H, W], got {tuple(mask.shape)}')
    sampled_col_fraction = (m > 0).float().mean(dim=1).mean(dim=1)  # [N, W]
    sampled_line = (sampled_col_fraction > 0).float()
    num_frames, width = m.shape[0], m.shape[-1]
    lines_per_frame = sampled_line.sum(dim=-1)
    if calib_lines is None:
        calib = width
        start = 0
    else:
        if int(calib_lines) <= 0:
            raise ValueError(f'calib_lines must be positive or None, got {calib_lines!r}')
        calib = min(int(calib_lines), width)
        start = (width - calib) // 2
    calib_end = start + calib
    coverage = sampled_line[:, start:calib_end].mean(dim=-1)
    if isinstance(acs_lines, bool) or not isinstance(acs_lines, int) or acs_lines <= 0 or acs_lines > width:
        raise ValueError(f'acs_lines must be an integer in [1, {width}], got {acs_lines!r}')
    acs_start = (width - int(acs_lines)) // 2
    acs_end = acs_start + int(acs_lines)
    acs_sampled = sampled_line[:, acs_start:acs_end].sum(dim=-1)
    acs_coverage = acs_sampled / float(acs_lines)
    actual_acc = width / lines_per_frame.clamp_min(1.0)
    total_lines = int(width * num_frames)
    sampled_lines = int(lines_per_frame.sum())
    return {
        'sampling_mode': str(sampling_mode),
        'configured_acceleration': (
            None if configured_acceleration is None else int(configured_acceleration)
        ),
        'actual_acceleration': float(width / lines_per_frame.float().mean().clamp_min(1.0)),
        'acs_lines': int(acs_lines),
        'acs_window': [int(acs_start), int(acs_end)],
        'acs_coverage_per_frame': [float(v) for v in acs_coverage],
        'acs_coverage_mean': float(acs_coverage.mean()),
        'total_sampled_lines_per_frame': [int(v) for v in lines_per_frame],
        'acs_sampled_lines_per_frame': [int(v) for v in acs_sampled],
        'outer_sampled_lines_per_frame': [
            int(lines_per_frame[i] - acs_sampled[i]) for i in range(num_frames)
        ],
        'calib_window': [int(start), int(calib_end)],
        'calib_lines_configured': None if calib_lines is None else int(calib_lines),
        'acs_window_fraction_of_width': float(calib / width),
        'coverage_per_frame': [float(v) for v in coverage],
        'coverage_mean': float(coverage.mean()),
        'coverage_min': float(coverage.min()),
        'coverage_max': float(coverage.max()),
        'complete_frames': int((coverage >= 1.0 - 1e-6).sum()),
        'total_frames': int(num_frames),
        'acs_complete': bool((acs_coverage >= 1.0 - 1e-6).all()),
        'measured_lines_per_frame': [int(v) for v in lines_per_frame],
        'measured_lines_per_frame_mean': float(lines_per_frame.mean()),
        'total_lines': total_lines,
        'sampled_lines': sampled_lines,
        'actual_acceleration_total_over_sampled': (float(total_lines / sampled_lines) if sampled_lines > 0 else None),
        'actual_acceleration_mean': float(actual_acc.mean()),
        'actual_acceleration_min': float(actual_acc.min()),
        'actual_acceleration_max': float(actual_acc.max()),
        'measured_width_fraction_mean': float((lines_per_frame / width).mean()),
    }


def estimate_sens_from_kspace(
        y_meas: torch.Tensor,
        mask: torch.Tensor,
        calib_lines: int | None = 16,
        smooth_sigma: float = 2.0,
        eps: float = 1e-6,
        verbose: bool = False,
        sampling_mode: str = 'gro_acs',
        acs_lines: int = 16,
        configured_acceleration: int | None = 8,
) -> torch.Tensor:
    """Estimate coil sensitivities from the current frame's undersampled measurement.

    Only the current frame's measured k-space and binary sampling mask are used
    (no GT, full k-space unmeasured lines, calibration ground truth or future frames).
    Central calibration lines along W are selected with the binary mask `(mask > 0)`,
    transformed to a low-resolution coil image, smoothed with `_gaussian_blur_complex`
    (`smooth_sigma`, default 2.0) and then RSS-normalized across coils.

    In `gro_acs` mode the mask includes a fully measured central ACS. In legacy `gro`
    mode actual coverage is computed from `mask` and reported without adding lines.
    Complex smoothing blurs real
    and imaginary parts independently (can attenuate signal where coil phase varies
    steeply); RSS re-normalization is always applied after smoothing with denominator
    `max(rss, eps * rss_max)` (zero-safe, scale-equivariant, unit RSS on signal pixels).

    Args:
        y_meas: Complex undersampled k-space [..., C, H, W] (already masked or not).
        mask: Real sampling mask broadcastable to [..., C, H, W] / [..., 1, H, W].
        calib_lines: Number of central calibration lines along W. None/<=0 keeps all
            measured lines.
        smooth_sigma: Gaussian smoothing sigma in pixels; <=0 disables smoothing.
        eps: Relative RSS floor factor (`eps * rss_max`) protecting small/empty pixels.
        verbose: If True, print per-frame central ACS coverage and actual acceleration.

    Returns:
        Complex sensitivity maps [..., C, H, W] with RSS == 1 wherever pre-normalized
        RSS exceeds `eps * rss_max` and 0 on all-zero maps (never NaN/Inf).
    """
    if not torch.is_complex(y_meas):
        raise TypeError('y_meas must be complex')
    if mask.is_complex():
        raise TypeError('mask must be real-valued')
    if mask.shape[-2:] != y_meas.shape[-2:]:
        raise ValueError(f'Mask spatial shape {tuple(mask.shape[-2:])} does not match y_meas {tuple(y_meas.shape[-2:])}')

    mask_bin = (mask > 0).to(device=y_meas.device, dtype=y_meas.real.dtype)
    cov_calib = calib_lines if (calib_lines is None or calib_lines > 0) else None
    if verbose:
        acs_stats = acs_sampling_coverage(
            mask_bin, calib_lines=cov_calib, sampling_mode=sampling_mode,
            configured_acceleration=configured_acceleration, acs_lines=acs_lines,
        )
        r_tot = acs_stats['actual_acceleration_total_over_sampled']
        r_str = f'{r_tot:.4f}' if r_tot is not None else 'n/a'
        cov_list = [round(v, 4) for v in acs_stats['coverage_per_frame']]
        print(
            f"[acs_coverage][estimate_sens_from_kspace] sampling_mode={sampling_mode} "
            f"calib_lines={calib_lines} acs_lines={acs_lines} "
            f"acs_window={acs_stats['acs_window']} "
            f"acs_coverage_per_frame={acs_stats['acs_coverage_per_frame']} "
            f"calib_coverage_per_frame={cov_list} "
            f"mean={acs_stats['coverage_mean']:.4f} min={acs_stats['coverage_min']:.4f} "
            f"max={acs_stats['coverage_max']:.4f} complete_frames={acs_stats['complete_frames']}/"
            f"{acs_stats['total_frames']} acs_complete={acs_stats['acs_complete']} "
            f"actual_R(total/sampled)={r_str} actual_R_mean={acs_stats['actual_acceleration_mean']:.4f}",
            flush=True,
        )

    w = y_meas.shape[-1]
    kspace = y_meas * mask_bin
    if calib_lines is not None and calib_lines > 0 and calib_lines < w:
        cal = torch.zeros(w, device=y_meas.device, dtype=y_meas.real.dtype)
        start = (w - calib_lines) // 2
        cal[start:start + calib_lines] = 1.0
        kspace = kspace * cal

    lowres = ifft2c(kspace)  # [..., C, H, W]
    if smooth_sigma and smooth_sigma > 0:
        lowres = _gaussian_blur_complex(lowres, smooth_sigma)

    # RSS normalization strictly after smoothing, with relative floor and zero guard.
    rss = (lowres.abs() ** 2).sum(dim=-3, keepdim=True).sqrt()  # [..., 1, H, W]
    rss_max = rss.amax(dim=(-2, -1), keepdim=True)
    floor = rss_max * float(eps) if eps and eps > 0 else torch.zeros_like(rss_max)
    denom = torch.maximum(rss, floor)
    tiny = torch.finfo(rss.dtype).tiny
    valid = torch.isfinite(denom) & (denom > tiny)
    safe_denom = torch.where(valid, denom, torch.ones_like(denom))
    return torch.where(valid, lowres / safe_denom, torch.zeros_like(lowres))
