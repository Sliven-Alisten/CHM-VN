"""Complex-valued conjugate gradient solver for per-frame SENSE data consistency."""

from __future__ import annotations

from typing import Callable

import torch


CG_DTYPE = torch.complex64


def _real_inner(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Per-sample real Hermitian inner product real(sum(conj(a) * b)) over dims 1..-1."""
    return torch.sum((a.conj() * b).real, dim=tuple(range(1, a.ndim)))


def _validate_complex64(name: str, tensor: torch.Tensor) -> None:
    if not torch.is_tensor(tensor) or not torch.is_complex(tensor):
        raise TypeError(f'{name} must be a complex tensor')
    if tensor.dtype != CG_DTYPE:
        raise TypeError(f'{name} must have dtype complex64, got {tensor.dtype}')


def relative_residual(
        operator: Callable[[torch.Tensor], torch.Tensor],
        x: torch.Tensor,
        rhs: torch.Tensor,
        eps: float = 1e-12,
) -> torch.Tensor:
    """Relative linear-system residual ||A x - rhs|| / ||rhs|| per batch sample.

    This is the linear-system residual of the operator equation, distinct from
    the measurement residual ||A_t x - y_t|| / ||y_t||.
    """
    _validate_complex64('x', x)
    _validate_complex64('rhs', rhs)
    if x.shape != rhs.shape:
        raise ValueError(f'x and rhs shapes differ: {tuple(x.shape)} vs {tuple(rhs.shape)}')
    residual = operator(x) - rhs
    if not torch.isfinite(residual).all():
        raise RuntimeError('Linear-system residual contains non-finite values')
    num = torch.sqrt(_real_inner(residual, residual).clamp_min(0.0))
    den = torch.sqrt(_real_inner(rhs, rhs).clamp_min(0.0)).clamp_min(eps)
    return (num / den).detach()


def complex_cg(
        operator: Callable[[torch.Tensor], torch.Tensor],
        rhs: torch.Tensor,
        x0: torch.Tensor,
        steps: int = 5,
        rel_tol: float = 1e-12,
        abs_tol: float = 1e-30,
) -> torch.Tensor:
    """Solve A x = rhs with complex CG, independently per batch sample.

    The operator A must be Hermitian positive definite (e.g. A^H A + lambda I)
    and operate on complex64 tensors.  Each sample has its own convergence
    control: converged samples stop updating and keep their current iterate,
    which avoids 0 / 0 in batches containing a zero-residual sample.
    Non-positive curvature or non-finite values on an active sample raise a
    RuntimeError instead of being silently ignored.

    No `detach()` is applied to the iterates, so gradients flow through all CG
    steps within the current frame.

    Args:
        operator: Callable v -> A v on complex64 tensors with batch dim 0.
        rhs: Complex64 right-hand side [B, ...].
        x0: Complex64 initial guess [B, ...].
        steps: Maximum number of CG iterations.
        rel_tol: Relative residual threshold ||r||^2 <= rel_tol * ||rhs||^2.
        abs_tol: Absolute residual floor for identically zero right-hand sides.

    Returns:
        Approximate solution [B, ...] with the same shape as rhs.
    """
    _validate_complex64('rhs', rhs)
    _validate_complex64('x0', x0)
    if rhs.shape != x0.shape:
        raise ValueError(f'rhs and x0 must have the same shape, got {tuple(rhs.shape)} and {tuple(x0.shape)}')
    if not isinstance(steps, int) or steps < 0:
        raise ValueError(f'steps must be a non-negative int, got {steps!r}')
    if steps <= 0:
        return x0

    if not torch.isfinite(rhs).all():
        raise RuntimeError('CG received a non-finite right-hand side')
    if not torch.isfinite(x0).all():
        raise RuntimeError('CG received a non-finite initial guess')

    x = x0
    ax = operator(x)
    if ax.shape != rhs.shape or ax.dtype != CG_DTYPE:
        raise TypeError(
            f'CG operator must return complex64 with shape {tuple(rhs.shape)}, '
            f'got {tuple(ax.shape)} / {ax.dtype}'
        )
    r = rhs - ax
    if not torch.isfinite(r).all():
        raise RuntimeError('CG produced a non-finite residual at initialization')
    p = r

    # Keep scalar CG coefficients differentiable (do not detach the iterates or
    # the coefficients); convergence/curvature checks use detached copies only.
    rsold = _real_inner(r, r)
    rsold_ctrl = rsold.detach()
    rhs_norm_sq = _real_inner(rhs, rhs).detach()
    tol = rel_tol * rhs_norm_sq + abs_tol
    active = ~(rsold_ctrl <= tol)  # samples with non-zero residual

    for _ in range(steps):
        if not bool(active.any()):
            break

        if not torch.isfinite(p[active]).all():
            raise RuntimeError('CG encountered non-finite search directions')
        ap = operator(p)
        if ap.shape != rhs.shape or ap.dtype != CG_DTYPE:
            raise TypeError(
                f'CG operator must return complex64 with shape {tuple(rhs.shape)}, '
                f'got {tuple(ap.shape)} / {ap.dtype}'
            )
        if not torch.isfinite(ap[active]).all():
            raise RuntimeError('CG encountered non-finite operator output')

        pap = _real_inner(p, ap)
        pap_ctrl = pap.detach()
        bad_curvature = active & (~(pap_ctrl > 0) | ~torch.isfinite(pap_ctrl))
        if bool(bad_curvature.any()):
            raise RuntimeError(
                f'CG encountered non-positive or non-finite curvature on {int(bad_curvature.sum())} sample(s)'
            )

        safe_pap = torch.where(active, pap, torch.ones_like(pap))
        alpha = torch.where(active, rsold / safe_pap, torch.zeros_like(rsold))
        view_shape = (-1,) + (1,) * (rhs.ndim - 1)
        alpha_b = alpha.view(view_shape)

        x = x + alpha_b * p
        r_new = r - alpha_b * ap
        rsnew = _real_inner(r_new, r_new)
        rsnew_ctrl = rsnew.detach()
        if bool((active & ~torch.isfinite(rsnew_ctrl)).any()):
            raise RuntimeError('CG encountered a non-finite residual norm')

        safe_rsold = torch.where(active, rsold, torch.ones_like(rsold))
        beta = torch.where(active, rsnew / safe_rsold, torch.zeros_like(rsold))
        beta_b = beta.view(view_shape)
        active_b = active.view(view_shape)
        p = torch.where(active_b, r_new + beta_b * p, p)
        r = torch.where(active_b, r_new, r)

        rsold = rsnew
        active = active & (rsnew_ctrl > tol)

    if not torch.isfinite(x).all():
        raise RuntimeError('CG produced a non-finite solution')
    return x
