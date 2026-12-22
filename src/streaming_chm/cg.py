"""Complex-valued conjugate gradient solver for per-frame SENSE data consistency."""

from __future__ import annotations

from typing import Callable

import torch


def _real_inner(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Per-sample real inner product real(sum(conj(a) * b)) reduced over dims 1..-1."""
    return torch.sum((a.conj() * b).real, dim=tuple(range(1, a.ndim)))


def complex_cg(
        operator: Callable[[torch.Tensor], torch.Tensor],
        rhs: torch.Tensor,
        x0: torch.Tensor,
        steps: int = 3,
        rel_tol: float = 1e-12,
        abs_tol: float = 1e-30,
) -> torch.Tensor:
    """Solve A x = rhs with complex CG, independently per batch sample.

    The operator A must be Hermitian positive definite (e.g. A^H A + lambda I).
    Each sample has its own convergence control: converged samples stop updating
    and keep their current iterate, which avoids 0 / 0 in batches containing a
    zero-residual sample. Non-positive curvature or non-finite values on an
    active sample raise a RuntimeError instead of being silently ignored.

    No `detach()` is applied to the iterates, so gradients flow through all CG
    steps within the current frame.

    Args:
        operator: Callable v -> A v on complex tensors with batch dim 0.
        rhs: Complex right-hand side [B, ...].
        x0: Complex initial guess [B, ...].
        steps: Maximum number of CG iterations.
        rel_tol: Relative residual threshold ||r||^2 <= rel_tol * ||rhs||^2.
        abs_tol: Absolute residual floor for identically zero right-hand sides.

    Returns:
        Approximate solution [B, ...] with the same shape as rhs.
    """
    if rhs.shape != x0.shape:
        raise ValueError(f'rhs and x0 must have the same shape, got {tuple(rhs.shape)} and {tuple(x0.shape)}')
    if not torch.is_complex(rhs) or not torch.is_complex(x0):
        raise TypeError('complex_cg expects complex tensors')
    if steps <= 0:
        return x0

    if not torch.isfinite(rhs).all():
        raise RuntimeError('CG received a non-finite right-hand side')
    if not torch.isfinite(x0).all():
        raise RuntimeError('CG received a non-finite initial guess')

    x = x0
    r = rhs - operator(x0)
    if not torch.isfinite(r).all():
        raise RuntimeError('CG produced a non-finite residual at initialization')
    p = r

    # Keep scalar CG coefficients differentiable (do not detach the iterates or
    # the coefficients); convergence/curvature checks use detached copies only.
    rsold = _real_inner(r, r)
    rsold_ctrl = rsold.detach()
    rhs_norm_sq = _real_inner(rhs, rhs).detach()
    tol = rel_tol * rhs_norm_sq + abs_tol
    active = ~(rsold_ctrl <= tol)  # samples with nonzero residual

    for _ in range(steps):
        if not bool(active.any()):
            break

        # Guard active entries (inactive samples may hold arbitrary values)
        if not torch.isfinite(p[active]).all():
            raise RuntimeError('CG encountered non-finite search directions')
        ap = operator(p)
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

    return x
