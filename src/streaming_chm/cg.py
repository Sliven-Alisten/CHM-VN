"""Complex-valued conjugate gradient solver for per-frame SENSE data consistency."""

from __future__ import annotations

from typing import Callable

import torch


CG_DTYPE = torch.complex64


def _real_inner(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Per-sample real Hermitian inner product real(sum(conj(a) * b)) over dims 1..-1."""
    ar = torch.view_as_real(a)
    br = torch.view_as_real(b)
    dims = tuple(range(1, ar.ndim)) if a.ndim > 1 else (0,)
    return torch.sum(ar * br, dim=dims)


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
        check: bool = True,
) -> torch.Tensor:
    """Relative linear-system residual ||A x - rhs|| / ||rhs|| per batch sample.

    This is the linear-system residual of the operator equation, distinct from
    the measurement residual ||A_t x - y_t|| / ||y_t||.  Set ``check=False`` in
    CUDA-graph captured code where host synchronization is not allowed.
    """
    _validate_complex64('x', x)
    _validate_complex64('rhs', rhs)
    if x.shape != rhs.shape:
        raise ValueError(f'x and rhs shapes differ: {tuple(x.shape)} vs {tuple(rhs.shape)}')
    residual = operator(x) - rhs
    if check and not torch.isfinite(residual).all():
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
        check: bool = True,
) -> torch.Tensor:
    """Solve A x = rhs with complex CG, independently per batch sample.

    Internally the iterations operate on interleaved real/imag views so scalar
    arithmetic avoids complex autograd decomposition kernels; FFT-based
    operators still receive complex64 views.  No `detach()` is applied to the
    iterates, so gradients flow through all CG steps within the current frame.

    The operator A must be Hermitian positive definite and return complex64.
    Each sample has its own convergence control; converged samples keep their
    current iterate.  Non-positive curvature or non-finite values raise
    RuntimeError when ``check=True`` (the default).  ``check=False`` performs
    no host synchronization and is intended for CUDA-graph captured paths.
    """
    _validate_complex64('rhs', rhs)
    _validate_complex64('x0', x0)
    if rhs.shape != x0.shape:
        raise ValueError(f'rhs and x0 must have the same shape, got {tuple(rhs.shape)} and {tuple(x0.shape)}')
    if not isinstance(steps, int) or steps < 0:
        raise ValueError(f'steps must be a non-negative int, got {steps!r}')
    if steps <= 0:
        return x0

    rhs_r = torch.view_as_real(rhs)
    x_r = torch.view_as_real(x0)

    def op_real(v_r: torch.Tensor) -> torch.Tensor:
        if not v_r.is_contiguous():
            v_r = v_r.contiguous()
        out_c = operator(torch.view_as_complex(v_r))
        if out_c.shape != rhs.shape or out_c.dtype != CG_DTYPE:
            raise TypeError(
                f'CG operator must return complex64 with shape {tuple(rhs.shape)}, '
                f'got {tuple(out_c.shape)} / {out_c.dtype}'
            )
        return torch.view_as_real(out_c)

    def dot_real(a_r: torch.Tensor, b_r: torch.Tensor) -> torch.Tensor:
        dims = tuple(range(1, a_r.ndim))
        return torch.sum(a_r * b_r, dim=dims)

    ax_r = op_real(x_r)
    r_r = rhs_r - ax_r
    p_r = r_r

    rsold = dot_real(r_r, r_r)
    rsold_ctrl = rsold.detach()
    rhs_norm_sq = dot_real(rhs_r, rhs_r).detach()
    tol = rel_tol * rhs_norm_sq + abs_tol
    active = ~(rsold_ctrl <= tol)
    bad_curv = torch.zeros_like(active)
    view_shape = (-1,) + (1,) * (rhs_r.ndim - 1)

    for _ in range(steps):
        ap_r = op_real(p_r)
        pap = dot_real(p_r, ap_r)
        pap_ctrl = pap.detach()
        good = active & (pap_ctrl > 0) & torch.isfinite(pap_ctrl)
        bad_curv = bad_curv | (active & (~good))
        active_f = active.to(dtype=rsold.dtype)
        good_f = good.to(dtype=rsold.dtype)
        pap_safe = pap * good_f + (1.0 - good_f)
        alpha = (rsold / pap_safe) * active_f
        alpha_b = alpha.view(view_shape)

        x_r = x_r + alpha_b * p_r
        r_new_r = r_r - alpha_b * ap_r
        rsnew = dot_real(r_new_r, r_new_r)
        rsnew_ctrl = rsnew.detach()
        rsold_safe = rsold * active_f + (1.0 - active_f)
        beta = (rsnew / rsold_safe) * active_f
        beta_b = beta.view(view_shape)
        p_r = r_new_r + beta_b * p_r
        r_r = r_new_r

        rsold = rsnew
        active = active & (rsnew_ctrl > tol)

    if check:
        bad = (
            (~torch.isfinite(x_r).all())
            | (~torch.isfinite(rhs_r).all())
            | (~torch.isfinite(x0).all())
            | bad_curv.any()
        )
        if bool(bad.item()):
            raise RuntimeError('CG encountered non-finite values or non-positive curvature')
    if not x_r.is_contiguous():
        x_r = x_r.contiguous()
    return torch.view_as_complex(x_r)
