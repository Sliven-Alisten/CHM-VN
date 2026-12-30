"""Minimal GRO (Golden Ratio Offset) sampling for CHM-VN.

Ported from CineVN (https://github.com/marcvornehm/CineVN):
  - src/sampling_patterns/dynamic/gro.py
  - src/sampling_patterns/dynamic/rounding.py
  - src/cinevn/data/subsample.py (GROMaskFunc only)

Original GRO implementation:
  Copyright (c) 2019 - The Ohio State University.
  Copyright (c) 2023 - Marc Vornehm <marc.vornehm@fau.de>.
Reference: Rizwan Ahmad et al., "Cartesian sampling for dynamic magnetic
resonance imaging (MRI)", US Patent App. 16/984,351 (2021).
"""

from __future__ import annotations

import contextlib
import warnings
from math import ceil, floor, sqrt
from typing import Sequence

import numpy as np


def _round_away_from_zero(x):
    """MATLAB-style round away from zero (matches original GRO implementation)."""
    if isinstance(x, np.ndarray):
        mask = x >= 0
        y = np.zeros_like(x)
        y[mask] = np.floor(x[mask] + 0.5)
        y[~mask] = np.ceil(x[~mask] - 0.5)
        return y
    if x >= 0.0:
        return floor(x + 0.5)
    return ceil(x - 0.5)


class GROParam:
    """Parameters for the GRO sampling pattern."""

    def __init__(
            self,
            PE: int = 160,
            FR: int = 64,
            n: int = 12,
            E: int = 1,
            tau: float = 1,
            s: float = 2.2,
            alph: float = 3,
            PF: int = 0,
    ):
        self.PE = PE
        self.FR = FR
        self.n = n
        self.E = E
        self.tau = tau
        self.s = s
        self.alph = alph
        self.PF = PF


def GRO(param: GROParam, offset: float = 0, return_indices: bool = False):
    """Generate a k-t GRO sampling pattern (CineVN sampling positions).

    Sampling positions, seed/offset handling and PEInd/FRInd are unchanged from
    CineVN; the returned `samp` array is strictly binarized to {0.0, 1.0} so that
    rounding collisions or multi-echo accumulation (`> 1`) never weight k-space.
    """
    n = param.n
    FR = param.FR
    N = param.PE
    E = param.E
    tau = param.tau
    PF = param.PF
    s = param.s
    a = param.alph

    gr = (1 + sqrt(5)) / 2
    gr = 1 / (gr + tau - 1)

    Ns = ceil(N * 1 / s)
    k = (N / 2 - Ns / 2) / ((Ns / 2) ** a)

    samp = np.zeros((N, FR, E))
    PEInd = np.zeros(((n - PF) * FR, E))
    FRInd = np.zeros(((n - PF) * FR, 1))

    v0 = np.arange(1 / 2 + 1e-10, Ns + 1 / 2 - 1e-10, Ns / (n + PF))
    v0 += offset * Ns / (n + PF)
    for e in range(E):
        v0 = v0 + 1 / E * Ns / (n + PF)
        kk = E + 1 - (e + 1)
        for j in range(FR):
            v = ((v0 + j * Ns / (n + PF) * gr) - 1) % Ns + 1
            v = v - Ns * (v >= Ns + 0.5)

            if N % 2 == 0:
                vC = v - k * np.sign((Ns / 2 + 1 / 2) - v) * np.abs((Ns / 2 + 1 / 2) - v) ** a + (N - Ns) / 2 + 1 / 2
                vC = vC - N * (vC >= N + 0.5)
            elif N % 2 == 1:
                vC = v - k * np.sign((Ns / 2 + 1 / 2) - v) * np.abs((Ns / 2 + 1 / 2) - v) ** a + (N - Ns) / 2
            vC = _round_away_from_zero(np.sort(vC))
            vC = vC[PF:]

            if (j + 1) * n > PEInd.shape[0]:
                PEInd_temp = np.zeros(((j + 1) * n, PEInd.shape[1]))
                PEInd_temp[:PEInd.shape[0], :PEInd.shape[1]] = PEInd
                PEInd = PEInd_temp
            if (j + 1) % 2 == 1:
                PEInd[j * n:(j + 1) * n, e] = vC - 1
            else:
                PEInd[j * n:(j + 1) * n, e] = vC[::-1] - 1
            FRInd[j * n:(j + 1) * n] = j

            samp[vC.astype(int) - 1, j, e] += kk

    samp = (samp > 0).astype(samp.dtype)
    if return_indices:
        return PEInd, FRInd, samp
    return samp


def _validate_sampling_budget(width: int, acceleration: int, acs_lines: int) -> tuple[int, int]:
    for name, value in (('width', width), ('acceleration', acceleration), ('acs_lines', acs_lines)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f'{name} must be a positive integer, got {value!r}')
        if int(value) <= 0:
            raise ValueError(f'{name} must be a positive integer, got {value!r}')
    width, acceleration, acs_lines = int(width), int(acceleration), int(acs_lines)
    if acs_lines > width:
        raise ValueError(f'acs_lines={acs_lines} exceeds width={width}')
    num_samples = round(width / acceleration)
    if num_samples <= 0:
        raise ValueError(
            f'round(width / acceleration) must be positive; width={width}, acceleration={acceleration}, '
            f'num_samples={num_samples}'
        )
    if num_samples > width:
        raise ValueError(
            f'num_samples={num_samples} exceeds width={width}; acceleration={acceleration}'
        )
    if acs_lines > num_samples:
        raise ValueError(
            f'ACS exceeds the sampling budget: width={width}, acceleration={acceleration}, '
            f'num_samples={num_samples}, acs_lines={acs_lines}'
        )
    return num_samples, num_samples - acs_lines


def _balanced_outer_subset(candidates: np.ndarray, width: int, start: int, end: int, count: int) -> np.ndarray:
    """Choose a balanced, deterministic subset and fill candidate shortages evenly."""
    if count == 0:
        return np.empty((0,), dtype=np.int64)
    outer = np.concatenate((np.arange(0, start), np.arange(end, width))).astype(np.int64)
    pool = np.unique(np.asarray(candidates, dtype=np.int64))
    pool = pool[(pool >= 0) & (pool < width) & ((pool < start) | (pool >= end))]
    selected: list[int] = []
    if pool.size >= count:
        indices = np.rint(np.linspace(0, pool.size - 1, count)).astype(np.int64)
        selected = [int(v) for v in pool[indices]]
    else:
        selected = [int(v) for v in pool]
        available = np.setdiff1d(outer, pool, assume_unique=True)
        while len(selected) < count:
            if not selected:
                pick = int(available[len(available) // 2])
            else:
                distances = np.min(np.abs(available[:, None] - np.asarray(selected)[None, :]), axis=1)
                pick = int(available[int(np.argmax(distances))])
            selected.append(pick)
            available = available[available != pick]
    if len(selected) != count or len(set(selected)) != count:
        raise RuntimeError(
            f'Could not select exactly {count} distinct outer lines from width={width}, '
            f'ACS=[{start}, {end}), candidate_count={pool.size}'
        )
    return np.asarray(sorted(selected), dtype=np.int64)


def generate_gro_acs_mask(
        num_frames: int,
        width: int,
        acceleration: int = 8,
        acs_lines: int = 16,
        seed: int | None = None,
        augment: bool = False,
) -> np.ndarray:
    """Generate fixed full ACS plus balanced outer GRO lines as a binary [T,W] mask.

    GRO is used to produce an overcomplete outer candidate pool. Candidates inside
    the fixed ACS are removed; sorted candidate quantiles are selected to avoid a
    one-sided prefix bias. A farthest-point fill handles candidate shortages while
    preserving exact line count. Seed/augment only controls GRO's existing scalar
    offset, and GRO's golden-ratio frame offsets keep outer lines temporally dynamic.
    """
    if isinstance(num_frames, bool) or not isinstance(num_frames, (int, np.integer)) or int(num_frames) <= 0:
        raise ValueError(f'num_frames must be a positive integer, got {num_frames!r}')
    num_frames = int(num_frames)
    num_samples, num_outer = _validate_sampling_budget(width, acceleration, acs_lines)
    width, acs_lines = int(width), int(acs_lines)
    start = (width - acs_lines) // 2
    end = start + acs_lines
    if num_outer == 0:
        warnings.warn(
            f'ACS consumes the full sampling budget: width={width}, acceleration={acceleration}, '
            f'num_samples={num_samples}, acs_lines={acs_lines}; outer GRO lines=0',
            RuntimeWarning,
            stacklevel=2,
        )

    # Overcomplete candidate generation gives GRO's variable-density pattern room
    # outside the ACS while the final mask still obeys the exact configured budget.
    candidate_n = min(width, max(num_samples, acs_lines + 2 * num_outer))
    offset = 0.0
    if augment and seed is not None:
        offset = float(np.random.RandomState(int(seed)).random_sample())
    raw = GRO(GROParam(PE=width, FR=num_frames, n=candidate_n, E=1), offset=offset)
    candidate_mask = np.asarray(raw[:, :, 0].T > 0, dtype=bool)

    result = np.zeros((num_frames, width), dtype=np.uint8)
    result[:, start:end] = 1
    for frame in range(num_frames):
        candidates = np.flatnonzero(candidate_mask[frame])
        outer = _balanced_outer_subset(candidates, width, start, end, num_outer)
        result[frame, outer] = 1
    expected = np.full(num_frames, num_samples, dtype=np.int64)
    if result.shape != (num_frames, width) or not np.isin(result, (0, 1)).all():
        raise RuntimeError('ACS-GRO produced an invalid shape or non-binary mask')
    if not np.all(result[:, start:end] == 1) or not np.array_equal(result.sum(axis=-1), expected):
        raise RuntimeError(
            f'ACS-GRO invariant failed: width={width}, acceleration={acceleration}, '
            f'acs_lines={acs_lines}, expected_lines={num_samples}, got={result.sum(axis=-1).tolist()}'
        )
    return result


@contextlib.contextmanager
def _temp_seed(rng: np.random.RandomState, seed: float | Sequence[float] | None):
    if seed is None:
        yield
        return
    state = rng.get_state()
    rng.seed(seed)
    try:
        yield
    finally:
        rng.set_state(state)


class GROMaskFunc:
    """Minimal mask generator matching CineVN's GROMaskFunc behavior."""

    def __init__(self, accelerations: Sequence[int]):
        self.accelerations = list(accelerations)
        self.rng = np.random.RandomState()

    @staticmethod
    def _is_off_center(num_cols: int, padding_left: int, padding_right: int) -> bool:
        center_idx_padded = (num_cols + padding_left + padding_right) // 2
        center_idx_unpadded = num_cols // 2
        return center_idx_padded - padding_left != center_idx_unpadded

    def generate_mask(
            self,
            num_frames: int,
            num_cols: int,
            acceleration: int,
            padding_left: int = 0,
            padding_right: int = 0,
            augment: bool = False,
    ) -> np.ndarray:
        if self._is_off_center(num_cols, padding_left, padding_right):
            raise NotImplementedError('GRO does not support off-center masking caused by uneven padding')
        num_samples_per_frame = round(num_cols / acceleration)
        param = GROParam(PE=num_cols, FR=num_frames, n=num_samples_per_frame, E=1)
        offset = self.rng.random() if augment else 0
        samp = GRO(param, offset=offset)
        return (samp.T[0] > 0).astype(np.float32)

    def __call__(
            self,
            num_frames: int,
            num_cols: int,
            seed: float | Sequence[float] | None = None,
            augment: bool = False,
            padding_left: int = 0,
            padding_right: int = 0,
    ) -> np.ndarray:
        with _temp_seed(self.rng, seed):
            acceleration = int(self.rng.choice(self.accelerations))
            mask = self.generate_mask(
                num_frames, num_cols, acceleration, padding_left, padding_right, augment,
            )
        assert mask.ndim == 2, f'Mask should have 2 dimensions, but has {mask.ndim}'
        assert mask.shape[0] == num_frames, 'Temporal size of mask and target shape do not match'
        assert mask.shape[1] == num_cols, 'Number of columns of mask and target shape do not match'
        return (mask > 0).astype(np.uint8)
