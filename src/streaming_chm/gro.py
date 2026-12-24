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
