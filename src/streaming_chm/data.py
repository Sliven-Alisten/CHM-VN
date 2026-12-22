"""Data adapter for the LabMRI HDF5 volumes and CineVN GRO sampling."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import h5py
import numpy as np
import torch

from .fft_sense import estimate_sens_from_kspace, ifft2c


@dataclass
class VolumeSample:
    """One volume (sequence axis) returned without a batch dimension."""

    kspace: torch.Tensor        # [T, C, H, W] complex64, full k-space
    target_mag: torch.Tensor    # [T, H, W] float32, |image_sos|
    volume_id: str
    sequence_id: int = 0


def _strip_batch(arr: np.ndarray, name: str) -> np.ndarray:
    if arr.ndim == 5 and arr.shape[0] == 1:
        return arr[0]
    if arr.ndim == 4:
        return arr
    raise ValueError(f'Unexpected {name} shape {arr.shape}; expected (1, T, H, W, C) or (T, H, W, C)')


def load_volume(path: str | Path, max_frames: int | None = None, sequence_id: int = 0) -> VolumeSample:
    """Load one HDF5 volume and convert to per-frame tensors.

    kData (1, T, H, W, C) -> kspace [T, C, H, W] (permute 0,1,4,2,3 after batch strip).
    image_sos (1, T, H, W, 1) -> target_mag [T, H, W] = abs(image_sos[..., 0]).
    For this dataset the Z slice index is treated as an ordered proxy sequence axis.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    with h5py.File(path, 'r') as hf:
        if 'kData' not in hf or 'image_sos' not in hf:
            raise KeyError(f'{path} must contain kData and image_sos datasets')
        k_data = _strip_batch(np.asarray(hf['kData']), 'kData')
        sos = _strip_batch(np.asarray(hf['image_sos']), 'image_sos')
    if k_data.shape[:3] != sos.shape[:3]:
        raise ValueError(f'kData spatial shape {k_data.shape[:3]} and image_sos {sos.shape[:3]} differ')
    if sos.shape[-1] != 1:
        raise ValueError(f'image_sos last dim should be 1, got {sos.shape}')

    if max_frames is not None:
        k_data = k_data[:max_frames]
        sos = sos[:max_frames]

    # [T, H, W, C] -> [T, C, H, W]
    kspace = torch.from_numpy(np.ascontiguousarray(k_data.transpose(0, 3, 1, 2))).to(torch.complex64)
    target_mag = torch.from_numpy(np.ascontiguousarray(np.abs(sos[..., 0]).astype(np.float32)))
    if not torch.isfinite(kspace.real).all() or not torch.isfinite(kspace.imag).all():
        raise ValueError(f'Non-finite kData in {path}')
    return VolumeSample(
        kspace=kspace,
        target_mag=target_mag,
        volume_id=path.stem,
        sequence_id=sequence_id,
    )


def discover_h5_files(root: str | Path) -> list[Path]:
    root = Path(root)
    if root.is_file():
        return [root]
    if not root.is_dir():
        raise FileNotFoundError(root)
    files = sorted(root.glob('*.h5'))
    if not files:
        raise FileNotFoundError(f'No .h5 files found in {root}')
    return files


def _hash_unit(name: str, seed: int) -> float:
    digest = hashlib.sha256(f'{seed}:{name}'.encode('utf-8')).hexdigest()
    return int(digest[:12], 16) / float(16 ** 12)


def split_volume_files(
        files: Sequence[str | Path],
        val_fraction: float = 0.1,
        test_fraction: float = 0.1,
        seed: int = 42,
        train_files: Sequence[str | Path] | None = None,
        val_files: Sequence[str | Path] | None = None,
        test_files: Sequence[str | Path] | None = None,
) -> dict[str, list[Path]]:
    """Volume-level split (no patient/volume appears in more than one split)."""
    files = [Path(f) for f in files]
    if train_files is not None or val_files is not None or test_files is not None:
        explicit = {
            'train': [Path(f) for f in (train_files or [])],
            'val': [Path(f) for f in (val_files or [])],
            'test': [Path(f) for f in (test_files or [])],
        }
        seen: dict[str, str] = {}
        for split, split_files in explicit.items():
            for f in split_files:
                if not f.is_file():
                    raise FileNotFoundError(f)
                key = f.resolve().as_posix()
                if key in seen:
                    raise ValueError(f'Volume {f} appears in both {seen[key]} and {split} splits')
                seen[key] = split
        return explicit

    if val_fraction < 0 or test_fraction < 0 or val_fraction + test_fraction >= 1:
        raise ValueError('val_fraction and test_fraction must be non-negative and sum to less than 1')
    splits: dict[str, list[Path]] = {'train': [], 'val': [], 'test': []}
    for f in files:
        u = _hash_unit(f.name, seed)
        if u < test_fraction:
            splits['test'].append(f)
        elif u < test_fraction + val_fraction:
            splits['val'].append(f)
        else:
            splits['train'].append(f)
    if len(files) >= 3:
        # guarantee all splits non-empty for small sets
        for split in ('test', 'val'):
            if not splits[split]:
                donor = 'train' if len(splits['train']) > 1 else ('val' if split == 'test' else 'test')
                if splits[donor]:
                    splits[split].append(splits[donor].pop())
    return splits


def generate_gro_mask(
        num_frames: int,
        height: int,
        width: int,
        acceleration: int = 8,
        seed: int | None = None,
        augment: bool = False,
        device: str | torch.device = 'cpu',
) -> torch.Tensor:
    """Generate a GRO mask via CineVN's existing GROMaskFunc.

    Returns:
        Float mask [T, 1, H, W] (all readout rows share the same phase-encode mask).
        Applying it to kspace [T, C, H, W] yields y = M * kData.
    """
    # Import lazily so the exact CineVN GRO implementation is reused.
    from cinevn.data.subsample import GROMaskFunc

    mask_func = GROMaskFunc(accelerations=[int(acceleration)])
    mask_2d = mask_func(num_frames=num_frames, num_cols=width, seed=seed, augment=augment)  # [T, W]
    mask = torch.from_numpy(np.asarray(mask_2d, dtype=np.float32))  # [T, W]
    mask = mask.view(num_frames, 1, 1, width).expand(num_frames, 1, height, width).contiguous()
    return mask.to(device)


def prepare_observed_data(
        kspace: torch.Tensor,
        mask: torch.Tensor,
        calib_lines: int | None = 16,
        smooth_sigma: float = 2.0,
        sens_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply mask and estimate per-frame coil sensitivities from measured data only.

    Args:
        kspace: Full k-space [T, C, H, W] or [B, T, C, H, W] complex.
        mask: Float mask [T, 1, H, W] or [B, T, 1, H, W].

    Returns:
        (y_meas, sens): same leading shapes, y_meas = mask * kspace,
        sens estimated from y_meas with central calibration lines only.
    """
    if mask.ndim != kspace.ndim or mask.shape[-2:] != kspace.shape[-2:]:
        raise ValueError(f'Mask shape {tuple(mask.shape)} is incompatible with kspace {tuple(kspace.shape)}')
    y_meas = kspace * mask
    sens = estimate_sens_from_kspace(
        y_meas, mask, calib_lines=calib_lines, smooth_sigma=smooth_sigma, eps=sens_eps,
    )
    return y_meas, sens


class StreamingVolumeDataset(torch.utils.data.Dataset):
    """Minimal volume-level dataset; returns one sequence without batch dim."""

    def __init__(self, files: Sequence[str | Path], max_frames: int | None = None):
        self.files = [Path(f) for f in files]
        self.max_frames = max_frames

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> dict:
        sample = load_volume(self.files[index], max_frames=self.max_frames, sequence_id=index)
        return {
            'kspace': sample.kspace,
            'target_mag': sample.target_mag,
            'volume_id': sample.volume_id,
            'sequence_id': sample.sequence_id,
        }


def data_check(path: str | Path) -> dict:
    """Return shapes and FFT / RSS consistency checks for one HDF5 file."""
    path = Path(path)
    sample = load_volume(path, sequence_id=0)
    with h5py.File(path, 'r') as hf:
        k_data = _strip_batch(np.asarray(hf['kData']), 'kData')
        image_coil = _strip_batch(np.asarray(hf['image_coil']), 'image_coil') \
            if 'image_coil' in hf else None
        image_sos = _strip_batch(np.asarray(hf['image_sos']), 'image_sos')
    info = {
        'file': str(path),
        'volume_id': sample.volume_id,
        'num_frames': int(sample.kspace.shape[0]),
        'num_coils': int(sample.kspace.shape[1]),
        'height': int(sample.kspace.shape[2]),
        'width': int(sample.kspace.shape[3]),
        'kspace_shape': tuple(sample.kspace.shape),
        'target_shape': tuple(sample.target_mag.shape),
    }
    if image_coil is not None:
        coil = torch.from_numpy(np.ascontiguousarray(image_coil.transpose(0, 3, 1, 2))).to(torch.complex64)[0]
        k0 = sample.kspace[0]
        reco = ifft2c(k0)
        rel_err = float(torch.linalg.norm(reco - coil) / (torch.linalg.norm(coil) + 1e-12))
        rss = torch.sqrt((coil.abs() ** 2).sum(dim=0))
        rss_err = float(torch.linalg.norm(rss - sample.target_mag[0]) / (torch.linalg.norm(sample.target_mag[0]) + 1e-12))
        info['ifft2c_vs_image_coil_rel_err'] = rel_err
        info['rss_vs_image_sos_rel_err'] = rss_err
    return info
