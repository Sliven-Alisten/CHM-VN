"""Data adapter for the LabMRI HDF5 volumes and CineVN GRO sampling."""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import h5py
import numpy as np
import torch

from .cg import complex_cg, relative_residual
from .fft_sense import (
    acs_sampling_coverage, estimate_sens_from_kspace, fft2c, ifft2c, sense_adjoint, sense_forward,
)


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


def mask_seed_for_volume(base_seed: int, volume_id: str, epoch: int | None = None) -> int:
    """Deterministic GRO mask seed for a volume (validation/test uses epoch=None)."""
    tag = 'fixed' if epoch is None else str(epoch)
    digest = hashlib.sha256(f'{base_seed}:{volume_id}:{tag}'.encode('utf-8')).hexdigest()
    return int(digest[:8], 16) % (2 ** 31 - 1)


def split_filenames_exact(
        files: Sequence[str | Path],
        train_fraction: float = 0.8,
        val_fraction: float = 0.1,
        test_fraction: float = 0.1,
        seed: int = 42,
) -> dict[str, list[str]]:
    """Deterministic volume-level split with exact (rounded) 8:1:1 counts.

    Files are sorted by name, shuffled with `random.Random(seed)`, then assigned
    to train/val/test without overlap. For 155 volumes with default fractions
    this yields train=124, val=15, test=16.
    """
    names = [Path(f).name for f in files]
    if len(names) != len(set(names)):
        raise ValueError('Duplicate file names found while splitting')
    if len(names) < 3:
        raise ValueError(f'At least 3 volumes are required for a non-empty train/val/test split, got {len(names)}')
    total = abs(train_fraction + val_fraction + test_fraction - 1.0)
    if total > 1e-6:
        raise ValueError('train_fraction + val_fraction + test_fraction must equal 1.0')
    if min(train_fraction, val_fraction, test_fraction) < 0:
        raise ValueError('Split fractions must be non-negative')

    n = len(names)
    n_train = int(n * train_fraction)
    n_val = int(n * val_fraction)
    n_test = n - n_train - n_val
    if n_val < 1:
        n_val = 1
        n_train -= 1
    if n_test < 1:
        n_test = 1
        n_train -= 1
    if n_train < 1:
        raise ValueError(f'Cannot form a non-empty split for {n} volumes')

    shuffled = sorted(names)
    random.Random(seed).shuffle(shuffled)
    train = shuffled[:n_train]
    val = shuffled[n_train:n_train + n_val]
    test = shuffled[n_train + n_val:n_train + n_val + n_test]
    return {'train': train, 'val': val, 'test': test}


def validate_volume_file(path: str | Path) -> dict:
    """Fast metadata validation of one HDF5 volume (no full-array read)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    with h5py.File(path, 'r') as hf:
        missing = [key for key in ('kData', 'image_sos') if key not in hf]
        if missing:
            raise ValueError(f'{path.name}: missing required datasets {missing}')
        k_ds = hf['kData']
        s_ds = hf['image_sos']
        k_shape = tuple(int(v) for v in k_ds.shape)
        s_shape = tuple(int(v) for v in s_ds.shape)
        k_dtype = str(k_ds.dtype)
        s_dtype = str(s_ds.dtype)
        coil_shape = tuple(int(v) for v in hf['image_coil'].shape) if 'image_coil' in hf else None
    if len(k_shape) == 5 and k_shape[0] == 1:
        t, h, w, c = k_shape[1], k_shape[2], k_shape[3], k_shape[4]
    elif len(k_shape) == 4:
        t, h, w, c = k_shape[0], k_shape[1], k_shape[2], k_shape[3]
    else:
        raise ValueError(f'{path.name}: unexpected kData shape {k_shape}')
    if len(s_shape) == 5 and s_shape[0] == 1:
        st, sh, sw, sc = s_shape[1], s_shape[2], s_shape[3], s_shape[4]
    elif len(s_shape) == 4:
        st, sh, sw, sc = s_shape[0], s_shape[1], s_shape[2], s_shape[3]
    else:
        raise ValueError(f'{path.name}: unexpected image_sos shape {s_shape}')
    if (t, h, w) != (st, sh, sw) or sc != 1:
        raise ValueError(f'{path.name}: kData {k_shape} and image_sos {s_shape} are incompatible')
    if t < 1 or c < 1 or h < 1 or w < 1:
        raise ValueError(f'{path.name}: invalid kData shape {k_shape}')
    if 'complex' not in k_dtype or 'complex' not in s_dtype:
        raise ValueError(f'{path.name}: expected complex kData/image_sos, got {k_dtype}/{s_dtype}')
    if coil_shape is not None and coil_shape != k_shape:
        raise ValueError(f'{path.name}: image_coil shape {coil_shape} != kData shape {k_shape}')
    return {
        'file': path.name,
        'num_frames': t,
        'num_coils': c,
        'height': h,
        'width': w,
        'kData_shape': k_shape,
        'image_sos_shape': s_shape,
        'kData_dtype': k_dtype,
        'image_sos_dtype': s_dtype,
    }


def volume_shape_counts(paths: Sequence[str | Path], max_frames: int | None = None) -> dict[tuple[int, int, int], int]:
    """Count total frames per (coils, height, width) from HDF5 metadata only."""
    counts: dict[tuple[int, int, int], int] = {}
    for path in paths:
        try:
            with h5py.File(Path(path), 'r') as hf:
                if 'kData' not in hf:
                    continue
                shape = tuple(int(v) for v in hf['kData'].shape)
        except Exception:  # noqa: BLE001 - unreadable volumes fall back to eager path
            continue
        if len(shape) == 5 and shape[0] == 1:
            t, h, w, c = shape[1], shape[2], shape[3], shape[4]
        elif len(shape) == 4:
            t, h, w, c = shape
        else:
            continue
        if max_frames is not None:
            t = min(t, int(max_frames))
        if t < 1 or c < 1 or h < 1 or w < 1:
            continue
        key = (int(c), int(h), int(w))
        counts[key] = counts.get(key, 0) + int(t)
    return counts


def prepare_dataset(
        data_root: str | Path,
        manifest_path: str | Path,
        train_fraction: float = 0.8,
        val_fraction: float = 0.1,
        test_fraction: float = 0.1,
        seed: int = 42,
        force: bool = False,
        acceleration: int = 8,
        calib_lines: int | None = 16,
        smooth_sigma: float = 2.0,
        sens_eps: float = 1e-6,
        sample_check: bool = True,
        sampling_mode: str = 'gro_acs',
        acs_lines: int = 16,
) -> dict:
    """Validate volumes, create a deterministic 8:1:1 split manifest and prepare
    model-ready input checks.

    Outputs in the manifest directory:
      - split_manifest.json (all names, counts, seed, ratios)
      - train.txt / val.txt / test.txt (one file name per line)
      - prepare_report.json (shape summary and per-split model-input check)
    """
    data_root = Path(data_root)
    manifest_path = Path(manifest_path)
    files = discover_h5_files(data_root)
    current_names = sorted(p.name for p in files)

    if manifest_path.is_file() and not force:
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        manifest_names = sorted(n for names in manifest['splits'].values() for n in names)
        if manifest_names != current_names:
            raise ValueError(
                f'Existing split manifest {manifest_path} does not match files in {data_root}; '
                'rerun prepare with --force to regenerate.'
            )
        load_split_manifest(manifest_path, data_root)
        report_path = manifest_path.parent / 'prepare_report.json'
        report = json.loads(report_path.read_text(encoding='utf-8')) if report_path.is_file() else {
            'counts': manifest.get('counts', {k: len(v) for k, v in manifest['splits'].items()}),
            'seed': manifest.get('seed'),
            'ratios': manifest.get('ratios'),
        }
        report.setdefault('patient_isolation', {
            'patient_ids_available': False,
            'method': 'volume-level 8:1:1 split',
            'limitation': 'These example filenames provide no verified patient identifiers; splits are disjoint '
                          'at volume level but cannot guarantee patient-level isolation.',
        })
        report['sampling'] = {
            'sampling_mode': sampling_mode,
            'acceleration': int(acceleration),
            'acs_lines': int(acs_lines),
            'calib_lines': calib_lines,
        }
        if sample_check:
            report['input_check'] = {}
            for split in ('train', 'val', 'test'):
                names = manifest['splits'][split]
                if not names:
                    continue
                first_name = names[0]
                sample = load_volume(data_root / first_name)
                t, _, h, w = sample.kspace.shape
                mask_seed = mask_seed_for_volume(int(seed), sample.volume_id, epoch=None)
                mask = generate_gro_mask(
                    num_frames=t, height=h, width=w, acceleration=acceleration,
                    sampling_mode=sampling_mode, acs_lines=acs_lines, calib_lines=calib_lines,
                    seed=mask_seed, device='cpu',
                )
                y, sens = prepare_observed_data(
                    sample.kspace, mask, calib_lines=calib_lines, smooth_sigma=smooth_sigma,
                    sens_eps=sens_eps, sampling_mode=sampling_mode, acs_lines=acs_lines,
                    acceleration=acceleration,
                )
                report['input_check'][split] = {
                    'file': first_name,
                    'volume_id': sample.volume_id,
                    'kspace_shape': list(sample.kspace.shape),
                    'target_shape': list(sample.target_mag.shape),
                    'mask_shape': list(mask.shape),
                    'mask_seed': mask_seed,
                    'y_shape': list(y.shape),
                    'sens_shape': list(sens.shape),
                    'all_finite': bool(
                        torch.isfinite(y.real).all() and torch.isfinite(y.imag).all()
                        and torch.isfinite(sens.real).all() and torch.isfinite(sens.imag).all()
                        and torch.isfinite(sample.target_mag).all()
                    ),
                }
            report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
        return {'manifest': manifest, 'report': report, 'reused': True}

    splits = split_filenames_exact(
        files, train_fraction=train_fraction, val_fraction=val_fraction, test_fraction=test_fraction, seed=seed,
    )
    infos = [validate_volume_file(data_root / name) for name in current_names]
    shape_counts: dict[str, int] = {}
    for info in infos:
        key = f"{info['num_frames']}x{info['height']}x{info['width']}x{info['num_coils']}"
        shape_counts[key] = shape_counts.get(key, 0) + 1

    manifest = {
        'format': 'streaming_chm_split_v1',
        'source_dir': str(data_root.resolve()),
        'seed': int(seed),
        'ratios': {'train': train_fraction, 'val': val_fraction, 'test': test_fraction},
        'counts': {split: len(names) for split, names in splits.items()},
        'splits': splits,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    for split, names in splits.items():
        (manifest_path.parent / f'{split}.txt').write_text('\n'.join(names) + '\n', encoding='utf-8')

    report = {
        'manifest': str(manifest_path),
        'data_root': str(data_root),
        'seed': int(seed),
        'ratios': manifest['ratios'],
        'counts': manifest['counts'],
        'total_volumes': len(files),
        'shape_summary': shape_counts,
        'patient_isolation': {
            'patient_ids_available': False,
            'method': 'volume-level 8:1:1 split',
            'limitation': 'These example filenames provide no verified patient identifiers; splits are disjoint '
                          'at volume level but cannot guarantee patient-level isolation.',
        },
        'input_check': {},
        'sampling': {
            'sampling_mode': sampling_mode,
            'acceleration': int(acceleration),
            'acs_lines': int(acs_lines),
            'calib_lines': calib_lines,
        },
    }
    if sample_check:
        for split in ('train', 'val', 'test'):
            first_name = splits[split][0]
            path = data_root / first_name
            sample = load_volume(path)
            t, c, h, w = sample.kspace.shape
            mask_seed = mask_seed_for_volume(int(seed), sample.volume_id, epoch=None)
            mask = generate_gro_mask(
                num_frames=t, height=h, width=w, acceleration=acceleration,
                sampling_mode=sampling_mode, acs_lines=acs_lines, calib_lines=calib_lines,
                seed=mask_seed, device='cpu',
            )
            y, sens = prepare_observed_data(
                sample.kspace, mask, calib_lines=calib_lines, smooth_sigma=smooth_sigma,
                sens_eps=sens_eps, sampling_mode=sampling_mode, acs_lines=acs_lines,
                acceleration=acceleration,
            )
            report['input_check'][split] = {
                'file': first_name,
                'volume_id': sample.volume_id,
                'kspace_shape': list(sample.kspace.shape),
                'target_shape': list(sample.target_mag.shape),
                'mask_shape': list(mask.shape),
                'mask_seed': mask_seed,
                'y_shape': list(y.shape),
                'sens_shape': list(sens.shape),
                'all_finite': bool(
                    torch.isfinite(y.real).all() and torch.isfinite(y.imag).all()
                    and torch.isfinite(sens.real).all() and torch.isfinite(sens.imag).all()
                    and torch.isfinite(sample.target_mag).all()
                ),
            }
    report_path = manifest_path.parent / 'prepare_report.json'
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    return {'manifest': manifest, 'report': report, 'reused': False}


def load_split_manifest(manifest_path: str | Path, data_root: str | Path) -> dict[str, list[Path]]:
    """Load a split manifest and resolve file paths under `data_root`."""
    manifest_path = Path(manifest_path)
    data_root = Path(data_root)
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    splits = manifest.get('splits')
    if not isinstance(splits, dict) or set(splits) != {'train', 'val', 'test'}:
        raise ValueError(f'Invalid split manifest {manifest_path}: expected train/val/test keys')
    resolved: dict[str, list[Path]] = {}
    seen: set[str] = set()
    for split in ('train', 'val', 'test'):
        names = splits[split]
        if not isinstance(names, list) or len(names) == 0:
            raise ValueError(f'Split {split} in {manifest_path} is empty')
        paths: list[Path] = []
        for name in names:
            if not isinstance(name, str) or Path(name).name != name:
                raise ValueError(f'Invalid file entry {name!r} in {manifest_path}')
            if name in seen:
                raise ValueError(f'File {name} appears in multiple splits of {manifest_path}')
            seen.add(name)
            path = data_root / name
            if not path.is_file():
                raise FileNotFoundError(f'{path} listed in {manifest_path} does not exist')
            paths.append(path)
        resolved[split] = paths
    return resolved


def generate_gro_mask(
        num_frames: int,
        height: int,
        width: int,
        acceleration: int = 8,
        seed: int | None = None,
        augment: bool = False,
        device: str | torch.device = 'cpu',
        sampling_mode: str = 'gro_acs',
        acs_lines: int = 16,
        calib_lines: int | None = 16,
) -> torch.Tensor:
    """Generate a binary GRO or fixed-ACS GRO mask [T,1,H,W].

    ``sampling_mode='gro'`` preserves the original local CineVN GROMaskFunc output.
    Configuration defaults to ``gro_acs``; direct callers may request legacy ``gro``.
    ACS-GRO fixes the complete central ACS and selects exactly the remaining line
    budget from a balanced outer GRO candidate set.

    Returns:
        Float mask [T, 1, H, W] with values strictly in {0.0, 1.0} (all readout rows
        share the same phase-encode mask). Applying it to kspace [T, C, H, W] yields
        y = M * kData.
    """
    from .gro import GROMaskFunc, generate_gro_acs_mask

    if sampling_mode == 'gro':
        mask_func = GROMaskFunc(accelerations=[int(acceleration)])
        mask_2d = mask_func(num_frames=num_frames, num_cols=width, seed=seed, augment=augment)
    elif sampling_mode == 'gro_acs':
        if calib_lines is None or isinstance(calib_lines, bool) or not isinstance(calib_lines, int) or calib_lines <= 0:
            raise ValueError(
                f'gro_acs requires positive integer calib_lines, got {calib_lines!r}'
            )
        if calib_lines > acs_lines:
            raise ValueError(
                f'gro_acs requires calib_lines <= acs_lines, got calib_lines={calib_lines}, '
                f'acs_lines={acs_lines}'
            )
        mask_2d = generate_gro_acs_mask(
            num_frames=num_frames, width=width, acceleration=acceleration,
            acs_lines=acs_lines, seed=seed, augment=augment,
        )
    else:
        raise ValueError(f"sampling_mode must be 'gro' or 'gro_acs', got {sampling_mode!r}")
    mask = torch.from_numpy((np.asarray(mask_2d) > 0).astype(np.float32))  # [T, W], strictly {0, 1}
    mask = mask.view(num_frames, 1, 1, width).expand(num_frames, 1, height, width).contiguous()
    return mask.to(device)


def prepare_observed_data(
        kspace: torch.Tensor,
        mask: torch.Tensor,
        calib_lines: int | None = 16,
        smooth_sigma: float = 2.0,
        sens_eps: float = 1e-6,
        verbose: bool = False,
        sampling_mode: str = 'gro_acs',
        acs_lines: int = 16,
        acceleration: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply binary mask and estimate per-frame coil sensitivities from measured data only.

    Args:
        kspace: Full k-space [T, C, H, W] or [B, T, C, H, W] complex.
        mask: Sampling mask [T, 1, H, W] or [B, T, 1, H, W] (binarized via `mask > 0`).
        verbose: If True, forward to `estimate_sens_from_kspace` to print per-frame ACS coverage.

    Returns:
        (y_meas, sens): same leading shapes, y_meas = mask * kspace (binary mask),
        sens estimated from y_meas with central calibration lines only.
    """
    if mask.ndim != kspace.ndim or mask.shape[-2:] != kspace.shape[-2:]:
        raise ValueError(f'Mask shape {tuple(mask.shape)} is incompatible with kspace {tuple(kspace.shape)}')
    if mask.is_complex():
        raise TypeError('mask must be real-valued')
    mask_bin = (mask > 0).to(device=kspace.device, dtype=kspace.real.dtype)
    y_meas = kspace * mask_bin
    sens = estimate_sens_from_kspace(
        y_meas, mask_bin, calib_lines=calib_lines, smooth_sigma=smooth_sigma, eps=sens_eps,
        verbose=verbose, sampling_mode=sampling_mode, acs_lines=acs_lines,
        configured_acceleration=acceleration,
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
        'kData_axes': 'B,Z,H,W,C -> loaded [T,C,H,W]',
        'image_sos_axes': 'B,T,H,W,1 -> target_mag [T,H,W] = abs(image_sos[...,0])',
        'target_scale': {
            'max': float(sample.target_mag.max().item()),
            'min': float(sample.target_mag.min().item()),
            'mean': float(sample.target_mag.mean().item()),
            'note': 'GT scale is supervision/evaluation only and never enters model.step',
        },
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


def acs_coverage(mask: torch.Tensor, calib_lines: int | None = 16,
                 sampling_mode: str = 'gro_acs', acs_lines: int = 16,
                 acceleration: int = 8) -> dict:
    """Report actual measured coverage of the central ACS calibration window.

    GRO lines are not automatically added; incomplete ACS coverage is reported
    so data/sampling issues are visible before training. Also reports total_lines,
    sampled_lines and actual acceleration total_lines / sampled_lines.
    """
    return acs_sampling_coverage(
        mask, calib_lines=calib_lines, sampling_mode=sampling_mode,
        acs_lines=acs_lines, configured_acceleration=acceleration,
    )


def sensitivity_normalization_stats(sens: torch.Tensor) -> dict:
    """RSS-normalization diagnostics for coil sensitivity maps [..., C, H, W]."""
    if not torch.is_tensor(sens):
        raise TypeError('sens must be a tensor')
    s = sens.detach().to(torch.complex64 if sens.is_complex() else torch.float32)
    if s.ndim < 3:
        raise ValueError(f'sens must be [..., C, H, W], got {tuple(sens.shape)}')
    rss = s.abs().square().sum(dim=-3).sqrt()
    finite = bool(torch.isfinite(s.real if s.is_complex() else s).all())
    rss_cpu = rss.float().cpu()
    signal = rss_cpu > (0.1 * rss_cpu.amax().clamp_min(1e-12))
    signal_mean = float(rss_cpu[signal].mean()) if bool(signal.any()) else 0.0
    return {
        'all_finite': finite,
        'rss_min': float(rss_cpu.min()),
        'rss_max': float(rss_cpu.max()),
        'rss_mean': float(rss_cpu.mean()),
        'rss_std': float(rss_cpu.std()),
        'rss_mean_on_signal': signal_mean,
        'rss_max_excess_over_one': float((rss_cpu - 1.0).max()),
        'fraction_rss_gt_one': float((rss_cpu > 1.0 + 1e-4).float().mean()),
        'note': 'Sensitivities are estimated only from current frame measured ACS lines; no GT/future data.',
    }


def image_residual_stats(pred_mag: torch.Tensor, target_mag: torch.Tensor, eps: float = 1e-12) -> dict:
    """Direction/scale/error diagnostics between two magnitude tensors."""
    p = pred_mag.detach().float().cpu()
    g = target_mag.detach().float().cpu()
    if p.shape != g.shape:
        raise ValueError(f'pred_mag shape {tuple(p.shape)} != target_mag {tuple(g.shape)}')
    diff = p - g
    p_norm = torch.linalg.vector_norm(p)
    g_norm = torch.linalg.vector_norm(g)
    return {
        'rel_l2': float(torch.linalg.vector_norm(diff) / (g_norm + eps)),
        'cosine_similarity': float((p * g).sum() / (p_norm * g_norm + eps)),
        'least_squares_target_over_pred': float((p * g).sum() / (p.square().sum() + eps)),
        'max_abs_error': float(diff.abs().max()) if diff.numel() else 0.0,
        'pred_mean': float(p.mean()) if p.numel() else 0.0,
        'target_mean': float(g.mean()) if g.numel() else 0.0,
    }


def full_sampling_reconstructions(sample: VolumeSample, sens: torch.Tensor | None = None, fft_norm: str = 'ortho'):
    """Offline full-sampling references: Full RSS and (optional) Full SENSE."""
    kspace = sample.kspace.to(device=sens.device if sens is not None else sample.kspace.device)
    reco_coil = ifft2c(kspace, norm=fft_norm)  # [T, C, H, W]
    full_rss = torch.sqrt(reco_coil.abs().square().sum(dim=-3))  # [T, H, W]
    full_sense = None
    if sens is not None:
        full_sense = (reco_coil * sens.conj()).sum(dim=-3).abs()  # [T, H, W]
    return full_rss, full_sense


def full_sampling_diagnostics(sample: VolumeSample, sens: torch.Tensor, fft_norm: str = 'ortho') -> dict:
    """Full-sampling diagnostics strictly isolated from model inputs."""
    full_rss, full_sense = full_sampling_reconstructions(sample, sens=sens, fft_norm=fft_norm)
    target = sample.target_mag.to(device=full_rss.device)
    return {
        'full_rss_vs_gt': image_residual_stats(full_rss, target),
        'full_sense_vs_gt': image_residual_stats(full_sense, target),
        'full_sampling_reference_only': True,
        'isolated_from_model_input': True,
        'note': 'Full k-space is used only for offline diagnostics; model.step never receives it.',
    }


def fft_roundtrip_error(x: torch.Tensor, fft_norm: str = 'ortho', eps: float = 1e-12) -> float:
    """Relative FFT/IFFT roundtrip error."""
    y = ifft2c(fft2c(x, norm=fft_norm), norm=fft_norm)
    return float(torch.linalg.vector_norm(y - x) / (torch.linalg.vector_norm(x) + eps))


def sense_adjoint_relative_error(
        x: torch.Tensor,
        y: torch.Tensor,
        sens: torch.Tensor,
        mask: torch.Tensor,
        fft_norm: str = 'ortho',
) -> float:
    """Relative error of <A x, y> = <x, A^H y>."""
    ax = sense_forward(x, sens, mask, norm=fft_norm)
    ahy = sense_adjoint(y, sens, mask, norm=fft_norm)
    lhs = (ax.conj() * y).real.sum()
    rhs = (x.conj() * ahy).real.sum()
    denom = torch.maximum(lhs.abs(), rhs.abs()).clamp_min(1e-12)
    return float((lhs - rhs).abs() / denom)


def _flatten_measurement(y_meas: torch.Tensor, mask: torch.Tensor, sens: torch.Tensor):
    if not torch.is_complex(y_meas) or y_meas.ndim < 3:
        raise ValueError(f'y_meas must be complex [..., C, H, W], got {tuple(y_meas.shape)}')
    if sens.shape != y_meas.shape:
        raise ValueError('sens must match y_meas shape')
    lead = y_meas.shape[:-3]
    n = int(math.prod(lead)) if lead else 1
    h, w = y_meas.shape[-2:]
    yf = y_meas.reshape(n, y_meas.shape[-3], h, w)
    sensf = sens.reshape(n, y_meas.shape[-3], h, w)
    if mask.ndim == y_meas.ndim - 1 and mask.shape[-2:] == (h, w):
        mask = mask.unsqueeze(-3)
    if mask.ndim != y_meas.ndim or mask.shape[-2:] != (h, w):
        raise ValueError(f'mask shape {tuple(mask.shape)} incompatible with y_meas {tuple(y_meas.shape)}')
    mf = mask.reshape(n, mask.shape[-3], h, w).to(device=y_meas.device, dtype=y_meas.real.dtype)
    return yf, mf, sensf, lead


def zero_filled_reconstruction(
        y_meas: torch.Tensor,
        mask: torch.Tensor,
        sens: torch.Tensor,
        fft_norm: str = 'ortho',
) -> torch.Tensor:
    """Zero-filled SENSE adjoint reconstruction A^H y in physical scale."""
    yf, mf, sensf, lead = _flatten_measurement(y_meas, mask, sens)
    out = sense_adjoint(yf, sensf, mf, norm=fft_norm)
    return out.reshape(*lead, y_meas.shape[-2], y_meas.shape[-1])


def cg_diagnostic(
        y_meas: torch.Tensor,
        mask: torch.Tensor,
        sens: torch.Tensor,
        z: torch.Tensor | None = None,
        cg_iterations: int = 5,
        cg_lambda: float = 0.1,
        fft_norm: str = 'ortho',
        eps: float = 1e-12,
) -> dict:
    """Fixed-lambda CG linear-system residual vs measurement residual."""
    yf, mf, sensf, lead = _flatten_measurement(y_meas, mask, sens)
    if yf.dtype != torch.complex64:
        yf = yf.to(torch.complex64)
    if sensf.dtype != torch.complex64:
        sensf = sensf.to(torch.complex64)
    ahy = sense_adjoint(yf, sensf, mf, norm=fft_norm)
    if z is None:
        zf = ahy
    else:
        if z.shape[:-2] != y_meas.shape[:-3] or z.shape[-2:] != y_meas.shape[-2:]:
            raise ValueError(f'z shape {tuple(z.shape)} incompatible with y_meas {tuple(y_meas.shape)}')
        zf = z.reshape(yf.shape[0], y_meas.shape[-2], y_meas.shape[-1]).to(device=y_meas.device)
        if zf.dtype != torch.complex64:
            zf = zf.to(torch.complex64)

    def op(v: torch.Tensor) -> torch.Tensor:
        return sense_adjoint(sense_forward(v, sensf, mf, norm=fft_norm), sensf, mf, norm=fft_norm) + cg_lambda * v

    rhs = ahy + cg_lambda * zf
    x = complex_cg(op, rhs=rhs, x0=zf, steps=int(cg_iterations))
    lin = relative_residual(op, x, rhs, eps=eps)
    ax = sense_forward(x, sensf, mf, norm=fft_norm)
    diff_sq = (ax - yf).abs().pow(2).sum(dim=(-3, -2, -1))
    y_sq = yf.abs().pow(2).sum(dim=(-3, -2, -1))
    return {
        'lambda': float(cg_lambda),
        'steps': int(cg_iterations),
        'linear_system_relative_residual_mean': float(lin.mean()),
        'linear_system_relative_residual_max': float(lin.max()),
        'measurement_relative_residual_l2_mean': float((diff_sq.sqrt() / (y_sq.sqrt() + eps)).mean()),
        'measurement_relative_residual_energy_ratio': float(diff_sq.sum() / (y_sq.sum() + eps)),
        'all_finite': bool(torch.isfinite(x).all()),
    }


def no_learning_cg_reconstruct(
        y_meas: torch.Tensor,
        mask: torch.Tensor,
        sens: torch.Tensor,
        num_cascades: int = 10,
        cg_iterations: int = 5,
        cg_lambda: float = 0.1,
        fft_norm: str = 'ortho',
        phase_eps: float = 1e-8,
        eps: float = 1e-12,
) -> tuple[torch.Tensor, dict]:
    """Learning-free baseline: unrolled fixed-lambda CG with no learned residual."""
    if int(num_cascades) < 0 or int(cg_iterations) < 0 or int(cg_iterations) > 5:
        raise ValueError('num_cascades/cg_iterations out of supported range (0..5 per cascade)')
    yf, mf, sensf, lead = _flatten_measurement(y_meas, mask, sens)
    if yf.dtype != torch.complex64:
        yf = yf.to(torch.complex64)
    if sensf.dtype != torch.complex64:
        sensf = sensf.to(torch.complex64)

    def op(v: torch.Tensor) -> torch.Tensor:
        return sense_adjoint(sense_forward(v, sensf, mf, norm=fft_norm), sensf, mf, norm=fft_norm) + cg_lambda * v

    ahy = sense_adjoint(yf, sensf, mf, norm=fft_norm)
    x = ahy
    last_rhs = ahy
    last_z = ahy
    for _ in range(int(num_cascades)):
        mag = x.abs()
        z = mag * x / (mag + phase_eps)
        rhs = ahy + cg_lambda * z
        x = complex_cg(op, rhs=rhs, x0=z, steps=int(cg_iterations))
        last_rhs = rhs
        last_z = z
    if int(num_cascades) > 0:
        lin = relative_residual(op, x, last_rhs, eps=eps)
    else:
        lin = torch.zeros(x.shape[0], device=x.device, dtype=torch.float32)
    ax = sense_forward(x, sensf, mf, norm=fft_norm)
    diff_sq = (ax - yf).abs().pow(2).sum(dim=(-3, -2, -1))
    y_sq = yf.abs().pow(2).sum(dim=(-3, -2, -1))
    info = {
        'num_cascades': int(num_cascades),
        'cg_iterations': int(cg_iterations),
        'total_cg_steps': int(num_cascades) * int(cg_iterations),
        'lambda': float(cg_lambda),
        'linear_system_relative_residual_mean': float(lin.mean()),
        'measurement_relative_residual_l2_mean': float((diff_sq.sqrt() / (y_sq.sqrt() + eps)).mean()),
        'measurement_relative_residual_energy_ratio': float(diff_sq.sum() / (y_sq.sum() + eps)),
        'all_finite': bool(torch.isfinite(x).all()),
    }
    out = x.reshape(*lead, y_meas.shape[-2], y_meas.shape[-1])
    return out, info
