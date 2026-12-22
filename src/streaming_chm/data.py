"""Data adapter for the LabMRI HDF5 volumes and CineVN GRO sampling."""

from __future__ import annotations

import hashlib
import json
import random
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
        'input_check': {},
    }
    if sample_check:
        for split in ('train', 'val', 'test'):
            first_name = splits[split][0]
            path = data_root / first_name
            sample = load_volume(path)
            t, c, h, w = sample.kspace.shape
            mask_seed = mask_seed_for_volume(int(seed), sample.volume_id, epoch=None)
            mask = generate_gro_mask(
                num_frames=t, height=h, width=w, acceleration=acceleration, seed=mask_seed, device='cpu',
            )
            y, sens = prepare_observed_data(
                sample.kspace, mask, calib_lines=calib_lines, smooth_sigma=smooth_sigma, sens_eps=sens_eps,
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
) -> torch.Tensor:
    """Generate a GRO mask using the local port of CineVN's GROMaskFunc.

    Returns:
        Float mask [T, 1, H, W] (all readout rows share the same phase-encode mask).
        Applying it to kspace [T, C, H, W] yields y = M * kData.
    """
    from .gro import GROMaskFunc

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
