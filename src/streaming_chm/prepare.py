"""Data processing: split/validation command and per-volume model-input preparation."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from .config import resolve_data_root, resolve_path
from .data import (
    generate_gro_mask, load_volume, mask_seed_for_volume, prepare_dataset, prepare_observed_data,
)


def prepare_tensors(sample, cfg: dict, device: torch.device, epoch: int | None = None, verbose: bool = False):
    """Turn a loaded volume into model inputs with B=1 batch dimension.

    Only the current frame's measured data (GRO mask * k-space) and coil
    sensitivities estimated from that same measured frame are produced; the
    GT target is returned separately and never fed to model.step.
    """
    data_cfg = cfg['data']
    t, _, h, w = sample.kspace.shape
    seed = mask_seed_for_volume(int(data_cfg.get('mask_seed', 42)), sample.volume_id, epoch=epoch)
    mask = generate_gro_mask(
        num_frames=t, height=h, width=w,
        acceleration=int(data_cfg.get('acceleration', 8)),
        sampling_mode=data_cfg.get('sampling_mode', 'gro_acs'),
        acs_lines=int(data_cfg.get('acs_lines', 16)),
        seed=seed, device='cpu',
    ).unsqueeze(0).to(device=device, dtype=torch.float32)
    kspace = sample.kspace.unsqueeze(0).to(device=device)
    target = sample.target_mag.unsqueeze(0).to(device=device)
    y, sens = prepare_observed_data(
        kspace, mask,
        calib_lines=data_cfg.get('calib_lines', 16),
        smooth_sigma=float(data_cfg.get('sens_smooth_sigma', 2.0)),
        sens_eps=float(data_cfg.get('sens_eps', 1e-6)),
        sampling_mode=data_cfg.get('sampling_mode', 'gro_acs'),
        acs_lines=int(data_cfg.get('acs_lines', 16)),
        acceleration=int(data_cfg.get('acceleration', 8)),
        verbose=verbose,
    )
    return y, mask, sens, target


def prepare_volume(path: Path | str, cfg: dict, device: torch.device, epoch: int | None = None):
    """Load a volume, generate GRO mask, mask k-space and estimate sensitivities.

    Returns:
        (volume_id, y, mask, sens, target) with batch dimension B=1:
        y/sens [1,T,C,H,W], mask [1,T,1,H,W], target [1,T,H,W].
    """
    sample = load_volume(path, max_frames=cfg['data'].get('max_frames'))
    y, mask, sens, target = prepare_tensors(sample, cfg, device, epoch=epoch)
    return sample.volume_id, y, mask, sens, target


def run_prepare(cfg: dict, manifest: str | None = None, force: bool = False, no_input_check: bool = False) -> int:
    """Validate all H5 volumes, create/verify the 8:1:1 split manifest and check model inputs."""
    data_cfg = cfg['data']
    data_root = resolve_data_root(cfg)
    manifest_cfg = manifest or data_cfg.get('split_manifest')
    if not manifest_cfg:
        raise ValueError('data.split_manifest must be configured (or pass --manifest) for prepare')
    manifest_path = resolve_path(manifest_cfg)
    val_fraction = float(data_cfg.get('val_fraction', 0.1))
    test_fraction = float(data_cfg.get('test_fraction', 0.1))
    train_fraction = float(data_cfg.get('train_fraction', 1.0 - val_fraction - test_fraction))
    seed = int(data_cfg.get('split_seed', cfg.get('trainer', {}).get('seed', 42)))
    result = prepare_dataset(
        data_root=data_root,
        manifest_path=manifest_path,
        train_fraction=train_fraction,
        val_fraction=val_fraction,
        test_fraction=test_fraction,
        seed=seed,
        force=force,
        acceleration=int(data_cfg.get('acceleration', 8)),
        sampling_mode=data_cfg.get('sampling_mode', 'gro_acs'),
        acs_lines=int(data_cfg.get('acs_lines', 16)),
        calib_lines=data_cfg.get('calib_lines', 16),
        smooth_sigma=float(data_cfg.get('sens_smooth_sigma', 2.0)),
        sens_eps=float(data_cfg.get('sens_eps', 1e-6)),
        sample_check=not no_input_check,
    )
    print(f'[prepare] reused={result["reused"]} manifest={manifest_path}', flush=True)
    summary = {
        'counts': result['report'].get('counts'),
        'ratios': result['report'].get('ratios'),
        'seed': result['report'].get('seed'),
        'total_volumes': result['report'].get('total_volumes'),
        'shape_summary': result['report'].get('shape_summary'),
        'sampling': result['report'].get('sampling'),
        'input_check': result['report'].get('input_check'),
        'patient_isolation': result['report'].get('patient_isolation'),
    }
    print('[prepare]', json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0
