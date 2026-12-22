"""Configuration, path resolution, device/seed and model construction helpers."""

from __future__ import annotations

import inspect
import random
from pathlib import Path

import numpy as np
import torch
import yaml

from .data import discover_h5_files, load_split_manifest, split_volume_files
from .model import StreamingCHM

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / 'configs' / 'streaming_chm.yaml'


def set_nested(cfg: dict, dotted_key: str, value) -> None:
    """Set a value in a nested config dict using a dotted key."""
    parts = dotted_key.split('.')
    cur = cfg
    for part in parts[:-1]:
        if part not in cur or not isinstance(cur[part], dict):
            cur[part] = {}
        cur = cur[part]
    cur[parts[-1]] = value


def load_config(path: str | Path = DEFAULT_CONFIG, overrides: list[str] | None = None) -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f'Config {path} must be a mapping')
    for item in overrides or []:
        if '=' not in item:
            raise ValueError(f'Override must be key=value, got {item!r}')
        key, raw = item.split('=', 1)
        set_nested(cfg, key.strip(), yaml.safe_load(raw))
    return cfg


def resolve_path(path: str | Path) -> Path:
    p = Path(path)
    if not p.is_absolute():
        p = (REPO_ROOT / p).resolve()
    return p


def resolve_data_root(cfg: dict) -> Path:
    return resolve_path(cfg['data']['root'])


def select_device(requested: str | None) -> torch.device:
    if requested in ('auto', None):
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dev = torch.device(requested)
    if dev.type == 'cuda' and not torch.cuda.is_available():
        print('[warn] CUDA requested but unavailable; falling back to CPU', flush=True)
        return torch.device('cpu')
    return dev


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2 ** 32 - 1))
    torch.manual_seed(seed)


def model_kwargs(model_cfg: dict) -> dict:
    if model_cfg.get('sampling_type', 'gro') != 'gro':
        raise ValueError("Only sampling_type='gro' is supported (using the ported GRO implementation)")
    required = ['num_cascades', 'cg_iterations', 'history_length', 'use_chm', 'input_channels', 'output_channels',
                'patch_size', 'search_window', 'topk', 'chm_position', 'share_chm_across_cascades', 'lambda_init',
                'fft_norm']
    missing = [k for k in required if k not in model_cfg]
    if missing:
        raise ValueError(f'Missing model config keys: {missing}')
    sig = inspect.signature(StreamingCHM.__init__)
    return {k: v for k, v in model_cfg.items() if k in sig.parameters and k != 'self'}


def build_model(cfg: dict) -> StreamingCHM:
    return StreamingCHM(**model_kwargs(cfg['model']))


def resolve_split(cfg: dict) -> dict[str, list[Path]]:
    """Resolve train/val/test volume paths from explicit lists, manifest, or hash split."""
    data_cfg = cfg['data']
    data_root = resolve_data_root(cfg)
    files = discover_h5_files(data_root)

    def explicit(key: str):
        return [str(resolve_path(f)) for f in data_cfg[key]] if data_cfg.get(key) else None

    has_explicit = any(explicit(key) for key in ('train_files', 'val_files', 'test_files'))
    if has_explicit:
        return split_volume_files(
            files,
            val_fraction=float(data_cfg.get('val_fraction', 0.1)),
            test_fraction=float(data_cfg.get('test_fraction', 0.1)),
            seed=int(cfg.get('trainer', {}).get('seed', 42)),
            train_files=explicit('train_files'),
            val_files=explicit('val_files'),
            test_files=explicit('test_files'),
        )

    manifest_cfg = data_cfg.get('split_manifest')
    if manifest_cfg:
        manifest_path = resolve_path(manifest_cfg)
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f'Split manifest not found: {manifest_path}. Run `python prepare_streaming_chm.py` first.'
            )
        return load_split_manifest(manifest_path, data_root)

    return split_volume_files(
        files,
        val_fraction=float(data_cfg.get('val_fraction', 0.1)),
        test_fraction=float(data_cfg.get('test_fraction', 0.1)),
        seed=int(cfg.get('trainer', {}).get('seed', 42)),
    )
