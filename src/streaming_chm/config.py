"""Configuration, validation, path resolution, device/seed and checkpoint helpers."""

from __future__ import annotations

import copy
import inspect
import math
import random
import re
from pathlib import Path

import numpy as np
import torch
import yaml

from .data import discover_h5_files, load_split_manifest, split_volume_files
from .model import StreamingCHM
from .unet import canonical_activation, canonical_normalization

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / 'configs' / 'streaming_chm.yaml'
CHECKPOINT_FORMAT = 'streaming_chm_v3'

DATA_DEFAULTS = {
    'root': '../data',
    'split_manifest': 'splits/split_manifest.json',
    'split_seed': 42,
    'train_fraction': 0.8,
    'val_fraction': 0.1,
    'test_fraction': 0.1,
    'train_files': [],
    'val_files': [],
    'test_files': [],
    'max_frames': None,
    'max_train_volumes': None,
    'max_val_volumes': None,
    'acceleration': 8,
    'sampling_mode': 'gro_acs',
    'acs_lines': 16,
    'mask_seed': 42,
    'calib_lines': 16,
    'sens_smooth_sigma': 2.0,
    'sens_eps': 1.0e-6,
}

MODEL_DEFAULTS = {
    'num_cascades': 10,
    'cg_iterations': 5,
    'history_length': 2,
    'use_chm': True,
    'image_representation': 'complex_ri',
    'encoder_channels': [16, 32, 64],
    'num_pool_layers': 2,
    'input_channels': 2,
    'output_channels': 2,
    'normalization': 'groupnorm',
    'activation': 'silu',
    'chm_cascade_indices': None,
    'patch_size': 3,
    'search_window': 5,
    'topk': 3,
    'similarity_type': 'cosine',
    'selection_mode': 'adaptive_threshold',
    'similarity_threshold': 0.60,
    'relative_margin': 0.10,
    'max_candidates': 4,
    'temperature': 0.10,
    'confidence_temperature': 0.10,
    'use_match_confidence': True,
    'gate_alpha_init': 0.01,
    'threshold_warmup_enabled': True,
    'threshold_warmup_start_ratio': 0.05,
    'threshold_warmup_end_ratio': 0.20,
    'threshold_warmup_start_threshold': 0.0,
    'patch_chunk_size': 1024,
    'fft_norm': 'ortho',
    'sampling_type': 'gro_acs',
    'use_local_align': True,
    'use_temporal_router': True,
    'use_gate': True,
}

TRAINER_DEFAULTS = {
    'epochs': 150,
    'optimizer': 'AdamW',
    'lr': 3.0e-4,
    'min_lr': 1.0e-6,
    'weight_decay': 1.0e-4,
    'warmup_fraction': 0.05,
    'scheduler': 'cosine',
    'grad_clip': 1.0,
    'l1_weight': 0.8,
    'ssim_weight': 0.2,
    'lambda_dc': 1.0,
    'lambda_grad': 0.0,
    'seed': 42,
    'device': 'cuda',
    'output_dir': 'runs/streaming_chm',
    'debug_logging': False,
    'amp': False,
    'compile': True,
    'grad_diag_interval': 0,
    'resume': None,
}

# Legacy trainer logging keys accepted only so old configs/checkpoints can resume.
_LEGACY_TRAINER_LOG_KEYS = ('log_every', 'log_volumes')


_NUMERIC_OVERRIDE_RE = re.compile(r'^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$')


def parse_override_value(raw: str):
    """Parse a --set value, keeping scientific notation like 1e-3 numeric."""
    value = yaml.safe_load(raw)
    if isinstance(value, str) and _NUMERIC_OVERRIDE_RE.match(raw.strip()):
        try:
            return float(raw)
        except ValueError:
            return value
    return value


def set_nested(cfg: dict, dotted_key: str, value) -> None:
    """Set a value in a nested config dict using a dotted key."""
    parts = dotted_key.split('.')
    cur = cfg
    for part in parts[:-1]:
        if part not in cur or not isinstance(cur[part], dict):
            cur[part] = {}
        cur = cur[part]
    cur[parts[-1]] = value


def _merge_section(name: str, given, defaults: dict) -> dict:
    if given is None:
        given = {}
    if not isinstance(given, dict):
        raise ValueError(f'Config section {name!r} must be a mapping')
    unknown = sorted(set(given) - set(defaults))
    if unknown:
        raise ValueError(
            f'Unknown or removed {name} config key(s): {unknown}. '
            'Old V1/lambda/global-FHR/chm_position/share_chm/quota fields are not supported.'
        )
    merged = copy.deepcopy(defaults)
    merged.update(given)
    return merged


def _require_bool(name: str, value) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f'{name} must be a boolean, got {value!r}')
    return value


def _require_number(name: str, value, minimum: float | None = None, strict: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{name} must be a number, got {value!r}')
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f'{name} must be finite, got {value!r}')
    if minimum is not None:
        if strict and not (v > minimum):
            raise ValueError(f'{name} must be > {minimum}, got {value!r}')
        if not strict and not (v >= minimum):
            raise ValueError(f'{name} must be >= {minimum}, got {value!r}')
    return v


def _require_int(name: str, value, minimum: int | None = None, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f'{name} must be an integer, got {value!r}')
    if minimum is not None and value < minimum:
        raise ValueError(f'{name} must be >= {minimum}, got {value!r}')
    if maximum is not None and value > maximum:
        raise ValueError(f'{name} must be <= {maximum}, got {value!r}')
    return value


def _prepare_data(data_cfg) -> dict:
    d = _merge_section('data', data_cfg, DATA_DEFAULTS)
    if not isinstance(d['root'], str) or not d['root'].strip():
        raise ValueError(f"data.root must be a non-empty string, got {d['root']!r}")
    if d['split_manifest'] is not None and not isinstance(d['split_manifest'], str):
        raise ValueError('data.split_manifest must be a string or null')
    _require_int('data.split_seed', d['split_seed'])
    fractions = []
    for key in ('train_fraction', 'val_fraction', 'test_fraction'):
        fractions.append(_require_number(f'data.{key}', d[key], minimum=0.0))
    if abs(sum(fractions) - 1.0) > 1e-6:
        raise ValueError(f'data train/val/test fractions must sum to 1.0, got {fractions}')
    for key in ('train_files', 'val_files', 'test_files'):
        if not isinstance(d[key], list) or any(not isinstance(v, str) for v in d[key]):
            raise ValueError(f'data.{key} must be a list of file paths')
    for key in ('max_frames', 'max_train_volumes', 'max_val_volumes'):
        if d[key] is not None:
            d[key] = _require_int(f'data.{key}', d[key], minimum=1)
    d['acceleration'] = _require_int('data.acceleration', d['acceleration'], minimum=1)
    if d['sampling_mode'] not in ('gro', 'gro_acs'):
        raise ValueError("data.sampling_mode must be 'gro' or 'gro_acs'")
    d['acs_lines'] = _require_int('data.acs_lines', d['acs_lines'], minimum=1)
    _require_int('data.mask_seed', d['mask_seed'])
    if d['calib_lines'] is not None:
        d['calib_lines'] = _require_int('data.calib_lines', d['calib_lines'], minimum=1)
        if d['sampling_mode'] == 'gro_acs' and d['calib_lines'] > d['acs_lines']:
            raise ValueError('data.calib_lines must be <= data.acs_lines when sampling_mode=gro_acs')
    _require_number('data.sens_smooth_sigma', d['sens_smooth_sigma'], minimum=0.0)
    _require_number('data.sens_eps', d['sens_eps'], minimum=0.0, strict=True)
    return d


def _prepare_model(model_cfg) -> dict:
    m = _merge_section('model', model_cfg, MODEL_DEFAULTS)
    m['num_cascades'] = _require_int('model.num_cascades', m['num_cascades'], minimum=1)
    m['cg_iterations'] = _require_int('model.cg_iterations', m['cg_iterations'], minimum=0, maximum=5)
    m['history_length'] = _require_int('model.history_length', m['history_length'], minimum=0)
    m['use_chm'] = _require_bool('model.use_chm', m['use_chm'])
    if m['image_representation'] not in ('magnitude', 'complex_ri'):
        raise ValueError(
            "model.image_representation must be 'magnitude' or 'complex_ri', "
            f"got {m['image_representation']!r}"
        )
    if not isinstance(m['input_channels'], int) or isinstance(m['input_channels'], bool):
        raise ValueError('model.input_channels must be an integer')
    if not isinstance(m['output_channels'], int) or isinstance(m['output_channels'], bool):
        raise ValueError('model.output_channels must be an integer')
    if m['image_representation'] == 'complex_ri':
        if m['input_channels'] != 2 or m['output_channels'] != 2:
            raise ValueError(
                'model.image_representation=complex_ri requires model.input_channels=2 and '
                f"model.output_channels=2, got {m['input_channels']}/{m['output_channels']}"
            )
    else:
        if m['input_channels'] != 1 or m['output_channels'] != 1:
            raise ValueError(
                'model.image_representation=magnitude requires model.input_channels=1 and '
                f"model.output_channels=1, got {m['input_channels']}/{m['output_channels']}"
            )
    channels = m['encoder_channels']
    if not isinstance(channels, (list, tuple)) or len(channels) == 0:
        raise ValueError(f"model.encoder_channels must be a non-empty list of positive ints, got {channels!r}")
    out_channels = []
    for value in channels:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f'model.encoder_channels entries must be positive integers, got {channels!r}')
        out_channels.append(int(value))
    m['encoder_channels'] = out_channels
    m['num_pool_layers'] = _require_int('model.num_pool_layers', m['num_pool_layers'], minimum=1)
    if len(out_channels) != m['num_pool_layers'] + 1:
        raise ValueError(
            f"len(model.encoder_channels) must equal model.num_pool_layers + 1 = "
            f"{m['num_pool_layers'] + 1}, got {len(out_channels)}"
        )
    m['normalization'] = canonical_normalization(m['normalization'])
    m['activation'] = canonical_activation(m['activation'])
    indices = m['chm_cascade_indices']
    if indices is not None:
        if not isinstance(indices, (list, tuple)):
            raise ValueError('model.chm_cascade_indices must be null or a list of cascade indices')
        seen = set()
        normalized_indices = []
        for idx in indices:
            if isinstance(idx, bool) or not isinstance(idx, int):
                raise ValueError(f'model.chm_cascade_indices entries must be integers, got {indices!r}')
            if idx < 0 or idx >= m['num_cascades']:
                raise ValueError(
                    f"model.chm_cascade_indices entry {idx} out of range [0, {m['num_cascades'] - 1}]"
                )
            if idx in seen:
                raise ValueError(f'Duplicate cascade index {idx} in model.chm_cascade_indices')
            seen.add(idx)
            normalized_indices.append(idx)
        m['chm_cascade_indices'] = sorted(normalized_indices)
    m['patch_size'] = _require_int('model.patch_size', m['patch_size'], minimum=1)
    m['search_window'] = _require_int('model.search_window', m['search_window'], minimum=1)
    if m['search_window'] % 2 == 0:
        raise ValueError(f"model.search_window must be odd, got {m['search_window']}")
    if isinstance(m['topk'], bool) or not isinstance(m['topk'], int):
        raise ValueError('model.topk must be an integer')
    m['topk'] = _require_int('model.topk', m['topk'], minimum=1, maximum=m['search_window'] ** 2)
    if isinstance(m['max_candidates'], bool) or not isinstance(m['max_candidates'], int):
        raise ValueError('model.max_candidates must be an integer')
    m['max_candidates'] = _require_int(
        'model.max_candidates', m['max_candidates'], minimum=1, maximum=m['search_window'] ** 2
    )
    if m['similarity_type'] not in ('scaled_dot_product', 'cosine'):
        raise ValueError(
            "model.similarity_type must be 'scaled_dot_product' or 'cosine', "
            f"got {m['similarity_type']!r}"
        )
    if m['selection_mode'] not in ('fixed_topk', 'adaptive_threshold'):
        raise ValueError(
            "model.selection_mode must be 'fixed_topk' or 'adaptive_threshold', "
            f"got {m['selection_mode']!r}"
        )
    m['similarity_threshold'] = _require_number('model.similarity_threshold', m['similarity_threshold'])
    if m['similarity_type'] == 'cosine' and not (-1.0 <= m['similarity_threshold'] <= 1.0):
        raise ValueError(
            f"model.similarity_threshold must be in [-1, 1] for cosine, got {m['similarity_threshold']}"
        )
    _require_number('model.relative_margin', m['relative_margin'], minimum=0.0)
    m['temperature'] = _require_number('model.temperature', m['temperature'], minimum=0.0, strict=True)
    m['confidence_temperature'] = _require_number(
        'model.confidence_temperature', m['confidence_temperature'], minimum=0.0, strict=True
    )
    m['use_match_confidence'] = _require_bool(
        'model.use_match_confidence', m['use_match_confidence']
    )
    _require_number('model.gate_alpha_init', m['gate_alpha_init'], minimum=0.0)
    m['threshold_warmup_enabled'] = _require_bool(
        'model.threshold_warmup_enabled', m['threshold_warmup_enabled']
    )
    start_ratio = _require_number(
        'model.threshold_warmup_start_ratio', m['threshold_warmup_start_ratio'], minimum=0.0
    )
    end_ratio = _require_number(
        'model.threshold_warmup_end_ratio', m['threshold_warmup_end_ratio'], minimum=0.0
    )
    if not (0.0 <= start_ratio < 1.0) or not (0.0 < end_ratio <= 1.0) or start_ratio >= end_ratio:
        raise ValueError(
            'model threshold warmup ratios must satisfy 0 <= start_ratio < end_ratio <= 1, '
            f'got {start_ratio}, {end_ratio}'
        )
    start_thr = _require_number(
        'model.threshold_warmup_start_threshold', m['threshold_warmup_start_threshold']
    )
    if m['similarity_type'] == 'cosine' and not (-1.0 <= start_thr <= 1.0):
        raise ValueError(
            'model.threshold_warmup_start_threshold must be in [-1, 1] for cosine, '
            f'got {start_thr}'
        )
    if m['patch_chunk_size'] is not None:
        m['patch_chunk_size'] = _require_int('model.patch_chunk_size', m['patch_chunk_size'], minimum=1)
    if m['fft_norm'] != 'ortho':
        raise ValueError(f"model.fft_norm must be 'ortho', got {m['fft_norm']!r}")
    if m['sampling_type'] not in ('gro', 'gro_acs'):
        raise ValueError("model.sampling_type must be 'gro' or 'gro_acs'")
    for key in ('use_local_align', 'use_temporal_router', 'use_gate'):
        m[key] = _require_bool(f'model.{key}', m[key])
    if m['use_chm'] and m['history_length'] < 1:
        raise ValueError('model.history_length must be >= 1 when model.use_chm=true')
    return m


def _prepare_trainer(trainer_cfg) -> dict:
    if isinstance(trainer_cfg, dict):
        trainer_cfg = {
            k: v for k, v in trainer_cfg.items() if k not in _LEGACY_TRAINER_LOG_KEYS
        }
    t = _merge_section('trainer', trainer_cfg, TRAINER_DEFAULTS)
    t['epochs'] = _require_int('trainer.epochs', t['epochs'], minimum=1)
    if not isinstance(t['optimizer'], str) or t['optimizer'].lower() != 'adamw':
        raise ValueError(f"trainer.optimizer must be 'AdamW', got {t['optimizer']!r}")
    t['optimizer'] = 'AdamW'
    if not isinstance(t['scheduler'], str) or t['scheduler'].lower() != 'cosine':
        raise ValueError(f"trainer.scheduler must be 'cosine' (5% warmup + cosine), got {t['scheduler']!r}")
    t['scheduler'] = 'cosine'
    lr = _require_number('trainer.lr', t['lr'], minimum=0.0, strict=True)
    min_lr = _require_number('trainer.min_lr', t['min_lr'], minimum=0.0)
    if min_lr > lr:
        raise ValueError(f'trainer.min_lr ({min_lr}) must be <= trainer.lr ({lr})')
    _require_number('trainer.weight_decay', t['weight_decay'], minimum=0.0)
    warmup = _require_number('trainer.warmup_fraction', t['warmup_fraction'], minimum=0.0)
    if warmup >= 1.0:
        raise ValueError(f'trainer.warmup_fraction must be in [0, 1), got {warmup}')
    _require_number('trainer.grad_clip', t['grad_clip'], minimum=0.0, strict=True)
    _require_number('trainer.l1_weight', t['l1_weight'], minimum=0.0)
    _require_number('trainer.ssim_weight', t['ssim_weight'], minimum=0.0)
    _require_number('trainer.lambda_dc', t['lambda_dc'], minimum=0.0)
    _require_number('trainer.lambda_grad', t['lambda_grad'], minimum=0.0)
    _require_int('trainer.seed', t['seed'])
    if not isinstance(t['device'], str) or not t['device'].strip():
        raise ValueError(f"trainer.device must be a non-empty string, got {t['device']!r}")
    if not isinstance(t['output_dir'], str) or not t['output_dir'].strip():
        raise ValueError(f"trainer.output_dir must be a non-empty string, got {t['output_dir']!r}")
    t['debug_logging'] = _require_bool('trainer.debug_logging', t['debug_logging'])
    t['amp'] = _require_bool('trainer.amp', t['amp'])
    t['compile'] = _require_bool('trainer.compile', t['compile'])
    t['grad_diag_interval'] = _require_int(
        'trainer.grad_diag_interval', t['grad_diag_interval'], minimum=0
    )
    if t['resume'] is not None and not isinstance(t['resume'], str):
        raise ValueError('trainer.resume must be a path string or null')
    return t

def validate_config(cfg: dict) -> dict:
    """Strictly validate a full config and return a normalized copy with defaults."""
    if not isinstance(cfg, dict):
        raise ValueError('Config must be a mapping')
    unknown_top = sorted(set(cfg) - {'data', 'model', 'trainer'})
    if unknown_top:
        raise ValueError(f'Unknown top-level config section(s): {unknown_top}')
    return {
        'data': _prepare_data(cfg.get('data')),
        'model': _prepare_model(cfg.get('model')),
        'trainer': _prepare_trainer(cfg.get('trainer')),
    }


def load_config(path: str | Path = DEFAULT_CONFIG, overrides: list[str] | None = None) -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f'Config {path} must be a mapping')
    for item in overrides or []:
        if '=' not in item:
            raise ValueError(f'Override must be key=value, got {item!r}')
        key, raw = item.split('=', 1)
        set_nested(cfg, key.strip(), parse_override_value(raw))
    return validate_config(cfg)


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
    m = _prepare_model(model_cfg)
    sig = inspect.signature(StreamingCHM.__init__)
    kwargs = {k: v for k, v in m.items() if k in sig.parameters and k != 'self'}
    return kwargs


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


def load_checkpoint(path: str | Path, require_resume: bool = False) -> dict:
    """Load a new-format checkpoint; legacy/incompatible checkpoints raise clearly."""
    ckpt_path = resolve_path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {ckpt_path}')
    try:
        obj = torch.load(ckpt_path, map_location='cpu')
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f'Failed to load checkpoint {ckpt_path}: {exc}') from exc
    if not isinstance(obj, dict) or obj.get('format') != CHECKPOINT_FORMAT:
        found = obj.get('format') if isinstance(obj, dict) else None
        raise ValueError(
            f'Incompatible checkpoint {ckpt_path}: expected format {CHECKPOINT_FORMAT!r}, got {found!r}. '
            'Legacy V1/V2/old-architecture checkpoints (old single-channel U-Net, learnable lambda/rho, '
            'old global FHR, old exp02/exp03 runs) are not supported; retrain or evaluate with a new '
            'streaming_chm_v3 checkpoint.'
        )
    required = ['model', 'config', 'epoch', 'global_step']
    if require_resume:
        required += ['optimizer', 'scheduler', 'rng_state', 'best_metrics']
    missing = [key for key in required if key not in obj]
    if missing:
        raise ValueError(f'Incompatible checkpoint {ckpt_path}: missing field(s) {missing}')
    return obj
