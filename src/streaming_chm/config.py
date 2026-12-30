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
    if d['split_manifest'] is …37931 tokens truncated…onfig."""

from __future__ import annotations

from tests._support import (
    CHECKPOINT_FORMAT,
    CONFIG_FILE,
    DATA_DEFAULTS,
    MODEL_DEFAULTS,
    Path,
    StreamingCHM,
    TRAINER_DEFAULTS,
    load_checkpoint,
    load_config,
    mock,
    parse_override_value,
    tempfile,
    torch,
    unittest,
    validate_config,
    yaml,
)


class TestConfigAndParser(unittest.TestCase):
    def test_default_config_matches_design(self):
        cfg = load_config(CONFIG_FILE)
        m = cfg['model']
        self.assertEqual(m['num_cascades'], 10)
        self.assertEqual(m['cg_iterations'], 5)
        self.assertEqual(m['history_length'], 2)
        self.assertEqual(m['use_chm'], True)
        self.assertEqual(m['image_representation'], 'complex_ri')
        self.assertEqual(m['encoder_channels'], [16, 32, 64])
        self.assertEqual(m['num_pool_layers'], 2)
        self.assertEqual(m['input_channels'], 2)
        self.assertEqual(m['output_channels'], 2)
        self.assertEqual(m['normalization'], 'groupnorm')
        self.assertEqual(m['activation'], 'silu')
        self.assertIsNone(m['chm_cascade_indices'])
        self.assertEqual(m['patch_size'], 3)
        self.assertEqual(m['search_window'], 5)
        self.assertEqual(m['topk'], 3)
        self.assertEqual(m['similarity_type'], 'cosine')
        self.assertEqual(m['selection_mode'], 'adaptive_threshold')
        self.assertAlmostEqual(m['similarity_threshold'], 0.60)
        self.assertAlmostEqual(m['relative_margin'], 0.10)
        self.assertEqual(m['max_candidates'], 4)
        self.assertAlmostEqual(m['temperature'], 0.10)
        self.assertAlmostEqual(m['confidence_temperature'], 0.10)
        self.assertTrue(m['use_match_confidence'])
        self.assertAlmostEqual(m['gate_alpha_init'], 0.01)
        self.assertTrue(m['threshold_warmup_enabled'])
        self.assertAlmostEqual(m['threshold_warmup_start_ratio'], 0.05)
        self.assertAlmostEqual(m['threshold_warmup_end_ratio'], 0.20)
        self.assertAlmostEqual(m['threshold_warmup_start_threshold'], 0.0)
        self.assertEqual(m['patch_chunk_size'], 1024)
        self.assertEqual(m['fft_norm'], 'ortho')
        self.assertEqual(m['sampling_type'], 'gro_acs')
        for key in ('lambda_init', 'lambda_eps', 'chm_position', 'share_chm_across_cascades',
                    'chm_heads', 'share_encoder', 'use_state_align', 'use_fhr'):
            self.assertNotIn(key, m)
        t = cfg['trainer']
        self.assertEqual(t['epochs'], 150)
        self.assertEqual(t['optimizer'], 'AdamW')
        self.assertAlmostEqual(t['lr'], 3e-4)
        self.assertAlmostEqual(t['min_lr'], 1e-6)
        self.assertAlmostEqual(t['weight_decay'], 1e-4)
        self.assertAlmostEqual(t['warmup_fraction'], 0.05)
        self.assertEqual(t['scheduler'], 'cosine')
        self.assertAlmostEqual(t['grad_clip'], 1.0)
        self.assertAlmostEqual(t['l1_weight'], 0.8)
        self.assertAlmostEqual(t['ssim_weight'], 0.2)
        self.assertAlmostEqual(t['lambda_dc'], 1.0)
        self.assertAlmostEqual(t['lambda_grad'], 0.0)
        self.assertFalse(t['amp'])
        self.assertTrue(t['compile'])
        self.assertEqual(t['grad_diag_interval'], 0)
        self.assertFalse(t['debug_logging'])
        self.assertNotIn('log_every', t)
        self.assertNotIn('log_volumes', t)
        self.assertNotIn('normalize_for_loss', t)
        self.assertNotIn('lambda_init', t)
        self.assertEqual(cfg['data']['root'], '../data')
        self.assertEqual(cfg['data']['split_manifest'], 'splits/split_manifest.json')
        self.assertEqual(cfg['data']['acceleration'], 8)
        self.assertEqual(cfg['data']['calib_lines'], 16)

    def test_override_parsing_and_invalid_config_errors(self):
        self.assertEqual(parse_override_value('1e-3'), 0.001)
        self.assertEqual(parse_override_value('false'), False)
        cfg = load_config(CONFIG_FILE, [
            'trainer.lr=1e-4', 'model.use_chm=false',
            'model.image_representation=magnitude', 'model.input_channels=1', 'model.output_channels=1',
        ])
        self.assertAlmostEqual(cfg['trainer']['lr'], 1e-4)
        self.assertFalse(cfg['model']['use_chm'])
        self.assertEqual(cfg['model']['image_representation'], 'magnitude')
        # Legacy logging keys are ignored so old checkpoints/configs still validate.
        legacy_cfg = load_config(CONFIG_FILE, ['trainer.log_every=2', 'trainer.log_volumes=true'])
        self.assertNotIn('log_every', legacy_cfg['trainer'])
        self.assertNotIn('log_volumes', legacy_cfg['trainer'])
        bad_overrides = [
            ['model.old_key=1'],
            ['model.lambda_init=0.1'],
            ['trainer.normalize_for_loss=true'],
            ['data.unknown=1'],
            ['model.image_representation=complex_ri', 'model.input_channels=1'],
            ['model.image_representation=complex_ri', 'model.output_channels=1'],
            ['model.image_representation=magnitude', 'model.input_channels=2'],
            ['model.image_representation=magnitude', 'model.output_channels=2'],
            ['model.image_representation=unknown'],
            ['model.encoder_channels=[16,32,64]', 'model.num_pool_layers=3'],
            ['model.normalization=batchnorm'],
            ['model.activation=relu'],
            ['model.similarity_type=dot'],
            ['model.selection_mode=topk'],
            ['model.similarity_threshold=1.5'],
            ['model.relative_margin=-0.1'],
            ['model.max_candidates=0'],
            ['model.max_candidates=26'],
            ['model.temperature=0'],
            ['model.confidence_temperature=0'],
            ['model.chm_cascade_indices=[0,10]'],
            ['model.chm_cascade_indices=[0,0]'],
            ['model.threshold_warmup_start_ratio=0.3', 'model.threshold_warmup_end_ratio=0.2'],
            ['model.threshold_warmup_start_ratio=0.6', 'model.threshold_warmup_end_ratio=0.6'],
            ['model.patch_chunk_size=0'],
            ['model.cg_iterations=6'],
            ['model.cg_iterations=-1'],
            ['model.fft_norm=backward'],
            ['model.sampling_type=random'],
            ['model.search_window=4'],
            ['model.topk=26'],
            ['model.patch_size=0'],
            ['model.use_chm=true', 'model.history_length=0'],
            ['trainer.optimizer=SGD'],
            ['trainer.scheduler=linear'],
            ['trainer.lambda_dc=-0.1'],
            ['trainer.lambda_grad=-0.1'],
            ['trainer.min_lr=0.1'],
            ['trainer.warmup_fraction=1.0'],
            ['trainer.grad_clip=0'],
            ['trainer.amp=maybe'],
            ['trainer.debug_logging=maybe'],
            ['trainer.grad_diag_interval=-1'],
            ['data.val_fraction=0.3'],
            ['data.train_fraction=0.7'],
            ['top.unknown=1'],
        ]
        for overrides in bad_overrides:
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    load_config(CONFIG_FILE, overrides)
        with self.assertRaises(ValueError):
            StreamingCHM(image_representation='complex_ri', input_channels=1, output_channels=1)
        with self.assertRaises(ValueError):
            StreamingCHM(image_representation='magnitude', input_channels=2, output_channels=2)
        with self.assertRaises(ValueError):
            StreamingCHM(cg_iterations=6)
        with self.assertRaises(ValueError):
            StreamingCHM(fft_norm='backward')
        with self.assertRaises(ValueError):
            StreamingCHM(use_chm=True, history_length=0)
        with self.assertRaises(ValueError):
            StreamingCHM(patch_size=0)
        with self.assertRaises(ValueError):
            StreamingCHM(topk=0)
        with self.assertRaises(ValueError):
            StreamingCHM(encoder_channels=[16, 32, 64], num_pool_layers=3,
                         input_channels=2, output_channels=2)
        with self.assertRaises(ValueError):
            StreamingCHM(chm_cascade_indices=[0, 5], num_cascades=2)
        with self.assertRaises(ValueError):
            StreamingCHM(normalization='batchnorm')
        with self.assertRaises(ValueError):
            StreamingCHM(activation='relu')

    def test_legacy_checkpoint_is_rejected_with_clear_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            legacy = Path(tmp) / 'legacy.pt'
            torch.save({'model': {}, 'config': {'model': {}}, 'epoch': 5}, legacy)
            with self.assertRaises(ValueError) as ctx:
                load_checkpoint(legacy)
            self.assertIn('Incompatible checkpoint', str(ctx.exception))
            self.assertIn('Legacy', str(ctx.exception))
            missing = Path(tmp) / 'missing.pt'
            torch.save({'format': CHECKPOINT_FORMAT, 'model': {}, 'config': {}}, missing)
            with self.assertRaises(ValueError):
                load_checkpoint(missing)
            no_resume_fields = Path(tmp) / 'no_resume.pt'
            torch.save({
                'format': CHECKPOINT_FORMAT, 'model': {}, 'config': {}, 'epoch': 1, 'global_step': 1,
            }, no_resume_fields)
            self.assertIsInstance(load_checkpoint(no_resume_fields), dict)
            with self.assertRaises(ValueError):
                load_checkpoint(no_resume_fields, require_resume=True)

    def test_five_entrypoint_argparse(self):
        import check_streaming_chm
        import evaluate_streaming_chm
        import infer_streaming_chm
        import prepare_streaming_chm
        import train_streaming_chm

        a = prepare_streaming_chm.build_parser().parse_args(['--config', 'configs/streaming_chm.yaml'])
        self.assertTrue(str(a.config).endswith('streaming_chm.yaml'))
        a = check_streaming_chm.build_parser().parse_args(['--config', 'configs/streaming_chm.yaml', '--device', 'cuda'])
        self.assertEqual(a.device, 'cuda')
        a = train_streaming_chm.build_parser().parse_args(['--config', 'configs/streaming_chm.yaml', '--device', 'cuda'])
        self.assertEqual(a.device, 'cuda')
        a = train_streaming_chm.build_parser().parse_args([
            '--device', 'cuda', '--set', 'model.use_chm=false', '--output-dir', 'runs/no_chm',
        ])
        self.assertEqual(a.overrides, ['model.use_chm=false'])
        self.assertEqual(a.output_dir, 'runs/no_chm')
        a = train_streaming_chm.build_parser().parse_args(['--resume', 'runs/streaming_chm/checkpoints/last.pt'])
        self.assertEqual(a.resume, 'runs/streaming_chm/checkpoints/last.pt')
        a = evaluate_streaming_chm.build_parser().parse_args([
            '--checkpoint', 'runs/streaming_chm/checkpoints/best_psnr.pt', '--split', 'test',
            '--device', 'cuda', '--output', 'runs/streaming_chm/test_metrics.json',
        ])
        self.assertEqual(a.split, 'test')
        a = infer_streaming_chm.build_parser().parse_args([
            '--checkpoint', 'runs/streaming_chm/checkpoints/best_psnr.pt', '--split', 'test',
            '--device', 'cuda', '--save-preds', 'runs/streaming_chm/infer_preds',
            '--output', 'runs/streaming_chm/infer_metrics.json',
        ])
        self.assertEqual(a.save_preds, 'runs/streaming_chm/infer_preds')

    def test_yaml_defaults_exactly_match_python_defaults(self):
        raw = yaml.safe_load(CONFIG_FILE.read_text(encoding='utf-8'))
        self.assertEqual(set(raw.keys()), {'data', 'model', 'trainer'})
        self.assertEqual(raw['data'], DATA_DEFAULTS)
        self.assertEqual(raw['model'], MODEL_DEFAULTS)
        self.assertEqual(raw['trainer'], TRAINER_DEFAULTS)
        self.assertEqual(load_config(CONFIG_FILE), validate_config({}))
        # Explicitly lock the key defaults.
        self.assertEqual(raw['model']['cg_iterations'], 5)
        self.assertEqual(raw['model']['patch_size'], 3)
        self.assertEqual(raw['model']['topk'], 3)
        self.assertEqual(raw['model']['image_representation'], 'complex_ri')
        self.assertEqual(raw['model']['encoder_channels'], [16, 32, 64])
        self.assertEqual(raw['model']['num_pool_layers'], 2)
        self.assertEqual(raw['model']['input_channels'], 2)
        self.assertEqual(raw['model']['output_channels'], 2)
        self.assertAlmostEqual(raw['trainer']['lr'], 3e-4)
        self.assertAlmostEqual(raw['trainer']['weight_decay'], 1e-4)
        self.assertAlmostEqual(raw['trainer']['lambda_dc'], 1.0)
        self.assertAlmostEqual(raw['trainer']['lambda_grad'], 0.0)
        self.assertEqual(raw['data']['calib_lines'], 16)
        self.assertEqual(raw['data']['acceleration'], 8)
        self.assertEqual(raw['data']['sampling_mode'], 'gro_acs')
        self.assertEqual(raw['data']['acs_lines'], 16)

    def test_acs_sampling_config_validation_and_cli_override(self):
        cfg = load_config(CONFIG_FILE, ['data.sampling_mode=gro', 'data.acs_lines=8'])
        self.assertEqual(cfg['data']['sampling_mode'], 'gro')
        self.assertEqual(cfg['data']['acs_lines'], 8)
        with self.assertRaisesRegex(ValueError, 'calib_lines must be <= data.acs_lines'):
            validate_config({'data': {'sampling_mode': 'gro_acs', 'acs_lines': 8, 'calib_lines': 16}})

    def test_five_entrypoint_main_maps_cli_to_config_and_kwargs(self):
        import check_streaming_chm
        import evaluate_streaming_chm
        import infer_streaming_chm
        import prepare_streaming_chm
        import train_streaming_chm

        captured = {}

        def fake_prepare(cfg, **kwargs):
            captured['prepare'] = (cfg, kwargs)
            return 0

        def fake_check(cfg, file=None):
            captured['check'] = (cfg, file)
            return 0

        def fake_train(cfg):
            captured['train'] = cfg
            return 0

        def fake_eval(cfg, **kwargs):
            captured.setdefault('eval_calls', []).append((cfg, kwargs))
            return 0

        with mock.patch.object(prepare_streaming_chm, 'run_prepare', fake_prepare), \
                mock.patch.object(check_streaming_chm, 'run_check', fake_check), \
                mock.patch.object(train_streaming_chm, 'run_train', fake_train), \
                mock.patch.object(evaluate_streaming_chm, 'run_evaluate', fake_eval), \
                mock.patch.object(infer_streaming_chm, 'run_evaluate', fake_eval):
            self.assertEqual(prepare_streaming_chm.main([
                '--config', str(CONFIG_FILE), '--data-root', 'custom_root',
                '--set', 'data.calib_lines=16', '--manifest', 'splits/custom.json', '--no-input-check',
            ]), 0)
            cfg_p, kw_p = captured['prepare']
            self.assertEqual(cfg_p['data']['root'], 'custom_root')
            self.assertEqual(cfg_p['data']['calib_lines'], 16)
            self.assertEqual(kw_p['manifest'], 'splits/custom.json')
            self.assertFalse(kw_p['force'])
            self.assertTrue(kw_p['no_input_check'])

            self.assertEqual(check_streaming_chm.main([
                '--config', str(CONFIG_FILE), '--device', 'cpu', '--file', 'some.h5',
            ]), 0)
            cfg_c, file_c = captured['check']
            self.assertEqual(cfg_c['trainer']['device'], 'cpu')
            self.assertEqual(file_c, 'some.h5')

            self.assertEqual(train_streaming_chm.main([
                '--config', str(CONFIG_FILE), '--device', 'cpu', '--set', 'model.use_chm=false',
                '--output-dir', 'runs/no_chm_cli', '--epochs', '3', '--lr', '1e-4',
                '--lambda-dc', '0.05', '--resume', 'ckpt_last.pt',
            ]), 0)
            cfg_t = captured['train']
            self.assertEqual(cfg_t['trainer']['device'], 'cpu')
            self.assertFalse(cfg_t['model']['use_chm'])
            self.assertEqual(cfg_t['trainer']['output_dir'], 'runs/no_chm_cli')
            self.assertEqual(cfg_t['trainer']['epochs'], 3)
            self.assertAlmostEqual(cfg_t['trainer']['lr'], 1e-4)
            self.assertAlmostEqual(cfg_t['trainer']['lambda_dc'], 0.05)
            self.assertEqual(cfg_t['trainer']['resume'], 'ckpt_last.pt')

            self.assertEqual(evaluate_streaming_chm.main([
                '--config', str(CONFIG_FILE), '--checkpoint', 'best_psnr.pt', '--split', 'test',
                '--device', 'cpu', '--data-root', 'eval_root', '--max-volumes', '2', '--output', 'ev.json',
            ]), 0)
            cfg_e, kw_e = captured['eval_calls'][-1]
            self.assertEqual(kw_e['checkpoint'], 'best_psnr.pt')
            self.assertEqual(kw_e['split'], 'test')
            self.assertEqual(kw_e['max_volumes'], 2)
            self.assertEqual(kw_e['output'], 'ev.json')
            self.assertEqual(cfg_e['trainer']['device'], 'cpu')
            self.assertEqual(cfg_e['data']['root'], 'eval_root')

            self.assertEqual(infer_streaming_chm.main([
                '--checkpoint', 'best_psnr.pt', '--split', 'val', '--device', 'cpu',
                '--save-preds', 'pred_dir', '--output', 'inf.json',
            ]), 0)
            cfg_i, kw_i = captured['eval_calls'][-1]
            self.assertEqual(kw_i['checkpoint'], 'best_psnr.pt')
            self.assertEqual(kw_i['save_preds'], 'pred_dir')
            self.assertEqual(kw_i['output'], 'inf.json')
            self.assertEqual(cfg_i['trainer']['device'], 'cpu')

