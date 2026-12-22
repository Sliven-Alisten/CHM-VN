"""CLI entry point for the streaming_chm model (check / train / evaluate).

Examples:
  python run_streaming_chm.py check --file ../data/<volume>.h5
  python run_streaming_chm.py train --config configs/streaming_chm.yaml --epochs 2 --device cuda
  python run_streaming_chm.py evaluate --checkpoint runs/streaming_chm/checkpoints/best.pt --split val
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import inspect
import json
import math
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / 'src'
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from streaming_chm.data import (  # noqa: E402
    data_check, discover_h5_files, generate_gro_mask, load_volume, prepare_observed_data,
    split_volume_files,
)
from streaming_chm.history import StreamingState  # noqa: E402
from streaming_chm.losses import kspace_residual_terms, magnitude_l1_loss, per_frame_magnitude_l1  # noqa: E402
from streaming_chm.metrics import summarize_metrics  # noqa: E402
from streaming_chm.model import StreamingCHM  # noqa: E402

DEFAULT_CONFIG = REPO_ROOT / 'configs' / 'streaming_chm.yaml'


def _deep_set(cfg: dict, dotted_key: str, value) -> None:
    parts = dotted_key.split('.')
    cur = cfg
    for part in parts[:-1]:
        if part not in cur or not isinstance(cur[part], dict):
            cur[part] = {}
        cur = cur[part]
    cur[parts[-1]] = value


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f'Config {path} must be a mapping')
    for item in overrides or []:
        if '=' not in item:
            raise ValueError(f'Override must be key=value, got {item!r}')
        key, raw = item.split('=', 1)
        _deep_set(cfg, key.strip(), yaml.safe_load(raw))
    return cfg


def _resolve_path(path: str | Path) -> Path:
    p = Path(path)
    if not p.is_absolute():
        p = (REPO_ROOT / p).resolve()
    return p


def _resolve_data_root(cfg: dict) -> Path:
    return _resolve_path(cfg['data']['root'])


def _select_device(requested: str | None) -> torch.device:
    if requested in ('auto', None):
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dev = torch.device(requested)
    if dev.type == 'cuda' and not torch.cuda.is_available():
        print('[warn] CUDA requested but unavailable; falling back to CPU', flush=True)
        return torch.device('cpu')
    return dev


def _model_kwargs(model_cfg: dict) -> dict:
    if model_cfg.get('sampling_type', 'gro') != 'gro':
        raise ValueError("Only sampling_type='gro' is supported (reusing CineVN GRO implementation)")
    required = ['num_cascades', 'cg_iterations', 'history_length', 'use_chm', 'input_channels', 'output_channels',
                'patch_size', 'search_window', 'topk', 'chm_position', 'share_chm_across_cascades', 'lambda_init',
                'fft_norm']
    missing = [k for k in required if k not in model_cfg]
    if missing:
        raise ValueError(f'Missing model config keys: {missing}')
    sig = inspect.signature(StreamingCHM.__init__)
    return {k: v for k, v in model_cfg.items() if k in sig.parameters and k != 'self'}


def build_model(cfg: dict) -> StreamingCHM:
    return StreamingCHM(**_model_kwargs(cfg['model']))


def volume_mask_seed(base_seed: int, volume_id: str, epoch: int | None = None) -> int:
    tag = 'fixed' if epoch is None else str(epoch)
    digest = hashlib.sha256(f'{base_seed}:{volume_id}:{tag}'.encode('utf-8')).hexdigest()
    return int(digest[:8], 16) % (2 ** 31 - 1)


def _split(cfg: dict) -> dict[str, list[Path]]:
    data_cfg = cfg['data']
    files = discover_h5_files(_resolve_data_root(cfg))
    explicit = lambda key: [str(_resolve_path(f)) for f in data_cfg[key]] if data_cfg.get(key) else None
    return split_volume_files(
        files,
        val_fraction=float(data_cfg.get('val_fraction', 0.1)),
        test_fraction=float(data_cfg.get('test_fraction', 0.1)),
        seed=int(cfg.get('trainer', {}).get('seed', 42)),
        train_files=explicit('train_files'),
        val_files=explicit('val_files'),
        test_files=explicit('test_files'),
    )


def _prepare_volume(path: Path, cfg: dict, device: torch.device, epoch: int | None = None):
    """Load a volume, generate GRO mask, mask k-space and estimate sensitivities."""
    data_cfg = cfg['data']
    sample = load_volume(path, max_frames=data_cfg.get('max_frames'))
    t, _, h, w = sample.kspace.shape
    seed = volume_mask_seed(int(data_cfg.get('mask_seed', 42)), sample.volume_id, epoch=epoch)
    mask = generate_gro_mask(
        num_frames=t, height=h, width=w,
        acceleration=int(data_cfg.get('acceleration', 8)),
        seed=seed, device='cpu',
    ).unsqueeze(0).to(device=device, dtype=torch.float32)
    kspace = sample.kspace.unsqueeze(0).to(device=device)
    target = sample.target_mag.unsqueeze(0).to(device=device)
    y, sens = prepare_observed_data(
        kspace, mask,
        calib_lines=data_cfg.get('calib_lines', 16),
        smooth_sigma=float(data_cfg.get('sens_smooth_sigma', 2.0)),
        sens_eps=float(data_cfg.get('sens_eps', 1e-6)),
    )
    return sample.volume_id, y, mask, sens, target


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2 ** 32 - 1))
    torch.manual_seed(seed)


def cmd_check(args, cfg: dict) -> int:
    files = [Path(args.file)] if args.file else discover_h5_files(_resolve_data_root(cfg))
    path = files[0]
    info = data_check(path)
    print('[data_check]', json.dumps(info, indent=2, ensure_ascii=False), flush=True)

    device = _select_device(cfg['trainer'].get('device', 'cuda'))
    model = build_model(cfg).to(device)
    model.eval()
    param_count = sum(p.numel() for p in model.parameters())
    lambdas = [float(v.detach().cpu()) for v in model.dc_weights()]
    volume_id, y, mask, sens, target = _prepare_volume(path, cfg, device, epoch=None)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        x, state = model.step(y[:, 0], mask[:, 0], sens[:, 0], state=None, frame_id=0, valid=True, sequence_id=0)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    check = {
        'device': str(device),
        'param_count': int(param_count),
        'lambda_k': lambdas,
        'volume_id': volume_id,
        'y_shape': list(y.shape),
        'mask_shape': list(mask.shape),
        'frame_output_shape': list(x.shape),
        'frame_output_finite': bool(torch.isfinite(x).all().item()),
        'history_len_after_frame0': len(state),
        'frame0_ms': round(dt * 1000.0, 2),
        'gro_lines_per_frame': float(mask[0, 0].sum().item() / mask.shape[-2]),
        'sampling_type': cfg['model'].get('sampling_type', 'gro'),
        'fft_norm': model.fft_norm,
    }
    print('[model_check]', json.dumps(check, indent=2, ensure_ascii=False), flush=True)
    return 0


def cmd_train(args, cfg: dict) -> int:
    trainer_cfg = cfg['trainer']
    seed = int(trainer_cfg.get('seed', 42))
    _set_seed(seed)
    device = _select_device(trainer_cfg.get('device', 'cuda'))
    out_dir = _resolve_path(trainer_cfg.get('output_dir', 'runs/streaming_chm'))
    ckpt_dir = out_dir / 'checkpoints'
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / 'metrics.jsonl'
    with open(out_dir / 'config.yaml', 'w', encoding='utf-8') as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)

    splits = _split(cfg)
    train_paths = splits['train']
    val_paths = splits['val']
    if not train_paths:
        raise RuntimeError('No training volumes found')
    if cfg['data'].get('max_train_volumes') is not None:
        train_paths = train_paths[:int(cfg['data']['max_train_volumes'])]
    if cfg['data'].get('max_val_volumes') is not None:
        val_paths = val_paths[:int(cfg['data']['max_val_volumes'])]
    print(f'[split] train={len(train_paths)} val={len(val_paths)}', flush=True)

    model = build_model(cfg).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f'[model] device={device} params={param_count} cascades={model.num_cascades} '
          f'use_chm={model.use_chm} history_length={model.history_length}', flush=True)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(trainer_cfg.get('lr', 1e-3)),
        weight_decay=float(trainer_cfg.get('weight_decay', 0.0)),
    )
    grad_clip = trainer_cfg.get('grad_clip')
    normalize_loss = bool(trainer_cfg.get('normalize_for_loss', True))
    epochs = int(trainer_cfg.get('epochs', 1))
    log_every = max(1, int(trainer_cfg.get('log_every', 1)))
    best_val_l1 = math.inf

    for epoch in range(epochs):
        model.train()
        order = list(train_paths)
        random.Random(seed + epoch).shuffle(order)
        l1_sum = 0.0
        res_sum = 0.0
        frame_count = 0
        t_epoch = time.perf_counter()
        for vi, path in enumerate(order):
            volume_id, y, mask, sens, target = _prepare_volume(path, cfg, device, epoch=epoch)
            t = y.shape[1]
            state = StreamingState(capacity=model.history_length, sequence_id=0)
            optimizer.zero_grad(set_to_none=True)
            vol_l1 = 0.0
            vol_res = 0.0
            for ti in range(t):
                x_t, state = model.step(
                    y[:, ti], mask[:, ti], sens[:, ti], state=state, frame_id=ti, valid=True, sequence_id=0,
                )
                per_frame = per_frame_magnitude_l1(x_t, target[:, ti], normalize=normalize_loss).mean()
                (per_frame / float(t)).backward()
                with torch.no_grad():
                    ratio, _, _ = kspace_residual_terms(
                        x_t.detach(), y[:, ti], mask[:, ti], sens[:, ti], fft_norm=model.fft_norm,
                    )
                val_l1 = float(per_frame.detach().item())
                val_res = float(ratio.item())
                vol_l1 += val_l1
                vol_res += val_res
                l1_sum += val_l1
                res_sum += val_res
                frame_count += 1

            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip)) if grad_clip else \
                torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'))
            if not torch.isfinite(grad_norm):
                raise RuntimeError(f'Non-finite gradient norm at epoch {epoch + 1}, volume {volume_id}')
            optimizer.step()
            if (vi + 1) % log_every == 0:
                print(
                    f'[train] epoch={epoch + 1}/{epochs} vol={volume_id} frames={t} '
                    f'mag_l1={vol_l1 / t:.5f} kspace_res={vol_res / t:.5e}',
                    flush=True,
                )

        train_metrics = {
            'epoch': epoch + 1,
            'train_mag_l1': l1_sum / max(frame_count, 1),
            'train_kspace_residual': res_sum / max(frame_count, 1),
            'train_frames': frame_count,
            'epoch_seconds': round(time.perf_counter() - t_epoch, 2),
            'lambda_k': [float(w.detach().cpu()) for w in model.dc_weights()],
        }

        val_metrics = _validate(model, val_paths, cfg, device) if val_paths else {}
        record = {**train_metrics, **{f'val_{k}': v for k, v in val_metrics.items()}}
        print('[epoch]', json.dumps(record, ensure_ascii=False), flush=True)
        with open(log_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')

        ckpt = {'model': model.state_dict(), 'config': cfg, 'epoch': epoch + 1, 'metrics': record}
        torch.save(ckpt, ckpt_dir / 'last.pt')
        if val_metrics and val_metrics['mag_l1'] < best_val_l1:
            best_val_l1 = val_metrics['mag_l1']
            torch.save(ckpt, ckpt_dir / 'best.pt')
            print(f'[checkpoint] new best val mag_l1={best_val_l1:.5f}', flush=True)

    print(f'[done] checkpoints saved to {ckpt_dir}', flush=True)
    return 0


def _validate(model: StreamingCHM, paths: list[Path], cfg: dict, device: torch.device) -> dict[str, float]:
    model.eval()
    sums: dict[str, float] = {}
    total_frames = 0
    with torch.no_grad():
        for vi, path in enumerate(paths):
            _, y, mask, sens, target = _prepare_volume(path, cfg, device, epoch=None)
            t = y.shape[1]
            x_pred = model.forward_sequence(y, mask, sens, sequence_id=vi)
            m = summarize_metrics(x_pred, target)
            ratio, _, _ = kspace_residual_terms(x_pred, y, mask, sens, fft_norm=model.fft_norm)
            norm_l1 = float(magnitude_l1_loss(x_pred, target, normalize=True).item())
            for k, v in m.items():
                sums[k] = sums.get(k, 0.0) + float(v) * t
            sums['kspace_residual'] = sums.get('kspace_residual', 0.0) + float(ratio) * t
            sums['mag_l1_norm'] = sums.get('mag_l1_norm', 0.0) + norm_l1 * t
            total_frames += t
    return {k: v / max(total_frames, 1) for k, v in sums.items()}


def cmd_evaluate(args, cfg: dict) -> int:
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location='cpu')
        if isinstance(ckpt, dict) and 'config' in ckpt and 'model' in ckpt['config']:
            cfg['model'] = copy.deepcopy(ckpt['config']['model'])
            # Re-apply explicit model overrides on top of the checkpoint architecture.
            for item in getattr(args, 'all_overrides', []):
                if '=' not in item:
                    continue
                key, raw = item.split('=', 1)
                if key.strip().startswith('model.'):
                    _deep_set(cfg, key.strip(), yaml.safe_load(raw))
        else:
            ckpt = {'model': ckpt}

    device = _select_device(cfg['trainer'].get('device', 'cuda'))
    model = build_model(cfg).to(device)
    if args.checkpoint:
        state_dict = ckpt.get('model', ckpt.get('state_dict'))
        model.load_state_dict(state_dict, strict=True)
        print(f'[checkpoint] loaded {args.checkpoint}', flush=True)
    else:
        print('[warn] No checkpoint given: evaluating an untrained random-initialized model', flush=True)
    model.eval()

    if args.files:
        paths = [_resolve_path(f) for f in args.files]
    else:
        splits = _split(cfg)
        paths = splits[args.split]
        if not paths:
            for alt in ('val', 'test', 'train'):
                if splits[alt]:
                    print(f'[warn] split {args.split} is empty; using {alt}', flush=True)
                    paths = splits[alt]
                    break
    if args.max_volumes is not None:
        paths = paths[:int(args.max_volumes)]
    if not paths:
        raise RuntimeError('No evaluation volumes found')
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(p)

    save_dir = _resolve_path(args.save_preds) if args.save_preds else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)

    metric_sums: dict[str, float] = {}
    total_frames = 0
    first_times: list[float] = []
    steady_times: list[float] = []
    total_time = 0.0
    per_volume = []

    for vi, path in enumerate(paths):
        volume_id, y, mask, sens, target = _prepare_volume(path, cfg, device, epoch=None)
        t = y.shape[1]
        state = StreamingState(capacity=model.history_length, sequence_id=vi)
        frames = []
        times = []
        with torch.no_grad():
            for ti in range(t):
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                x_t, state = model.step(
                    y[:, ti], mask[:, ti], sens[:, ti], state=state, frame_id=ti, valid=True, sequence_id=vi,
                )
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                times.append(time.perf_counter() - t0)
                frames.append(x_t[0])
            x_pred = torch.stack(frames, dim=0).unsqueeze(0)

        m = summarize_metrics(x_pred, target)
        ratio, _, _ = kspace_residual_terms(x_pred, y, mask, sens, fft_norm=model.fft_norm)
        norm_l1 = float(magnitude_l1_loss(x_pred, target, normalize=True).item())
        vol_metrics = {k: float(v) for k, v in m.items()}
        vol_metrics['mag_l1_norm'] = norm_l1
        vol_metrics['kspace_residual'] = float(ratio)
        per_volume.append({
            'volume_id': volume_id,
            'frames': t,
            'mask_seed': volume_mask_seed(int(cfg['data'].get('mask_seed', 42)), volume_id, epoch=None),
            'metrics': vol_metrics,
            'first_frame_ms': round(times[0] * 1000.0, 2),
            'steady_frame_ms': round((sum(times[1:]) / len(times[1:]) * 1000.0) if len(times) > 1 else times[0] * 1000.0, 2),
        })
        print(f'[val] {volume_id} frames={t} ' + ' '.join(f'{k}={v:.5g}' for k, v in vol_metrics.items()), flush=True)

        for k, v in vol_metrics.items():
            metric_sums[k] = metric_sums.get(k, 0.0) + v * t
        total_frames += t
        first_times.append(times[0])
        if len(times) > 1:
            steady_times.extend(times[1:])
        total_time += sum(times)

        if save_dir:
            torch.save({
                'pred_mag': x_pred[0].abs().cpu(), 'target_mag': target[0].cpu(), 'volume_id': volume_id,
            }, save_dir / f'{volume_id}.pt')

    aggregated = {k: v / max(total_frames, 1) for k, v in metric_sums.items()}
    peak_mb = None
    if device.type == 'cuda':
        peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
    summary = {
        'device': str(device),
        'device_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else (platform.processor() or platform.machine()),
        'torch_version': torch.__version__,
        'checkpoint': args.checkpoint,
        'model': {
            'param_count': int(sum(p.numel() for p in model.parameters())),
            'num_cascades': model.num_cascades,
            'cg_iterations': model.cg_iterations,
            'history_length': model.history_length,
            'use_chm': model.use_chm,
            'patch_size': model.patch_size,
            'search_window': model.search_window,
            'topk': model.topk,
            'fft_norm': model.fft_norm,
            'lambda_k': [float(w.detach().cpu()) for w in model.dc_weights()],
        },
        'data': {
            'acceleration': int(cfg['data'].get('acceleration', 8)),
            'sampling_type': cfg['model'].get('sampling_type', 'gro'),
            'mask_seed': int(cfg['data'].get('mask_seed', 42)),
            'calib_lines': cfg['data'].get('calib_lines', 16),
            'note': 'Z slices used as ordered proxy sequence for these example volumes',
        },
        'volumes': len(paths),
        'frames': total_frames,
        'metrics': {k: float(v) for k, v in aggregated.items()},
        'resources': {
            'first_frame_ms': round(sum(first_times) / len(first_times) * 1000.0, 2),
            'steady_frame_ms': round(sum(steady_times) / len(steady_times) * 1000.0, 2) if steady_times else None,
            'throughput_fps': round(total_frames / max(total_time, 1e-12), 2),
            'peak_memory_mb': peak_mb,
        },
        'per_volume': per_volume,
    }
    if args.output:
        out_path = _resolve_path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f'[saved] {out_path}', flush=True)
    print('[summary]', json.dumps({k: v for k, v in summary.items() if k != 'per_volume'}, indent=2, ensure_ascii=False), flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='streaming_chm CLI (check / train / evaluate)')
    sub = parser.add_subparsers(dest='command', required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument('--config', type=Path, default=DEFAULT_CONFIG, help='YAML config path')
        p.add_argument('--set', dest='overrides', action='append', default=[], metavar='KEY=VALUE',
                       help='Override any config field, e.g. --set model.use_chm=false')
        p.add_argument('--device', type=str, default=None, help='Shortcut for --set trainer.device=...')
        p.add_argument('--data-root', type=str, default=None, help='Shortcut for --set data.root=...')

    p_check = sub.add_parser('check', help='Data and single-frame model sanity check')
    add_common(p_check)
    p_check.add_argument('--file', type=str, default=None, help='Specific .h5 file (default: first under data.root)')

    p_train = sub.add_parser('train', help='Train the streaming model on volume sequences')
    add_common(p_train)
    p_train.add_argument('--output-dir', type=str, default=None, help='Shortcut for --set trainer.output_dir=...')
    p_train.add_argument('--epochs', type=int, default=None, help='Shortcut for --set trainer.epochs=...')
    p_train.add_argument('--lr', type=float, default=None, help='Shortcut for --set trainer.lr=...')

    p_eval = sub.add_parser('evaluate', help='Streaming evaluation and resource measurement')
    add_common(p_eval)
    p_eval.add_argument('--checkpoint', type=str, default=None, help='Checkpoint .pt (omit for untrained random model)')
    p_eval.add_argument('--files', nargs='*', default=None, help='Explicit evaluation volumes')
    p_eval.add_argument('--split', choices=['train', 'val', 'test'], default='test', help='Split when --files is not given')
    p_eval.add_argument('--max-volumes', type=int, default=None, help='Limit number of evaluated volumes')
    p_eval.add_argument('--save-preds', type=str, default=None, help='Directory to save predicted magnitudes')
    p_eval.add_argument('--output', type=str, default=None, help='Write JSON summary to this path')

    args = parser.parse_args(argv)
    overrides = list(args.overrides or [])
    if args.device is not None:
        overrides.append(f'trainer.device={args.device}')
    if args.data_root is not None:
        overrides.append(f'data.root={args.data_root}')
    if args.command == 'train':
        if args.output_dir is not None:
            overrides.append(f'trainer.output_dir={args.output_dir}')
        if args.epochs is not None:
            overrides.append(f'trainer.epochs={args.epochs}')
        if args.lr is not None:
            overrides.append(f'trainer.lr={args.lr}')
    args.all_overrides = overrides

    cfg = load_config(args.config, overrides)
    if args.command == 'check':
        return cmd_check(args, cfg)
    if args.command == 'train':
        return cmd_train(args, cfg)
    if args.command == 'evaluate':
        return cmd_evaluate(args, cfg)
    raise ValueError(args.command)


if __name__ == '__main__':
    raise SystemExit(main())
