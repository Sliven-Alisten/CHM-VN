"""Streaming evaluation and inference (per-frame model.step) with metrics and resource logging."""

from __future__ import annotations

import copy
import json
import platform
import time
from pathlib import Path

import torch
import yaml

from .config import (
    build_model, resolve_path, resolve_split, select_device, set_nested,
)
from .data import mask_seed_for_volume
from .history import StreamingState
from .losses import kspace_residual_terms, magnitude_l1_loss
from .metrics import summarize_metrics
from .prepare import prepare_volume


def run_evaluate(
        cfg: dict,
        checkpoint: str | None = None,
        files: list[str] | None = None,
        split: str = 'test',
        max_volumes: int | None = None,
        save_preds: str | None = None,
        output: str | None = None,
        overrides: list[str] | None = None,
) -> int:
    """Evaluate or run inference on selected volumes and optionally save predictions/metrics.

    `evaluate` and `infer` share this implementation; `infer` only supplies default
    output paths (save_preds/output).
    """
    if checkpoint:
        ckpt = torch.load(checkpoint, map_location='cpu')
        if isinstance(ckpt, dict) and 'config' in ckpt and 'model' in ckpt['config']:
            cfg['model'] = copy.deepcopy(ckpt['config']['model'])
            # Re-apply explicit model overrides on top of the checkpoint architecture.
            for item in overrides or []:
                if '=' not in item:
                    continue
                key, raw = item.split('=', 1)
                if key.strip().startswith('model.'):
                    set_nested(cfg, key.strip(), yaml.safe_load(raw))
        else:
            ckpt = {'model': ckpt}

    device = select_device(cfg['trainer'].get('device', 'cuda'))
    model = build_model(cfg).to(device)
    if checkpoint:
        state_dict = ckpt.get('model', ckpt.get('state_dict'))
        model.load_state_dict(state_dict, strict=True)
        print(f'[checkpoint] loaded {checkpoint}', flush=True)
    else:
        print('[warn] No checkpoint given: evaluating an untrained random-initialized model', flush=True)
    model.eval()

    if files:
        paths = [resolve_path(f) for f in files]
    else:
        splits = resolve_split(cfg)
        paths = splits[split]
        if not paths:
            for alt in ('val', 'test', 'train'):
                if splits[alt]:
                    print(f'[warn] split {split} is empty; using {alt}', flush=True)
                    paths = splits[alt]
                    break
    if max_volumes is not None:
        paths = paths[:int(max_volumes)]
    if not paths:
        raise RuntimeError('No evaluation volumes found')
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(p)

    save_dir = resolve_path(save_preds) if save_preds else None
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
        volume_id, y, mask, sens, target = prepare_volume(path, cfg, device, epoch=None)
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

        metrics = summarize_metrics(x_pred, target)
        ratio, _, _ = kspace_residual_terms(x_pred, y, mask, sens, fft_norm=model.fft_norm)
        norm_l1 = float(magnitude_l1_loss(x_pred, target, normalize=True).item())
        vol_metrics = {k: float(v) for k, v in metrics.items()}
        vol_metrics['mag_l1_norm'] = norm_l1
        vol_metrics['kspace_residual'] = float(ratio)
        per_volume.append({
            'volume_id': volume_id,
            'frames': t,
            'mask_seed': mask_seed_for_volume(int(cfg['data'].get('mask_seed', 42)), volume_id, epoch=None),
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
        'checkpoint': checkpoint,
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
    if output:
        out_path = resolve_path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f'[saved] {out_path}', flush=True)
    print('[summary]', json.dumps({k: v for k, v in summary.items() if k != 'per_volume'}, indent=2, ensure_ascii=False), flush=True)
    return 0
