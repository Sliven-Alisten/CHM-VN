"""Streaming evaluation / inference with isolated full-step frame timing."""

from __future__ import annotations

import copy
import json
import platform
import time
from pathlib import Path

import torch

from .config import (
    build_model, load_checkpoint, parse_override_value, resolve_path, resolve_split, select_device, set_nested,
    validate_config,
)
from .data import mask_seed_for_volume
from .losses import kspace_residual_terms, magnitude_l1_loss
from .metrics import summarize_metrics
from .prepare import prepare_volume
from .unet import DECODER_CHANNELS, ENCODER_CHANNELS


WARMUP_STEPS = 2


def summarize_timing(per_sequence_ms: list[list[float]]) -> dict:
    """Aggregate full-step frame timings across sequences (including first frames).

    `avg_frame_inference_ms` = total time of all valid frames / total valid
    frames, including each sequence's first frame.  `steady_frame_ms` averages
    all frames after the first of each sequence and is None when no sequence
    has a subsequent frame.
    """
    sequences = [list(times) for times in per_sequence_ms if len(times) > 0]
    total_frames = sum(len(times) for times in sequences)
    if total_frames == 0:
        raise ValueError('summarize_timing requires at least one valid frame')
    total_time_ms = float(sum(sum(times) for times in sequences))
    first_frames = [times[0] for times in sequences]
    steady_frames = [t for times in sequences for t in times[1:]]
    return {
        'avg_frame_inference_ms': total_time_ms / float(total_frames),
        'first_frame_ms': float(sum(first_frames) / len(first_frames)) if first_frames else None,
        'steady_frame_ms': float(sum(steady_frames) / len(steady_frames)) if steady_frames else None,
        'total_inference_ms': total_time_ms,
        'frames': int(total_frames),
        'sequences': len(sequences),
    }


def _load_model_for_eval(cfg: dict, checkpoint: str | None, overrides: list[str] | None):
    cfg = validate_config(cfg)
    ckpt = None
    if checkpoint:
        ckpt = load_checkpoint(checkpoint, require_resume=False)
        cfg['model'] = copy.deepcopy(ckpt['config']['model'])
        for item in overrides or []:
            if '=' not in item:
                raise ValueError(f'Override must be key=value, got {item!r}')
            key, raw = item.split('=', 1)
            if key.strip().startswith('model.'):
                set_nested(cfg, key.strip(), parse_override_value(raw))
        cfg = validate_config(cfg)
    else:
        print('[warn] No checkpoint given: evaluating an untrained random-initialized model', flush=True)
    device = select_device(cfg['trainer'].get('device', 'cuda'))
    model = build_model(cfg).to(device)
    if ckpt is not None:
        try:
            model.load_state_dict(ckpt['model'], strict=True)
        except RuntimeError as exc:
            raise RuntimeError(
                f'Checkpoint {resolve_path(checkpoint)} is incompatible with the current StreamingCHM '
                f'architecture: {exc}'
            ) from exc
        print(f'[checkpoint] loaded {checkpoint}', flush=True)
    model.eval()
    return model, cfg, device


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
    """Evaluate or run inference; `infer` and `evaluate` share this routine."""
    model, cfg, device = _load_model_for_eval(cfg, checkpoint, overrides)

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

    metric_sums: dict[str, float] = {}
    total_frames = 0
    per_volume = []
    per_sequence_ms: list[list[float]] = []
    input_sizes: list[list[int]] = []
    warmup_done = False
    warmup_steps_executed = 0
    save_timing_events = device.type == 'cuda'

    with torch.inference_mode():
        for vi, path in enumerate(paths):
            volume_id, y, mask, sens, target = prepare_volume(path, cfg, device, epoch=None)
            t = int(y.shape[1])
            if t < 1:
                raise RuntimeError(f'Volume {path} has no frames')
            height, width = int(y.shape[-2]), int(y.shape[-1])
            input_sizes.append([height, width])
            # Pre-slice contiguous per-frame inputs on device outside timing.
            frame_inputs = [
                (y[:, ti].contiguous(), mask[:, ti].contiguous(), sens[:, ti].contiguous())
                for ti in range(t)
            ]

            if not warmup_done:
                # Throwaway warm-up state is never used for official outputs;
                # official FIFO starts fresh below.
                wstate = None
                warmup_steps_executed = min(WARMUP_STEPS, t)
                for wti in range(warmup_steps_executed):
                    wy, wm, ws = frame_inputs[wti]
                    _, wstate = model.step(
                        wy, wm, ws, state=wstate, frame_id=wti, valid=True, sequence_id=vi,
                    )
                del wstate
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                warmup_done = True

            state = None
            frames = []
            times_ms: list[float] = []
            for ti, (yf, mf, sf) in enumerate(frame_inputs):
                if save_timing_events:
                    start_event = torch.cuda.Event(enable_timing=True)
                    end_event = torch.cuda.Event(enable_timing=True)
                    start_event.record()
                    x_t, state = model.step(
                        yf, mf, sf, state=state, frame_id=ti, valid=True, sequence_id=vi,
                    )
                    end_event.record()
                    torch.cuda.synchronize(device)
                    ms = float(start_event.elapsed_time(end_event))
                    frames.append(x_t.detach())
                else:
                    t0 = time.perf_counter()
                    x_t, state = model.step(
                        yf, mf, sf, state=state, frame_id=ti, valid=True, sequence_id=vi,
                    )
                    ms = (time.perf_counter() - t0) * 1000.0
                    frames.append(x_t.detach())
                times_ms.append(ms)

            # Metrics and saving are outside the timed region.
            x_pred = torch.stack(frames, dim=1)  # [B=1, T, H, W]
            metrics = summarize_metrics(x_pred, target)
            ratio, _, _ = kspace_residual_terms(
                x_pred, y, mask, sens, fft_norm=model.fft_norm,
            )
            norm_l1 = float(magnitude_l1_loss(x_pred, target).item())
            vol_metrics = {k: float(v) for k, v in metrics.items()}
            vol_metrics['mag_l1_norm'] = norm_l1
            vol_metrics['kspace_residual'] = float(ratio.item())
            per_sequence_ms.append(times_ms)
            per_volume.append({
                'volume_id': volume_id,
                'frames': t,
                'input_size': [height, width],
                'mask_seed': mask_seed_for_volume(int(cfg['data'].get('mask_seed', 42)), volume_id, epoch=None),
                'metrics': vol_metrics,
                'first_frame_ms': float(times_ms[0]),
                'steady_frame_ms': float(sum(times_ms[1:]) / len(times_ms[1:])) if len(times_ms) > 1 else None,
                'inference_ms': float(sum(times_ms)),
            })
            print(f'[val] {volume_id} frames={t} ' + ' '.join(f'{k}={v:.5g}' for k, v in vol_metrics.items()), flush=True)

            for k, v in vol_metrics.items():
                metric_sums[k] = metric_sums.get(k, 0.0) + v * t
            total_frames += t

            if save_dir:
                torch.save({
                    'pred_mag': x_pred[0].abs().cpu(),
                    'target_mag': target[0].cpu(),
                    'volume_id': volume_id,
                }, save_dir / f'{volume_id}.pt')

    timing = summarize_timing(per_sequence_ms)
    aggregated = {k: v / max(total_frames, 1) for k, v in metric_sums.items()}
    peak_mb = None
    if device.type == 'cuda':
        peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
    throughput = (timing['frames'] / (timing['total_inference_ms'] / 1000.0)) if timing['total_inference_ms'] > 0 else None
    gates = [float(chm.alpha.detach().cpu()) for chm in model.chms] if model.chms is not None else []
    resources = {
        'avg_frame_inference_ms': timing['avg_frame_inference_ms'],
        'first_frame_ms': timing['first_frame_ms'],
        'steady_frame_ms': timing['steady_frame_ms'],
        'total_inference_ms': timing['total_inference_ms'],
        'throughput_fps': throughput,
        'peak_memory_mb': peak_mb,
        'frames': int(total_frames),
        'device': str(device),
        'precision': 'float32/complex64',
        'input_size': input_sizes[0] if input_sizes else None,
        'input_sizes': input_sizes,
        'warmup_steps': int(warmup_steps_executed),
        'warmup_steps_configured': int(WARMUP_STEPS),
        'fifo_reset_before_timing': True,
        'timing_method': 'cuda_events' if device.type == 'cuda' else 'perf_counter',
        'timing_scope': 'full model.step (SENSE, all Cascades, CHM, CG, history write) per valid frame; '
                        'excludes I/O, mask/sens preprocessing, metrics and saving',
    }
    summary = {
        'device': str(device),
        'device_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else (platform.processor() or platform.machine()),
        'torch_version': torch.__version__,
        'precision': 'float32/complex64',
        'checkpoint': checkpoint,
        'model': {
            'param_count': int(sum(p.numel() for p in model.parameters())),
            'num_cascades': model.num_cascades,
            'cg_iterations': model.cg_iterations,
            'cg_lambda': model.cg_lambda,
            'history_length': model.history_length,
            'use_chm': model.use_chm,
            'patch_size': model.patch_size,
            'search_window': model.search_window,
            'topk': model.topk,
            'gate_alpha': gates,
            'input_channels': model.input_channels,
            'output_channels': model.output_channels,
            'bottleneck_channels': model.BOTTLENECK_CHANNELS,
            'encoder_channels': list(ENCODER_CHANNELS),
            'decoder_channels': list(DECODER_CHANNELS),
            'fft_norm': model.fft_norm,
            'use_local_align': model.use_local_align,
            'use_temporal_router': model.use_temporal_router,
            'use_gate': model.use_gate,
        },
        'data': {
            'acceleration': int(cfg['data'].get('acceleration', 8)),
            'sampling_type': cfg['model']['sampling_type'],
            'mask_seed': int(cfg['data'].get('mask_seed', 42)),
            'calib_lines': cfg['data'].get('calib_lines', 16),
            'note': 'Z slices used as ordered proxy sequence for these example volumes',
        },
        'volumes': len(paths),
        'frames': int(total_frames),
        'metrics': {k: float(v) for k, v in aggregated.items()},
        'resources': resources,
        'avg_frame_inference_ms': timing['avg_frame_inference_ms'],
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
