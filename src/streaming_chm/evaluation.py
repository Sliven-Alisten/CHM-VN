"""Streaming evaluation / inference with isolated full-step frame timing.

Supports three history modes:
  * ``normal``: official causal FIFO history.
  * ``bypass_chm``: same checkpoint, CHM injection/history bypassed.
  * ``wrong_history``: offline negative control using stale past history
    (newest completed frame skipped); strictly causal, never uses future
    frames and runs on an isolated FIFO state so it cannot pollute official
    evaluation state.
"""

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
from .cuda_graph import CudaGraphInferRunner
from .data import mask_seed_for_volume, volume_shape_counts, zero_filled_reconstruction
from .losses import kspace_residual_terms, magnitude_l1_loss
from .metrics import HFEN_FILTER_SPEC, per_frame_metrics, summarize_metrics
from .prepare import prepare_volume


WARMUP_STEPS = 2
HISTORY_MODES = ('normal', 'bypass_chm', 'wrong_history')


def summarize_timing(per_sequence_ms: list[list[float]]) -> dict:
    """Aggregate full-step frame timings across sequences (including first frames)."""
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
    checkpoint_info = {
        'name': Path(checkpoint).stem if checkpoint else 'untrained',
        'epoch': int(ckpt['epoch']) if ckpt is not None else None,
        'epochs': int(ckpt['config'].get('trainer', {}).get('epochs', cfg['trainer']['epochs']))
        if ckpt is not None else int(cfg['trainer']['epochs']),
    }
    return model, cfg, device, checkpoint_info


def _add_scaled(dst: dict[str, float], src: dict[str, float], weight: float) -> None:
    for k, v in src.items():
        dst[k] = dst.get(k, 0.0) + float(v) * weight


def _finalize_group(sums: dict[str, float], count: int) -> dict[str, float] | None:
    if count <= 0:
        return None
    return {k: v / float(count) for k, v in sums.items()}


def run_evaluate(
        cfg: dict,
        checkpoint: str | None = None,
        files: list[str] | None = None,
        split: str = 'test',
        max_volumes: int | None = None,
        save_preds: str | None = None,
        output: str | None = None,
        overrides: list[str] | None = None,
        history_mode: str = 'normal',
        save_visualizations: bool = False,
        visualization_dir: str | None = None,
) -> int:
    """Evaluate or run inference; `infer` and `evaluate` share this routine."""
    if history_mode not in HISTORY_MODES:
        raise ValueError(f'history_mode must be one of {HISTORY_MODES}, got {history_mode!r}')
    model, cfg, device, checkpoint_info = _load_model_for_eval(cfg, checkpoint, overrides)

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
    viz_dir = None
    if save_visualizations:
        viz_dir = resolve_path(visualization_dir) if visualization_dir else (
            save_dir if save_dir else resolve_path(cfg['trainer']['output_dir']) / 'infer_visualizations'
        )
        viz_dir.mkdir(parents=True, exist_ok=True)

    metric_sums: dict[str, float] = {}
    total_frames = 0
    per_volume = []
    per_sequence_ms: list[list[float]] = []
    input_sizes: list[list[int]] = []
    group_sums = {'first_frame': {}, 'with_history': {}, 'no_history': {}}
    group_counts = {'first_frame': 0, 'with_history': 0, 'no_history': 0}
    warmup_done = False
    warmup_steps_executed = 0
    save_timing_events = device.type == 'cuda'
    lag = 1 if history_mode == 'wrong_history' else 0
    bypass = history_mode == 'bypass_chm'
    graph_min_pixels = 65536
    infer_runner = None
    eval_schedule = model.resolve_chm_schedule(None)
    if device.type == 'cuda' and bool(cfg['trainer'].get('compile', False)):
        infer_runner = CudaGraphInferRunner(model, cfg, device)
        for shape in sorted(volume_shape_counts(paths)):
            if shape[1] * shape[2] >= graph_min_pixels:
                infer_runner.get(shape, eval_schedule, bypass_chm=bypass, history_lag=lag)

    with torch.inference_mode():
        for vi, path in enumerate(paths):
            volume_id, y, mask, sens, target = prepare_volume(path, cfg, device, epoch=None)
            t = int(y.shape[1])
            if t < 1:
                raise RuntimeError(f'Volume {path} has no frames')
            height, width = int(y.shape[-2]), int(y.shape[-1])
            input_sizes.append([height, width])
            frame_inputs = [
                (y[:, ti].contiguous(), mask[:, ti].contiguous(), sens[:, ti].contiguous())
                for ti in range(t)
            ]
            infer_graph = None
            if infer_runner is not None and height * width >= graph_min_pixels:
                infer_graph = infer_runner.get(
                    (int(y.shape[2]), height, width), eval_schedule,
                    bypass_chm=bypass, history_lag=lag,
                )

            if not warmup_done:
                warmup_steps_executed = min(WARMUP_STEPS, t)
                if infer_graph is not None:
                    infer_graph.reset_history()
                    for wti in range(warmup_steps_executed):
                        wy, wm, ws = frame_inputs[wti]
                        infer_graph.step(wy, wm, ws)
                    infer_graph.reset_history()
                    wstate = None
                else:
                    wstate = None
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
            if infer_graph is not None:
                infer_graph.reset_history()
            frames = []
            times_ms: list[float] = []
            usable_history_flags: list[bool] = []
            for ti, (yf, mf, sf) in enumerate(frame_inputs):
                if infer_graph is not None:
                    usable_hist = bool(
                        not bypass and model.history_enabled and ti >= 1 + lag
                    )
                else:
                    usable_hist = (
                        not bypass and model.state_has_usable_history(state, lag=lag)
                    )
                usable_history_flags.append(bool(usable_hist))
                step_kwargs = dict(
                    state=state, frame_id=ti, valid=True, sequence_id=vi,
                    bypass_chm=bypass, history_lag=lag,
                )
                if save_timing_events:
                    start_event = torch.cuda.Event(enable_timing=True)
                    end_event = torch.cuda.Event(enable_timing=True)
                    start_event.record()
                    if infer_graph is not None:
                        x_t = infer_graph.step(yf, mf, sf)
                    else:
                        x_t, state = model.step(yf, mf, sf, **step_kwargs)
                    end_event.record()
                    torch.cuda.synchronize(device)
                    ms = float(start_event.elapsed_time(end_event))
                    frames.append(x_t.detach())
                else:
                    t0 = time.perf_counter()
                    if infer_graph is not None:
                        x_t = infer_graph.step(yf, mf, sf)
                    else:
                        x_t, state = model.step(yf, mf, sf, **step_kwargs)
                    ms = (time.perf_counter() - t0) * 1000.0
                    frames.append(x_t.detach())
                times_ms.append(ms)

            # Metrics and saving are outside the timed region.
            x_pred = torch.stack(frames, dim=1)  # [B=1, T, H, W]
            frame_metrics = per_frame_metrics(x_pred, target)
            vol_metrics = {k: float(v.mean().item()) for k, v in frame_metrics.items()}
            ratio, _, _ = kspace_residual_terms(
                x_pred, y, mask, sens, fft_norm=model.fft_norm,
            )
            norm_l1 = float(magnitude_l1_loss(x_pred, target).item())
            vol_metrics['mag_l1_norm'] = norm_l1
            vol_metrics['kspace_residual'] = float(ratio.item())
            per_sequence_ms.append(times_ms)

            # First-frame vs with-history metric summaries over per-frame values.
            frame_cpu = {
                k: v.detach().float().reshape(-1).cpu().tolist() for k, v in frame_metrics.items()
            }
            first_sums: dict[str, float] = {}
            with_hist_sums: dict[str, float] = {}
            no_hist_sums: dict[str, float] = {}
            first_count = with_hist_count = no_hist_count = 0
            for ti in range(t):
                vals_t = {k: float(frame_cpu[k][ti]) for k in frame_cpu}
                if ti == 0:
                    _add_scaled(first_sums, vals_t, 1.0)
                    first_count += 1
                if usable_history_flags[ti]:
                    _add_scaled(with_hist_sums, vals_t, 1.0)
                    with_hist_count += 1
                else:
                    _add_scaled(no_hist_sums, vals_t, 1.0)
                    no_hist_count += 1
            if first_count:
                _add_scaled(group_sums['first_frame'], first_sums, 1.0)
                group_counts['first_frame'] += first_count
            if with_hist_count:
                _add_scaled(group_sums['with_history'], with_hist_sums, 1.0)
                group_counts['with_history'] += with_hist_count
            if no_hist_count:
                _add_scaled(group_sums['no_history'], no_hist_sums, 1.0)
                group_counts['no_history'] += no_hist_count

            per_volume.append({
                'volume_id': volume_id,
                'frames': t,
                'history_frames': int(sum(usable_history_flags)),
                'input_size': [height, width],
                'mask_seed': mask_seed_for_volume(int(cfg['data'].get('mask_seed', 42)), volume_id, epoch=None),
                'metrics': vol_metrics,
                'metrics_first_frame': _finalize_group(first_sums, first_count),
                'metrics_with_history': _finalize_group(with_hist_sums, with_hist_count),
                'first_frame_ms': float(times_ms[0]),
                'steady_frame_ms': float(sum(times_ms[1:]) / len(times_ms[1:])) if len(times_ms) > 1 else None,
                'inference_ms': float(sum(times_ms)),
            })

            for k, v in vol_metrics.items():
                metric_sums[k] = metric_sums.get(k, 0.0) + v * t
            total_frames += t

            if save_dir:
                torch.save({
                    'pred_mag': x_pred[0].abs().cpu(),
                    'target_mag': target[0].cpu(),
                    'volume_id': volume_id,
                }, save_dir / f'{volume_id}.pt')

            if viz_dir is not None:
                from .visualization import save_reconstruction_overview

                zf = zero_filled_reconstruction(y, mask, sens, fft_norm=model.fft_norm)
                zf_metrics = per_frame_metrics(zf, target)
                architecture = 'Concat-VN' if model.history_is_image else 'CHM-VN'
                ckpt_label = checkpoint_info['name']
                if checkpoint_info['epoch'] is not None:
                    ckpt_label += f" ckpt (epoch {checkpoint_info['epoch']})"
                title = (
                    f"{architecture} | {checkpoint_info['epochs']} epochs | "
                    f"{model.num_cascades} cascades / {model.cg_iterations} CG | "
                    f"{ckpt_label} | {split} volume | {volume_id}"
                )
                save_reconstruction_overview(
                    target, zf, x_pred, zf_metrics, frame_metrics, title,
                    viz_dir / f'{volume_id}_overview.png', cascades=model.num_cascades,
                )

    timing = summarize_timing(per_sequence_ms)
    aggregated = {k: v / max(total_frames, 1) for k, v in metric_sums.items()}
    peak_mb = None
    if device.type == 'cuda':
        peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
    throughput = (timing['frames'] / (timing['total_inference_ms'] / 1000.0)) if timing['total_inference_ms'] > 0 else None
    gates = [float(chm.alpha.detach().cpu()) for chm in model.chms] if model.chms is not None else []
    num_parameters = int(sum(p.numel() for p in model.parameters()))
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
        'history_mode': history_mode,
        'offline_diagnostic': bool(history_mode != 'normal'),
        'diagnostic_note': (
            'normal official causal history'
            if history_mode == 'normal' else
            ('same checkpoint with CHM bypassed' if history_mode == 'bypass_chm'
             else 'negative control using stale strictly-past history (newest completed frame skipped); '
                  'never uses future frames and does not modify official evaluation state')
        ),
        'model': {
            'param_count': num_parameters,
            'num_cascades': model.num_cascades,
            'cg_iterations': model.cg_iterations,
            'cg_lambda': model.cg_lambda,
            'history_length': model.history_length,
            'use_chm': model.use_chm,
            'image_representation': model.image_representation,
            'encoder_channels': list(model.encoder_channels),
            'num_pool_layers': model.num_pool_layers,
            'decoder_channels': list(model.decoder_channels),
            'bottleneck_channels': model.bottleneck_channels,
            'input_channels': model.input_channels,
            'output_channels': model.output_channels,
            'normalization': model.normalization,
            'activation': model.activation,
            'chm_cascade_indices': model.chm_cascade_indices,
            'active_chm_cascades': list(model.active_chm_cascades),
            'patch_size': model.patch_size,
            'search_window': model.search_window,
            'topk': model.topk,
            'similarity_type': model.similarity_type,
            'selection_mode': model.selection_mode,
            'similarity_threshold': model.similarity_threshold,
            'relative_margin': model.relative_margin,
            'max_candidates': model.max_candidates,
            'temperature': model.temperature,
            'confidence_temperature': model.confidence_temperature,
            'use_match_confidence': model.use_match_confidence,
            'threshold_warmup_enabled': model.threshold_warmup_enabled,
            'threshold_warmup_start_ratio': model.threshold_warmup_start_ratio,
            'threshold_warmup_end_ratio': model.threshold_warmup_end_ratio,
            'threshold_warmup_start_threshold': model.threshold_warmup_start_threshold,
            'patch_chunk_size': model.patch_chunk_size,
            'gate_alpha': gates,
            'fft_norm': model.fft_norm,
            'use_local_align': model.use_local_align,
            'use_temporal_router': model.use_temporal_router,
            'use_gate': model.use_gate,
        },
        'data': {
            'acceleration': int(cfg['data'].get('acceleration', 8)),
            'mask_seed': int(cfg['data'].get('mask_seed', 42)),
            'calib_lines': cfg['data'].get('calib_lines', 16),
            'note': 'Z slices used as ordered proxy sequence for these example volumes',
        },
        'metric_definitions': {
            'hfen_log_filter': HFEN_FILTER_SPEC,
            'gradient_mae': 'physical magnitude units: 0.5*(mean|dx(pred)-dx(gt)| + mean|dy(pred)-dy(gt)|)',
            'nmse': 'sum((pred-gt)^2) / (sum(gt^2)+eps); nrmse remains sqrt(nmse)',
        },
        'volumes': len(paths),
        'frames': int(total_frames),
        'metrics': {k: float(v) for k, v in aggregated.items()},
        'metrics_first_frame': _finalize_group(
            group_sums['first_frame'], group_counts['first_frame']
        ),
        'metrics_with_history': _finalize_group(
            group_sums['with_history'], group_counts['with_history']
        ),
        'metrics_no_history': _finalize_group(
            group_sums['no_history'], group_counts['no_history']
        ),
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

    def _summary_value(name: str, value, spec: str) -> str:
        if value is None:
            return f'{name}=N/A'
        if spec == 'int':
            return f'{name}={int(value)}'
        return f'{name}={float(value):{spec}}'
    summary_line = ' '.join([
        _summary_value('mag_l1', aggregated.get('mag_l1'), '.6f'),
        _summary_value('psnr', aggregated.get('psnr'), '.3f'),
        _summary_value('ssim', aggregated.get('ssim'), '.4f'),
        _summary_value('nrmse', aggregated.get('nrmse'), '.4f'),
        _summary_value('kspace_residual', aggregated.get('kspace_residual'), '.3e'),
        _summary_value('avg_frame_inference_ms', timing['avg_frame_inference_ms'], '.3f'),
        _summary_value('first_frame_latency_ms', timing['first_frame_ms'], '.3f'),
        _summary_value('steady_state_latency_ms', timing['steady_frame_ms'], '.3f'),
        _summary_value('peak_memory_mb', peak_mb, '.2f'),
        _summary_value('num_parameters', num_parameters, 'int'),
    ])
    print(f'[summary] {summary_line}', flush=True)
    return 0
