"""Training and validation loop for the CHM-VN streaming model."""

from __future__ import annotations

import json
import math
import queue
import random
import threading
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import yaml

from .config import (
    CHECKPOINT_FORMAT, build_model, load_checkpoint, resolve_path, resolve_split,
    select_device, set_seed, validate_config,
)
from .cuda_graph import CudaGraphFrameRunner, CudaGraphInferRunner
from .data import (
    generate_gro_mask, load_volume, mask_seed_for_volume, prepare_observed_data,
    volume_shape_counts,
)
from .evaluation import summarize_timing
from .losses import magnitude_l1_loss, streaming_chm_loss
from .metrics import summarize_metrics
from .prepare import prepare_volume


_LOSS_KEYS = (
    'l1_loss', 'ssim_loss', 'dc_loss', 'gradient_loss',
    'weighted_l1_loss', 'weighted_ssim_loss', 'weighted_dc_loss',
    'weighted_gradient_loss', 'total_loss',
)
_GRAPH_MIN_PIXELS = 65536
_GRAPH_MAX_SHAPES = 3
_GRAPH_PIXEL_BUDGET = 3 * 448 * 256


class _VolumePrefetcher:
    """Background HDF5/mask CPU loader overlapped with GPU training."""

    def __init__(self, paths, cfg: dict, device: torch.device, epoch: int | None = None, depth: int = 2):
        self.paths = list(paths)
        self.cfg = cfg
        self.device = device
        self.epoch = epoch
        self.max_frames = cfg['data'].get('max_frames')
        self.queue: queue.Queue = queue.Queue(maxsize=max(1, int(depth)))
        self.stop_event = threading.Event()
        self._pinned_keep: list = []
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def _load_one(self, path):
        sample = load_volume(path, max_frames=self.max_frames)
        data_cfg = self.cfg['data']
        t, _, h, w = sample.kspace.shape
        seed = mask_seed_for_volume(
            int(data_cfg.get('mask_seed', 42)), sample.volume_id, epoch=self.epoch,
        )
        mask = generate_gro_mask(
            num_frames=t, height=h, width=w,
            acceleration=int(data_cfg.get('acceleration', 8)),
            sampling_mode=data_cfg.get('sampling_mode', 'gro_acs'),
            acs_lines=int(data_cfg.get('acs_lines', 16)),
            calib_lines=data_cfg.get('calib_lines', 16),
            seed=seed, device='cpu',
        )
        try:
            kspace = sample.kspace.pin_memory()
            mask_p = mask.pin_memory()
            target = sample.target_mag.pin_memory()
            return sample.volume_id, kspace, mask_p, target, True
        except Exception:  # noqa: BLE001 - fallback to pageable CPU transfer
            return sample.volume_id, sample.kspace, mask, sample.target_mag, False

    def _put(self, item) -> None:
        while not self.stop_event.is_set():
            try:
                self.queue.put(item, timeout=0.1)
                return
            except queue.Full:
                continue

    def _worker(self) -> None:
        try:
            for path in self.paths:
                if self.stop_event.is_set():
                    break
                self._put((True, self._load_one(path)))
        except BaseException as exc:  # noqa: BLE001 - propagate to main thread
            self._put((False, exc))
        finally:
            self._put((True, None))

    def next(self):
        ok, payload = self.queue.get()
        if not ok:
            raise payload
        if payload is None:
            return None
        volume_id, kspace, mask, target, pinned = payload
        data_cfg = self.cfg['data']
        non_blocking = bool(pinned)
        if pinned:
            self._pinned_keep.append((kspace, mask, target))
            if len(self._pinned_keep) > 4:
                self._pinned_keep.pop(0)
        kspace_dev = kspace.to(self.device, non_blocking=non_blocking).unsqueeze(0)
        mask_dev = mask.to(self.device, non_blocking=non_blocking, dtype=torch.float32).unsqueeze(0)
        target_dev = target.to(self.device, non_blocking=non_blocking).unsqueeze(0)
        y, sens = prepare_observed_data(
            kspace_dev, mask_dev,
            calib_lines=data_cfg.get('calib_lines', 16),
            smooth_sigma=float(data_cfg.get('sens_smooth_sigma', 2.0)),
            sens_eps=float(data_cfg.get('sens_eps', 1e-6)),
            sampling_mode=data_cfg.get('sampling_mode', 'gro_acs'),
            acs_lines=int(data_cfg.get('acs_lines', 16)),
            acceleration=int(data_cfg.get('acceleration', 8)),
            verbose=False,
        )
        return volume_id, y, mask_dev, sens, target_dev

    def close(self) -> None:
        self.stop_event.set()
        try:
            while True:
                self.queue.get_nowait()
        except queue.Empty:
            pass
        if self.thread.is_alive():
            self.thread.join(timeout=2.0)


def _iter_prepared_volumes(paths, cfg: dict, device: torch.device, epoch: int | None = None, verbose: bool = False):
    if device.type != 'cuda':
        for path in paths:
            volume_id, y, mask, sens, target = prepare_volume(path, cfg, device, epoch=epoch)
            yield path, volume_id, y, mask, sens, target
        return
    prefetcher = _VolumePrefetcher(paths, cfg, device, epoch=epoch)
    try:
        for path in paths:
            item = prefetcher.next()
            if item is None:
                break
            volume_id, y, mask, sens, target = item
            yield path, volume_id, y, mask, sens, target
    finally:
        prefetcher.close()


def _select_graph_shapes(train_paths, cfg: dict) -> list[tuple[int, int, int]]:
    counts = volume_shape_counts(train_paths, max_frames=cfg['data'].get('max_frames'))
    candidates = [
        (shape, frames) for shape, frames in counts.items()
        if shape[1] * shape[2] >= _GRAPH_MIN_PIXELS
    ]
    candidates.sort(key=lambda item: (-item[1], item[0]))
    selected: list[tuple[int, int, int]] = []
    total_pixels = 0
    for shape, _ in candidates:
        if len(selected) >= _GRAPH_MAX_SHAPES:
            break
        pixels = shape[1] * shape[2]
        if selected:
            if total_pixels + pixels > _GRAPH_PIXEL_BUDGET:
                continue
        elif pixels > 2 * _GRAPH_PIXEL_BUDGET:
            continue
        selected.append(shape)
        total_pixels += pixels
    return selected


def _graph_forward_backward(wrapper, y, mask_bool, sens, target, t, schedule, device, collect_gate=False):
    wrapper.reset_history()
    loss_scale = torch.tensor(1.0 / float(t), dtype=torch.float32, device=device)
    threshold_val = schedule['selection_threshold']
    threshold_t = torch.tensor(
        0.0 if threshold_val is None else float(threshold_val),
        dtype=torch.float32, device=device,
    )
    blend_t = torch.tensor(float(schedule['confidence_blend']), dtype=torch.float32, device=device)
    hist_enabled = bool(getattr(wrapper, 'history_enabled', False))
    loss_sum = torch.zeros(len(_LOSS_KEYS), dtype=torch.float32, device=device)
    res_meas = torch.zeros(2, dtype=torch.float32, device=device)
    gate_mean_sum = torch.zeros((), dtype=torch.float32, device=device) if collect_gate else None
    history_frames = 0
    for ti in range(t):
        outs = wrapper(
            y[:, ti], mask_bool[:, ti], sens[:, ti], target[:, ti],
            threshold_t, blend_t, loss_scale,
        )
        outs[0].backward()
        wrapper.update_history(outs[8])
        loss_sum.add_(outs[1].detach())
        res_meas.add_(outs[2].detach())
        if collect_gate and hist_enabled and ti > 0:
            gate_mean_sum.add_(outs[5].detach())
            history_frames += 1
    return {
        'loss_sum': loss_sum,
        'res_meas': res_meas,
        'gate_mean_sum': gate_mean_sum,
        'history_frames': history_frames,
    }


def _ensure_graph_grad_buffers(model) -> None:
    for p in model.parameters():
        if p.requires_grad and p.grad is None:
            p.grad = torch.zeros_like(p)


def _gate_alpha_values(model) -> list[float]:
    """Per-cascade CHM gate alpha values (only read when debug logging is on)."""
    if model.chms is None:
        return []
    return [float(chm.alpha.detach().cpu()) for chm in model.chms]


def warmup_cosine_factor(
        step: int, total_updates: int, warmup_steps: int, min_ratio: float,
) -> float:
    """LR multiplier at 0-based optimizer update index `step`."""
    if total_updates <= 0:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    if total_updates <= warmup_steps:
        return float(min_ratio)
    cosine_steps = total_updates - warmup_steps
    if cosine_steps <= 1:
        return float(min_ratio)
    progress = float(step - warmup_steps) / float(cosine_steps - 1)
    progress = min(max(progress, 0.0), 1.0)
    return float(min_ratio) + (1.0 - float(min_ratio)) * 0.5 * (1.0 + math.cos(math.pi * progress))


def build_scheduler(optimizer: torch.optim.Optimizer, total_updates: int, trainer_cfg: dict):
    """Create the 5% linear warmup + cosine LR scheduler keyed to real updates."""
    if total_updates < 1:
        raise ValueError(f'total_updates must be >= 1, got {total_updates}')
    base_lr = float(trainer_cfg['lr'])
    min_lr = float(trainer_cfg['min_lr'])
    warmup_fraction = float(trainer_cfg['warmup_fraction'])
    warmup_steps = int(math.ceil(total_updates * warmup_fraction)) if warmup_fraction > 0 else 0
    warmup_steps = min(warmup_steps, total_updates)
    min_ratio = min(1.0, max(0.0, min_lr / base_lr))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: warmup_cosine_factor(step, total_updates, warmup_steps, min_ratio),
    )
    return scheduler, {
        'total_updates': int(total_updates),
        'warmup_steps': int(warmup_steps),
        'warmup_fraction': warmup_fraction,
        'min_lr_ratio': min_ratio,
    }


def capture_rng_state() -> dict:
    state = {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch': torch.get_rng_state(),
        'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    return state


def restore_rng_state(state: dict) -> None:
    if not isinstance(state, dict):
        raise ValueError('rng_state in checkpoint must be a mapping')
    for key in ('python', 'numpy', 'torch'):
        if key not in state:
            raise ValueError(f'rng_state missing {key!r}')
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    cuda_state = state.get('cuda')
    if cuda_state is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(cuda_state)


def _save_checkpoint(
        path: Path,
        model,
        optimizer,
        scheduler,
        epoch: int,
        global_step: int,
        cfg: dict,
        best_psnr: float | None,
        best_ssim: float | None,
        record: dict,
) -> None:
    ckpt = {
        'format': CHECKPOINT_FORMAT,
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(),
        'epoch': int(epoch),
        'global_step': int(global_step),
        'config': cfg,
        'best_metrics': {
            'best_psnr': None if best_psnr is None else float(best_psnr),
            'best_ssim': None if best_ssim is None else float(best_ssim),
        },
        'rng_state': capture_rng_state(),
        'metrics': record,
    }
    torch.save(ckpt, path)


def _validate(model, paths: list[Path], cfg: dict, device: torch.device, infer_runner=None) -> dict:
    """Validation with equal valid-frame averaging and per-frame inference timing."""
    trainer_cfg = cfg['trainer']
    l1_weight = float(trainer_cfg['l1_weight'])
    ssim_weight = float(trainer_cfg['ssim_weight'])
    lambda_dc = float(trainer_cfg['lambda_dc'])
    lambda_grad = float(trainer_cfg.get('lambda_grad', 0.0))
    model.eval()
    sums: dict[str, float] = {}
    residual_energy = 0.0
    measured_energy = 0.0
    total_frames = 0
    per_sequence_ms: list[list[float]] = []
    use_cuda_events = device.type == 'cuda'
    eval_schedule = model.resolve_chm_schedule(None)
    with torch.no_grad():
        for vi, (_path, _volume_id, y, mask, sens, target) in enumerate(
                _iter_prepared_volumes(paths, cfg, device, epoch=None)):
            t = int(y.shape[1])
            if t < 1:
                continue
            frame_inputs = [
                (y[:, ti].contiguous(), mask[:, ti].contiguous(), sens[:, ti].contiguous())
                for ti in range(t)
            ]
            infer_graph = None
            if infer_runner is not None and device.type == 'cuda':
                height, width = int(y.shape[-2]), int(y.shape[-1])
                if height * width >= _GRAPH_MIN_PIXELS:
                    infer_graph = infer_runner.get(
                        (int(y.shape[2]), height, width), eval_schedule,
                        bypass_chm=False, history_lag=0,
                    )
            state = None
            frames = []
            times_ms: list[float] = []
            start_events: list = []
            end_events: list = []
            if infer_graph is not None:
                infer_graph.reset_history()
            for ti, (yf, mf, sf) in enumerate(frame_inputs):
                if use_cuda_events:
                    start_ev = torch.cuda.Event(enable_timing=True)
                    end_ev = torch.cuda.Event(enable_timing=True)
                    start_ev.record()
                    if infer_graph is not None:
                        x_t = infer_graph.step(yf, mf, sf)
                    else:
                        x_t, state = model.step(
                            yf, mf, sf, state=state, frame_id=ti, valid=True, sequence_id=vi,
                        )
                    end_ev.record()
                    start_events.append(start_ev)
                    end_events.append(end_ev)
                else:
                    t0 = time.perf_counter()
                    if infer_graph is not None:
                        x_t = infer_graph.step(yf, mf, sf)
                    else:
                        x_t, state = model.step(
                            yf, mf, sf, state=state, frame_id=ti, valid=True, sequence_id=vi,
                        )
                    ms = (time.perf_counter() - t0) * 1000.0
                    times_ms.append(ms)
                frames.append(x_t)
            if use_cuda_events:
                torch.cuda.synchronize(device)
                times_ms = [
                    float(se.elapsed_time(ee)) for se, ee in zip(start_events, end_events)
                ]
            x_pred = torch.stack(frames, dim=1)
            per_sequence_ms.append(times_ms)
            metrics = summarize_metrics(x_pred, target)
            loss_parts = streaming_chm_loss(
                x_pred, target, y, mask, sens,
                valid_mask=None,
                l1_weight=l1_weight,
                ssim_weight=ssim_weight,
                lambda_dc=lambda_dc,
                lambda_grad=lambda_grad,
                fft_norm=model.fft_norm,
            )
            norm_l1 = float(magnitude_l1_loss(x_pred, target).item())
            for k, v in metrics.items():
                sums[k] = sums.get(k, 0.0) + float(v) * t
            sums['mag_l1_norm'] = sums.get('mag_l1_norm', 0.0) + norm_l1 * t
            for k in _LOSS_KEYS:
                sums[k] = sums.get(k, 0.0) + float(loss_parts[k].item()) * t
            residual_energy += float(loss_parts['residual_energy'].item())
            measured_energy += float(loss_parts['measured_energy'].item())
            total_frames += t
    out = {k: v / max(total_frames, 1) for k, v in sums.items()}
    out['kspace_residual'] = residual_energy / (measured_energy + 1e-12)
    if per_sequence_ms:
        timing = summarize_timing(per_sequence_ms)
        out['avg_frame_inference_ms'] = timing['avg_frame_inference_ms']
        out['first_frame_ms'] = timing['first_frame_ms']
        out['steady_frame_ms'] = timing['steady_frame_ms']
    return out


def _avg_float_or_none(total: float, count: int):
    if count <= 0:
        return None
    return float(total / float(count))


def _optional_metric(metrics: dict, key: str):
    value = metrics.get(key)
    return None if value is None else float(value)


def _fmt_optional(value, spec: str) -> str:
    if value is None:
        return 'N/A'
    return format(float(value), spec)


def run_train(cfg: dict) -> int:
    cfg = validate_config(cfg)
    trainer_cfg = cfg['trainer']
    seed = int(trainer_cfg['seed'])
    set_seed(seed)
    device = select_device(trainer_cfg.get('device', 'cuda'))
    out_dir = resolve_path(trainer_cfg['output_dir'])
    ckpt_dir = out_dir / 'checkpoints'
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / 'metrics.jsonl'
    debug_logging = bool(trainer_cfg.get('debug_logging', False))
    debug_log_path = out_dir / 'debug_metrics.jsonl' if debug_logging else None
    with open(out_dir / 'config.yaml', 'w', encoding='utf-8') as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)

    splits = resolve_split(cfg)
    print(f'[split] manifest counts: train={len(splits["train"])} val={len(splits["val"])} '
          f'test={len(splits["test"])}', flush=True)
    train_paths = list(splits['train'])
    val_paths = list(splits['val'])
    if cfg['data'].get('max_train_volumes') is not None:
        train_paths = train_paths[:int(cfg['data']['max_train_volumes'])]
    if cfg['data'].get('max_val_volumes') is not None:
        val_paths = val_paths[:int(cfg['data']['max_val_volumes'])]
    if not train_paths:
        raise RuntimeError('No training volumes found')
    print(f'[split] using train={len(train_paths)} val={len(val_paths)}', flush=True)

    epochs = int(trainer_cfg['epochs'])
    total_updates = epochs * len(train_paths)
    model = build_model(cfg).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f'[model] device={device} params={param_count} cascades={model.num_cascades} '
          f'cg_iterations={model.cg_iterations} cg_lambda={model.cg_lambda} '
          f'use_chm={model.use_chm} representation={model.image_representation} '
          f'encoder_channels={list(model.encoder_channels)} pools={model.num_pool_layers} '
          f'history_length={model.history_length} chm_cascades={model.active_chm_cascades} '
          f'similarity={model.similarity_type}/{model.selection_mode} '
          f'threshold={model.similarity_threshold} amp={bool(trainer_cfg.get("amp", False))} '
          f'compile={bool(trainer_cfg.get("compile", False))}', flush=True)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(trainer_cfg['lr']),
        weight_decay=float(trainer_cfg['weight_decay']),
    )
    scheduler, sched_info = build_scheduler(optimizer, total_updates, trainer_cfg)
    use_amp = bool(trainer_cfg.get('amp', False)) and device.type == 'cuda'
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp) if device.type == 'cuda' else None

    start_epoch = 0
    global_step = 0
    best_psnr: float | None = None
    best_ssim: float | None = None
    resume_cfg = trainer_cfg.get('resume')
    if resume_cfg:
        resume_ckpt = load_checkpoint(resume_cfg, require_resume=True)
        saved_cfg = validate_config(resume_ckpt['config'])
        if saved_cfg['model'] != cfg['model']:
            raise ValueError(
                'Cannot resume: checkpoint model config differs from current model config. '
                f'saved={saved_cfg["model"]} current={cfg["model"]}'
            )
        try:
            model.load_state_dict(resume_ckpt['model'], strict=True)
        except RuntimeError as exc:
            raise ValueError(f'Incompatible model state in resume checkpoint: {exc}') from exc
        optimizer.load_state_dict(resume_ckpt['optimizer'])
        scheduler.load_state_dict(resume_ckpt['scheduler'])
        start_epoch = int(resume_ckpt['epoch'])
        global_step = int(resume_ckpt['global_step'])
        best_metrics_saved = resume_ckpt.get('best_metrics') or {}
        best_psnr = best_metrics_saved.get('best_psnr')
        best_ssim = best_metrics_saved.get('best_ssim')
        restore_rng_state(resume_ckpt['rng_state'])
        print(f'[resume] loaded {resolve_path(resume_cfg)} epoch={start_epoch} '
              f'global_step={global_step} best_psnr={best_psnr} best_ssim={best_ssim}', flush=True)

    l1_weight = float(trainer_cfg['l1_weight'])
    ssim_weight = float(trainer_cfg['ssim_weight'])
    lambda_dc = float(trainer_cfg['lambda_dc'])
    lambda_grad = float(trainer_cfg.get('lambda_grad', 0.0))
    grad_clip = float(trainer_cfg['grad_clip'])
    grad_diag_interval = int(trainer_cfg.get('grad_diag_interval', 0))
    print(
        f'[train] epochs={epochs} optimizer=AdamW lr={float(trainer_cfg["lr"]):.2e} '
        f'min_lr={float(trainer_cfg["min_lr"]):.2e} weight_decay={float(trainer_cfg["weight_decay"]):g} '
        f'scheduler=cosine warmup_fraction={float(trainer_cfg["warmup_fraction"]):g} '
        f'warmup_steps={sched_info["warmup_steps"]}/{sched_info["total_updates"]} '
        f'grad_clip={grad_clip:g} l1_weight={l1_weight:g} ssim_weight={ssim_weight:g} '
        f'lambda_dc={lambda_dc:g} lambda_grad={lambda_grad:g} seed={seed} '
        f'amp={use_amp} compile={bool(trainer_cfg.get("compile", False))} '
        f'debug_logging={debug_logging}',
        flush=True,
    )
    device_zero = torch.zeros((), device=device, dtype=torch.float32)

    graph_runner = None
    accelerated_shapes: list[tuple[int, int, int]] = []
    if (
            bool(trainer_cfg.get('compile', False)) and device.type == 'cuda'
            and not use_amp and grad_diag_interval == 0
    ):
        accelerated_shapes = _select_graph_shapes(train_paths, cfg)
        if accelerated_shapes:
            graph_runner = CudaGraphFrameRunner(model, cfg, device)
    infer_runner = None
    if bool(trainer_cfg.get('compile', False)) and device.type == 'cuda':
        infer_runner = CudaGraphInferRunner(model, cfg, device)

    for epoch in range(start_epoch, epochs):
        model.train()
        order = list(train_paths)
        random.Random(seed + epoch).shuffle(order)
        t_epoch = time.perf_counter()
        epoch_loss_sums = {k: 0.0 for k in _LOSS_KEYS}
        epoch_residual_energy = 0.0
        epoch_measured_energy = 0.0
        epoch_gate_mean_sum = 0.0
        epoch_gate_frames = 0
        epoch_frames = 0
        grad_norm_sum = 0.0
        grad_norm_max = 0.0
        clip_scale_sum = 0.0
        lr_last = float(optimizer.param_groups[0]['lr'])
        epoch_grad_image_sum = 0.0
        epoch_grad_dc_sum = 0.0
        epoch_grad_diag_count = 0

        for vi, (path, volume_id, y, mask, sens, target) in enumerate(
                _iter_prepared_volumes(order, cfg, device, epoch=epoch)):
            t = int(y.shape[1])
            if t < 1:
                raise RuntimeError(f'Volume {path} has no frames')
            warmup_progress = min(1.0, max(0.0, float(global_step) / float(max(total_updates, 1))))
            schedule = None
            wrapper = None
            if graph_runner is not None and not graph_runner.failed:
                schedule = model.resolve_chm_schedule(warmup_progress)
                shape = (int(y.shape[2]), int(y.shape[3]), int(y.shape[4]))
                if shape in accelerated_shapes:
                    if graph_runner.stage_key != (schedule['selection_mode'], schedule['similarity_type']):
                        graph_runner.activate_stage(schedule, accelerated_shapes)
                    if not graph_runner.failed:
                        wrapper = graph_runner.get(shape)
            precomputed_losses = None
            x_t = loss_parts = loss = step_diag = None
            vol_gate_mean_sum = 0.0
            vol_gate_frames = 0
            vol_grad_image = None
            vol_grad_dc = None
            if wrapper is not None:
                _ensure_graph_grad_buffers(model)
                optimizer.zero_grad(set_to_none=False)
                info = _graph_forward_backward(
                    wrapper, y, mask.bool(), sens, target, t, schedule, device,
                    collect_gate=debug_logging,
                )
                history_frames = int(info['history_frames'])
                transfer = [
                    info['loss_sum'] / float(t),
                    info['res_meas'],
                ]
                if debug_logging and info['gate_mean_sum'] is not None and history_frames > 0:
                    transfer.append((info['gate_mean_sum'] / float(history_frames)).reshape(1))
                flat_vals = torch.cat(transfer).detach().to('cpu').tolist()
                pos = 0
                vol_losses = {k: float(flat_vals[pos + i]) for i, k in enumerate(_LOSS_KEYS)}
                pos += len(_LOSS_KEYS)
                res_energy_val = float(flat_vals[pos])
                meas_energy_val = float(flat_vals[pos + 1])
                pos += 2
                if debug_logging and history_frames > 0:
                    vol_gate_mean_sum = float(flat_vals[pos]) * history_frames
                    vol_gate_frames = history_frames
                    pos += 1
                precomputed_losses = {
                    'vol_losses': vol_losses,
                    'kspace_residual': res_energy_val / (meas_energy_val + 1e-12),
                    'residual_energy': res_energy_val,
                    'measured_energy': meas_energy_val,
                }
                epoch_frames += t
            else:
                optimizer.zero_grad(set_to_none=True)
                state = None
                vol_loss_sums = {k: device_zero.clone() for k in _LOSS_KEYS}
                vol_residual_energy = device_zero.clone()
                vol_measured_energy = device_zero.clone()

                for ti in range(t):
                    step_kwargs = dict(
                        state=state, frame_id=ti, valid=True, sequence_id=0,
                        return_diagnostics=debug_logging, warmup_progress=warmup_progress,
                    )
                    if use_amp:
                        with torch.cuda.amp.autocast(enabled=True):
                            step_out = model.step(y[:, ti], mask[:, ti], sens[:, ti], **step_kwargs)
                    else:
                        step_out = model.step(y[:, ti], mask[:, ti], sens[:, ti], **step_kwargs)
                    if debug_logging:
                        x_t, state, step_diag = step_out
                    else:
                        x_t, state = step_out
                        step_diag = None
                    loss_parts = streaming_chm_loss(
                        x_t, target[:, ti], y[:, ti], mask[:, ti], sens[:, ti],
                        valid_mask=None,
                        l1_weight=l1_weight,
                        ssim_weight=ssim_weight,
                        lambda_dc=lambda_dc,
                        lambda_grad=lambda_grad,
                        fft_norm=model.fft_norm,
                    )
                    loss = loss_parts['total_loss']
                    if not torch.isfinite(loss):
                        raise RuntimeError(
                            f'Non-finite total loss at epoch {epoch + 1}, volume {volume_id}, frame {ti}'
                        )

                    # Optional low-frequency shared-encoder gradient diagnostics.
                    compute_grad_diag = (
                        debug_logging and grad_diag_interval > 0 and not use_amp
                        and (global_step % grad_diag_interval == 0)
                        and ti == min(1, t - 1)
                    )
                    if compute_grad_diag:
                        shared_params = [
                            p for name, p in model.named_parameters()
                            if name.startswith('encoder.') and p.requires_grad
                        ]
                        image_loss = (
                            loss_parts['weighted_l1_loss'] + loss_parts['weighted_ssim_loss']
                            + loss_parts['weighted_gradient_loss']
                        )
                        dc_component = loss_parts['weighted_dc_loss']
                        if shared_params:
                            img_grads = torch.autograd.grad(
                                image_loss / float(t), shared_params,
                                retain_graph=True, allow_unused=True,
                            )
                            dc_grads = torch.autograd.grad(
                                dc_component / float(t), shared_params,
                                retain_graph=True, allow_unused=True,
                            )
                            img_sq = torch.zeros((), device=device)
                            for g in img_grads:
                                if g is not None:
                                    img_sq = img_sq + g.detach().float().pow(2).sum()
                            dc_sq = torch.zeros((), device=device)
                            for g in dc_grads:
                                if g is not None:
                                    dc_sq = dc_sq + g.detach().float().pow(2).sum()
                            vol_grad_image = img_sq.sqrt()
                            vol_grad_dc = dc_sq.sqrt()

                    # Average gradient over all valid frames of the volume.
                    if use_amp and scaler is not None:
                        scaler.scale(loss / float(t)).backward()
                    else:
                        (loss / float(t)).backward()
                    for k in _LOSS_KEYS:
                        vol_loss_sums[k] = vol_loss_sums[k] + loss_parts[k].detach().float()
                    vol_residual_energy = vol_residual_energy + loss_parts['residual_energy'].detach().float()
                    vol_measured_energy = vol_measured_energy + loss_parts['measured_energy'].detach().float()
                    if debug_logging and step_diag is not None and step_diag['gate_mean'] is not None:
                        vol_gate_mean_sum += float(step_diag['gate_mean'])
                        vol_gate_frames += 1
                    epoch_frames += 1

            lr_used = float(optimizer.param_groups[0]['lr'])
            lr_last = lr_used
            if use_amp and scaler is not None:
                scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip))
            if not math.isfinite(grad_norm):
                raise RuntimeError(f'Non-finite gradient norm at epoch {epoch + 1}, volume {volume_id}')
            if debug_logging:
                # Mean clipping scale factor (1.0 when the step was not clipped).
                clip_scale = 1.0 if grad_norm <= grad_clip else grad_clip / max(grad_norm, 1e-12)
                grad_norm_sum += grad_norm
                grad_norm_max = max(grad_norm_max, grad_norm)
                clip_scale_sum += clip_scale
            if use_amp and scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            scheduler.step()
            global_step += 1

            if precomputed_losses is not None:
                vol_losses = precomputed_losses['vol_losses']
                epoch_residual_energy += precomputed_losses['residual_energy']
                epoch_measured_energy += precomputed_losses['measured_energy']
            else:
                vol_losses = {
                    k: float((vol_loss_sums[k] / float(t)).item()) for k in _LOSS_KEYS
                }
                epoch_residual_energy += float(vol_residual_energy.item())
                epoch_measured_energy += float(vol_measured_energy.item())
            for k in _LOSS_KEYS:
                epoch_loss_sums[k] += vol_losses[k]
            epoch_gate_mean_sum += vol_gate_mean_sum
            epoch_gate_frames += vol_gate_frames
            if debug_logging and vol_grad_image is not None:
                epoch_grad_image_sum += float(vol_grad_image.detach().item())
                epoch_grad_dc_sum += float(vol_grad_dc.detach().item())
                epoch_grad_diag_count += 1
            x_t = loss_parts = loss = step_diag = None

        train_metrics = {
            k: v / max(epoch_frames, 1) for k, v in epoch_loss_sums.items()
        }

        val_metrics = _validate(model, val_paths, cfg, device, infer_runner=infer_runner) if val_paths else {}
        new_best_psnr = False
        new_best_ssim = False
        if 'psnr' in val_metrics:
            val_psnr = float(val_metrics['psnr'])
            if best_psnr is None or val_psnr > best_psnr:
                best_psnr = val_psnr
                new_best_psnr = True
        if 'ssim' in val_metrics:
            val_ssim = float(val_metrics['ssim'])
            if best_ssim is None or val_ssim > best_ssim:
                best_ssim = val_ssim
                new_best_ssim = True

        epoch_seconds = time.perf_counter() - t_epoch
        epoch_record = {
            'epoch': epoch + 1,
            'lr': lr_last,
            'train_l1_loss': train_metrics['l1_loss'],
            'train_ssim_loss': train_metrics['ssim_loss'],
            'train_dc_loss': train_metrics['dc_loss'],
            'train_total_loss': train_metrics['total_loss'],
            'val_total_loss': _optional_metric(val_metrics, 'total_loss'),
            'val_psnr': _optional_metric(val_metrics, 'psnr'),
            'val_ssim': _optional_metric(val_metrics, 'ssim'),
            'val_nrmse': _optional_metric(val_metrics, 'nrmse'),
            'val_kspace_residual': _optional_metric(val_metrics, 'kspace_residual'),
            'epoch_seconds': epoch_seconds,
        }
        print(
            f'Epoch [{epoch + 1:03d}/{epochs:03d}] | LR: {lr_last:.2e} | Time: {epoch_seconds:.2f}s',
            flush=True,
        )
        print(
            f'Train | Loss: {epoch_record["train_total_loss"]:.6f} '
            f'| L1: {epoch_record["train_l1_loss"]:.6f} '
            f'| SSIM-L: {epoch_record["train_ssim_loss"]:.6f} '
            f'| DC: {epoch_record["train_dc_loss"]:.6f}',
            flush=True,
        )
        print(
            f'Val   | Loss: {_fmt_optional(epoch_record["val_total_loss"], ".6f")} '
            f'| PSNR: {_fmt_optional(epoch_record["val_psnr"], ".3f")} '
            f'| SSIM: {_fmt_optional(epoch_record["val_ssim"], ".4f")} '
            f'| NRMSE: {_fmt_optional(epoch_record["val_nrmse"], ".4f")} '
            f'| KRes: {_fmt_optional(epoch_record["val_kspace_residual"], ".3e")}',
            flush=True,
        )
        with open(log_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(epoch_record, ensure_ascii=False) + '\n')
        if debug_logging:
            debug_record = {
                'epoch': epoch + 1,
                'global_step': global_step,
                'train_grad_norm_mean': grad_norm_sum / max(len(order), 1),
                'train_grad_norm_max': grad_norm_max,
                'train_grad_clip_scale_mean': clip_scale_sum / max(len(order), 1),
                'gate_alpha': _gate_alpha_values(model),
                'gate_mean': (epoch_gate_mean_sum / epoch_gate_frames) if epoch_gate_frames else None,
                'lr_next': float(optimizer.param_groups[0]['lr']),
            }
            if grad_diag_interval > 0:
                debug_record['shared_grad_norm_image'] = _avg_float_or_none(
                    epoch_grad_image_sum, epoch_grad_diag_count
                )
                debug_record['shared_grad_norm_dc'] = _avg_float_or_none(
                    epoch_grad_dc_sum, epoch_grad_diag_count
                )
            with open(debug_log_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(debug_record, ensure_ascii=False) + '\n')

        _save_checkpoint(
            ckpt_dir / 'last.pt', model, optimizer, scheduler, epoch + 1, global_step,
            cfg, best_psnr, best_ssim, epoch_record,
        )
        if new_best_psnr:
            _save_checkpoint(
                ckpt_dir / 'best_psnr.pt', model, optimizer, scheduler, epoch + 1, global_step,
                cfg, best_psnr, best_ssim, epoch_record,
            )
            print(
                f'[best] epoch {epoch + 1}: new best PSNR {best_psnr:.3f} -> checkpoints/best_psnr.pt',
                flush=True,
            )
        if new_best_ssim:
            _save_checkpoint(
                ckpt_dir / 'best_ssim.pt', model, optimizer, scheduler, epoch + 1, global_step,
                cfg, best_psnr, best_ssim, epoch_record,
            )
            print(
                f'[best] epoch {epoch + 1}: new best SSIM {best_ssim:.4f} -> checkpoints/best_ssim.pt',
                flush=True,
            )

    print(f'[done] checkpoints saved to {ckpt_dir}', flush=True)
    return 0
