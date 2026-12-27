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


_CHM_STAT_KEYS = (
    'similarity_mean', 'best_similarity_mean', 'best_similarity_p10',
    'best_similarity_p50', 'best_similarity_p90', 'selected_count_mean',
    'zero_match_ratio', 'match_confidence_mean', 'attention_entropy',
    'history_injection_ratio',
)
_CASCADE_STAT_KEYS = _CHM_STAT_KEYS + ('gate_mean', 'gate_std')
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


def _graph_forward_backward(wrapper, y, mask_bool, sens, target, t, schedule, device):
    wrapper.reset_history()
    loss_scale = torch.tensor(1.0 / float(t), dtype=torch.float32, device=device)
    threshold_val = schedule['selection_threshold']
    threshold_t = torch.tensor(
        0.0 if threshold_val is None else float(threshold_val),
        dtype=torch.float32, device=device,
    )
    blend_t = torch.tensor(float(schedule['confidence_blend']), dtype=torch.float32, device=device)
    n_active = int(getattr(wrapper, 'num_active', 0))
    hist_enabled = bool(getattr(wrapper, 'history_enabled', False))
    loss_sum = torch.zeros(len(_LOSS_KEYS), dtype=torch.float32, device=device)
    res_meas = torch.zeros(2, dtype=torch.float32, device=device)
    lin_sum = torch.zeros((), dtype=torch.float32, device=device)
    top_sum = torch.zeros(len(_CHM_STAT_KEYS), dtype=torch.float32, device=device)
    gate_mean_sum = torch.zeros((), dtype=torch.float32, device=device)
    gate_std_sum = torch.zeros((), dtype=torch.float32, device=device)
    cascade_sum = torch.zeros((n_active, len(_CASCADE_STAT_KEYS)), dtype=torch.float32, device=device)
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
        lin_sum.add_(outs[3].detach())
        if hist_enabled and ti > 0:
            top_sum.add_(outs[4].detach())
            gate_mean_sum.add_(outs[5].detach())
            gate_std_sum.add_(outs[6].detach())
            if n_active > 0:
                cascade_sum.add_(outs[7].detach())
            history_frames += 1
    return {
        'loss_sum': loss_sum,
        'res_meas': res_meas,
        'lin_sum': lin_sum,
        'top_sum': top_sum,
        'gate_mean_sum': gate_mean_sum,
        'gate_std_sum': gate_std_sum,
        'cascade_sum': cascade_sum,
        'history_frames': history_frames,
    }


def _ensure_graph_grad_buffers(model) -> None:
    for p in model.parameters():
        if p.requires_grad and p.grad is None:
            p.grad = torch.zeros_like(p)


def _alpha_stats(model) -> tuple[list[float], float | None, float | None]:
    """Per-cascade alpha values plus their mean and std (None when CHM is off)."""
    if model.chms is None:
        return [], None, None
    alphas = [float(chm.alpha.detach().cpu()) for chm in model.chms]
    if not alphas:
        return alphas, None, None
    mean = sum(alphas) / len(alphas)
    std = math.sqrt(sum((a - mean) ** 2 for a in alphas) / len(alphas))
    return alphas, mean, std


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


def _avg_tensor_or_none(total, count: int):
    if total is None or count <= 0:
        return None
    return float((total.detach().float() / float(count)).item())


def _avg_float_or_none(total: float, count: int):
    if count <= 0:
        return None
    return float(total / float(count))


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
    log_every = int(trainer_cfg['log_every'])
    grad_diag_interval = int(trainer_cfg.get('grad_diag_interval', 0))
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
            print(f'[cuda-graph] enabled for shapes={accelerated_shapes} '
                  'batch=1 full-frame forward+backward capture', flush=True)
        else:
            print('[cuda-graph] skipped: no training shape meets the minimum spatial size', flush=True)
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
        epoch_lin_res_sum = 0.0
        epoch_gate_mean_sum = 0.0
        epoch_gate_std_sum = 0.0
        epoch_gate_frames = 0
        epoch_frames = 0
        grad_norm_sum = 0.0
        grad_norm_max = 0.0
        clip_ratio_sum = 0.0
        lr_last = float(optimizer.param_groups[0]['lr'])
        epoch_stat_sums = {key: 0.0 for key in _CHM_STAT_KEYS}
        epoch_stat_weight = 0
        epoch_thr_sum = 0.0
        epoch_thr_count = 0
        epoch_cascade_sums: dict[str, dict[str, float]] = {}
        epoch_cascade_weights: dict[str, int] = {}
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
            precomputed_stats = None
            x_t = loss_parts = loss = step_diag = None
            if wrapper is not None:
                _ensure_graph_grad_buffers(model)
                optimizer.zero_grad(set_to_none=False)
                info = _graph_forward_backward(
                    wrapper, y, mask.bool(), sens, target, t, schedule, device,
                )
                history_frames = int(info['history_frames'])
                n_active = int(getattr(wrapper, 'num_active', 0))
                has_hist = history_frames > 0
                transfer = [
                    info['loss_sum'] / float(t),
                    info['res_meas'],
                    info['lin_sum'].reshape(1),
                ]
                if has_hist:
                    transfer.append(info['top_sum'] / float(history_frames))
                    transfer.append((info['gate_mean_sum'] / float(history_frames)).reshape(1))
                    transfer.append((info['gate_std_sum'] / float(history_frames)).reshape(1))
                    if n_active > 0:
                        transfer.append((info['cascade_sum'] / float(history_frames)).reshape(-1))
                flat_vals = torch.cat(transfer).detach().to('cpu').tolist()
                pos = 0
                vol_losses = {k: float(flat_vals[pos + i]) for i, k in enumerate(_LOSS_KEYS)}
                pos += len(_LOSS_KEYS)
                res_energy_val = float(flat_vals[pos])
                meas_energy_val = float(flat_vals[pos + 1])
                pos += 2
                vol_lin_res_sum = float(flat_vals[pos])
                pos += 1
                if has_hist:
                    top_vals = [float(v) for v in flat_vals[pos:pos + len(_CHM_STAT_KEYS)]]
                    pos += len(_CHM_STAT_KEYS)
                    gate_mean_val = float(flat_vals[pos])
                    gate_std_val = float(flat_vals[pos + 1])
                    pos += 2
                    cascade_flat = flat_vals[pos:] if n_active > 0 else []
                else:
                    top_vals = None
                    gate_mean_val = None
                    gate_std_val = None
                    cascade_flat = []
                stat_averages = {
                    key: (top_vals[i] if top_vals is not None else None)
                    for i, key in enumerate(_CHM_STAT_KEYS)
                }
                thr_val = schedule['effective_similarity_threshold']
                vol_effective_threshold = None if thr_val is None else float(thr_val)
                cascade_averages: dict[str, dict] = {}
                vol_cascade_counts: dict[str, int] = {}
                if has_hist and n_active > 0:
                    active_idx = [int(k) for k, _ in wrapper.active_chms]
                    for row, k in enumerate(active_idx):
                        ck = str(k)
                        base = row * len(_CASCADE_STAT_KEYS)
                        entry = {
                            key: float(cascade_flat[base + col])
                            for col, key in enumerate(_CASCADE_STAT_KEYS)
                        }
                        entry['effective_similarity_threshold'] = vol_effective_threshold
                        cascade_averages[ck] = entry
                        vol_cascade_counts[ck] = history_frames
                precomputed_losses = {
                    'vol_losses': vol_losses,
                    'kspace_residual': res_energy_val / (meas_energy_val + 1e-12),
                    'residual_energy': res_energy_val,
                    'measured_energy': meas_energy_val,
                }
                precomputed_stats = (stat_averages, cascade_averages, vol_effective_threshold)
                vol_gate_mean_sum = 0.0 if gate_mean_val is None else gate_mean_val * history_frames
                vol_gate_std_sum = 0.0 if gate_std_val is None else gate_std_val * history_frames
                vol_gate_frames = history_frames
                vol_stat_sums = {key: None for key in _CHM_STAT_KEYS}
                vol_cascade_sums = {}
                vol_thr_sum = 0.0
                vol_thr_count = 0
                vol_chm_stage = schedule['stage']
                vol_grad_image = None
                vol_grad_dc = None
                epoch_frames += t
            else:
                optimizer.zero_grad(set_to_none=True)
                state = None
                vol_loss_sums = {k: device_zero.clone() for k in _LOSS_KEYS}
                vol_residual_energy = device_zero.clone()
                vol_measured_energy = device_zero.clone()
                vol_lin_res_sum = 0.0
                vol_gate_mean_sum = 0.0
                vol_gate_std_sum = 0.0
                vol_gate_frames = 0
                history_frames = 0
                vol_stat_sums: dict[str, torch.Tensor | None] = {key: None for key in _CHM_STAT_KEYS}
                vol_cascade_sums: dict[str, dict[str, torch.Tensor | None]] = {}
                vol_cascade_counts: dict[str, int] = {}
                vol_thr_sum = 0.0
                vol_thr_count = 0
                vol_chm_stage = None
                vol_grad_image = None
                vol_grad_dc = None
                vol_max_abs = 0.0
                warmup_progress = min(1.0, max(0.0, float(global_step) / float(max(total_updates, 1))))

                for ti in range(t):
                    if use_amp:
                        with torch.cuda.amp.autocast(enabled=True):
                            x_t, state, step_diag = model.step(
                                y[:, ti], mask[:, ti], sens[:, ti], state=state,
                                frame_id=ti, valid=True, sequence_id=0,
                                return_diagnostics=True, warmup_progress=warmup_progress,
                            )
                    else:
                        x_t, state, step_diag = model.step(
                            y[:, ti], mask[:, ti], sens[:, ti], state=state,
                            frame_id=ti, valid=True, sequence_id=0,
                            return_diagnostics=True, warmup_progress=warmup_progress,
                        )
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
                        grad_diag_interval > 0 and not use_amp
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
                    vol_lin_res_sum += float(step_diag['linear_system_relative_residual_mean'])
                    if step_diag['gate_mean'] is not None:
                        vol_gate_mean_sum += float(step_diag['gate_mean'])
                        vol_gate_std_sum += float(step_diag['gate_std'])
                        vol_gate_frames += 1

                    cascade_stats = step_diag.get('chm_cascade_stats') or {}
                    if cascade_stats:
                        history_frames += 1
                        for key in _CHM_STAT_KEYS:
                            val = step_diag.get(key)
                            if val is not None:
                                val_t = val.detach().to(torch.float32)
                                vol_stat_sums[key] = val_t if vol_stat_sums[key] is None else vol_stat_sums[key] + val_t
                        for ck, entry in cascade_stats.items():
                            ck_sums = vol_cascade_sums.setdefault(
                                ck, {key: None for key in _CASCADE_STAT_KEYS},
                            )
                            any_entry = False
                            for key in _CASCADE_STAT_KEYS:
                                val = entry.get(key)
                                if val is not None:
                                    val_t = val.detach().to(torch.float32)
                                    ck_sums[key] = val_t if ck_sums[key] is None else ck_sums[key] + val_t
                                    any_entry = True
                            if any_entry:
                                vol_cascade_counts[ck] = vol_cascade_counts.get(ck, 0) + 1
                    thr = step_diag.get('effective_similarity_threshold')
                    if thr is not None:
                        vol_thr_sum += float(thr)
                        vol_thr_count += 1
                    vol_chm_stage = step_diag.get('chm_stage', vol_chm_stage)
                    epoch_frames += 1

            lr_used = float(optimizer.param_groups[0]['lr'])
            lr_last = lr_used
            if use_amp and scaler is not None:
                scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip))
            if not math.isfinite(grad_norm):
                raise RuntimeError(f'Non-finite gradient norm at epoch {epoch + 1}, volume {volume_id}')
            clip_ratio = 1.0 if grad_norm <= grad_clip else grad_clip / max(grad_norm, 1e-12)
            if use_amp and scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            scheduler.step()
            global_step += 1

            grad_norm_sum += grad_norm
            grad_norm_max = max(grad_norm_max, grad_norm)
            clip_ratio_sum += clip_ratio

            if precomputed_losses is not None:
                vol_losses = precomputed_losses['vol_losses']
                for k in _LOSS_KEYS:
                    epoch_loss_sums[k] += vol_losses[k]
                vol_kspace_residual = precomputed_losses['kspace_residual']
                epoch_residual_energy += precomputed_losses['residual_energy']
                epoch_measured_energy += precomputed_losses['measured_energy']
                epoch_lin_res_sum += vol_lin_res_sum
                epoch_gate_mean_sum += vol_gate_mean_sum
                epoch_gate_std_sum += vol_gate_std_sum
                epoch_gate_frames += vol_gate_frames
            else:
                vol_losses = {
                    k: float((vol_loss_sums[k] / float(t)).item()) for k in _LOSS_KEYS
                }
                for k in _LOSS_KEYS:
                    epoch_loss_sums[k] += vol_losses[k]
                vol_kspace_residual = float(
                    (vol_residual_energy / (vol_measured_energy + 1e-12)).item()
                )
                epoch_residual_energy += float(vol_residual_energy.item())
                epoch_measured_energy += float(vol_measured_energy.item())
                epoch_lin_res_sum += vol_lin_res_sum
                epoch_gate_mean_sum += vol_gate_mean_sum
                epoch_gate_std_sum += vol_gate_std_sum
                epoch_gate_frames += vol_gate_frames

            if precomputed_stats is not None:
                stat_averages, cascade_averages, vol_effective_threshold = precomputed_stats
            else:
                stat_averages = {
                    key: _avg_tensor_or_none(vol_stat_sums[key], history_frames)
                    for key in _CHM_STAT_KEYS
                }
                cascade_averages = {}
                for ck in sorted(vol_cascade_sums, key=lambda s: int(s)):
                    count_ck = vol_cascade_counts.get(ck, 0)
                    entry = {
                        key: _avg_tensor_or_none(vol_cascade_sums[ck].get(key), count_ck)
                        for key in _CASCADE_STAT_KEYS
                    }
                    entry['effective_similarity_threshold'] = (
                        _avg_float_or_none(vol_thr_sum, vol_thr_count)
                    )
                    cascade_averages[ck] = entry
                vol_effective_threshold = _avg_float_or_none(vol_thr_sum, vol_thr_count)
            gate_alpha, alpha_mean, alpha_std = _alpha_stats(model)
            grad_image_val = None if vol_grad_image is None else float(vol_grad_image.detach().item())
            grad_dc_val = None if vol_grad_dc is None else float(vol_grad_dc.detach().item())
            if grad_image_val is not None:
                epoch_grad_image_sum += grad_image_val
                epoch_grad_dc_sum += grad_dc_val
                epoch_grad_diag_count += 1
            vol_record = {
                'type': 'volume',
                'epoch': epoch + 1,
                'volume_id': volume_id,
                'volume_index': vi,
                'frames': t,
                'history_frames': history_frames,
                'global_step': global_step,
                'lr': lr_used,
                'l1_loss': vol_losses['l1_loss'],
                'ssim_loss': vol_losses['ssim_loss'],
                'dc_loss': vol_losses['dc_loss'],
                'gradient_loss': vol_losses['gradient_loss'],
                'weighted_l1_loss': vol_losses['weighted_l1_loss'],
                'weighted_ssim_loss': vol_losses['weighted_ssim_loss'],
                'weighted_dc_loss': vol_losses['weighted_dc_loss'],
                'weighted_gradient_loss': vol_losses['weighted_gradient_loss'],
                'total_loss': vol_losses['total_loss'],
                'kspace_residual': vol_kspace_residual,
                'linear_system_relative_residual': vol_lin_res_sum / t,
                'grad_norm_before_clip': grad_norm,
                'grad_clip': grad_clip,
                'grad_clip_ratio': clip_ratio,
                'gate_alpha': gate_alpha,
                'alpha_mean': alpha_mean,
                'alpha_std': alpha_std,
                'gate_mean': (vol_gate_mean_sum / vol_gate_frames) if vol_gate_frames else None,
                'gate_std': (vol_gate_std_sum / vol_gate_frames) if vol_gate_frames else None,
                'effective_similarity_threshold': vol_effective_threshold,
                'chm_stage': vol_chm_stage,
                'warmup_progress': warmup_progress,
                'shared_grad_norm_image': grad_image_val,
                'shared_grad_norm_dc': grad_dc_val,
                **stat_averages,
                'chm_cascade_stats': cascade_averages,
            }
            with open(log_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(vol_record, ensure_ascii=False) + '\n')
            # Accumulate epoch-level CHM statistics weighted by history frames.
            if history_frames > 0:
                for key in _CHM_STAT_KEYS:
                    if stat_averages[key] is not None:
                        epoch_stat_sums[key] += stat_averages[key] * history_frames
                epoch_stat_weight += history_frames
            if vol_effective_threshold is not None:
                epoch_thr_sum += vol_effective_threshold * max(history_frames, 1)
                epoch_thr_count += max(history_frames, 1)
            for ck, entry in cascade_averages.items():
                count_ck = vol_cascade_counts.get(ck, 0)
                if count_ck <= 0:
                    continue
                sums_ck = epoch_cascade_sums.setdefault(ck, {key: 0.0 for key in _CASCADE_STAT_KEYS})
                for key in _CASCADE_STAT_KEYS:
                    val = entry[key]
                    if val is not None:
                        sums_ck[key] += val * count_ck
                epoch_cascade_weights[ck] = epoch_cascade_weights.get(ck, 0) + count_ck
            x_t = loss_parts = loss = step_diag = None

        train_metrics = {
            k: v / max(epoch_frames, 1) for k, v in epoch_loss_sums.items()
        }
        train_metrics['kspace_residual'] = epoch_residual_energy / (epoch_measured_energy + 1e-12)
        train_metrics['linear_system_relative_residual'] = epoch_lin_res_sum / max(epoch_frames, 1)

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

        gate_alpha, alpha_mean, alpha_std = _alpha_stats(model)
        epoch_stats = {
            key: (
                epoch_stat_sums[key] / epoch_stat_weight
                if epoch_stat_weight > 0 else None
            ) for key in _CHM_STAT_KEYS
        }
        epoch_cascade_stats = {}
        for ck in sorted(epoch_cascade_sums, key=lambda s: int(s)):
            weight_ck = epoch_cascade_weights.get(ck, 0)
            entry = {
                key: (
                    epoch_cascade_sums[ck][key] / weight_ck if weight_ck > 0 else None
                ) for key in _CASCADE_STAT_KEYS
            }
            entry['effective_similarity_threshold'] = _avg_float_or_none(epoch_thr_sum, epoch_thr_count)
            epoch_cascade_stats[ck] = entry
        epoch_record = {
            'type': 'epoch',
            'epoch': epoch + 1,
            'global_step': global_step,
            'lr': lr_last,
            'lr_next': float(optimizer.param_groups[0]['lr']),
            'train_l1_loss': train_metrics['l1_loss'],
            'train_ssim_loss': train_metrics['ssim_loss'],
            'train_dc_loss': train_metrics['dc_loss'],
            'train_gradient_loss': train_metrics['gradient_loss'],
            'train_weighted_l1_loss': train_metrics['weighted_l1_loss'],
            'train_weighted_ssim_loss': train_metrics['weighted_ssim_loss'],
            'train_weighted_dc_loss': train_metrics['weighted_dc_loss'],
            'train_weighted_gradient_loss': train_metrics['weighted_gradient_loss'],
            'weighted_l1_loss': train_metrics['weighted_l1_loss'],
            'weighted_ssim_loss': train_metrics['weighted_ssim_loss'],
            'weighted_dc_loss': train_metrics['weighted_dc_loss'],
            'weighted_gradient_loss': train_metrics['weighted_gradient_loss'],
            'gradient_loss': train_metrics['gradient_loss'],
            'train_total_loss': train_metrics['total_loss'],
            'train_kspace_residual': train_metrics['kspace_residual'],
            'train_linear_system_relative_residual': train_metrics['linear_system_relative_residual'],
            'train_frames': epoch_frames,
            'train_history_frames': epoch_stat_weight,
            'train_volumes': len(order),
            'train_grad_norm_mean': grad_norm_sum / max(len(order), 1),
            'train_grad_norm_max': grad_norm_max,
            'train_grad_clip_ratio_mean': clip_ratio_sum / max(len(order), 1),
            'gate_alpha': gate_alpha,
            'alpha_mean': alpha_mean,
            'alpha_std': alpha_std,
            'gate_mean': (epoch_gate_mean_sum / epoch_gate_frames) if epoch_gate_frames else None,
            'gate_std': (epoch_gate_std_sum / epoch_gate_frames) if epoch_gate_frames else None,
            'effective_similarity_threshold': _avg_float_or_none(epoch_thr_sum, epoch_thr_count),
            'shared_grad_norm_image': _avg_float_or_none(epoch_grad_image_sum, epoch_grad_diag_count),
            'shared_grad_norm_dc': _avg_float_or_none(epoch_grad_dc_sum, epoch_grad_diag_count),
            'chm_cascade_stats': epoch_cascade_stats,
            **epoch_stats,
            'avg_frame_inference_ms': val_metrics.get('avg_frame_inference_ms'),
            'scheduler': sched_info,
            'epoch_seconds': round(time.perf_counter() - t_epoch, 2),
            'best_psnr': best_psnr,
            'best_ssim': best_ssim,
            **{f'val_{k}': (None if v is None else float(v)) for k, v in val_metrics.items()},
        }
        # Console output: one concise line per epoch with only essential metrics.
        # Complete detailed records remain in metrics.jsonl.
        val_labels = (
            ('psnr', 'val_psnr'), ('ssim', 'val_ssim'), ('nrmse', 'val_nrmse'),
            ('hfen', 'val_hfen'), ('gradient_mae', 'val_grad_mae'),
            ('kspace_residual', 'val_kspace_res'),
        )
        val_parts = [
            f'{label}={float(val_metrics[key]):.5g}'
            for key, label in val_labels
            if key in val_metrics and val_metrics[key] is not None
        ]
        epoch_log = (
            f'[epoch {epoch + 1}/{epochs}] step={global_step} lr={lr_last:.3e} '
            f'train_l1={train_metrics["l1_loss"]:.5f} '
            f'train_ssim={train_metrics["ssim_loss"]:.5f} '
            f'train_dc={train_metrics["dc_loss"]:.5e} '
            f'train_grad={train_metrics["gradient_loss"]:.5f} '
            f'train_total={train_metrics["total_loss"]:.5f}'
        )
        if val_parts:
            epoch_log += ' ' + ' '.join(val_parts)
        if epoch_stats['zero_match_ratio'] is not None:
            epoch_log += f" zero_match={epoch_stats['zero_match_ratio']:.4f}"
        if epoch_record['effective_similarity_threshold'] is not None:
            epoch_log += f" thr={epoch_record['effective_similarity_threshold']:.4f}"
        epoch_log += f' best_psnr={best_psnr:.5g} best_ssim={best_ssim:.5g}' if (
            best_psnr is not None and best_ssim is not None
        ) else ''
        print(epoch_log, flush=True)
        with open(log_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(epoch_record, ensure_ascii=False) + '\n')

        _save_checkpoint(
            ckpt_dir / 'last.pt', model, optimizer, scheduler, epoch + 1, global_step,
            cfg, best_psnr, best_ssim, epoch_record,
        )
        if new_best_psnr:
            _save_checkpoint(
                ckpt_dir / 'best_psnr.pt', model, optimizer, scheduler, epoch + 1, global_step,
                cfg, best_psnr, best_ssim, epoch_record,
            )
            print(f'[checkpoint] new best val_psnr={best_psnr:.5f} at epoch {epoch + 1}', flush=True)
        if new_best_ssim:
            _save_checkpoint(
                ckpt_dir / 'best_ssim.pt', model, optimizer, scheduler, epoch + 1, global_step,
                cfg, best_psnr, best_ssim, epoch_record,
            )
            print(f'[checkpoint] new best val_ssim={best_ssim:.5f} at epoch {epoch + 1}', flush=True)

    print(f'[done] checkpoints saved to {ckpt_dir}', flush=True)
    return 0
