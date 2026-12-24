"""Training and validation loop for the streamlined CHM-VN model."""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from .config import (
    CHECKPOINT_FORMAT, build_model, load_checkpoint, resolve_path, resolve_split,
    select_device, set_seed, validate_config,
)
from .evaluation import summarize_timing
from .losses import magnitude_l1_loss, streaming_chm_loss
from .metrics import summarize_metrics
from .prepare import prepare_volume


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


def _validate(model, paths: list[Path], cfg: dict, device: torch.device) -> dict:
    """Validation with equal valid-frame averaging and per-frame inference timing.

    Losses/metrics match training definitions. Timing measures full `model.step`
    (eval + no_grad, fresh FIFO per sequence, pre-sliced inputs on device, excluding
    H5 I/O, mask/sens preparation, metrics and loss computation) and includes each
    sequence's first frame in `avg_frame_inference_ms`.
    """
    trainer_cfg = cfg['trainer']
    l1_weight = float(trainer_cfg['l1_weight'])
    ssim_weight = float(trainer_cfg['ssim_weight'])
    lambda_dc = float(trainer_cfg['lambda_dc'])
    model.eval()
    sums: dict[str, float] = {}
    residual_energy = 0.0
    measured_energy = 0.0
    total_frames = 0
    per_sequence_ms: list[list[float]] = []
    use_cuda_events = device.type == 'cuda'
    with torch.no_grad():
        for vi, path in enumerate(paths):
            _, y, mask, sens, target = prepare_volume(path, cfg, device, epoch=None)
            t = int(y.shape[1])
            if t < 1:
                continue
            frame_inputs = [
                (y[:, ti].contiguous(), mask[:, ti].contiguous(), sens[:, ti].contiguous())
                for ti in range(t)
            ]
            state = None
            frames = []
            times_ms: list[float] = []
            for ti, (yf, mf, sf) in enumerate(frame_inputs):
                if use_cuda_events:
                    start_ev = torch.cuda.Event(enable_timing=True)
                    end_ev = torch.cuda.Event(enable_timing=True)
                    start_ev.record()
                    x_t, state = model.step(
                        yf, mf, sf, state=state, frame_id=ti, valid=True, sequence_id=vi,
                    )
                    end_ev.record()
                    torch.cuda.synchronize(device)
                    ms = float(start_ev.elapsed_time(end_ev))
                else:
                    t0 = time.perf_counter()
                    x_t, state = model.step(
                        yf, mf, sf, state=state, frame_id=ti, valid=True, sequence_id=vi,
                    )
                    ms = (time.perf_counter() - t0) * 1000.0
                times_ms.append(ms)
                frames.append(x_t)
            x_pred = torch.stack(frames, dim=1)
            per_sequence_ms.append(times_ms)
            metrics = summarize_metrics(x_pred, target)
            loss_parts = streaming_chm_loss(
                x_pred, target, y, mask, sens,
                valid_mask=None,
                l1_weight=l1_weight,
                ssim_weight=ssim_weight,
                lambda_dc=lambda_dc,
                fft_norm=model.fft_norm,
            )
            norm_l1 = float(magnitude_l1_loss(x_pred, target).item())
            for k, v in metrics.items():
                sums[k] = sums.get(k, 0.0) + float(v) * t
            sums['mag_l1_norm'] = sums.get('mag_l1_norm', 0.0) + norm_l1 * t
            for k in ('l1_loss', 'ssim_loss', 'dc_loss', 'total_loss'):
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
          f'use_chm={model.use_chm} history_length={model.history_length}', flush=True)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(trainer_cfg['lr']),
        weight_decay=float(trainer_cfg['weight_decay']),
    )
    scheduler, sched_info = build_scheduler(optimizer, total_updates, trainer_cfg)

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
    grad_clip = float(trainer_cfg['grad_clip'])
    log_every = int(trainer_cfg['log_every'])

    for epoch in range(start_epoch, epochs):
        model.train()
        order = list(train_paths)
        random.Random(seed + epoch).shuffle(order)
        t_epoch = time.perf_counter()
        epoch_loss_sums = {'l1_loss': 0.0, 'ssim_loss': 0.0, 'dc_loss': 0.0, 'total_loss': 0.0}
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

        for vi, path in enumerate(order):
            volume_id, y, mask, sens, target = prepare_volume(path, cfg, device, epoch=epoch)
            t = int(y.shape[1])
            if t < 1:
                raise RuntimeError(f'Volume {path} has no frames')
            optimizer.zero_grad(set_to_none=True)
            state = None
            vol_loss_sums = {'l1_loss': 0.0, 'ssim_loss': 0.0, 'dc_loss': 0.0, 'total_loss': 0.0}
            vol_residual_energy = 0.0
            vol_measured_energy = 0.0
            vol_lin_res_sum = 0.0
            vol_gate_mean_sum = 0.0
            vol_gate_std_sum = 0.0
            vol_gate_frames = 0
            for ti in range(t):
                x_t, state, step_diag = model.step(
                    y[:, ti], mask[:, ti], sens[:, ti], state=state,
                    frame_id=ti, valid=True, sequence_id=0,
                    return_diagnostics=True,
                )
                loss_parts = streaming_chm_loss(
                    x_t, target[:, ti], y[:, ti], mask[:, ti], sens[:, ti],
                    valid_mask=None,
                    l1_weight=l1_weight,
                    ssim_weight=ssim_weight,
                    lambda_dc=lambda_dc,
                    fft_norm=model.fft_norm,
                )
                loss = loss_parts['total_loss']
                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f'Non-finite total loss at epoch {epoch + 1}, volume {volume_id}, frame {ti}'
                    )
                # Average gradient over all valid frames of the volume.
                (loss / float(t)).backward()
                for k in vol_loss_sums:
                    vol_loss_sums[k] += float(loss_parts[k].detach().item())
                vol_residual_energy += float(loss_parts['residual_energy'].item())
                vol_measured_energy += float(loss_parts['measured_energy'].item())
                vol_lin_res_sum += float(step_diag['linear_system_relative_residual_mean'])
                if step_diag['gate_mean'] is not None:
                    vol_gate_mean_sum += float(step_diag['gate_mean'])
                    vol_gate_std_sum += float(step_diag['gate_std'])
                    vol_gate_frames += 1
                epoch_frames += 1

            lr_used = float(optimizer.param_groups[0]['lr'])
            lr_last = lr_used
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip))
            if not math.isfinite(grad_norm):
                raise RuntimeError(f'Non-finite gradient norm at epoch {epoch + 1}, volume {volume_id}')
            clip_ratio = 1.0 if grad_norm <= grad_clip else grad_clip / max(grad_norm, 1e-12)
            optimizer.step()
            scheduler.step()
            global_step += 1

            grad_norm_sum += grad_norm
            grad_norm_max = max(grad_norm_max, grad_norm)
            clip_ratio_sum += clip_ratio
            for k in epoch_loss_sums:
                epoch_loss_sums[k] += vol_loss_sums[k]
            epoch_residual_energy += vol_residual_energy
            epoch_measured_energy += vol_measured_energy
            epoch_lin_res_sum += vol_lin_res_sum
            epoch_gate_mean_sum += vol_gate_mean_sum
            epoch_gate_std_sum += vol_gate_std_sum
            epoch_gate_frames += vol_gate_frames
            gate_alpha, alpha_mean, alpha_std = _alpha_stats(model)
            vol_record = {
                'type': 'volume',
                'epoch': epoch + 1,
                'volume_id': volume_id,
                'volume_index': vi,
                'frames': t,
                'global_step': global_step,
                'lr': lr_used,
                'l1_loss': vol_loss_sums['l1_loss'] / t,
                'ssim_loss': vol_loss_sums['ssim_loss'] / t,
                'dc_loss': vol_loss_sums['dc_loss'] / t,
                'total_loss': vol_loss_sums['total_loss'] / t,
                'kspace_residual': vol_residual_energy / (vol_measured_energy + 1e-12),
                'linear_system_relative_residual': vol_lin_res_sum / t,
                'grad_norm_before_clip': grad_norm,
                'grad_clip': grad_clip,
                'grad_clip_ratio': clip_ratio,
                'gate_alpha': gate_alpha,
                'alpha_mean': alpha_mean,
                'alpha_std': alpha_std,
                'gate_mean': (vol_gate_mean_sum / vol_gate_frames) if vol_gate_frames else None,
                'gate_std': (vol_gate_std_sum / vol_gate_frames) if vol_gate_frames else None,
            }
            with open(log_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(vol_record, ensure_ascii=False) + '\n')
            if (vi + 1) % log_every == 0:
                gate_str = (
                    f" gate_mean={vol_record['gate_mean']:.4f} gate_std={vol_record['gate_std']:.4f}"
                    if vol_record['gate_mean'] is not None else ''
                )
                print(
                    f'[train] epoch={epoch + 1}/{epochs} vol={volume_id} frames={t} '
                    f'step={global_step} lr={lr_used:.3e} '
                    f'l1={vol_record["l1_loss"]:.5f} ssim={vol_record["ssim_loss"]:.5f} '
                    f'dc={vol_record["dc_loss"]:.5e} total={vol_record["total_loss"]:.5f} '
                    f'kspace_res={vol_record["kspace_residual"]:.4e} '
                    f'lin_res={vol_record["linear_system_relative_residual"]:.3e} '
                    f'grad_norm={grad_norm:.4f} clip_ratio={clip_ratio:.4f}{gate_str}',
                    flush=True,
                )

        train_metrics = {
            k: v / max(epoch_frames, 1) for k, v in epoch_loss_sums.items()
        }
        train_metrics['kspace_residual'] = epoch_residual_energy / (epoch_measured_energy + 1e-12)
        train_metrics['linear_system_relative_residual'] = epoch_lin_res_sum / max(epoch_frames, 1)

        val_metrics = _validate(model, val_paths, cfg, device) if val_paths else {}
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
        epoch_record = {
            'type': 'epoch',
            'epoch': epoch + 1,
            'global_step': global_step,
            'lr': lr_last,
            'lr_next': float(optimizer.param_groups[0]['lr']),
            'train_l1_loss': train_metrics['l1_loss'],
            'train_ssim_loss': train_metrics['ssim_loss'],
            'train_dc_loss': train_metrics['dc_loss'],
            'train_total_loss': train_metrics['total_loss'],
            'train_kspace_residual': train_metrics['kspace_residual'],
            'train_linear_system_relative_residual': train_metrics['linear_system_relative_residual'],
            'train_frames': epoch_frames,
            'train_volumes': len(order),
            'train_grad_norm_mean': grad_norm_sum / max(len(order), 1),
            'train_grad_norm_max': grad_norm_max,
            'train_grad_clip_ratio_mean': clip_ratio_sum / max(len(order), 1),
            'gate_alpha': gate_alpha,
            'alpha_mean': alpha_mean,
            'alpha_std': alpha_std,
            'gate_mean': (epoch_gate_mean_sum / epoch_gate_frames) if epoch_gate_frames else None,
            'gate_std': (epoch_gate_std_sum / epoch_gate_frames) if epoch_gate_frames else None,
            'avg_frame_inference_ms': val_metrics.get('avg_frame_inference_ms'),
            'scheduler': sched_info,
            'epoch_seconds': round(time.perf_counter() - t_epoch, 2),
            'best_psnr': best_psnr,
            'best_ssim': best_ssim,
            **{f'val_{k}': (None if v is None else float(v)) for k, v in val_metrics.items()},
        }
        print('[epoch]', json.dumps(epoch_record, ensure_ascii=False), flush=True)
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
