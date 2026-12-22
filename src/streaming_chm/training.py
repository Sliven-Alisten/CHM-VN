"""Model training and validation loop."""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import torch
import yaml

from .config import build_model, resolve_path, resolve_split, select_device, set_seed
from .history import StreamingState
from .losses import kspace_residual_terms, magnitude_l1_loss, per_frame_magnitude_l1
from .metrics import summarize_metrics
from .model import StreamingCHM
from .prepare import prepare_volume


def _validate(model: StreamingCHM, paths: list[Path], cfg: dict, device: torch.device) -> dict[str, float]:
    model.eval()
    sums: dict[str, float] = {}
    total_frames = 0
    with torch.no_grad():
        for vi, path in enumerate(paths):
            _, y, mask, sens, target = prepare_volume(path, cfg, device, epoch=None)
            t = y.shape[1]
            x_pred = model.forward_sequence(y, mask, sens, sequence_id=vi)
            metrics = summarize_metrics(x_pred, target)
            ratio, _, _ = kspace_residual_terms(x_pred, y, mask, sens, fft_norm=model.fft_norm)
            norm_l1 = float(magnitude_l1_loss(x_pred, target, normalize=True).item())
            for k, v in metrics.items():
                sums[k] = sums.get(k, 0.0) + float(v) * t
            sums['kspace_residual'] = sums.get('kspace_residual', 0.0) + float(ratio) * t
            sums['mag_l1_norm'] = sums.get('mag_l1_norm', 0.0) + norm_l1 * t
            total_frames += t
    return {k: v / max(total_frames, 1) for k, v in sums.items()}


def run_train(cfg: dict) -> int:
    trainer_cfg = cfg['trainer']
    seed = int(trainer_cfg.get('seed', 42))
    set_seed(seed)
    device = select_device(trainer_cfg.get('device', 'cuda'))
    out_dir = resolve_path(trainer_cfg.get('output_dir', 'runs/streaming_chm'))
    ckpt_dir = out_dir / 'checkpoints'
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / 'metrics.jsonl'
    with open(out_dir / 'config.yaml', 'w', encoding='utf-8') as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)

    splits = resolve_split(cfg)
    print(f'[split] manifest counts: train={len(splits["train"])} val={len(splits["val"])} '
          f'test={len(splits["test"])}', flush=True)
    train_paths = splits['train']
    val_paths = splits['val']
    if not train_paths:
        raise RuntimeError('No training volumes found')
    if cfg['data'].get('max_train_volumes') is not None:
        train_paths = train_paths[:int(cfg['data']['max_train_volumes'])]
    if cfg['data'].get('max_val_volumes') is not None:
        val_paths = val_paths[:int(cfg['data']['max_val_volumes'])]
    print(f'[split] using train={len(train_paths)} val={len(val_paths)}', flush=True)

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
            volume_id, y, mask, sens, target = prepare_volume(path, cfg, device, epoch=epoch)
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
