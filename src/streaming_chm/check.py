"""Data and single-frame model sanity check."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from .config import build_model, resolve_data_root, resolve_path, select_device
from .data import data_check, discover_h5_files
from .prepare import prepare_volume


def run_check(cfg: dict, file: str | None = None) -> int:
    """Print data consistency checks and run one frame through the model."""
    files = [resolve_path(file)] if file else discover_h5_files(resolve_data_root(cfg))
    path: Path = files[0]
    info = data_check(path)
    print('[data_check]', json.dumps(info, indent=2, ensure_ascii=False), flush=True)

    device = select_device(cfg['trainer'].get('device', 'cuda'))
    model = build_model(cfg).to(device)
    model.eval()
    param_count = sum(p.numel() for p in model.parameters())
    lambdas = [float(v.detach().cpu()) for v in model.dc_weights()]
    volume_id, y, mask, sens, target = prepare_volume(path, cfg, device, epoch=None)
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
