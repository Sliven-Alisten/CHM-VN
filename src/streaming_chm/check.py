"""Data, physics and single-frame model sanity check.

Reports are strictly diagnostics: full-sampling references (Full RSS / Full
SENSE) and learning-free baselines are computed offline and never passed into
the model input path.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from .config import build_model, resolve_data_root, resolve_path, select_device
from .data import (
    acs_coverage, cg_diagnostic, data_check, discover_h5_files, fft_roundtrip_error,
    full_sampling_diagnostics, load_volume, no_learning_cg_reconstruct,
    sense_adjoint_relative_error, sensitivity_normalization_stats, zero_filled_reconstruction,
)
from .losses import kspace_residual_terms, magnitude_l1_loss
from .metrics import summarize_metrics
from .prepare import prepare_tensors


def _complex_probe(shape, device, seed: int = 0) -> torch.Tensor:
    g = torch.Generator(device=device).manual_seed(seed)
    re = torch.randn(shape, generator=g, device=device)
    im = torch.randn(shape, generator=g, device=device)
    return torch.complex(re, im).to(torch.complex64)


def _baseline_report(pred_complex: torch.Tensor, y, mask, sens, target, fft_norm: str) -> dict:
    pred = pred_complex.unsqueeze(0) if pred_complex.ndim == 3 else pred_complex
    yb = y.unsqueeze(0) if y.ndim == 4 else y
    mb = mask.unsqueeze(0) if mask.ndim == 4 else mask
    sb = sens.unsqueeze(0) if sens.ndim == 4 else sens
    tb = target.unsqueeze(0) if target.ndim == 3 else target
    metrics = summarize_metrics(pred, tb)
    ratio, _, _ = kspace_residual_terms(pred, yb, mb, sb, fft_norm=fft_norm)
    norm_l1 = float(magnitude_l1_loss(pred, tb).item())
    return {
        **metrics,
        'mag_l1_norm': norm_l1,
        'kspace_residual': float(ratio.item()),
    }


def run_check(cfg: dict, file: str | None = None) -> int:
    """Print data/physics diagnostics and run one frame through the model."""
    files = [resolve_path(file)] if file else discover_h5_files(resolve_data_root(cfg))
    path: Path = files[0]
    device = select_device(cfg['trainer'].get('device', 'cuda'))
    fft_norm = cfg['model']['fft_norm']

    info = data_check(path)
    print('[data_check]', json.dumps(info, indent=2, ensure_ascii=False), flush=True)

    sample = load_volume(path, max_frames=cfg['data'].get('max_frames'))
    # verbose=True makes estimate_sens_from_kspace print per-frame central ACS coverage directly.
    y, mask, sens, target = prepare_tensors(sample, cfg, device, epoch=None, verbose=True)
    y_t, mask_t, sens_t, target_t = y[0], mask[0], sens[0], target[0]
    if device.type == 'cuda':
        torch.cuda.synchronize(device)

    model = build_model(cfg).to(device)
    model.eval()
    param_count = sum(p.numel() for p in model.parameters())
    gates = [float(chm.alpha.detach().cpu()) for chm in model.chms] if model.chms is not None else []

    with torch.inference_mode():
        # Warm-up is not needed for correctness here; time one full frame step.
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        x, state = model.step(
            y[:, 0], mask[:, 0], sens[:, 0], state=None, frame_id=0, valid=True, sequence_id=0,
        )
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        frame_output = x.detach()
        state_len = len(state)

    # --- Offline physics / baseline diagnostics (isolated from model inputs) ---
    calib_lines = cfg['data'].get('calib_lines', 16)
    sampling_mode = cfg['data'].get('sampling_mode', 'gro_acs')
    acs_lines = int(cfg['data'].get('acs_lines', 16))
    acs = acs_coverage(
        mask, calib_lines=calib_lines, sampling_mode=sampling_mode,
        acs_lines=acs_lines, acceleration=int(cfg['data'].get('acceleration', 8)),
    )
    sens_stats = sensitivity_normalization_stats(sens)

    m_cpu = mask.detach().float().cpu()
    m_frames = m_cpu.reshape(-1, m_cpu.shape[-3], m_cpu.shape[-2], m_cpu.shape[-1])  # [T, C_mask, H, W]
    sampled_cols = (m_frames[:, 0].amax(dim=1) > 0)  # [T, W]
    lines_per_frame = sampled_cols.sum(dim=-1)
    width_cols = int(m_cpu.shape[-1])
    total_pe_lines = int(width_cols * lines_per_frame.numel())
    sampled_pe_lines = int(lines_per_frame.sum().item())
    actual_r_total = (total_pe_lines / sampled_pe_lines) if sampled_pe_lines > 0 else None
    nominal_r = int(cfg['data'].get('acceleration', 8))
    mask_check = {
        'shape': list(mask.shape),
        'dtype': str(mask.dtype),
        'min': float(m_cpu.min()),
        'max': float(m_cpu.max()),
        'all_binary_0_or_1': bool(((m_cpu == 0.0) | (m_cpu == 1.0)).all()),
        'count_negative': int((m_cpu < 0).sum()),
        'count_gt_one': int((m_cpu > 1).sum()),
        'all_finite': bool(torch.isfinite(m_cpu).all()),
        'nominal_acceleration': nominal_r,
        'sampling_mode': sampling_mode,
        'nominal_lines_per_frame': int(round(width_cols / nominal_r)),
        'sampled_lines_per_frame': [int(v) for v in lines_per_frame],
        'total_lines': total_pe_lines,
        'sampled_lines': sampled_pe_lines,
        'actual_acceleration_total_over_sampled': actual_r_total,
        'actual_acceleration_mean': float((width_cols / lines_per_frame.clamp_min(1)).mean()),
    }
    print(
        f"[mask_check] mode={sampling_mode} shape={mask_check['shape']} min={mask_check['min']} max={mask_check['max']} "
        f"all_binary={mask_check['all_binary_0_or_1']} neg={mask_check['count_negative']} "
        f"gt1={mask_check['count_gt_one']} sampled_lines/frame={mask_check['sampled_lines_per_frame']} "
        f"nominal_R={nominal_r} actual_R(total/sampled)={actual_r_total} "
        f"(total_lines={total_pe_lines}, sampled_lines={sampled_pe_lines})",
        flush=True,
    )
    print(
        f"[acs_coverage][check] mode={sampling_mode} acs_lines={acs_lines} "
        f"acs_window={acs['acs_window']} acs_coverage={acs['acs_coverage_per_frame']} "
        f"calib_lines={calib_lines} calib_window={acs['calib_window']} "
        f"coverage_per_frame={[round(v, 4) for v in acs['coverage_per_frame']]} "
        f"mean={acs['coverage_mean']:.4f} min={acs['coverage_min']:.4f} max={acs['coverage_max']:.4f} "
        f"complete_frames={acs['complete_frames']}/{acs['total_frames']} acs_complete={acs['acs_complete']} "
        f"(incomplete ACS reported only; no lines added)",
        flush=True,
    )

    height, width = sample.kspace.shape[-2:]
    probe = _complex_probe((1, 2, height, width), device, seed=0)
    fft_err = fft_roundtrip_error(probe, fft_norm=fft_norm)
    x_probe = _complex_probe((y_t.shape[0], height, width), device, seed=1)
    y_probe = _complex_probe(tuple(y_t.shape), device, seed=2)
    adj_err = sense_adjoint_relative_error(
        x_probe, y_probe, sens_t.to(device), mask_t.to(device), fft_norm=fft_norm,
    )

    with torch.inference_mode():
        cg_diag = cg_diagnostic(
            y_t, mask_t, sens_t,
            cg_iterations=cfg['model']['cg_iterations'],
            cg_lambda=model.cg_lambda,
            fft_norm=fft_norm,
        )
        full_diag = full_sampling_diagnostics(sample, sens=sens_t, fft_norm=fft_norm)
        zf = zero_filled_reconstruction(y_t, mask_t, sens_t, fft_norm=fft_norm)
        zf_report = _baseline_report(zf, y_t, mask_t, sens_t, target_t, fft_norm)
        nlc, nlc_info = no_learning_cg_reconstruct(
            y_t, mask_t, sens_t,
            num_cascades=cfg['model']['num_cascades'],
            cg_iterations=cfg['model']['cg_iterations'],
            cg_lambda=model.cg_lambda,
            fft_norm=fft_norm,
        )
        nlc_report = _baseline_report(nlc, y_t, mask_t, sens_t, target_t, fft_norm)
        nlc_report['cg'] = nlc_info

    full_rss_err = full_diag['full_rss_vs_gt']['rel_l2']
    print(
        f"[physics_check] fft_norm={fft_norm} fft_roundtrip_rel_err={fft_err:.3e} "
        f"sense_adjoint_rel_err={adj_err:.3e} (pass <1e-5: {adj_err < 1e-5}) "
        f"sens_rss(mean/min/max)={sens_stats['rss_mean']:.6f}/{sens_stats['rss_min']:.6f}/"
        f"{sens_stats['rss_max']:.6f} full_rss_vs_gt_rel_l2={full_rss_err:.3e}",
        flush=True,
    )
    print(
        f"[baselines_summary] zero_filled: PSNR={zf_report['psnr']:.4f} dB, SSIM={zf_report['ssim']:.4f}, "
        f"kspace_residual={zf_report['kspace_residual']:.6f} | "
        f"no_learning_cg: PSNR={nlc_report['psnr']:.4f} dB, SSIM={nlc_report['ssim']:.4f}, "
        f"kspace_residual={nlc_report['kspace_residual']:.6f}, "
        f"linear_sys_rel_res={nlc_info['linear_system_relative_residual_mean']:.3e}",
        flush=True,
    )

    diagnostics = {
        'device': str(device),
        'fft_norm': fft_norm,
        'fft_roundtrip_rel_err': fft_err,
        'sense_adjoint_rel_err': adj_err,
        'sense_adjoint_rel_err_lt_1e_5': bool(adj_err < 1e-5),
        'mask_value_check': mask_check,
        'acs_coverage': acs,
        'sensitivity_normalization': sens_stats,
        'cg_fixed_lambda': cg_diag,
        'zero_filled': zf_report,
        'no_learning_cg': nlc_report,
        'full_sampling_offline_diagnostics': full_diag,
        'diagnostic_isolation': {
            'full_rss_full_sense_isolated_from_model_input': True,
            'note': 'Full k-space is only used offline in this check; model.step receives masked measured data '
                    'and sensitivities estimated from current measured ACS lines only.',
        },
        'patient_isolation': {
            'patient_ids_available': False,
            'method': 'volume-level 8:1:1 split manifest',
            'limitation': 'These example filenames provide no verified patient identifiers; splits are disjoint '
                          'at volume level but cannot guarantee patient-level isolation.',
        },
    }
    print('[diagnostics]', json.dumps(diagnostics, indent=2, ensure_ascii=False), flush=True)

    check = {
        'device': str(device),
        'param_count': int(param_count),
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
        'volume_id': sample.volume_id,
        'y_shape': list(y.shape),
        'mask_shape': list(mask.shape),
        'sens_shape': list(sens.shape),
        'frame_output_shape': list(frame_output.shape),
        'frame_output_finite': bool(torch.isfinite(frame_output).all().item()),
        'history_len_after_frame0': int(state_len),
        'frame0_ms': round(dt * 1000.0, 2),
        'sampling_type': cfg['data'].get('sampling_mode', 'gro_acs'),
        'dtype_precision': 'float32/complex64',
    }
    print('[model_check]', json.dumps(check, indent=2, ensure_ascii=False), flush=True)
    return 0
