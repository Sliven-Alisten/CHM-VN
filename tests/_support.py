"""Shared imports and fixtures for the CHM-VN test suite."""

from __future__ import annotations

import io
import json
import math
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import h5py
import numpy as np
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from streaming_chm.cg import CG_DTYPE, complex_cg, relative_residual
from streaming_chm.chm import (
    CausalHistoryModel, LocalStateAlign, TemporalRouter, _local_candidate_index, _masked_softmax,
    _pad_and_patch, _select_candidates,
)
from streaming_chm.config import (
    CHECKPOINT_FORMAT, DATA_DEFAULTS, MODEL_DEFAULTS, TRAINER_DEFAULTS,
    build_model, load_checkpoint, load_config, parse_override_value, resolve_split, validate_config,
)
from streaming_chm.data import (
    acs_coverage, cg_diagnostic, data_check, estimate_sens_from_kspace, full_sampling_diagnostics,
    generate_gro_mask, load_split_manifest, load_volume, mask_seed_for_volume, no_learning_cg_reconstruct,
    prepare_dataset, prepare_observed_data, sensitivity_normalization_stats, split_filenames_exact,
    split_volume_files, zero_filled_reconstruction,
)
from streaming_chm.evaluation import run_evaluate, summarize_timing
from streaming_chm.fft_sense import acs_sampling_coverage, fft2c, ifft2c, sense_adjoint, sense_forward
from streaming_chm.gro import GRO, GROParam, GROMaskFunc, generate_gro_acs_mask
from streaming_chm.history import FrameHistory, StreamingState
from streaming_chm.losses import (
    gradient_l1_loss, kspace_residual_terms, magnitude_l1_loss, per_frame_dc_loss,
    per_frame_dc_terms, per_frame_gradient_l1, per_frame_magnitude_l1, per_frame_ssim,
    ssim_loss, streaming_chm_loss,
)
from streaming_chm.metrics import (
    HFEN_FILTER_SPEC, gradient_mae_index, hfen_index, per_frame_metrics, ssim_index,
    summarize_metrics,
)
from streaming_chm.model import CG_LAMBDA, StreamingCHM
from streaming_chm.prepare import prepare_tensors, prepare_volume
from streaming_chm.training import (
    _save_checkpoint, _validate, build_scheduler, run_train, warmup_cosine_factor,
)
from streaming_chm.unet import (
    BOTTLENECK_CHANNELS, DoubleConvResBlock, ResidualConvBlock, UNetDecoder, UNetEncoder,
)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CONFIG_FILE = ROOT / 'configs' / 'streaming_chm.yaml'
_REAL_NAME = 'unknown_workId_LabMRI_T1SE_074922_00.h5'
_REAL_CANDIDATES = [ROOT.parent / 'data' / _REAL_NAME, ROOT / 'data' / _REAL_NAME]
DATA_FILE = next((p for p in _REAL_CANDIDATES if p.is_file()), _REAL_CANDIDATES[0])


def _rand_complex(shape, seed: int = 0, device: torch.device = DEVICE) -> torch.Tensor:
    g = torch.Generator(device='cpu').manual_seed(seed)
    re = torch.randn(shape, generator=g)
    im = torch.randn(shape, generator=g)
    return torch.complex(re, im).to(device=device, dtype=torch.complex64)


def _write_consistent_h5(path: Path, seed: int = 0, t: int = 3, c: int = 2, h: int = 32, w: int = 32) -> None:
    g = torch.Generator().manual_seed(seed)
    coil = torch.complex(torch.randn((t, c, h, w), generator=g), torch.randn((t, c, h, w), generator=g))
    kspace = fft2c(coil)  # [T,C,H,W]
    rss = torch.sqrt(coil.abs().square().sum(dim=1))  # [T,H,W]
    sos = torch.complex(rss, torch.zeros_like(rss))[:, :, :, None]
    kd = kspace.permute(0, 2, 3, 1).unsqueeze(0).numpy().astype('complex64')  # [1,T,H,W,C]
    ic = coil.permute(0, 2, 3, 1).unsqueeze(0).numpy().astype('complex64')
    with h5py.File(path, 'w') as f:
        f.create_dataset('kData', data=kd)
        f.create_dataset('image_coil', data=ic)
        f.create_dataset('image_sos', data=sos.numpy().astype('complex64'))


def _make_sequence(t=4, c=2, h=32, w=32, seed=0):
    kspace = _rand_complex((1, t, c, h, w), seed=seed)
    mask = torch.ones((1, t, 1, h, w), device=DEVICE)
    mask[..., ::2] = 0.0
    y = kspace * mask
    sens = torch.ones((1, t, c, h, w), dtype=torch.complex64, device=DEVICE) / math.sqrt(c)
    return y, mask, sens


def _small_config(tmp: Path | None = None, **overrides):
    sets = [
        'model.num_cascades=2', 'model.cg_iterations=2', 'model.history_length=2',
        'trainer.device=' + str(DEVICE),
    ]
    if tmp is not None:
        sets.append('trainer.output_dir=' + str(tmp / 'run'))
    for k, v in overrides.items():
        sets.append(f'{k}={v}')
    return load_config(CONFIG_FILE, sets)


def _small_model(**overrides):
    """Legacy magnitude + [16,24,32,48] fixed-Top3 model for regression tests."""
    kwargs = dict(
        num_cascades=2, cg_iterations=2, history_length=2, use_chm=True,
        image_representation='magnitude', input_channels=1, output_channels=1,
        encoder_channels=[16, 24, 32, 48], num_pool_layers=3,
        patch_size=3, search_window=5, topk=3, similarity_type='scaled_dot_product',
        selection_mode='fixed_topk', temperature=1.0, use_match_confidence=False,
        gate_alpha_init=0.01, threshold_warmup_enabled=False,
        fft_norm='ortho', use_local_align=True, use_temporal_router=True, use_gate=True,
        patch_chunk_size=None,
    )
    kwargs.update(overrides)
    return StreamingCHM(**kwargs).to(DEVICE)


def _new_model(**overrides):
    """Default new complex_ri + [16,32,64] adaptive CHM model for new tests."""
    kwargs = dict(
        num_cascades=2, cg_iterations=1, history_length=2, use_chm=True,
        image_representation='complex_ri', input_channels=2, output_channels=2,
        encoder_channels=[16, 32, 64], num_pool_layers=2,
        patch_size=3, search_window=5, topk=3,
        similarity_type='cosine', selection_mode='adaptive_threshold',
        similarity_threshold=0.60, relative_margin=0.10, max_candidates=4,
        temperature=0.10, confidence_temperature=0.10, use_match_confidence=True,
        gate_alpha_init=0.01, threshold_warmup_enabled=True,
        threshold_warmup_start_ratio=0.05, threshold_warmup_end_ratio=0.20,
        threshold_warmup_start_threshold=0.0, patch_chunk_size=16,
        fft_norm='ortho', use_local_align=True, use_temporal_router=True, use_gate=True,
    )
    kwargs.update(overrides)
    return StreamingCHM(**kwargs).to(DEVICE)


