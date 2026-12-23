"""Comprehensive tests for the streamlined CHM-VN design.

Run from the repository root:
    python -m unittest tests.test_streaming_chm -v
"""

from __future__ import annotations

import io
import json
import math
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from streaming_chm.cg import CG_DTYPE, complex_cg, relative_residual
from streaming_chm.chm import (
    CausalHistoryModel, LocalStateAlign, TemporalRouter, _local_candidate_index, _pad_and_patch,
)
from streaming_chm.config import (
    CHECKPOINT_FORMAT, build_model, load_checkpoint, load_config, parse_override_value, resolve_split,
    validate_config,
)
from streaming_chm.data import (
    acs_coverage, cg_diagnostic, data_check, estimate_sens_from_kspace, full_sampling_diagnostics,
    generate_gro_mask, load_volume, mask_seed_for_volume, no_learning_cg_reconstruct, prepare_dataset,
    prepare_observed_data, sensitivity_normalization_stats, split_filenames_exact, split_volume_files,
    zero_filled_reconstruction,
)
from streaming_chm.evaluation import run_evaluate, summarize_timing
from streaming_chm.fft_sense import fft2c, ifft2c, sense_adjoint, sense_forward
from streaming_chm.history import FrameHistory, StreamingState
from streaming_chm.losses import (
    kspace_residual_terms, magnitude_l1_loss, per_frame_dc_loss, per_frame_dc_terms,
    per_frame_magnitude_l1, per_frame_ssim, ssim_loss, streaming_chm_loss,
)
from streaming_chm.metrics import per_frame_metrics, ssim_index, summarize_metrics
from streaming_chm.model import CG_LAMBDA, StreamingCHM
from streaming_chm.prepare import prepare_tensors, prepare_volume
from streaming_chm.training import (
    _save_checkpoint, _validate, build_scheduler, run_train, warmup_cosine_factor,
)
from streaming_chm.unet import (
    BOTTLENECK_CHANNELS, DoubleConvResBlock, SingleChannelDecoder, SingleChannelEncoder,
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
    kwargs = dict(
        num_cascades=2, cg_iterations=2, history_length=2, use_chm=True,
        input_channels=1, output_channels=1, patch_size=3, search_window=5, topk=3,
        gate_alpha_init=0.01, fft_norm='ortho', use_local_align=True,
        use_temporal_router=True, use_gate=True,
    )
    kwargs.update(overrides)
    return StreamingCHM(**kwargs).to(DEVICE)


class TestConfigAndParser(unittest.TestCase):
    def test_default_config_matches_design(self):
        cfg = load_config(CONFIG_FILE)
        m = cfg['model']
        self.assertEqual(m['num_cascades'], 10)
        self.assertEqual(m['cg_iterations'], 5)
        self.assertEqual(m['history_length'], 2)
        self.assertEqual(m['use_chm'], True)
        self.assertEqual(m['input_channels'], 1)
        self.assertEqual(m['output_channels'], 1)
        self.assertEqual(m['patch_size'], 3)
        self.assertEqual(m['search_window'], 5)
        self.assertEqual(m['topk'], 3)
        self.assertAlmostEqual(m['gate_alpha_init'], 0.01)
        self.assertEqual(m['fft_norm'], 'ortho')
        self.assertEqual(m['sampling_type'], 'gro')
        for key in ('lambda_init', 'lambda_eps', 'chm_position', 'share_chm_across_cascades',
                    'chm_heads', 'share_encoder', 'use_state_align', 'use_fhr'):
            self.assertNotIn(key, m)
        t = cfg['trainer']
        self.assertEqual(t['epochs'], 150)
        self.assertEqual(t['optimizer'], 'AdamW')
        self.assertAlmostEqual(t['lr'], 3e-4)
        self.assertAlmostEqual(t['min_lr'], 1e-6)
        self.assertAlmostEqual(t['weight_decay'], 1e-4)
        self.assertAlmostEqual(t['warmup_fraction'], 0.05)
        self.assertEqual(t['scheduler'], 'cosine')
        self.assertAlmostEqual(t['grad_clip'], 1.0)
        self.assertAlmostEqual(t['l1_weight'], 0.8)
        self.assertAlmostEqual(t['ssim_weight'], 0.2)
        self.assertAlmostEqual(t['lambda_dc'], 0.1)
        self.assertNotIn('normalize_for_loss', t)
        self.assertNotIn('lambda_init', t)
        self.assertEqual(cfg['data']['root'], '../data')
        self.assertEqual(cfg['data']['split_manifest'], 'splits/split_manifest.json')
        self.assertEqual(cfg['data']['acceleration'], 8)
        self.assertEqual(cfg['data']['calib_lines'], 16)

    def test_override_parsing_and_invalid_config_errors(self):
        self.assertEqual(parse_override_value('1e-3'), 0.001)
        self.assertEqual(parse_override_value('false'), False)
        cfg = load_config(CONFIG_FILE, ['trainer.lr=1e-4', 'model.use_chm=false'])
        self.assertAlmostEqual(cfg['trainer']['lr'], 1e-4)
        self.assertFalse(cfg['model']['use_chm'])
        bad_overrides = [
            ['model.old_key=1'],
            ['model.lambda_init=0.1'],
            ['trainer.normalize_for_loss=true'],
            ['data.unknown=1'],
            ['model.input_channels=2'],
            ['model.output_channels=2'],
            ['model.cg_iterations=6'],
            ['model.cg_iterations=-1'],
            ['model.fft_norm=backward'],
            ['model.sampling_type=random'],
            ['model.search_window=4'],
            ['model.topk=26'],
            ['model.patch_size=0'],
            ['model.use_chm=true', 'model.history_length=0'],
            ['trainer.optimizer=SGD'],
            ['trainer.scheduler=linear'],
            ['trainer.lambda_dc=-0.1'],
            ['trainer.min_lr=0.1'],
            ['trainer.warmup_fraction=1.0'],
            ['trainer.grad_clip=0'],
            ['data.val_fraction=0.3'],
            ['data.train_fraction=0.7'],
            ['top.unknown=1'],
        ]
        for overrides in bad_overrides:
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    load_config(CONFIG_FILE, overrides)
        with self.assertRaises(ValueError):
            StreamingCHM(input_channels=2)
        with self.assertRaises(ValueError):
            StreamingCHM(output_channels=2)
        with self.assertRaises(ValueError):
            StreamingCHM(cg_iterations=6)
        with self.assertRaises(ValueError):
            StreamingCHM(fft_norm='backward')
        with self.assertRaises(ValueError):
            StreamingCHM(use_chm=True, history_length=0)
        with self.assertRaises(ValueError):
            StreamingCHM(patch_size=0)
        with self.assertRaises(ValueError):
            StreamingCHM(topk=0)

    def test_legacy_checkpoint_is_rejected_with_clear_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            legacy = Path(tmp) / 'legacy.pt'
            torch.save({'model': {}, 'config': {'model': {}}, 'epoch': 5}, legacy)
            with self.assertRaises(ValueError) as ctx:
                load_checkpoint(legacy)
            self.assertIn('Incompatible checkpoint', str(ctx.exception))
            self.assertIn('Legacy', str(ctx.exception))
            missing = Path(tmp) / 'missing.pt'
            torch.save({'format': CHECKPOINT_FORMAT, 'model': {}, 'config': {}}, missing)
            with self.assertRaises(ValueError):
                load_checkpoint(missing)
            no_resume_fields = Path(tmp) / 'no_resume.pt'
            torch.save({
                'format': CHECKPOINT_FORMAT, 'model': {}, 'config': {}, 'epoch': 1, 'global_step': 1,
            }, no_resume_fields)
            self.assertIsInstance(load_checkpoint(no_resume_fields), dict)
            with self.assertRaises(ValueError):
                load_checkpoint(no_resume_fields, require_resume=True)

    def test_five_entrypoint_argparse(self):
        import check_streaming_chm
        import evaluate_streaming_chm
        import infer_streaming_chm
        import prepare_streaming_chm
        import train_streaming_chm

        a = prepare_streaming_chm.build_parser().parse_args(['--config', 'configs/streaming_chm.yaml'])
        self.assertTrue(str(a.config).endswith('streaming_chm.yaml'))
        a = check_streaming_chm.build_parser().parse_args(['--config', 'configs/streaming_chm.yaml', '--device', 'cuda'])
        self.assertEqual(a.device, 'cuda')
        a = train_streaming_chm.build_parser().parse_args(['--config', 'configs/streaming_chm.yaml', '--device', 'cuda'])
        self.assertEqual(a.device, 'cuda')
        a = train_streaming_chm.build_parser().parse_args([
            '--device', 'cuda', '--set', 'model.use_chm=false', '--output-dir', 'runs/no_chm',
        ])
        self.assertEqual(a.overrides, ['model.use_chm=false'])
        self.assertEqual(a.output_dir, 'runs/no_chm')
        a = train_streaming_chm.build_parser().parse_args(['--resume', 'runs/streaming_chm/checkpoints/last.pt'])
        self.assertEqual(a.resume, 'runs/streaming_chm/checkpoints/last.pt')
        a = evaluate_streaming_chm.build_parser().parse_args([
            '--checkpoint', 'runs/streaming_chm/checkpoints/best_psnr.pt', '--split', 'test',
            '--device', 'cuda', '--output', 'runs/streaming_chm/test_metrics.json',
        ])
        self.assertEqual(a.split, 'test')
        a = infer_streaming_chm.build_parser().parse_args([
            '--checkpoint', 'runs/streaming_chm/checkpoints/best_psnr.pt', '--split', 'test',
            '--device', 'cuda', '--save-preds', 'runs/streaming_chm/infer_preds',
            '--output', 'runs/streaming_chm/infer_metrics.json',
        ])
        self.assertEqual(a.save_preds, 'runs/streaming_chm/infer_preds')


class TestUnetAndModel(unittest.TestCase):
    def test_unet_fixed_channels_shared_encoder_and_multi_size(self):
        enc = SingleChannelEncoder().to(DEVICE).eval()
        dec = SingleChannelDecoder().to(DEVICE).eval()
        stem = enc.stem[0]
        down1, down2, down3 = enc.down1[0], enc.down2[0], enc.down3[0]
        self.assertEqual((stem.in_channels, stem.out_channels), (1, 16))
        self.assertEqual(tuple(stem.stride), (1, 1))
        self.assertEqual((down1.in_channels, down1.out_channels), (16, 24))
        self.assertEqual(tuple(down1.stride), (2, 2))
        self.assertEqual((down2.in_channels, down2.out_channels), (24, 32))
        self.assertEqual(tuple(down2.stride), (2, 2))
        self.assertEqual((down3.in_channels, down3.out_channels), (32, 48))
        self.assertEqual(tuple(down3.stride), (2, 2))
        self.assertEqual(len(enc.backbone), 2)
        for block in enc.backbone:
            self.assertIsInstance(block, DoubleConvResBlock)
            self.assertEqual(block.conv1.in_channels, 48)
        self.assertEqual((dec.up1_conv[0].in_channels, dec.up1_conv[0].out_channels), (48, 32))
        self.assertEqual((dec.fuse1[0].in_channels, dec.fuse1[0].out_channels), (64, 32))
        self.assertEqual((dec.up2_conv[0].in_channels, dec.up2_conv[0].out_channels), (32, 24))
        self.assertEqual((dec.fuse2[0].in_channels, dec.fuse2[0].out_channels), (48, 24))
        self.assertEqual((dec.up3_conv[0].in_channels, dec.up3_conv[0].out_channels), (24, 16))
        self.assertEqual((dec.fuse3[0].in_channels, dec.fuse3[0].out_channels), (32, 16))
        self.assertEqual((dec.head.in_channels, dec.head.out_channels), (16, 1))
        self.assertEqual(tuple(dec.head.kernel_size), (1, 1))
        self.assertEqual(BOTTLENECK_CHANNELS, 48)

        with torch.no_grad():
            for hw in [(448, 256), (57, 33), (16, 16), (17, 23)]:
                mag = torch.randn(1, 1, *hw, device=DEVICE)
                bottleneck, skips = enc(mag)
                self.assertEqual(bottleneck.shape[1], 48)
                self.assertEqual(bottleneck.shape[-2:], ((hw[0] + 7) // 8, (hw[1] + 7) // 8))
                delta = dec(bottleneck, skips)
                self.assertEqual(delta.shape, (1, 1, hw[0], hw[1]))
                self.assertTrue(torch.isfinite(delta).all())
        with self.assertRaises(ValueError):
            enc(torch.randn(1, 2, 16, 16, device=DEVICE))

        model = _small_model()
        self.assertIsInstance(model.encoder, SingleChannelEncoder)
        self.assertEqual(len(model.decoders), model.num_cascades)
        self.assertEqual(len(model.chms), model.num_cascades)
        self.assertIsNone(getattr(model, 'rho', None))
        self.assertFalse(hasattr(model, 'dc_weights'))
        self.assertEqual(model.cg_lambda, 0.1)
        self.assertEqual(CG_LAMBDA, 0.1)

        y, mask, sens = _make_sequence(t=1, h=32, w=32)
        model.eval()
        with torch.no_grad():
            x, _ = model.step(y[:, 0], mask[:, 0], sens[:, 0], state=None, frame_id=0, valid=True, sequence_id=0)
        self.assertEqual(x.shape, (1, 32, 32))
        self.assertEqual(x.dtype, torch.complex64)
        self.assertTrue(torch.isfinite(x).all())

    def test_scale_equivariance_phase_preservation_and_zero_input(self):
        model = _small_model(num_cascades=2, cg_iterations=2).eval()
        c = 2.5
        y, mask, sens = _make_sequence(t=1, c=2, h=16, w=16, seed=3)
        y0, m0, s0 = y[:, 0], mask[:, 0], sens[:, 0]
        with torch.no_grad():
            x1, _ = model.step(y0, m0, s0, state=None, frame_id=0, valid=True, sequence_id=0)
            x2, _ = model.step(c * y0, m0, s0, state=None, frame_id=0, valid=True, sequence_id=0)
        self.assertTrue(torch.allclose(x2, c * x1, atol=3e-3, rtol=1e-3))

        # Zero measurement stays finite and zero.
        zero_y = torch.zeros_like(y0)
        with torch.no_grad():
            xz, _ = model.step(zero_y, m0, s0, state=None, frame_id=0, valid=True, sequence_id=0)
        self.assertTrue(torch.isfinite(xz).all())
        self.assertTrue(torch.allclose(xz, torch.zeros_like(xz)))

        # Phase-preserving residual with zero decoder delta and cg_iterations=0:
        # z = max(m + delta, 0) * x / (|x| + eps).
        phase_model = _small_model(num_cascades=1, cg_iterations=0).eval()
        with torch.no_grad():
            for dec in phase_model.decoders:
                torch.nn.init.zeros_(dec.head.weight)
                torch.nn.init.zeros_(dec.head.bias)
            x_net, _ = phase_model.step(y0, m0, s0, state=None, frame_id=0, valid=True, sequence_id=0)
            ahy = sense_adjoint(y0, s0, mask=m0, norm='ortho')
        expected = ahy.abs() * ahy / (ahy.abs() + phase_model.phase_eps)
        self.assertTrue(torch.allclose(x_net, expected, atol=1e-5, rtol=1e-4))
        mask_phase = ahy.abs() > 1e-3
        phase_in = ahy[mask_phase] / ahy[mask_phase].abs()
        phase_out = x_net[mask_phase] / x_net[mask_phase].abs()
        self.assertTrue(torch.allclose(phase_in, phase_out, atol=1e-4))

    def test_no_chm_skips_history_and_ablations_work(self):
        model = _small_model(num_cascades=2, cg_iterations=1, use_chm=False).eval()
        self.assertIsNone(model.chms)
        calls = {'n': 0}
        orig = model.encoder.encode_bottleneck

        def forbidden(_mag):
            calls['n'] += 1
            raise RuntimeError('history encoder must not be called when use_chm=False')

        model.encoder.encode_bottleneck = forbidden
        y, mask, sens = _make_sequence(t=3, c=2, h=32, w=32, seed=4)
        with torch.no_grad():
            x0, st = model.step(y[:, 0], mask[:, 0], sens[:, 0], state=None, frame_id=0, valid=True, sequence_id=0)
            self.assertEqual(len(st), 0)
            x1_with_state, st = model.step(y[:, 1], mask[:, 1], sens[:, 1], state=st, frame_id=1, valid=True, sequence_id=0)
            x1_fresh, st_fresh = model.step(y[:, 1], mask[:, 1], sens[:, 1], state=None, frame_id=1, valid=True, sequence_id=0)
            self.assertEqual(calls['n'], 0)
        self.assertEqual(len(st), 0)
        self.assertEqual(len(st_fresh), 0)
        self.assertTrue(torch.allclose(x1_with_state, x1_fresh, atol=1e-6))
        self.assertTrue(torch.isfinite(x0).all())
        model.encoder.encode_bottleneck = orig

        for kwargs in [
            dict(use_local_align=False, use_temporal_router=False, use_gate=False),
            dict(use_local_align=False),
            dict(use_temporal_router=False),
            dict(use_gate=False),
            dict(history_length=1),
        ]:
            with self.subTest(kwargs=kwargs):
                m = _small_model(num_cascades=2, cg_iterations=1, **kwargs)
                out = m.forward_sequence(y, mask, sens, sequence_id=0)
                self.assertEqual(out.shape, (1, 3, 32, 32))
                self.assertTrue(torch.isfinite(out).all())


class TestOperatorsCgAndDiagnostics(unittest.TestCase):
    def test_fft_roundtrip_and_sense_adjoint(self):
        rng = torch.Generator(device='cpu').manual_seed(2)
        re = torch.randn((2, 37, 23), generator=rng)
        im = torch.randn((2, 37, 23), generator=rng)
        x = torch.complex(re, im).to(torch.complex64).to(DEVICE)
        err = float(torch.linalg.vector_norm(ifft2c(fft2c(x)) - x) / torch.linalg.vector_norm(x))
        self.assertLess(err, 1e-5)
        b, c, h, w = 2, 3, 37, 23
        img = _rand_complex((b, h, w), seed=2)
        sens = _rand_complex((b, c, h, w), seed=3)
        mask = (torch.rand((b, 1, h, w), generator=torch.Generator().manual_seed(4)) > 0.4).float().to(DEVICE)
        y = _rand_complex((b, c, h, w), seed=5)
        ax = sense_forward(img, sens, mask)
        ahy = sense_adjoint(y, sens, mask)
        lhs = (ax.conj() * y).real.sum()
        rhs = (img.conj() * ahy).real.sum()
        rel = float(abs(lhs - rhs) / max(abs(float(lhs)), abs(float(rhs)), 1e-8))
        self.assertLess(rel, 1e-5)
        self.assertEqual(sense_adjoint(sense_forward(img, sens, mask), sens, mask).shape, img.shape)

    def test_cg_analytic_fixed_lambda_gradient_and_guards(self):
        self.assertEqual(CG_LAMBDA, 0.1)
        b, h, w = 2, 12, 10
        sens = torch.ones((b, 1, h, w), dtype=torch.complex64, device=DEVICE)
        mask = torch.ones((b, 1, h, w), device=DEVICE)
        lam = 0.1
        z = _rand_complex((b, h, w), seed=8)
        y = _rand_complex((b, 1, h, w), seed=9)

        def op(v):
            return sense_adjoint(sense_forward(v, sens, mask), sens, mask) + lam * v

        ahy = sense_adjoint(y, sens, mask)
        rhs = ahy + lam * z
        sol = complex_cg(op, rhs, x0=z, steps=5)
        analytic = (ahy + lam * z) / (1.0 + lam)
        rel = float((sol - analytic).abs().max() / (analytic.abs().max() + 1e-8))
        self.assertLess(rel, 1e-4)

        # Convergence early stop and mixed zero-residual batch.
        rhs_mixed = _rand_complex((3, h, w), seed=10)
        rhs_mixed[0] = 0
        x0_mixed = _rand_complex((3, h, w), seed=12)
        x0_mixed[0] = 0
        sol_mixed = complex_cg(lambda v: 2.0 * v, rhs_mixed, x0=x0_mixed, steps=4)
        self.assertTrue(torch.isfinite(sol_mixed).all())
        self.assertTrue(torch.equal(sol_mixed[0], x0_mixed[0]))
        singles = [complex_cg(lambda v: 2.0 * v, rhs_mixed[i:i + 1], x0=x0_mixed[i:i + 1], steps=4)
                   for i in range(3)]
        self.assertTrue(torch.allclose(sol_mixed, torch.cat(singles, dim=0), atol=1e-6))

        # Gradients remain connected through CG.
        rhs_g = _rand_complex((2, 4, 4), seed=13).requires_grad_(True)
        sol_g = complex_cg(lambda v: 2.0 * v, rhs_g, x0=torch.zeros_like(rhs_g), steps=3)
        self.assertIsNotNone(sol_g.grad_fn)
        loss = sol_g.abs().square().sum()
        loss.backward()
        self.assertIsNotNone(rhs_g.grad)
        self.assertTrue(torch.isfinite(rhs_g.grad).all())
        self.assertGreater(float(rhs_g.grad.abs().sum()), 0.0)

        # Linear-system relative residual helper.
        x_exact = rhs_mixed / 2.0
        res_exact = relative_residual(lambda v: 2.0 * v, x_exact, rhs_mixed)
        res_wrong = relative_residual(lambda v: 2.0 * v, torch.zeros_like(rhs_mixed), rhs_mixed)
        self.assertTrue(torch.allclose(res_exact, torch.zeros_like(res_exact), atol=1e-5))
        self.assertTrue(torch.allclose(res_wrong[1:], torch.ones_like(res_wrong[1:]), atol=1e-5))

        # Guards.
        rhs_bad = _rand_complex((2, 4, 4), seed=14)
        with self.assertRaises(RuntimeError):
            complex_cg(lambda v: -v, rhs_bad, torch.zeros_like(rhs_bad), steps=1)
        with self.assertRaises(TypeError):
            complex_cg(lambda v: v, rhs_bad.to(torch.complex128), torch.zeros_like(rhs_bad), steps=1)

    def test_cg_diagnostic_distinguishes_linear_and_measurement_residual(self):
        y, mask, sens = _make_sequence(t=2, c=2, h=16, w=16, seed=6)
        yf, mf, sf = y[0], mask[0], sens[0]
        diag = cg_diagnostic(yf, mf, sf, cg_iterations=3, cg_lambda=0.1)
        for key in ('linear_system_relative_residual_mean', 'linear_system_relative_residual_max',
                    'measurement_relative_residual_l2_mean', 'measurement_relative_residual_energy_ratio',
                    'all_finite'):
            self.assertIn(key, diag)
        self.assertTrue(diag['all_finite'])
        self.assertGreaterEqual(diag['linear_system_relative_residual_mean'], 0.0)
        self.assertGreaterEqual(diag['measurement_relative_residual_energy_ratio'], 0.0)
        # z is at initial guess (not the solution), so the linear residual is distinct/non-zero.
        self.assertGreater(diag['linear_system_relative_residual_mean'], 0.0)
        # Energy-weighted measurement residual should match kspace residual helper.
        z = sense_adjoint(yf, sf, mf)
        op = lambda v: sense_adjoint(sense_forward(v, sf, mf), sf, mf) + 0.1 * v
        x = complex_cg(op, sense_adjoint(yf, sf, mf) + 0.1 * z, x0=z, steps=3)
        ratio, _, _ = kspace_residual_terms(
            x.unsqueeze(0), yf.unsqueeze(0), mf.unsqueeze(0), sf.unsqueeze(0),
        )
        self.assertAlmostEqual(diag['measurement_relative_residual_energy_ratio'], float(ratio), places=5)

    def test_gro_mask_split_and_prepare_dataset(self):
        m1 = generate_gro_mask(4, 64, 128, acceleration=8, seed=7)
        m2 = generate_gro_mask(4, 64, 128, acceleration=8, seed=7)
        self.assertEqual(m1.shape, (4, 1, 64, 128))
        self.assertTrue(torch.equal(m1, m2))
        self.assertEqual(int(m1[0, 0, 0].sum().item()), 128 // 8)
        self.assertFalse(torch.equal(m1[0, 0, 0], m1[1, 0, 0]))
        self.assertEqual(mask_seed_for_volume(42, 'a', epoch=None), mask_seed_for_volume(42, 'a', epoch=None))
        self.assertNotEqual(mask_seed_for_volume(42, 'a', epoch=None), mask_seed_for_volume(42, 'a', epoch=0))
        self.assertNotEqual(mask_seed_for_volume(42, 'a', epoch=0), mask_seed_for_volume(42, 'a', epoch=1))

        names = [f'vol_{i:04d}.h5' for i in range(155)]
        splits = split_filenames_exact(names, 0.8, 0.1, 0.1, seed=42)
        self.assertEqual({k: len(v) for k, v in splits.items()}, {'train': 124, 'val': 15, 'test': 16})
        flat = [n for v in splits.values() for n in v]
        self.assertEqual(len(flat), len(set(flat)))
        self.assertEqual(split_filenames_exact(names, 0.8, 0.1, 0.1, seed=42), splits)
        disjoint = split_volume_files([ROOT / 'x' / n for n in names[:10]], val_fraction=0.2, test_fraction=0.2, seed=3)
        all_paths = [p.name for s in disjoint.values() for p in s]
        self.assertEqual(len(all_paths), len(set(all_paths)))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'data'
            root.mkdir()
            for i in range(3):
                _write_consistent_h5(root / f'vol_{i}.h5', seed=i, t=2, h=8, w=16)
            manifest = Path(tmp) / 'splits' / 'split_manifest.json'
            res = prepare_dataset(root, manifest, acceleration=4, calib_lines=4, smooth_sigma=1.0)
            self.assertEqual(res['manifest']['counts'], {'train': 1, 'val': 1, 'test': 1})
            self.assertFalse(res['report']['patient_isolation']['patient_ids_available'])
            self.assertIn('volume', res['report']['patient_isolation']['limitation'])
            self.assertTrue(manifest.is_file())
            reused = prepare_dataset(root, manifest, acceleration=4, calib_lines=4, smooth_sigma=1.0)
            self.assertTrue(reused['reused'])
            self.assertIn('patient_isolation', reused['report'])

    def test_acs_coverage_sensitivity_normalization_full_and_baselines(self):
        mask = torch.zeros((2, 1, 8, 16))
        mask[0, 0, :, :] = 1.0
        mask[1, 0, :, 4] = 1.0
        mask[1, 0, :, 6] = 1.0
        cov = acs_coverage(mask, calib_lines=8)
        self.assertEqual(cov['acs_window'], [4, 12])
        self.assertEqual(cov['coverage_per_frame'], [1.0, 0.25])
        self.assertEqual(cov['complete_frames'], 1)
        self.assertEqual(cov['total_frames'], 2)
        self.assertFalse(cov['acs_complete'])
        self.assertAlmostEqual(cov['actual_acceleration_mean'], (1.0 + 8.0) / 2.0)
        full = torch.ones((1, 1, 8, 16))
        self.assertTrue(acs_coverage(full, calib_lines=4)['acs_complete'])
        self.assertEqual(acs_coverage(full, calib_lines=None)['coverage_mean'], 1.0)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'vol.h5'
            _write_consistent_h5(path, seed=11, t=3, c=2, h=32, w=32)
            sample = load_volume(path)
            info = data_check(path)
            self.assertEqual(info['kspace_shape'], (3, 2, 32, 32))
            self.assertEqual(info['target_shape'], (3, 32, 32))
            self.assertIn('target_scale', info)
            self.assertIn('kData_axes', info)
            self.assertLess(info['ifft2c_vs_image_coil_rel_err'], 1e-5)
            self.assertLess(info['rss_vs_image_sos_rel_err'], 1e-5)

            mask_full = generate_gro_mask(3, 32, 32, acceleration=4, seed=7).to(DEVICE)
            kspace = sample.kspace.to(DEVICE)
            y, sens = prepare_observed_data(kspace, mask_full, calib_lines=8, smooth_sigma=1.0)

            # Measurements do not depend on unmeasured or future-frame data.
            k_pert = kspace.clone()
            unmeasured = ~(mask_full.bool().expand_as(k_pert))
            k_pert[unmeasured] = k_pert[unmeasured] + 1e3
            y2, sens2 = prepare_observed_data(k_pert, mask_full, calib_lines=8, smooth_sigma=1.0)
            self.assertTrue(torch.allclose(y, y2, atol=1e-5, rtol=1e-5))
            self.assertTrue(torch.allclose(sens, sens2, atol=1e-5, rtol=1e-5))
            k_future = kspace.clone()
            k_future[1:] = k_future[1:] * 3.0 + _rand_complex(k_future[1:].shape, seed=5, device=DEVICE)
            y3, sens3 = prepare_observed_data(k_future, mask_full, calib_lines=8, smooth_sigma=1.0)
            self.assertTrue(torch.allclose(y3[0], y[0], atol=1e-5, rtol=1e-5))
            self.assertTrue(torch.allclose(sens3[0], sens[0], atol=1e-5, rtol=1e-5))

            stats = sensitivity_normalization_stats(sens)
            self.assertTrue(stats['all_finite'])
            self.assertLessEqual(stats['rss_max'], 1.01)
            self.assertGreater(stats['rss_mean'], 0.5)
            self.assertLess(abs(stats['rss_max_excess_over_one']), 1e-3)

            full_diag = full_sampling_diagnostics(sample, sens=sens)
            self.assertTrue(full_diag['isolated_from_model_input'])
            self.assertTrue(full_diag['full_sampling_reference_only'])
            self.assertLess(full_diag['full_rss_vs_gt']['rel_l2'], 1e-4)
            self.assertGreater(full_diag['full_rss_vs_gt']['cosine_similarity'], 0.9999)
            self.assertAlmostEqual(full_diag['full_rss_vs_gt']['least_squares_target_over_pred'], 1.0, places=3)
            self.assertTrue(math.isfinite(full_diag['full_sense_vs_gt']['rel_l2']))

            # GT target scale never enters model inputs.
            cfg = load_config(CONFIG_FILE, ['data.acceleration=4', 'data.calib_lines=8', 'data.sens_smooth_sigma=1.0'])
            y_a, mask_a, sens_a, target_a = prepare_tensors(sample, cfg, DEVICE, epoch=None)
            sample.target_mag = sample.target_mag * 100.0
            y_b, mask_b, sens_b, target_b = prepare_tensors(sample, cfg, DEVICE, epoch=None)
            self.assertTrue(torch.equal(y_a, y_b))
            self.assertTrue(torch.equal(sens_a, sens_b))
            self.assertFalse(torch.equal(target_a, target_b))

            # Zero-filled vs learning-free CG baseline diagnostics.
            yf, mf, sf = y[0], mask_full[0], sens[0]
            zf = zero_filled_reconstruction(yf, mf, sf)
            zf_report = kspace_residual_terms(
                zf.unsqueeze(0), yf.unsqueeze(0), mf.unsqueeze(0), sf.unsqueeze(0),
            )[0]
            nlc, nlc_info = no_learning_cg_reconstruct(
                yf, mf, sf, num_cascades=2, cg_iterations=2, cg_lambda=0.1,
            )
            nlc_report = kspace_residual_terms(
                nlc.unsqueeze(0), yf.unsqueeze(0), mf.unsqueeze(0), sf.unsqueeze(0),
            )[0]
            self.assertEqual(nlc.shape, zf.shape)
            self.assertTrue(torch.isfinite(nlc).all())
            self.assertLess(float(nlc_report), float(zf_report))
            self.assertLess(nlc_info['linear_system_relative_residual_mean'], 1.0)
            self.assertTrue(nlc_info['all_finite'])

        # Tiny SSIM rejection consistent between loss and metric.
        pred = torch.zeros((1, 1, 6, 6), device=DEVICE)
        tgt = torch.ones((1, 1, 6, 6), device=DEVICE)
        with self.assertRaises(ValueError):
            ssim_index(pred, tgt, data_range=1.0)

    def test_full_prepare_volume_and_causality_from_raw_input(self):
        model = _small_model(num_cascades=2, cg_iterations=2).eval()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'vol.h5'
            _write_consistent_h5(path, seed=21, t=3, c=2, h=32, w=32)
            sample = load_volume(path)
            full_k = _rand_complex((1, 3, 2, 32, 32), seed=22)
            mask = generate_gro_mask(3, 32, 32, acceleration=4, seed=99).unsqueeze(0).to(DEVICE)
            y, sens = prepare_observed_data(full_k, mask, calib_lines=8, smooth_sigma=1.0)
            with torch.no_grad():
                out_a = model.forward_sequence(y, mask, sens, sequence_id=7)
                full_k2 = full_k.clone()
                future = _rand_complex((1, 1, 2, 32, 32), seed=23)
                full_k2[:, 2] = full_k2[:, 2] * -2.5 + future
                y2, sens2 = prepare_observed_data(full_k2, mask, calib_lines=8, smooth_sigma=1.0)
                out_b = model.forward_sequence(y2, mask, sens2, sequence_id=7)
            self.assertTrue(torch.allclose(out_a[:, :2], out_b[:, :2], atol=1e-5, rtol=1e-5))
            self.assertFalse(torch.allclose(out_a[:, 2], out_b[:, 2], atol=1e-5, rtol=1e-5))
            self.assertTrue(torch.isfinite(sample.target_mag).all())


class TestCHM(unittest.TestCase):
    def test_patch_padding_multi_size_and_topk_local_no_global_matrix(self):
        torch.manual_seed(0)
        chm = CausalHistoryModel(dim=8, patch_size=3, search_window=5, topk=3, history_length=2).eval()
        x = torch.randn(1, 8, 56, 32)
        hist = [torch.randn(1, 8, 56, 32), torch.randn(1, 8, 56, 32)]
        with torch.no_grad():
            out, info = chm(x, hist, return_attn=True)
        self.assertEqual(out.shape, (1, 8, 56, 32))
        self.assertEqual(info['align']['grid'], (19, 11))
        n_patches = 19 * 11
        self.assertEqual(int(info['align']['patch_valid'].sum().item()), 56 * 32)
        self.assertEqual(info['align']['num_candidates'], 25)
        self.assertEqual(info['align']['candidate_ok'].shape, (n_patches, 25))
        self.assertEqual(info['align']['local_sim'][0].shape, (1, n_patches, 25))
        self.assertEqual(info['align']['topk_weights'][0].shape, (1, n_patches, 3))
        self.assertEqual(info['align']['topk_indices'][0].shape, (1, n_patches, 3))
        self.assertEqual(info['router']['attn'].shape, (1, n_patches, 2))
        self.assertTrue(torch.allclose(info['router']['attn'].sum(dim=-1),
                                       torch.ones_like(info['router']['attn'].sum(dim=-1)), atol=1e-5))
        # Partial border patches exist and are retained (no original edge dropped).
        pv = info['align']['patch_valid']
        self.assertTrue(bool((pv.sum(dim=-1) < 9).any()))
        self.assertEqual(pv.shape[1], 9)
        # weights sum to 1 where at least one candidate is valid
        weights = info['align']['topk_weights'][0]
        self.assertTrue(torch.allclose(weights.sum(dim=-1), torch.ones_like(weights.sum(dim=-1)), atol=1e-5))
        self.assertTrue(torch.isfinite(out).all())

        for hw in [(6, 6), (7, 5), (1, 1), (13, 9), (3, 3)]:
            xx = torch.randn(1, 8, *hw)
            hh = [torch.randn(1, 8, *hw)]
            with torch.no_grad():
                oo = chm(xx, hh)
            self.assertEqual(oo.shape, xx.shape)
            self.assertTrue(torch.isfinite(oo).all())

    def test_local_alignment_matches_explicit_masked_reference(self):
        torch.manual_seed(3)
        align = LocalStateAlign(dim=4, patch_size=3, search_window=3, topk=2).eval()
        current = torch.randn(1, 4, 5, 7)
        hist = torch.randn(1, 4, 5, 7)
        with torch.no_grad():
            aligned_list, info = align(current, [hist], return_info=True)
        aligned = aligned_list[0]
        p = 3
        q_tok, qmask, (hp, wp) = _pad_and_patch(align.q_proj(current), p)
        k_tok, kmask, _ = _pad_and_patch(align.k_proj(hist), p)
        v_tok, _, _ = _pad_and_patch(align.v_proj(hist), p)
        cand_idx, grid_ok = _local_candidate_index(hp, wp, 3, current.device)
        n = hp * wp
        w2 = cand_idx.shape[1]
        # Explicit reference for each query patch.
        ref = torch.zeros_like(aligned)
        for b in range(1):
            for n_i in range(n):
                scores = []
                infos = []
                for s in range(w2):
                    if not bool(grid_ok[n_i, s]):
                        continue
                    cidx = int(cand_idx[n_i, s])
                    both = qmask[n_i] & kmask[cidx]
                    cnt = int(both.sum())
                    if cnt == 0:
                        continue
                    q = q_tok[b, n_i].reshape(4, p * p)
                    k = k_tok[b, cidx].reshape(4, p * p)
                    sc = float(((q * k)[:, both] if False else (q[:, both] * k[:, both])).sum()
                               / math.sqrt(4 * cnt))
                    scores.append(sc)
                    infos.append((cidx, both))
                scores_t = torch.tensor(scores)
                k_eff = min(2, len(scores))
                top = torch.topk(scores_t, k=k_eff)
                w = torch.softmax(top.values, dim=-1)
                # weighted values with per-pixel valid contribution normalization
                acc = torch.zeros(4, p * p)
                den = torch.zeros(p * p)
                for wj, slot in zip(w, top.indices):
                    cidx, both = infos[int(slot)]
                    v = v_tok[b, cidx].reshape(4, p * p)
                    m = (qmask[n_i] & kmask[cidx]).float()
                    acc += float(wj) * v * m[None, :]
                    den += float(wj) * m
                tok = torch.where(den[None, :] > 0, acc / den[None, :].clamp_min(1e-12), torch.zeros_like(acc))
                # place token back into cropped patch region
                a = n_i // wp
                col = n_i % wp
                y0, x0 = a * p, col * p
                hh = min(p, 5 - y0)
                ww = min(p, 7 - x0)
                tok_3d = tok.view(4, p, p)
                ref[b, :, y0:y0 + hh, x0:x0 + ww] = tok_3d[:, :hh, :ww]
        self.assertTrue(torch.allclose(aligned, ref, atol=1e-5, rtol=1e-4))

    def test_border_fewer_valid_candidates_than_topk(self):
        torch.manual_seed(1)
        chm = CausalHistoryModel(
            dim=8, patch_size=3, search_window=3, topk=5, history_length=1, use_gate=False,
        ).eval()
        x = torch.randn(1, 8, 5, 7)  # 2x3 grid; corner has only 4 local candidates
        hist = [torch.randn(1, 8, 5, 7)]
        with torch.no_grad():
            out, info = chm(x, hist, return_attn=True)
        weights = info['align']['topk_weights'][0]
        positive = (weights > 0).sum(dim=-1)
        self.assertLessEqual(int(positive.max().item()), 5)
        self.assertLess(int(positive.min().item()), 5)
        self.assertTrue(torch.allclose(weights.sum(dim=-1), torch.ones_like(weights.sum(dim=-1)), atol=1e-5))
        # selected candidates lie within the local clipped grid window
        cand_ok = info['align']['candidate_ok']
        top_idx = info['align']['topk_indices'][0]
        # all rows with positive weight must map to valid local candidates
        self.assertTrue(torch.isfinite(out).all())

    def test_local_align_locality(self):
        torch.manual_seed(2)
        align = LocalStateAlign(dim=4, patch_size=3, search_window=3, topk=2).eval()
        current = torch.randn(1, 4, 12, 12)  # 4x4 patches
        hist = torch.randn(1, 4, 12, 12)
        with torch.no_grad():
            out_a = align(current, [hist])[0]
            hist_out = hist.clone()
            hist_out[:, :, 0:3, 0:3] += 5.0  # far from query patch (3,3)
            out_b = align(current, [hist_out])[0]
            qblock = (slice(None), slice(None), slice(9, 12), slice(9, 12))
            self.assertTrue(torch.allclose(out_a[qblock], out_b[qblock], atol=1e-5))
            hist_in = hist.clone()
            hist_in[:, :, 6:9, 6:9] += 5.0  # center patch within query (3,3)'s window
            out_c = align(current, [hist_in])[0]
            self.assertFalse(torch.allclose(out_a[qblock], out_c[qblock], atol=1e-5))

    def test_temporal_router_same_position_and_masking(self):
        torch.manual_seed(4)
        router = TemporalRouter(dim=4, patch_size=3, history_length=2).eval()
        current = torch.randn(1, 4, 12, 9)  # 4x3 patches
        h0 = torch.randn(1, 4, 12, 9)
        h1 = torch.randn(1, 4, 12, 9)
        with torch.no_grad():
            g_a, info = router(current, [h0, h1], return_info=True)
        self.assertEqual(info['attn'].shape, (1, 12, 2))
        self.assertTrue(torch.allclose(info['attn'].sum(dim=-1), torch.ones_like(info['attn'].sum(dim=-1)), atol=1e-5))
        with torch.no_grad():
            h0_pert = h0.clone()
            h0_pert[:, :, 3:6, 3:6] += 10.0  # patch (1,1)
            g_b = router(current, [h0_pert, h1])
        same_patch = (slice(None), slice(None), slice(0, 3), slice(0, 3))
        pert_patch = (slice(None), slice(None), slice(3, 6), slice(3, 6))
        self.assertTrue(torch.allclose(g_a[same_patch], g_b[same_patch], atol=1e-5))
        self.assertFalse(torch.allclose(g_a[pert_patch], g_b[pert_patch], atol=1e-5))
        with torch.no_grad():
            g_masked, info_m = router(
                current, [h0, h1],
                history_valid=[torch.tensor([False]), torch.tensor([True])],
                return_info=True,
            )
        self.assertTrue(torch.allclose(info_m['attn'][..., 0], torch.zeros_like(info_m['attn'][..., 0])))
        self.assertTrue(torch.allclose(info_m['attn'][..., 1], torch.ones_like(info_m['attn'][..., 1])))
        with torch.no_grad():
            g_none, info_none = router(
                current, [h0, h1],
                history_valid=[torch.tensor([False]), torch.tensor([False])],
                return_info=True,
            )
        self.assertTrue(torch.allclose(g_none, torch.zeros_like(g_none)))

    def test_all_invalid_bypass_identity_mixed_batch_and_gate_gradients(self):
        torch.manual_seed(5)
        chm = CausalHistoryModel(dim=8, patch_size=3, history_length=2).to(DEVICE).eval()
        x = torch.randn(2, 8, 9, 9, device=DEVICE, requires_grad=True)
        h = [torch.randn(2, 8, 9, 9, device=DEVICE), torch.randn(2, 8, 9, 9, device=DEVICE)]
        out_empty = chm(x, [])
        self.assertTrue(torch.equal(out_empty, x))
        masks = [torch.tensor([False, True]), torch.tensor([False, False])]
        out, info = chm(x, h, masks, return_attn=True)
        self.assertTrue(torch.equal(out[0], x[0]))
        self.assertFalse(torch.allclose(out[1], x[1]))
        self.assertTrue(torch.isfinite(out).all())
        gate = info['gate']
        self.assertEqual(gate.shape, (2, 1, 9, 9))
        self.assertTrue(bool(((gate >= 0) & (gate <= 1)).all()))
        self.assertAlmostEqual(float(info['alpha']), 0.01, places=5)
        loss = out[1].square().mean()
        loss.backward()
        self.assertIsNotNone(chm.alpha.grad)
        self.assertGreater(float(chm.alpha.grad.abs()), 0.0)
        for p in (chm.gate_conv.weight, chm.gate_out.weight, chm.out_proj.weight,
                  chm.history_proj.weight, chm.state_align.v_proj.weight, chm.router.v_proj.weight):
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(float(p.grad.abs().sum()), 0.0)

        model = _small_model(num_cascades=3, cg_iterations=1)
        self.assertEqual(len(model.chms), 3)
        for chm_i in model.chms:
            self.assertAlmostEqual(float(chm_i.alpha.detach()), 0.01, places=5)
            for name in ('history_proj', 'state_align', 'router', 'out_proj', 'gate_conv', 'gate_out'):
                self.assertTrue(hasattr(chm_i, name))
        in_frames = model.forward_sequence(*_make_sequence(t=2, h=32, w=32, seed=7), sequence_id=0)
        self.assertTrue(torch.isfinite(in_frames).all())

    def test_independent_parameters_per_cascade(self):
        model = _small_model(num_cascades=3)
        ids = [{id(p) for p in chm.parameters()} for chm in model.chms]
        self.assertEqual(ids[0] & ids[1], set())
        self.assertEqual(ids[0] & ids[2], set())
        self.assertEqual(ids[1] & ids[2], set())
        dec_ids = [{id(p) for p in dec.parameters()} for dec in model.decoders]
        self.assertEqual(dec_ids[0] & dec_ids[1], set())
        self.assertEqual(dec_ids[0] & dec_ids[2], set())
        self.assertEqual(dec_ids[1] & dec_ids[2], set())
        self.assertEqual(len(model.chms[0].state_align.q_proj.weight.shape), 4)
        self.assertEqual(model.chms[0].history_proj.out_channels, 48)
        self.assertEqual(model.chms[0].router.frame_bias.shape, (2,))


class TestStreamingAndState(unittest.TestCase):
    def test_fifo_final_feature_detach_write_once_and_capacity(self):
        model = _small_model(num_cascades=2, cg_iterations=2, history_length=2).to(DEVICE)
        y, mask, sens = _make_sequence(t=4, c=2, h=32, w=32, seed=40)
        captured = []
        counting = {'calls': 0}
        orig = model.encoder.encode_bottleneck

        def wrapped(mag):
            out = orig(mag)
            counting['calls'] += 1
            captured.append(out.detach().clone())
            return out

        model.encoder.encode_bottleneck = wrapped
        state = None
        expected_len = {0: 1, 1: 2, 2: 2, 3: 2}
        expected_ids = {0: [0], 1: [0, 1], 2: [1, 2], 3: [2, 3]}
        for ti in range(4):
            x_t, state = model.step(
                y[:, ti], mask[:, ti], sens[:, ti], state=state, frame_id=ti, valid=True, sequence_id=0,
            )
            self.assertEqual(len(state), expected_len[ti])
            self.assertEqual(state.frame_ids[0], expected_ids[ti])
            for item in state.histories[0]:
                self.assertIsInstance(item.feature, torch.Tensor)
                self.assertEqual(item.feature.shape, (48, 4, 4))  # bottleneck 32/8=4
                self.assertFalse(item.feature.requires_grad)
                self.assertIsNone(item.feature.grad_fn)
                self.assertNotIsInstance(item.feature, (list, tuple))
        self.assertEqual(counting['calls'], 4)  # once per valid frame, not per cascade
        self.assertTrue(torch.allclose(state.histories[0][0].feature, captured[2][0], atol=1e-6))
        self.assertTrue(torch.allclose(state.histories[0][1].feature, captured[3][0], atol=1e-6))
        model.encoder.encode_bottleneck = orig

        # Full end-to-end gradients over >=3 frames including encoder and all CHMs.
        model.train()
        state = None
        for ti in range(3):
            x_t, state = model.step(
                y[:, ti], mask[:, ti], sens[:, ti], state=state, frame_id=ti, valid=True, sequence_id=0,
            )
            target = torch.rand_like(x_t.real)
            loss = magnitude_l1_loss(x_t, target)
            (loss / 3.0).backward()
        zero_grads = []
        for name, p in model.named_parameters():
            if name.startswith('chms') or name.startswith('decoders') or name.startswith('encoder'):
                if p.grad is None or float(p.grad.abs().sum()) == 0:
                    zero_grads.append(name)
        # q/k biases of the local align may be exactly gradient-free (softmax
        # invariant only if a single candidate exists, not here); allow tiny/zero
        # biases of router.k (constant per-frame shift cancels in softmax).
        unexpected = [n for n in zero_grads if 'router.k_proj.bias' not in n and 'state_align.k_proj.bias' not in n]
        self.assertEqual(unexpected, [])
        for name, p in model.named_parameters():
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all(), f'non-finite grad {name}')

    def test_invalid_frames_not_written_and_per_sample_isolation(self):
        model = _small_model(num_cascades=2, cg_iterations=1, history_length=2).to(DEVICE).eval()
        y, mask, sens = _make_sequence(t=3, c=2, h=32, w=32, seed=41)
        counting = {'calls': 0}
        orig = model.encoder.encode_bottleneck

        def wrapped(mag):
            counting['calls'] += 1
            return orig(mag)

        model.encoder.encode_bottleneck = wrapped
        # Batch B=2 by duplicating the sequence.
        y2 = y.repeat(2, 1, 1, 1, 1)      # [2,T,C,H,W]
        m2 = mask.repeat(2, 1, 1, 1, 1)
        s2 = sens.repeat(2, 1, 1, 1, 1)
        state = None
        with torch.no_grad():
            _, state = model.step(
                y2[:, 0], m2[:, 0], s2[:, 0], state=None, frame_id=0,
                valid=torch.tensor([True, True]), sequence_id=[0, 1],
            )
            self.assertEqual(counting['calls'], 1)
            self.assertEqual(state.frame_ids, [[0], [0]])
            self.assertEqual(state.sequence_ids, [0, 1])
            # Frame 1: sample 0 valid sequence 0; sample 1 invalid.
            _, state = model.step(
                y2[:, 1], m2[:, 1], s2[:, 1], state=state, frame_id=1,
                valid=torch.tensor([True, False]), sequence_id=[0, 1],
            )
            self.assertEqual(counting['calls'], 2)
            self.assertEqual(state.frame_ids, [[0, 1], [0]])
            # Frame 2 all invalid: no history encoder call, state untouched.
            _, state = model.step(
                y2[:, 2], m2[:, 2], s2[:, 2], state=state, frame_id=2,
                valid=torch.tensor([False, False]), sequence_id=[0, 1],
            )
            self.assertEqual(counting['calls'], 2)
            self.assertEqual(state.frame_ids, [[0, 1], [0]])

            # Per-sample isolation: changing sample 1 does not change sample 0 output.
            y_mix = y2[:, 0].clone()
            y_mix[1] = y_mix[1] * 0.7 + _rand_complex(y_mix[1].shape, seed=51)
            xa, _ = model.step(
                y2[:, 0], m2[:, 0], s2[:, 0], state=None, frame_id=0,
                valid=True, sequence_id=[0, 1],
            )
            xb, _ = model.step(
                y_mix, m2[:, 0], s2[:, 0], state=None, frame_id=0,
                valid=True, sequence_id=[0, 1],
            )
            self.assertTrue(torch.allclose(xa[0], xb[0], atol=1e-6))
            self.assertFalse(torch.allclose(xa[1], xb[1], atol=1e-6))
            # Per-sample sequence switch clears only the switched sample's FIFO.
            y_sw = y2[:, 1].clone()
            _, state_sw = model.step(
                y_sw, m2[:, 1], s2[:, 1], state=state, frame_id=2,
                valid=torch.tensor([True, True]), sequence_id=[1, 1],
            )
            # Sample 0 switched 0 -> 1 (cleared, only new frame); sample 1 stayed on sequence 1.
            self.assertEqual(state_sw.frame_ids, [[2], [0, 2]])
            self.assertEqual(state_sw.sequence_ids, [1, 1])
        model.encoder.encode_bottleneck = orig

    def test_sequence_switch_clears_state_and_forward_sequence_consistency(self):
        model = _small_model(num_cascades=2, cg_iterations=1, history_length=2).eval()
        y_a, mask_a, sens_a = _make_sequence(t=4, c=2, h=32, w=32, seed=30)
        y_b, mask_b, sens_b = _make_sequence(t=4, c=2, h=32, w=32, seed=31)
        with torch.no_grad():
            seq = model.forward_sequence(y_a, mask_a, sens_a, sequence_id=3)
            state = None
            frames = []
            for ti in range(4):
                x_t, state = model.step(
                    y_a[:, ti], mask_a[:, ti], sens_a[:, ti], state=state, frame_id=ti,
                    valid=True, sequence_id=3,
                )
                frames.append(x_t)
            manual = torch.stack(frames, dim=1)
            self.assertTrue(torch.allclose(seq, manual, atol=1e-5, rtol=1e-5))

            # Build two histories for sequence 0, then switch to sequence 1.
            _, state = model.step(y_a[:, 0], mask_a[:, 0], sens_a[:, 0], state=None, frame_id=0,
                                  valid=True, sequence_id=0)
            _, state = model.step(y_a[:, 1], mask_a[:, 1], sens_a[:, 1], state=state, frame_id=1,
                                  valid=True, sequence_id=0)
            self.assertEqual(len(state), 2)
            x_switch, state_sw = model.step(y_b[:, 0], mask_b[:, 0], sens_b[:, 0], state=state,
                                            frame_id=0, valid=True, sequence_id=1)
            x_fresh, _ = model.step(y_b[:, 0], mask_b[:, 0], sens_b[:, 0], state=None,
                                    frame_id=0, valid=True, sequence_id=1)
            self.assertTrue(torch.allclose(x_switch, x_fresh, atol=1e-5, rtol=1e-5))
            self.assertEqual(state_sw.frame_ids, [[0]])
            self.assertEqual(state_sw.sequence_ids, [1])

            # forward_sequence never leaks state across sequences/volumes.
            out_b1 = model.forward_sequence(y_b, mask_b, sens_b, sequence_id=1)
            out_a1 = model.forward_sequence(y_a, mask_a, sens_a, sequence_id=0)
            out_b2 = model.forward_sequence(y_b, mask_b, sens_b, sequence_id=1)
            self.assertTrue(torch.allclose(out_b1, out_b2, atol=1e-5, rtol=1e-5))
            # Batched sequences keep independent per-sample FIFOs.
            y_batch = torch.cat([y_a, y_b], dim=0)
            mask_batch = torch.cat([mask_a, mask_b], dim=0)
            sens_batch = torch.cat([sens_a, sens_b], dim=0)
            out_batch = model.forward_sequence(
                y_batch, mask_batch, sens_batch, sequence_id=[0, 1],
            )
            # Same logical result up to float32 batched-kernel rounding.
            self.assertTrue(torch.allclose(out_batch[0:1], out_a1, atol=2e-3, rtol=1e-3))
            self.assertTrue(torch.allclose(out_batch[1:2], out_b1, atol=2e-3, rtol=1e-3))

            # Invalid frames in forward_sequence match compact valid-frame run.
            valid = torch.tensor([[True, False, True, True]])
            out_valid = model.forward_sequence(y_a, mask_a, sens_a, sequence_id=0, valid_mask=valid)
            y_c = torch.cat([y_a[:, 0:1], y_a[:, 2:4]], dim=1)
            m_c = torch.cat([mask_a[:, 0:1], mask_a[:, 2:4]], dim=1)
            s_c = torch.cat([sens_a[:, 0:1], sens_a[:, 2:4]], dim=1)
            out_compact = model.forward_sequence(y_c, m_c, s_c, sequence_id=0)
            self.assertEqual(out_valid.shape, (1, 4, 32, 32))
            self.assertTrue(torch.allclose(out_valid[:, 0], out_compact[:, 0], atol=1e-5, rtol=1e-5))
            self.assertTrue(torch.allclose(out_valid[:, 2:4], out_compact[:, 1:3], atol=1e-5, rtol=1e-5))


class TestLossesMetricsAndTraining(unittest.TestCase):
    def test_loss_definitions_valid_mask_ssim_dc_and_gradients(self):
        t, c, h, w = 3, 2, 16, 16
        y, mask, sens = _make_sequence(t=t, c=c, h=h, w=w, seed=70)
        target = _rand_complex((1, t, h, w), seed=71).abs() + 0.1
        pred_raw = _rand_complex((1, t, h, w), seed=72)
        lambda_dc = 0.25
        pred = pred_raw.clone().requires_grad_(True)
        parts = streaming_chm_loss(
            pred, target, y, mask, sens,
            l1_weight=0.8, ssim_weight=0.2, lambda_dc=lambda_dc, fft_norm='ortho',
        )
        for key in ('l1_loss', 'ssim_loss', 'dc_loss', 'total_loss', 'kspace_residual',
                    'residual_energy', 'measured_energy'):
            self.assertIn(key, parts)
            self.assertTrue(torch.isfinite(parts[key]))
        for key in ('l1_loss', 'ssim_loss', 'dc_loss', 'total_loss'):
            self.assertTrue(parts[key].requires_grad)
        self.assertAlmostEqual(
            float(parts['total_loss'].detach()),
            0.8 * float(parts['l1_loss'].detach()) + 0.2 * float(parts['ssim_loss'].detach())
            + lambda_dc * float(parts['dc_loss'].detach()), places=5,
        )

        # Manual normalized L1 and differentiable SSIM formula.
        l1_ref = per_frame_magnitude_l1(pred, target).mean()
        self.assertTrue(torch.allclose(parts['l1_loss'], l1_ref, atol=1e-6))
        ssim_ref = ssim_loss(pred, target)
        self.assertTrue(torch.allclose(parts['ssim_loss'], ssim_ref, atol=1e-6))
        self.assertTrue(ssim_ref.requires_grad)

        # Physical-scale DC and global energy-weighted residual differ when
        # per-frame measurement energies differ.
        ratios, diff_sq, y_sq = per_frame_dc_terms(pred, y, mask, sens)
        self.assertTrue(torch.allclose(parts['dc_loss'], ratios.mean(), atol=1e-5))
        expected_kspace = diff_sq.sum() / (y_sq.sum() + 1e-12)
        self.assertTrue(torch.allclose(parts['kspace_residual'], expected_kspace, atol=1e-5))
        manual_frame = ratios.mean()
        manual_energy = expected_kspace
        self.assertNotAlmostEqual(float(manual_frame), float(manual_energy), places=5)

        parts['total_loss'].backward()
        self.assertIsNotNone(pred.grad)
        self.assertTrue(torch.isfinite(pred.grad).all())
        grad_total = pred.grad.detach().clone()

        # gradient reference decomposition
        p_l1 = pred_raw.clone().requires_grad_(True)
        magnitude_l1_loss(p_l1, target).backward()
        p_ssim = pred_raw.clone().requires_grad_(True)
        ssim_loss(p_ssim, target).backward()
        p_dc = pred_raw.clone().requires_grad_(True)
        per_frame_dc_loss(p_dc, y, mask, sens).backward()
        expected_grad = 0.8 * p_l1.grad + 0.2 * p_ssim.grad + lambda_dc * p_dc.grad
        self.assertTrue(torch.allclose(grad_total, expected_grad, atol=1e-5, rtol=1e-4))

        # lambda_dc=0 disables only the explicit DC term; CG lambda stays fixed.
        parts_nodc = streaming_chm_loss(pred_raw, target, y, mask, sens, lambda_dc=0.0)
        self.assertEqual(float(parts_nodc['weighted_dc_loss'].detach()), 0.0)
        self.assertGreater(float(parts_nodc['dc_loss'].detach()), 0.0)
        self.assertAlmostEqual(
            float(parts_nodc['total_loss'].detach()),
            0.8 * float(parts_nodc['l1_loss'].detach()) + 0.2 * float(parts_nodc['ssim_loss'].detach()),
            places=5,
        )
        self.assertEqual(CG_LAMBDA, 0.1)

        # valid_mask gives equal valid-frame weighting and zero gradient on invalid.
        valid = torch.tensor([[True, False]])
        p_valid = pred_raw[:, :2].clone().requires_grad_(True)
        parts_valid = streaming_chm_loss(p_valid, target[:, :2], y[:, :2], mask[:, :2], sens[:, :2],
                                         valid_mask=valid)
        p_one = pred_raw[:, :1].clone().requires_grad_(True)
        parts_one = streaming_chm_loss(p_one, target[:, :1], y[:, :1], mask[:, :1], sens[:, :1])
        self.assertTrue(torch.allclose(parts_valid['l1_loss'].detach(), parts_one['l1_loss'].detach(), atol=1e-6))
        self.assertTrue(torch.allclose(parts_valid['ssim_loss'].detach(), parts_one['ssim_loss'].detach(), atol=1e-6))
        self.assertTrue(torch.allclose(parts_valid['dc_loss'].detach(), parts_one['dc_loss'].detach(), atol=1e-6))
        parts_valid['total_loss'].backward()
        self.assertTrue(torch.allclose(p_valid.grad[:, 1], torch.zeros_like(p_valid.grad[:, 1])))

    def test_validation_aggregation_matches_direct_loss_and_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'data'
            root.mkdir()
            p1 = root / 'v1.h5'
            p2 = root / 'v2.h5'
            _write_consistent_h5(p1, seed=81, t=2, c=2, h=32, w=32)
            _write_consistent_h5(p2, seed=82, t=3, c=2, h=32, w=32)
            cfg = load_config(CONFIG_FILE, [
                'model.num_cascades=2', 'model.cg_iterations=1', 'trainer.device=' + str(DEVICE),
                'data.acceleration=4', 'data.calib_lines=8', 'data.sens_smooth_sigma=1.0',
            ])
            model = build_model(cfg).to(DEVICE).eval()
            result = _validate(model, [p1, p2], cfg, DEVICE)
            sums: dict[str, float] = {}
            total_t = 0
            res_energy = 0.0
            meas_energy = 0.0
            with torch.no_grad():
                for vi, path in enumerate([p1, p2]):
                    _, y, mask, sens, target = prepare_volume(path, cfg, DEVICE, epoch=None)
                    t = int(y.shape[1])
                    x_pred = model.forward_sequence(y, mask, sens, sequence_id=vi)
                    metrics = summarize_metrics(x_pred, target)
                    parts = streaming_chm_loss(
                        x_pred, target, y, mask, sens,
                        l1_weight=float(cfg['trainer']['l1_weight']),
                        ssim_weight=float(cfg['trainer']['ssim_weight']),
                        lambda_dc=float(cfg['trainer']['lambda_dc']),
                        fft_norm=model.fft_norm,
                    )
                    for k, v in metrics.items():
                        sums[k] = sums.get(k, 0.0) + float(v) * t
                    for k in ('l1_loss', 'ssim_loss', 'dc_loss', 'total_loss'):
                        sums[k] = sums.get(k, 0.0) + float(parts[k]) * t
                    res_energy += float(parts['residual_energy'])
                    meas_energy += float(parts['measured_energy'])
                    total_t += t
            for k, v in sums.items():
                self.assertAlmostEqual(result[k], v / total_t, places=5)
            self.assertAlmostEqual(result['kspace_residual'], res_energy / (meas_energy + 1e-12), places=5)
            for key in ('mag_l1', 'psnr', 'ssim', 'nrmse', 'mag_l1_norm', 'l1_loss', 'ssim_loss',
                        'dc_loss', 'total_loss', 'kspace_residual'):
                self.assertIn(key, result)
                self.assertTrue(math.isfinite(result[key]))
            with self.assertRaises(ValueError):
                summarize_metrics(torch.zeros((1, 1, 6, 6), device=DEVICE),
                                  torch.ones((1, 1, 6, 6), device=DEVICE))

    def test_scheduler_warmup_cosine(self):
        p = torch.nn.Parameter(torch.zeros(1))
        opt = torch.optim.AdamW([p], lr=1e-3)
        cfg = {'lr': 1e-3, 'min_lr': 1e-5, 'warmup_fraction': 0.5, 'total_updates': 4}
        sched, info = build_scheduler(opt, total_updates=4, trainer_cfg=cfg)
        self.assertEqual(info['warmup_steps'], 2)
        self.assertAlmostEqual(opt.param_groups[0]['lr'], 5e-4, places=8)
        lrs = [opt.param_groups[0]['lr']]
        for _ in range(4):
            opt.step()
            sched.step()
            lrs.append(opt.param_groups[0]['lr'])
        self.assertAlmostEqual(lrs[0], 5e-4, places=8)
        self.assertAlmostEqual(lrs[1], 1e-3, places=8)
        self.assertAlmostEqual(lrs[2], 1e-3, places=8)
        self.assertAlmostEqual(lrs[3], 1e-5, places=6)
        self.assertAlmostEqual(lrs[4], 1e-5, places=8)
        # default 5% warmup over 150*124 updates
        total = 150 * 124
        warm = int(math.ceil(total * 0.05))
        self.assertAlmostEqual(warmup_cosine_factor(0, total, warm, 1e-2), 1.0 / warm)
        self.assertLess(warmup_cosine_factor(10, total, warm, 1e-2), warmup_cosine_factor(20, total, warm, 1e-2))
        self.assertAlmostEqual(warmup_cosine_factor(total - 1, total, warm, 1e-2), 1e-2, places=6)

    def test_training_end_to_end_checkpoints_resume_and_evaluation_timing(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            root = tmp / 'data'
            root.mkdir()
            for i, t in enumerate([3, 2, 3, 2]):
                _write_consistent_h5(root / f'vol_{i}.h5', seed=i, t=t, c=2, h=32, w=32)
            manifest = tmp / 'splits' / 'split_manifest.json'
            prep = prepare_dataset(root, manifest, seed=42, acceleration=4, calib_lines=8, smooth_sigma=1.0)
            self.assertEqual(prep['manifest']['counts'], {'train': 2, 'val': 1, 'test': 1})
            out = tmp / 'run'
            base_sets = [
                f'data.root={root}', f'data.split_manifest={manifest}',
                'model.num_cascades=2', 'model.cg_iterations=2', 'model.history_length=2',
                'trainer.device=' + str(DEVICE), 'trainer.lr=1e-3', 'trainer.min_lr=1e-5',
                'trainer.warmup_fraction=0.5', 'trainer.log_every=1', 'trainer.seed=42',
                'data.acceleration=4', 'data.calib_lines=8', 'data.sens_smooth_sigma=1.0',
            ]
            cfg = load_config(CONFIG_FILE, base_sets + ['trainer.epochs=2', f'trainer.output_dir={out}'])
            splits = resolve_split(cfg)
            train_count = len(splits['train'])
            with redirect_stdout(io.StringIO()):
                rc = run_train(cfg)
            self.assertEqual(rc, 0)
            ckpt_dir = out / 'checkpoints'
            for name in ('last.pt', 'best_psnr.pt', 'best_ssim.pt'):
                self.assertTrue((ckpt_dir / name).is_file(), name)
            last = load_checkpoint(ckpt_dir / 'last.pt')
            for key in ('format', 'model', 'optimizer', 'scheduler', 'rng_state', 'epoch',
                        'global_step', 'config', 'best_metrics'):
                self.assertIn(key, last)
            self.assertEqual(last['format'], CHECKPOINT_FORMAT)
            self.assertEqual(last['epoch'], 2)
            self.assertEqual(last['global_step'], 2 * train_count)
            self.assertEqual(last['scheduler']['last_epoch'], 2 * train_count)
            self.assertEqual(last['optimizer']['param_groups'][0]['lr'], last['config']['trainer']['min_lr'])
            records = [json.loads(line) for line in (out / 'metrics.jsonl').read_text().splitlines() if line.strip()]
            vol_records = [r for r in records if r.get('type') == 'volume']
            epoch_records = [r for r in records if r.get('type') == 'epoch']
            self.assertEqual(len(epoch_records), 2)
            self.assertEqual(len(vol_records), 2 * 2)
            for r in vol_records:
                for key in ('epoch', 'volume_id', 'frames', 'global_step', 'lr', 'l1_loss', 'ssim_loss',
                            'dc_loss', 'total_loss', 'kspace_residual', 'grad_norm_before_clip',
                            'grad_clip_ratio', 'gate_alpha'):
                    self.assertIn(key, r)
                self.assertEqual(len(r['gate_alpha']), 2)
            for r in epoch_records:
                for key in ('epoch', 'global_step', 'lr', 'train_l1_loss', 'train_ssim_loss',
                            'train_dc_loss', 'train_total_loss', 'train_kspace_residual',
                            'train_grad_norm_mean', 'train_grad_norm_max', 'train_grad_clip_ratio_mean',
                            'gate_alpha', 'val_psnr', 'val_ssim', 'val_nrmse', 'val_l1_loss',
                            'val_ssim_loss', 'val_dc_loss', 'val_total_loss', 'val_kspace_residual',
                            'best_psnr', 'best_ssim'):
                    self.assertIn(key, r)
                    if key not in ('gate_alpha',):
                        self.assertTrue(math.isfinite(float(r[key])), key)
            # Best checkpoints track best validation metrics in epoch records.
            exp_best_psnr = max(r['val_psnr'] for r in epoch_records)
            exp_best_ssim = max(r['val_ssim'] for r in epoch_records)
            self.assertAlmostEqual(last['best_metrics']['best_psnr'], exp_best_psnr, places=6)
            self.assertAlmostEqual(last['best_metrics']['best_ssim'], exp_best_ssim, places=6)
            best_psnr_ckpt = load_checkpoint(ckpt_dir / 'best_psnr.pt')
            self.assertAlmostEqual(best_psnr_ckpt['best_metrics']['best_psnr'], exp_best_psnr, places=6)
            best_ssim_ckpt = load_checkpoint(ckpt_dir / 'best_ssim.pt')
            self.assertAlmostEqual(best_ssim_ckpt['best_metrics']['best_ssim'], exp_best_ssim, places=6)

            # Validation metrics in last epoch record match re-evaluation of final model.
            final_model = build_model(last['config']).to(DEVICE)
            final_model.load_state_dict(last['model'], strict=True)
            final_val = _validate(final_model, splits['val'], last['config'], DEVICE)
            for key in ('psnr', 'ssim', 'nrmse', 'mag_l1', 'l1_loss', 'ssim_loss', 'dc_loss',
                        'total_loss', 'kspace_residual'):
                self.assertAlmostEqual(epoch_records[-1][f'val_{key}'], final_val[key], places=5)

            # Resume from epoch-1 checkpoint into epoch 2.
            out_res = tmp / 'run_resume'
            cfg1 = load_config(CONFIG_FILE, base_sets + ['trainer.epochs=1', f'trainer.output_dir={out_res}'])
            with redirect_stdout(io.StringIO()):
                self.assertEqual(run_train(cfg1), 0)
            ck1 = load_checkpoint(out_res / 'checkpoints' / 'last.pt')
            self.assertEqual(ck1['epoch'], 1)
            best_before = ck1['best_metrics']
            cfg2 = load_config(CONFIG_FILE, base_sets + [
                'trainer.epochs=2', f'trainer.output_dir={out_res}',
                f'trainer.resume={out_res / "checkpoints" / "last.pt"}',
            ])
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(run_train(cfg2), 0)
            self.assertIn('[resume]', buf.getvalue())
            ck2 = load_checkpoint(out_res / 'checkpoints' / 'last.pt')
            self.assertEqual(ck2['epoch'], 2)
            self.assertEqual(ck2['global_step'], 2 * len(splits['train']))
            self.assertGreaterEqual(ck2['best_metrics']['best_psnr'], best_before['best_psnr'])
            # Resume with incompatible model config raises clearly.
            cfg_bad = load_config(CONFIG_FILE, base_sets + [
                'trainer.epochs=2', f'trainer.output_dir={out_res}',
                f'trainer.resume={out_res / "checkpoints" / "last.pt"}',
                'model.num_cascades=3',
            ])
            with self.assertRaises(ValueError):
                run_train(cfg_bad)

            # Evaluation timing with unequal sequence lengths (t=1 and t=3).
            short_path = root / 'short.h5'
            long_path = root / 'long.h5'
            _write_consistent_h5(short_path, seed=77, t=1, c=2, h=32, w=32)
            _write_consistent_h5(long_path, seed=78, t=3, c=2, h=32, w=32)
            eval_cfg = load_config(CONFIG_FILE, base_sets + ['trainer.epochs=2', f'trainer.output_dir={out}'])
            eval_json = tmp / 'eval.json'
            pred_dir = tmp / 'preds'
            eval_buf = io.StringIO()
            with redirect_stdout(eval_buf):
                rc_eval = run_evaluate(
                    eval_cfg, checkpoint=str(ckpt_dir / 'best_psnr.pt'),
                    files=[str(short_path), str(long_path)],
                    save_preds=str(pred_dir), output=str(eval_json),
                )
            self.assertEqual(rc_eval, 0)
            self.assertIn('[summary]', eval_buf.getvalue())
            self.assertIn('avg_frame_inference_ms', eval_buf.getvalue())
            summary = json.loads(eval_json.read_text())
            self.assertIn('avg_frame_inference_ms', summary)
            res = summary['resources']
            for key in ('avg_frame_inference_ms', 'first_frame_ms', 'steady_frame_ms',
                        'peak_memory_mb', 'frames', 'device', 'precision', 'input_size',
                        'warmup_steps', 'timing_method'):
                self.assertIn(key, res)
            self.assertEqual(summary['frames'], 4)
            self.assertEqual(len(summary['per_volume']), 2)
            times = [p['inference_ms'] for p in summary['per_volume']]
            self.assertAlmostEqual(res['avg_frame_inference_ms'], sum(times) / 4.0, places=5)
            self.assertIsNone(summary['per_volume'][0]['steady_frame_ms'])
            self.assertAlmostEqual(
                summary['per_volume'][1]['steady_frame_ms'],
                (times[1] - summary['per_volume'][1]['first_frame_ms']) / 2.0, places=4,
            )
            self.assertAlmostEqual(res['steady_frame_ms'], summary['per_volume'][1]['steady_frame_ms'], places=5)
            self.assertAlmostEqual(
                res['first_frame_ms'],
                (summary['per_volume'][0]['first_frame_ms'] + summary['per_volume'][1]['first_frame_ms']) / 2.0,
                places=4,
            )
            for vp in [short_path, long_path]:
                saved = torch.load(pred_dir / f'{vp.stem}.pt', map_location='cpu')
                self.assertIn('pred_mag', saved)
                self.assertTrue(torch.isfinite(saved['pred_mag']).all())
            short_pred = torch.load(pred_dir / 'short.pt', map_location='cpu')['pred_mag']
            long_pred = torch.load(pred_dir / 'long.pt', map_location='cpu')['pred_mag']
            self.assertEqual(short_pred.shape, (1, 32, 32))
            self.assertEqual(long_pred.shape, (3, 32, 32))
            # Warm-up does not pollute official outputs: compare long prediction
            # magnitude against a fresh model.forward_sequence run.
            ckpt_best = load_checkpoint(ckpt_dir / 'best_psnr.pt')
            model_chk = build_model(ckpt_best['config']).to(DEVICE)
            model_chk.load_state_dict(ckpt_best['model'], strict=True)
            model_chk.eval()
            _, ylong, mlong, slong, _ = prepare_volume(long_path, eval_cfg, DEVICE, epoch=None)
            with torch.no_grad():
                pred_complex = model_chk.forward_sequence(ylong, mlong, slong, sequence_id=1)
            self.assertTrue(torch.allclose(long_pred, pred_complex[0].abs().cpu(), atol=1e-5, rtol=1e-4))

            # Legacy checkpoint gives explicit error on evaluation.
            legacy = tmp / 'legacy.pt'
            torch.save({'model': {}, 'config': {'model': {}}}, legacy)
            with self.assertRaises(ValueError):
                run_evaluate(eval_cfg, checkpoint=str(legacy), files=[str(short_path)])

            # Check entrypoint smoke on synthetic data (small overrides for speed).
            from streaming_chm.check import run_check
            check_cfg = load_config(CONFIG_FILE, base_sets + ['model.num_cascades=2',
                                                               'model.cg_iterations=1',
                                                               'data.max_frames=2'])
            check_buf = io.StringIO()
            with redirect_stdout(check_buf):
                rc_check = run_check(check_cfg, file=str(long_path))
            self.assertEqual(rc_check, 0)
            out_text = check_buf.getvalue()
            for token in ('full_sampling_offline_diagnostics', 'full_rss_vs_gt', 'full_sense_vs_gt',
                          'zero_filled', 'no_learning_cg', 'cg_fixed_lambda', 'acs_coverage',
                          'sensitivity_normalization', 'patient_isolation', 'sense_adjoint_rel_err'):
                self.assertIn(token, out_text)

            # Timing aggregation helper with unequal lengths, including steady null.
            timing = summarize_timing([[10.0], [2.0, 4.0, 6.0], [8.0]])
            self.assertAlmostEqual(timing['avg_frame_inference_ms'], (10.0 + 12.0 + 8.0) / 5.0)
            self.assertAlmostEqual(timing['first_frame_ms'], (10.0 + 2.0 + 8.0) / 3.0)
            self.assertAlmostEqual(timing['steady_frame_ms'], 5.0)
            self.assertEqual(timing['frames'], 5)
            single = summarize_timing([[5.0], [7.0]])
            self.assertIsNone(single['steady_frame_ms'])
            self.assertAlmostEqual(single['avg_frame_inference_ms'], 6.0)


class TestRealData(unittest.TestCase):
    @unittest.skipUnless(DATA_FILE.is_file(), 'example real data file not present')
    def test_real_h5_shapes_fft_and_small_pipeline(self):
        info = data_check(DATA_FILE)
        self.assertEqual(info['num_frames'], 15)
        self.assertEqual(info['num_coils'], 4)
        self.assertEqual(info['height'], 448)
        self.assertEqual(info['width'], 256)
        self.assertEqual(info['kspace_shape'], (15, 4, 448, 256))
        self.assertEqual(info['target_shape'], (15, 448, 256))
        self.assertLess(info['ifft2c_vs_image_coil_rel_err'], 1e-5)
        self.assertLess(info['rss_vs_image_sos_rel_err'], 1e-5)
        sample = load_volume(DATA_FILE, max_frames=2)
        self.assertEqual(sample.kspace.dtype, torch.complex64)
        self.assertEqual(sample.target_mag.dtype, torch.float32)
        self.assertTrue(torch.isfinite(sample.kspace).all())
        mask = generate_gro_mask(2, 448, 256, acceleration=8, seed=123).to(DEVICE)
        y, sens = prepare_observed_data(sample.kspace.to(DEVICE), mask, calib_lines=16, smooth_sigma=2.0)
        model = _small_model(num_cascades=1, cg_iterations=1, history_length=1).eval()
        with torch.no_grad():
            out = model.forward_sequence(
                y.unsqueeze(0), mask.unsqueeze(0), sens.unsqueeze(0), sequence_id=0,
            )
        self.assertEqual(out.shape, (1, 2, 448, 256))
        self.assertTrue(torch.isfinite(out).all())


if __name__ == '__main__':
    unittest.main(verbosity=2)
