"""Unit and integration tests for the streaming_chm implementation.

Run from the repository root:
    python -m unittest tests.test_streaming_chm -v
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import h5py
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from streaming_chm.cg import complex_cg
from streaming_chm.chm import CausalHistoryModel
from streaming_chm.data import (
    data_check, discover_h5_files, generate_gro_mask, load_split_manifest, load_volume, mask_seed_for_volume,
    prepare_dataset, prepare_observed_data, split_filenames_exact, split_volume_files, validate_volume_file,
)
from streaming_chm.fft_sense import estimate_sens_from_kspace, fft2c, ifft2c, sense_adjoint, sense_forward
from streaming_chm.history import FrameHistory, StreamingState
from streaming_chm.losses import kspace_residual_terms, magnitude_l1_loss, per_frame_magnitude_l1, streaming_chm_loss
from streaming_chm.metrics import summarize_metrics
from streaming_chm.model import StreamingCHM

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
_DATA_NAME = 'unknown_workId_LabMRI_T1SE_074922_00.h5'
_DATA_CANDIDATES = [ROOT / 'data' / _DATA_NAME, ROOT.parent / 'data' / _DATA_NAME]
DATA_FILE = next((p for p in _DATA_CANDIDATES if p.is_file()), _DATA_CANDIDATES[0])
CONFIG_FILE = ROOT / 'configs' / 'streaming_chm.yaml'


def _write_synthetic_h5(path: Path, seed: int = 0, t: int = 2, c: int = 2, h: int = 8, w: int = 16) -> None:
    g = torch.Generator().manual_seed(seed)
    k = torch.complex(torch.randn((1, t, h, w, c), generator=g), torch.randn((1, t, h, w, c), generator=g))
    sos = torch.complex(torch.randn((1, t, h, w, 1), generator=g), torch.randn((1, t, h, w, 1), generator=g))
    with h5py.File(path, 'w') as hf:
        hf.create_dataset('kData', data=k.numpy().astype('complex64'))
        hf.create_dataset('image_sos', data=sos.numpy().astype('complex64'))


def _rand_complex(shape, seed=0, device=DEVICE):
    g = torch.Generator(device='cpu').manual_seed(seed)
    real = torch.randn(shape, generator=g)
    imag = torch.randn(shape, generator=g)
    return torch.complex(real, imag).to(device)


def _make_synthetic_sequence(t=4, c=2, h=128, w=64, seed=0, device=DEVICE):
    g = torch.Generator(device='cpu').manual_seed(seed)
    kspace = torch.complex(torch.randn((1, t, c, h, w), generator=g),
                           torch.randn((1, t, c, h, w), generator=g)).to(device)
    mask = torch.ones((1, t, 1, h, w), device=device)
    # every other phase-encode line to have realistic undersampling
    mask[..., ::2] = 0.0
    sens = torch.ones((1, t, c, h, w), dtype=torch.complex64, device=device) / math.sqrt(c)
    return kspace, mask, sens


def _small_model(**overrides):
    kwargs = dict(num_cascades=2, cg_iterations=2, history_length=2, use_chm=True,
                  input_channels=1, output_channels=1, patch_size=8, search_window=5, topk=5,
                  chm_position='bottleneck', share_chm_across_cascades=False, lambda_init=0.1,
                  fft_norm='ortho', chm_heads=4, share_encoder=True)
    kwargs.update(overrides)
    return StreamingCHM(**kwargs).to(DEVICE)


class TestDataAndConfig(unittest.TestCase):
    def test_config_defaults(self):
        import yaml
        with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f)
        m = cfg['model']
        self.assertEqual(m['num_cascades'], 10)
        self.assertEqual(m['cg_iterations'], 3)
        self.assertEqual(m['history_length'], 2)
        self.assertEqual(m['use_chm'], True)
        self.assertEqual(m['input_channels'], 1)
        self.assertEqual(m['output_channels'], 1)
        self.assertEqual(m['patch_size'], 8)
        self.assertEqual(m['search_window'], 5)
        self.assertEqual(m['topk'], 5)
        self.assertEqual(m['chm_position'], 'bottleneck')
        self.assertEqual(m['share_chm_across_cascades'], False)
        self.assertEqual(m['lambda_init'], 0.1)
        self.assertEqual(m['fft_norm'], 'ortho')
        self.assertEqual(m['sampling_type'], 'gro')
        self.assertEqual(cfg['data']['root'], '../data')
        self.assertEqual(cfg['data']['split_seed'], 42)
        self.assertEqual(cfg['data']['split_manifest'], 'splits/split_manifest.json')
        self.assertEqual(cfg['trainer']['lambda_dc'], 0.1)

    @unittest.skipUnless(DATA_FILE.is_file(), 'example data file not present')
    def test_real_h5_shapes_and_fft_consistency(self):
        info = data_check(DATA_FILE)
        self.assertEqual(info['num_frames'], 15)
        self.assertEqual(info['num_coils'], 4)
        self.assertEqual(info['height'], 448)
        self.assertEqual(info['width'], 256)
        self.assertEqual(info['kspace_shape'], (15, 4, 448, 256))
        self.assertEqual(info['target_shape'], (15, 448, 256))
        self.assertLess(info['ifft2c_vs_image_coil_rel_err'], 1e-5)
        self.assertLess(info['rss_vs_image_sos_rel_err'], 1e-5)
        sample = load_volume(DATA_FILE)
        self.assertEqual(sample.kspace.dtype, torch.complex64)
        self.assertEqual(sample.target_mag.dtype, torch.float32)
        self.assertTrue(torch.isfinite(sample.kspace).all())

    def test_gro_mask_is_deterministic(self):
        m1 = generate_gro_mask(4, 64, 128, acceleration=8, seed=7)
        m2 = generate_gro_mask(4, 64, 128, acceleration=8, seed=7)
        self.assertEqual(m1.shape, (4, 1, 64, 128))
        self.assertTrue(torch.equal(m1, m2))
        self.assertEqual(int(m1[0, 0, 0].sum().item()), 128 // 8)
        self.assertFalse(torch.equal(m1[0, 0, 0], m1[1, 0, 0]))

    def test_split_is_volume_level_and_disjoint(self):
        names = [f'vol_{i}.h5' for i in range(20)]
        dummy = ROOT / 'tests' / '_dummy_split'
        # auto split only hashes names, so non-existent dummy paths are fine here
        splits = split_volume_files([dummy / n for n in names], val_fraction=0.2, test_fraction=0.2, seed=3)
        all_paths = [p for s in splits.values() for p in s]
        self.assertEqual(len(all_paths), len(set(all_paths)))
        self.assertEqual({p.name for p in all_paths}, set(names))
        self.assertTrue(all(splits[k] for k in ('train', 'val', 'test')))

    def test_measurements_do_not_depend_on_unmeasured_or_future_data(self):
        if not DATA_FILE.is_file():
            self.skipTest('example data file not present')
        sample = load_volume(DATA_FILE, max_frames=2)
        mask = generate_gro_mask(2, 448, 256, acceleration=8, seed=42).to(DEVICE)
        kspace = sample.kspace.to(DEVICE)
        y, sens = prepare_observed_data(kspace, mask)

        # Perturb unmeasured k-space locations: y and sens must not change.
        k_pert = kspace.clone()
        unmeasured = (mask == 0).expand_as(k_pert) if mask.shape[1] == 1 else ~(mask.bool().expand_as(k_pert))
        k_pert[unmeasured] = k_pert[unmeasured] + 1e3
        y2, sens2 = prepare_observed_data(k_pert, mask)
        self.assertTrue(torch.allclose(y, y2, atol=1e-5, rtol=1e-5))
        self.assertTrue(torch.allclose(sens, sens2, atol=1e-5, rtol=1e-5))

        # Perturb a future frame (frame 1): frame 0 output/measurement/sens stay identical.
        k_future = kspace.clone()
        k_future[1] = k_future[1] * 3.0 + _rand_complex(k_future[1].shape, seed=11)
        y3, sens3 = prepare_observed_data(k_future, mask)
        self.assertTrue(torch.allclose(y3[0], y[0], atol=1e-5, rtol=1e-5))
        self.assertTrue(torch.allclose(sens3[0], sens[0], atol=1e-5, rtol=1e-5))


class TestOperatorsAndCG(unittest.TestCase):
    def test_fft_roundtrip(self):
        x = _rand_complex((2, 37, 23), seed=1)
        self.assertTrue(torch.allclose(ifft2c(fft2c(x)), x, atol=1e-5, rtol=1e-5))

    def test_sense_adjoint_identity(self):
        torch.manual_seed(0)
        b, c, h, w = 2, 3, 37, 23
        x = _rand_complex((b, h, w), seed=2)
        sens = _rand_complex((b, c, h, w), seed=3)
        mask = (torch.rand((b, 1, h, w), generator=torch.Generator().manual_seed(4)) > 0.4).float().to(DEVICE)
        y = _rand_complex((b, c, h, w), seed=5)
        ax = sense_forward(x, sens, mask)
        ahy = sense_adjoint(y, sens, mask)
        lhs = (ax.conj() * y).real.sum()
        rhs = (x.conj() * ahy).real.sum()
        rel = abs(float(lhs - rhs)) / max(abs(float(lhs)), abs(float(rhs)), 1e-8)
        self.assertLess(rel, 1e-5)

    def test_sens_estimation_rss_normalized_and_finite(self):
        torch.manual_seed(0)
        c, h, w = 4, 32, 32
        y = _rand_complex((2, c, h, w), seed=6)
        mask = (torch.rand((2, 1, h, w), generator=torch.Generator().manual_seed(7)) > 0.5).float().to(DEVICE)
        sens = estimate_sens_from_kspace(y * mask, mask, calib_lines=8, smooth_sigma=1.0)
        self.assertEqual(sens.shape, (2, c, h, w))
        self.assertTrue(torch.isfinite(sens).all())
        rss = sens.abs().pow(2).sum(dim=1)
        self.assertLess(float(rss.max()), 1.01)
        self.assertGreater(float(rss.mean()), 0.5)

    def test_cg_matches_analytic_solution(self):
        torch.manual_seed(0)
        b, h, w = 2, 12, 10
        sens = torch.ones((b, 1, h, w), dtype=torch.complex64, device=DEVICE)
        mask = torch.ones((b, 1, h, w), device=DEVICE)
        lam = torch.tensor(0.1, device=DEVICE)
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

    def test_cg_mixed_zero_residual_batch(self):
        torch.manual_seed(1)
        b, h, w = 3, 8, 8
        sens = torch.ones((b, 1, h, w), dtype=torch.complex64, device=DEVICE)
        mask = torch.ones((b, 1, h, w), device=DEVICE)
        lam = torch.tensor(0.2, device=DEVICE)

        def op(v, s=sens, m=mask):
            return sense_adjoint(sense_forward(v, s, m), s, m) + lam * v

        rhs = _rand_complex((b, h, w), seed=10)
        rhs[0] = 0
        x0 = _rand_complex((b, h, w), seed=12)
        x0[0] = 0  # sample 0 has zero initial residual (rhs - A x0 = 0)
        sol = complex_cg(op, rhs, x0=x0, steps=4)
        self.assertTrue(torch.isfinite(sol).all())
        self.assertTrue(torch.equal(sol[0], x0[0]))
        singles = []
        for i in range(b):
            def op_i(v, i=i):
                s, m = sens[i:i + 1], mask[i:i + 1]
                return sense_adjoint(sense_forward(v, s, m), s, m) + lam * v
            singles.append(complex_cg(op_i, rhs[i:i + 1], x0=x0[i:i + 1], steps=4)[0])
        self.assertTrue(torch.allclose(sol, torch.stack(singles, 0), atol=1e-5, rtol=1e-5))

    def test_cg_rejects_non_positive_curvature(self):
        rhs = _rand_complex((2, 4, 4), seed=13)
        x0 = torch.zeros_like(rhs)
        with self.assertRaises(RuntimeError):
            complex_cg(lambda v: -v, rhs, x0, steps=1)


class TestSplitAndPrepare(unittest.TestCase):
    def test_split_filenames_exact_8_1_1_counts_and_reproducibility(self):
        names = [f'vol_{i:04d}.h5' for i in range(155)]
        splits = split_filenames_exact(names, 0.8, 0.1, 0.1, seed=42)
        self.assertEqual({k: len(v) for k, v in splits.items()}, {'train': 124, 'val': 15, 'test': 16})
        all_names = [n for vals in splits.values() for n in vals]
        self.assertEqual(len(all_names), len(set(all_names)))
        self.assertEqual(set(all_names), set(names))
        splits_again = split_filenames_exact(names, 0.8, 0.1, 0.1, seed=42)
        self.assertEqual(splits, splits_again)
        splits_other = split_filenames_exact(names, 0.8, 0.1, 0.1, seed=7)
        self.assertNotEqual(splits, splits_other)
        self.assertEqual({k: len(v) for k, v in splits_other.items()}, {'train': 124, 'val': 15, 'test': 16})

    def test_prepare_dataset_manifest_and_model_ready_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'data'
            root.mkdir()
            for i in range(3):
                _write_synthetic_h5(root / f'vol_{i}.h5', seed=i)
            manifest_path = Path(tmp) / 'splits' / 'split_manifest.json'
            result = prepare_dataset(
                root, manifest_path, train_fraction=0.8, val_fraction=0.1, test_fraction=0.1,
                seed=42, acceleration=4, calib_lines=4, smooth_sigma=1.0,
            )
            self.assertFalse(result['reused'])
            self.assertEqual(result['manifest']['counts'], {'train': 1, 'val': 1, 'test': 1})
            self.assertTrue(manifest_path.is_file())
            for split in ('train', 'val', 'test'):
                self.assertTrue((manifest_path.parent / f'{split}.txt').is_file())
                info = result['report']['input_check'][split]
                self.assertTrue(info['all_finite'])
                self.assertEqual(info['kspace_shape'], [2, 2, 8, 16])
                self.assertEqual(info['mask_shape'], [2, 1, 8, 16])
                self.assertEqual(info['y_shape'], [2, 2, 8, 16])
                self.assertEqual(info['sens_shape'], [2, 2, 8, 16])
            loaded = load_split_manifest(manifest_path, root)
            self.assertEqual(sum(len(v) for v in loaded.values()), 3)
            for split in ('train', 'val', 'test'):
                self.assertTrue(all(p.is_file() for p in loaded[split]))
            reused = prepare_dataset(
                root, manifest_path, acceleration=4, calib_lines=4, smooth_sigma=1.0, seed=42, force=False,
            )
            self.assertTrue(reused['reused'])
            with self.assertRaises(FileNotFoundError):
                load_split_manifest(manifest_path, Path(tmp) / 'missing_root')

    def test_cli_split_uses_manifest(self):
        from streaming_chm.config import resolve_split
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'data'
            root.mkdir()
            for i in range(6):
                _write_synthetic_h5(root / f'vol_{i}.h5', seed=i)
            manifest_path = Path(tmp) / 'splits' / 'split_manifest.json'
            result = prepare_dataset(root, manifest_path, seed=42, acceleration=4, calib_lines=4, smooth_sigma=1.0)
            cfg = {
                'data': {
                    'root': str(root), 'split_manifest': str(manifest_path),
                    'train_files': [], 'val_files': [], 'test_files': [],
                    'train_fraction': 0.8, 'val_fraction': 0.1, 'test_fraction': 0.1,
                },
                'trainer': {'seed': 42},
            }
            splits = resolve_split(cfg)
            expected = result['manifest']['splits']
            for split in ('train', 'val', 'test'):
                self.assertEqual([p.name for p in splits[split]], expected[split])
            cfg['data']['split_manifest'] = str(Path(tmp) / 'missing_manifest.json')
            with self.assertRaises(FileNotFoundError):
                resolve_split(cfg)

    def test_mask_seed_for_volume_reproducible(self):
        a = mask_seed_for_volume(42, 'volume_a', epoch=None)
        self.assertEqual(a, mask_seed_for_volume(42, 'volume_a', epoch=None))
        self.assertNotEqual(a, mask_seed_for_volume(42, 'volume_a', epoch=0))
        self.assertNotEqual(a, mask_seed_for_volume(42, 'volume_b', epoch=None))
        self.assertGreaterEqual(a, 0)


class TestUnetArchitecture(unittest.TestCase):
    def test_encoder_matches_readme_4_2_definition_with_stem(self):
        from streaming_chm.unet import DoubleConvResBlock, SingleChannelDecoder, SingleChannelEncoder
        enc = SingleChannelEncoder().to(DEVICE)
        dec = SingleChannelDecoder().to(DEVICE)
        module_names = [name.lower() for name, _ in enc.named_modules()]
        self.assertTrue(any('stem' in name for name in module_names))

        stem_conv = enc.stem[0]
        down1_conv = enc.down1[0]
        down2_conv = enc.down2[0]
        self.assertEqual((stem_conv.in_channels, stem_conv.out_channels), (1, 16))
        self.assertEqual(tuple(stem_conv.stride), (1, 1))
        self.assertEqual((down1_conv.in_channels, down1_conv.out_channels), (16, 24))
        self.assertEqual(tuple(down1_conv.stride), (2, 2))
        self.assertEqual((down2_conv.in_channels, down2_conv.out_channels), (24, 32))
        self.assertEqual(tuple(down2_conv.stride), (2, 2))
        self.assertEqual(len(enc.backbone), 2)
        for block in enc.backbone:
            self.assertIsInstance(block, DoubleConvResBlock)
            self.assertEqual(block.conv1.in_channels, 32)
            self.assertEqual(block.conv1.out_channels, 32)

        self.assertEqual((dec.up1_conv[0].in_channels, dec.up1_conv[0].out_channels), (32, 24))
        self.assertEqual((dec.fuse1[0].in_channels, dec.fuse1[0].out_channels), (24 + 24, 24))
        self.assertEqual((dec.fuse2[0].in_channels, dec.fuse2[0].out_channels), (24 + 16, 16))
        self.assertEqual((dec.head.in_channels, dec.head.out_channels), (16, 1))

        mag = torch.randn(2, 1, 64, 32, device=DEVICE)
        bottleneck, skips = enc(mag)
        self.assertEqual(bottleneck.shape, (2, 32, 16, 8))
        self.assertEqual(skips[0].shape, (2, 16, 64, 32))
        self.assertEqual(skips[1].shape, (2, 24, 32, 16))
        delta_mag = dec(bottleneck, skips)
        self.assertEqual(delta_mag.shape, (2, 1, 64, 32))

        model = _small_model()
        self.assertEqual(model.BOTTLENECK_CHANNELS, 32)
        self.assertEqual(model.chms[0].dim, 32)


class TestCHM(unittest.TestCase):
    def test_local_window_topk_and_masking(self):
        torch.manual_seed(0)
        chm = CausalHistoryModel(dim=32, patch_size=8, search_window=5, topk=5, history_length=2,
                                 num_heads=4).to(DEVICE)
        chm.eval()
        current = torch.randn(1, 32, 64, 64, device=DEVICE)
        hist = [torch.randn(1, 32, 64, 64, device=DEVICE), torch.randn(1, 32, 64, 64, device=DEVICE)]
        with torch.no_grad():
            out, info = chm(current, hist, return_attn=True)
        self.assertEqual(out.shape, current.shape)
        self.assertTrue(torch.isfinite(out).all())
        wm = info['window_mask'].expand_as(info['weights'][0])
        self.assertEqual(info['grid'], (8, 8))
        for weights, top_idx in zip(info['weights'], info['topk_indices']):
            nonzero = (weights > 0).sum(dim=-1)
            self.assertEqual(int(nonzero.min().item()), 5)
            self.assertEqual(int(nonzero.max().item()), 5)
            self.assertTrue(torch.allclose(weights.sum(dim=-1), torch.ones_like(weights.sum(dim=-1)), atol=1e-5))
            self.assertTrue((weights[~wm] == 0).all())
            # every selected top-k index lies inside the 5x5 local window
            window_for_indices = info['window_mask'].expand(
                top_idx.shape[0], top_idx.shape[1], -1, -1).gather(-1, top_idx)  # [B, heads, N, k]
            self.assertTrue(bool(window_for_indices.all()))
            # each row has at most 25 valid candidates (5x5) and at least 9 at a corner
            counts = info['window_mask'].sum(dim=-1)
            self.assertLessEqual(int(counts.max().item()), 25)
            self.assertGreaterEqual(int(counts.min().item()), 9)
        # The forward path computes similarity only against gathered W^2=25 candidates,
        # not against all N patches.
        self.assertEqual(info['num_candidates'], 25)
        self.assertEqual(info['local_sim'][0].shape, (1, 4, 64, 25))
        self.assertEqual(info['candidate_valid'].shape, (64, 25))
        self.assertTrue(bool(info['candidate_valid'].any(dim=-1).all()))

    def test_local_gather_matches_full_masked_reference(self):
        from streaming_chm.chm import _patchify, _unpatchify
        torch.manual_seed(3)
        dim, p, heads, topk = 32, 8, 4, 5
        state_align = CausalHistoryModel(
            dim=dim, patch_size=p, search_window=5, topk=topk, history_length=2,
            num_heads=heads, use_fhr=False,
        ).state_align
        state_align = state_align.to(DEVICE)
        state_align.eval()
        # 4x4 patch grid (N=16) so a full N x N reference is small enough for comparison
        current = torch.randn(1, dim, 32, 32, device=DEVICE)
        history = [torch.randn(1, dim, 32, 32, device=DEVICE) for _ in range(2)]
        with torch.no_grad():
            aligned, info = state_align(current, history, return_attn=True)
        hp, wp = 4, 4
        num_patches = hp * wp
        self.assertEqual(info['local_sim'][0].shape, (1, heads, num_patches, 25))
        q_tok, _ = _patchify(state_align.q_proj(current), p, heads)
        window_mask = state_align.local_window_mask(hp, wp, current.device).view(1, 1, num_patches, num_patches)
        for i, h_feat in enumerate(history):
            k_tok, _ = _patchify(state_align.k_proj(h_feat), p, heads)
            v_tok, _ = _patchify(state_align.v_proj(h_feat), p, heads)
            sim_full = torch.matmul(q_tok, k_tok.transpose(-2, -1)) / math.sqrt(q_tok.shape[-1])
            sim_full = sim_full.masked_fill(~window_mask, float('-inf'))
            top_scores, top_idx = torch.topk(sim_full, k=min(topk, num_patches), dim=-1)
            weights = torch.softmax(top_scores, dim=-1)
            full_weights = torch.zeros_like(sim_full).scatter(-1, top_idx, weights)
            ref_map = _unpatchify(torch.matmul(full_weights, v_tok), p, dim, hp, wp)
            self.assertTrue(torch.allclose(aligned[i], ref_map, atol=1e-5, rtol=1e-5))

    def test_border_fewer_candidates_than_topk(self):
        torch.manual_seed(1)
        chm = CausalHistoryModel(dim=32, patch_size=8, search_window=5, topk=5, history_length=1,
                                 num_heads=4, use_fhr=False).to(DEVICE)
        # 2x2 patch grid -> only 4 valid candidates, fewer than topk=5
        current = torch.randn(1, 32, 16, 16, device=DEVICE)
        hist = [torch.randn(1, 32, 16, 16, device=DEVICE)]
        with torch.no_grad():
            out, info = chm(current, hist, return_attn=True)
        self.assertTrue(torch.isfinite(out).all())
        nonzero = (info['weights'][0] > 0).sum(dim=-1)
        self.assertEqual(int(nonzero.max().item()), 4)
        self.assertEqual(out.shape, current.shape)

    def test_locality_perturbing_outside_window_does_not_affect_query(self):
        torch.manual_seed(2)
        chm = CausalHistoryModel(dim=32, patch_size=8, search_window=5, topk=5, history_length=1,
                                 num_heads=1, use_fhr=False).to(DEVICE)
        chm.eval()
        current = torch.randn(1, 32, 64, 64, device=DEVICE)
        hist = torch.randn(1, 32, 64, 64, device=DEVICE)
        with torch.no_grad():
            aligned_a, _ = chm.state_align(current, [hist], return_attn=True)
            # perturb history patch (0,0), which is outside the 5x5 window of query patch (4,4)
            hist_out = hist.clone()
            hist_out[:, :, 0:8, 0:8] += 5.0
            aligned_b, _ = chm.state_align(current, [hist_out], return_attn=True)
            # query patch (4,4) -> spatial block rows 32:40, cols 32:40
            qblock = (slice(None), slice(None), slice(32, 40), slice(32, 40))
            self.assertTrue(torch.allclose(aligned_a[0][qblock], aligned_b[0][qblock], atol=1e-5))
            # query patch (0,0) must see the change
            origin = (slice(None), slice(None), slice(0, 8), slice(0, 8))
            self.assertFalse(torch.allclose(aligned_a[0][origin], aligned_b[0][origin], atol=1e-5))

            # perturb a visible candidate (center patch (4,4)): output at query (4,4) changes
            hist_in = hist.clone()
            hist_in[:, :, 32:40, 32:40] += 5.0
            aligned_c, _ = chm.state_align(current, [hist_in], return_attn=True)
            self.assertFalse(torch.allclose(aligned_a[0][qblock], aligned_c[0][qblock], atol=1e-5))

    def test_empty_history_bypass_and_bad_patch_size(self):
        chm = CausalHistoryModel(dim=32, patch_size=8).to(DEVICE)
        x = torch.randn(1, 32, 32, 32, device=DEVICE)
        out = chm(x, [])
        self.assertTrue(torch.equal(out, x))
        with self.assertRaises(ValueError):
            chm(torch.randn(1, 32, 28, 28, device=DEVICE), [torch.randn(1, 32, 28, 28, device=DEVICE)])

    def test_chm_parameters_are_independent_per_cascade(self):
        model = _small_model(num_cascades=3, use_chm=True)
        self.assertIsNotNone(model.chms)
        self.assertEqual(len(model.chms), 3)
        param_ids = [{id(p) for p in chm.parameters()} for chm in model.chms]
        self.assertEqual(param_ids[0] & param_ids[1], set())
        self.assertEqual(param_ids[0] & param_ids[2], set())
        self.assertEqual(param_ids[1] & param_ids[2], set())
        # every CHM has its own Q/K/V projections and router temperature / out_proj
        for chm in model.chms:
            self.assertIsNotNone(chm.state_align)
            self.assertEqual(chm.state_align.q_proj.weight.shape[0], 32)
            self.assertIsNotNone(chm.router)
            self.assertEqual(chm.router.temperature.numel(), model.chm_heads)

    def test_forbidden_config_raises(self):
        with self.assertRaises(ValueError):
            StreamingCHM(share_chm_across_cascades=True)
        with self.assertRaises(ValueError):
            StreamingCHM(input_channels=2)
        with self.assertRaises(ValueError):
            StreamingCHM(output_channels=2)
        with self.assertRaises(ValueError):
            StreamingCHM(chm_position='decoder')


class TestStreamingBehaviour(unittest.TestCase):
    def test_fifo_rules_update_once_and_detach(self):
        model = _small_model(num_cascades=2, history_length=2).to(DEVICE)
        kspace, mask, sens = _make_synthetic_sequence(t=5, h=128, w=64)
        y = kspace * mask
        state = StreamingState(capacity=model.history_length, sequence_id=0)
        expected_ids = {0: [0], 1: [0, 1], 2: [1, 2], 3: [2, 3], 4: [3, 4]}
        for t in range(5):
            x_t, state = model.step(y[:, t], mask[:, t], sens[:, t], state=state, frame_id=t, valid=True,
                                    sequence_id=0)
            self.assertEqual(len(state.items), min(t + 1, 2))
            self.assertEqual([it.frame_id for it in state.items], expected_ids[t])
            self.assertEqual(len(state.items[0].features), 2)
            for item in state.items:
                self.assertEqual(len(item.features), model.num_cascades)
                for feat in item.features:
                    self.assertFalse(feat.requires_grad)
                    self.assertEqual(feat.shape, (1, 32, 32, 16))
        # invalid frames never enter the FIFO
        before_items = [it.frame_id for it in state.items]
        _, state2 = model.step(y[:, 0], mask[:, 0], sens[:, 0], state=state, frame_id=5, valid=False, sequence_id=0)
        self.assertEqual([it.frame_id for it in state2.items], before_items)

    def test_invalid_frames_in_forward_sequence(self):
        model = _small_model().eval()
        kspace, mask, sens = _make_synthetic_sequence(t=4, h=128, w=64)
        y = kspace * mask
        valid = torch.tensor([[True, False, True, True]])
        with torch.no_grad():
            out_valid = model.forward_sequence(y, mask, sens, sequence_id=0, valid_mask=valid)
            # reference: valid frames processed in order without the invalid frame
            y_compact = torch.cat([y[:, 0:1], y[:, 2:4]], dim=1)
            mask_compact = torch.cat([mask[:, 0:1], mask[:, 2:4]], dim=1)
            sens_compact = torch.cat([sens[:, 0:1], sens[:, 2:4]], dim=1)
            out_compact = model.forward_sequence(y_compact, mask_compact, sens_compact, sequence_id=0)
        self.assertEqual(out_valid.shape, (1, 4, 128, 64))
        self.assertTrue(torch.isfinite(out_valid).all())
        self.assertTrue(torch.allclose(out_valid[:, 0], out_compact[:, 0], atol=1e-5, rtol=1e-5))
        self.assertTrue(torch.allclose(out_valid[:, 2:4], out_compact[:, 1:3], atol=1e-5, rtol=1e-5))

    def test_step_equals_forward_sequence(self):
        model = _small_model().eval()
        kspace, mask, sens = _make_synthetic_sequence(t=4, h=128, w=64)
        y = kspace * mask
        with torch.no_grad():
            seq = model.forward_sequence(y, mask, sens, sequence_id=3)
            state = StreamingState(capacity=model.history_length, sequence_id=3)
            frames = []
            for t in range(4):
                x_t, state = model.step(y[:, t], mask[:, t], sens[:, t], state=state, frame_id=t, valid=True,
                                        sequence_id=3)
                frames.append(x_t)
            manual = torch.stack(frames, dim=1)
        self.assertTrue(torch.allclose(seq, manual, atol=1e-5, rtol=1e-5))

    def test_causality_future_perturbation_and_preprocessing(self):
        model = _small_model().eval()
        torch.manual_seed(5)
        t, c, h, w = 3, 2, 64, 32
        full_k = _rand_complex((1, t, c, h, w), seed=20)
        mask = generate_gro_mask(t, h, w, acceleration=4, seed=99).unsqueeze(0).to(DEVICE)
        y, sens = prepare_observed_data(full_k, mask)
        with torch.no_grad():
            out_a = model.forward_sequence(y, mask, sens, sequence_id=7)
            # perturb future frame t=2 raw input and recompute preprocessing from scratch
            full_k2 = full_k.clone()
            full_k2[:, 2] = full_k2[:, 2] * -2.5 + _rand_complex(full_k2[:, 2].shape, seed=21)
            y2, sens2 = prepare_observed_data(full_k2, mask)
            out_b = model.forward_sequence(y2, mask, sens2, sequence_id=7)
        self.assertTrue(torch.allclose(out_a[:, :2], out_b[:, :2], atol=1e-5, rtol=1e-5))
        self.assertFalse(torch.allclose(out_a[:, 2], out_b[:, 2], atol=1e-5, rtol=1e-5))

    def test_state_clears_on_sequence_switch_and_reset(self):
        model = _small_model().eval()
        kspace_a, mask_a, sens_a = _make_synthetic_sequence(t=3, h=128, w=64, seed=30)
        kspace_b, mask_b, sens_b = _make_synthetic_sequence(t=3, h=128, w=64, seed=31)
        y_a, y_b = kspace_a * mask_a, kspace_b * mask_b
        with torch.no_grad():
            # build history for sequence 0
            state = StreamingState(capacity=model.history_length, sequence_id=None)
            for t in range(2):
                _, state = model.step(y_a[:, t], mask_a[:, t], sens_a[:, t], state=state, frame_id=t,
                                      valid=True, sequence_id=0)
            self.assertEqual(len(state.items), 2)
            # switch sequence id -> old items are dropped before processing frame 0 of seq 1
            x_switched, state_sw = model.step(y_b[:, 0], mask_b[:, 0], sens_b[:, 0], state=state, frame_id=0,
                                              valid=True, sequence_id=1)
            x_fresh, state_fr = model.step(y_b[:, 0], mask_b[:, 0], sens_b[:, 0], state=None, frame_id=0,
                                           valid=True, sequence_id=1)
            self.assertTrue(torch.allclose(x_switched, x_fresh, atol=1e-5, rtol=1e-5))
            self.assertEqual([it.frame_id for it in state_sw.items], [0])

            # forward_sequence calls do not leak state across volumes
            out_b1 = model.forward_sequence(y_b, mask_b, sens_b, sequence_id=1)
            _ = model.forward_sequence(y_a, mask_a, sens_a, sequence_id=0)
            out_b2 = model.forward_sequence(y_b, mask_b, sens_b, sequence_id=1)
            self.assertTrue(torch.allclose(out_b1, out_b2, atol=1e-5, rtol=1e-5))

    def test_use_chm_false_ignores_history(self):
        model = _small_model(use_chm=False).eval()
        self.assertIsNone(model.chms)
        kspace, mask, sens = _make_synthetic_sequence(t=2, h=128, w=64)
        y = kspace * mask
        with torch.no_grad():
            out_seq = model.forward_sequence(y, mask, sens, sequence_id=0)
            # frame 1 with no state must equal frame 1 with history (CHM disabled)
            state = StreamingState(capacity=model.history_length, sequence_id=0)
            _, state = model.step(y[:, 0], mask[:, 0], sens[:, 0], state=state, frame_id=0, valid=True, sequence_id=0)
            x_with_hist, _ = model.step(y[:, 1], mask[:, 1], sens[:, 1], state=state, frame_id=1, valid=True,
                                        sequence_id=0)
            x_no_hist, _ = model.step(y[:, 1], mask[:, 1], sens[:, 1], state=None, frame_id=1, valid=True,
                                      sequence_id=0)
        self.assertTrue(torch.allclose(x_with_hist, x_no_hist, atol=1e-6))
        self.assertTrue(torch.allclose(out_seq[:, 1], x_no_hist, atol=1e-5))


class TestTrainabilityAndIntegration(unittest.TestCase):
    def test_gradients_flow_after_three_frames_and_history_is_detached(self):
        model = _small_model(num_cascades=2, history_length=2).to(DEVICE)
        model.train()
        kspace, mask, sens = _make_synthetic_sequence(t=3, h=128, w=64, seed=40)
        y = kspace * mask
        target = _rand_complex((1, 3, 128, 64), seed=41).abs()

        state = StreamingState(capacity=model.history_length, sequence_id=0)
        losses = []
        for t in range(3):
            x_t, state = model.step(y[:, t], mask[:, t], sens[:, t], state=state, frame_id=t, valid=True,
                                    sequence_id=0)
            loss = per_frame_magnitude_l1(x_t, target[:, t], normalize=True).mean()
            losses.append(loss)
        total = torch.stack(losses).mean()
        total.backward()

        # history cache must not keep a graph
        for item in state.items:
            for feat in item.features:
                self.assertFalse(feat.requires_grad)
                self.assertIsNone(feat.grad_fn)

        # lambda weights initialized near 0.1 and positive
        lambdas = model.dc_weights()
        for lam in lambdas:
            self.assertAlmostEqual(float(lam.detach().cpu()), 0.1, delta=1e-4)
            self.assertGreater(float(lam.detach().cpu()), 0.0)

        # gradients for encoder, all decoders, all CHMs and all rho_k parameters
        for name, p in model.named_parameters():
            self.assertIsNotNone(p.grad, f'missing gradient for {name}')
            self.assertTrue(torch.isfinite(p.grad).all(), f'non-finite gradient for {name}')
        for idx, chm in enumerate(model.chms):
            grad_norm = sum(float(p.grad.abs().sum()) for p in chm.parameters() if p.grad is not None)
            self.assertGreater(grad_norm, 0.0, f'CHM {idx} received zero gradient')
        for idx, dec in enumerate(model.decoders):
            grad_norm = sum(float(p.grad.abs().sum()) for p in dec.parameters() if p.grad is not None)
            self.assertGreater(grad_norm, 0.0, f'decoder {idx} received zero gradient')
        for rho in model.rho:
            self.assertIsNotNone(rho.grad)
            self.assertGreater(float(rho.grad.abs().sum()), 0.0)

    def test_combined_loss_formula_gradients_and_valid_mask(self):
        t, c, h, w = 3, 2, 32, 16
        kspace, mask, sens = _make_synthetic_sequence(t=t, c=c, h=h, w=w, seed=70)
        y = kspace * mask
        target = _rand_complex((1, t, h, w), seed=71).abs()
        x = _rand_complex((1, t, h, w), seed=72)
        lambda_dc = 0.25

        pred = x.clone().requires_grad_(True)
        parts = streaming_chm_loss(
            pred, target, y, mask, sens, normalize_for_loss=True, lambda_dc=lambda_dc, fft_norm='ortho',
        )
        self.assertEqual(set(parts), {'mag_loss', 'dc_loss', 'weighted_dc_loss', 'total_loss'})
        for name, value in parts.items():
            self.assertTrue(value.requires_grad, f'{name} must stay connected to the graph')
            self.assertTrue(torch.isfinite(value))
        self.assertAlmostEqual(
            float(parts['weighted_dc_loss'].detach()), lambda_dc * float(parts['dc_loss'].detach()), places=6,
        )
        self.assertAlmostEqual(
            float(parts['total_loss'].detach()),
            float(parts['mag_loss'].detach()) + float(parts['weighted_dc_loss'].detach()), places=6,
        )
        parts['total_loss'].backward()
        self.assertIsNotNone(pred.grad)
        total_grad = pred.grad.detach().clone()
        self.assertGreater(float(pred.grad.abs().sum()), 0.0)

        pred_mag = x.clone().requires_grad_(True)
        mag_ref = magnitude_l1_loss(pred_mag, target, normalize=True)
        mag_ref.backward()

        pred_dc = x.clone().requires_grad_(True)
        dc_ref, _, _ = kspace_residual_terms(pred_dc, y, mask, sens, fft_norm='ortho')
        dc_ref.backward()
        self.assertGreater(float(pred_dc.grad.abs().sum()), 0.0)
        expected_grad = pred_mag.grad + lambda_dc * pred_dc.grad
        self.assertTrue(torch.allclose(total_grad, expected_grad, atol=1e-5, rtol=1e-4))

        valid = torch.tensor([[True, True, False]])
        pred_valid = x.clone().requires_grad_(True)
        parts_valid = streaming_chm_loss(
            pred_valid, target, y, mask, sens, valid_mask=valid, lambda_dc=lambda_dc, fft_norm='ortho',
        )
        parts_valid['total_loss'].backward()
        self.assertTrue(torch.allclose(pred_valid.grad[0, 2], torch.zeros_like(pred_valid.grad[0, 2])))

        pred_sub = x[:, :2].clone().requires_grad_(True)
        parts_sub = streaming_chm_loss(
            pred_sub, target[:, :2], y[:, :2], mask[:, :2], sens[:, :2], lambda_dc=lambda_dc, fft_norm='ortho',
        )
        self.assertTrue(torch.allclose(parts_valid['total_loss'].detach(), parts_sub['total_loss'].detach(), atol=1e-6))

    def test_loss_and_kspace_residual_shapes_and_finite(self):
        model = _small_model().eval()
        kspace, mask, sens = _make_synthetic_sequence(t=3, h=128, w=64)
        y = kspace * mask
        valid = torch.tensor([[True, True, False]])
        with torch.no_grad():
            out = model.forward_sequence(y, mask, sens, valid_mask=valid)
            target = _rand_complex(out.shape, seed=50).abs()
            loss = magnitude_l1_loss(out, target, valid_mask=valid, normalize=True)
            ratio, diff_sq, y_sq = kspace_residual_terms(out, y, mask, sens, valid_mask=valid)
            metrics = summarize_metrics(out, target, valid_mask=valid)
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(ratio))
        self.assertEqual(diff_sq.shape, (1, 3))
        self.assertEqual(float(diff_sq[0, 2]), 0.0)
        self.assertEqual(set(metrics), {'mag_l1', 'psnr', 'ssim', 'nrmse'})
        for v in metrics.values():
            self.assertTrue(math.isfinite(v))

    @unittest.skipUnless(DATA_FILE.is_file(), 'example data file not present')
    def test_real_sample_full_sequence_pipeline(self):
        model = _small_model(num_cascades=2, cg_iterations=2, history_length=2).eval()
        sample = load_volume(DATA_FILE)  # full 15 frames, 448x256, 4 coils
        t, c, h, w = sample.kspace.shape
        self.assertEqual((t, c, h, w), (15, 4, 448, 256))
        mask = generate_gro_mask(t, h, w, acceleration=8, seed=123).to(DEVICE)
        kspace = sample.kspace.to(DEVICE)
        target = sample.target_mag.to(DEVICE)
        y, sens = prepare_observed_data(kspace, mask)
        with torch.no_grad():
            # single frame shape as required: U-Net input [B,1,H,W], output [B,H,W]
            x0, state = model.step(y[0:1], mask[0:1], sens[0:1], state=None, frame_id=0, valid=True, sequence_id=0)
            self.assertEqual(x0.shape, (1, 448, 256))
            self.assertTrue(torch.isfinite(x0).all())
            self.assertEqual(len(state.items), 1)
            out = model.forward_sequence(y.unsqueeze(0), mask.unsqueeze(0), sens.unsqueeze(0), sequence_id=0)
        self.assertEqual(out.shape, (1, 15, 448, 256))
        self.assertTrue(torch.isfinite(out).all())
        metrics = summarize_metrics(out, target.unsqueeze(0))
        ratio, _, _ = kspace_residual_terms(out, y.unsqueeze(0), mask.unsqueeze(0), sens.unsqueeze(0))
        self.assertTrue(math.isfinite(ratio.item()))
        for v in metrics.values():
            self.assertTrue(math.isfinite(v))


if __name__ == '__main__':
    unittest.main(verbosity=2)
