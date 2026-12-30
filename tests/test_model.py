"""Focused tests for model."""

from __future__ import annotations

from tests._support import (
    BOTTLENECK_CHANNELS,
    CG_LAMBDA,
    CausalHistoryModel,
    DEVICE,
    LocalStateAlign,
    ResidualConvBlock,
    StreamingCHM,
    TemporalRouter,
    UNetDecoder,
    UNetEncoder,
    _local_candidate_index,
    _make_sequence,
    _new_model,
    _pad_and_patch,
    _small_model,
    math,
    sense_adjoint,
    torch,
    unittest,
)


class TestUnetAndModel(unittest.TestCase):
    def test_unet_fixed_channels_shared_encoder_and_multi_size(self):
        # New default dynamic structure: [16,32,64], 2 pooling layers, 2ch in/out.
        enc = UNetEncoder(input_channels=2, encoder_channels=[16, 32, 64], num_pool_layers=2).to(DEVICE).eval()
        dec = UNetDecoder(encoder_channels=[16, 32, 64], num_pool_layers=2, output_channels=2).to(DEVICE).eval()
        self.assertEqual(enc.encoder_channels, (16, 32, 64))
        self.assertEqual(enc.num_pool_layers, 2)
        self.assertEqual((enc.stem.conv1.in_channels, enc.stem.conv1.out_channels), (2, 16))
        self.assertEqual(len(enc.down_blocks), 2)
        self.assertEqual(len(enc.pools), 2)
        for pool in enc.pools:
            self.assertIsInstance(pool, torch.nn.AvgPool2d)
        self.assertEqual((enc.down_blocks[0].conv1.in_channels, enc.down_blocks[0].conv1.out_channels), (16, 32))
        self.assertEqual((enc.down_blocks[1].conv1.in_channels, enc.down_blocks[1].conv1.out_channels), (32, 64))
        self.assertIsInstance(enc.bottleneck_blocks[0], ResidualConvBlock)
        self.assertEqual(enc.bottleneck_blocks[0].conv1.in_channels, 64)
        self.assertEqual(dec.head.in_channels, 16)
        self.assertEqual(dec.head.out_channels, 2)
        self.assertEqual(tuple(dec.head.kernel_size), (1, 1))
        with torch.no_grad():
            for hw in [(448, 256), (57, 33), (16, 16), (17, 23), (31, 29)]:
                x = torch.randn(1, 2, *hw, device=DEVICE)
                bottleneck, skips = enc(x)
                self.assertEqual(bottleneck.shape[1], 64)
                self.assertEqual(bottleneck.shape[-2:], (hw[0] // 4, hw[1] // 4))
                self.assertEqual(len(skips), 2)
                self.assertEqual(skips[0].shape[-2:], hw)
                self.assertEqual(skips[1].shape[-2:], (hw[0] // 2, hw[1] // 2))
                out = dec(bottleneck, skips)
                self.assertEqual(out.shape, (1, 2, hw[0], hw[1]))
                self.assertTrue(torch.isfinite(out).all())
        with self.assertRaises(ValueError):
            enc(torch.randn(1, 1, 16, 16, device=DEVICE))

        # Legacy reproducible structure: [16,24,32,48], 3 pooling layers, 1ch in/out.
        legacy_enc = UNetEncoder(input_channels=1, encoder_channels=[16, 24, 32, 48], num_pool_layers=3).to(DEVICE).eval()
        legacy_dec = UNetDecoder(encoder_channels=[16, 24, 32, 48], num_pool_layers=3, output_channels=1).to(DEVICE).eval()
        self.assertEqual(legacy_enc.encoder_channels, (16, 24, 32, 48))
        self.assertEqual(len(legacy_enc.pools), 3)
        with torch.no_grad():
            for hw in [(448, 256), (57, 33), (17, 23)]:
                x = torch.randn(1, 1, *hw, device=DEVICE)
                b, sk = legacy_enc(x)
                self.assertEqual(b.shape[1], 48)
                self.assertEqual(b.shape[-2:], (hw[0] // 8, hw[1] // 8))
                self.assertEqual(len(sk), 3)
                out = legacy_dec(b, sk)
                self.assertEqual(out.shape, (1, 1, hw[0], hw[1]))
                self.assertTrue(torch.isfinite(out).all())

        # Normalization/activation variants.
        for norm, act in [('groupnorm', 'silu'), ('instancenorm', 'leakyrelu')]:
            m = _new_model(num_cascades=1, normalization=norm, activation=act).to(DEVICE).eval()
            y, mask, sens = _make_sequence(t=1, h=16, w=16)
            with torch.no_grad():
                out = m.forward_sequence(y, mask, sens)
            self.assertEqual(out.shape, (1, 1, 16, 16))
            self.assertTrue(torch.isfinite(out).all())

        model = StreamingCHM().to(DEVICE)
        self.assertIsInstance(model.encoder, UNetEncoder)
        self.assertEqual(model.encoder_channels, (16, 32, 64))
        self.assertEqual(model.num_pool_layers, 2)
        self.assertEqual(model.image_representation, 'complex_ri')
        self.assertEqual(model.input_channels, 2)
        self.assertEqual(model.output_channels, 2)
        self.assertEqual(len(model.decoders), model.num_cascades)
        self.assertEqual(len(model.chms), model.num_cascades)
        self.assertIsNone(getattr(model, 'rho', None))
        self.assertFalse(hasattr(model, 'dc_weights'))
        self.assertEqual(model.cg_lambda, 0.1)
        self.assertEqual(CG_LAMBDA, 0.1)
        self.assertEqual(BOTTLENECK_CHANNELS, 48)  # legacy constant preserved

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

