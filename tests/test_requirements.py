"""Focused tests for requirements."""

from __future__ import annotations

from tests._support import (
    CG_LAMBDA,
    CHECKPOINT_FORMAT,
    CONFIG_FILE,
    CausalHistoryModel,
    DATA_DEFAULTS,
    DATA_FILE,
    DEVICE,
    HFEN_FILTER_SPEC,
    LocalStateAlign,
    Path,
    ROOT,
    TemporalRouter,
    _make_sequence,
    _masked_softmax,
    _new_model,
    _rand_complex,
    _select_candidates,
    _small_model,
    _write_consistent_h5,
    build_model,
    data_check,
    generate_gro_mask,
    gradient_l1_loss,
    hfen_index,
    io,
    json,
    load_checkpoint,
    load_config,
    load_volume,
    magnitude_l1_loss,
    math,
    per_frame_dc_loss,
    per_frame_gradient_l1,
    per_frame_metrics,
    prepare_dataset,
    prepare_observed_data,
    redirect_stdout,
    run_evaluate,
    run_train,
    sense_adjoint,
    ssim_loss,
    streaming_chm_loss,
    tempfile,
    torch,
    unittest,
    validate_config,
)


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
        mask = generate_gro_mask(2, 448, 256, acceleration=8, seed=123, sampling_mode='gro').to(DEVICE)
        y, sens = prepare_observed_data(sample.kspace.to(DEVICE), mask, calib_lines=16, smooth_sigma=2.0)
        model = _small_model(num_cascades=1, cg_iterations=1, history_length=1).eval()
        with torch.no_grad():
            out = model.forward_sequence(
                y.unsqueeze(0), mask.unsqueeze(0), sens.unsqueeze(0), sequence_id=0,
            )
        self.assertEqual(out.shape, (1, 2, 448, 256))
        self.assertTrue(torch.isfinite(out).all())


class TestNewRequirements(unittest.TestCase):
    def _identity_proj(self, module, dim):
        with torch.no_grad():
            eye = torch.eye(dim, device=module.weight.device, dtype=module.weight.dtype).view(dim, dim, 1, 1)
            module.weight.copy_(eye)
            if getattr(module, 'bias', None) is not None:
                module.bias.zero_()

    def test_complex_ri_roundtrip_shared_scale_and_zero_residual(self):
        model = _new_model(num_cascades=1, cg_iterations=0, patch_chunk_size=None).eval()
        for dec in model.decoders:
            torch.nn.init.zeros_(dec.head.weight)
            torch.nn.init.zeros_(dec.head.bias)
        y, mask, sens = _make_sequence(t=1, c=2, h=16, w=16, seed=11)
        y0, m0, s0 = y[:, 0], mask[:, 0], sens[:, 0]
        captured = []
        orig = model.encoder.forward

        def wrapped(inp):
            captured.append(inp.detach().clone())
            return orig(inp)

        model.encoder.forward = wrapped
        with torch.no_grad():
            x_out, _ = model.step(y0, m0, s0, state=None, frame_id=0, valid=True, sequence_id=0)
        ahy = sense_adjoint(y0, s0, m0, norm='ortho')
        self.assertTrue(torch.allclose(x_out, ahy, atol=1e-6, rtol=1e-5))
        self.assertEqual(len(captured), 1)
        scale = ahy.abs().square().mean(dim=(-2, -1), keepdim=True).sqrt().clamp_min(1e-6)
        x_norm = ahy / scale
        expected = torch.stack([x_norm.real, x_norm.imag], dim=1)
        self.assertEqual(captured[0].shape, (1, 2, 16, 16))
        self.assertTrue(torch.allclose(captured[0], expected, atol=1e-5, rtol=1e-5))
        # explicit helper: same scale shared by real and imaginary channels
        test_scale = torch.tensor([[[[0.5]]]], device=DEVICE)
        xi = torch.complex(torch.full((1, 4, 4), 2.0, device=DEVICE),
                           torch.full((1, 4, 4), -1.0, device=DEVICE))
        inp = model._build_encoder_input(xi, test_scale)
        self.assertTrue(torch.allclose(inp[:, 0], torch.full((1, 4, 4), 4.0, device=DEVICE)))
        self.assertTrue(torch.allclose(inp[:, 1], torch.full((1, 4, 4), -2.0, device=DEVICE)))

    def test_magnitude_and_complex_ri_forward_and_fifo_representation(self):
        # magnitude legacy forward
        mag_model = _small_model(num_cascades=1, cg_iterations=1).eval()
        y, mask, sens = _make_sequence(t=2, c=2, h=16, w=16, seed=12)
        with torch.no_grad():
            out_mag = mag_model.forward_sequence(y, mask, sens)
        self.assertEqual(out_mag.shape, (1, 2, 16, 16))
        self.assertEqual(out_mag.dtype, torch.complex64)
        self.assertTrue(torch.isfinite(out_mag).all())

        # complex_ri forward and FIFO write uses final CG output with 2ch normalized encoding
        model = _new_model(num_cascades=1, cg_iterations=1, patch_chunk_size=None).eval()
        captured_fwd = []
        captured_hist = []
        orig_fwd = model.encoder.forward
        orig_hist = model.encoder.encode_bottleneck

        def fwd(inp):
            captured_fwd.append(inp.detach().clone())
            return orig_fwd(inp)

        def hist(inp):
            captured_hist.append(inp.detach().clone())
            return orig_hist(inp)

        model.encoder.forward = fwd
        model.encoder.encode_bottleneck = hist
        y1, m1, s1 = _make_sequence(t=1, c=2, h=16, w=16, seed=13)
        with torch.no_grad():
            x_final, state = model.step(y1[:, 0], m1[:, 0], s1[:, 0], state=None, frame_id=0)
        self.assertEqual(len(captured_hist), 1)
        self.assertEqual(captured_hist[0].shape, (1, 2, 16, 16))
        ahy = sense_adjoint(y1[:, 0], s1[:, 0], m1[:, 0], norm='ortho')
        scale = ahy.abs().square().mean(dim=(-2, -1), keepdim=True).sqrt().clamp_min(1e-6)
        expected_hist = model._build_encoder_input(x_final.detach(), scale)
        self.assertTrue(torch.allclose(captured_hist[0], expected_hist, atol=1e-5, rtol=1e-5))
        self.assertFalse(torch.allclose(captured_fwd[0], captured_hist[0], atol=1e-6))
        self.assertEqual(state.histories[0][0].feature.shape, (64, 4, 4))  # 16/4 = 4
        with torch.no_grad():
            expected_feat = orig_hist(expected_hist)
        self.assertTrue(torch.allclose(state.histories[0][0].feature, expected_feat[0], atol=1e-5))

        # magnitude FIFO representation remains single-channel magnitude / scale
        mag_cap = []
        orig_mag_hist = mag_model.encoder.encode_bottleneck

        def mag_hist(inp):
            mag_cap.append(inp.detach().clone())
            return orig_mag_hist(inp)

        mag_model.encoder.encode_bottleneck = mag_hist
        with torch.no_grad():
            xm, stm = mag_model.step(y[:, 0], mask[:, 0], sens[:, 0], state=None, frame_id=0)
        self.assertEqual(len(mag_cap), 1)
        self.assertEqual(mag_cap[0].shape, (1, 1, 16, 16))
        self.assertEqual(stm.histories[0][0].feature.shape, (48, 2, 2))  # 16/8 = 2

    def test_dynamic_candidate_counts_cosine_and_padding(self):
        def count_for(vals, threshold=0.6, margin=0.1, max_candidates=4, mode='adaptive_threshold'):
            sim = torch.tensor(vals, dtype=torch.float32, device=DEVICE).view(1, 1, -1)
            valid = torch.ones_like(sim, dtype=torch.bool)
            _, _, sv = _select_candidates(
                sim, valid, mode, topk=3, max_candidates=max_candidates,
                similarity_threshold=threshold if mode == 'adaptive_threshold' else None,
                relative_margin=margin,
            )
            return sv, sim

        # 0 candidates: all below threshold
        sv, _ = count_for([0.1] * 9)
        self.assertEqual(int(sv.sum().item()), 0)
        sim0 = torch.tensor([[[0.1] * 9]], device=DEVICE)
        valid0 = torch.zeros_like(sim0, dtype=torch.bool)
        w0 = _masked_softmax(sim0, valid0, dim=-1)
        self.assertTrue(torch.isfinite(w0).all())
        self.assertTrue(torch.allclose(w0.sum(-1), torch.zeros((1, 1), device=DEVICE)))
        # all invalid -> zero weights, no NaN
        wi = _masked_softmax(torch.ones((2, 4), device=DEVICE), torch.zeros((2, 4), dtype=torch.bool, device=DEVICE), dim=-1)
        self.assertTrue(torch.isfinite(wi).all())
        self.assertTrue(torch.equal(wi, torch.zeros_like(wi)))
        # 1 candidate -> weight exactly 1
        sv, _ = count_for([0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
        self.assertEqual(int(sv.sum().item()), 1)
        w1 = _masked_softmax(torch.tensor([[[0.9, -1e9]]], device=DEVICE), torch.tensor([[[True, False]]], device=DEVICE), dim=-1)
        self.assertAlmostEqual(float(w1[0, 0, 0]), 1.0, places=6)
        # 2, 3, 4 candidates (threshold 0.6, margin 0.1 from s_max 0.9 -> >=0.8)
        for expected, vals in [
            (2, [0.9, 0.85, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]),
            (3, [0.9, 0.85, 0.82, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]),
            (4, [0.9, 0.88, 0.85, 0.82, 0.5, 0.4, 0.3, 0.2, 0.1]),
        ]:
            sv, _ = count_for(vals)
            self.assertEqual(int(sv.sum().item()), expected)
            w = _masked_softmax(
                torch.tensor([[[v for v in vals if v >= 0.8]]], device=DEVICE),
                torch.ones((1, 1, expected), dtype=torch.bool, device=DEVICE), dim=-1,
            )
            self.assertTrue(torch.isfinite(w).all())
            self.assertAlmostEqual(float(w.sum().item()), 1.0, places=6)
        # cap at max_candidates=4 even if 5 pass
        sv, _ = count_for([0.9, 0.89, 0.88, 0.87, 0.86, 0.1, 0.1, 0.1, 0.1])
        self.assertEqual(int(sv.sum().item()), 4)
        # fixed_topk reproduces exact Top-3 cap
        sv, _ = count_for([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1], mode='fixed_topk')
        self.assertEqual(int(sv.sum().item()), 3)

        # cosine similarity exact values (patch_size=1, unique self candidate)
        torch.manual_seed(21)
        align = LocalStateAlign(
            dim=2, patch_size=1, search_window=1, topk=1, bias=False,
            similarity_type='cosine', selection_mode='fixed_topk', temperature=1.0,
            max_candidates=1,
        ).to(DEVICE).eval()
        self._identity_proj(align.q_proj, 2)
        self._identity_proj(align.k_proj, 2)
        cur = torch.randn(1, 2, 3, 4, device=DEVICE)
        hist = torch.randn(1, 2, 3, 4, device=DEVICE)
        with torch.no_grad():
            aligned, info = align(cur, [hist], return_info=True)
        sim = info['local_sim'][0][0, :, 0]  # [N]
        q = cur.view(1, 2, -1)[0].T  # [N,2]
        k = hist.view(1, 2, -1)[0].T
        cos = (q * k).sum(-1) / (q.norm(dim=-1) * k.norm(dim=-1) + 1e-8)
        self.assertTrue(torch.allclose(sim, cos, atol=1e-5, rtol=1e-4))
        self.assertGreaterEqual(float(sim.min()), -1.0)
        self.assertLessEqual(float(sim.max()), 1.0)
        self.assertEqual(info['topk_weights'][0].shape, (1, 12, 1))

        # boundary partial patch cosine uses only jointly valid pixels
        align_b = LocalStateAlign(
            dim=3, patch_size=3, search_window=3, topk=1, bias=False,
            similarity_type='cosine', selection_mode='fixed_topk', temperature=1.0,
            max_candidates=1,
        ).to(DEVICE).eval()
        for proj in (align_b.q_proj, align_b.k_proj, align_b.v_proj):
            self._identity_proj(proj, 3)
        cur_b = torch.randn(1, 3, 5, 7, device=DEVICE)
        hist_b = torch.randn(1, 3, 5, 7, device=DEVICE)
        with torch.no_grad():
            al_b, info_b = align_b(cur_b, [hist_b], return_info=True)
        sim_b = info_b['local_sim'][0]  # [1, N=6, 9]
        self.assertTrue(torch.isfinite(sim_b).sum() > 0)
        finite_vals = sim_b[torch.isfinite(sim_b)]
        self.assertGreaterEqual(float(finite_vals.min()), -1.0)
        self.assertLessEqual(float(finite_vals.max()), 1.0)
        # query patch n=5 (row1,col2) valid pixels rows 3..4, col 6; self candidate slot 4
        valid_pixels = [(r, 6) for r in (3, 4)]
        qv = torch.stack([cur_b[0, :, r, c] for r, c in valid_pixels])  # [2,3]
        kv = torch.stack([hist_b[0, :, r, c] for r, c in valid_pixels])
        manual = float((qv * kv).sum() / (qv.norm() * kv.norm() + 1e-8))
        self.assertAlmostEqual(float(sim_b[0, 5, 4]), manual, places=5)
        self.assertTrue(torch.isfinite(al_b[0]).all())

        # zero-norm history: all candidates invalid, aligned zeros, no NaN
        with torch.no_grad():
            al_zero = align_b(cur_b, [torch.zeros_like(hist_b)])[0]
        self.assertTrue(torch.isfinite(al_zero).all())
        self.assertTrue(torch.allclose(al_zero, torch.zeros_like(al_zero)))

    def test_adaptive_all_below_threshold_strict_identity_even_with_bias(self):
        torch.manual_seed(31)
        chm = CausalHistoryModel(
            dim=8, patch_size=1, search_window=1, topk=1, history_length=1,
            similarity_type='cosine', selection_mode='adaptive_threshold',
            similarity_threshold=0.5, relative_margin=0.1, max_candidates=1,
            temperature=0.1, confidence_temperature=0.1, use_match_confidence=True,
            gate_alpha_init=0.5, use_local_align=True, use_temporal_router=True, use_gate=True,
        ).to(DEVICE).eval()
        with torch.no_grad():
            for name, param in chm.named_parameters():
                if 'bias' in name:
                    param.zero_()
            chm.out_proj.bias.fill_(3.0)
        for proj in (chm.history_proj, chm.state_align.q_proj, chm.state_align.k_proj):
            self._identity_proj(proj, 8)
        x = torch.randn(1, 8, 4, 4, device=DEVICE, requires_grad=True)
        h = (-x.detach()).clone()
        out, info = chm(x, [h], return_attn=True)
        self.assertTrue(torch.equal(out, x))
        self.assertTrue(torch.allclose(info['confidence'], torch.zeros_like(info['confidence'])))
        self.assertTrue(torch.isfinite(out).all())
        # all-invalid history mask identity
        out_empty = chm(x, [h], history_valid=[torch.tensor([False], device=DEVICE)])
        self.assertTrue(torch.equal(out_empty, x))
        # no-match with use_match_confidence=False also identity
        chm2 = CausalHistoryModel(
            dim=8, patch_size=1, search_window=1, topk=1, history_length=1,
            similarity_type='cosine', selection_mode='adaptive_threshold',
            similarity_threshold=0.5, relative_margin=0.1, max_candidates=1,
            temperature=0.1, confidence_temperature=0.1, use_match_confidence=False,
            use_gate=True,
        ).to(DEVICE).eval()
        with torch.no_grad():
            for name, param in chm2.named_parameters():
                if 'bias' in name:
                    param.zero_()
            chm2.out_proj.bias.fill_(2.0)
        for proj in (chm2.history_proj, chm2.state_align.q_proj, chm2.state_align.k_proj):
            self._identity_proj(proj, 8)
        out2 = chm2(x, [h])
        self.assertTrue(torch.equal(out2, x))

    def test_partial_patch_no_match_does_not_affect_other_positions(self):
        torch.manual_seed(32)
        chm = CausalHistoryModel(
            dim=4, patch_size=1, search_window=1, topk=1, history_length=1, bias=False,
            similarity_type='cosine', selection_mode='adaptive_threshold',
            similarity_threshold=0.5, relative_margin=0.1, max_candidates=1,
            temperature=0.1, confidence_temperature=0.1, use_match_confidence=True,
            gate_alpha_init=0.5, use_local_align=True, use_temporal_router=True, use_gate=True,
        ).to(DEVICE).eval()
        for proj in (chm.history_proj, chm.out_proj, chm.state_align.q_proj,
                     chm.state_align.k_proj, chm.state_align.v_proj,
                     chm.router.q_proj, chm.router.k_proj, chm.router.v_proj):
            self._identity_proj(proj, 4)
        with torch.no_grad():
            chm.gate_out.weight.zero_()
            if chm.gate_out.bias is not None:
                chm.gate_out.bias.zero_()
            chm.alpha.fill_(0.5)
        x = torch.randn(1, 4, 2, 2, device=DEVICE)
        h = x.clone()
        h[:, :, 0, 1] = -h[:, :, 0, 1]  # unmatched at pixel index 1
        out, info = chm(x, [h], return_attn=True)
        self.assertTrue(torch.equal(out[:, :, 0, 1], x[:, :, 0, 1]))
        self.assertFalse(torch.allclose(out[:, :, 0, 0], x[:, :, 0, 0]))
        self.assertTrue(torch.isfinite(out).all())
        spatial_valid = info['align']['spatial_valid'][0]  # [B=1, N=4]
        self.assertTrue(bool(spatial_valid[0, 0].item()))
        self.assertFalse(bool(spatial_valid[0, 1].item()))
        self.assertLess(float(info['confidence'][0, 0, 1]), 1e-6)

    def test_temporal_router_single_valid_and_all_spatial_invalid(self):
        torch.manual_seed(33)
        router = TemporalRouter(dim=4, patch_size=1, history_length=2, bias=False).to(DEVICE).eval()
        for proj in (router.q_proj, router.k_proj, router.v_proj):
            self._identity_proj(proj, 4)
        with torch.no_grad():
            router.frame_bias.zero_()
        cur = torch.randn(1, 4, 2, 2, device=DEVICE)
        h0 = torch.randn(1, 4, 2, 2, device=DEVICE)
        h1 = torch.randn(1, 4, 2, 2, device=DEVICE)
        n = 4
        m0 = torch.zeros((1, n), dtype=torch.bool, device=DEVICE)
        m1 = torch.ones((1, n), dtype=torch.bool, device=DEVICE)
        with torch.no_grad():
            g, info = router(cur, [h0, h1], spatial_valid=[m0, m1], return_info=True)
        self.assertTrue(torch.allclose(info['attn'][..., 0], torch.zeros_like(info['attn'][..., 0])))
        self.assertTrue(torch.allclose(info['attn'][..., 1], torch.ones_like(info['attn'][..., 1])))
        self.assertTrue(torch.isfinite(g).all())
        with torch.no_grad():
            g_none, info_none = router(cur, [h0, h1], spatial_valid=[m0, m0], return_info=True)
        self.assertTrue(torch.equal(g_none, torch.zeros_like(g_none)))
        self.assertTrue(torch.equal(info_none['attn'], torch.zeros_like(info_none['attn'])))
        # CHM path with only one history frame valid
        chm = CausalHistoryModel(
            dim=4, patch_size=1, search_window=1, topk=1, history_length=2,
            similarity_type='cosine', selection_mode='adaptive_threshold',
            similarity_threshold=-1.0, relative_margin=1.0, max_candidates=1,
            temperature=0.1, confidence_temperature=0.1, use_match_confidence=True,
            use_gate=True,
        ).to(DEVICE).eval()
        out, cinfo = chm(
            cur, [h0, h1],
            history_valid=[torch.tensor([False], device=DEVICE), torch.tensor([True], device=DEVICE)],
            return_attn=True,
        )
        self.assertTrue(torch.allclose(cinfo['router']['attn'][..., 0],
                                       torch.zeros_like(cinfo['router']['attn'][..., 0])))
        self.assertTrue(torch.allclose(cinfo['router']['attn'][..., 1],
                                       torch.ones_like(cinfo['router']['attn'][..., 1])))
        self.assertTrue(torch.isfinite(out).all())

    def test_confidence_gate_gradients_and_use_match_confidence_ablation(self):
        torch.manual_seed(34)
        kwargs = dict(
            dim=4, patch_size=1, search_window=1, topk=1, history_length=1,
            similarity_type='cosine', selection_mode='adaptive_threshold',
            similarity_threshold=-1.0, relative_margin=1.0, max_candidates=1,
            temperature=0.1, confidence_temperature=0.5, use_match_confidence=True,
            gate_alpha_init=0.2, use_local_align=True, use_temporal_router=True, use_gate=True,
        )
        chm = CausalHistoryModel(**kwargs).to(DEVICE).train()
        x = torch.randn(1, 4, 3, 3, device=DEVICE, requires_grad=True)
        h = (x.detach() * 0.4 + torch.randn(1, 4, 3, 3, device=DEVICE) * 0.5)
        out = chm(x, [h])
        self.assertTrue(torch.isfinite(out).all())
        loss = out.square().mean()
        loss.backward()
        for name in ('alpha', 'gate_conv.weight', 'gate_out.weight', 'out_proj.weight',
                     'history_proj.weight', 'state_align.q_proj.weight',
                     'state_align.k_proj.weight', 'state_align.v_proj.weight',
                     'router.v_proj.weight'):
            p = dict(chm.named_parameters())[name]
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
        self.assertGreater(float(chm.alpha.grad.abs()), 0.0)
        self.assertTrue(torch.isfinite(x.grad).all())

        # use_match_confidence=False ablation differs from explicit confidence.
        chm_false = CausalHistoryModel(**{**kwargs, 'use_match_confidence': False}).to(DEVICE).eval()
        chm_false.load_state_dict(chm.state_dict())
        chm.eval()
        with torch.no_grad():
            out_true = chm(x.detach(), [h])
            out_false = chm_false(x.detach(), [h])
        self.assertTrue(torch.isfinite(out_true).all() and torch.isfinite(out_false).all())
        self.assertFalse(torch.allclose(out_true, out_false, atol=1e-6))

    def test_chunked_vs_nonchunked_numeric_and_gradient_consistency(self):
        y, mask, sens = _make_sequence(t=3, c=2, h=24, w=24, seed=35)
        for mode, sim_kw in [
            ('adaptive', dict(similarity_threshold=-1.0, similarity_type='cosine')),
            ('fixed', dict(selection_mode='fixed_topk', similarity_threshold=-1.0,
                           similarity_type='cosine')),
        ]:
            with self.subTest(mode=mode):
                base_kw = dict(
                    num_cascades=2, cg_iterations=1, history_length=2, use_chm=True,
                    patch_chunk_size=None, use_match_confidence=True, temperature=0.2,
                    **sim_kw,
                )
                m1 = _new_model(**base_kw).to(DEVICE).train()
                m2 = _new_model(**{**base_kw, 'patch_chunk_size': 5}).to(DEVICE).train()
                m2.load_state_dict(m1.state_dict())
                out1 = m1.forward_sequence(y, mask, sens)
                loss1 = out1.abs().mean()
                loss1.backward()
                out2 = m2.forward_sequence(y, mask, sens)
                loss2 = out2.abs().mean()
                loss2.backward()
                self.assertTrue(torch.allclose(out1, out2, atol=1e-5, rtol=1e-4))
                for (n1, p1), (n2, p2) in zip(m1.named_parameters(), m2.named_parameters()):
                    self.assertEqual(n1, n2)
                    if p1.grad is not None:
                        self.assertTrue(torch.allclose(p1.grad, p2.grad, atol=2e-4, rtol=2e-3), n1)

    def test_warmup_schedule_resume_and_effective_threshold_logging(self):
        model = _new_model(
            num_cascades=1, cg_iterations=1, patch_chunk_size=None,
            similarity_threshold=0.6, threshold_warmup_enabled=True,
            threshold_warmup_start_ratio=0.05, threshold_warmup_end_ratio=0.20,
            threshold_warmup_start_threshold=0.0, use_match_confidence=True,
        )
        s0 = model.resolve_chm_schedule(0.0)
        s_fixed = model.resolve_chm_schedule(0.05)
        s_mid = model.resolve_chm_schedule(0.125)
        s_target = model.resolve_chm_schedule(0.20)
        s_after = model.resolve_chm_schedule(0.8)
        s_none = model.resolve_chm_schedule(None)
        for s in (s0, s_fixed):
            self.assertEqual(s['selection_mode'], 'fixed_topk')
            self.assertIsNone(s['selection_threshold'])
            self.assertEqual(s['confidence_blend'], 0.0)
            self.assertIsNone(s['effective_similarity_threshold'])
            self.assertEqual(s['stage'], 'warmup_fixed_topk')
        self.assertEqual(s_mid['selection_mode'], 'adaptive_threshold')
        self.assertAlmostEqual(s_mid['effective_similarity_threshold'], 0.3, places=6)
        self.assertAlmostEqual(s_mid['confidence_blend'], 0.5, places=6)
        self.assertEqual(s_mid['stage'], 'warmup_ramp')
        for s in (s_target, s_after, s_none):
            self.assertEqual(s['selection_mode'], 'adaptive_threshold')
            self.assertAlmostEqual(s['selection_threshold'], 0.6, places=6)
            self.assertAlmostEqual(s['confidence_blend'], 1.0, places=6)
            self.assertEqual(s['stage'], 'target')
        model_nc = _new_model(num_cascades=1, cg_iterations=1, use_match_confidence=False)
        self.assertEqual(model_nc.resolve_chm_schedule(0.125)['confidence_blend'], 0.0)
        self.assertEqual(model_nc.resolve_chm_schedule(None)['confidence_blend'], 0.0)

        y, mask, sens = _make_sequence(t=2, c=2, h=16, w=16, seed=36)
        with torch.no_grad():
            _, st = model.step(y[:, 0], mask[:, 0], sens[:, 0], state=None, frame_id=0)
            _, st, d_ramp = model.step(
                y[:, 1], mask[:, 1], sens[:, 1], state=st, frame_id=1,
                return_diagnostics=True, warmup_progress=0.125,
            )
        self.assertAlmostEqual(d_ramp['effective_similarity_threshold'], 0.3, places=6)
        self.assertEqual(d_ramp['chm_stage'], 'warmup_ramp')
        with torch.no_grad():
            _, st = model.step(y[:, 0], mask[:, 0], sens[:, 0], state=None, frame_id=0)
            _, _, d_fixed = model.step(
                y[:, 1], mask[:, 1], sens[:, 1], state=st, frame_id=0,
                return_diagnostics=True, warmup_progress=0.0,
            )
            _, st = model.step(y[:, 0], mask[:, 0], sens[:, 0], state=None, frame_id=0)
            _, _, d_target = model.step(
                y[:, 1], mask[:, 1], sens[:, 1], state=st, frame_id=1, return_diagnostics=True,
            )
        self.assertIsNone(d_fixed['effective_similarity_threshold'])
        self.assertEqual(d_fixed['chm_stage'], 'warmup_fixed_topk')
        self.assertAlmostEqual(d_target['effective_similarity_threshold'], 0.6, places=6)
        self.assertEqual(d_target['chm_stage'], 'target')

        # Checkpoint resume preserves warmup progress (global_step / total_updates).
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            root = tmp / 'data'; root.mkdir()
            for i in range(3):
                _write_consistent_h5(root / f'vol_{i}.h5', seed=40 + i, t=2, c=2, h=16, w=16)
            manifest = tmp / 'splits' / 'split_manifest.json'
            prepare_dataset(root, manifest, seed=42, acceleration=4, calib_lines=8, smooth_sigma=1.0, sampling_mode='gro')
            base_sets = [
                f'data.root={root}', f'data.split_manifest={manifest}',
                'model.num_cascades=1', 'model.cg_iterations=1', 'model.patch_chunk_size=null',
                'model.similarity_type=cosine', 'model.selection_mode=adaptive_threshold',
                'model.similarity_threshold=0.6', 'model.threshold_warmup_enabled=true',
                'model.threshold_warmup_start_ratio=0.0', 'model.threshold_warmup_end_ratio=0.6',
                'model.threshold_warmup_start_threshold=0.0',
                'trainer.device=' + str(DEVICE), 'trainer.lr=1e-3', 'trainer.min_lr=1e-5',
                'trainer.warmup_fraction=0.5', 'trainer.debug_logging=true', 'trainer.seed=42',
                'data.acceleration=4', 'data.sampling_mode=gro', 'data.calib_lines=8', 'data.sens_smooth_sigma=1.0',
            ]
            out_direct = tmp / 'direct'
            cfg_direct = load_config(CONFIG_FILE, base_sets + [
                'trainer.epochs=2', f'trainer.output_dir={out_direct}',
            ])
            with redirect_stdout(io.StringIO()):
                self.assertEqual(run_train(cfg_direct), 0)
            out_res = tmp / 'resumed'
            cfg1 = load_config(CONFIG_FILE, base_sets + [
                'trainer.epochs=1', f'trainer.output_dir={out_res}',
            ])
            with redirect_stdout(io.StringIO()):
                self.assertEqual(run_train(cfg1), 0)
            ck1 = load_checkpoint(out_res / 'checkpoints' / 'last.pt')
            self.assertEqual(ck1['format'], CHECKPOINT_FORMAT)
            cfg2 = load_config(CONFIG_FILE, base_sets + [
                'trainer.epochs=2', f'trainer.output_dir={out_res}',
                f'trainer.resume={out_res / "checkpoints" / "last.pt"}',
            ])
            with redirect_stdout(io.StringIO()):
                self.assertEqual(run_train(cfg2), 0)
            ck2 = load_checkpoint(out_res / 'checkpoints' / 'last.pt')
            self.assertEqual(ck2['epoch'], 2)
            self.assertEqual(ck2['global_step'], 2)

            def epoch2_debug_record(out_dir):
                recs = [
                    json.loads(line) for line in (out_dir / 'debug_metrics.jsonl').read_text().splitlines()
                    if line.strip()
                ]
                matches = [r for r in recs if r['epoch'] == 2]
                self.assertEqual(len(matches), 1)
                return matches[0]

            direct_debug = epoch2_debug_record(out_direct)
            resumed_debug = epoch2_debug_record(out_res)
            self.assertEqual(direct_debug['global_step'], 2)
            self.assertEqual(resumed_debug['global_step'], 2)
            self.assertAlmostEqual(direct_debug['lr_next'], resumed_debug['lr_next'], places=12)
            self.assertEqual(len(direct_debug['gate_alpha']), 1)
            self.assertEqual(len(resumed_debug['gate_alpha']), 1)
            self.assertAlmostEqual(direct_debug['gate_alpha'][0], resumed_debug['gate_alpha'][0], places=4)
            self.assertTrue(0.0 <= resumed_debug['gate_mean'] <= 1.0)
            self.assertAlmostEqual(direct_debug['gate_mean'], resumed_debug['gate_mean'], places=3)
            self.assertAlmostEqual(direct_debug['train_grad_clip_scale_mean'], resumed_debug['train_grad_clip_scale_mean'], places=3)

            def epoch2_record(out_dir):
                recs = [
                    json.loads(line) for line in (out_dir / 'metrics.jsonl').read_text().splitlines()
                    if line.strip()
                ]
                self.assertEqual([r['epoch'] for r in recs], [1, 2])
                return recs[-1]

            direct_epoch = epoch2_record(out_direct)
            resumed_epoch = epoch2_record(out_res)
            self.assertAlmostEqual(direct_epoch['lr'], resumed_epoch['lr'], places=12)
            self.assertAlmostEqual(direct_epoch['val_psnr'], resumed_epoch['val_psnr'], places=3)
            self.assertAlmostEqual(direct_epoch['val_ssim'], resumed_epoch['val_ssim'], places=3)
            self.assertAlmostEqual(direct_epoch['train_total_loss'], resumed_epoch['train_total_loss'], places=3)

    def test_partial_chm_cascades_no_chm_fifo_write_once_and_causality(self):
        y, mask, sens = _make_sequence(t=4, c=2, h=32, w=32, seed=37)
        # Partial cascades: only [0,1] have CHM; last cascade uses bottleneck directly.
        model = _new_model(
            num_cascades=3, cg_iterations=1, chm_cascade_indices=[0, 1],
            patch_chunk_size=None, similarity_threshold=-1.0, relative_margin=1.0,
        ).to(DEVICE).eval()
        self.assertEqual(len(model.chms), 2)
        self.assertEqual(model.active_chm_cascades, [0, 1])
        self.assertEqual(model.chm_cascade_indices, [0, 1])
        self.assertEqual(len(model.decoders), 3)
        for chm in model.chms:
            self.assertAlmostEqual(float(chm.alpha.detach()), 0.01, places=5)
        # alpha=0 makes CHM branches exactly the base decoder path.
        for chm in model.chms:
            with torch.no_grad():
                chm.alpha.zero_()
        with torch.no_grad():
            out_norm = model.forward_sequence(y, mask, sens, sequence_id=2)
            frames_bypass = []
            state = None
            for ti in range(4):
                x_b, state = model.step(
                    y[:, ti], mask[:, ti], sens[:, ti], state=None, frame_id=ti,
                    bypass_chm=True,
                )
                frames_bypass.append(x_b)
            out_bypass = torch.stack(frames_bypass, dim=1)
        self.assertTrue(torch.allclose(out_norm, out_bypass, atol=1e-6, rtol=1e-5))
        self.assertTrue(torch.isfinite(out_norm).all())
        # Non-zero alpha changes output relative to bypass for partial cascades.
        for chm in model.chms:
            with torch.no_grad():
                chm.alpha.fill_(0.5)
        with torch.no_grad():
            out_active = model.forward_sequence(y, mask, sens, sequence_id=2)
        self.assertFalse(torch.allclose(out_active[:, 1:], out_bypass[:, 1:], atol=1e-6))

        # use_chm=False: no history computation and no FIFO writes.
        no_chm = _new_model(num_cascades=2, cg_iterations=1, use_chm=False).to(DEVICE).eval()
        self.assertIsNone(no_chm.chms)
        self.assertEqual(no_chm.active_chm_cascades, [])
        self.assertFalse(no_chm.history_enabled)
        called = {'n': 0}
        orig = no_chm.encoder.encode_bottleneck

        def forbidden(_inp):
            called['n'] += 1
            raise RuntimeError('history encoder must not be called when use_chm=False')

        no_chm.encoder.encode_bottleneck = forbidden
        with torch.no_grad():
            _, st = no_chm.step(y[:, 0], mask[:, 0], sens[:, 0], state=None, frame_id=0)
            self.assertEqual(len(st), 0)
            x1a, st = no_chm.step(y[:, 1], mask[:, 1], sens[:, 1], state=st, frame_id=1)
            x1b, _ = no_chm.step(y[:, 1], mask[:, 1], sens[:, 1], state=None, frame_id=1)
        self.assertEqual(called['n'], 0)
        self.assertTrue(torch.allclose(x1a, x1b, atol=1e-6))

        # FIFO write once per valid frame, detached, new bottleneck shape, invalid frames skipped.
        fifo_model = _new_model(
            num_cascades=2, cg_iterations=1, patch_chunk_size=None,
            similarity_threshold=-1.0, relative_margin=1.0,
        ).to(DEVICE)
        counting = {'calls': 0}
        orig_hist = fifo_model.encoder.encode_bottleneck

        def wrapped_hist(inp):
            counting['calls'] += 1
            return orig_hist(inp)

        fifo_model.encoder.encode_bottleneck = wrapped_hist
        state = None
        with torch.no_grad():
            for ti in range(4):
                _, state = fifo_model.step(
                    y[:, ti], mask[:, ti], sens[:, ti], state=state, frame_id=ti,
                    valid=(ti != 2), sequence_id=0,
                )
        self.assertEqual(counting['calls'], 3)  # 3 valid frames, once each, not per cascade
        self.assertEqual(state.frame_ids[0], [1, 3])
        for item in state.histories[0]:
            self.assertEqual(item.feature.shape, (64, 8, 8))
            self.assertFalse(item.feature.requires_grad)
            self.assertIsNone(item.feature.grad_fn)

        # Future perturbation does not affect current/earlier frames.
        model_future = _new_model(
            num_cascades=2, cg_iterations=1, patch_chunk_size=None, similarity_threshold=-1.0,
        ).to(DEVICE).eval()
        with torch.no_grad():
            base = model_future.forward_sequence(y, mask, sens, sequence_id=5)
            future_k = _rand_complex((1, 4, 2, 32, 32), seed=38)
            y_future = y.clone()
            y_future[:, 3] = future_k[:, 3] * mask[:, 3]
            altered = model_future.forward_sequence(y_future, mask, sens, sequence_id=5)
        self.assertTrue(torch.allclose(base[:, :3], altered[:, :3], atol=1e-5, rtol=1e-5))
        self.assertFalse(torch.allclose(base[:, 3], altered[:, 3], atol=1e-5))

    def test_loss_lambda_dc_gradient_loss_and_new_metrics(self):
        y, mask, sens = _make_sequence(t=2, c=2, h=16, w=16, seed=39)
        target = _rand_complex((1, 2, 16, 16), seed=40).abs() + 0.1
        pred_raw = _rand_complex((1, 2, 16, 16), seed=41)
        pred = pred_raw.clone().requires_grad_(True)
        parts = streaming_chm_loss(
            pred, target, y, mask, sens,
            l1_weight=0.8, ssim_weight=0.2, lambda_dc=1.0, lambda_grad=0.05,
        )
        for key in ('gradient_loss', 'weighted_l1_loss', 'weighted_ssim_loss',
                    'weighted_dc_loss', 'weighted_gradient_loss', 'total_loss'):
            self.assertIn(key, parts)
            self.assertTrue(torch.isfinite(parts[key]))
        self.assertAlmostEqual(float(parts['weighted_dc_loss']), float(parts['dc_loss']), places=6)
        expected_total = (
            0.8 * float(parts['l1_loss']) + 0.2 * float(parts['ssim_loss'])
            + 1.0 * float(parts['dc_loss']) + 0.05 * float(parts['gradient_loss'])
        )
        self.assertAlmostEqual(float(parts['total_loss']), expected_total, places=5)
        manual_grad = per_frame_gradient_l1(pred, target).mean()
        self.assertTrue(torch.allclose(parts['gradient_loss'], manual_grad, atol=1e-6))
        parts['total_loss'].backward()
        self.assertIsNotNone(pred.grad)
        self.assertTrue(torch.isfinite(pred.grad).all())
        # Gradient decomposition check (DC in physical scale with gradient).
        p_dc = pred_raw.clone().requires_grad_(True)
        per_frame_dc_loss(p_dc, y, mask, sens).backward()
        p_l1 = pred_raw.clone().requires_grad_(True)
        magnitude_l1_loss(p_l1, target).backward()
        p_ssim = pred_raw.clone().requires_grad_(True)
        ssim_loss(p_ssim, target).backward()
        p_grad = pred_raw.clone().requires_grad_(True)
        gradient_l1_loss(p_grad, target).backward()
        expected_grad = 0.8 * p_l1.grad + 0.2 * p_ssim.grad + 1.0 * p_dc.grad + 0.05 * p_grad.grad
        self.assertTrue(torch.allclose(pred.grad, expected_grad, atol=1e-4, rtol=1e-4))
        self.assertIsNotNone(p_dc.grad)
        self.assertGreater(float(p_dc.grad.abs().sum()), 0.0)
        # lambda_grad=0 disables only gradient term.
        parts0 = streaming_chm_loss(pred_raw, target, y, mask, sens, lambda_dc=1.0, lambda_grad=0.0)
        self.assertEqual(float(parts0['weighted_gradient_loss']), 0.0)
        self.assertGreater(float(parts0['gradient_loss']), 0.0)
        self.assertAlmostEqual(
            float(parts0['total_loss']),
            0.8 * float(parts0['l1_loss']) + 0.2 * float(parts0['ssim_loss'])
            + float(parts0['dc_loss']), places=5,
        )
        # Identical magnitude image has zero gradient loss.
        same_target = pred_raw.abs() + 0.1
        self.assertAlmostEqual(
            float(per_frame_gradient_l1(torch.complex(same_target, torch.zeros_like(same_target)),
                                        same_target).abs().max()), 0.0, places=6,
        )
        self.assertEqual(CG_LAMBDA, 0.1)
        self.assertEqual(_new_model().cg_lambda, 0.1)

        # New evaluation metrics: NMSE, HFEN, Gradient MAE.
        pred_mag = torch.rand(1, 2, 16, 16, device=DEVICE) + 0.1
        tgt_mag = torch.rand(1, 2, 16, 16, device=DEVICE) + 0.1
        pred_c = torch.complex(pred_mag, torch.zeros_like(pred_mag)).to(torch.complex64)
        fm = per_frame_metrics(pred_c, tgt_mag)
        for key in ('psnr', 'ssim', 'nrmse', 'nmse', 'hfen', 'gradient_mae', 'mag_l1'):
            self.assertIn(key, fm)
            self.assertTrue(torch.isfinite(fm[key]).all())
        diff = pred_mag - tgt_mag
        manual_nmse = diff.pow(2).sum(dim=(-2, -1)) / (tgt_mag.pow(2).sum(dim=(-2, -1)) + 1e-12)
        self.assertTrue(torch.allclose(fm['nmse'], manual_nmse, atol=1e-5))
        self.assertTrue(torch.allclose(fm['nmse'], fm['nrmse'].pow(2), atol=1e-5))
        dx = (pred_mag[..., :, 1:] - pred_mag[..., :, :-1]) - (tgt_mag[..., :, 1:] - tgt_mag[..., :, :-1])
        dy = (pred_mag[..., 1:, :] - pred_mag[..., :-1, :]) - (tgt_mag[..., 1:, :] - tgt_mag[..., :-1, :])
        manual_gmae = 0.5 * (dx.abs().mean(dim=(-2, -1)) + dy.abs().mean(dim=(-2, -1)))
        self.assertTrue(torch.allclose(fm['gradient_mae'], manual_gmae, atol=1e-5))
        hfen_equal = hfen_index(tgt_mag, tgt_mag)
        self.assertTrue(torch.allclose(hfen_equal, torch.zeros_like(hfen_equal), atol=1e-6))
        self.assertEqual(HFEN_FILTER_SPEC['kernel_size'], 15)
        self.assertEqual(HFEN_FILTER_SPEC['sigma'], 1.5)
        self.assertEqual(HFEN_FILTER_SPEC['normalization'], 'zero_mean_l1')

    def test_evaluation_history_modes_first_history_metrics_and_ablation_configs(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            path = tmp / 'vol_eval.h5'
            _write_consistent_h5(path, seed=42, t=4, c=2, h=32, w=32)
            cfg = load_config(CONFIG_FILE, [
                'model.num_cascades=1', 'model.cg_iterations=1', 'model.patch_chunk_size=null',
                'model.similarity_threshold=-1.0', 'trainer.device=' + str(DEVICE),
                'data.acceleration=4', 'data.sampling_mode=gro', 'data.calib_lines=8', 'data.sens_smooth_sigma=1.0',
                f'data.root={tmp}',
            ])
            model = build_model(cfg).to(DEVICE).eval()
            ckpt_path = tmp / 'ckpt.pt'
            torch.save({
                'format': CHECKPOINT_FORMAT, 'model': model.state_dict(),
                'config': validate_config(cfg), 'epoch': 1, 'global_step': 1,
            }, ckpt_path)
            summaries = {}
            for mode in ('normal', 'bypass_chm', 'wrong_history'):
                out = tmp / f'{mode}.json'
                with redirect_stdout(io.StringIO()):
                    rc = run_evaluate(
                        cfg, checkpoint=str(ckpt_path), files=[str(path)],
                        history_mode=mode, output=str(out),
                    )
                self.assertEqual(rc, 0)
                summaries[mode] = json.loads(out.read_text())
                s = summaries[mode]
                self.assertEqual(s['history_mode'], mode)
                self.assertEqual(s['offline_diagnostic'], mode != 'normal')
                for key in ('psnr', 'ssim', 'nrmse', 'nmse', 'hfen', 'gradient_mae', 'kspace_residual'):
                    self.assertIn(key, s['metrics'])
                    self.assertTrue(math.isfinite(float(s['metrics'][key])))
                self.assertIsNotNone(s['metrics_first_frame'])
                for key in ('psnr', 'ssim', 'hfen', 'gradient_mae', 'nmse'):
                    self.assertIn(key, s['metrics_first_frame'])
                self.assertIn('metrics_with_history', s)
                self.assertIn('metrics_no_history', s)
                for key in ('avg_frame_inference_ms', 'first_frame_ms', 'steady_frame_ms',
                            'peak_memory_mb', 'frames', 'device', 'precision'):
                    self.assertIn(key, s['resources'])
                self.assertIn('hfen_log_filter', s['metric_definitions'])
                self.assertEqual(
                    s['metric_definitions']['hfen_log_filter']['kernel_size'], 15
                )
                self.assertEqual(s['model']['image_representation'], 'complex_ri')
                self.assertEqual(s['model']['encoder_channels'], [16, 32, 64])
            normal = summaries['normal']
            self.assertIsNotNone(normal['metrics_with_history'])
            self.assertEqual(normal['per_volume'][0]['history_frames'], 3)
            bypass = summaries['bypass_chm']
            self.assertIsNone(bypass['metrics_with_history'])
            self.assertEqual(bypass['per_volume'][0]['history_frames'], 0)
            wrong = summaries['wrong_history']
            self.assertIsNotNone(wrong['metrics_with_history'])
            self.assertEqual(wrong['per_volume'][0]['history_frames'], 2)

        # Ablation YAMLs are complete, loadable, distinct output dirs, shared protocol.
        ablation_files = sorted((ROOT / 'configs' / 'ablation').glob('*.yaml'))
        self.assertGreaterEqual(len(ablation_files), 12)
        names = {p.stem.split('_')[0] for p in ablation_files}
        for required in ('A0', 'A1', 'A2', 'A3', 'A4', 'B2', 'B3', 'B4', 'B5', 'C1', 'C2', 'C3'):
            self.assertIn(required, names)
        output_dirs = set()
        for path in ablation_files:
            cfg_a = load_config(path)
            output_dirs.add(cfg_a['trainer']['output_dir'])
            self.assertTrue(cfg_a['trainer']['output_dir'].startswith('runs/ablation/'))
            self.assertEqual(cfg_a['data']['split_manifest'], DATA_DEFAULTS['split_manifest'])
            self.assertEqual(cfg_a['data']['mask_seed'], DATA_DEFAULTS['mask_seed'])
            self.assertEqual(cfg_a['data']['acceleration'], DATA_DEFAULTS['acceleration'])
            self.assertEqual(cfg_a['trainer']['epochs'], 150)
            self.assertEqual(cfg_a['trainer']['optimizer'], 'AdamW')
            self.assertEqual(cfg_a['trainer']['seed'], 42)
            self.assertAlmostEqual(cfg_a['trainer']['l1_weight'], 0.8)
            self.assertAlmostEqual(cfg_a['trainer']['ssim_weight'], 0.2)
        self.assertEqual(len(output_dirs), len(ablation_files))
        cfg_by_name = {load_config(p)['trainer']['output_dir']: load_config(p) for p in ablation_files}

        def by_prefix(prefix):
            for path in ablation_files:
                if path.stem.startswith(prefix + '_'):
                    return load_config(path)
            raise AssertionError(prefix)

        a0, a1, a2, a3, a4 = (by_prefix(x) for x in ('A0', 'A1', 'A2', 'A3', 'A4'))
        self.assertEqual(a0['model']['image_representation'], 'magnitude')
        self.assertEqual(a0['model']['encoder_channels'], [16, 24, 32, 48])
        self.assertFalse(a0['model']['use_chm'])
        self.assertAlmostEqual(a0['trainer']['lambda_dc'], 0.1)
        self.assertEqual(a1['model']['image_representation'], 'magnitude')
        self.assertTrue(a1['model']['use_chm'])
        self.assertEqual(a1['model']['selection_mode'], 'fixed_topk')
        self.assertEqual(a1['model']['similarity_type'], 'scaled_dot_product')
        self.assertAlmostEqual(a1['trainer']['lambda_dc'], 0.1)
        self.assertEqual(a2['model']['image_representation'], 'complex_ri')
        self.assertEqual(a2['model']['encoder_channels'], [16, 24, 32, 48])
        self.assertFalse(a2['model']['use_chm'])
        self.assertEqual(a3['model']['encoder_channels'], [16, 32, 64])
        self.assertFalse(a3['model']['use_chm'])
        self.assertTrue(a4['model']['use_chm'])
        self.assertEqual(a4['model']['selection_mode'], 'fixed_topk')
        b2, b3, b4, b5 = (by_prefix(x) for x in ('B2', 'B3', 'B4', 'B5'))
        self.assertEqual(b2['model']['similarity_type'], 'cosine')
        self.assertEqual(b2['model']['selection_mode'], 'fixed_topk')
        self.assertEqual(b3['model']['selection_mode'], 'adaptive_threshold')
        self.assertFalse(b3['model']['use_match_confidence'])
        self.assertTrue(b4['model']['use_match_confidence'])
        self.assertEqual(b5['model']['chm_cascade_indices'], [0, 1, 2, 3, 4, 5, 6])
        c1, c2, c3 = (by_prefix(x) for x in ('C1', 'C2', 'C3'))
        self.assertAlmostEqual(c1['trainer']['lambda_dc'], 0.5)
        self.assertAlmostEqual(c2['trainer']['lambda_dc'], 1.0)
        self.assertAlmostEqual(c3['trainer']['lambda_dc'], 1.0)
        self.assertAlmostEqual(c3['trainer']['lambda_grad'], 0.05)

