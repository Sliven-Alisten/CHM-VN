"""Focused tests for operators."""

from __future__ import annotations

from tests._support import (
    CG_LAMBDA,
    CONFIG_FILE,
    DEVICE,
    GRO,
    GROMaskFunc,
    GROParam,
    Path,
    ROOT,
    _make_sequence,
    _rand_complex,
    _small_model,
    _write_consistent_h5,
    acs_coverage,
    acs_sampling_coverage,
    cg_diagnostic,
    complex_cg,
    data_check,
    estimate_sens_from_kspace,
    fft2c,
    full_sampling_diagnostics,
    generate_gro_mask,
    generate_gro_acs_mask,
    ifft2c,
    io,
    kspace_residual_terms,
    load_config,
    load_split_manifest,
    load_volume,
    mask_seed_for_volume,
    math,
    mock,
    no_learning_cg_reconstruct,
    np,
    prepare_dataset,
    prepare_observed_data,
    prepare_tensors,
    redirect_stdout,
    relative_residual,
    resolve_split,
    sense_adjoint,
    sense_forward,
    sensitivity_normalization_stats,
    split_filenames_exact,
    split_volume_files,
    ssim_index,
    tempfile,
    torch,
    types,
    unittest,
    zero_filled_reconstruction,
)


class TestPhase1MaskSensAndGradientChecks(unittest.TestCase):
    def test_gro_acs_exact_budget_center_coverage_and_legacy_distribution(self):
        width, acceleration, acs_lines = 256, 8, 16
        new = generate_gro_acs_mask(15, width, acceleration, acs_lines, seed=123)
        old = GROMaskFunc([acceleration])(15, width, seed=123)
        start = (width - acs_lines) // 2
        self.assertEqual(new.shape, (15, 256))
        self.assertTrue(np.isin(new, [0, 1]).all())
        self.assertTrue(np.all(new[:, start:start + acs_lines] == 1))
        self.assertTrue(np.all(new.sum(axis=1) == round(width / acceleration)))
        self.assertTrue(np.all(new[:, :start].sum(axis=1) + new[:, start + acs_lines:].sum(axis=1) == 16))
        self.assertEqual(old.shape, new.shape)
        self.assertTrue(np.isin(old, [0, 1]).all())
        self.assertFalse(np.array_equal(old, new))
        self.assertTrue(np.array_equal(new, generate_gro_acs_mask(15, width, acceleration, acs_lines, seed=123)))
        self.assertTrue(any(not np.array_equal(new[0], new[t]) for t in range(1, len(new))))
        odd = generate_gro_acs_mask(3, 255, acceleration=8, acs_lines=16, seed=123)
        odd_start = (255 - 16) // 2
        self.assertTrue(np.all(odd.sum(axis=1) == 32))
        self.assertTrue(np.all(odd[:, odd_start:odd_start + 16] == 1))
        self.assertAlmostEqual(255 / 32, 7.96875)
        with self.assertRaisesRegex(ValueError, 'ACS exceeds the sampling budget'):
            generate_gro_acs_mask(2, 32, acceleration=4, acs_lines=9)

    def test_gro_and_mask_func_outputs_strictly_binary(self):
        # E=2 accumulates kk=2 and kk=1 into samp before exit binarization.
        s_e2 = GRO(GROParam(PE=64, FR=6, n=8, E=2), offset=0.37)
        self.assertEqual(s_e2.shape, (64, 6, 2))
        self.assertTrue(np.all((s_e2 == 0.0) | (s_e2 == 1.0)))
        pe, fr, s_e2_tuple = GRO(GROParam(PE=64, FR=6, n=8, E=2), offset=0.37, return_indices=True)
        self.assertEqual(pe.shape, (48, 2))
        self.assertEqual(fr.shape, (48, 1))
        self.assertTrue(np.array_equal(s_e2, s_e2_tuple))

        # Synthetic collisions (>1) and uint8-wrap value (256) must become 1, never 0 or 2.
        fake_samp = np.zeros((64, 4, 1), dtype=np.float64)
        fake_samp[10, 0, 0] = 2.0
        fake_samp[20, 0, 0] = 256.0
        fake_samp[30, 0, 0] = 3.0
        fake_samp[11, 1, 0] = 2.0
        with mock.patch('streaming_chm.gro.GRO', return_value=fake_samp):
            m = generate_gro_mask(4, 8, 64, acceleration=8, seed=123, augment=True, sampling_mode='gro')
            self.assertEqual(m.dtype, torch.float32)
            self.assertEqual(set(torch.unique(m).tolist()), {0.0, 1.0})
            row0 = m[0, 0, 0]
            self.assertEqual(int(row0.sum()), 3)
            self.assertEqual(float(row0[10]), 1.0)
            self.assertEqual(float(row0[20]), 1.0)
            self.assertEqual(float(row0[30]), 1.0)
            self.assertEqual(int(m[1, 0, 0].sum()), 1)

            mf = GROMaskFunc(accelerations=[8])
            u8 = mf(4, 64, seed=123, augment=True)
            self.assertEqual(u8.dtype, np.uint8)
            self.assertTrue(np.all(np.isin(u8, [0, 1])))
            self.assertEqual(int(u8[0].sum()), 3)
            raw2d = mf.generate_mask(4, 64, 8)
            self.assertEqual(raw2d.dtype, np.float32)
            self.assertTrue(np.all(np.isin(raw2d, [0.0, 1.0])))

    def test_train_val_test_masks_binary_budget_and_actual_acceleration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'data'
            root.mkdir()
            for i in range(3):
                _write_consistent_h5(root / f'vol_{i}.h5', seed=100 + i, t=5, c=2, h=32, w=64)
            manifest = Path(tmp) / 'splits' / 'split_manifest.json'
            prepare_dataset(root, manifest, seed=42, acceleration=8, calib_lines=16, smooth_sigma=2.0, sampling_mode='gro')
            loaded = load_split_manifest(manifest, root)
            for split in ('train', 'val', 'test'):
                self.assertEqual(len(loaded[split]), 1)
                for path in loaded[split]:
                    sample = load_volume(path)
                    epochs = [0, 1] if split == 'train' else [None]
                    epochs.append(None)  # fixed val/test-style mask also checked on train files
                    for ep in epochs:
                        seed = mask_seed_for_volume(42, sample.volume_id, epoch=ep)
                        m = generate_gro_mask(5, 32, 64, acceleration=8, seed=seed, sampling_mode='gro')
                        self.assertEqual(m.dtype, torch.float32)
                        self.assertEqual(m.shape, (5, 1, 32, 64))
                        self.assertTrue(torch.isfinite(m).all())
                        self.assertGreaterEqual(float(m.min()), 0.0)
                        self.assertLessEqual(float(m.max()), 1.0)
                        self.assertTrue(set(torch.unique(m).tolist()).issubset({0.0, 1.0}))
                        self.assertTrue(torch.equal(m, (m > 0).float()))
                        lines_pf = (m[:, 0, 0, :] > 0).sum(dim=-1)
                        # Sampling budget preserved: round(64 / 8) = 8 lines per frame.
                        self.assertTrue(torch.all(lines_pf == 8))
                        total_lines = 64 * 5
                        sampled_lines = int(lines_pf.sum())
                        actual_r = total_lines / sampled_lines
                        print(
                            f'[test-mask] split={split} epoch={ep} unique={sorted(set(torch.unique(m).tolist()))} '
                            f'total_lines={total_lines} sampled_lines={sampled_lines} '
                            f'actual_R(total/sampled)={actual_r:.4f} nominal_R=8',
                            flush=True,
                        )
                        self.assertAlmostEqual(actual_r, 8.0, places=6)

        # Also verify real split manifest masks when dataset is present locally.
        cfg = load_config(CONFIG_FILE)
        try:
            real_splits = resolve_split(cfg)
        except (FileNotFoundError, ValueError):
            real_splits = None
        if real_splits and all(len(real_splits[k]) > 0 for k in ('train', 'val', 'test')):
            for split in ('train', 'val', 'test'):
                path = real_splits[split][0]
                sample = load_volume(path, max_frames=4)
                t, _, h, w = sample.kspace.shape
                ep = 0 if split == 'train' else None
                seed = mask_seed_for_volume(int(cfg['data']['mask_seed']), sample.volume_id, epoch=ep)
                m = generate_gro_mask(t, h, w, acceleration=8, seed=seed, sampling_mode='gro')
                self.assertEqual(m.dtype, torch.float32)
                self.assertTrue(set(torch.unique(m).tolist()).issubset({0.0, 1.0}))
                lines_pf = (m[:, 0, 0, :] > 0).sum(dim=-1)
                total_lines = int(w * t)
                sampled_lines = int(lines_pf.sum())
                print(
                    f'[test-mask-real] split={split} volume={sample.volume_id} '
                    f'total_lines={total_lines} sampled_lines={sampled_lines} '
                    f'actual_R(total/sampled)={total_lines / sampled_lines:.4f}',
                    flush=True,
                )

    def test_sens_rss_after_smoothing_scale_equivariance_and_verbose_acs(self):
        y = _rand_complex((3, 4, 32, 64), seed=101)
        mask = generate_gro_mask(3, 32, 64, acceleration=8, seed=17, sampling_mode='gro').to(DEVICE)
        mask_before = mask.clone()

        buf = io.StringIO()
        with redirect_stdout(buf):
            sens = estimate_sens_from_kspace(y, mask, calib_lines=16, smooth_sigma=2.0, eps=1e-6, verbose=True)
        out = buf.getvalue()
        self.assertIn('[acs_coverage][estimate_sens_from_kspace]', out)
        self.assertIn('coverage_per_frame=', out)
        self.assertIn('actual_R(total/sampled)=', out)

        # Verbose=False (training default) prints nothing.
        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            sens_quiet = estimate_sens_from_kspace(y, mask, calib_lines=16, smooth_sigma=2.0, eps=1e-6)
        self.assertEqual(buf2.getvalue(), '')
        self.assertTrue(torch.allclose(sens, sens_quiet, atol=1e-6))

        # Coverage matches manual count of central 16 lines; mask not modified/expanded.
        cov = acs_sampling_coverage(mask, calib_lines=16)
        w = mask.shape[-1]
        start = (w - 16) // 2
        manual = mask[:, 0, 0, start:start + 16].mean(dim=-1).cpu()
        self.assertTrue(torch.allclose(torch.tensor(cov['coverage_per_frame']), manual, atol=1e-6))
        self.assertTrue(torch.equal(mask, mask_before))
        self.assertEqual(cov['sampled_lines'], sum(cov['measured_lines_per_frame']))
        self.assertAlmostEqual(
            cov['actual_acceleration_total_over_sampled'],
            cov['total_lines'] / cov['sampled_lines'], places=6,
        )

        # Post-smoothing RSS normalization: unit RSS on signal pixels, no NaN/Inf.
        rss = sens.abs().square().sum(dim=-3).sqrt()
        self.assertTrue(torch.isfinite(sens.real).all() and torch.isfinite(sens.imag).all())
        self.assertLessEqual(float(rss.max()), 1.0 + 1e-5)
        self.assertGreater(float(rss.min()), 0.999)
        self.assertTrue(torch.allclose(rss, torch.ones_like(rss), atol=1e-4))
        stats = sensitivity_normalization_stats(sens)
        self.assertLess(abs(stats['rss_mean'] - 1.0), 1e-5)
        self.assertLess(stats['rss_std'], 1e-4)

        # Scale equivariance and binary-mask robustness.
        sens_c = estimate_sens_from_kspace(y * 3.7, mask, calib_lines=16, smooth_sigma=2.0)
        self.assertTrue(torch.allclose(sens_c, sens, atol=1e-4, rtol=1e-4))
        sens_2m = estimate_sens_from_kspace(y, 2.0 * mask, calib_lines=16, smooth_sigma=2.0)
        self.assertTrue(torch.allclose(sens_2m, sens, atol=1e-5, rtol=1e-5))
        y1, _ = prepare_observed_data(y, mask, calib_lines=16)
        y2, _ = prepare_observed_data(y, 2.0 * mask, calib_lines=16)
        self.assertTrue(torch.equal(y1, y2))

        # Zero-denominator safety on identically zero k-space.
        sens_zero = estimate_sens_from_kspace(torch.zeros_like(y), mask, calib_lines=16, smooth_sigma=2.0)
        self.assertTrue(torch.isfinite(sens_zero).all())
        self.assertTrue(torch.equal(sens_zero, torch.zeros_like(sens_zero)))

    def test_fixed_lambda_constant_and_complex_forward_backward_gradient_checks(self):
        model = _small_model(num_cascades=2, cg_iterations=3)
        self.assertEqual(CG_LAMBDA, 0.1)
        self.assertEqual(model.cg_lambda, 0.1)
        self.assertIsInstance(model.cg_lambda, float)
        self.assertFalse(isinstance(model.cg_lambda, (torch.Tensor, torch.nn.Parameter)))
        for name, _ in model.named_parameters():
            self.assertNotIn('lambda', name.lower())
            self.assertNotIn('rho', name.lower())

        # End-to-end complex forward/backward w.r.t. real and imaginary parts of y.
        gen = torch.Generator().manual_seed(202)
        re = torch.randn((1, 2, 32, 32), generator=gen).to(DEVICE).detach().requires_grad_(True)
        im = torch.randn((1, 2, 32, 32), generator=gen).to(DEVICE).detach().requires_grad_(True)
        y_in = torch.complex(re, im)
        mask = generate_gro_mask(1, 32, 32, acceleration=4, seed=3, sampling_mode='gro').to(DEVICE)
        sens = torch.ones((1, 2, 32, 32), dtype=torch.complex64, device=DEVICE) / math.sqrt(2.0)
        x_out, _ = model.step(y_in, mask, sens, state=None, frame_id=0, valid=True, sequence_id=0)
        loss = x_out.abs().mean()
        self.assertIsNotNone(loss.grad_fn)
        loss.backward()
        self.assertIsNotNone(re.grad)
        self.assertIsNotNone(im.grad)
        self.assertTrue(torch.isfinite(re.grad).all() and torch.isfinite(im.grad).all())
        self.assertGreater(float(re.grad.abs().sum() + im.grad.abs().sum()), 0.0)

        # CG forward/backward gradient check through SENSE normal operator.
        sens2 = _rand_complex((1, 2, 16, 16), seed=203)
        m2 = (generate_gro_mask(1, 16, 16, acceleration=2, seed=5, sampling_mode='gro').to(DEVICE) > 0).float()
        lam = 0.1

        def normal_op(v):
            return sense_adjoint(sense_forward(v, sens2, m2), sens2, m2) + lam * v

        def cg_loss(y_rhs):
            sol = complex_cg(normal_op, rhs=y_rhs, x0=torch.zeros_like(y_rhs), steps=5)
            return sol.abs().square().mean()

        yr = torch.randn((1, 16, 16), generator=gen).to(DEVICE).detach().requires_grad_(True)
        yi = torch.randn((1, 16, 16), generator=gen).to(DEVICE).detach().requires_grad_(True)
        loss_cg = cg_loss(torch.complex(yr, yi))
        loss_cg.backward()
        self.assertTrue(torch.isfinite(yr.grad).all() and torch.isfinite(yi.grad).all())

        delta = 1e-3
        d_dir = torch.randn((1, 16, 16), generator=gen).to(DEVICE)
        with torch.no_grad():
            l_plus = cg_loss(torch.complex(yr.detach() + delta * d_dir, yi.detach()))
            l_minus = cg_loss(torch.complex(yr.detach() - delta * d_dir, yi.detach()))
        fd = float((l_plus - l_minus) / (2.0 * delta))
        analytic = float((yr.grad.detach() * d_dir).sum())
        self.assertTrue(math.isclose(fd, analytic, rel_tol=5e-2, abs_tol=1e-3),
                        msg=f'CG grad mismatch: fd={fd} analytic={analytic}')

        # Lambda directional gradient check (local variable only; model lambda stays fixed 0.1).
        x0_c = _rand_complex((1, 16, 16), seed=204)
        rhs_c = _rand_complex((1, 16, 16), seed=205)
        lam_var = torch.tensor(0.1, device=DEVICE, dtype=torch.float32, requires_grad=True)

        def lam_loss(lval):
            op_l = lambda v: sense_adjoint(sense_forward(v, sens2, m2), sens2, m2) + lval * v
            sol = complex_cg(op_l, rhs=rhs_c, x0=x0_c, steps=5)
            return sol.abs().square().mean()

        loss_l = lam_loss(lam_var)
        loss_l.backward()
        self.assertIsNotNone(lam_var.grad)
        self.assertTrue(torch.isfinite(lam_var.grad).all())
        self.assertNotAlmostEqual(float(lam_var.grad), 0.0, places=6)
        with torch.no_grad():
            l_l_plus = lam_loss(torch.tensor(0.1 + 1e-3, device=DEVICE, dtype=torch.float32))
            l_l_minus = lam_loss(torch.tensor(0.1 - 1e-3, device=DEVICE, dtype=torch.float32))
        fd_lam = float((l_l_plus - l_l_minus) / 2e-3)
        self.assertTrue(math.isclose(fd_lam, float(lam_var.grad), rel_tol=5e-2, abs_tol=1e-3),
                        msg=f'lambda grad mismatch: fd={fd_lam} autograd={float(lam_var.grad)}')
        # Model constant untouched.
        self.assertEqual(model.cg_lambda, 0.1)
        self.assertEqual(CG_LAMBDA, 0.1)

    def test_causality_default_spec_and_step_diagnostics(self):
        model = _small_model(num_cascades=2, cg_iterations=2).eval()
        t, c, h, w = 4, 2, 32, 64
        full_k = _rand_complex((t, c, h, w), seed=301)
        target_mag = full_k.abs().sum(dim=1)
        sample = types.SimpleNamespace(kspace=full_k, target_mag=target_mag, volume_id='causal_spec_vol')
        cfg = load_config(CONFIG_FILE, [
            'data.acceleration=8', 'data.sampling_mode=gro', 'data.calib_lines=16', 'data.sens_smooth_sigma=2.0',
            'data.max_frames=4',
        ])
        y1, m1, s1, target1 = prepare_tensors(sample, cfg, DEVICE, epoch=None)
        # Verify y support is a subset of mask support and mask is binary {0,1}.
        self.assertTrue(set(torch.unique(m1).tolist()).issubset({0.0, 1.0}))
        unmeasured = ~(m1.bool().expand_as(y1))
        self.assertTrue(torch.all(y1[unmeasured] == 0))

        full_k2 = full_k.clone()
        full_k2[3] = full_k2[3] * -3.0 + _rand_complex((c, h, w), seed=302) * 10.0
        # Perturb unmeasured entries of earlier frames too.
        sub_k = full_k2[:3]
        unm_early = unmeasured[0, :3]
        sub_k[unm_early] = sub_k[unm_early] + 100.0
        sample2 = types.SimpleNamespace(kspace=full_k2, target_mag=target_mag, volume_id='causal_spec_vol')
        y2, m2, s2, _ = prepare_tensors(sample2, cfg, DEVICE, epoch=None)
        self.assertTrue(torch.equal(m1, m2))
        self.assertTrue(torch.allclose(y1[:, :3], y2[:, :3], atol=1e-6))
        self.assertTrue(torch.allclose(s1[:, :3], s2[:, :3], atol=1e-6))
        with torch.no_grad():
            out1 = model.forward_sequence(y1, m1, s1, sequence_id=9)
            out2 = model.forward_sequence(y2, m2, s2, sequence_id=9)
        self.assertTrue(torch.allclose(out1[:, :3], out2[:, :3], atol=1e-5, rtol=1e-5))
        self.assertFalse(torch.allclose(out1[:, 3], out2[:, 3], atol=1e-5, rtol=1e-5))

        # Step diagnostics: default 2-tuple unchanged; frame 0 gate None, frame 1 gate stats present.
        y_s, m_s, s_s = _make_sequence(t=2, c=2, h=32, w=32, seed=55)
        out_pair = model.step(y_s[:, 0], m_s[:, 0], s_s[:, 0], state=None, frame_id=0)
        self.assertEqual(len(out_pair), 2)
        x0, st0, d0 = model.step(
            y_s[:, 0], m_s[:, 0], s_s[:, 0], state=None, frame_id=0, return_diagnostics=True,
        )
        self.assertTrue(torch.equal(x0, out_pair[0]))
        self.assertIsNone(d0['gate_mean'])
        self.assertIsNone(d0['gate_std'])
        self.assertAlmostEqual(d0['alpha_mean'], 0.01, places=6)
        self.assertAlmostEqual(d0['alpha_std'], 0.0, places=7)
        self.assertEqual(d0['linear_system_relative_residual'].shape, (1,))
        self.assertTrue(torch.isfinite(d0['linear_system_relative_residual']).all())

        _, st1, d1 = model.step(
            y_s[:, 1], m_s[:, 1], s_s[:, 1], state=st0, frame_id=1, return_diagnostics=True,
        )
        self.assertIsNotNone(d1['gate_mean'])
        self.assertIsNotNone(d1['gate_std'])
        self.assertTrue(0.0 <= d1['gate_mean'] <= 1.0)
        self.assertTrue(0.0 <= d1['gate_std'] <= 0.5)
        self.assertTrue(math.isfinite(d1['linear_system_relative_residual_mean']))
        self.assertTrue(0.0 <= d1['linear_system_relative_residual_mean'] < 1.0)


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
        m1 = generate_gro_mask(4, 64, 128, acceleration=8, seed=7, sampling_mode='gro')
        m2 = generate_gro_mask(4, 64, 128, acceleration=8, seed=7, sampling_mode='gro')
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
            res = prepare_dataset(root, manifest, acceleration=4, calib_lines=4, smooth_sigma=1.0, sampling_mode='gro')
            self.assertEqual(res['manifest']['counts'], {'train': 1, 'val': 1, 'test': 1})
            self.assertFalse(res['report']['patient_isolation']['patient_ids_available'])
            self.assertIn('volume', res['report']['patient_isolation']['limitation'])
            self.assertTrue(manifest.is_file())
            reused = prepare_dataset(root, manifest, acceleration=4, calib_lines=4, smooth_sigma=1.0, sampling_mode='gro')
            self.assertTrue(reused['reused'])
            self.assertIn('patient_isolation', reused['report'])

    def test_acs_coverage_sensitivity_normalization_full_and_baselines(self):
        mask = torch.zeros((2, 1, 8, 16))
        mask[0, 0, :, :] = 1.0
        mask[1, 0, :, 4] = 1.0
        mask[1, 0, :, 6] = 1.0
        cov = acs_coverage(mask, calib_lines=8)
        self.assertEqual(cov['acs_window'], [0, 16])
        self.assertEqual(cov['calib_window'], [4, 12])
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

            mask_full = generate_gro_mask(3, 32, 32, acceleration=4, seed=7, sampling_mode='gro').to(DEVICE)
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
            cfg = load_config(CONFIG_FILE, ['data.acceleration=4', 'data.sampling_mode=gro', 'data.calib_lines=8', 'data.sens_smooth_sigma=1.0'])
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
            mask = generate_gro_mask(3, 32, 32, acceleration=4, seed=99, sampling_mode='gro').unsqueeze(0).to(DEVICE)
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

