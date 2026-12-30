"""Focused tests for training."""

from __future__ import annotations

from tests._support import (
    CG_LAMBDA,
    CHECKPOINT_FORMAT,
    CONFIG_FILE,
    DEVICE,
    Path,
    _make_sequence,
    _rand_complex,
    _validate,
    _write_consistent_h5,
    build_model,
    build_scheduler,
    io,
    json,
    load_checkpoint,
    load_config,
    magnitude_l1_loss,
    math,
    per_frame_dc_loss,
    per_frame_dc_terms,
    per_frame_magnitude_l1,
    prepare_dataset,
    prepare_volume,
    redirect_stdout,
    resolve_split,
    run_evaluate,
    run_train,
    ssim_loss,
    streaming_chm_loss,
    summarize_metrics,
    summarize_timing,
    tempfile,
    torch,
    unittest,
    warmup_cosine_factor,
)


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
                'data.acceleration=4', 'data.sampling_mode=gro', 'data.calib_lines=8', 'data.sens_smooth_sigma=1.0',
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
            prep = prepare_dataset(root, manifest, seed=42, acceleration=4, calib_lines=8, smooth_sigma=1.0, sampling_mode='gro')
            self.assertEqual(prep['manifest']['counts'], {'train': 2, 'val': 1, 'test': 1})
            out = tmp / 'run'
            base_sets = [
                f'data.root={root}', f'data.split_manifest={manifest}',
                'model.num_cascades=2', 'model.cg_iterations=2', 'model.history_length=2',
                'trainer.device=' + str(DEVICE), 'trainer.lr=1e-3', 'trainer.min_lr=1e-5',
                'trainer.warmup_fraction=0.5', 'trainer.seed=42',
                'data.acceleration=4', 'data.sampling_mode=gro', 'data.calib_lines=8', 'data.sens_smooth_sigma=1.0',
            ]
            cfg = load_config(CONFIG_FILE, base_sets + ['trainer.epochs=2', f'trainer.output_dir={out}'])
            splits = resolve_split(cfg)
            train_count = len(splits['train'])
            train_buf = io.StringIO()
            with redirect_stdout(train_buf):
                rc = run_train(cfg)
            self.assertEqual(rc, 0)
            train_out = train_buf.getvalue()
            self.assertRegex(
                train_out,
                r'Epoch \[001/002\] \| LR: \d\.\d{2}e[+-]\d{2} \| Time: \d+\.\d{2}s',
            )
            self.assertRegex(
                train_out,
                r'Train \| Loss: \d+\.\d{6} \| L1: \d+\.\d{6} \| SSIM-L: \d+\.\d{6} \| DC: \d+\.\d{6}',
            )
            self.assertRegex(
                train_out,
                r'Val   \| Loss: \d+\.\d{6} \| PSNR: \d+\.\d{3} \| SSIM: \d+\.\d{4} '
                r'\| NRMSE: \d+\.\d{4} \| KRes: \d\.\d{3}e[+-]\d{2}',
            )
            self.assertFalse((out / 'debug_metrics.jsonl').exists())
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
            expected_epoch_keys = {
                'epoch', 'lr', 'train_l1_loss', 'train_ssim_loss', 'train_dc_loss',
                'train_total_loss', 'val_total_loss', 'val_psnr', 'val_ssim', 'val_nrmse',
                'val_kspace_residual', 'epoch_seconds',
            }
            self.assertEqual(len(records), 2)
            for r in records:
                self.assertEqual(set(r.keys()), expected_epoch_keys)
                self.assertIsInstance(r['epoch'], int)
                for key in expected_epoch_keys - {'epoch'}:
                    self.assertIsInstance(r[key], float, key)
                    self.assertTrue(math.isfinite(r[key]), key)
                self.assertGreater(r['lr'], 0.0)
                self.assertGreater(r['epoch_seconds'], 0.0)
            self.assertEqual(last['metrics'], records[-1])
            # Best checkpoints track best validation metrics in epoch records.
            exp_best_psnr = max(r['val_psnr'] for r in records)
            exp_best_ssim = max(r['val_ssim'] for r in records)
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
            for key, rec_key in (
                ('psnr', 'val_psnr'), ('ssim', 'val_ssim'), ('nrmse', 'val_nrmse'),
                ('total_loss', 'val_total_loss'), ('kspace_residual', 'val_kspace_residual'),
            ):
                self.assertAlmostEqual(records[-1][rec_key], final_val[key], places=5)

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
            self.assertIn('Epoch [002/002]', buf.getvalue())
            ck2 = load_checkpoint(out_res / 'checkpoints' / 'last.pt')
            self.assertEqual(ck2['epoch'], 2)
            self.assertEqual(ck2['global_step'], 2 * len(splits['train']))
            self.assertGreaterEqual(ck2['best_metrics']['best_psnr'], best_before['best_psnr'])
            resumed_records = [
                json.loads(line) for line in (out_res / 'metrics.jsonl').read_text().splitlines()
                if line.strip()
            ]
            self.assertEqual([r['epoch'] for r in resumed_records], [1, 2])
            for r in resumed_records:
                self.assertEqual(set(r.keys()), expected_epoch_keys)
            self.assertEqual(ck2['metrics'], resumed_records[-1])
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
            eval_out = eval_buf.getvalue()
            self.assertIn('[summary]', eval_out)
            for key in ('mag_l1', 'psnr', 'ssim', 'nrmse', 'kspace_residual',
                        'avg_frame_inference_ms', 'first_frame_latency_ms',
                        'steady_state_latency_ms', 'peak_memory_mb', 'num_parameters'):
                self.assertIn(key, eval_out)
            self.assertNotIn('[eval]', eval_out)
            self.assertNotIn('per_volume', eval_out)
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
                          'sensitivity_normalization', 'patient_isolation', 'sense_adjoint_rel_err',
                          'mask_value_check', 'mask_check', 'actual_R(total/sampled)',
                          'physics_check', 'baselines_summary', 'estimate_sens_from_kspace'):
                self.assertIn(token, out_text)
            self.assertIn('"all_binary_0_or_1": true', out_text)
            self.assertIn('"sense_adjoint_rel_err_lt_1e_5": true', out_text)

            # Timing aggregation helper with unequal lengths, including steady null.
            timing = summarize_timing([[10.0], [2.0, 4.0, 6.0], [8.0]])
            self.assertAlmostEqual(timing['avg_frame_inference_ms'], (10.0 + 12.0 + 8.0) / 5.0)
            self.assertAlmostEqual(timing['first_frame_ms'], (10.0 + 2.0 + 8.0) / 3.0)
            self.assertAlmostEqual(timing['steady_frame_ms'], 5.0)
            self.assertEqual(timing['frames'], 5)
            single = summarize_timing([[5.0], [7.0]])
            self.assertIsNone(single['steady_frame_ms'])
            self.assertAlmostEqual(single['avg_frame_inference_ms'], 6.0)


    def test_no_chm_training_logging_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            root = tmp / 'data'
            root.mkdir()
            for i in range(3):
                _write_consistent_h5(root / f'vol_{i}.h5', seed=300 + i, t=3, c=2, h=32, w=32)
            manifest = tmp / 'splits' / 'split_manifest.json'
            prepare_dataset(root, manifest, seed=42, acceleration=4, calib_lines=8, smooth_sigma=1.0, sampling_mode='gro')
            out = tmp / 'no_chm_run'
            cfg = load_config(CONFIG_FILE, [
                f'data.root={root}', f'data.split_manifest={manifest}',
                'model.use_chm=false', 'model.num_cascades=2', 'model.cg_iterations=1',
                f'trainer.device={DEVICE}', 'trainer.epochs=1', f'trainer.output_dir={out}',
                'trainer.debug_logging=true',
                'data.acceleration=4', 'data.sampling_mode=gro', 'data.calib_lines=8', 'data.sens_smooth_sigma=1.0',
            ])
            self.assertFalse(cfg['model']['use_chm'])
            with redirect_stdout(io.StringIO()):
                self.assertEqual(run_train(cfg), 0)
            records = [json.loads(line) for line in (out / 'metrics.jsonl').read_text().splitlines() if line.strip()]
            expected_epoch_keys = {
                'epoch', 'lr', 'train_l1_loss', 'train_ssim_loss', 'train_dc_loss',
                'train_total_loss', 'val_total_loss', 'val_psnr', 'val_ssim', 'val_nrmse',
                'val_kspace_residual', 'epoch_seconds',
            }
            self.assertEqual(len(records), 1)
            self.assertEqual(set(records[0].keys()), expected_epoch_keys)
            for key in expected_epoch_keys - {'epoch'}:
                self.assertTrue(math.isfinite(float(records[0][key])), key)
            debug_records = [
                json.loads(line) for line in (out / 'debug_metrics.jsonl').read_text().splitlines()
                if line.strip()
            ]
            self.assertEqual(len(debug_records), 1)
            debug_rec = debug_records[0]
            self.assertEqual(set(debug_rec.keys()), {
                'epoch', 'global_step', 'train_grad_norm_mean', 'train_grad_norm_max',
                'train_grad_clip_scale_mean', 'gate_alpha', 'gate_mean', 'lr_next',
            })
            for key in ('train_grad_norm_mean', 'train_grad_norm_max',
                        'train_grad_clip_scale_mean', 'lr_next'):
                self.assertTrue(math.isfinite(float(debug_rec[key])), key)
            self.assertTrue(0.0 < debug_rec['train_grad_clip_scale_mean'] <= 1.0)
            self.assertEqual(debug_rec['gate_alpha'], [])
            self.assertIsNone(debug_rec['gate_mean'])

