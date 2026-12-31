"""Tests for causal image history and the shared execution paths."""

import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from tests._support import _write_consistent_h5, torch

from streaming_chm.concat_vn import ConcatVN
from streaming_chm.config import build_model, load_checkpoint, load_config, validate_config
from streaming_chm.cuda_graph import CudaGraphFrameRunner, FrameGraphModule, FrameInferGraph
from streaming_chm.data import prepare_dataset
from streaming_chm.evaluation import run_evaluate
from streaming_chm.fft_sense import sense_adjoint
from streaming_chm.losses import streaming_chm_loss
from streaming_chm.training import run_train
from streaming_chm.visualization import save_reconstruction_overview


def make_model(history_length=2):
    return ConcatVN(num_cascades=2, cg_iterations=2, history_length=history_length,
                    encoder_channels=(4, 8), num_pool_layers=1)


def inputs(batch=2, device='cpu'):
    torch.manual_seed(42)
    y = torch.randn(batch, 2, 16, 16, dtype=torch.complex64, device=device)
    sens = torch.randn_like(y)
    sens = sens / sens.abs().square().sum(1, keepdim=True).sqrt()
    mask = (torch.rand(batch, 1, 16, 16, device=device) > 0.5).float()
    return y * mask, mask, sens


class TestConcatVN(unittest.TestCase):
    def setUp(self):
        self.rng_state = torch.get_rng_state()

    def tearDown(self):
        torch.set_rng_state(self.rng_state)

    def test_config_and_checkpoint_state_dict(self):
        cfg = load_config(Path(__file__).resolve().parents[1] / 'configs/concat_vn.yaml')
        cfg['model'].update(num_cascades=2, encoder_channels=[4, 8], num_pool_layers=1)
        model = build_model(cfg)
        self.assertIsInstance(model, ConcatVN)
        self.assertEqual(model.encoder.stem.conv1.in_channels, 6)
        self.assertIsNone(model.chms)
        self.assertFalse(any('chms.' in k for k in model.state_dict()))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'model.pt'
            torch.save(model.state_dict(), path)
            restored = build_model(cfg)
            restored.load_state_dict(torch.load(path, map_location='cpu'), strict=True)
            for a, b in zip(model.parameters(), restored.parameters()):
                self.assertTrue(torch.equal(a, b))
        self.assertEqual(make_model(0).encoder.stem.conv1.in_channels, 2)
        self.assertEqual(make_model(3).encoder.stem.conv1.in_channels, 8)
        with self.assertRaises(ValueError):
            validate_config({'model': {'architecture': 'concat_vn', 'image_representation': 'magnitude',
                                       'input_channels': 1, 'output_channels': 1}})

    def test_history_order_scale_and_final_cg(self):
        model = make_model().eval()
        state = None
        previous = []
        captured = []
        hook = model.encoder.register_forward_pre_hook(lambda module, args: captured.append(args[0].detach().clone()))
        with torch.no_grad():
            for ti in range(4):
                y, mask, sens = inputs()
                y = y * (ti + 1)
                captured.clear()
                x, state = model.step(y, mask, sens, state=state, frame_id=ti, sequence_id=7)
                self.assertEqual(len(captured), model.num_cascades)
                ahy = sense_adjoint(y, sens, mask)
                scale = ahy.abs().square().mean((-2, -1), keepdim=True).sqrt().clamp_min(1e-6)
                for enc in captured:
                    self.assertEqual(enc.shape, (2, 6, 16, 16))
                    for lag in (1, 2):
                        pair = enc[:, 2 * lag:2 * lag + 2]
                        if len(previous) >= lag:
                            expected = torch.stack((previous[-lag].real / scale,
                                                    previous[-lag].imag / scale), dim=1)
                            torch.testing.assert_close(pair, expected, atol=2e-5, rtol=2e-5)
                        else:
                            self.assertEqual(torch.count_nonzero(pair).item(), 0)
                previous.append(x.detach().clone())
                self.assertEqual(state.frame_ids[0], list(range(max(0, ti - 1), ti + 1)))
                torch.testing.assert_close(state.histories[0][-1].feature[0], x[0])
                self.assertFalse(state.histories[0][-1].feature.requires_grad)
        hook.remove()

    def test_batch_reset_invalid_and_detach(self):
        model = make_model()
        y, mask, sens = inputs()
        y.requires_grad_()
        x, state = model.step(y, mask, sens, sequence_id=[1, 2], valid=[True, False])
        self.assertEqual([len(q) for q in state.histories], [1, 0])
        captured = []
        hook = model.encoder.register_forward_pre_hook(lambda module, args: captured.append(args[0].detach().clone()))
        y2, mask2, sens2 = inputs()
        y2.requires_grad_()
        x2, state = model.step(y2, mask2, sens2, state=state, frame_id=1, sequence_id=[3, 2])
        hook.remove()
        self.assertEqual(torch.count_nonzero(captured[0][:, 2:]).item(), 0)
        self.assertEqual(state.sequence_ids, [3, 2])
        self.assertEqual(state.frame_ids, [[1], [1]])
        self.assertIsNone(torch.autograd.grad(x2.abs().mean(), y, allow_unused=True)[0])
        x2.abs().mean().backward()
        self.assertIsNotNone(y2.grad)
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.parameters()))

    def test_sequence_causality_and_zero_history(self):
        model = make_model(0).eval()
        y, mask, sens = inputs(batch=1)
        x, state = model.step(y, mask, sens)
        self.assertEqual(len(state), 0)
        self.assertTrue(torch.isfinite(x).all())
        model = make_model().eval()
        ys = torch.stack((y, y * 2, y * 3), dim=1)
        masks = mask[:, None].expand(-1, 3, -1, -1, -1)
        senses = sens[:, None].expand_as(ys)
        with torch.no_grad():
            a = model.forward_sequence(ys, masks, senses)
            changed = ys.clone()
            changed[:, 2] *= 10
            b = model.forward_sequence(changed, masks, senses)
        torch.testing.assert_close(a[:, :2], b[:, :2])

    def test_training_resume_and_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / 'data'
            data.mkdir()
            for i in range(4):
                _write_consistent_h5(data / f'vol_{i}.h5', seed=i, t=3, c=2, h=32, w=32)
            manifest = root / 'split.json'
            prepare_dataset(data, manifest, seed=42, acceleration=4, acs_lines=8,
                            calib_lines=8, smooth_sigma=1.0)
            config = Path(__file__).resolve().parents[1] / 'configs/concat_vn.yaml'
            cfg = load_config(config, [
                f'data.root={data}', f'data.split_manifest={manifest}', 'data.acceleration=4',
                'data.acs_lines=8', 'data.calib_lines=8', 'model.num_cascades=2',
                'model.cg_iterations=2', 'model.encoder_channels=[4,8]', 'model.num_pool_layers=1',
                'trainer.device=cpu', 'trainer.epochs=1', f'trainer.output_dir={root / "run"}',
            ])
            with redirect_stdout(StringIO()):
                self.assertEqual(run_train(cfg), 0)
                checkpoint = root / 'run/checkpoints/last.pt'
                saved = load_checkpoint(checkpoint, require_resume=True)
                self.assertEqual(saved['config']['model']['architecture'], 'concat_vn')
                cfg['trainer'].update(epochs=2, resume=str(checkpoint))
                self.assertEqual(run_train(cfg), 0)
                self.assertEqual(run_evaluate(cfg, checkpoint=str(checkpoint),
                                              output=str(root / 'metrics.json'), save_visualizations=True,
                                              visualization_dir=str(root / 'figures')), 0)
            self.assertTrue((root / 'metrics.json').is_file())
            self.assertEqual(len(list((root / 'figures').glob('*_overview.png'))), 1)

    def test_overview_pagination(self):
        target = torch.rand(1, 3, 16, 16)
        metrics = {'psnr': torch.tensor([20., 21., 22.]), 'ssim': torch.tensor([0.7, 0.8, 0.9])}
        with tempfile.TemporaryDirectory() as tmp:
            paths = save_reconstruction_overview(
                target, target * 0.5, target * 0.9, metrics, metrics,
                'Concat-VN test', Path(tmp) / 'overview.png', cascades=2, frames_per_page=2,
            )
            self.assertEqual([p.name for p in paths], ['overview_part01.png', 'overview_part02.png'])
            self.assertTrue(all(p.is_file() and p.stat().st_size > 0 for p in paths))

    def test_graph_modules_match_eager(self):
        model = make_model().eval()
        y, mask, sens = inputs(batch=1)
        target = torch.rand(1, 16, 16)
        module = FrameGraphModule(model, 16, 16, 'fixed_topk', 'cosine',
                                  0.8, 0.2, 1.0, 0.0, torch.device('cpu'))
        with patch.object(FrameInferGraph, '_capture', lambda self: None):
            infer = FrameInferGraph(model, (2, 16, 16), 'fixed_topk', 'cosine',
                                    None, 0.0, False, 0, torch.device('cpu'))
        state = None
        for ti in range(3):
            yt = y * (ti + 1)
            x, state = model.step(yt, mask, sens, state=state, frame_id=ti)
            out = module(yt, mask, sens, target, torch.tensor(0.), torch.tensor(0.), torch.tensor(1.))
            expected = streaming_chm_loss(x, target, yt, mask, sens, l1_weight=0.8,
                                          ssim_weight=0.2, lambda_dc=1.0, lambda_grad=0.0)
            torch.testing.assert_close(out[0], expected['total_loss'], atol=2e-5, rtol=2e-5)
            out[0].backward()
            module.update_history(out[8])
            torch.testing.assert_close(out[8][0], state.histories[0][-1].feature)
            infer.buf_y.copy_(yt)
            infer.buf_mask.copy_(mask)
            infer.buf_sens.copy_(sens)
            with torch.no_grad():
                infer._run_once()
            torch.testing.assert_close(infer.out_x, x, atol=2e-5, rtol=2e-5)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_cuda_graph_capture_and_replay(self):
        model = make_model().cuda().eval()
        y, mask, sens = inputs(batch=1, device='cuda')
        target = torch.rand(1, 16, 16, device='cuda')
        schedule = model.resolve_chm_schedule()
        cfg = {'trainer': {'l1_weight': 0.8, 'ssim_weight': 0.2, 'lambda_dc': 1.0,
                           'lambda_grad': 0.0, 'debug_logging': False}}
        runner = CudaGraphFrameRunner(model, cfg, torch.device('cuda'))
        self.assertTrue(runner.activate_stage(schedule, [(2, 16, 16)]))
        graph = runner.get((2, 16, 16))
        graph.reset_history()
        infer = FrameInferGraph(model, (2, 16, 16), 'fixed_topk', 'cosine',
                                None, 0.0, False, 0, torch.device('cuda'))
        state = None
        for ti in range(3):
            yt = y * (ti + 1)
            with torch.no_grad():
                x, state = model.step(yt, mask, sens, state=state, frame_id=ti)
                prediction = infer.step(yt, mask, sens)
                expected = streaming_chm_loss(x, target, yt, mask, sens, l1_weight=0.8,
                                              ssim_weight=0.2, lambda_dc=1.0, lambda_grad=0.0)
            torch.testing.assert_close(prediction, x, atol=2e-4, rtol=2e-4)
            model.zero_grad(set_to_none=True)
            out = graph(yt, mask, sens, target, torch.tensor(0., device='cuda'),
                        torch.tensor(0., device='cuda'), torch.tensor(1., device='cuda'))
            torch.testing.assert_close(out[0].detach(), expected['total_loss'], atol=2e-4, rtol=2e-4)
            out[0].backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
            graph.update_history(out[8])


if __name__ == '__main__':
    unittest.main()
