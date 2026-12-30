"""Focused tests for history."""

from __future__ import annotations

from tests._support import (
    DEVICE,
    _make_sequence,
    _rand_complex,
    _small_model,
    magnitude_l1_loss,
    torch,
    unittest,
)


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

