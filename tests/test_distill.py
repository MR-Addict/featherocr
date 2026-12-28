import unittest

try:
    import torch
except ModuleNotFoundError:
    raise unittest.SkipTest('PyTorch is required for distillation tests')

from train.distill import (ALPHABET, NUM_CLASSES, align_sequence_length,
                           collapsed_char_kl_loss, frame_kl_loss, pack_topk,
                           project_vocab_probs, teacher_gate_weights,
                           unpack_topk)


class DistillTest(unittest.TestCase):
    def test_constants_match_feather_vocab(self):
        self.assertEqual(NUM_CLASSES, 63)
        self.assertEqual(len(ALPHABET), 62)
        self.assertEqual(NUM_CLASSES, len(ALPHABET) + 1)

    def test_project_vocab_probs_gathers_and_renormalizes(self):
        torch.manual_seed(0)
        probs = torch.rand(2, 3, 10, dtype=torch.float64)
        probs = probs / probs.sum(-1, keepdim=True)
        order = [0, 2, 4, 6, 8, 9]
        out = project_vocab_probs(probs, order)
        self.assertEqual(out.shape, (2, 3, len(order)))
        self.assertEqual(out.dtype, torch.float64)
        expected = probs[..., order]
        expected = expected / expected.sum(-1, keepdim=True)
        self.assertTrue(torch.allclose(out, expected, atol=1e-12))
        self.assertTrue(bool((out >= 0).all()))
        self.assertTrue(torch.allclose(out.sum(-1), torch.ones(2, 3, dtype=torch.float64),
                                       atol=1e-12))

    def test_project_vocab_probs_zero_mass_and_invalid_order(self):
        probs = torch.zeros(2, 5)
        out = project_vocab_probs(probs, [0, 1, 2])
        self.assertTrue(torch.allclose(out, torch.full((2, 3), 1 / 3)))
        self.assertTrue(torch.allclose(out.sum(-1), torch.ones(2)))
        with self.assertRaises(IndexError):
            project_vocab_probs(probs, [0, 5])
        with self.assertRaises(ValueError):
            project_vocab_probs(probs, [])
        with self.assertRaises(ValueError):
            project_vocab_probs(torch.tensor([]), [0])

    def test_align_sequence_length_identity_interpolation_and_normalization(self):
        probs = torch.softmax(torch.randn(2, 7, 5), dim=-1)
        same = align_sequence_length(probs, 7)
        self.assertIs(same, probs)
        unbatched = align_sequence_length(probs[0], 7)
        self.assertEqual(unbatched.shape, (7, 5))

        up = align_sequence_length(probs, 12)
        self.assertEqual(up.shape, (2, 12, 5))
        self.assertTrue(bool((up >= 0).all()))
        self.assertTrue(torch.allclose(up.sum(-1), torch.ones(2, 12), atol=1e-6))

        down = align_sequence_length(probs[0], 4)
        self.assertEqual(down.shape, (4, 5))
        self.assertTrue(torch.allclose(down.sum(-1), torch.ones(4), atol=1e-6))

        zero = torch.zeros(3, 4, 5)
        normalized = align_sequence_length(zero, 6)
        self.assertTrue(torch.allclose(normalized, torch.full((3, 6, 5), 0.2)))
        with self.assertRaises(ValueError):
            align_sequence_length(probs, 0)
        with self.assertRaises(ValueError):
            align_sequence_length(probs.reshape(-1), 3)
        with self.assertRaises(ValueError):
            align_sequence_length(torch.zeros(2, 0, 5), 3)

    def test_pack_unpack_roundtrip_and_row_sums(self):
        torch.manual_seed(1)
        probs = torch.softmax(torch.randn(2, 4, 63), dim=-1)
        indices, values = pack_topk(probs, k=8)
        self.assertEqual(indices.shape, (2, 4, 8))
        self.assertEqual(values.shape, (2, 4, 8))
        self.assertEqual(indices.dtype, torch.uint8)
        self.assertEqual(values.dtype, torch.float16)
        restored = unpack_topk(indices, values)
        self.assertEqual(restored.shape, probs.shape)
        self.assertEqual(restored.dtype, torch.float32)
        self.assertTrue(bool((restored >= 0).all()))
        self.assertTrue(torch.allclose(restored.sum(-1), torch.ones(2, 4), atol=1e-5))
        # Top-k mass is preserved to float16 precision and residual is uniform.
        for row in range(2):
            for step in range(4):
                dense = probs[row, step]
                top_idx = indices[row, step].long()
                top_vals = values[row, step].float()
                self.assertTrue(torch.allclose(
                    restored[row, step, top_idx], top_vals, atol=2e-3))
                mask = torch.ones(63, dtype=torch.bool)
                mask[top_idx] = False
                residual = (1 - top_vals.sum()).clamp_min(0)
                expected = residual / (63 - 8)
                self.assertTrue(torch.allclose(
                    restored[row, step, mask],
                    expected.expand_as(restored[row, step, mask]),
                    atol=2e-3))
                self.assertTrue(torch.allclose(restored[row, step], dense,
                                               atol=0.06))

    def test_unpack_topk_edge_cases(self):
        # Full top-k with tiny residual and all-zero packed values.
        indices = torch.arange(4, dtype=torch.uint8).reshape(1, 1, 4)
        values = torch.full((1, 1, 4), 0.25, dtype=torch.float16)
        full = unpack_topk(indices, values, num_classes=4)
        self.assertTrue(torch.allclose(full.sum(-1), torch.ones(1, 1), atol=1e-6))
        zeros = unpack_topk(indices, torch.zeros_like(values), num_classes=4)
        self.assertTrue(torch.allclose(zeros, torch.full((1, 1, 4), 0.25)))

        # Duplicate indices still produce a valid probability distribution.
        dup_idx = torch.tensor([[[1, 1]]], dtype=torch.uint8)
        dup_val = torch.tensor([[[0.2, 0.2]]], dtype=torch.float16)
        dup = unpack_topk(dup_idx, dup_val, num_classes=3)
        self.assertTrue(torch.allclose(dup.sum(-1), torch.ones(1, 1), atol=1e-6))
        self.assertTrue(bool((dup >= 0).all()))
        self.assertAlmostEqual(float(dup[0, 0, 0].detach()), 0.3, places=3)
        self.assertAlmostEqual(float(dup[0, 0, 1].detach()), 0.4, places=3)

        # Values summing above one are rescaled safely.
        over = unpack_topk(
            torch.tensor([[[0, 1]]], dtype=torch.uint8),
            torch.tensor([[[0.8, 0.4]]], dtype=torch.float16), num_classes=3)
        self.assertTrue(torch.allclose(over.sum(-1), torch.ones(1, 1), atol=1e-6))

        with self.assertRaises(ValueError):
            unpack_topk(indices, values[:, :, :3])
        with self.assertRaises(ValueError):
            unpack_topk(torch.tensor([[[3]]], dtype=torch.uint8),
                        torch.ones(1, 1, 1), num_classes=3)
        with self.assertRaises(ValueError):
            pack_topk(torch.zeros(2, 3), k=4)
        with self.assertRaises(ValueError):
            pack_topk(torch.zeros(2, 3), k=0)

    def test_frame_kl_loss_zero_nonnegative_gradient_and_mask(self):
        torch.manual_seed(2)
        probs = torch.softmax(torch.randn(3, 5, 63), dim=-1)
        logits = torch.log(probs.clamp_min(1e-8)).requires_grad_(True)
        same = frame_kl_loss(logits, probs, temperature=2.0)
        self.assertAlmostEqual(float(same.detach()), 0.0, places=5)
        self.assertTrue(torch.isfinite(same))

        student = torch.randn(3, 5, 63)
        loss = frame_kl_loss(student, probs, temperature=2.0)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreaterEqual(float(loss), 0.0)

        # Per-frame non-negativity and finite gradients.
        student_req = student.clone().requires_grad_(True)
        masked_loss = frame_kl_loss(
            student_req, probs, temperature=1.5,
            mask=torch.tensor([1.0, 0.0, 0.5]))
        masked_loss.backward()
        self.assertTrue(torch.isfinite(student_req.grad).all())
        self.assertTrue(bool((student_req.grad[1] == 0).all()))
        self.assertTrue(bool((student_req.grad != 0).any()))
        self.assertGreaterEqual(float(masked_loss.detach()), 0.0)

        # Mask weighting equals a manual reduction of per-frame losses.
        frames = frame_kl_loss(student, probs, temperature=1.0)
        full = frame_kl_loss(student, probs, temperature=1.0,
                             mask=torch.ones(3))
        self.assertAlmostEqual(float(frames), float(full), places=6)
        only_second = frame_kl_loss(student, probs, temperature=1.0,
                                    mask=torch.tensor([0.0, 1.0, 0.0]))
        manual = frame_kl_loss(student[1:2], probs[1:2], temperature=1.0)
        self.assertAlmostEqual(float(only_second), float(manual), places=6)

        zero_mask = frame_kl_loss(student, probs, mask=torch.zeros(3))
        self.assertEqual(float(zero_mask), 0.0)
        self.assertTrue(torch.isfinite(zero_mask))

        # Unbatched inputs and scalar mask.
        single = frame_kl_loss(student[0], probs[0], mask=torch.tensor(1.0))
        self.assertAlmostEqual(
            float(single),
            float(frame_kl_loss(student[0:1], probs[0:1], mask=torch.tensor([1.0]))),
            places=6)
        with self.assertRaises(ValueError):
            frame_kl_loss(student, probs, temperature=0)
        with self.assertRaises(ValueError):
            frame_kl_loss(student, probs[..., :10])
        with self.assertRaises(ValueError):
            frame_kl_loss(student, probs, mask=torch.ones(2))

    def test_frame_kl_loss_zero_teacher_probs_is_finite(self):
        student = torch.randn(2, 3, 4, requires_grad=True)
        teacher = torch.zeros(2, 3, 4)
        loss = frame_kl_loss(student, teacher)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreaterEqual(float(loss.detach()), 0.0)
        loss.backward()
        self.assertTrue(torch.isfinite(student.grad).all())

    def test_collapsed_char_kl_time_shift_invariance(self):
        torch.manual_seed(3)
        student = torch.randn(3, 12, 63, dtype=torch.float64)
        teacher = torch.softmax(torch.randn(3, 12, 63, dtype=torch.float64), dim=-1)
        mask = torch.tensor([1.0, 0.5, 0.75], dtype=torch.float64)
        base = collapsed_char_kl_loss(
            student, teacher, temperature=2.0, mask=mask, blank_weight=0.5)
        for shift in (-5, -2, -1, 1, 2, 5):
            shifted_teacher = torch.roll(teacher, shifts=shift, dims=1)
            shifted = collapsed_char_kl_loss(
                student, shifted_teacher, temperature=2.0, mask=mask,
                blank_weight=0.5)
            self.assertLess(abs(float(shifted - base)), 1e-6)
        # The same invariance holds for the student time axis.
        for shift in (-2, 2, 5):
            shifted_student = torch.roll(student, shifts=shift, dims=1)
            shifted = collapsed_char_kl_loss(
                shifted_student, teacher, temperature=2.0, mask=mask,
                blank_weight=0.5)
            self.assertLess(abs(float(shifted - base)), 1e-6)

    def test_collapsed_char_kl_zero_nonnegative_grad_and_mask(self):
        torch.manual_seed(4)
        probs = torch.softmax(torch.randn(3, 9, 63), dim=-1)
        logits = torch.log(probs.clamp_min(1e-8)).requires_grad_(True)
        same = collapsed_char_kl_loss(logits, probs, temperature=2.0)
        self.assertAlmostEqual(float(same.detach()), 0.0, places=5)
        self.assertTrue(torch.isfinite(same))

        student = torch.randn(3, 9, 63)
        loss = collapsed_char_kl_loss(student, probs, temperature=2.0)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreaterEqual(float(loss), 0.0)

        student_req = student.clone().requires_grad_(True)
        masked_loss = collapsed_char_kl_loss(
            student_req, probs, temperature=1.5,
            mask=torch.tensor([1.0, 0.0, 0.5]), blank_weight=0.5)
        masked_loss.backward()
        self.assertTrue(torch.isfinite(student_req.grad).all())
        self.assertTrue(bool((student_req.grad[1] == 0).all()))
        self.assertTrue(bool((student_req.grad != 0).any()))
        self.assertGreaterEqual(float(masked_loss.detach()), 0.0)

        full = collapsed_char_kl_loss(
            student, probs, temperature=1.0, mask=torch.ones(3))
        self.assertAlmostEqual(
            float(collapsed_char_kl_loss(student, probs, temperature=1.0)),
            float(full), places=6)
        only_second = collapsed_char_kl_loss(
            student, probs, temperature=1.0,
            mask=torch.tensor([0.0, 1.0, 0.0]))
        manual = collapsed_char_kl_loss(
            student[1:2], probs[1:2], temperature=1.0)
        self.assertAlmostEqual(float(only_second), float(manual), places=6)

        zero_mask = collapsed_char_kl_loss(
            student, probs, mask=torch.zeros(3))
        self.assertEqual(float(zero_mask), 0.0)
        self.assertTrue(torch.isfinite(zero_mask))

        # Unbatched inputs and scalar mask.
        single = collapsed_char_kl_loss(
            student[0], probs[0], mask=torch.tensor(1.0))
        self.assertAlmostEqual(
            float(single),
            float(collapsed_char_kl_loss(
                student[0:1], probs[0:1], mask=torch.tensor([1.0]))),
            places=6)
        with self.assertRaises(ValueError):
            collapsed_char_kl_loss(student, probs, temperature=0)
        with self.assertRaises(ValueError):
            collapsed_char_kl_loss(student, probs[..., :10])
        with self.assertRaises(ValueError):
            collapsed_char_kl_loss(student, probs, mask=torch.ones(2))

    def test_collapsed_char_kl_zero_teacher_probs_is_finite(self):
        student = torch.randn(2, 4, 63, requires_grad=True)
        teacher = torch.zeros(2, 4, 63)
        loss = collapsed_char_kl_loss(student, teacher)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreaterEqual(float(loss.detach()), 0.0)
        loss.backward()
        self.assertTrue(torch.isfinite(student.grad).all())

    def test_teacher_gate_weights_domain_and_mismatch(self):
        preds = ['abc', 'abc', 'xyz', 'xyz', 'CAT', 'bad', 'ok']
        labels = ['abc', 'abc', 'xyz', 'xyz', 'cat', 'good', 'ok']
        sources = ['hiertext', 'textocr', 'captcha', 'synth', 'real_meter',
                   'industrial', 'unknown_source']
        weights = teacher_gate_weights(preds, labels, sources)
        expected = torch.tensor([1.0, 1.0, 0.25, 0.25, 0.0, 0.0, 0.25])
        self.assertEqual(weights.dtype, torch.float32)
        self.assertTrue(torch.allclose(weights, expected))

        relaxed = teacher_gate_weights(
            preds, labels, sources, real_weight=0.9, captcha_weight=0.1,
            require_match=False)
        self.assertTrue(torch.allclose(
            relaxed, torch.tensor([0.9, 0.9, 0.1, 0.1, 0.9, 0.9, 0.1])))

        custom = teacher_gate_weights(
            ['a', 'a'], ['a', 'b'], ['seg7', 'iiit5k'],
            real_weight=2.0, mismatch_weight=0.3)
        self.assertTrue(torch.allclose(custom, torch.tensor([2.0, 0.3])))
        all_real = teacher_gate_weights(
            ['a'] * 7, ['a'] * 7,
            ['hiertext', 'textocr', 'real_natural', 'real_meter',
             'industrial', 'seg7', 'iiit5k'])
        self.assertTrue(torch.allclose(all_real, torch.ones(7)))
        with self.assertRaises(ValueError):
            teacher_gate_weights(['a'], ['a', 'b'], ['hiertext'])


class DistillModuleTest(unittest.TestCase):
    def test_kl_is_usable_module_loss(self):
        criterion = lambda logits, target: frame_kl_loss(logits, target)
        logits = torch.randn(2, 4, 8, requires_grad=True)
        target = torch.softmax(torch.randn(2, 4, 8), dim=-1)
        loss = criterion(logits, target)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertIsInstance(loss, torch.Tensor)


if __name__ == '__main__':
    unittest.main()
