"""Unit tests for v0.18 GPU training & dual-teacher KD helpers (CPU-only)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'train') not in sys.path:
    sys.path.insert(0, str(ROOT / 'train'))

from distill import (  # noqa: E402
    NUM_CLASSES,
    assert_safe_manifest_path,
    dual_teacher_kd_loss,
    pack_topk,
    parse_source_weights,
    parseq_project_probs,
)
from gpu_utils import (  # noqa: E402
    TopKKDCache,
    amp_context,
    build_ema_soup,
    init_from_scratch,
)


class TestDistillV18(unittest.TestCase):
    def test_parse_source_weights(self):
        self.assertEqual(parse_source_weights(None), {})
        self.assertEqual(parse_source_weights(''), {})
        parsed = parse_source_weights('Szili=0.5, iiit5k_scene=0.25')
        self.assertEqual(parsed, {'szili': 0.5, 'iiit5k_scene': 0.25})
        with self.assertRaises(ValueError):
            parse_source_weights('bad_entry')
        with self.assertRaises(ValueError):
            parse_source_weights('szili=-0.1')

    def test_assert_safe_manifest_path(self):
        assert_safe_manifest_path('/var/tmp/gpu/train_manifest.jsonl')
        for bad in (
            'out/blind/test.jsonl',
            'data/hansda/manifest.jsonl',
            'data/mianxu_ext.jsonl',
            'captcha_ext_eval/list.jsonl',
            'out/v06-r2/real-dev.jsonl',
            'out/v06-r2/real-cal.jsonl',
        ):
            with self.assertRaises(ValueError, msg=bad):
                assert_safe_manifest_path(bad)

    def test_parseq_project_probs(self):
        logits = torch.full((2, 6, 95), -8.0)
        logits[0, 0, 1] = 8.0   # '0'
        logits[0, 1, 11] = 8.0  # 'a'
        logits[0, 2, 0] = 8.0   # EOS -> blank
        logits[0, 3, 2] = 8.0   # after EOS -> forced blank
        logits[1, :, 0] = 8.0
        probs = parseq_project_probs(logits, target_steps=6)
        self.assertEqual(tuple(probs.shape), (2, 6, NUM_CLASSES))
        self.assertTrue(torch.allclose(probs.sum(dim=-1), torch.ones(2, 6), atol=1e-5))
        self.assertGreater(probs[0, 0, 1].item(), 0.99)
        self.assertGreater(probs[0, 1, 11].item(), 0.99)
        self.assertEqual(probs[0, 3, 0].item(), 1.0)

    def test_dual_teacher_kd_loss_domain_gating(self):
        torch.manual_seed(0)
        student = torch.randn(2, 28, NUM_CLASSES, requires_grad=True)
        real_t = torch.softmax(torch.randn(2, 28, NUM_CLASSES), dim=-1)
        ind_t = torch.softmax(torch.randn(2, 28, NUM_CLASSES), dim=-1)
        mask = torch.ones(2)

        # Sample 0 is captcha (blocked from PARSeq), sample 1 is real_scene (allowed).
        total, real_l, ind_l = dual_teacher_kd_loss(
            student,
            ['captcha', 'hiertext'],
            real_probs=real_t,
            real_mask=mask,
            real_weight=0.3,
            in_domain_probs=ind_t,
            in_domain_mask=mask,
            in_domain_weight=0.2,
        )
        self.assertTrue(torch.isfinite(total))
        self.assertGreater(real_l.item(), 0.0)
        self.assertGreater(ind_l.item(), 0.0)
        total.backward()
        self.assertTrue(torch.isfinite(student.grad).all())

        # Captcha-only batch must yield zero real-teacher loss.
        total_c, real_c, ind_c = dual_teacher_kd_loss(
            student.detach(),
            ['captcha', 'nathmen'],
            real_probs=real_t,
            real_mask=mask,
            real_weight=0.3,
            in_domain_probs=ind_t,
            in_domain_mask=mask,
            in_domain_weight=0.2,
        )
        self.assertEqual(real_c.item(), 0.0)
        self.assertGreater(ind_c.item(), 0.0)
        self.assertAlmostEqual(total_c.item(), 0.2 * ind_c.item(), places=6)


class TestGpuUtils(unittest.TestCase):
    def test_amp_context_cpu_noop(self):
        with amp_context('cpu', 'bf16'):
            x = torch.ones(2, 2)
        self.assertEqual(x.dtype, torch.float32)
        with self.assertRaises(ValueError):
            amp_context('cpu', 'fp8')

    def test_init_from_scratch_preserves_stn_zero(self):
        class Dummy(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(3, 8, 3, padding=1)
                self.stn = nn.Module()
                self.stn.fc2 = nn.Linear(4, 6)

        model = Dummy()
        with torch.no_grad():
            model.stn.fc2.weight.fill_(1.0)
            model.stn.fc2.bias.fill_(1.0)
        init_from_scratch(model)
        self.assertTrue(torch.equal(model.stn.fc2.weight, torch.zeros_like(model.stn.fc2.weight)))
        self.assertTrue(torch.equal(model.stn.fc2.bias, torch.zeros_like(model.stn.fc2.bias)))

    def test_build_ema_soup(self):
        a = {'w': torch.tensor([1.0, 3.0]), 'n': torch.tensor(7)}
        b = {'w': torch.tensor([5.0, 7.0]), 'n': torch.tensor(7)}
        eq = build_ema_soup([a, b])
        self.assertTrue(torch.allclose(eq['w'], torch.tensor([3.0, 5.0])))
        self.assertEqual(eq['n'].item(), 7)
        wt = build_ema_soup([a, b], weights=[0.25, 0.75])
        self.assertTrue(torch.allclose(wt['w'], torch.tensor([4.0, 6.0])))
        with self.assertRaises(ValueError):
            build_ema_soup([a, {'other': torch.tensor([1.0])}])

    def test_topk_kd_cache_roundtrip(self):
        probs = torch.softmax(torch.randn(2, 28, NUM_CLASSES), dim=-1)
        idx, val = pack_topk(probs, k=8)
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            np.savez_compressed(
                cache_dir / 'shard_0000.npz',
                indices=idx.numpy(),
                values=val.numpy(),
            )
            rows = [
                {'key': 'hiertext:a.png', 'teacher_match': True, 'shard': 0, 'offset': 0},
                {'key': 'hiertext:b.png', 'teacher_match': False, 'shard': 0, 'offset': 1},
            ]
            (cache_dir / 'manifest.jsonl').write_text(
                '\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')

            cache = TopKKDCache(cache_dir, require_match=True)
            self.assertEqual(len(cache), 1)
            gathered, mask = cache.gather(['hiertext:a.png', 'hiertext:b.png', 'missing'])
            self.assertIsNotNone(gathered)
            assert gathered is not None
            self.assertEqual(tuple(gathered.shape), (3, 28, NUM_CLASSES))
            self.assertEqual(mask.tolist(), [1.0, 0.0, 0.0])
            self.assertTrue(torch.allclose(gathered[0].sum(dim=-1), torch.ones(28), atol=1e-5))

            miss_probs, miss_mask = cache.gather(['nope'])
            self.assertIsNone(miss_probs)
            self.assertEqual(miss_mask.tolist(), [0.0])


if __name__ == '__main__':
    unittest.main()
