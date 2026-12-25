import random
import unittest

try:
    import cv2
    import numpy as np
    from PIL import Image  # noqa: F401
except ModuleNotFoundError:
    raise unittest.SkipTest('training image dependencies unavailable')

from train.online_synth import (ALPHABET, CONFUSABLE_CHARS, RENDER_MODES, TEXT_MODES,
                                degrade_real, discover_fonts, render_sample,
                                resize_line, sample_text, sample_text_with_mode)


class TextSamplerTest(unittest.TestCase):
    def test_all_modes_use_alphabet_and_valid_lengths(self):
        bounds = {
            'random_mixed': (2, 14),
            'digits_only': (2, 12),
            'alpha_only': (2, 12),
            'repeat_heavy': (4, 12),
            'confusable_pairs': (4, 12),
            'long_code': (10, 16),
        }
        for mode in TEXT_MODES:
            rng = random.Random(100 + len(mode))
            low, high = bounds[mode]
            for _ in range(150):
                text = sample_text(rng, mode)
                self.assertTrue(text)
                self.assertTrue(all(ch in ALPHABET for ch in text), text)
                self.assertGreaterEqual(len(text), low, text)
                self.assertLessEqual(len(text), high, text)
                if mode == 'digits_only':
                    self.assertTrue(text.isdigit(), text)
                elif mode == 'alpha_only':
                    self.assertTrue(text.isalpha(), text)
                elif mode == 'random_mixed':
                    self.assertTrue(text.isalnum(), text)
                    self.assertTrue(any(c.isdigit() for c in text), text)
                    self.assertTrue(any(c.isalpha() for c in text), text)
                elif mode == 'repeat_heavy':
                    self.assertRegex(text, r'(.)\1', text)
                elif mode == 'confusable_pairs':
                    self.assertTrue(all(c in CONFUSABLE_CHARS for c in text), text)
                elif mode == 'long_code':
                    self.assertTrue(any(c.isdigit() for c in text), text)
                    self.assertTrue(any(c.isalpha() for c in text), text)

    def test_default_mode_is_uniform_and_deterministic(self):
        rng = random.Random(7)
        counts = {mode: 0 for mode in TEXT_MODES}
        for _ in range(600):
            text, mode = sample_text_with_mode(rng)
            self.assertTrue(all(ch in ALPHABET for ch in text))
            counts[mode] += 1
        self.assertTrue(all(count > 40 for count in counts.values()), counts)

        a = random.Random(99)
        b = random.Random(99)
        self.assertEqual([sample_text(a) for _ in range(50)],
                         [sample_text(b) for _ in range(50)])

    def test_rejects_unknown_mode(self):
        with self.assertRaises(ValueError):
            sample_text(random.Random(0), 'unknown_mode')


class RendererTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fonts = [str(path) for path in discover_fonts()]
        if not cls.fonts:
            raise unittest.SkipTest('no training fonts available')

    def test_modes_shape_dtype_and_content(self):
        for mode in RENDER_MODES:
            rng = random.Random(1234)
            for _ in range(5):
                img, text, used_mode = render_sample(rng, self.fonts, mode=mode)
                self.assertEqual(used_mode, mode)
                self.assertTrue(text)
                self.assertTrue(all(ch in ALPHABET for ch in text))
                self.assertEqual(img.dtype, np.uint8)
                self.assertEqual(img.ndim, 3)
                self.assertEqual(img.shape[2], 3)
                self.assertGreaterEqual(img.shape[0], 6)
                self.assertGreaterEqual(img.shape[1], 6)
                self.assertTrue(img.flags.c_contiguous)
                self.assertGreater(float(img.max()) - float(img.min()), 12.0)
                self.assertGreater(float(img.std()), 1.0)

    def test_reproducibility_same_seed(self):
        for mode in RENDER_MODES:
            outputs = []
            for _ in range(2):
                rng = random.Random(4242)
                text = sample_text(rng)
                outputs.append(render_sample(rng, self.fonts, mode=mode, text=text))
            first, second = outputs
            self.assertEqual(first[1:], second[1:])
            np.testing.assert_array_equal(first[0], second[0])

    def test_rejects_bad_render_args(self):
        with self.assertRaises(ValueError):
            render_sample(random.Random(0), self.fonts, mode='bad_mode')
        with self.assertRaises(ValueError):
            render_sample(random.Random(0), [])


class DegradeAndResizeTest(unittest.TestCase):
    def test_degrade_real_shape_dtype_and_reproducibility(self):
        base = np.random.default_rng(0).integers(0, 256, (36, 96, 3), dtype=np.uint8)
        for seed in range(20):
            out = degrade_real(base, random.Random(seed))
            self.assertEqual(out.dtype, np.uint8)
            self.assertEqual(out.ndim, 3)
            self.assertEqual(out.shape[2], 3)
            self.assertGreaterEqual(out.shape[0], 4)
            self.assertGreaterEqual(out.shape[1], 4)
            self.assertGreaterEqual(int(out.min()), 0)
            self.assertLessEqual(int(out.max()), 255)
        a = degrade_real(base, random.Random(55))
        b = degrade_real(base, random.Random(55))
        np.testing.assert_array_equal(a, b)

    def test_resize_line_zero_and_replicate(self):
        image = np.random.default_rng(5).integers(0, 256, (30, 40, 3), dtype=np.uint8)
        zero = resize_line(image, 64, 20, stretch=1.0, pad_mode='zero')
        replicate = resize_line(image, 64, 20, stretch=1.0, pad_mode='replicate')
        for out in (zero, replicate):
            self.assertEqual(out.shape, (20, 64, 3))
            self.assertEqual(out.dtype, np.uint8)
            self.assertGreaterEqual(int(out.min()), 0)
            self.assertLessEqual(int(out.max()), 255)
        # w=40, h=30 -> scaled width round(40*20/30) = 27, 37 padded columns.
        self.assertTrue(np.all(zero[:, 27:] == 128))
        self.assertTrue(np.array_equal(zero[:, :27], replicate[:, :27]))
        self.assertTrue(np.all(replicate[:, 27:] == replicate[:, 26:27]))

        stretched = resize_line(image, 96, 20, stretch=1.2, pad_mode='replicate')
        self.assertEqual(stretched.shape, (20, 96, 3))
        self.assertEqual(stretched.dtype, np.uint8)
        with self.assertRaises(ValueError):
            resize_line(image, 64, 20, pad_mode='nearest')


if __name__ == '__main__':
    unittest.main()
