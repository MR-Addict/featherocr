import itertools
import math
import random
import unittest

import numpy as np

from tools.v07_calibrate import (FEATURE_NAMES, beam_decode, compare_scorers,
                                 ctc_log_prob, fit_temperature, fit_visual_scorer,
                                 greedy_decode, temperature_nll, visual_features)


def collapse(path, alphabet):
    output = []
    previous = 0
    for symbol in path:
        if symbol and symbol != previous:
            output.append(alphabet[symbol - 1])
        previous = symbol
    return "".join(output)


def brute_force_log_prob(probs, text, alphabet):
    total = 0.0
    for path in itertools.product(range(probs.shape[1]), repeat=probs.shape[0]):
        if collapse(path, alphabet) != text:
            continue
        mass = 1.0
        for step, symbol in enumerate(path):
            mass *= probs[step, symbol]
        total += mass
    return math.log(total) if total > 0 else float("-inf")


class V07CalibrateTests(unittest.TestCase):
    def test_log_forward_matches_exhaustive_paths(self):
        alphabet = "AB"
        rng = np.random.default_rng(7)
        for steps in (3, 4):
            probs = rng.random((steps, len(alphabet) + 1))
            probs /= probs.sum(axis=1, keepdims=True)
            paths = list(itertools.product(range(probs.shape[1]), repeat=steps))
            texts = {collapse(path, alphabet) for path in paths[::7]}
            texts.update({"", "A", "AA", "AB", "BA", "BB"})
            for text in sorted(texts):
                expected = brute_force_log_prob(probs, text, alphabet)
                if expected == float("-inf"):
                    self.assertEqual(ctc_log_prob(probs, text, alphabet), expected)
                else:
                    self.assertAlmostEqual(
                        ctc_log_prob(probs, text, alphabet), expected, places=12)

    def test_log_forward_stable_for_long_sequences(self):
        alphabet = "AB"
        probs = np.full((64, 3), 0.01)
        probs[:, 0] = 0.98
        value = ctc_log_prob(probs, "A" * 4, alphabet)
        self.assertTrue(math.isfinite(value))
        self.assertLess(value, 0)

    def test_greedy_and_beam_decoding(self):
        alphabet = "AB"
        probs = np.array([[0.05, 0.9, 0.05],
                          [0.8, 0.1, 0.1],
                          [0.05, 0.1, 0.85],
                          [0.05, 0.1, 0.85]])
        self.assertEqual(greedy_decode(probs, alphabet), "AB")
        self.assertEqual(beam_decode(probs, alphabet, beam_width=8), "AB")
        repeated = np.array([[0.1, 0.8, 0.1],
                             [0.1, 0.8, 0.1]])
        self.assertEqual(greedy_decode(repeated, alphabet), "A")
        self.assertEqual(beam_decode(repeated, alphabet), "A")

    def test_visual_feature_values_and_empty_text(self):
        alphabet = "AB"
        probs = np.array([[0.1, 0.7, 0.2],
                          [0.2, 0.5, 0.3],
                          [0.6, 0.3, 0.1]])
        features = visual_features(probs, alphabet, "A")
        logp = ctc_log_prob(probs, "A", alphabet)
        self.assertEqual(set(features), set(FEATURE_NAMES))
        self.assertAlmostEqual(features["seq_prob"], logp, places=12)
        self.assertAlmostEqual(features["len_norm_logp"], logp, places=12)
        self.assertAlmostEqual(features["min_step_prob"], 0.5, places=12)
        self.assertAlmostEqual(features["min_step_margin"], 0.2, places=12)

        longer = visual_features(probs, alphabet, "AB")
        self.assertAlmostEqual(longer["len_norm_logp"],
                               ctc_log_prob(probs, "AB", alphabet) / 2,
                               places=12)
        empty = visual_features(probs, alphabet, "")
        self.assertAlmostEqual(empty["seq_prob"],
                               math.log(0.1 * 0.2 * 0.6), places=12)
        self.assertAlmostEqual(empty["len_norm_logp"], empty["seq_prob"],
                               places=12)
        self.assertEqual(empty["min_step_prob"], 0.0)
        self.assertEqual(empty["min_step_margin"], 0.0)

    def test_fit_visual_scorer_split_and_finiteness(self):
        rng = random.Random(12)
        rows = []
        for index in range(40):
            good = rng.random()
            correct = good > 0.45 or index % 9 == 0
            rows.append(dict(
                split="fit", text="A", prediction="A" if correct else "B",
                features={"seq_prob": -1.0 - good, "len_norm_logp": -good,
                          "min_step_prob": 0.4 + 0.5 * good,
                          "min_step_margin": 0.1 + 0.6 * good}))
        scorer = fit_visual_scorer(rows, ["len_norm_logp", "min_step_prob"])
        self.assertEqual(scorer["feature_names"],
                         ["len_norm_logp", "min_step_prob"])
        self.assertEqual(len(scorer["weights"]), 2)
        self.assertTrue(all(math.isfinite(value) for value in scorer["weights"]))
        self.assertTrue(math.isfinite(scorer["bias"]))
        for bad_split in ("cal", "dev", "blind"):
            with self.assertRaises(ValueError):
                fit_visual_scorer(
                    [dict(rows[0], split=bad_split)], ["min_step_prob"])
        with self.assertRaises(ValueError):
            fit_visual_scorer(rows, [])
        with self.assertRaises(ValueError):
            fit_visual_scorer(rows, list(FEATURE_NAMES))
        with self.assertRaises(ValueError):
            fit_visual_scorer([dict(rows[0], prediction="")], ["min_step_prob"])

    def test_fit_temperature_reduces_overconfident_nll(self):
        alphabet = "AB"
        logits = [
            np.array([[6.0, 0.0, 0.0]]),
            np.array([[6.0, 0.0, 0.0]]),
            np.array([[6.0, 0.0, 0.0]]),
            np.array([[6.0, 0.0, 0.0]]),
        ]
        texts = ["B", "B", "A", "A"]
        base = temperature_nll(logits, texts, alphabet, 1.0)
        temperature = fit_temperature(logits, texts, alphabet)
        self.assertGreater(temperature, 1.0)
        calibrated = temperature_nll(logits, texts, alphabet, temperature)
        self.assertLess(calibrated, base - 1e-3)
        multi = [np.array([[4.0, 0.0, 0.0],
                           [0.0, 5.0, 0.0]])]
        value = fit_temperature(multi, ["BA"], alphabet)
        self.assertGreater(value, 0.0)
        with self.assertRaises(ValueError):
            fit_temperature([np.array([[1.0, 0.0, 0.0]])], ["Z"], alphabet)

    def test_compare_scorers_format_and_reasonableness(self):
        rng = random.Random(5)
        rows = []
        for index in range(120):
            correct = index < 90
            signal = rng.uniform(0.5, 1.0) + (0.5 if correct else 0.0)
            rows.append(dict(
                split="eval", text="A", prediction="A" if correct else "B",
                features={
                    "seq_prob": -signal,
                    "len_norm_logp": -signal,
                    "min_step_prob": signal / 2,
                    "min_step_margin": rng.random(),
                }))
        result = compare_scorers(rows)
        self.assertEqual(set(result), set(FEATURE_NAMES) | {"combined"})
        for name, summary in result.items():
            self.assertEqual(set(summary),
                             {"aurc", "coverage_at_precision"})
            self.assertGreaterEqual(summary["aurc"], 0.0)
            self.assertLessEqual(summary["aurc"], 1.0)
            coverage = summary["coverage_at_precision"]
            self.assertEqual(set(coverage), {0.95, 0.98, 0.99})
            for value in coverage.values():
                self.assertGreaterEqual(value, 0.0)
                self.assertLessEqual(value, 1.0)
            self.assertGreaterEqual(coverage[0.95], coverage[0.98])
            self.assertGreaterEqual(coverage[0.98], coverage[0.99])
        self.assertLess(result["combined"]["aurc"], 0.5)

    def test_compare_scorers_uses_fit_split_only(self):
        rows = []
        for index in range(30):
            features = {"min_step_prob": 0.1 + index / 30.0}
            rows.append(dict(split="eval", text="A", prediction="A",
                             features=features,
                             ))
        # Make the only fit-split row a single incorrect example; the
        # combined scorer must still be produced from fit rows only.
        rows.append(dict(split="fit", text="A", prediction="B",
                         features={"min_step_prob": 0.99}))
        result = compare_scorers(rows)
        self.assertIn("combined", result)
        self.assertIn("min_step_prob", result)
        with self.assertRaises(ValueError):
            compare_scorers([])


if __name__ == "__main__":
    unittest.main()
