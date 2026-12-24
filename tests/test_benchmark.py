import unittest

from tools.benchmark import choose, wilson


class CalibrationTest(unittest.TestCase):
    def test_never_use_blind_split(self):
        with self.assertRaisesRegex(ValueError, 'calibration rows only'):
            choose([{'split': 'blind'}])

    def test_ties_are_atomic(self):
        rows = [dict(split='cal', text='A', prediction='A', score=.9)]*150
        rows += [dict(split='cal', text='A', prediction='B', score=.6)]*50
        self.assertEqual(choose(rows), .9)

    def test_empty_confidence(self):
        self.assertIsNone(wilson(0, 0))
        lower, upper = wilson(95, 100)
        self.assertLess(lower, .95)
        self.assertGreater(upper, .95)

    def test_insufficient_calibration_rejected(self):
        rows = [dict(split='cal', text='A', prediction='A', score=.9)]*99
        with self.assertRaisesRegex(ValueError, 'insufficient'):
            choose(rows)
