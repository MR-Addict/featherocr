import unittest
from unittest.mock import patch

from tools.benchmark import audit_groups, choose, passed, subgroup, wilson


class CalibrationTest(unittest.TestCase):
    def test_acceptance_uses_unrounded_values(self):
        raw = dict(exact_match=.8, cer=.10)
        release = dict(coverage=.7, accepted_accuracy=.96)
        self.assertTrue(passed(raw, release))
        self.assertFalse(passed(dict(raw, cer=.10001), release))
        self.assertFalse(passed(raw, dict(release, coverage=.69999)))
        self.assertFalse(passed(raw, dict(release, accepted_accuracy=None)))

    def test_group_by_truth_not_predicted_length(self):
        refs = {'a': 'ABC12345', 'b': 'A'}
        outputs = [dict(id='a', oriented=dict(raw='A',release='')),
                   dict(id='b', oriented=dict(raw='ABC12345',release='ABC12345'))]
        result = subgroup(refs, outputs, lambda text: len(text) >= 8)
        self.assertEqual(result['raw']['samples'], 1)
        self.assertEqual(result['release']['coverage'], 0)

    def test_photo_separation(self):
        with patch('tools.benchmark.manifest', side_effect=lambda split: [{'group':split}]):
            self.assertEqual(audit_groups()['blind'], 1)
        with patch('tools.benchmark.manifest', return_value=[{'group':'shared'}]):
            with self.assertRaisesRegex(ValueError, 'photo overlap'):
                audit_groups()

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
