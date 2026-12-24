import tempfile
import unittest
from pathlib import Path

from tools.evaluate import calibrate, distance, load, score, selective


class MetricsTest(unittest.TestCase):
    def test_rejections_are_errors(self):
        ref = {'1': 'A', '2': 'BC'}
        result = selective(ref, {'1': 'A', '2': ''})
        self.assertEqual(result['coverage'], 0.5)
        self.assertEqual(result['accepted_accuracy'], 1)
        self.assertEqual(result['cer'], 2/3)
        self.assertIsNone(selective(ref, {'1': '', '2': ''})['accepted_accuracy'])

    def test_calibration_never_splits_ties(self):
        records = [dict(split='cal', score=s, text='a', prediction=p)
                   for s, p in [(1, 'a'), (.9, 'a'), (.9, 'b'), (.8, '')]]
        self.assertEqual(calibrate(records, minimum=1), 1)
        with self.assertRaises(ValueError):
            calibrate(records, minimum=2)
        records[0]['split'] = 'test'
        with self.assertRaisesRegex(ValueError, 'calibration rows only'):
            calibrate(records, minimum=1)

    def test_case_and_rejection(self):
        result = score({'a': 'AX6S', 'b': '01', 'c': '9'},
                       {'c': '', 'b': '01', 'a': 'ax6S'})
        self.assertEqual(result, dict(samples=3, exact_match=1/3, cer=3/7, rejected=1))

    def test_edits(self):
        self.assertEqual(distance('kitten', 'sitting'), 3)
        self.assertEqual(distance('001', '01'), 1)
        self.assertEqual(distance('01', '001'), 1)

    def test_incomplete(self):
        for ref, pred in [({}, {}), ({'a': '1'}, {}), ({'a': ''}, {'a': ''})]:
            with self.assertRaises(ValueError):
                score(ref, pred)

    def test_duplicate(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'data.jsonl'
            path.write_text('{"id":"a","text":"01"}\n' * 2, encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                load(path)
