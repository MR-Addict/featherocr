import tempfile
import unittest
from pathlib import Path

from tools.evaluate import (aurc, calibrate, case_only_errors, coverage_at_precision,
                            detailed, distance, exact_match_ci, load, score, selective)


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

    def test_case_insensitive_diagnostics(self):
        ref = {'a': 'AX6S', 'b': '01', 'c': '9', 'd': 'xFF'}
        pred = {'a': 'ax6S', 'b': '01', 'c': '', 'd': 'xff'}
        result = detailed(ref, pred)
        self.assertEqual(result['samples'], 4)
        self.assertEqual(result['exact_match'], 1/4)
        self.assertEqual(result['exact_match_ci'], 3/4)
        self.assertEqual(result['case_only_errors'], 2)
        self.assertEqual(result['rejected'], 1)
        self.assertEqual(score(ref, pred),
                         {key: result[key] for key in ('samples', 'exact_match', 'cer', 'rejected')})
        self.assertEqual(exact_match_ci(ref, pred), 3/4)
        self.assertEqual(case_only_errors(ref, pred), 2)
        for ref_bad, pred_bad in [({}, {}), ({'a': '1'}, {}), ({'a': ''}, {'a': ''})]:
            for metric in (detailed, exact_match_ci, case_only_errors):
                with self.assertRaises(ValueError):
                    metric(ref_bad, pred_bad)

    def test_risk_metrics(self):
        rows = [dict(score=.9, text='A', prediction='A'),
                dict(score=.8, text='B', prediction='B'),
                dict(score=.7, text='C', prediction='X')]
        self.assertAlmostEqual(aurc(rows), 1/9)
        self.assertEqual(coverage_at_precision(rows),
                         {0.95: 2/3, 0.98: 2/3, 0.99: 2/3})
        self.assertEqual(coverage_at_precision(rows, (1.0, 0.5)),
                         {1.0: 2/3, 0.5: 1.0})
        self.assertEqual(aurc([dict(row, prediction=row['text']) for row in rows]), 0.0)
        self.assertEqual(aurc([dict(row, prediction='') for row in rows]), 1.0)

    def test_risk_ties_and_boundaries(self):
        tied = [dict(score=.5, text='A', prediction='A'),
                dict(score=.5, text='B', prediction='X')]
        self.assertEqual(aurc(tied), 0.5)
        self.assertEqual(coverage_at_precision(tied), {0.95: 0.0, 0.98: 0.0, 0.99: 0.0})
        self.assertEqual(coverage_at_precision(tied, (0.5,)), {0.5: 1.0})
        bad_rows = [[], [dict(score=float('nan'), text='A', prediction='A')],
                    [dict(score=.5, text='A')], [dict(score=.5, text=1, prediction='A')]]
        for rows in bad_rows:
            with self.assertRaises(ValueError):
                aurc(rows)
            with self.assertRaises(ValueError):
                coverage_at_precision(rows)
        for targets in [(), (1.1,), (-.1,), (float('nan'),)]:
            with self.assertRaises(ValueError):
                coverage_at_precision(tied, targets)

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
