import tempfile
import unittest
from pathlib import Path

from tools.evaluate import distance, load, score


class MetricsTest(unittest.TestCase):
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
