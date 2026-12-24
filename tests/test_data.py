import json
import tempfile
import unittest
from pathlib import Path

try:
    from PIL import Image
except ModuleNotFoundError:
    raise unittest.SkipTest('install Pillow to run dataset checks')

from tools.check_data import check


class DatasetTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.manifest = self.root / 'samples.jsonl'
        self.row = dict(id='1', text='0aA', split='train', source='test',
                        group='one', path='a.png')
        Image.new('RGB', (8, 8), 'white').save(self.root / 'a.png')

    def audit(self, *rows):
        self.manifest.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        return check(self.manifest)

    def test_coverage(self):
        Image.new('RGB', (8, 8), 'black').save(self.root / 'b.jpg')
        report = self.audit(self.row, dict(self.row, id='2', path='b.jpg',
                                           group='two', split='val'))
        self.assertEqual(report['characters'], {'0': 2, 'a': 2, 'A': 2})
        self.assertEqual(report['splits'], {'train': 1, 'val': 1})
        self.assertEqual(len(report['missing']), 59)

    def test_leakage(self):
        for change, error in [({}, 'duplicate id'),
                              ({'id': '2', 'split': 'test'}, 'group crosses'),
                              ({'id': '2', 'group': 'two'}, 'duplicate image')]:
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, error):
                self.audit(self.row, dict(self.row, **change))

    def test_invalid_samples(self):
        (self.root / 'bad.png').write_bytes(b'invalid')
        for change in [dict(text='１'), dict(text=''), dict(split='training'),
                       dict(path='../escape.jpg'), dict(path='bad.png')]:
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, ':1:'):
                self.audit(dict(self.row, **change))
