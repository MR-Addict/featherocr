import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import fetch_model as model


class ReleaseModelTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root/'local'
        self.source.mkdir()
        for name in model.FILES:
            (self.source/name).write_text('{"version":"1"}')
        self.archive = self.root/model.ARCHIVE
        model.archive(self.source, self.archive)
        self.spec = dict(version='1', url='https://example.invalid/model',
                         sha256=model.sha(self.archive),
                         files={n:model.sha(self.source/n) for n in model.FILES})

    def download(self, args, check):
        self.assertTrue(check)
        Path(args[-1]).write_bytes(self.archive.read_bytes())

    def test_download_once_and_verify_cache(self):
        with patch.object(model, 'ROOT', self.root), patch.object(model.subprocess, 'run', self.download):
            folder = model.resolve(self.spec)
        with patch.object(model, 'ROOT', self.root), patch.object(model.subprocess, 'run') as download:
            self.assertEqual(model.resolve(self.spec), folder)
            self.assertEqual(model.resolve(self.spec, self.source), self.source.resolve())
            for name in ('featherocr.bin', 'featherocr.onnx'):
                original = (folder/name).read_bytes()
                (folder/name).write_bytes(b'corrupt')
                with self.assertRaises(ValueError):
                    model.resolve(self.spec)
                (folder/name).write_bytes(original)
            download.assert_not_called()

    def test_invalid_download_never_enters_cache(self):
        self.archive.write_bytes(b'corrupt')
        with patch.object(model, 'ROOT', self.root), patch.object(model.subprocess, 'run', self.download):
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                model.resolve(self.spec)
        self.assertFalse((self.root/'out/models/1').exists())
