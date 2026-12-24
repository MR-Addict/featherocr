import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.build import compress


class CompressionTests(unittest.TestCase):
    @patch('tools.build.shutil.which', return_value=None)
    def test_missing_upx(self, _):
        with self.assertRaisesRegex(SystemExit, 'UPX not found'):
            compress(Path('featherocr'))

    @patch('tools.build.shutil.which', return_value='upx')
    def test_failed_verification_keeps_original_and_previous_copy(self, _):
        def fake_run(args, check):
            self.assertTrue(check)
            if '-t' in args:
                raise subprocess.CalledProcessError(1, args)
            args[args.index('-o') + 1].write_bytes(b'invalid')

        with tempfile.TemporaryDirectory() as folder:
            binary = Path(folder)/'featherocr'
            binary.write_bytes(b'original')
            packed = binary.with_suffix('.upx')
            packed.write_bytes(b'previous')
            with patch('tools.build.subprocess.run', side_effect=fake_run):
                with self.assertRaises(subprocess.CalledProcessError):
                    compress(binary)
            self.assertEqual(binary.read_bytes(), b'original')
            self.assertEqual(packed.read_bytes(), b'previous')
