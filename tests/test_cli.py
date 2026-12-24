import io
import json
import os
import subprocess
import unittest

try:
    from PIL import Image
except ModuleNotFoundError:
    raise unittest.SkipTest('image tests require Pillow')


@unittest.skipUnless(os.getenv('FEATHER_CLI'), 'model build required')
class CliTest(unittest.TestCase):
    def read(self, data):
        return subprocess.run([os.environ['FEATHER_CLI'], '-', '--json'], input=data,
                              capture_output=True, timeout=5)

    def test_invalid(self):
        buf = io.BytesIO()
        Image.new('L', (1024, 1024)).save(buf, format='PNG')
        for data in [b'', b'bad', b'0' * 1048577, buf.getvalue()]:
            result = self.read(data)
            self.assertEqual(result.returncode, 2)
            self.assertFalse(result.stdout)

    def test_blank(self):
        for fmt in ['PNG', 'JPEG']:
            buf = io.BytesIO()
            Image.new('L', (128, 24), 255).save(buf, format=fmt)
            result = self.read(buf.getvalue())
            self.assertEqual(result.returncode, 4)
            self.assertEqual(json.loads(result.stdout)['text'], '')
