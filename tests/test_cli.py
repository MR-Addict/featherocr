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
        for fmt, value in [('PNG', 255), ('JPEG', 255), ('PNG', 0), ('PNG', 127)]:
            buf = io.BytesIO()
            Image.new('L', (128, 24), value).save(buf, format=fmt)
            result = self.read(buf.getvalue())
            self.assertEqual(result.returncode, 4)
            output = json.loads(result.stdout)
            self.assertEqual(output['text'], '')
            self.assertEqual(output['status'], 'empty')
            self.assertNotIn('candidate',output)

    def test_review_is_opt_in(self):
        buf = io.BytesIO()
        Image.new('L',(64,24),255).save(buf,format='PNG')
        cmd = [os.environ['FEATHER_CLI'],'-']
        result = subprocess.run(cmd+['--json','--include-candidate'],input=buf.getvalue(),capture_output=True)
        self.assertEqual(result.returncode,4)
        self.assertEqual(json.loads(result.stdout)['candidate'],'')
        self.assertEqual(subprocess.run(cmd+['--include-candidate'],input=b'').returncode,2)
