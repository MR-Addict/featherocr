import json
from pathlib import Path
import struct
import unittest

from tools.embed import convert, gelu_table


class EmbedTests(unittest.TestCase):
    def test_both_layouts(self):
        graph = ('7767517\n3 3\nInput in0 0 1 in0\n'
                 'Convolution point 1 1 in0 x 0=96 1=1 6=768\n'
                 'Softmax last 1 1 x out0\n')
        weights = struct.pack('<I768f', 0, *range(768))
        arm, packed = convert(graph, weights, True)
        x86, plain = convert(graph, weights, False)
        self.assertIn('Packed point', arm)
        self.assertIn('Convolution point', x86)
        self.assertIn('in0 out0', x86)
        self.assertNotIn('Softmax', arm)
        self.assertEqual(len(packed), 768*2)
        self.assertEqual(len(plain), len(weights))
        for i in range(768):
            j = (i//64)*64 + (i%8)*8 + (i//8)%8
            self.assertEqual(packed[2*j:2*j+2], plain[4*i+6:4*i+8])

    def test_table(self):
        values = list(gelu_table())
        self.assertEqual(len(values), 65536)
        self.assertEqual(values[0], 0)
        self.assertEqual(values[0xc0da], 43191)

    def test_release_metadata(self):
        config = json.loads(Path('model/manifest.json').read_text())
        self.assertTrue(config['url'].endswith(f"/v{config['version']}/featherocr-model.tar.gz"))
        self.assertRegex(config['sha256'], r'^[0-9a-f]{64}$')
        self.assertIn('VERSION '+config['version']+' ', Path('CMakeLists.txt').read_text())
