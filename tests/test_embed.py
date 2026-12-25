import json
from pathlib import Path
import struct
import unittest
import tempfile
import string

from tools.embed import convert, gelu_table, generate


class EmbedTests(unittest.TestCase):
    def test_calibration_is_embedded(self):
        with tempfile.TemporaryDirectory(dir='out') as folder:
            path = Path(folder)
            config = dict(version='test',alphabet=string.digits+string.ascii_letters,
                          input_width=192,input_height=32,threshold=.84,
                          reliability=[0.]*15,ranking=[0.]*15,joint=[1.,2.,3.])
            (path/'vocabulary.json').write_text('{"abc":4}')
            (path/'featherocr.param').write_text('7767517\n2 2\nInput in0 0 1 in0\nSoftmax last 1 1 in0 out0\n')
            (path/'featherocr.bin').write_bytes(b'')
            (path/'config.json').write_text(json.dumps(config))
            generate(path,path,True,'test')
            header = (path/'weights.h').read_text()
            self.assertIn('input_width = 192',header)
            self.assertIn('FEATHER_SECOND_VIEW',header)
            for bad in [dict(config,joint=[1.]),dict(config,ranking=[float('inf')]*15),
                         dict(config,reliability=[0.]*14), dict(config,input_width=128),
                         {k:v for k,v in config.items() if k!='ranking'}, dict(config,joint=None)]:
                (path/'config.json').write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    generate(path,path,True,'test')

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
