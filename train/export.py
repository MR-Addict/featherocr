"""Export and embed the selected label model under out/models only."""

import subprocess
from pathlib import Path

from labels import ALPHABET

root = Path('out/models')
(root / 'threshold.h').write_text('constexpr double threshold = 0;\n')
subprocess.run([Path('out/.venv/bin/pnnx').resolve(), 'labels.pt',
                'inputshape=[1,1,24,128]', 'fp16=0'], cwd=root, check=True)
with (root / 'weights.h').open('w') as header:
    print(f'constexpr char alphabet[] = "{ALPHABET}";', file=header)
    print('constexpr char graph[] = R"NCNN(' + (root / 'labels.ncnn.param').read_text()
          + ')NCNN";', file=header)
    weights = (root / 'labels.ncnn.bin').read_bytes()
    print('alignas(64) constexpr unsigned char weights[] = {', file=header)
    for offset in range(0, len(weights), 32):
        print(','.join(map(str, weights[offset:offset+32])) + ',', file=header)
    print('};', file=header)
