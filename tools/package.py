"""Stage local release binaries and notices after both builds have passed."""

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

out = Path('out')
calibration = json.loads((out / 'models/calibration.json').read_text())
if calibration['model'] != hashlib.sha256((out / 'models/labels.ncnn.bin').read_bytes()).hexdigest():
    raise ValueError('calibrate the current model before packaging')
license_file = out / 'v05/Paddle-LICENSE'
if not license_file.exists():
    subprocess.run(['curl', '-fsSL', 'https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/main/LICENSE',
                    '-o', license_file], check=True)
if hashlib.sha256(license_file.read_bytes()).hexdigest() != '3840c5c0c61c294264d2dd77b8777be6ddd90121ef4e0e64abcd22edea581d6e':
    raise ValueError('PaddleOCR license changed; review before packaging')
version = subprocess.check_output([out / 'build/featherocr', '--version'], text=True).split()[1]
dest = out / 'dist' / version
dest.mkdir(parents=True, exist_ok=True)
files = []
for source, platform in [('build', 'macos-arm64'), ('arm64', 'linux-arm64-musl')]:
    binary = dest / f'featherocr-{platform}'
    shutil.copy2(out / source / 'featherocr', binary)
    files.append(binary)

deps = out / 'deps'
zig = deps / 'zig/ziglang'
notices = dest / 'THIRD_PARTY.txt'
with notices.open('w') as stream:
    print('PaddleOCR, Copyright PaddlePaddle Authors. PP-OCRv6_small_rec_onnx\n'
          'https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx/tree/b8f84f0b80c529de40b4fbb3544b84fa7233a513\n'
          'Modified input, pooling, vocabulary, and fine-tuned CTC network.\n'
          'Converted to NCNN with prepacked BF16 pointwise convolutions.',
          license_file.read_text(), sep='\n', file=stream)
    for path in [deps / 'ncnn-20261020/LICENSE.txt', zig / 'LICENSE',
                 zig / 'lib/libc/musl/COPYRIGHT', zig / 'lib/libcxx/LICENSE.TXT',
                 zig / 'lib/libcxxabi/LICENSE.TXT', zig / 'lib/libunwind/LICENSE.TXT']:
        print(path.name, path.parent.name, path.read_text(), sep='\n', file=stream)
    stb = (deps / 'stb_image.h').read_text()
    print('stb_image', stb[stb.rindex('ALTERNATIVE A - MIT'):stb.rindex('ALTERNATIVE B - Public Domain')], file=stream)
    print('Training fonts: Google Fonts, SIL OFL 1.1. No fonts bundled.', file=stream)
    print('HierText, Long et al., CVPR 2022, https://github.com/google-research-datasets/hiertext\n'
          'CC BY-SA 4.0 https://creativecommons.org/licenses/by-sa/4.0/\n'
          'Word crops were rotated and deduplicated. Images not included.', file=stream)
    print('TextOCR, Singh et al., CVPR 2021, https://textvqa.org/textocr/dataset/\n'
          'CC BY 4.0 https://creativecommons.org/licenses/by/4.0/\n'
          'Crops: https://huggingface.co/datasets/MiXaiLL76/TextOCR_OCR\n'
          'Filtered, deduplicated and converted to grayscale; images not included.', file=stream)
files.append(notices)
with (dest / 'SHA256SUMS').open('w') as stream:
    for path in files:
        print(hashlib.sha256(path.read_bytes()).hexdigest(), path.name, sep='  ', file=stream)
