"""Stage local release binaries and notices after both builds have passed."""

import hashlib
import shutil
import subprocess
from pathlib import Path

out = Path('out')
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
    for path in [deps / 'ncnn-20261020/LICENSE.txt', zig / 'LICENSE',
                 zig / 'lib/libc/musl/COPYRIGHT', zig / 'lib/libcxx/LICENSE.TXT',
                 zig / 'lib/libcxxabi/LICENSE.TXT', zig / 'lib/libunwind/LICENSE.TXT']:
        print(path.name, path.parent.name, path.read_text(), sep='\n', file=stream)
    stb = (deps / 'stb_image.h').read_text()
    print('stb_image', stb[stb.rindex('ALTERNATIVE A - MIT'):stb.rindex('ALTERNATIVE B - Public Domain')], file=stream)
    print('Training fonts: Google Fonts, SIL OFL 1.1. No fonts bundled.', file=stream)
    print('TextOCR, Singh et al., CVPR 2021, https://textvqa.org/textocr/dataset/\n'
          'CC BY 4.0 https://creativecommons.org/licenses/by/4.0/\n'
          'Crops: https://huggingface.co/datasets/MiXaiLL76/TextOCR_OCR\n'
          'Filtered, deduplicated and converted to grayscale; images not included.', file=stream)
files.append(notices)
with (dest / 'SHA256SUMS').open('w') as stream:
    for path in files:
        print(hashlib.sha256(path.read_bytes()).hexdigest(), path.name, sep='  ', file=stream)
