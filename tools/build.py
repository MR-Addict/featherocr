"""Build the pinned model, staging a binary under out/<target>/."""
import argparse
import platform
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ('linux-amd64', 'linux-arm64', 'macos-arm64')


def compress(binary):
    upx = shutil.which('upx')
    if not upx:
        raise SystemExit('UPX not found. Install upx or omit --upx.')
    packed = binary.with_suffix('.upx')
    with tempfile.TemporaryDirectory(dir=binary.parent) as tmp:
        candidate = Path(tmp)/binary.name
        subprocess.run([upx, '-q', '-9', '-o', candidate, binary], check=True)
        subprocess.run([upx, '-q', '-t', candidate], check=True)
        candidate.replace(packed)
    print(f'UPX: {packed} ({binary.stat().st_size} -> {packed.stat().st_size} bytes)')
    return packed


def build(target, upx=False, model_dir=None):
    directory = ROOT/'out'/target
    directory.mkdir(parents=True, exist_ok=True)
    options = ['-DCMAKE_BUILD_TYPE=Release', f'-DPython3_EXECUTABLE={sys.executable}',
               '-DFEATHER_MODEL=ON', '-DFEATHER_TRAINING=OFF',
               f'-DFEATHER_MODEL_DIR={model_dir.resolve() if model_dir else ""}']
    if target.startswith('linux-'):
        arch = target.split('-')[1]
        options.append(f'-DCMAKE_TOOLCHAIN_FILE={ROOT}/cmake/{arch}.cmake')
    elif (platform.system(), platform.machine()) != ('Darwin', 'arm64'):
        raise SystemExit('macos-arm64 requires an Apple Silicon Mac')
    subprocess.run(['cmake', '-S', ROOT, '-B', '.', *options], cwd=directory, check=True)
    subprocess.run(['cmake', '--build', '.', '-j3'], cwd=directory, check=True)
    if target == 'macos-arm64':
        subprocess.run(['ctest', '--output-on-failure'], cwd=directory, check=True)
        if upx:
            print('Skipping UPX: macOS ARM64 is unsupported.')
    elif upx:
        compress(directory/'featherocr')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', choices=(*TARGETS, 'all'))
    parser.add_argument('--model-dir', type=Path, help='Offline release model directory')
    parser.add_argument('--upx', action='store_true', help='Create verified Linux featherocr.upx copies')
    args = parser.parse_args()
    for target in TARGETS if args.target == 'all' else [args.target]:
        build(target, args.upx, args.model_dir)
