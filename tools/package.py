"""Stage binaries, model archive, notices and checksums for GitHub Releases."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

from build import ROOT, TARGETS, compress
from fetch_model import ARCHIVE, archive, resolve, sha


def project_version():
    match = re.search(r'project\(FeatherOCR VERSION ([0-9.]+) LANGUAGES CXX\)',
                      (ROOT/'CMakeLists.txt').read_text())
    if not match:
        raise ValueError('missing project version')
    return match.group(1)


def package(local=None, upx=False):
    manifest = json.loads((ROOT/'model/manifest.json').read_text())
    model = resolve(manifest, local)
    version = project_version()
    dest = ROOT / 'out/packages' / (version+'-upx' if upx else version)
    dest.mkdir(parents=True, exist_ok=True)
    checksums = []
    for target in TARGETS:
        build = ROOT / 'out' / target
        subprocess.run(['cmake', '--build', build, '-j3'], check=True)
        binary = build / 'featherocr'
        data = binary.read_bytes()
        cache = (build/'CMakeCache.txt').read_text().splitlines()
        if (f'CMAKE_PROJECT_VERSION:STATIC={version}' not in cache or
                'FEATHER_MODEL:BOOL=ON' not in cache or 'FEATHER_TRAINING:BOOL=OFF' not in cache):
            raise ValueError(f'unexpected build configuration: {binary}')
        if target.startswith('linux-'):
            machine = 62 if target == 'linux-amd64' else 183
            if data[:4] != b'\x7fELF' or int.from_bytes(data[18:20], 'little') != machine:
                raise ValueError(f'wrong architecture: {binary}')
            if upx:
                binary = compress(binary)
        elif subprocess.check_output([binary, '--version'], text=True).strip() != f'FeatherOCR {version}':
            raise ValueError(f'unexpected version: {binary}')
        name = f'featherocr-{target}'
        shutil.copy2(binary, dest/name)
        checksums.append(f'{hashlib.sha256((dest/name).read_bytes()).hexdigest()}  {name}\n')
    for notice in ('LICENSE', 'THIRD_PARTY.md'):
        shutil.copy2(ROOT/notice, dest/notice)
        checksums.append(f'{sha(dest/notice)}  {notice}\n')
    archive(model, dest/ARCHIVE)
    if sha(dest/ARCHIVE) != manifest['sha256']:
        raise ValueError('Archive differs from model manifest')
    checksums.append(f'{manifest["sha256"]}  {ARCHIVE}\n')
    (dest/'SHA256SUMS').write_text(''.join(checksums))


def stage_training():
    """Keep local calibration/benchmark builds separate from the bundled release."""
    out = ROOT/'out'
    version = subprocess.check_output([out/'build/featherocr','--version'], text=True).split()[1]
    dest = out/'dist'/version
    dest.mkdir(parents=True, exist_ok=True)
    for folder, name in [('build','macos-arm64'), ('arm64','linux-arm64-musl')]:
        if 'FEATHER_TRAINING:BOOL=ON' not in (out/folder/'CMakeCache.txt').read_text().splitlines():
            raise ValueError(f'{folder}: configure with -DFEATHER_TRAINING=ON')
        shutil.copy2(out/folder/'featherocr', dest/f'featherocr-{name}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upx', action='store_true', help='Compress Linux binaries with UPX before packaging')
    options = parser.add_mutually_exclusive_group()
    options.add_argument('--model-dir', type=Path, help='Offline release model directory')
    options.add_argument('--training', action='store_true')
    args = parser.parse_args()
    if args.training:
        if args.upx:
            parser.error('--training uses uncompressed evaluation binaries')
        stage_training()
    else:
        package(args.model_dir, args.upx)
