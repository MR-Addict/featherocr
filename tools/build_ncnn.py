"""Build only the NCNN layers used by the CPU reader."""

import argparse
import hashlib
import re
import subprocess
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
arch = parser.add_mutually_exclusive_group()
arch.add_argument('--arm64', action='store_true')
arch.add_argument('--amd64', action='store_true')
args = parser.parse_args()
target = 'arm64' if args.arm64 else 'amd64' if args.amd64 else 'host'
source = Path('out/deps/ncnn-20261020')
source.parent.mkdir(exist_ok=True, parents=True)
for name, url, checksum in [
    ('ncnn.tar.gz', 'https://codeload.github.com/Tencent/ncnn/tar.gz/refs/tags/20261020',
     '968d8d8e65ccadc803322f8238736176e0f9c929fcf484895f58a63e6b227127'),
    ('stb_image.h', 'https://raw.githubusercontent.com/nothings/stb/f0569113c93ad095470c54bf34a17b36646bbbb5/stb_image.h',
     '594c2fe35d49488b4382dbfaec8f98366defca819d916ac95becf3e75f4200b3')]:
    path = source.parent / name
    if not path.exists():
        subprocess.run(['curl', '-fsSL', url, '-o', path], check=True)
    if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
        raise ValueError(f'checksum mismatch: {path}')
if not source.exists():
    subprocess.run(['tar', 'xzf', 'out/deps/ncnn.tar.gz', '-C', source.parent], check=True)
build = Path('out') / ('ncnn-' + target)
prefix = Path('out/deps') / target
options = ['-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_POLICY_VERSION_MINIMUM=3.5',
           f'-DCMAKE_INSTALL_PREFIX={prefix.resolve()}']
if target != 'host':
    options.append('-DCMAKE_TOOLCHAIN_FILE=' + str(Path(f'cmake/{target}.cmake').resolve()))
for name in 'OPENMP VULKAN PIXEL BUILD_EXAMPLES BUILD_TOOLS BUILD_BENCHMARK BENCHMARK INT8 ARM82 RUNTIME_CPU'.split():
    options.append(f'-DNCNN_{name}=OFF')
if target != 'host':
    options.extend(['-DNCNN_OPENMP=ON', '-DNCNN_SIMPLEOMP=ON'])
if args.amd64:
    options.extend([
        '-DNCNN_RUNTIME_CPU=ON',
        '-DNCNN_SSE2=ON', '-DNCNN_AVX=ON', '-DNCNN_AVX2=ON', '-DNCNN_FMA=ON',
        '-DNCNN_FMA4=OFF', '-DNCNN_XOP=OFF', '-DNCNN_F16C=OFF',
        '-DNCNN_AVXVNNI=OFF', '-DNCNN_AVXVNNIINT8=OFF', '-DNCNN_AVXVNNIINT16=OFF',
        '-DNCNN_AVXNECONVERT=OFF',
        '-DNCNN_AVX512=OFF', '-DNCNN_AVX512VNNI=OFF', '-DNCNN_AVX512BF16=OFF',
        '-DNCNN_AVX512FP16=OFF',
    ])
options.append('-DNCNN_BF16=ON')
keep = ('gelu reduction binaryop concat convolutiondepthwise gemm hardsigmoid hardswish layernorm '
        'multiheadattention permute softmax squeeze swish matmul sigmoid input convolution '
        'pooling relu padding packing flatten innerproduct reshape split slice cast crop '
        'gridsample memorydata tanh').split()
for layer in re.findall(r'^ncnn_add_layer\((\w+)', (source / 'src/CMakeLists.txt').read_text(), re.M):
    options.append(f'-DWITH_LAYER_{layer.lower()}={"ON" if layer.lower() in keep else "OFF"}')
build.mkdir(exist_ok=True)
subprocess.run(['cmake', '-S', source.resolve(), '-B', build.resolve(), *options], cwd=build, check=True)
subprocess.run(['cmake', '--build', build, '-j3'], check=True)
subprocess.run(['cmake', '--install', build], check=True)
