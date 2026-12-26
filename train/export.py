"""Fold the vocabulary into the graph and prepack pointwise kernels for NEON."""

import struct
import gzip
import json
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import torch

from backbone import Reader, WORK
from labels import ALPHABET, rows

OUT = Path('out/models')


def vocabulary():
    # Never count validation, calibration, or development photographs.
    counts = Counter(r['text'].lower() for r in rows('train', ('scenes',))
                     if not r['id'].startswith('scene-train4-'))
    with gzip.open(WORK/'train.jsonl.gz') as stream:
        photos = json.load(stream)['annotations']
    for photo in photos:
        if int(photo['image_id'],16) % 10 < 2:
            continue
        for paragraph in photo['paragraphs']:
            for line in paragraph['lines']:
                for word in line['words']:
                    text = word['text']
                    if word['legible'] and text and text.isascii() and text.isalpha() and 2 <= len(text) <= 12:
                        counts[text.lower()] += 1
    return sorted((word, min(n,50)) for word,n in counts.items() if word.isalpha() and n >= 3)


def _memory_elements(params):
    w, h = int(params.get('0', '0')), int(params.get('1', '0'))
    d, c = int(params.get('11', '0')), int(params.get('2', '0'))
    if d:
        return w * h * d * c
    if c:
        return w * h * c
    if h:
        return w * h
    if w:
        return w
    return 1


def _fp32_matmul_as_gemm(fields):
    """Turn the STN grid MatMul into a fp32-output Gemm.

    NCNN stores MatMul outputs at BF16 precision when bf16 storage is enabled;
    a one-ULP grid-coordinate difference between ARM64 and x86 can shift
    bilinear GridSample interpolation by a pixel fraction.  Gemm's
    output_elemtype=1 keeps grid coordinates in fp32 and is bit-identical
    across the ARM64 and AMD64 targets.
    """
    if len(fields) < 5 or int(fields[2]) != 2 or int(fields[3]) != 1:
        return None
    nb, nt = int(fields[2]), int(fields[3])
    bottoms = fields[4:4 + nb]
    tops = fields[4 + nb:4 + nb + nt]
    params = dict(s.split('=', 1) for s in fields[4 + nb + nt:] if '=' in s)
    trans_b = params.get('0', '0')
    return (f"Gemm {fields[1]} 2 1 {bottoms[0]} {bottoms[1]} {tops[0]} "
            f"0=1 1=1 2=0 3={trans_b} 4=0 5=0 6=0 7=0 8=0 9=0 "
            f"10=-1 11=0 12=0 13=1 14=0")


def pack(graph, data):
    lines = graph.splitlines()
    offset = 0
    result = bytearray()
    for index, line in enumerate(lines[2:], 2):
        fields = line.split()
        layer = fields[0]
        if layer == 'GELU':
            lines[index] = line.replace('GELU', 'LookupGelu', 1)
        if layer in ('MultiHeadAttention', 'LayerNorm'):
            break  # The remaining SVTR neck/context encoder uses standard NCNN storage.
        if layer == 'MatMul':
            rewritten = _fp32_matmul_as_gemm(fields)
            if rewritten is not None:
                lines[index] = rewritten
            continue
        if layer in ('Convolution', 'ConvolutionDepthWise'):
            params = dict(s.split('=') for s in fields[4+int(fields[2])+int(fields[3]):])
            channels, count = int(params['0']), int(params['6'])
            if struct.unpack_from('<I', data, offset)[0] != 0:
                raise ValueError('expected FP32 convolution weights')
            end = offset + 4 + count * 4
            if (layer == 'Convolution' and channels in (96,192,384,768) and params['1'] == '1'
                    and params.get('11', '1') == '1' and '9' not in params):
                weights = np.frombuffer(data, dtype='<u4', count=count, offset=offset+4)
                tiles = weights.reshape(channels//8, 8, -1).transpose(0, 2, 1)
                result += ((tiles.astype(np.uint64) + 32768) >> 16).astype('<u2').tobytes()
                lines[index] = line.replace('Convolution', 'Packed', 1)
            else:
                result += data[offset:end]
            offset = end
            if params.get('5') == '1':
                result += data[offset:offset+4*channels]
                offset += 4*channels
        elif layer == 'InnerProduct':
            params = dict(s.split('=') for s in fields[4+int(fields[2])+int(fields[3]):])
            channels, count = int(params['0']), int(params['2'])
            if struct.unpack_from('<I', data, offset)[0] != 0:
                raise ValueError('expected FP32 inner-product weights')
            end = offset + 4 + count * 4 + (4 * channels if params.get('1') == '1' else 0)
            result += data[offset:end]
            offset = end
        elif layer == 'MemoryData':
            params = dict(s.split('=') for s in fields[4+int(fields[2])+int(fields[3]):])
            count = _memory_elements(params)
            load_type = int(params.get('21', '1'))
            end = offset + count * 4 + (4 if load_type == 0 else 0)
            result += data[offset:end]
            offset = end
        else:
            continue
    result += data[offset:]
    if lines[-1].split()[0] != 'Softmax':
        raise ValueError('expected final Softmax')
    # Feed logits to the CLI; it computes the CTC score itself.
    lines.pop()
    lines[1] = ' '.join(str(int(k)-1) for k in lines[1].split())
    last = lines[-1].split()
    last[4+int(last[2])] = 'out0'
    lines[-1] = ' '.join(last)
    return '\n'.join(lines)+'\n', result


def gelu_table():
    x = (np.arange(65536, dtype=np.uint32) << 16).view(np.float32).astype('f8')
    with np.errstate(invalid='ignore'):
        y = .5*x*(1 + np.tanh(.79788452*(x + .044715*x*x*x)))
    return y.astype('f4').view('u4') >> 16


def checkpoint_info(checkpoint):
    if checkpoint == 'selected':
        return Path('out/v06/selected.pt'), 192
    return WORK/f'{checkpoint}.pt', 128


def export(checkpoint='reader'):
    model = Reader().eval()
    path, width = checkpoint_info(checkpoint)
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    OUT.mkdir(exist_ok=True)
    (OUT/'checkpoint.txt').write_text(checkpoint+'\n')
    onnx_path = OUT/'labels.onnx'
    onnx.save(model.export(), onnx_path)
    (OUT/'featherocr.onnx').write_bytes(onnx_path.read_bytes())
    subprocess.run([Path('out/.venv/bin/pnnx').resolve(), 'labels.onnx',
                    f'inputshape=[1,3,32,{width}]', 'fp16=0'], cwd=OUT, check=True)
    params, weights = OUT/'labels.ncnn.param', OUT/'labels.ncnn.bin'
    graph, data = pack(params.read_text(), weights.read_bytes())
    params.write_text(graph)
    weights.write_bytes(data)
    (OUT/'threshold.h').write_text('constexpr double threshold = 0;\n')
    with (OUT/'weights.h').open('w') as header:
        print(f'constexpr int input_width = {width}, input_height = 32;', file=header)
        print(f'constexpr char alphabet[] = "{ALPHABET}";', file=header)
        print('constexpr unsigned short gelu_table[] = {', file=header)
        for block in np.split(gelu_table(), 1024):
            print(','.join(map(str, block))+',', file=header)
        print('};', file=header)
        print('constexpr struct Entry { char text[13]; unsigned char count; } vocabulary[] = {', file=header)
        for word, count in vocabulary():
            print(f'{{"{word}",{count}}},', file=header)
        print('};', file=header)
        print('constexpr char graph[] = R"NCNN(' + graph + ')NCNN";', file=header)
        print('alignas(64) constexpr unsigned char weights[] = {', file=header)
        for i in range(0, len(data), 64):
            print(','.join(map(str, data[i:i+64])) + ',', file=header)
        print('};', file=header)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    variants = [f'domain-{arm}{suffix}' for arm in ('easy','hard','focus') for suffix in ('','-2','-3')]
    parser.add_argument('--checkpoint', choices=['reader','clean','hard','focus','selected',*variants], default='reader')
    export(parser.parse_args().checkpoint)
