"""Fold the vocabulary into the graph and prepack pointwise kernels for NEON."""

import struct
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
    # Use case-folded training counts only for rejection; never replace decoded text.
    counts = Counter(r['text'].lower() for r in rows('train', ('scenes',))
                     if not r['id'].startswith('scene-train4-'))
    assert all(word.isascii() and word.isalnum() for word in counts)
    return sorted((word, min(n,5)) for word,n in counts.items())


def pack(graph, data):
    lines = graph.splitlines()
    offset = 0
    result = bytearray()
    for index, line in enumerate(lines[2:], 2):
        fields = line.split()
        layer = fields[0]
        if layer == 'GELU':
            lines[index] += ' 0=1'
        if layer in ('MultiHeadAttention', 'Gemm', 'LayerNorm', 'InnerProduct'):
            break  # The remaining context encoder uses standard NCNN storage.
        if layer not in ('Convolution', 'ConvolutionDepthWise'):
            continue
        params = dict(s.split('=') for s in fields[4+int(fields[2])+int(fields[3]):])
        channels, count = int(params['0']), int(params['6'])
        if struct.unpack_from('<I', data, offset)[0] != 0:
            raise ValueError('expected FP32 convolution weights')
        end = offset + 4 + count * 4
        if (layer == 'Convolution' and channels in (96,192,384,768) and params['1'] == '1'
                and params.get('11', '1') == '1' and '9' not in params):
            weights = np.frombuffer(data, dtype='<u4', count=count, offset=offset+4)
            tiles = weights.reshape(channels//8, 8, -1).transpose(0, 2, 1)
            result += ((tiles + 32768) >> 16).astype('<u2').tobytes()
            lines[index] = line.replace('Convolution', 'Packed', 1)
        else:
            result += data[offset:end]
        offset = end
        if params.get('5') == '1':
            result += data[offset:offset+4*channels]
            offset += 4*channels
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


def export():
    model = Reader().eval()
    model.load_state_dict(torch.load(WORK/'reader.pt', map_location='cpu', weights_only=True))
    OUT.mkdir(exist_ok=True)
    onnx.save(model.export(), OUT/'labels.onnx')
    subprocess.run([Path('out/.venv/bin/pnnx').resolve(), 'labels.onnx',
                    'inputshape=[1,3,32,128]', 'fp16=0'], cwd=OUT, check=True)
    params, weights = OUT/'labels.ncnn.param', OUT/'labels.ncnn.bin'
    graph, data = pack(params.read_text(), weights.read_bytes())
    params.write_text(graph)
    weights.write_bytes(data)
    (OUT/'threshold.h').write_text('constexpr double threshold = 0;\n')
    with (OUT/'weights.h').open('w') as header:
        print(f'constexpr char alphabet[] = "{ALPHABET}";', file=header)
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
    export()
