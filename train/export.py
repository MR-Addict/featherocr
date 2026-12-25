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


def pack(graph, data):
    lines = graph.splitlines()
    offset = 0
    result = bytearray()
    for index, line in enumerate(lines[2:], 2):
        fields = line.split()
        layer = fields[0]
        if layer == 'GELU':
            lines[index] = line.replace('GELU', 'LookupGelu', 1)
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
