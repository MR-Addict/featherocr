"""Generate local C++ resources from the portable NCNN release model."""
import argparse
import json
import math
from pathlib import Path
import string
import struct


def convert(graph, data, arm):
    lines = graph.splitlines()
    if lines[-1].split()[0] != 'Softmax':
        raise ValueError('expected a final Softmax')
    # The decoder takes logits and applies its own normalization.
    lines.pop()
    lines[1] = ' '.join(str(int(k)-1) for k in lines[1].split())
    last = lines[-1].split()
    last[4+int(last[2])] = 'out0'
    lines[-1] = ' '.join(last)
    result = bytearray()
    offset = 0
    for i, line in enumerate(lines[2:], 2):
        fields = line.split()
        layer = fields[0]
        if layer == 'GELU':
            lines[i] = line.replace('GELU', 'LookupGelu', 1)
        if layer in ('MultiHeadAttention', 'Gemm', 'LayerNorm', 'InnerProduct'):
            break
        if layer not in ('Convolution', 'ConvolutionDepthWise'):
            continue
        params = dict(s.split('=') for s in fields[4+int(fields[2])+int(fields[3]):])
        channels, count = int(params['0']), int(params['6'])
        if struct.unpack_from('<I', data, offset)[0] != 0:
            raise ValueError('expected FP32 convolution weights')
        end = offset + 4 + count*4
        if (layer == 'Convolution' and channels in (96,192,384,768) and params['1'] == '1'
                and params.get('11','1') == '1' and '9' not in params):
            # Keep identical rounded weights on x86, where NCNN handles layout.
            weights = memoryview(data)[offset+4:end].cast('I')
            if arm:
                stride = count // channels
                for start in range(0, count, 8*stride):
                    for k in range(start, start+stride):
                        result.extend(struct.pack('<8H', *((w+32768)>>16 for w in weights[k:k+8*stride:stride])))
            else:
                # NCNN native BF16 tag: same rounded values, half the bytes.
                result.extend(struct.pack('<I', 0x01348B83))
                for w in weights:
                    result.extend(struct.pack('<H', ((w+32768) >> 16) & 0xffff))
                if count % 2:
                    result.extend(bytes(2))
            if arm:
                lines[i] = line.replace('Convolution', 'Packed', 1)
        else:
            result.extend(data[offset:end])
        offset = end
        if params.get('5') == '1':
            result.extend(data[offset:offset+4*channels])
            offset += 4*channels
    result.extend(data[offset:])
    return '\n'.join(lines)+'\n', result


def gelu_table():
    for i in range(65536):
        # Match the calibrated NumPy table where libm cancellation differs at -6.8125.
        if i == 0xc0da:
            yield 43191
            continue
        x = struct.unpack('<f', struct.pack('<I', i<<16))[0]
        y = .5*x*(1 + math.tanh(.79788452*(x + .044715*x*x*x)))
        yield struct.unpack('<I', struct.pack('<f', y))[0] >> 16


def generate(source, dest, arm, version):
    config = json.loads((source/'config.json').read_text())
    if config.get('decoder') == 'visual':
        threshold = config.get('threshold')
        stretch = config.get('stretch', 1.0)
        if (config.get('version') != version
                or config.get('alphabet') != string.digits+string.ascii_letters
                or config.get('input_width') != 224
                or config.get('input_height') not in (32, 48)
                or (type(threshold) not in (int, float) or not math.isfinite(threshold)
                    or not 0 < threshold < 1)
                or (type(stretch) not in (int, float) or not math.isfinite(stretch)
                    or not stretch > 0)):
            raise ValueError('incompatible model configuration')
        graph, weights = convert((source/'featherocr.param').read_text(),
                                 (source/'featherocr.bin').read_bytes(), arm)
        dest.mkdir(parents=True, exist_ok=True)
        (dest/'threshold.h').write_text(f"constexpr double threshold = {threshold};\n")
        with (dest/'weights.h').open('w') as f:
            print('#define FEATHER_VISUAL_V07 1', file=f)
            print(f"constexpr int input_width = {config['input_width']}, input_height = {config['input_height']};",file=f)
            print(f'constexpr double input_stretch = {stretch};', file=f)
            print(f'constexpr char alphabet[] = "{config["alphabet"]}";', file=f)
            print('constexpr unsigned short gelu_table[] = {', file=f)
            table = list(gelu_table())
            for i in range(0,len(table),64):
                print(','.join(map(str,table[i:i+64]))+',', file=f)
            print('};', file=f)
            print('constexpr char graph[] = R"NCNN(' + graph + ')NCNN";', file=f)
            print('alignas(64) constexpr unsigned char weights[] = {', file=f)
            for i in range(0,len(weights),64):
                print(','.join(map(str, weights[i:i+64]))+',', file=f)
            print('};', file=f)
        return
    words = json.loads((source/'vocabulary.json').read_text())
    if (config['version'] != version or config['alphabet'] != string.digits+string.ascii_letters
            or (config['input_width'], config['input_height']) != (192, 32)
            or not 0 < config['threshold'] < 1):
        raise ValueError('incompatible model configuration')
    sizes = {'reliability': 15, 'ranking': 15, 'joint': 3}
    for key, size in sizes.items():
        values = config.get(key)
        if (not isinstance(values, list) or len(values) != size or
                not all(type(v) in (int, float) and math.isfinite(v) for v in values)):
            raise ValueError(f'invalid {key} coefficients')
    graph, weights = convert((source/'featherocr.param').read_text(),
                             (source/'featherocr.bin').read_bytes(), arm)
    dest.mkdir(parents=True, exist_ok=True)
    (dest/'threshold.h').write_text(f"constexpr double threshold = {config['threshold']};\n")
    with (dest/'weights.h').open('w') as f:
        print(f"constexpr int input_width = {config['input_width']}, input_height = {config['input_height']};",file=f)
        print('#define FEATHER_SECOND_VIEW 1', file=f)
        for key in sizes:
            print(f'constexpr double {key}[] = {{' + ','.join(map(str, config[key])) + '};', file=f)
        print(f'constexpr char alphabet[] = "{config["alphabet"]}";', file=f)
        print('constexpr unsigned short gelu_table[] = {', file=f)
        table = list(gelu_table())
        for i in range(0,len(table),64):
            print(','.join(map(str,table[i:i+64]))+',', file=f)
        print('};', file=f)
        print('constexpr struct Entry { char text[13]; unsigned char count; } vocabulary[] = {', file=f)
        for word, count in sorted(words.items()):
            if not (word.isascii() and word.isalpha() and word.islower() and 2<=len(word)<=12
                    and type(count) is int and 3<=count<=50):
                raise ValueError('invalid vocabulary')
            print(f'{{"{word}",{count}}},', file=f)
        print('};', file=f)
        print('constexpr char graph[] = R"NCNN(' + graph + ')NCNN";', file=f)
        print('alignas(64) constexpr unsigned char weights[] = {', file=f)
        for i in range(0,len(weights),64):
            print(','.join(map(str, weights[i:i+64]))+',', file=f)
        print('};', file=f)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('dest', type=Path)
    parser.add_argument('arch', choices=('arm64','amd64'))
    parser.add_argument('version')
    args = parser.parse_args()
    generate(args.source, args.dest, args.arch=='arm64', args.version)
