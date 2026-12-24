"""Fuse the trained classifier into one NCNN graph and embed its FP16 weights."""

import subprocess
from pathlib import Path

import onnx
from onnx import helper, numpy_helper
import torch

from backbone import LAST, POOL, WORK, backbone
from labels import ALPHABET
from train import SOURCE_ORDER

OUT = Path('out/models')


def export():
    net = backbone()
    graph = net.graph
    weights = torch.load(WORK / 'head.pt', map_location='cpu', weights_only=True)
    order = [SOURCE_ORDER.index(c) for c in '_' + ALPHABET]
    # Replace the original vocabulary projection, keeping the contextual features.
    end = next(i for i, n in enumerate(graph.node) if LAST in n.output)
    del graph.node[end+1:]
    for node in list(graph.node):
        if node.output[0].startswith('linear_8.'):
            graph.node.remove(node)

    def conv(name, source, w, b):
        graph.initializer.extend([numpy_helper.from_array(w.numpy()[:, :, None, :], name+'.w'),
                                  numpy_helper.from_array(b.numpy(), name+'.b')])
        k = w.shape[-1]
        graph.node.append(helper.make_node('Conv', [source, name+'.w', name+'.b'], [name],
                                           kernel_shape=[1, k], pads=[0, k//2, 0, k//2]))

    graph.node.append(helper.make_node('Concat', [LAST, POOL], ['features'], axis=1))
    conv('base', LAST, weights['base.weight'][order, :, None], weights['base.bias'][order])
    scale = weights['extra.1.weight'] / (weights['extra.1.running_var'] + 1e-5).sqrt()
    conv('proj', 'features', weights['extra.0.weight'] * scale[:, None, None],
         (weights['extra.0.bias'] - weights['extra.1.running_mean']) * scale + weights['extra.1.bias'])
    graph.node.append(helper.make_node('Relu', ['proj'], ['hidden']))
    conv('res', 'hidden', weights['extra.4.weight'][order], weights['extra.4.bias'][order])
    graph.node.append(helper.make_node('Add', ['res', 'base'], ['logits']))
    del graph.output[:]
    graph.output.append(helper.make_tensor_value_info('logits', 1, [1, 63, 1, 16]))
    onnx.checker.check_model(net)
    OUT.mkdir(exist_ok=True, parents=True)
    onnx.save(net, OUT / 'labels.onnx')
    subprocess.run([Path('out/.venv/bin/pnnx').resolve(), 'labels.onnx',
                    'inputshape=[1,3,32,128]', 'fp16=1'], cwd=OUT, check=True)
    (OUT / 'threshold.h').write_text('constexpr double threshold = 0;\n')
    with (OUT / 'weights.h').open('w') as header:
        print(f'constexpr char alphabet[] = "{ALPHABET}";', file=header)
        print('constexpr char graph[] = R"NCNN(' + (OUT / 'labels.ncnn.param').read_text()
              + ')NCNN";', file=header)
        data = (OUT / 'labels.ncnn.bin').read_bytes()
        print('alignas(64) constexpr unsigned char weights[] = {', file=header)
        for i in range(0, len(data), 64):
            print(','.join(map(str, data[i:i+64])) + ',', file=header)
        print('};', file=header)


if __name__ == '__main__':
    export()
