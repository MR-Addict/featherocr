"""Adapt the Apache-2.0 PaddleOCR English mobile backbone to compact word crops."""

import hashlib
import subprocess
from pathlib import Path

import numpy as np
import onnx
from onnx import helper
import onnxruntime as ort
from PIL import Image

from labels import ROOT, rows

WORK = Path('out/v04')
URL = ('https://huggingface.co/PaddlePaddle/en_PP-OCRv5_mobile_rec_onnx/resolve/'
       '3fafbc3b5dcf93dd72add9f48368be8a3a2cd33b/inference.onnx')
SHA = 'b5f833dfc5d0eb71da397b4efa06ebeee9b431b690a47d6af40d77d8eabc557f'
POOL = 'p2o.pd_op.pool2d.2.0'
LAST = 'p2o.pd_op.swish.6.0'


def backbone():
    WORK.mkdir(parents=True, exist_ok=True)
    path = WORK / 'reference.onnx'
    if not path.exists():
        subprocess.run(['curl', '-fsSL', URL, '-o', path], check=True)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError('unexpected backbone checksum')
    net = onnx.load(path)
    net.ir_version = 7
    net.graph.input[0].type.tensor_type.shape.dim[2].dim_value = 32
    pool = next(n for n in net.graph.node if n.op_type == 'AveragePool')
    for attr in pool.attribute:
        if attr.name in ('kernel_shape', 'strides'):
            attr.ints[0] = 2
    return net


def pixels(path):
    with Image.open(ROOT / path) as im:
        width = max(16, min(128, round(im.width * 32 / im.height)))
        data = np.zeros((3, 32, 128), dtype=np.float32)
        crop = im.convert('L').resize((width, 32), Image.Resampling.BILINEAR)
        data[:, :, :width] = np.asarray(crop) / 127.5 - 1
        return data


def features():
    net = backbone()
    for name, channels in [(LAST, 120), (POOL, 480)]:
        net.graph.output.append(helper.make_tensor_value_info(name, 1, ['batch', channels, 1, 't']))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.log_severity_level = 3
    session = ort.InferenceSession(net.SerializeToString(), options)
    for source in ('samples', 'extra', 'scenes'):
        items = list(rows('train', (source,)))
        if source == 'scenes':
            dev = [r for r in items if r['id'].startswith('scene-train4-')][:1500]
            excluded = {r['id'] for r in dev}
            items = [r for r in items if r['id'] not in excluded]
        result = []
        for i in range(0, len(items), 24):
            batch = np.stack([pixels(r['path']) for r in items[i:i+24]])
            a, b = session.run([LAST, POOL], {'x': batch})
            result.append(np.concatenate([a, b], axis=1)[:, :, 0].transpose(0, 2, 1).astype('float16'))
        np.savez(WORK / f'{source}train.npz', x=np.concatenate(result), text=[r['text'] for r in items])


if __name__ == '__main__':
    features()
