"""Check classifier fusion, then quantify the effect of NCNN weight compression."""

import itertools
import subprocess

import numpy as np
import onnx
import onnxruntime as ort
import torch

from backbone import LAST, POOL, WORK, backbone, pixels
from export import OUT
from labels import ALPHABET, ROOT, rows
from train import Head, SOURCE_ORDER


def verify():
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 3
    opts.log_severity_level = 3
    torch.set_num_threads(2)
    base = backbone()
    for name, channels in [(LAST, 120), (POOL, 480)]:
        base.graph.output.append(onnx.helper.make_tensor_value_info(name, 1, [1, channels, 1, 16]))
    encoder = ort.InferenceSession(base.SerializeToString(), opts)
    fused = ort.InferenceSession(str(OUT / 'labels.onnx'), opts)
    head = Head().eval()
    head.load_state_dict(torch.load(WORK / 'head.pt', map_location='cpu', weights_only=True))
    order = [SOURCE_ORDER.index(c) for c in '_' + ALPHABET]
    correct = same = 0
    samples = list(rows('val', ('samples',)))
    for row in samples:
        inputs = {'x': pixels(row['path'])[None]}
        a, b = encoder.run([LAST, POOL], inputs)
        x = np.concatenate([a, b], axis=1)[:, :, 0].transpose(0, 2, 1)
        with torch.no_grad():
            ref = head(torch.from_numpy(x)).numpy()[0][:, order]
        scores = fused.run(None, inputs)[0][0, :, 0].T
        np.testing.assert_allclose(scores, ref, atol=0.001, rtol=0.001)
        text = ''.join(ALPHABET[c-1] for c, _ in itertools.groupby(scores.argmax(1)) if c)
        cli = subprocess.run(['out/build/featherocr', ROOT / row['path']], capture_output=True, text=True)
        if cli.returncode not in (0, 4):
            raise RuntimeError(cli.stderr)
        same += cli.stdout.strip() == text
        correct += cli.stdout.strip() == row['text']
    print('validation', len(samples), 'native correct', correct, 'native/ONNX agreement', same)
    if same < len(samples)*0.99:
        raise ValueError('excessive conversion drift')


if __name__ == '__main__':
    verify()
