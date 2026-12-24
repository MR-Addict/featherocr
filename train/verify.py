"""Verify conversion and measure end-to-end drift on the development split."""

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import onnxruntime as ort
import torch

from backbone import WORK, Reader
from train import decode


def pixels(path):
    im = cv2.imread(str(path))
    h, w = im.shape[:2]
    width = min(128, max(12, round(w*38.4/h)))
    x = np.zeros((32,128,3), dtype=np.float32)
    x[:, :width] = cv2.resize(im, (width,32)).astype('f4')/127.5 - 1
    return x.transpose(2,0,1)


def infer(path, binary='out/build/featherocr'):
    result = subprocess.run([binary, path, '--json'], capture_output=True, text=True, timeout=15)
    if result.returncode not in (0,4):
        raise RuntimeError(f'{path}: {result.stderr}')
    return json.loads(result.stdout)


def verify():
    torch.set_num_threads(3)
    model = Reader().eval()
    model.load_state_dict(torch.load(WORK/'reader.pt', map_location='cpu', weights_only=True))
    session = ort.InferenceSession('out/models/labels.onnx')
    with (WORK/'train.jsonl').open() as f:
        rows = [r for r in map(json.loads, f) if r['split']=='dev'][:500]
    if len(rows) != 500:
        raise ValueError('incomplete development split')
    paths = [WORK/'train'/(r['id']+'.png') for r in rows]
    predictions = []
    with torch.no_grad():
        for i in range(0, len(paths), 16):
            batch = np.stack([pixels(path) for path in paths[i:i+16]])
            output = session.run(None, {'x': batch})[0]
            reference = model(torch.from_numpy(batch)).softmax(-1).numpy()
            np.testing.assert_allclose(output, reference, atol=.001, rtol=.001)
            predictions.extend(decode(ids) for ids in output.argmax(2))
    with ThreadPoolExecutor(4) as pool:
        native = [r['text'] for r in pool.map(infer, paths)]
    agreement = sum(a == b for a,b in zip(native,predictions,strict=True))
    accuracy = lambda pred: sum(p == r['text'] for p,r in zip(pred,rows,strict=True))/len(rows)
    print('ONNX', accuracy(predictions), 'native', accuracy(native), 'agreement', agreement, '/', len(rows))
    if agreement < len(rows)*.94 or accuracy(native) < accuracy(predictions)-.02:
        raise ValueError('excessive BF16 conversion drift')


if __name__ == '__main__':
    verify()
