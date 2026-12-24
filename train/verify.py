"""Verify conversion and measure end-to-end drift on the development split."""

import json
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import onnxruntime as ort
import torch

from backbone import WORK, Reader
from export import vocabulary
from labels import ALPHABET


def decode_beam(probs, counts):
    """Independent reference for the 24-path decoder, operating on ONNX probabilities."""
    paths = {('', 0): 1.}
    for step in probs:
        pending = {}
        for c in np.argsort(-step, kind='stable')[:7]:
            if step[c] < .00015:
                break
            for (text, last), mass in paths.items():
                key = (text + ALPHABET[c-1] if c and c != last else text, c)
                pending[key] = pending.get(key, 0.) + mass * float(step[c])
        paths = dict(sorted(pending.items(), key=lambda item: -item[1])[:24])
    words = {}
    for (text, _), mass in paths.items():
        words[text] = words.get(text, 0.) + mass
    best = max(words, key=words.get)
    if any(c.isdigit() for c in best):
        return best
    return max(words, key=lambda t: words[t] * (1 + counts.get(t.lower(), 0))**1.25)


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
    checkpoint = Path('out/models/checkpoint.txt').read_text().strip()
    model.load_state_dict(torch.load(WORK/f'{checkpoint}.pt', map_location='cpu', weights_only=True))
    session = ort.InferenceSession('out/models/labels.onnx')
    with (WORK/'train.jsonl').open() as f:
        rows = [r for r in map(json.loads, f) if r['split']=='dev'][:500]
    if len(rows) != 500:
        raise ValueError('incomplete development split')
    paths = [WORK/'train'/(r['id']+'.png') for r in rows]
    counts = dict(vocabulary())
    predictions = []
    with torch.no_grad():
        for i in range(0, len(paths), 16):
            batch = np.stack([pixels(path) for path in paths[i:i+16]])
            output = session.run(None, {'x': batch})[0]
            reference = model(torch.from_numpy(batch)).softmax(-1).numpy()
            np.testing.assert_allclose(output, reference, atol=.001, rtol=.001)
            predictions.extend(decode_beam(p, counts) for p in output)
    with ThreadPoolExecutor(4) as pool:
        native = [r['text'] for r in pool.map(infer, paths)]
    agreement = sum(a == b for a,b in zip(native,predictions,strict=True))
    accuracy = lambda pred: sum(p == r['text'] for p,r in zip(pred,rows,strict=True))/len(rows)
    print('ONNX', accuracy(predictions), 'native', accuracy(native), 'agreement', agreement, '/', len(rows))
    if agreement < len(rows)*.94 or accuracy(native) < accuracy(predictions)-.02:
        raise ValueError('excessive BF16 conversion drift')


if __name__ == '__main__':
    verify()
