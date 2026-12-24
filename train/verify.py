"""Compare PyTorch, ONNX Runtime and the native reader on the frozen test split."""

import json
import subprocess
import sys
from pathlib import Path

import onnxruntime as ort
import torch

from train import ROOT, OUT, load, decode

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.evaluate import score

torch.set_num_threads(3)
net = torch.jit.load(str(OUT / 'labels.pt')).eval()
torch.onnx.export(net, torch.zeros(1, 1, 24, 128), OUT / 'labels.onnx',
                  dynamo=False, opset_version=17, input_names=['input'])
session = ort.InferenceSession(str(OUT / 'labels.onnx'))
images, texts = load('test', ('samples',))
rows = [r for r in map(json.loads, (ROOT / 'samples.jsonl').read_text().splitlines()) if r['split'] == 'test']
predictions = {}
with torch.no_grad():
    for row, image in zip(rows, images, strict=True):
        x = image.unsqueeze(0)
        logits = net(x)
        other = torch.from_numpy(session.run(None, {'input': x.numpy()})[0])
        torch.testing.assert_close(other, logits, atol=1e-4, rtol=1e-4)
        cli = subprocess.run(['out/build/featherocr', ROOT / row['path'], '--json'],
                             text=True, capture_output=True)
        if cli.returncode not in (0, 4):
            raise RuntimeError(cli.stderr)
        text = json.loads(cli.stdout)['text']
        if decode(logits) != [text] or decode(other) != [text]:
            raise ValueError(f"backend mismatch: {row['id']}")
        predictions[row['id']] = text
for source in ['all', 'seen', 'ibmplexmono', 'inconsolata', 'spacemono']:
    ref = {r['id']: r['text'] for r in rows if source in ('all', r['source']) or
           (source == 'seen' and r['source'] != 'spacemono')}
    print(source, score(ref, {k: predictions[k] for k in ref}))
Path('out/predictions.json').write_text(json.dumps(predictions))
