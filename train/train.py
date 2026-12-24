"""Fine-tune the English projection using quality-filtered real words on MPS."""

import itertools
import json
import time

import cv2
import numpy as np
import onnxruntime as ort
import torch
from torch import nn

from backbone import ALPHABET, WORK, Reader, backbone


def decode(path):
    return ''.join(ALPHABET[c-1] for c, _ in itertools.groupby(path) if c)


def load(name):
    return np.load(WORK/f'{name}.npy', mmap_mode='r'), json.loads((WORK/f'{name}.json').read_text())


def select(images, texts):
    # The full-height teacher is used offline for filtering only. Do not overwrite labels.
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    teacher = ort.InferenceSession(backbone(48).SerializeToString(), options)
    eligible = []
    for i in range(0, len(texts), 32):
        batch = images[i:i+32].transpose(0, 3, 1, 2).astype('f4') / 127.5 - 1
        scores = teacher.run(None, {'x': batch})[0]
        for j, pred in enumerate(scores.astype('float16').argmax(2)):
            label = texts[i+j]
            if decode(pred) == label and len(label) + sum(a == b for a,b in zip(label,label[1:])) <= 16:
                eligible.append(i+j)
    return eligible


def batch_tensor(images, device):
    batch = np.stack([cv2.resize(im, (128, 32)) for im in images])
    return torch.from_numpy(batch).permute(0,3,1,2).contiguous().to(device).float()/127.5 - 1


def fit(model, images, texts, eligible, device, rate=2e-6, count=17000):
    labels = nn.utils.rnn.pad_sequence([torch.tensor([ALPHABET.index(c)+1 for c in t])
                                       for t in texts], batch_first=True)
    lengths = torch.tensor(list(map(len, texts)))
    opt = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=.001)
    # Keep the pretrained normalization statistics fixed while updating weights.
    model.eval()
    chosen = torch.tensor(eligible)[torch.randperm(len(eligible))[:count]]
    total = 0.
    start = time.time()
    for ids in chosen.split(64):
        logits = model(batch_tensor(images[ids.numpy()], device)).cpu()
        scores = logits.transpose(0, 1).contiguous().log_softmax(2)
        loss = nn.CTCLoss()(scores, labels[ids], torch.full_like(ids, 16), lengths[ids])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        total += loss.item()*len(ids)
    print(device, 'eligible', len(eligible), 'used', len(chosen), 'loss', total/len(chosen),
          'seconds', round(time.time()-start, 2), flush=True)


def balance(model, device):
    # Restore mixed-case performance without allowing synthetic examples to dominate.
    real, text = load('scene')
    generated, codes = load('synthetic')
    keep = json.loads((WORK/'scene-eligible.json').read_text())[:10000]
    mixed = np.concatenate([real[keep], generated[:6000]])
    targets = [text[i] for i in keep] + codes[:6000]
    fit(model, mixed, targets, list(range(len(targets))), device, rate=3e-6)


def main():
    torch.manual_seed(101)
    torch.set_num_threads(4)
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    model = Reader().to(device)
    images, texts = load('scene')
    eligible = select(images, texts)
    (WORK/'scene-eligible.json').write_text(json.dumps(eligible))
    fit(model, images, texts, eligible, device)
    torch.save(model.state_dict(), WORK/'scene-reader.pt')
    torch.manual_seed(111)
    model = Reader().eval()
    model.load_state_dict(torch.load(WORK/'scene-reader.pt', map_location='cpu', weights_only=True))
    model.to(device)
    balance(model, device)
    torch.save(model.state_dict(), WORK/'reader.pt')


if __name__ == '__main__':
    main()
