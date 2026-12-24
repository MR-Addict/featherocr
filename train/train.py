"""Train a single FP32 label reader, retaining only the best validation checkpoint."""

import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from labels import ALPHABET, ROOT

OUT = Path('out/models')


def model():
    layers = []
    channels = 1
    for width, pool in [(16, 2), (32, 2), (48, (2, 1)), (64, None)]:
        layers.extend([nn.Conv2d(channels, width, 3, padding=1, bias=False),
                       nn.BatchNorm2d(width), nn.ReLU()])
        if pool:
            layers.append(nn.MaxPool2d(pool))
        channels = width
    return nn.Sequential(*layers, nn.Conv2d(64, 96, (3, 1)), nn.ReLU(),
                         nn.Conv2d(96, len(ALPHABET) + 1, 1))


def rows(split, manifests=('samples', 'extra', 'scenes')):
    for name in manifests:
        with (ROOT / f'{name}.jsonl').open() as file:
            for row in map(json.loads, file):
                if row['split'] == split:
                    yield row


def load(split, manifests=('samples', 'extra', 'scenes')):
    images, labels = [], []
    for row in rows(split, manifests):
        label = row['text']
        if len(label) + sum(a == b for a, b in zip(label, label[1:])) > 32:
            raise ValueError('insufficient CTC time steps')
        with Image.open(ROOT / row['path']) as im:
            canvas = Image.new('L', (128, 24), 255)
            width = min(128, max(1, round(im.width * 24 / im.height)))
            height = min(24, max(1, round(im.height * 128 / im.width)))
            canvas.paste(im.convert('L').resize((width, height), Image.Resampling.NEAREST),
                         (0, (24 - height) // 2))
            images.append(np.asarray(canvas))
        labels.append(label)
    return 1 - torch.from_numpy(np.stack(images)).float()[:, None] / 255, labels


def decode(logits):
    return [''.join(ALPHABET[k - 1] for k, _ in itertools.groupby(row) if k)
            for row in logits.argmax(1).squeeze(1).tolist()]


def train():
    torch.manual_seed(42)
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    inputs, texts = load('train')
    val, expected = load('val')
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    print('CNN:', device, 'CTC: cpu', len(texts), 'training samples', flush=True)
    net = model().to(device)
    inputs, val = inputs.to(device), val.to(device)
    target = nn.utils.rnn.pad_sequence([torch.tensor([ALPHABET.index(c)+1 for c in t])
                                        for t in texts], batch_first=True)
    lengths = torch.tensor(list(map(len, texts)))
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    loss = nn.CTCLoss()
    best = -1
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 12, eta_min=0.00025)
    for epoch in range(12):
        start = time.perf_counter()
        net.train()
        for ids in torch.randperm(len(inputs)).split(128):
            scores = net(inputs[ids.to(device)]).squeeze(2).permute(2, 0, 1).log_softmax(2).cpu()
            cost = loss(scores, target[ids], torch.full_like(ids, scores.size(0)), lengths[ids])
            opt.zero_grad()
            cost.backward()
            opt.step()
        schedule.step()
        net.eval()
        with torch.no_grad():
            pred = decode(torch.cat([net(x) for x in val.split(96)]))
        correct = sum(a == b for a, b in zip(pred, expected))
        print(epoch+1, round(cost.item(), 4), correct, '/', len(expected),
              round(time.perf_counter()-start, 2), 'seconds', flush=True)
        if correct >= best:
            best = correct
            snapshot = model()
            snapshot.load_state_dict(net.state_dict())
            torch.jit.trace(snapshot.eval(), val[:1].cpu()).save(str(OUT / 'labels.pt'))


if __name__ == '__main__':
    train()
