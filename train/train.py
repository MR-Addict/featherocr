"""Train one residual CTC classifier on frozen mobile OCR features."""

import string

import numpy as np
import onnx
import torch
from torch import nn

from backbone import WORK, backbone

SOURCE_ORDER = '_' + string.digits + string.ascii_uppercase + string.ascii_lowercase


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = nn.Linear(120, 63)
        self.extra = nn.Sequential(nn.Conv1d(600, 192, 3, padding=1), nn.BatchNorm1d(192),
                                   nn.ReLU(), nn.Dropout(.15), nn.Conv1d(192, 63, 1))

    def forward(self, x):
        return self.base(x[:, :, :120]) + self.extra(x.transpose(1, 2)).transpose(1, 2)


def train():
    torch.manual_seed(42)
    torch.set_num_threads(4)
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    arrays, texts = [], []
    for source in ('samples', 'extra', 'scenes'):
        with np.load(WORK / f'{source}train.npz') as data:
            arrays.append(torch.tensor(data['x'], dtype=torch.float32, device=device))
            texts.extend(data['text'].tolist())
    x = torch.cat(arrays)
    anchor_count = len(arrays[0])
    del arrays
    if any(len(t) + sum(a == b for a, b in zip(t, t[1:])) > x.size(1) for t in texts):
        raise ValueError('insufficient CTC time steps')
    targets = nn.utils.rnn.pad_sequence([torch.tensor([SOURCE_ORDER.index(c) for c in t])
                                         for t in texts], batch_first=True)
    lengths = torch.tensor(list(map(len, texts)))
    params = {n.output[0]: onnx.numpy_helper.to_array(n.attribute[0].t)
              for n in backbone().graph.node if n.output[0].startswith('linear_8.')}
    net = Head().to(device)
    net.base.requires_grad_(False)
    net.base.weight.copy_(torch.tensor(params['linear_8.w_0'][:, :63].T))
    net.base.bias.copy_(torch.tensor(params['linear_8.b_0'][:63]))
    opt = torch.optim.AdamW(net.extra.parameters(), lr=.0015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 12, eta_min=.0001)
    indices = torch.cat([torch.arange(len(x)), torch.arange(anchor_count)])
    print('device:', device, 'samples:', len(x), flush=True)
    for epoch in range(12):
        total = 0
        for ids in indices[torch.randperm(len(indices))].split(256):
            logits = net(x[ids.to(device)]).transpose(0, 1).log_softmax(2).cpu()
            loss = nn.CTCLoss()(logits, targets[ids], torch.full_like(ids, 16), lengths[ids])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(ids)
        schedule.step()
        print(epoch + 1, 'CTC', total / len(indices), flush=True)
    torch.save(net.cpu().state_dict(), WORK / 'head.pt')


if __name__ == '__main__':
    train()
