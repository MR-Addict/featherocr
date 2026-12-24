"""Fine-tune the English projection using quality-filtered real words on MPS."""

import argparse
import itertools
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort
import torch
from torch import nn

from backbone import ALPHABET, WORK, Reader, backbone

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.evaluate import distance


def decode(path):
    return ''.join(ALPHABET[c-1] for c, _ in itertools.groupby(path) if c)


def load(name):
    return np.load(WORK/f'{name}.npy', mmap_mode='r'), json.loads((WORK/f'{name}.json').read_text())


def select(images, texts):
    # The full-height teacher is used offline for filtering only. Do not overwrite labels.
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    teacher = ort.InferenceSession(backbone(48).SerializeToString(), options)
    eligible, hard = [], []
    for i in range(0, len(texts), 32):
        batch = images[i:i+32].transpose(0, 3, 1, 2).astype('f4') / 127.5 - 1
        scores = teacher.run(None, {'x': batch})[0]
        for j, probs in enumerate(scores.astype('float16')):
            label = texts[i+j]
            if len(label) + sum(a == b for a,b in zip(label,label[1:])) > 16:
                continue
            pred = decode(probs.argmax(1))
            if pred == label:
                eligible.append(i+j)
            elif distance(pred, label) == 1 and probs.max(1).prod() < .6:
                hard.append(i+j)
    return eligible, hard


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


def refine(model, device, arm):
    """Matched budgets for the extra fine-tuning ablation. No label replacement."""
    images, labels = load('scene')
    synth, codes = load('synthetic')
    clean = json.loads((WORK/'scene-eligible.json').read_text())
    hard = json.loads((WORK/'scene-hard.json').read_text())

    def special(t):
        return len(t) >= 8 or (not t.isdigit() and not t.isalpha())

    def sample(pool, n):
        return list(np.random.default_rng(505).choice(sorted(pool), n, replace=False))

    ids = sample(clean, 9000)
    ids += sample(set(clean if arm=='clean' else hard)-set(ids), 2000)
    remaining = {i for i in clean if arm!='focus' or special(labels[i])}
    ids += sample(remaining-set(ids), 2000)
    sy = sample([i for i,t in enumerate(codes) if arm!='focus' or special(t)], 2000)
    x = np.concatenate([images[ids],synth[sy]])
    targets = [labels[i] for i in ids] + [codes[i] for i in sy]
    torch.manual_seed(501)
    fit(model,x,targets,list(range(len(targets))),device,rate=1e-6)


def adapt(model, device, arm, epoch):
    """Mine only training photos. Use their human labels, even on near misses."""
    images, texts = load('train')
    synthetic, codes = load('synthetic')
    easy, hard, mixed, long = [], [], [], []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(texts), 96):
            logits = model(batch_tensor(images[i:i+96], device)).cpu()
            values, tokens = logits.softmax(-1).max(-1)
            for j, (path, confidence) in enumerate(zip(tokens.tolist(), values.prod(-1).tolist())):
                idx = i+j
                t = texts[idx]
                if len(t) + sum(a == b for a,b in zip(t,t[1:])) > 16:
                    continue
                edits = distance(t, decode(path))
                if edits == 0:
                    easy.append(idx)
                elif edits == 1 and confidence < .60:
                    hard.append(idx)
                if edits <= 1 and not (t.isalpha() or t.isdigit()):
                    mixed.append(idx)
                if edits <= 1 and len(t) >= 8:
                    long.append(idx)
    print('easy/hard/mixed/long:', len(easy), len(hard), len(mixed), len(long))
    torch.manual_seed(504+epoch)
    rng = np.random.default_rng(504+epoch)
    ids = list(rng.choice(easy, 11500, replace=False))
    for pool, count in [(easy if arm == 'easy' else hard, 2000),
                        (long if arm == 'focus' else easy, 1500)]:
        ids.extend(rng.choice(sorted(set(pool)-set(ids)), count, replace=False))
    # Deliberate resampling: mixed IDs account for only about 2% of natural crops.
    ids.extend(rng.choice(mixed if arm == 'focus' else easy, 1000))
    sy = rng.choice(10000, 1000, replace=False)
    batch = np.concatenate([images[ids], synthetic[sy]])
    labels = [texts[i] for i in ids] + [codes[i] for i in sy]
    fit(model, batch, labels, list(range(len(labels))), device, rate=1.5e-6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--refine', choices=['clean','hard','focus'])
    group.add_argument('--adapt', choices=['easy','hard','focus'])
    parser.add_argument('--epochs', type=int, choices=(1,2,3), default=1)
    args = parser.parse_args()
    torch.manual_seed(101)
    torch.set_num_threads(4)
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    model = Reader().to(device)
    if args.adapt:
        model.load_state_dict(torch.load(WORK/'reader.pt', map_location='cpu', weights_only=True))
        for epoch in range(args.epochs):
            adapt(model, device, args.adapt, epoch)
            name = f'domain-{args.adapt}' + (f'-{epoch+1}' if epoch else '')
            torch.save(model.state_dict(), WORK/f'{name}.pt')
        return
    if args.refine:
        model.load_state_dict(torch.load(WORK/'reader.pt',map_location='cpu',weights_only=True))
        refine(model,device,args.refine)
        torch.save(model.state_dict(),WORK/f'{args.refine}.pt')
        return
    images, texts = load('scene')
    eligible, hard = select(images, texts)
    (WORK/'scene-eligible.json').write_text(json.dumps(eligible))
    (WORK/'scene-hard.json').write_text(json.dumps(hard))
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
