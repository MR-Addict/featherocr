"""Build the 192x32 reader from prepared training pools and rendered labels.

Requires the original out/v05 training caches, domain-focus-3.pt and an
out/v06/rendered.jsonl training manifest. Never writes to the release cache.
"""
import argparse
import json
from pathlib import Path
import random
import time

import cv2
import numpy as np
import torch

from backbone import Reader, WORK, ALPHABET
from labels import rows, ROOT
from train import decode, distance

RUN = Path('out/v06')


def pixels(im, width=128, height=32, stretch=1.2):
    """Match reader.cpp: half-pixel coordinates, round before normalization, zero pad."""
    h,w = im.shape[:2]
    size = max(12, min(width, round(w*height*stretch/h)))
    x = np.clip((np.arange(size)+.5)*w/size-.5, 0, w-1)
    y = np.clip((np.arange(height)+.5)*h/height-.5, 0, h-1)
    i,j = x.astype(int),y.astype(int)
    def row(ids):
        a = im[ids[:,None],i].astype(float)
        b = im[ids[:,None],np.minimum(i+1,w-1)]
        return a + (b-a)*(x-i)[None,:,None]
    a = row(j)
    v = a+(row(np.minimum(h-1,j+1))-a)*(y-j)[:,None,None]
    out = np.zeros((height,width,3),np.float32)
    out[:,:size] = np.floor(v+.5).astype('f4')/127.5-1
    return out.transpose(2,0,1)


def eligible(t, steps=16):
    return len(t)+sum(a==b for a,b in zip(t,t[1:])) <= steps


def pools():
    photos = [(WORK/'train'/(r['id']+'.png'),r['text']) for r in map(json.loads,(WORK/'train.jsonl').open()) if r['split']=='train']
    scenes = list(rows('train', ('scenes',)))
    hold = {r['id'] for r in [r for r in scenes if r['id'].startswith('scene-train4-')][:1500]}
    scene = [(ROOT/r['path'],r['text']) for r in scenes if r['id'] not in hold]
    synth = [(ROOT/r['path'],r['text']) for r in rows('train', ('samples','extra'))]
    for name,items in [('train',photos),('scene',scene),('synthetic',synth)]:
        if [t for _,t in items] != json.loads((WORK/(name+'.json')).read_text()):
            raise ValueError('cache order changed: '+name)
    return photos,scene,synth


@torch.no_grad()
def predict(model, images, device):
    for i in range(0,len(images),96):
        x = torch.from_numpy(np.stack(images[i:i+96])).to(device)
        p,k = model(x).cpu().softmax(-1).max(-1)
        yield from zip(map(decode,k.tolist()),p.prod(-1).tolist())


def mine(model, photos, device):
    if (RUN/'mine.json').exists():
        raise FileExistsError(RUN/'mine.json')
    result = {'easy':[], 'hard':[], 'long':[], 'mixed':[]}
    for i in range(0,len(photos),960):
        images = [pixels(cv2.imread(str(p))) for p,_ in photos[i:i+960]]
        for j,(pred,conf) in enumerate(predict(model,images,device),i):
            t = photos[j][1]
            if not eligible(t):
                continue
            d = distance(t,pred)
            if not d:
                result['easy'].append(j)
            elif d==1 and conf<.6:
                result['hard'].append(j)
            if d<=1 and len(t)>=8:
                result['long'].append(j)
            if d<=1 and not(t.isalpha() or t.isdigit()):
                result['mixed'].append(j)
    print({k:len(v) for k,v in result.items()},flush=True)
    (RUN/'mine.json').write_text(json.dumps(result))


def sample(pools, seed, *, control=False):
    rng = random.Random(seed)
    photos,scene,synth = pools
    ids = json.loads((RUN/'mine.json').read_text())
    clean = json.loads((WORK/'scene-eligible.json').read_text())
    n = 16000 if control else 10200
    chosen = rng.sample(ids['easy'], n-4500)
    chosen += rng.sample(ids['hard'], 2000)
    chosen += rng.sample(sorted(set(ids['long'])-set(chosen)),1500)
    chosen += rng.choices(ids['mixed'],k=1000)
    batch = [photos[i] for i in chosen]
    if not control:
        batch[:3400] = [scene[i] for i in rng.sample(clean,3400)]
    batch += rng.sample(synth[:10000] if control else synth,17000-n)
    assert len(batch)==17000 and all(eligible(t) for p,t in batch)
    rng.shuffle(batch)
    return batch


def replay_batch(data, rendered, seed, extra_basic=0, additional=0, rerender=False):
    """Replace part of a mixed batch with fresh codes; replay basic labels to limit forgetting."""
    batch = sample(data,seed)
    rng = random.Random(seed)
    ids = [i for i,(p,_) in enumerate(batch) if p.parent.name=='labels']
    rng.shuffle(ids)
    for i,item in zip(ids,rng.sample(rendered,5100)):
        batch[i] = item
    if extra_basic:
        natural = [i for i,(p,_) in enumerate(batch) if p.parent.name in ('train','scenes')]
        for i,item in zip(rng.sample(natural,extra_basic),rng.sample(data[2][:10000],extra_basic)):
            batch[i] = item
    if additional:
        for i,item in zip(ids[5100:],rng.sample(data[2][:10000],additional)):
            batch[i] = item
    if rerender:
        replacement = rng.sample(rendered,5100)
        for i in ids[:5100]:
            batch[i] = replacement.pop()
    return batch


def wide_batch(data, rendered, seed):
    """Keep 1,000 samples from the full pool and add code and basic replay quotas."""
    batch = sample(data,seed)
    rng = random.Random(seed)
    ids = [i for i,(p,_) in enumerate(batch) if p.parent.name=='labels']
    rng.shuffle(ids)
    replacement = rng.sample(rendered,4100)+rng.sample(data[2][:10000],1700)
    for i,item in zip(ids,replacement):
        batch[i] = item
    return batch


def average_weights(parents):
    """Offline interpolation of compatible checkpoints from the same initialization."""
    if not parents or min(parents.values())<0 or abs(sum(parents.values())-1)>1e-8:
        raise ValueError('invalid checkpoint weights')
    models = [(torch.load(path,map_location='cpu',weights_only=True),weight)
              for path,weight in parents.items()]
    first = models[0][0]
    return {k:sum(m[k]*w for m,w in models) if v.is_floating_point() else v for k,v in first.items()}


def fit(model, batch, device, rate, width):
    opt = torch.optim.AdamW(model.parameters(),lr=rate,weight_decay=.001)
    ctc = torch.nn.CTCLoss()
    start = time.monotonic()
    total = 0
    for i in range(0,len(batch),64):
        images,targets = [],[]
        for path,t in batch[i:i+64]:
            im = cv2.imread(str(path))
            images.append(pixels(im,width))
            targets.append(torch.tensor([ALPHABET.index(c)+1 for c in t]))
        logits = model(torch.from_numpy(np.stack(images)).to(device)).cpu()
        scores = logits.transpose(0,1).contiguous().log_softmax(2)
        lengths = torch.tensor(list(map(len,targets)))
        loss = ctc(scores,torch.cat(targets),torch.full_like(lengths,len(scores)),lengths)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        total += loss.item()*len(images)
    print('loss',total/len(batch),'seconds',time.monotonic()-start,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['mine', 'prepare', 'final'])
    args = parser.parse_args()
    RUN.mkdir(exist_ok=True)
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    torch.set_num_threads(4)
    data = pools()
    model = Reader().eval().to(device)
    initial = WORK/'domain-focus-3.pt'
    if args.stage == 'mine':
        model.load_state_dict(torch.load(initial, map_location='cpu', weights_only=True))
        mine(model, data[0], device)
        return

    with (RUN/'rendered.jsonl').open() as stream:
        rendered = [(Path(r['path']), r['text']) for r in map(json.loads, stream)]

    def update(name, batch, seed, rate=6e-6, parent=initial, width=128):
        torch.manual_seed(seed)
        model.load_state_dict(torch.load(parent, map_location='cpu', weights_only=True))
        target = RUN/f'{name}.pt'
        if target.exists():
            raise FileExistsError(target)
        target.with_suffix('.json').write_text(json.dumps([(str(p),t) for p,t in batch]))
        fit(model, batch, device, rate, width)
        torch.save(model.state_dict(), target)
        return target

    if args.stage == 'prepare':
        for name in ('average.pt', 'balanced.pt'):
            if (RUN/name).exists():
                raise FileExistsError(RUN/name)
        control = update('control-601-3e-06', sample(data, 601, control=True), 601, 3e-6)
        parents = {}
        for seed in (601, 602, 603):
            for name, quota in [('render', 0), ('retain', 3400)]:
                batch = replay_batch(data, rendered, seed, quota)
                parents[update(f'{name}-{seed}-6e-06', batch, seed)] = 1/6
        mix = update('mix-601-6e-06', replay_batch(data, rendered, 601, 3400, 1200), 601)
        batch = replay_batch(data, rendered, 601, 3400, 1200, rerender=True)
        strong = update('strong-601-6e-06', batch, 601, parent=mix)
        average = RUN/'average.pt'
        torch.save(average_weights(parents), average)
        torch.save(average_weights({average: .6, strong: .25, control: .15}), RUN/'balanced.pt')
    else:
        update('selected', wide_batch(data, rendered, 610), 610, 3e-6, RUN/'balanced.pt', 192)


if __name__=='__main__':
    main()
