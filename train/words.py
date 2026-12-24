"""Prepare compact, deterministic image caches for local training."""

import json
import cv2
import numpy as np

from labels import ROOT, rows
from backbone import WORK, ALPHABET

HEIGHT, WIDTH = 48, 160


def resize(image):
    h, w = image.shape[:2]
    width = max(12, min(WIDTH, round(w * HEIGHT / h)))
    canvas = np.full((HEIGHT, WIDTH, 3), 128, dtype=np.uint8)
    canvas[:, :width] = cv2.resize(image, (width, HEIGHT), interpolation=cv2.INTER_LINEAR)
    return canvas


def prepare(items, name):
    images = np.lib.format.open_memmap(WORK/f'{name}.npy', 'w+', dtype=np.uint8,
                                      shape=(len(items), HEIGHT, WIDTH, 3))
    texts = []
    for i, (path, text) in enumerate(items):
        if not all(c in ALPHABET for c in text):
            raise ValueError(text)
        images[i] = resize(cv2.imread(str(path)))
        texts.append(text)
    images.flush()
    (WORK/f'{name}.json').write_text(json.dumps(texts))
    print(name, len(texts), flush=True)


def prepare_textocr():
    scenes = list(rows('train', ('scenes',)))
    dev = {r['id'] for r in [r for r in scenes if r['id'].startswith('scene-train4-')][:1500]}
    prepare([(ROOT/r['path'],r['text']) for r in scenes if r['id'] not in dev], 'scene')
    prepare([(ROOT/r['path'],r['text']) for r in rows('train', ('samples','extra'))], 'synthetic')


def prepare_hiertext():
    with (WORK/'train.jsonl').open() as stream:
        items = [r for r in map(json.loads, stream) if r['split'] == 'train']
    prepare([(WORK/'train'/(r['id']+'.png'), r['text']) for r in items], 'train')


if __name__ == '__main__':
    prepare_textocr()
    prepare_hiertext()
