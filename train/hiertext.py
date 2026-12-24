"""Build photo-disjoint OCR subsets from HierText (Long et al., CC BY-SA 4.0)."""

import argparse
import gzip
import hashlib
import io
import json
import subprocess
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path('out/v05')
ARCHIVES = {'test': '3ad9bbaad4e03df33898700febac701fe7aa6bcc88fc14634dfb6e9b007a97df',
            'train': '14a5f510a33ea41b80a76a70706954823343b7807a0e31e7b341a1f6fd6f5b1d',
            'validation': '1903446ab63a9be482b7f279cc54198904987efe2b30d3004225d48d1b84c4bf'}
ANNOTATIONS = {'test': '8a8f6cb6dd706b457b822634e9f19b7f51cc9813729d57401a3bb6ea45abd438',
               'train': 'bf7a271c7a016e66ad87556078f0371f8fb12beaa2e2e60fc33458ad57c3e4fd',
               'validation': 'ce7085d8bf24c2f13df852715c34494e6748cafcabb4bfc7a6e2bb320f58d23a'}


def fetch(split):
    ROOT.mkdir(parents=True, exist_ok=True)
    base = 'https://raw.githubusercontent.com/google-research-datasets/hiertext/70b6620b2b112597d8219e11eee9773a1403827c/gt/'
    for url, name, expected in [(base, split+'.jsonl.gz', ANNOTATIONS[split]),
                                ('https://open-images-dataset.s3.amazonaws.com/ocr/', split+'.tgz', ARCHIVES[split])]:
        path = ROOT/name
        if not path.exists():
            part = ROOT/(name+'.part')
            subprocess.run(['curl','-fsSL','--retry','3','-C','-',url+name,'-o',part], check=True)
            part.replace(path)
        with path.open('rb') as stream:
            if hashlib.file_digest(stream,'sha256').hexdigest() != expected:
                raise ValueError(f'checksum mismatch: {path}')


def fingerprint(im):
    grey = im.convert('L')
    small = np.asarray(grey.resize((9, 8), Image.Resampling.LANCZOS))
    return hashlib.sha256(grey.tobytes()).hexdigest(), int.from_bytes(
        np.packbits(small[:, 1:] > small[:, :-1]).tobytes(), 'big')


class Index:
    def __init__(self):
        self.exact = set()
        self.buckets = defaultdict(set)

    def matches(self, key):
        digest, dh = key
        return digest in self.exact or any((v ^ dh).bit_count() <= 3 for i in (0,16,32,48)
                                           for v in self.buckets.get((i, (dh >> i) & 65535), ()))

    def insert(self, key, history=False):
        digest, dh = key
        buckets = [self.buckets[i, (dh >> i) & 65535] for i in (0, 16, 32, 48)]
        if not history and self.matches(key):
            return False
        self.exact.add(digest)
        for b in buckets:
            b.add(dh)
        return True


def rectify(rgb, points):
    center, (w, h), angle = cv2.minAreaRect(np.array(points, np.float32))
    # The first edge of a word quadrilateral specifies the reading direction.
    # Use geometry alone, including for sideways and upside-down photographs.
    dx, dy = np.subtract(points[1], points[0])
    direction = np.degrees(np.arctan2(dy, dx))
    turns = round((direction-angle)/90)
    angle += 90*turns
    if turns % 2:
        w, h = h, w
    w, h = max(1, round(w)), max(1, round(h))
    matrix = cv2.getRotationMatrix2D(center, angle, 1)
    matrix[:, 2] += np.array([w/2, h/2]) - center
    return Image.fromarray(cv2.warpAffine(rgb, matrix, (w, h), flags=cv2.INTER_CUBIC,
                                         borderMode=cv2.BORDER_REPLICATE))


def select(photo):
    words = (w for p in photo['paragraphs'] for line in p['lines'] for w in line['words'])
    candidates = []
    for i, word in enumerate(words):
        text = word['text']
        if not word['legible'] or word['handwritten'] or word['vertical']:
            continue
        if not text or not (text.isascii() and text.isalnum() and 2 <= len(text) <= 12):
            continue
        xs, ys = zip(*word['vertices'])
        box = (max(0, min(xs)), max(0, min(ys)), min(photo['image_width'], max(xs)),
               min(photo['image_height'], max(ys)))
        w, h = box[2]-box[0], box[3]-box[1]
        if min(w, h) < 1 or max(w, h) > 2048 or w*h > 262144:
            continue
        rank = hashlib.sha256(f"{photo['image_id']}:{i}".encode()).digest()
        candidates.append((rank, i, box, word))
    return sorted(candidates)


def prior_index():
    # Reconstruct the previous photo sample without depending on private output files.
    fetch('test')
    with gzip.open(ROOT/'test.jsonl.gz') as stream:
        photos = {p['image_id']: p for p in json.load(stream)['annotations']}
    index = Index()
    for manifest in ('samples','extra','scenes'):
        with Path(f'out/data/{manifest}.jsonl').open() as stream:
            for row in map(json.loads,stream):
                with Image.open(Path('out/data')/row['path']) as im:
                    index.insert(fingerprint(im), history=True)
    prior = []
    with tarfile.open(ROOT/'test.tgz', 'r|gz') as tar:
        for entry in tar:
            uid = Path(entry.name).stem
            if not entry.isfile() or uid not in photos:
                continue
            items = select(photos.pop(uid))
            if items:
                with Image.open(io.BytesIO(tar.extractfile(entry).read())) as im:
                    key = fingerprint(im.crop(items[0][2]))
                if index.insert(key):
                    prior.append((uid,key))
    (ROOT/'prior.json').write_text(json.dumps(sorted(prior)))


def build(split):
    blind = split == 'validation'
    fetch(split)
    archive = ROOT / f'{split}.tgz'
    annotation = ROOT / f'{split}.jsonl.gz'
    with gzip.open(annotation) as stream:
        photos = {p['image_id']: p for p in json.load(stream)['annotations']}
    old = Index()
    for manifest in ('samples', 'extra', 'scenes'):
        with Path(f'out/data/{manifest}.jsonl').open() as stream:
            for row in map(json.loads, stream):
                with Image.open(Path('out/data')/row['path']) as im:
                    old.insert(fingerprint(im), history=True)
    groups = set()
    # The historical test sample is development data in this version.
    history = ROOT/'prior.json'
    if not history.exists():
        prior_index()
    if hashlib.sha256(history.read_bytes()).hexdigest() != '93e584e894e50a82a5fc6cdfd5d04e046aa5128eba1dd9e6d20a2b97dce7130a':
        raise ValueError('unexpected v0.4 photo index')
    for uid, key in json.loads(history.read_text()):
        groups.add(uid)
        old.insert(key, history=True)
    if blind:
        for row in map(json.loads, (ROOT / 'train.jsonl').open()):
            groups.add(row['group'])
            old.insert(row['key'], history=True)
            old.insert(row['raw_key'], history=True)
    result = ROOT / split
    result.mkdir(exist_ok=True)
    stats = Counter()
    with tarfile.open(archive, 'r|gz') as tar, (ROOT / f'{split}.jsonl').open('w') as out:
        for entry in tar:
            uid = Path(entry.name).stem
            if not entry.isfile() or uid not in photos:
                continue
            photo = photos.pop(uid)
            stats['photos'] += 1
            if uid in groups:
                stats['prior_photo'] += 1
                continue
            subset = 'blind' if blind else ('cal' if int(uid, 16) % 10 == 0 else
                                             'dev' if int(uid, 16) % 10 == 1 else 'train')
            items = select(photo)[:1 if blind else 10]
            if not items:
                stats['ineligible'] += 1
                continue
            with Image.open(io.BytesIO(tar.extractfile(entry).read())) as im:
                image = im.convert('RGB')
            rgb = np.asarray(image)
            for _, i, box, word in items:
                raw = image.crop(box)
                crop = rectify(rgb, word['vertices'])
                key, raw_key = fingerprint(crop), fingerprint(raw)
                if old.matches(raw_key) or not old.insert(key):
                    stats['duplicate'] += 1
                    continue
                old.insert(raw_key, history=True)
                name = f'{uid}-{i}'
                crop.save(result / f'{name}.png', compress_level=1)
                if subset != 'train':
                    raw.save(result / f'{name}-raw.png', compress_level=1)
                print(json.dumps(dict(id=name, group=uid, split=subset, text=word['text'],
                                      key=key, raw_key=raw_key, box=box)), file=out)
                stats[subset] += 1
    if photos:
        raise ValueError(f'{len(photos)} missing photos')
    print(stats)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=('train','validation'))
    build(parser.parse_args().split)
