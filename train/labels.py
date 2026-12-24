"""Reproducible synthetic inventory labels. Source fonts: Google Fonts, SIL OFL 1.1."""

import hashlib
import json
import random
import string
import subprocess
from fonts import FAMILIES
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ALPHABET = string.digits + string.ascii_letters
ROOT = Path('out/data')
FONTS = {
    'ibmplexmono/IBMPlexMono-Regular.ttf': '6a3412f058c7d8dfd9170c41e85ade48e5156ecb89356110ca57a0a27734af46',
    'ibmplexmono/IBMPlexMono-Medium.ttf': 'a9b4c49bb299e05b5f6c481e7fb5e78943d2793249a0c8874ab574a2d1ea6755',
    'ibmplexmono/IBMPlexMono-Bold.ttf': 'ac27abd6450a64dd94467580a02fe6235156d5b92f2926ebbc8e7489df64e0be',
    'ibmplexmono/IBMPlexMono-SemiBold.ttf': 'd3c38e55c78f5b0f28009fddba4834ec503278936a5986032424c9bd2d23aa46',
    'inconsolata/static/Inconsolata-Regular.ttf': '0f11ac40d1618e1aa1adb7322a14980a0b0c943421124022073f83236d15f0d5',
    'spacemono/SpaceMono-Regular.ttf': '95837e182baeeada83368f7748db28357f0a1b75c6b84ff7065b5edf933c8e18',
}


def rows(split, manifests=('samples', 'extra', 'scenes')):
    for name in manifests:
        with (ROOT / f'{name}.jsonl').open() as file:
            for row in map(json.loads, file):
                if row['split'] == split:
                    yield row


def generate():
    (ROOT / 'labels').mkdir(parents=True, exist_ok=True)
    fonts = []
    for name, digest in FONTS.items():
        path = ROOT / name.replace('/', '_')
        if not path.exists():
            subprocess.run(['curl', '-fsSL', 'https://raw.githubusercontent.com/google/fonts/main/ofl/' + name,
                            '-o', path], check=True)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'font checksum mismatch: {path}')
        fonts.append(ImageFont.truetype(path, 20))

    rng = random.Random(42)
    seen = set()
    with (ROOT / 'samples.jsonl').open('w') as stream:
        for split, count in [('train', 10000), ('val', 500), ('test', 500)]:
            for i in range(count):
                index = 5 if split == 'test' and i >= 250 else rng.randrange(5)
                while True:
                    text = ''.join(rng.choices(ALPHABET, k=rng.randint(4, 9)))
                    if text not in seen:
                        break
                seen.add(text)
                font = fonts[index]
                picture = Image.new('L', (int(font.getlength(text)) + 8, 24), 255)
                ImageDraw.Draw(picture).text((rng.randint(2, 5), 19), text, font=font, fill=0, anchor='ls')
                uid = f'{split}-{i:05}'
                path = f'labels/{uid}.png'
                picture.save(ROOT / path)
                row = dict(id=uid, path=path, source=list(FONTS)[index].split('/')[0],
                           group=text, text=text, split=split)
                print(json.dumps(row), file=stream)


def supplement():
    rng = random.Random(92)
    seen = {json.loads(line)['text'] for line in (ROOT / 'samples.jsonl').read_text().splitlines()}
    files = [p for name in FAMILIES for p in sorted((ROOT / 'fonts' / name.lower()).glob('*.ttf'))]
    if len(files) != 20:
        raise ValueError('run train/fonts.py first')
    fonts = [ImageFont.truetype(path, size) for path in files for size in (18, 20, 22)]
    with (ROOT / 'extra.jsonl').open('w') as stream:
        for i in range(24000):
            while True:
                chars = rng.choice([ALPHABET, ALPHABET, string.ascii_uppercase, string.ascii_lowercase, string.digits])
                text = ''.join(rng.choices(chars, k=rng.randint(3, 9)))
                if text not in seen:
                    break
            seen.add(text)
            index = rng.randrange(len(fonts))
            font = fonts[index]
            low, high = rng.randint(0, 65), rng.randint(190, 255)
            picture = Image.new('L', (int(font.getlength(text)) + 8, 24), high)
            ImageDraw.Draw(picture).text((rng.randint(2, 5), rng.randint(18, 19)), text,
                                         font=font, fill=low, anchor='ls')
            uid = f'extra-{i}'
            path = f'labels/{uid}.png'
            picture.save(ROOT / path)
            print(json.dumps(dict(id=uid, path=path, text=text, source=files[index//3].parent.name,
                                  group=text, split='train' if i < 22000 else 'cal')), file=stream)


if __name__ == '__main__':
    generate()
    supplement()
