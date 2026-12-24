"""Audit a local single-line OCR dataset before training."""

import argparse
import hashlib
import json
import string
from collections import Counter
from pathlib import Path

from PIL import Image


def check(manifest):
    root = manifest.resolve().parent
    ids, groups, images = set(), {}, {}
    splits, sources, characters = Counter(), Counter(), Counter()
    digest = hashlib.sha256()
    with manifest.open('rb') as stream:
        for number, line in enumerate(stream, 1):
            digest.update(line)
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError('expected an object')
                for key in ('id', 'source', 'path', 'group', 'text', 'split'):
                    if not isinstance(row.get(key), str) or not row[key].strip():
                        raise ValueError(f'invalid {key}')
                uid, text, split = row['id'], row['text'], row['split']
                if uid in ids:
                    raise ValueError(f'duplicate id: {uid}')
                if not text.isascii() or not text.isalnum():
                    raise ValueError('expected ASCII letters and digits')
                if split not in ('train', 'val', 'cal', 'test'):
                    raise ValueError('invalid split')
                group = (row['source'], row['group'])
                if groups.setdefault(group, split) != split:
                    raise ValueError(f'group crosses splits: {group}')

                path = Path(row['path'])
                image = (root / path).resolve()
                if path.is_absolute() or not image.is_relative_to(root):
                    raise ValueError('image path must stay inside dataset')
                with Image.open(image, formats=('PNG', 'JPEG')) as im:
                    im.load()
                    pixels = im.convert('RGBA')
                    key = (im.size, hashlib.sha256(pixels.tobytes()).digest())
                if key in images:
                    raise ValueError(f'duplicate image of {images[key]}')
                images[key] = uid
                ids.add(uid)
                splits[split] += 1
                sources[row['source']] += 1
                characters.update(text)
            except (ValueError, OSError, Image.DecompressionBombError) as error:
                raise ValueError(f'{manifest}:{number}: {error}') from error
    if not ids:
        raise ValueError('empty manifest')
    alphabet = string.digits + string.ascii_letters
    return {'manifest_sha256': digest.hexdigest(), 'samples': len(ids),
            'splits': splits, 'sources': sources, 'characters': characters,
            'missing': ''.join(c for c in alphabet if c not in characters)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(check(args.manifest), sort_keys=True, indent=2))
    except (ValueError, OSError) as error:
        parser.error(str(error))
