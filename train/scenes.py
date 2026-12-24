"""Local TextOCR word crops. Never use the test shard for fitting or calibration."""

import hashlib
import io
import json
import subprocess
from collections import Counter

import pyarrow.parquet as pq
from PIL import Image
from labels import ROOT

URL = ('https://huggingface.co/datasets/MiXaiLL76/TextOCR_OCR/resolve/'
       '26a2f865d6d131fd296ee9984d3d29cfdf887d54/data/')
SHARDS = {
    'test': ('test-00000-of-00001', '2937113192190fd0ad3ea51cec93c8d116970369a20d003cd530eaa2531940d2'),
    'cal': ('train-00000-of-00005', '7479290d2f30a595000c28c9decbf598b8fe01a21870b22ccc622bc87d577815'),
    'train': ('train-00001-of-00005', 'de1b1f7ce8e735ec61f0813cdb6b743e1f9983a237020a39c9b43f4a9d4cb42a'),
    'train2': ('train-00002-of-00005', '8734bda237ea0541758a84d6f9fa14214a49653579ce568c14ee57a5750b68e5'),
    'train3': ('train-00003-of-00005', 'b9297a8cc6fa0c1972ff513a88236e10d2f2160b143e8c5a956e604111ead26c'),
    'train4': ('train-00004-of-00005', 'f0d91c71a6adc2a75dbda6af370b1e13ec6ffa642e3e1375f536824c3c0133e4'),
}


def prepare():
    (ROOT / 'scenes').mkdir(parents=True, exist_ok=True)
    seen = set()
    with (ROOT / 'scenes.jsonl').open('w') as manifest:
        for split, (name, digest) in SHARDS.items():
            path = ROOT / f'textocr-{"val" if split == "cal" else split}.parquet'
            if not path.exists():
                subprocess.run(['curl', '-fsSL', URL + name + '.parquet', '-o', path], check=True)
            with path.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
                    raise ValueError(path)
            counts = Counter()
            for batch in pq.ParquetFile(path).iter_batches(128):
                for item in batch.to_pylist():
                    counts['total'] += 1
                    text = item['text']
                    if not (text.isascii() and text.isalnum() and 2 <= len(text) <= 12):
                        counts['outside_scope'] += 1
                        continue
                    with Image.open(io.BytesIO(item['image']['bytes'])) as im:
                        if im.width * im.height > 262144 or max(im.size) > 2048:
                            counts['oversize'] += 1
                            continue
                        gray = im.convert('L')
                        gray.info.clear()  # Discard inherited ICC/EXIF, keep just the grayscale pixels.
                    key = (gray.size, hashlib.sha256(gray.tobytes()).digest())
                    if key in seen:
                        counts['duplicate'] += 1
                        continue
                    seen.add(key)
                    uid = f'scene-{split}-{counts["total"]}'
                    rel = f'scenes/{uid}.png'
                    gray.save(ROOT / rel, compress_level=1)
                    subset = 'train' if split.startswith('train') else split
                    print(json.dumps(dict(id=uid, source='textocr', path=rel, text=text,
                                          split=subset, group=uid)), file=manifest)
                    counts['kept'] += 1
            print(split, counts, flush=True)


if __name__ == '__main__':
    prepare()
