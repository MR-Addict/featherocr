"""Calibrate on held-out rows, then compare pre/post rejection metrics."""

import argparse
import hashlib
import json
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageStat

from evaluate import calibrate, selective

DATA = Path('out/data')
MODELS = Path('out/models')


def read(row):
    path = DATA / row['path']
    with Image.open(path) as im:
        # Quality proxies are measured on source pixels, before resizing.
        contrast = ImageStat.Stat(im.convert('L')).stddev[0]
        quality = 'low contrast' if contrast < 40 else 'normal contrast'
        size = 'height < 48' if im.height < 48 else 'height >= 48'
    p = subprocess.run(['out/build/featherocr', path, '--json'], capture_output=True, text=True)
    if p.returncode not in (0, 4):
        raise RuntimeError(f'{path}: {p.stderr}')
    result = json.loads(p.stdout)
    return dict(row, prediction=result['text'], score=result['score'], quality=quality,
                size=size, status=result['status'])


def collect(split):
    rows = []
    for file in ('samples', 'extra', 'scenes'):
        with (DATA / f'{file}.jsonl').open() as f:
            rows.extend(r for r in map(json.loads, f) if r['split'] == split)
    with ThreadPoolExecutor(max_workers=5) as pool:
        return list(pool.map(read, rows))


def summarize(records, threshold):
    groups = defaultdict(list)
    for r in records:
        source = r['source']
        groups['all'].append(r)
        groups[source].append(r)
        if source != 'textocr':
            groups['synthetic'].append(r)
        if source in ('ibmplexmono', 'inconsolata'):
            groups['seen'].append(r)
        for label in [r['quality'], r['size']]:
            groups[f'{source}/{label}'].append(r)
    report = {}
    for name, rows in groups.items():
        refs = {r['id']: r['text'] for r in rows}
        if len(refs) != len(rows):
            raise ValueError('duplicate sample IDs')
        raw = {r['id']: r['prediction'] for r in rows}
        filtered = {r['id']: r['prediction'] if r['score'] >= threshold else '' for r in rows}
        report[name] = {'raw': selective(refs, raw), 'filtered': selective(refs, filtered)}
    return report


def acceptance(report):
    measures = {
        'seen': (report['seen']['raw']['exact_match'], .99),
        'unseen': (report['spacemono']['raw']['exact_match'], .90),
        'real': (report['textocr']['raw']['exact_match'], .50),
        'coverage': (report['textocr']['filtered']['coverage'], .40),
        'accepted accuracy': (report['textocr']['filtered']['accepted_accuracy'] or 0, .90),
    }
    for name, (actual, target) in measures.items():
        print(f'{name}: {actual:.3%} (target {target:.0%})', 'PASS' if actual >= target else 'FAIL')
    return all(actual >= target for actual, target in measures.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['calibrate', 'test', 'confirm'])
    stage = parser.parse_args().stage
    config = MODELS / 'calibration.json'
    model = hashlib.sha256((MODELS / 'labels.ncnn.bin').read_bytes()).hexdigest()
    if stage == 'calibrate':
        records = collect('cal')
        if any(r['status'] == 'low_confidence' for r in records):
            raise ValueError('use the unfiltered build for calibration')
        real = [r for r in records if r['source'] == 'textocr']
        ranked = sorted(real, key=lambda r: -r['score'])
        top = ranked[:round(len(real)*0.4)]
        print('Real calibration accuracy at 40% coverage:',
              sum(r['text'] == r['prediction'] for r in top) / len(top))
        # Leave margin for distribution shift instead of maximizing recall near 90%.
        threshold = calibrate(real, target=0.94)
        config.write_text(json.dumps(dict(model=model, threshold=threshold)))
        (MODELS / 'threshold.h').write_text(f'constexpr double threshold = {threshold};\n')
    else:
        frozen = json.loads(config.read_text())
        if frozen['model'] != model:
            raise ValueError('weight digest changed')
        threshold = frozen['threshold']
        records = collect('test')
        if stage == 'confirm':
            expected = json.loads(Path('out/test.json').read_text())
            outputs = json.loads(Path('out/expected.json').read_text())
            for row in records:
                if outputs[row['id']] != [row['prediction'], row['status']]:
                    raise ValueError(f"CLI mismatch: {row['id']}")
            actual = summarize(records, 0)
            for group in expected:
                if actual[group]['raw'] != expected[group]['filtered']:
                    raise ValueError(f'CLI mismatch: {group}')
            print('Embedded rejection matches frozen report:', len(records), 'samples')
            if not acceptance(expected):
                raise SystemExit('accuracy targets not met')
            return
        if any(r['status'] == 'low_confidence' for r in records):
            raise ValueError('use the unfiltered build for paired evaluation')
        expected = {}
        for r in records:
            if r['prediction'] and r['score'] < threshold:
                expected[r['id']] = ['', 'low_confidence']
            else:
                expected[r['id']] = [r['prediction'], r['status']]
        Path('out/expected.json').write_text(json.dumps(expected))
    report = summarize(records, threshold)
    Path(f'out/{stage}.json').write_text(json.dumps(report, indent=2))
    print('threshold', threshold, 'weight SHA256', model)
    for key in ['all', 'synthetic', 'seen', 'spacemono', 'textocr', 'textocr/low contrast',
                'textocr/normal contrast', 'textocr/height < 48', 'textocr/height >= 48']:
        if key in report:
            print(key, report[key])


if __name__ == '__main__':
    main()
