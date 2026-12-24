"""Frozen photo-level assessment. Separately report oriented and axis-aligned crops."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import subprocess

if __package__:
    from .evaluate import selective
else:
    from evaluate import selective

ROOT = Path('out/v05')
WORKSPACE = Path('out/dist/0.5.0')
MODELS = Path('out/models')
CLI = Path('out/build/featherocr')
RAW = ROOT/'raw'


def checksum(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def run(binary, image):
    proc = subprocess.run([binary, image, '--json'], capture_output=True, timeout=10)
    if proc.returncode not in (0, 4):
        raise RuntimeError(f'{image}: {proc.stderr!r}')
    return json.loads(proc.stdout)


def manifest(split):
    folder = 'validation' if split == 'blind' else 'train'
    with (ROOT/f'{folder}.jsonl').open() as stream:
        records = [r for r in map(json.loads, stream) if r['split'] == split]
    if not records or len(records) != len({r['id'] for r in records}):
        raise ValueError('empty or non-unique evaluation manifest')
    if split == 'blind' and len(records) != len({r['group'] for r in records}):
        raise ValueError('expected one sample per photograph')
    return records


def choose(rows):
    # Minimize distance to the desired operating point, with a buffer on both metrics.
    if not rows or any(r['split'] != 'cal' for r in rows):
        raise ValueError('calibration rows only')
    ordered = sorted(rows, key=lambda r: -r['score'])
    candidates = []
    correct = 0
    for i, row in enumerate(ordered, 1):
        correct += row['prediction'] == row['text']
        if i < len(rows) and ordered[i]['score'] == row['score']:
            continue
        if row['score'] > 0 and i >= 100:
            margin = min((i/len(rows)-.65)/.03, (correct/i-.95)/.015)
            candidates.append((margin, row['score']))
    if not candidates:
        raise ValueError('insufficient calibration samples')
    return max(candidates)[1]


def calibrate():
    from shutil import copy2
    rows = manifest('cal')
    paths = [ROOT/'train'/(r['id']+'.png') for r in rows]
    with ThreadPoolExecutor(4) as pool:
        for row, prediction in zip(rows, pool.map(lambda path: run(CLI, path), paths), strict=True):
            if prediction['status'] == 'low_confidence':
                raise ValueError('need raw binary for calibration')
            row.update(prediction=prediction['text'], score=prediction['score'])
    threshold = choose(rows)
    refs = {r['id']: r['text'] for r in rows}
    raw = {r['id']: r['prediction'] for r in rows}
    kept = {r['id']: r['prediction'] if r['score'] >= threshold else '' for r in rows}
    report = dict(model=checksum(MODELS/'labels.ncnn.bin'), threshold=threshold,
                  raw=selective(refs, raw), release=selective(refs, kept))
    copy2(CLI, RAW)
    (ROOT/'calibration-rows.json').write_text(json.dumps(rows))
    (MODELS/'calibration.json').write_text(json.dumps(report, indent=2))
    (MODELS/'threshold.h').write_text(f'constexpr double threshold = {threshold};\n')
    print(report)


def freeze():
    report = json.loads((MODELS/'calibration.json').read_text())
    if report['model'] != checksum(MODELS/'labels.ncnn.bin'):
        raise ValueError('model changed since calibration')
    for executable, name in [(CLI,'macos-arm64'), (Path('out/arm64/featherocr'),'linux-arm64-musl')]:
        if checksum(executable) != checksum(WORKSPACE / f'featherocr-{name}'):
            raise ValueError(f'out-of-date package: {name}')
    paths = [CLI, RAW, Path('out/arm64/featherocr'), MODELS/'calibration.json', MODELS/'labels.ncnn.bin',
             MODELS/'labels.ncnn.param', MODELS/'threshold.h', ROOT/'validation.jsonl',
             ROOT/'train.jsonl', Path('src/reader.cpp'), Path('src/ctc.h'), Path('src/packed.h'),
             Path('train/hiertext.py'), Path('tools/benchmark.py'), Path('tools/evaluate.py'),
             WORKSPACE / 'featherocr-macos-arm64', WORKSPACE / 'featherocr-linux-arm64-musl']
    if (ROOT/'protocol.md').exists():
        paths.append(ROOT/'protocol.md')
    images = [ROOT/'validation'/(r['id']+suffix) for r in manifest('blind') for suffix in ('.png','-raw.png')]
    with (ROOT/'freeze.json').open('x') as stream:
        json.dump({str(p):checksum(p) for p in paths+images}, stream, indent=2)
    print('Frozen:', len(images)//2, 'photos; SHA-256:', checksum(ROOT/'freeze.json'))


def verify_freeze():
    for name, expected in json.loads((ROOT/'freeze.json').read_text()).items():
        if checksum(Path(name)) != expected:
            raise ValueError(f'changed since freeze: {name}')


def wilson(k, n):
    if not n:
        return None
    z = 1.96
    p = k/n
    d = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n))
    c = p + z*z/(2*n)
    return [(c-d)/(1+z*z/n), (c+d)/(1+z*z/n)]


def blind():
    verify_freeze()
    threshold = json.loads((MODELS/'calibration.json').read_text())['threshold']
    rows = manifest('blind')

    def predict(row):
        answer = {'id': row['id']}
        for name, suffix in [('oriented','.png'), ('axis','-raw.png')]:
            image = ROOT/'validation'/(row['id']+suffix)
            raw, release = run(RAW, image), run(CLI, image)
            expected = raw['text'] if raw['score'] >= threshold else ''
            if release['text'] != expected or raw['score'] != release['score']:
                raise ValueError(f'inconsistent pair: {image}')
            answer[name] = dict(raw=raw['text'], release=release['text'], score=raw['score'])
        return answer

    with (ROOT/'predictions.jsonl').open('x') as stream, ThreadPoolExecutor(4) as pool:
        for answer in pool.map(predict, rows):
            print(json.dumps(answer), file=stream)
    verify_freeze()
    refs = {r['id']:r['text'] for r in rows}
    predictions = [json.loads(line) for line in (ROOT/'predictions.jsonl').read_text().splitlines()]
    report = {}
    for name in ('oriented', 'axis'):
        report[name] = {}
        for stage in ('raw', 'release'):
            outputs = {r['id']:r[name][stage] for r in predictions}
            result = selective(refs, outputs)
            correct = sum(t == outputs[k] for k,t in refs.items())
            result.update(correct=correct, exact_ci=wilson(correct,len(rows)),
                          coverage_ci=wilson(result['accepted'],len(rows)),
                          accepted_ci=wilson(correct,result['accepted']))
            report[name][stage] = result
    (ROOT/'blind.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    commands = {'calibrate':calibrate, 'freeze':freeze, 'blind':blind}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=commands)
    commands[parser.parse_args().command]()
