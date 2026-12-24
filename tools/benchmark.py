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
BASE = Path('out/dist/0.4.0/featherocr-macos-arm64')
BASE_RAW = Path('out/v04/raw/cli')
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


def audit_groups():
    """Check photograph isolation and record the number of groups per split."""
    groups = {}
    history = set()
    for split in ('train', 'dev', 'cal', 'blind'):
        records = manifest(split)
        photos = {r['group'] for r in records}
        if all('key' in r and 'raw_key' in r for r in records):
            fingerprints = {r[key][0] for r in records for key in ('key', 'raw_key')}
            if fingerprints & history:
                raise ValueError(f'duplicate image across splits: {split}')
            history.update(fingerprints)
        for name, prior in groups.items():
            if prior & photos:
                raise ValueError(f'photo overlap: {name} and {split}')
        groups[split] = photos
    return {name:len(ids) for name,ids in groups.items()}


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
            margin = min((i/len(rows)-.70)/.03, (correct/i-.96)/.015)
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
    copy2(CLI, RAW)
    report = dict(model=checksum(MODELS/'labels.ncnn.bin'), raw_binary=checksum(RAW), threshold=threshold,
                  raw=selective(refs, raw), release=selective(refs, kept))
    (ROOT/'calibration-rows.json').write_text(json.dumps(rows))
    (MODELS/'calibration.json').write_text(json.dumps(report, indent=2))
    (MODELS/'threshold.h').write_text(f'constexpr double threshold = {threshold};\n')
    print(report)


def freeze():
    print('disjoint photos:', audit_groups())
    report = json.loads((MODELS/'calibration.json').read_text())
    if report['model'] != checksum(MODELS/'labels.ncnn.bin'):
        raise ValueError('model changed since calibration')
    if report['raw_binary'] != checksum(RAW):
        raise ValueError('raw CLI changed since calibration')
    for executable, name in [(CLI,'macos-arm64'), (Path('out/arm64/featherocr'),'linux-arm64-musl')]:
        if checksum(executable) != checksum(WORKSPACE / f'featherocr-{name}'):
            raise ValueError(f'out-of-date package: {name}')
    for binary in (CLI, RAW, Path('out/arm64/featherocr')):
        blob = binary.read_bytes()
        for suffix in ('bin', 'param'):
            if blob.count((MODELS/f'labels.ncnn.{suffix}').read_bytes()) != 1:
                raise ValueError(f'frozen model not found exactly once: {binary}')
    if checksum(CLI) == checksum(RAW):
        raise ValueError('rebuild after calibration')
    paths = [CLI, RAW, Path('out/arm64/featherocr'), MODELS/'calibration.json', MODELS/'labels.ncnn.bin',
             MODELS/'labels.ncnn.param', MODELS/'threshold.h', ROOT/'validation.jsonl',
             ROOT/'train.jsonl', Path('src/reader.cpp'), Path('src/ctc.h'), Path('src/packed.h'),
             Path('train/hiertext.py'), Path('tools/benchmark.py'), Path('tools/evaluate.py'),
             WORKSPACE / 'featherocr-macos-arm64', WORKSPACE / 'featherocr-linux-arm64-musl']
    paths.extend([Path('train/export.py'), Path('train/train.py'), Path('src/main.cpp'),
                  Path('tools/device.py'), Path('tools/timer.c'), MODELS/'checkpoint.txt',
                  ROOT/((MODELS/'checkpoint.txt').read_text().strip()+'.pt'),
                  ROOT/'openwrt.json', ROOT/'be3600.json', ROOT/'calibration-rows.json'])
    for host in ('be3600','openwrt'):
        stats = json.loads((ROOT/f'{host}.json').read_text())
        if stats['sha256'] != checksum(Path('out/arm64/featherocr')):
            raise ValueError(f'stale device run: {host}')
    if (ROOT/'protocol.md').exists():
        paths.append(ROOT/'protocol.md')
    if BASE.exists() and BASE_RAW.exists():
        paths.extend([BASE, BASE_RAW])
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


def subgroup(refs, predictions, predicate):
    subset = {k:t for k,t in refs.items() if predicate(t)}
    return {stage: selective(subset, {r['id']:r['oriented'][stage]
                    for r in predictions if r['id'] in subset})
            for stage in ('raw','release')} if subset else None


def passed(raw, release):
    return (raw['exact_match'] >= .80 and raw['cer'] <= .10 and
            release['coverage'] >= .70 and (release['accepted_accuracy'] or 0) >= .96)


def blind():
    verify_freeze()
    threshold = json.loads((MODELS/'calibration.json').read_text())['threshold']
    rows = manifest('blind')
    compare = str(BASE) in json.loads((ROOT/'freeze.json').read_text())

    def predict(row):
        answer = {'id': row['id']}
        for name, suffix in [('oriented','.png'), ('axis','-raw.png')]:
            image = ROOT/'validation'/(row['id']+suffix)
            raw, release = run(RAW, image), run(CLI, image)
            expected = raw['text'] if raw['score'] >= threshold else ''
            if release['text'] != expected or raw['score'] != release['score']:
                raise ValueError(f'inconsistent pair: {image}')
            answer[name] = dict(raw=raw['text'], release=release['text'], score=raw['score'])
            if compare:
                answer['v04_'+name] = dict(raw=run(BASE_RAW,image)['text'],release=run(BASE,image)['text'])
        return answer

    with (ROOT/'predictions.jsonl').open('x') as stream, ThreadPoolExecutor(4) as pool:
        for answer in pool.map(predict, rows):
            print(json.dumps(answer), file=stream)
    verify_freeze()
    refs = {r['id']:r['text'] for r in rows}
    predictions = [json.loads(line) for line in (ROOT/'predictions.jsonl').read_text().splitlines()]
    report = {}
    for name in (['oriented', 'axis', 'v04_oriented', 'v04_axis'] if compare else ['oriented','axis']):
        report[name] = {}
        for stage in ('raw', 'release'):
            outputs = {r['id']:r[name][stage] for r in predictions}
            result = selective(refs, outputs)
            correct = sum(t == outputs[k] for k,t in refs.items())
            result.update(correct=correct, exact_ci=wilson(correct,len(rows)),
                          coverage_ci=wilson(result['accepted'],len(rows)),
                          accepted_ci=wilson(correct,result['accepted']))
            report[name][stage] = result
    report['long'] = subgroup(refs, predictions, lambda t: len(t) >= 8)
    report['mixed'] = subgroup(refs, predictions, lambda t: not t.isdigit() and not t.isalpha())
    raw, release = report['oriented']['raw'], report['oriented']['release']
    report['passed'] = passed(raw,release)
    (ROOT/'blind.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    commands = {'calibrate':calibrate, 'freeze':freeze, 'blind':blind}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=commands)
    commands[parser.parse_args().command]()
