"""Score offline OCR predictions against a separate JSONL reference file."""

import argparse
import json
from pathlib import Path


def load(path):
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: expected an object")
            key, text = row.get("id"), row.get("text")
            if not isinstance(key, str) or not key or not isinstance(text, str):
                raise ValueError(f"{path}:{number}: invalid id or text")
            if key in rows:
                raise ValueError(f"{path}:{number}: duplicate id {key}")
            rows[key] = text
    return rows


def distance(reference, prediction):
    previous = list(range(len(prediction) + 1))
    for i, a in enumerate(reference, 1):
        current = [i]
        for j, b in enumerate(prediction, 1):
            current.append(min(previous[j] + 1, current[-1] + 1,
                               previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def score(reference, predictions):
    if not reference or not all(reference.values()):
        raise ValueError("references must contain nonempty labels")
    if reference.keys() != predictions.keys():
        raise ValueError("prediction IDs must exactly match reference IDs")
    correct = edits = characters = rejected = 0
    for key, label in reference.items():
        text = predictions[key]
        correct += label == text
        edits += distance(label, text)
        characters += len(label)
        rejected += not text
    return {"samples": len(reference), "exact_match": correct / len(reference),
            "cer": edits / characters, "rejected": rejected}


def selective(reference, predictions):
    report = score(reference, predictions)
    accepted = report['samples'] - report['rejected']
    correct = sum(predictions[k] == v for k, v in reference.items())
    return dict(report, accepted=accepted, coverage=accepted / len(reference),
                accepted_accuracy=correct / accepted if accepted else None)


def paired(reference, raw, release):
    """Account for every input; an empty reference denotes a negative example."""
    if not reference or not reference.keys()==raw.keys()==release.keys():
        raise ValueError('paired IDs must exactly match')
    if any(release[k] and release[k]!=raw[k] for k in reference):
        raise ValueError('release changed candidate')
    refs = {k:v for k,v in reference.items() if v}
    result = dict(negatives=len(reference)-len(refs),
                  false_positives=sum(bool(release[k]) for k,v in reference.items() if not v))
    if refs:
        a,b = [selective(refs,{k:d[k] for k in refs}) for d in (raw,release)]
        correct = sum(raw[k]==v for k,v in refs.items())
        delivered = sum(release[k]==v for k,v in refs.items())
        result.update(raw=a,release=b,correct_output=delivered/len(refs),
                      missed=correct-delivered,wrong=b['accepted']-delivered,
                      missed_fraction=1-delivered/correct if correct else None)
    return result


def calibrate(records, target=0.95, minimum=100):
    """Maximize coverage at target empirical accuracy, without cutting ties."""
    import itertools
    if not records or any(r['split'] != 'cal' for r in records):
        raise ValueError('calibration rows only')
    ranked = sorted((r for r in records if r['prediction']), key=lambda r: -r['score'])
    accepted = correct = 0
    threshold = None
    for value, group in itertools.groupby(ranked, key=lambda r: r['score']):
        for r in group:
            accepted += 1
            correct += r['text'] == r['prediction']
        if accepted >= minimum and correct / accepted >= target:
            threshold = value
    if threshold is None:
        raise ValueError('calibration precision target not met')
    return threshold


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(score(load(args.reference), load(args.predictions))))
    except (ValueError, OSError) as error:
        parser.error(str(error))
