"""Score offline OCR predictions against a separate JSONL reference file."""

import argparse
import itertools
import json
import math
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


def _validate(reference, predictions):
    if not reference or not all(reference.values()):
        raise ValueError("references must contain nonempty labels")
    if reference.keys() != predictions.keys():
        raise ValueError("prediction IDs must exactly match reference IDs")


def detailed(reference, predictions):
    """Return the legacy score keys plus case-insensitive diagnostics."""
    _validate(reference, predictions)
    correct = ci_correct = case_only = edits = characters = rejected = 0
    for key, label in reference.items():
        text = predictions[key]
        exact = label == text
        ci = label.lower() == text.lower()
        correct += exact
        ci_correct += ci
        case_only += not exact and ci
        edits += distance(label, text)
        characters += len(label)
        rejected += not text
    samples = len(reference)
    return {"samples": samples, "exact_match": correct / samples,
            "exact_match_ci": ci_correct / samples, "case_only_errors": case_only,
            "cer": edits / characters, "rejected": rejected}


def score(reference, predictions):
    report = detailed(reference, predictions)
    return {key: report[key] for key in ("samples", "exact_match", "cer", "rejected")}


def exact_match_ci(reference, predictions):
    """Case-insensitive whole-string exact match rate."""
    return detailed(reference, predictions)["exact_match_ci"]


def case_only_errors(reference, predictions):
    """Count predictions that differ from the label only by letter case."""
    return detailed(reference, predictions)["case_only_errors"]


def _scored(records):
    rows = []
    for row in records:
        if not isinstance(row, dict):
            raise ValueError("records must be objects")
        score_value = row.get("score")
        if (isinstance(score_value, bool)
                or not isinstance(score_value, (int, float))
                or not math.isfinite(score_value)):
            raise ValueError("records must contain a finite score")
        text = row.get("text")
        prediction = row["prediction"] if "prediction" in row else row.get("pred")
        if not isinstance(text, str) or not isinstance(prediction, str):
            raise ValueError("records must contain text and prediction strings")
        rows.append((score_value, text, prediction))
    if not rows:
        raise ValueError("records must be nonempty")
    return sorted(rows, key=lambda row: -row[0])


def aurc(records):
    """Area under the Risk-Coverage curve; lower is better.

    Equal scores are one tie block and empty predictions count as incorrect.
    """
    rows = _scored(records)
    accepted = correct = 0
    area = 0.0
    for _, group in itertools.groupby(rows, key=lambda row: row[0]):
        group = list(group)
        accepted += len(group)
        correct += sum(prediction == text for _, text, prediction in group)
        area += len(group) * (1 - correct / accepted)
    return area / len(rows)


def coverage_at_precision(records, targets=(0.95, 0.98, 0.99)):
    """Maximum coverage per precision target without splitting equal scores."""
    targets = tuple(targets)
    if not targets:
        raise ValueError("targets must be nonempty")
    for target in targets:
        if (isinstance(target, bool)
                or not isinstance(target, (int, float))
                or not math.isfinite(target) or not 0 <= target <= 1):
            raise ValueError("precision targets must lie in [0, 1]")
    rows = _scored(records)
    result = {target: 0.0 for target in targets}
    accepted = correct = 0
    for _, group in itertools.groupby(rows, key=lambda row: row[0]):
        group = list(group)
        accepted += len(group)
        correct += sum(prediction == text for _, text, prediction in group)
        precision = correct / accepted
        coverage = accepted / len(rows)
        for target in result:
            if precision >= target and coverage > result[target]:
                result[target] = coverage
    return result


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
