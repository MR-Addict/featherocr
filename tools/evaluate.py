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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(score(load(args.reference), load(args.predictions))))
    except (ValueError, OSError) as error:
        parser.error(str(error))
