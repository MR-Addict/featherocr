"""Build offline top-k KD caches for CTC or PARSeq teachers.

The script refuses manifests whose paths look like blind, dev, or calibration
splits, and writes ``manifest.jsonl``, ``shard_XXXX.npz``, and ``stats.json``
compatible with ``train/gpu_utils.TopKKDCache``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from distill import (
    NUM_CLASSES,
    align_sequence_length,
    assert_safe_manifest_path,
    pack_topk,
    parseq_project_probs,
)
from labels import ALPHABET


def _write_shard(
    out_dir: Path,
    shard_id: int,
    entries: list[dict],
    indices_list: list[np.ndarray],
    values_list: list[np.ndarray],
) -> None:
    shard_path = out_dir / f'shard_{shard_id:04d}.npz'
    np.savez_compressed(
        shard_path,
        indices=np.stack(indices_list, axis=0),
        values=np.stack(values_list, axis=0),
    )
    with (out_dir / 'manifest.jsonl').open('a', encoding='utf-8') as stream:
        for entry in entries:
            stream.write(json.dumps(entry, ensure_ascii=False) + '\n')


def _decode_ctc(probs: np.ndarray) -> str:
    ids = probs.argmax(axis=-1)
    chars: list[str] = []
    prev = 0
    for idx in ids:
        idx = int(idx)
        if idx != 0 and idx != prev and 1 <= idx <= len(ALPHABET):
            chars.append(ALPHABET[idx - 1])
        prev = idx
    return ''.join(chars)


def _decode_parseq(probs_2d: np.ndarray) -> str:
    ids = probs_2d.argmax(axis=-1)
    chars: list[str] = []
    for idx in ids:
        idx = int(idx)
        if idx == 0:
            break
        if 1 <= idx <= len(ALPHABET):
            chars.append(ALPHABET[idx - 1])
    return ''.join(chars)


def _load_manifest_rows(manifest_path: Path, limit: int = 0) -> list[dict]:
    assert_safe_manifest_path(manifest_path)
    rows: list[dict] = []
    with manifest_path.open(encoding='utf-8') as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            path = str(row.get('path', ''))
            if path:
                assert_safe_manifest_path(path)
            rows.append(row)
            if limit > 0 and len(rows) >= limit:
                break
    return rows


def _resize_pad_bgr(img_bgr: np.ndarray, width: int, height: int) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    scale = min(height / max(h, 1), width / max(w, 1))
    nw = max(1, min(width, int(round(w * scale))))
    nh = max(1, min(height, int(round(h * scale))))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_r = width - nw
    pad_b = height - nh
    return cv2.copyMakeBorder(
        resized, 0, pad_b, 0, pad_r, borderType=cv2.BORDER_REPLICATE)


def _preprocess_ctc(img_bgr: np.ndarray, width: int, height: int) -> torch.Tensor:
    canvas = _resize_pad_bgr(img_bgr, width, height)
    arr = canvas.astype(np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr.transpose(2, 0, 1))


def _preprocess_parseq(img_bgr: np.ndarray, width: int = 128, height: int = 32) -> torch.Tensor:
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_CUBIC)
    arr = resized.astype(np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr.transpose(2, 0, 1))


def build_cache(args: argparse.Namespace) -> dict:
    rows = _load_manifest_rows(args.manifest, limit=args.limit)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_out = out_dir / 'manifest.jsonl'
    if manifest_out.exists():
        manifest_out.unlink()

    device = torch.device(args.device)
    model = torch.jit.load(str(args.checkpoint), map_location=device).eval()

    entries: list[dict] = []
    idx_buf: list[np.ndarray] = []
    val_buf: list[np.ndarray] = []
    shard_id = 0
    total = 0
    matched = 0
    skipped = 0

    with torch.no_grad():
        for start in range(0, len(rows), args.batch_size):
            batch_rows = rows[start:start + args.batch_size]
            tensors: list[torch.Tensor] = []
            valid_rows: list[dict] = []
            for row in batch_rows:
                img = cv2.imread(str(row['path']), cv2.IMREAD_COLOR)
                if img is None:
                    skipped += 1
                    continue
                if args.teacher == 'parseq':
                    tensors.append(_preprocess_parseq(img, args.width, args.height))
                else:
                    tensors.append(_preprocess_ctc(img, args.width, args.height))
                valid_rows.append(row)
            if not tensors:
                continue

            x = torch.stack(tensors, dim=0).to(device)
            logits = model(x).float()
            if args.teacher == 'parseq':
                raw_probs = parseq_project_probs(logits, target_steps=logits.shape[1])
                aligned = align_sequence_length(raw_probs, args.target_steps)
            else:
                raw_probs = F.softmax(logits, dim=-1)
                aligned = align_sequence_length(raw_probs, args.target_steps)

            packed_idx, packed_val = pack_topk(aligned, k=args.top_k)
            idx_np = packed_idx.cpu().numpy()
            val_np = packed_val.cpu().numpy()
            raw_np = raw_probs.cpu().numpy()

            for i, row in enumerate(valid_rows):
                pred = (
                    _decode_parseq(raw_np[i])
                    if args.teacher == 'parseq'
                    else _decode_ctc(raw_np[i])
                )
                label = str(row.get('text', ''))
                is_match = pred == label
                matched += int(is_match)
                total += 1
                key = str(row.get('key') or f"{row.get('source', 'unknown')}:{row['path']}")
                entries.append({
                    'key': key,
                    'source': str(row.get('source', 'unknown')),
                    'text': label,
                    'teacher_pred': pred,
                    'teacher_match': is_match,
                    'shard': shard_id,
                    'offset': len(idx_buf),
                })
                idx_buf.append(idx_np[i])
                val_buf.append(val_np[i])
                if len(idx_buf) >= args.shard_size:
                    _write_shard(out_dir, shard_id, entries, idx_buf, val_buf)
                    shard_id += 1
                    entries.clear()
                    idx_buf.clear()
                    val_buf.clear()

    if idx_buf:
        _write_shard(out_dir, shard_id, entries, idx_buf, val_buf)
        shard_id += 1

    stats = {
        'teacher': args.teacher,
        'checkpoint': str(args.checkpoint),
        'manifest': str(args.manifest),
        'total': total,
        'matched': matched,
        'skipped': skipped,
        'match_rate': (matched / total) if total else 0.0,
        'shards': shard_id,
        'target_steps': args.target_steps,
        'top_k': args.top_k,
        'num_classes': NUM_CLASSES,
    }
    (out_dir / 'stats.json').write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Build offline top-k KD caches.')
    parser.add_argument('--teacher', choices=('parseq', 'ctc-ts'), required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--width', type=int, default=128)
    parser.add_argument('--height', type=int, default=32)
    parser.add_argument('--target-steps', type=int, default=28)
    parser.add_argument('--top-k', type=int, default=8)
    parser.add_argument('--shard-size', type=int, default=2048)
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args(argv)
    stats = build_cache(args)
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
