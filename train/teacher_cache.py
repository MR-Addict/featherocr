"""PP-OCRv6_medium teacher verification, benchmark and top-k KD cache tool.

Usage:
    out/.venv/bin/python -B train/teacher_cache.py benchmark
    out/.venv/bin/python -B train/teacher_cache.py build --pool hiertext --limit 16 \
        --out out/kd_cache/smoke_ppocrv6_medium

The teacher repository, commit, checksums, sizes and license are pinned below.
Blind evaluation sets (Hansda/captcha-dataset, captcha_ext_eval, ext_cal) are
never loaded or referenced by this tool.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import cv2
import numpy as np
import onnxruntime as ort
import torch
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for extra in (str(HERE), str(ROOT)):
    if extra not in sys.path:
        sys.path.insert(0, extra)

from distill import (ALPHABET, NUM_CLASSES, align_sequence_length,
                     pack_topk, project_vocab_probs, unpack_topk)
from online_synth import resize_line

# ---------------------------------------------------------------------------
# Pinned teacher provenance (queried 2026-12-28 from Hugging Face)

REPO = 'PaddlePaddle/PP-OCRv6_medium_rec_onnx'
COMMIT = '50c7eacafc52fa7bcf4194e8cd08e46f8558504b'
LICENSE = 'Apache-2.0'
BASE_URL = f'https://huggingface.co/{REPO}/resolve/{COMMIT}/'
TEACHER_DIR = ROOT / 'out/teachers/ppocrv6_medium'
FILES = {
    'inference.onnx': {
        'size': 76554979,
        'sha256': '9c09abf0957f7968c7586464b7397b84ad2387a0497a351af40e9acc71b673ba',
    },
    'inference.yml': {
        'size': 150580,
        'sha256': '991b700facf5b50a7de193468207d5f4255b538dde0d312ae3b7c7a9b6873129',
    },
    'README.md': {
        'size': 16587,
        'sha256': 'ebce8d28436623ecab4952e24935aed86b3f8ecaf8f8736b92d5544f60fae1e9',
    },
}

HEIGHT = 48
OFFICIAL_WIDTH = 320
STUDENT_CHECKPOINT = ROOT / 'out/v16/release/selected_raw.pt'
DEFAULT_OUTPUT = ROOT / 'out/kd_cache/ppocrv6_medium'
SUMMARY_PATH = ROOT / 'out/v17/phase0_summary.json'
REPORT_PATH = ROOT / 'out/v17/phase0_report.md'

BENCHMARK_SUBSETS = (
    'real_dev/all',
    'real_dev/axis',
    'real_dev/meter',
    '7seg_dev',
    'synth_dev/all',
    'captcha_eval/all',
    'captcha_eval/overlapping',
    'neg_real/cal',
)
EXPECTED_COUNTS = {
    'real_dev/all': 2386,
    'real_dev/axis': 1064,
    'real_dev/meter': 258,
    '7seg_dev': 77,
    'synth_dev/all': 900,
    'captcha_eval/all': 500,
    'captcha_eval/overlapping': 100,
    'neg_real/cal': 400,
}
FORBIDDEN_PATH_MARKERS = (
    'captcha_ext_eval',
    'ext_cal',
    '/blind/',
    'hansda',
    '/out/blind',
)


# ---------------------------------------------------------------------------
# Teacher download / integrity / vocabulary


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url: str, destination: Path, retries: int = 3) -> None:
    """Download a file to a temporary sibling path with retries."""
    temporary = destination.with_suffix(destination.suffix + '.partial')
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            request = Request(url, headers={'User-Agent': 'featherocr-teacher-cache/1.0'})
            with urlopen(request, timeout=120) as response, temporary.open('wb') as out:
                shutil.copyfileobj(response, out)
            temporary.replace(destination)
            return
        except Exception as error:  # pragma: no cover - network failure path
            last_error = error
            if temporary.exists():
                temporary.unlink()
            if attempt + 1 < retries:
                time.sleep(1.0 + attempt)
    raise RuntimeError(f'failed to download {url}: {last_error}')


def ensure_teacher_files(model_dir: Path = TEACHER_DIR) -> dict[str, dict[str, Any]]:
    """Ensure pinned teacher files exist and match size and SHA-256 constants."""
    model_dir.mkdir(parents=True, exist_ok=True)
    verified: dict[str, dict[str, Any]] = {}
    for name, expected in FILES.items():
        path = model_dir / name
        if not path.exists():
            download_file(BASE_URL + name, path)
        size = path.stat().st_size
        if size != expected['size']:
            raise ValueError(
                f'{path}: size {size} != expected {expected["size"]}')
        digest = sha256_file(path)
        if digest != expected['sha256']:
            raise ValueError(
                f'{path}: sha256 {digest} != expected {expected["sha256"]}')
        verified[name] = {
            'path': str(path.relative_to(ROOT)),
            'size': size,
            'sha256': digest,
        }
    readme = (model_dir / 'README.md').read_text(encoding='utf-8')
    if 'license: apache-2.0' not in readme.lower():
        raise ValueError('teacher README does not confirm Apache-2.0 license')
    return verified


def load_teacher_yaml(model_dir: Path = TEACHER_DIR) -> dict[str, Any]:
    """Load teacher YAML, build the 63-class mapping and verify alphabet coverage."""
    data = yaml.safe_load((model_dir / 'inference.yml').read_text(encoding='utf-8'))
    dictionary = data['PostProcess']['character_dict']
    if not isinstance(dictionary, list):
        raise ValueError('inference.yml character_dict must be a list')
    missing = [char for char in ALPHABET if char not in dictionary]
    if missing:
        raise ValueError(f'teacher character_dict misses FeatherOCR chars: {missing}')
    positions = [int(dictionary.index(char)) + 1 for char in ALPHABET]
    vocab_order = [0] + positions
    if len(set(vocab_order)) != NUM_CLASSES:
        raise ValueError('duplicate teacher vocabulary indices for FeatherOCR classes')
    return {
        'character_dict': dictionary,
        'character_dict_size': len(dictionary),
        'alphabet_size': len(ALPHABET),
        'alphabet_covered': len(ALPHABET) - len(missing),
        'alphabet_missing': missing,
        'vocab_order': vocab_order,
        'blank_index': 0,
        'character_offset': 1,
        'space_index': len(dictionary) + 1,
        'preprocess_config': data.get('PreProcess', {}),
    }


def create_session(model_dir: Path = TEACHER_DIR, threads: int = 0,
                   disable_spinning: bool = False) -> ort.InferenceSession:
    """Create an onnxruntime CPU session for the pinned teacher."""
    options = ort.SessionOptions()
    if threads > 0:
        options.intra_op_num_threads = int(threads)
        options.inter_op_num_threads = 1
    if disable_spinning:
        options.add_session_config_entry('session.intra_op.allow_spinning', '0')
    return ort.InferenceSession(
        str(model_dir / 'inference.onnx'),
        sess_options=options,
        providers=['CPUExecutionProvider'],
    )


def inspect_onnx(session: ort.InferenceSession, vocab_info: dict[str, Any]) -> dict[str, Any]:
    """Inspect I/O metadata and probe common height/width input shapes."""
    inputs = [{
        'name': item.name,
        'shape': item.shape,
        'type': item.type,
    } for item in session.get_inputs()]
    outputs = [{
        'name': item.name,
        'shape': item.shape,
        'type': item.type,
    } for item in session.get_outputs()]
    input_name = session.get_inputs()[0].name
    probes = {}
    for height in (48, 64):
        for width in (224, 320):
            key = f'height_{height}_width_{width}'
            try:
                result = session.run(
                    None,
                    {input_name: np.zeros((1, 3, height, width), dtype=np.float32)},
                )[0]
                row_sums = result.sum(axis=-1)
                probes[key] = {
                    'supported': True,
                    'input_shape': [1, 3, height, width],
                    'output_shape': list(result.shape),
                    'time_steps': int(result.shape[1]),
                    'output_min': float(result.min()),
                    'output_max': float(result.max()),
                    'row_sum_min': float(row_sums.min()),
                    'row_sum_max': float(row_sums.max()),
                }
            except Exception as error:
                probes[key] = {
                    'supported': False,
                    'input_shape': [1, 3, height, width],
                    'error': str(error).splitlines()[0][:240],
                }
    probe = probes['height_48_width_320']
    if not probe.get('supported'):
        raise RuntimeError('teacher ONNX failed to run at height=48 width=320')
    output_dim = int(probe['output_shape'][-1])
    expected_dim = len(vocab_info['character_dict'])
    if output_dim < len(vocab_info['vocab_order']):
        raise ValueError(
            f'teacher output classes {output_dim} smaller than projected classes')
    if output_dim not in (expected_dim + 1, expected_dim + 2):
        raise ValueError(
            f'unexpected teacher output classes {output_dim} for '
            f'{expected_dim} dictionary entries')
    return {
        'inputs': inputs,
        'outputs': outputs,
        'output_classes': output_dim,
        'extra_space_class_index': (
            expected_dim + 1 if output_dim >= expected_dim + 2 else None),
        'output_is_probability': (
            0.0 <= probe['output_min'] <= 1.0001
            and 0.0 <= probe['output_max'] <= 1.0001
            and abs(probe['row_sum_min'] - 1.0) < 1e-3
            and abs(probe['row_sum_max'] - 1.0) < 1e-3
            and abs(probes['height_48_width_224']['row_sum_min'] - 1.0) < 1e-3),
        'probes': probes,
    }


def check_teacher(model_dir: Path = TEACHER_DIR, probe: bool = True,
                  threads: int = 0) -> dict[str, Any]:
    """Verify pinned files, vocabulary and optionally probe ONNX shapes."""
    files = ensure_teacher_files(model_dir)
    vocab = load_teacher_yaml(model_dir)
    metadata = {
        'repo': REPO,
        'commit': COMMIT,
        'license': LICENSE,
        'license_confirmed': True,
        'files': files,
        'vocab': {
            'feather_classes': NUM_CLASSES,
            'alphabet_size': vocab['alphabet_size'],
            'alphabet_covered': vocab['alphabet_covered'],
            'alphabet_missing': vocab['alphabet_missing'],
            'character_dict_size': vocab['character_dict_size'],
            'vocab_order': vocab['vocab_order'],
            'blank_index': vocab['blank_index'],
            'character_offset': vocab['character_offset'],
            'space_index': vocab['space_index'],
        },
        'preprocess': {
            'function': 'train/online_synth.py:resize_line + x/127.5 - 1',
            'channel_order': 'BGR',
            'height': HEIGHT,
            'official_width': OFFICIAL_WIDTH,
            'pad_mode_default': 'replicate',
            'stretch_default': 1.0,
        },
    }
    if probe:
        session = create_session(model_dir, threads)
        metadata['onnx'] = inspect_onnx(session, vocab)
    return {'metadata': metadata, 'vocab': vocab}


# ---------------------------------------------------------------------------
# Preprocessing, decoding and metrics


def preprocess_image(img_bgr: np.ndarray, width: int = OFFICIAL_WIDTH,
                     height: int = HEIGHT, stretch: float = 1.0,
                     pad_mode: str = 'replicate') -> np.ndarray:
    """Convert a BGR uint8 image to teacher CHW float32 input.

    The resize/padding is the exact ``resize_line`` used by FeatherOCR; the
    released teacher expects BGR RGB-free normalization ``x / 127.5 - 1``.
    """
    image = resize_line(img_bgr, width, height, stretch=stretch, pad_mode=pad_mode)
    tensor = image.astype(np.float32) / 127.5 - 1.0
    return np.ascontiguousarray(tensor.transpose(2, 0, 1))


def preprocess_batch(images: list[np.ndarray], width: int = OFFICIAL_WIDTH,
                     height: int = HEIGHT, stretch: float = 1.0,
                     pad_mode: str = 'replicate') -> np.ndarray:
    """Stack preprocessed BGR images into a float32 NCHW batch."""
    arrays = [preprocess_image(image, width, height, stretch, pad_mode)
              for image in images]
    return np.ascontiguousarray(np.stack(arrays, axis=0))


def read_bgr(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f'cannot read image: {path}')
    return image


def decode_ctc_63(tokens: list[int]) -> str:
    """Greedy CTC decode using FeatherOCR's 63-class vocabulary."""
    return ''.join(
        ALPHABET[token - 1]
        for token, _ in itertools.groupby(tokens)
        if token != 0
    )


def decode_ctc_full(tokens: list[int], character_dict: list[str],
                    space_index: int | None = None) -> str:
    """Greedy CTC decode using the full teacher vocabulary."""
    chars: list[str] = []
    previous = 0
    for token in tokens:
        if token != previous and token != 0:
            if 1 <= token <= len(character_dict):
                chars.append(character_dict[token - 1])
            elif space_index is not None and token == space_index:
                chars.append(' ')
        previous = token
    return ''.join(chars)


def edit_distance(reference: str, prediction: str) -> int:
    """Levenshtein edit distance between two strings."""
    if reference == prediction:
        return 0
    if not reference:
        return len(prediction)
    if not prediction:
        return len(reference)
    previous = list(range(len(prediction) + 1))
    for i, ref_char in enumerate(reference, 1):
        current = [i]
        for j, pred_char in enumerate(prediction, 1):
            current.append(min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (ref_char != pred_char),
            ))
        previous = current
    return previous[-1]


def compute_metrics(references: list[str], predictions: list[str]) -> dict[str, Any]:
    """Compute raw EM, case-insensitive EM, CER and rejection diagnostics."""
    if len(references) != len(predictions):
        raise ValueError('references and predictions must have equal lengths')
    samples = len(references)
    if not samples:
        raise ValueError('cannot score empty subset')
    raw_count = 0
    ci_count = 0
    edits = 0
    characters = 0
    rejected = 0
    false_accepts = 0
    for reference, prediction in zip(references, predictions, strict=True):
        if reference == prediction:
            raw_count += 1
        if reference.lower() == prediction.lower():
            ci_count += 1
        edits += edit_distance(reference, prediction)
        characters += len(reference)
        if not prediction:
            rejected += 1
        if not reference and prediction:
            false_accepts += 1
    return {
        'samples': samples,
        'raw_EM': raw_count / samples,
        'raw_EM_count': raw_count,
        'CI_EM': ci_count / samples,
        'CI_EM_count': ci_count,
        'CER': edits / characters if characters else None,
        'edits': edits,
        'characters': characters,
        'rejected': rejected,
        'rejection_rate': rejected / samples,
        'false_accepts': false_accepts,
    }


def aggregate_metrics(rows: list[dict[str, Any]],
                      predictions: list[str]) -> dict[str, Any]:
    """Aggregate predictions over the eight frozen benchmark subsets."""
    result = {}
    for subset in BENCHMARK_SUBSETS:
        indices = [i for i, row in enumerate(rows) if subset in row['subsets']]
        references = [rows[i]['text'] for i in indices]
        preds = [predictions[i] for i in indices]
        result[subset] = compute_metrics(references, preds)
    return result


# ---------------------------------------------------------------------------
# Benchmark rows (dev/cal only; blind sets are never touched)


def assert_allowed_path(path: str) -> None:
    low = str(path).lower().replace('\\', '/')
    wrapped = f'/{low}'
    for marker in FORBIDDEN_PATH_MARKERS:
        if marker in wrapped:
            raise ValueError(f'forbidden blind/eval path encountered: {path}')


def load_benchmark_rows() -> list[dict[str, Any]]:
    """Load exactly the approved dev/cal subsets without any blind manifests."""
    rows: list[dict[str, Any]] = []

    real_path = ROOT / 'out/v06-r2/real-dev.jsonl'
    for index, line in enumerate(real_path.open(encoding='utf-8')):
        if not line.strip():
            continue
        row = json.loads(line)
        assert_allowed_path(row['path'])
        group = row.get('group', 'unknown')
        subsets = ['real_dev/all']
        if group in ('axis', 'meter'):
            subsets.append(f'real_dev/{group}')
        rows.append({
            'key': f'real_dev:{index}:{row["path"]}',
            'path': row['path'],
            'text': row['text'],
            'source': f'real_{group}',
            'subsets': subsets,
        })

    synth_path = ROOT / 'out/v07/synth_dev/manifest.jsonl'
    for line in synth_path.open(encoding='utf-8'):
        if not line.strip():
            continue
        row = json.loads(line)
        assert_allowed_path(row['path'])
        rows.append({
            'key': row['id'],
            'path': row['path'],
            'text': row['text'],
            'source': 'synth',
            'subsets': ['synth_dev/all'],
        })

    seg_path = ROOT / 'out/v08/hf/7seg/manifest.jsonl'
    for line in seg_path.open(encoding='utf-8'):
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get('split') != 'dev':
            continue
        relative = 'out/v08/hf/7seg/' + row['path']
        assert_allowed_path(relative)
        rows.append({
            'key': row['id'],
            'path': relative,
            'text': row['text'],
            'source': 'seg7',
            'subsets': ['7seg_dev'],
        })

    captcha_path = ROOT / 'out/v10_captcha/captcha_eval/manifest.jsonl'
    for line in captcha_path.open(encoding='utf-8'):
        if not line.strip():
            continue
        row = json.loads(line)
        assert_allowed_path(row['path'])
        subsets = ['captcha_eval/all']
        if row.get('style') == 'overlapping':
            subsets.append('captcha_eval/overlapping')
        rows.append({
            'key': row['id'],
            'path': row['path'],
            'text': row['text'],
            'source': 'captcha_eval',
            'subsets': subsets,
        })

    neg_dir = ROOT / 'out/v08/neg_real/cal'
    for path in sorted(neg_dir.glob('*.png')):
        relative = str(path.relative_to(ROOT))
        assert_allowed_path(relative)
        rows.append({
            'key': f'neg:{path.name}',
            'path': relative,
            'text': '',
            'source': 'neg_real',
            'subsets': ['neg_real/cal'],
        })

    keys = [row['key'] for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError('duplicate benchmark keys')
    counts = {
        subset: sum(subset in row['subsets'] for row in rows)
        for subset in BENCHMARK_SUBSETS
    }
    if counts != EXPECTED_COUNTS:
        raise AssertionError(f'benchmark subset counts mismatch: {counts}')
    return rows


# ---------------------------------------------------------------------------
# Benchmark evaluation


def evaluate_teacher(session: ort.InferenceSession, rows: list[dict[str, Any]],
                     vocab_info: dict[str, Any], width: int, height: int,
                     batch_size: int) -> dict[str, Any]:
    """Run ONNX teacher over rows and decode both projected-63 and full vocab."""
    input_name = session.get_inputs()[0].name
    character_dict = vocab_info['character_dict']
    vocab_order = vocab_info['vocab_order']
    space_index = vocab_info.get('space_index')
    preds63: list[str] = []
    preds_full: list[str] = []
    time_steps = set()
    preprocess_time = 0.0
    inference_time = 0.0
    decode_time = 0.0
    wall_start = time.perf_counter()
    for start in range(0, len(rows), batch_size):
        chunk = rows[start:start + batch_size]
        t0 = time.perf_counter()
        images = [read_bgr(ROOT / row['path']) for row in chunk]
        batch = preprocess_batch(images, width=width, height=height)
        preprocess_time += time.perf_counter() - t0

        t0 = time.perf_counter()
        output = session.run(None, {input_name: batch})[0]
        inference_time += time.perf_counter() - t0
        if output.ndim != 3 or output.shape[0] != len(chunk):
            raise RuntimeError(f'unexpected teacher output shape {output.shape}')
        time_steps.add(int(output.shape[1]))

        t0 = time.perf_counter()
        tensor = torch.from_numpy(np.ascontiguousarray(output))
        projected = project_vocab_probs(tensor, vocab_order)
        tokens63 = projected.argmax(dim=-1).to(torch.int64).tolist()
        full_tokens = output.argmax(axis=-1)
        for index, row in enumerate(chunk):
            text63 = decode_ctc_63(tokens63[index])
            text_full = decode_ctc_full(
                full_tokens[index].tolist(), character_dict, space_index)
            preds63.append(text63)
            preds_full.append(text_full)
        decode_time += time.perf_counter() - t0
    total_time = time.perf_counter() - wall_start
    return {
        'preds63': preds63,
        'preds_full': preds_full,
        'time_steps': sorted(time_steps),
        'images': len(rows),
        'timing': {
            'inference_s': round(inference_time, 4),
            'preprocess_s': round(preprocess_time, 4),
            'decode_s': round(decode_time, 4),
            'total_s': round(total_time, 4),
            'inference_images_per_s': round(len(rows) / max(inference_time, 1e-9), 2),
            'pipeline_images_per_s': round(len(rows) / max(total_time, 1e-9), 2),
        },
    }


def load_student_model(checkpoint: Path = STUDENT_CHECKPOINT):
    """Load the frozen v0.16.1 FeatherOCR PyTorch reader."""
    for extra in (str(ROOT), str(HERE), str(ROOT / 'out/v08'),
                  str(ROOT / 'out/v14'), str(ROOT / 'tools')):
        if extra not in sys.path:
            sys.path.insert(0, extra)
    from train_v14 import V14Reader  # noqa: PLC0415
    from train_visual import decode, to_input  # noqa: PLC0415

    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    torch.set_num_threads(4)
    model = V14Reader(
        height=64, svtr_layers=2, svtr_dim=120, v_collapse='avg',
        use_stn=True, stn_width=224, pos_embed_steps=0,
    ).to(device).eval()
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if isinstance(state, dict) and 'state_dict' in state:
        state = state['state_dict']
    if state and all(str(key).startswith('backbone.') for key in state):
        state = {str(key)[len('backbone.'):]: value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    return model, device, decode, to_input


def evaluate_student(rows: list[dict[str, Any]], checkpoint: Path = STUDENT_CHECKPOINT,
                     batch_size: int = 64) -> dict[str, Any]:
    """Evaluate v0.16.1 selected_raw.pt with PyTorch greedy decoding."""
    model, device, decode, to_input = load_student_model(checkpoint)
    predictions: list[str] = []
    forward_time = 0.0
    preprocess_time = 0.0
    time_steps = set()
    wall_start = time.perf_counter()
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            chunk = rows[start:start + batch_size]
            t0 = time.perf_counter()
            tensors = []
            for row in chunk:
                image = read_bgr(ROOT / row['path'])
                tensors.append(to_input(image, 224, 64, 1.0, 'replicate'))
            batch = torch.from_numpy(np.stack(tensors)).to(device)
            preprocess_time += time.perf_counter() - t0

            t0 = time.perf_counter()
            logits = model(batch).float()
            if device == 'mps':
                torch.mps.synchronize()
            forward_time += time.perf_counter() - t0
            logits_np = logits.cpu().numpy()
            time_steps.add(int(logits_np.shape[1]))
            for row_logits in logits_np:
                predictions.append(decode(row_logits.argmax(axis=-1).tolist()))
    total_time = time.perf_counter() - wall_start
    return {
        'preds': predictions,
        'time_steps': sorted(time_steps),
        'device': device,
        'images': len(rows),
        'timing': {
            'forward_s': round(forward_time, 4),
            'preprocess_s': round(preprocess_time, 4),
            'total_s': round(total_time, 4),
            'forward_images_per_s': round(len(rows) / max(forward_time, 1e-9), 2),
            'pipeline_images_per_s': round(len(rows) / max(total_time, 1e-9), 2),
        },
    }


def _fmt(value: float | None, digits: int = 4) -> str:
    if value is None:
        return 'n/a'
    return f'{value:.{digits}f}'


def write_phase0_outputs(summary: dict[str, Any],
                         summary_path: Path = SUMMARY_PATH,
                         report_path: Path = REPORT_PATH) -> None:
    """Write the machine-readable benchmark summary and Markdown report."""
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    teacher = summary['teacher']
    files = teacher['files']
    vocab = teacher['vocab']
    onnx = teacher['onnx']
    metrics = summary['benchmark']['models']
    student = metrics['student_v0.16.1_pytorch']
    teacher63 = metrics.get('teacher_onnx_63_w320')
    teacher_full = metrics.get('teacher_onnx_full_w320')
    teacher63_w224 = metrics.get('teacher_onnx_63_w224')

    lines = [
        '# FeatherOCR v0.17 Phase 0: PP-OCRv6_medium Teacher Health Check',
        '',
        '## Teacher provenance and integrity',
        '',
        f'- Repository: `{teacher["repo"]}`',
        f'- Pinned commit: `{teacher["commit"]}`',
        f'- License: `{teacher["license"]}` (confirmed from pinned README)',
        f'- Vocabulary coverage: {vocab["alphabet_covered"]}/{vocab["alphabet_size"]} '
        f'FeatherOCR characters present; teacher dict size {vocab["character_dict_size"]}, '
        f'output classes {onnx["output_classes"]}, projected 63-class order recorded in '
        '`phase0_summary.json`.',
        f'- ONNX input: `{onnx["inputs"][0]["shape"]}`; output: '
        f'`{onnx["outputs"][0]["shape"]}`; softmax probabilities: '
        f'`{onnx["output_is_probability"]}`.',
        f'- Preprocess: BGR, `train/online_synth.py:resize_line`, '
        f'`x / 127.5 - 1`, height 48. Width 224 gives T={onnx["probes"]["height_48_width_224"].get("time_steps")}; '
        f'width 320 gives T={onnx["probes"]["height_48_width_320"].get("time_steps")}; '
        f'height 64 supported: {onnx["probes"]["height_64_width_320"].get("supported")}.',
        '',
        '| File | Size (bytes) | SHA-256 |',
        '|---|---:|---|',
    ]
    for name, info in files.items():
        lines.append(f'| `{name}` | {info["size"]} | `{info["sha256"]}` |')

    lines.extend([
        '',
        '## Inference throughput',
        '',
        '| Model / input | Device | Batch | Output steps T_t | Inference images/s | Pipeline images/s |',
        '|---|---|---:|---:|---:|---:|',
    ])
    for label, item in summary['benchmark']['throughput'].items():
        lines.append(
            f'| {label} | {item["device"]} | {item["batch_size"]} | '
            f'{item["time_steps"]} | {item["inference_images_per_s"]:.2f} | '
            f'{item["pipeline_images_per_s"]:.2f} |')

    lines.extend([
        '',
        '## Dev/cal comparison: Student v0.16.1 vs Teacher (63-class projected)',
        '',
        'Teacher primary inference uses the official `height=48, width=320` input and '
        'projects the full vocabulary to FeatherOCR 63 classes. Full-vocabulary teacher '
        'decoding is shown to expose projection effects. `neg_real/cal` has empty '
        'references: raw/CI EM equal the rejection rate; CER is undefined (`n/a`) and '
        '`FP` counts accepted non-empty predictions.',
        '',
        '| Subset | n | Student raw EM | Student CI EM | Student CER | '
        'Teacher63 raw EM | Teacher63 CI EM | Teacher63 CER | '
        'Teacher full raw EM | Teacher full CI EM |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ])
    for subset in BENCHMARK_SUBSETS:
        s = student[subset]
        t = teacher63[subset]
        f = teacher_full[subset]
        lines.append(
            f'| {subset} | {s["samples"]} | {_fmt(s["raw_EM"])} | '
            f'{_fmt(s["CI_EM"])} | {_fmt(s["CER"])} | {_fmt(t["raw_EM"])} | '
            f'{_fmt(t["CI_EM"])} | {_fmt(t["CER"])} | {_fmt(f["raw_EM"])} | '
            f'{_fmt(f["CI_EM"])} |')
    neg_student = student['neg_real/cal']
    neg_teacher = teacher63['neg_real/cal']
    neg_full = teacher_full['neg_real/cal']
    lines.extend([
        '',
        f'`neg_real/cal` false accepts (non-empty predictions on empty references): '
        f'student={neg_student["false_accepts"]}, '
        f'teacher63_w320={neg_teacher["false_accepts"]}, '
        f'teacher_full_w320={neg_full["false_accepts"]}.',
    ])

    if teacher63_w224 is not None:
        lines.extend([
            '',
            '## Teacher width sensitivity (height=48)',
            '',
            '| Subset | Teacher63 w224 raw/CI/CER | Teacher63 w320 raw/CI/CER | '
            'Teacher full w224 raw EM | Teacher full w320 raw EM |',
            '|---|---|---|---:|---:|',
        ])
        teacher_full_w224 = metrics['teacher_onnx_full_w224']
        for subset in BENCHMARK_SUBSETS:
            a = teacher63_w224[subset]
            b = teacher63[subset]
            fa = teacher_full_w224[subset]
            fb = teacher_full[subset]
            lines.append(
                f'| {subset} | {_fmt(a["raw_EM"])} / {_fmt(a["CI_EM"])} / '
                f'{_fmt(a["CER"])} | {_fmt(b["raw_EM"])} / {_fmt(b["CI_EM"])} / '
                f'{_fmt(b["CER"])} | {_fmt(fa["raw_EM"])} | {_fmt(fb["raw_EM"])} |')

    deltas = summary['benchmark']['deltas_teacher63_w320_minus_student']
    lines.extend([
        '',
        '## Key findings',
        '',
        '| Subset | Δ raw EM (teacher63 - student) | Δ CI EM | Δ CER |',
        '|---|---:|---:|---:|',
    ])
    for subset in BENCHMARK_SUBSETS:
        delta = deltas[subset]
        cer = 'n/a' if delta['CER'] is None else f'{delta["CER"]:+.4f}'
        lines.append(
            f'| {subset} | {delta["raw_EM"]:+.4f} | {delta["CI_EM"]:+.4f} | '
            f'{cer} |')

    projection_gap = {
        subset: teacher_full[subset]['raw_EM'] - teacher63[subset]['raw_EM']
        for subset in BENCHMARK_SUBSETS
    }
    max_gap_subset = max(projection_gap, key=lambda key: abs(projection_gap[key]))
    lines.extend([
        '',
        f'- Full-vocab vs projected-63 teacher raw EM: largest gap '
        f'`{max_gap_subset}` {projection_gap[max_gap_subset]:+.4f}; all gaps are in '
        '`phase0_summary.json`.',
        '- Teacher width 320 matches the released `inference.yml` (48x320) and emits '
        'T=40, which requires alignment to 28 for a 224x64 student; width 224 emits '
        'T=28 natively.',
        '',
    ])
    report_path.write_text('\n'.join(lines), encoding='utf-8')


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    """Verify the teacher, benchmark all frozen subsets and write reports."""
    checked = check_teacher(probe=True, threads=args.threads)
    metadata = checked['metadata']
    vocab = checked['vocab']
    session = create_session(threads=args.threads)
    rows = load_benchmark_rows()

    models: dict[str, Any] = {}
    throughput: dict[str, Any] = {}
    widths = [int(value) for value in args.teacher_widths.split(',') if value.strip()]

    student_result = evaluate_student(
        rows, STUDENT_CHECKPOINT, batch_size=args.student_batch_size)
    models['student_v0.16.1_pytorch'] = aggregate_metrics(rows, student_result['preds'])
    throughput['student_v0.16.1_pytorch_224x64'] = {
        'device': student_result['device'],
        'batch_size': args.student_batch_size,
        'time_steps': student_result['time_steps'],
        'inference_images_per_s': student_result['timing']['forward_images_per_s'],
        'pipeline_images_per_s': student_result['timing']['pipeline_images_per_s'],
        'forward_s': student_result['timing']['forward_s'],
        'total_s': student_result['timing']['total_s'],
    }
    print(
        f"student v0.16.1: {student_result['timing']['forward_images_per_s']} img/s "
        f"device={student_result['device']} T={student_result['time_steps']}",
        flush=True)

    for width in widths:
        result = evaluate_teacher(
            session, rows, vocab, width=width, height=HEIGHT,
            batch_size=args.teacher_batch_size)
        models[f'teacher_onnx_63_w{width}'] = aggregate_metrics(rows, result['preds63'])
        models[f'teacher_onnx_full_w{width}'] = aggregate_metrics(rows, result['preds_full'])
        throughput[f'teacher_onnx_48x{width}'] = {
            'device': 'cpu',
            'batch_size': args.teacher_batch_size,
            'time_steps': result['time_steps'],
            'inference_images_per_s': result['timing']['inference_images_per_s'],
            'pipeline_images_per_s': result['timing']['pipeline_images_per_s'],
            'inference_s': result['timing']['inference_s'],
            'preprocess_s': result['timing']['preprocess_s'],
            'decode_s': result['timing']['decode_s'],
            'total_s': result['timing']['total_s'],
        }
        print(
            f"teacher 48x{width}: "
            f"{result['timing']['inference_images_per_s']} img/s "
            f"T={result['time_steps']}",
            flush=True)

    deltas = {}
    if 'teacher_onnx_63_w320' in models:
        for subset in BENCHMARK_SUBSETS:
            s = models['student_v0.16.1_pytorch'][subset]
            t = models['teacher_onnx_63_w320'][subset]
            deltas[subset] = {
                'raw_EM': t['raw_EM'] - s['raw_EM'],
                'CI_EM': t['CI_EM'] - s['CI_EM'],
                'CER': (None if t['CER'] is None or s['CER'] is None
                        else t['CER'] - s['CER']),
            }

    summary = {
        'phase': 'v0.17 Phase 0',
        'generated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'teacher': metadata,
        'benchmark': {
            'subsets': {
                subset: {'samples': EXPECTED_COUNTS[subset]}
                for subset in BENCHMARK_SUBSETS
            },
            'protocol': {
                'teacher_decode_63': 'project 63-class probs -> greedy CTC',
                'teacher_decode_full': 'full teacher vocabulary -> greedy CTC',
                'student_decode': 'v0.16.1 native 63-class PyTorch greedy',
                'teacher_preprocess': 'BGR resize_line(height=48, width=W), x/127.5-1',
                'student_preprocess': 'BGR resize_line(height=64, width=224), x/127.5-1',
            },
            'models': models,
            'throughput': throughput,
            'deltas_teacher63_w320_minus_student': deltas,
        },
        'student': {
            'checkpoint': str(STUDENT_CHECKPOINT.relative_to(ROOT)),
            'sha256': sha256_file(STUDENT_CHECKPOINT),
            'architecture': {
                'height': 64, 'width': 224, 'svtr_layers': 2, 'svtr_dim': 120,
                'v_collapse': 'avg', 'stn': True,
            },
            'output_shape': [1, 28, 63],
        },
    }
    write_phase0_outputs(summary, SUMMARY_PATH, REPORT_PATH)
    print(f'wrote {SUMMARY_PATH.relative_to(ROOT)} and {REPORT_PATH.relative_to(ROOT)}',
          flush=True)
    return summary


# ---------------------------------------------------------------------------
# KD cache builder


POOL_NAMES = ('hiertext', 'textocr', 'real_natural', 'real_meter',
              'industrial', 'real_train', 'real')


def _pool_manifest_rows(pool: str, target_steps: int) -> list[dict[str, Any]]:
    """Read built-in train-only pool manifests, returning normalized row dicts."""
    rows: list[dict[str, Any]] = []
    if pool in ('hiertext', 'real_train', 'real'):
        for line in (ROOT / 'out/v05/train.jsonl').open(encoding='utf-8'):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get('split') != 'train':
                continue
            path = f'out/v05/train/{row["id"]}.png'
            rows.append({
                'key': f'hiertext:{row["id"]}', 'path': path,
                'text': row['text'], 'source': 'hiertext',
            })
    if pool in ('textocr', 'real_train', 'real'):
        scenes = [json.loads(line) for line in
                  (ROOT / 'out/data/scenes.jsonl').open(encoding='utf-8')
                  if line.strip()]
        train = [row for row in scenes if row.get('split') == 'train']
        train4 = [row['id'] for row in train if row['id'].startswith('scene-train4-')]
        hold = set(train4[:1500])
        for row in train:
            if row['id'] in hold:
                continue
            path = str(Path('out/data') / row['path'])
            rows.append({
                'key': f'textocr:{row["id"]}', 'path': path,
                'text': row['text'], 'source': 'textocr',
            })
    if pool in ('real_natural', 'real_meter', 'real_train', 'real'):
        for line in (ROOT / 'out/v06-r2/real-train.jsonl').open(encoding='utf-8'):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get('split') != 'train':
                continue
            group = row.get('group', 'natural')
            if pool == 'real_natural' and group == 'meter':
                continue
            if pool == 'real_meter' and group != 'meter':
                continue
            source = 'real_meter' if group == 'meter' else 'real_natural'
            rows.append({
                'key': f'{source}:{row["path"]}', 'path': row['path'],
                'text': row['text'], 'source': source,
            })
    if pool in ('industrial', 'real_train', 'real'):
        for line in (ROOT / 'out/v06-r2/input12/industrial-train.jsonl').open(
                encoding='utf-8'):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get('split') != 'train':
                continue
            rows.append({
                'key': f'industrial:{row["path"]}', 'path': row['path'],
                'text': row['text'], 'source': 'industrial',
            })
    return rows


def load_manifest_rows(path: Path) -> list[dict[str, Any]]:
    """Load a custom JSONL manifest while rejecting blind/eval sources."""
    low = str(path).lower()
    for marker in ('captcha_ext_eval', 'ext_cal', 'blind', 'public_captcha'):
        if marker in low:
            raise ValueError(f'refusing manifest containing forbidden evaluation data: {path}')
    rows = []
    for line in path.open(encoding='utf-8'):
        if not line.strip():
            continue
        row = json.loads(line)
        relative = str(row['path'])
        assert_allowed_path(relative)
        if 'split' in row and row['split'] != 'train':
            continue
        source = str(row.get('source') or row.get('pool') or path.stem)
        key = str(row.get('id') or row.get('key') or relative)
        rows.append({
            'key': key,
            'path': relative,
            'text': row['text'],
            'source': source,
        })
    return rows


def eligible_label(text: str, target_steps: int) -> bool:
    """CTC eligibility: alphabet-only and length + repeats <= time steps."""
    if not isinstance(text, str) or not text:
        return False
    if any(char not in ALPHABET for char in text):
        return False
    repeats = sum(a == b for a, b in zip(text, text[1:]))
    return len(text) + repeats <= int(target_steps)


def select_build_rows(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Resolve manifests/pools, filter eligibility and apply --limit."""
    raw_rows: list[dict[str, Any]] = []
    if args.manifest:
        for manifest in args.manifest:
            raw_rows.extend(load_manifest_rows(Path(manifest)))
    if args.pool:
        for pool in args.pool:
            if pool not in POOL_NAMES:
                raise ValueError(f'unknown pool {pool!r}; choose from {POOL_NAMES}')
            raw_rows.extend(_pool_manifest_rows(pool, args.target_steps))
    if not args.manifest and not args.pool:
        raise ValueError('specify at least one --manifest or --pool')
    if not raw_rows:
        raise RuntimeError('no rows found in selected manifests/pools')

    selected = []
    seen_keys = set()
    stats = {
        'raw_rows': len(raw_rows),
        'duplicate_keys': 0,
        'invalid_label': 0,
        'too_long_for_steps': 0,
        'missing_file': 0,
        'selected': 0,
    }
    for row in raw_rows:
        key = str(row['key'])
        if key in seen_keys:
            stats['duplicate_keys'] += 1
            continue
        seen_keys.add(key)
        text = row.get('text')
        if not isinstance(text, str) or not text or any(
                char not in ALPHABET for char in text):
            stats['invalid_label'] += 1
            continue
        repeats = sum(a == b for a, b in zip(text, text[1:]))
        if len(text) + repeats > args.target_steps:
            stats['too_long_for_steps'] += 1
            continue
        relative = str(row['path'])
        assert_allowed_path(relative)
        absolute = Path(relative)
        if not absolute.is_absolute():
            absolute = ROOT / absolute
        if not absolute.is_file():
            stats['missing_file'] += 1
            continue
        selected.append({
            'key': key,
            'path': str(absolute.relative_to(ROOT))
            if absolute.is_relative_to(ROOT) else str(absolute),
            'text': text,
            'source': str(row.get('source', 'unknown')),
        })
        if args.limit and len(selected) >= args.limit:
            break
    if not selected:
        raise RuntimeError(f'no eligible rows selected: {stats}')
    stats['selected'] = len(selected)
    return selected, stats


def cache_config(args: argparse.Namespace, vocab_order: list[int]) -> dict[str, Any]:
    return {
        'version': 1,
        'teacher': {
            'repo': REPO,
            'commit': COMMIT,
            'license': LICENSE,
            'model_file': 'inference.onnx',
            'model_sha256': FILES['inference.onnx']['sha256'],
        },
        'num_classes': NUM_CLASSES,
        'vocab_order': vocab_order,
        'top_k': int(args.top_k),
        'target_steps': int(args.target_steps),
        'teacher_input': {
            'height': HEIGHT,
            'width': int(args.teacher_width),
            'pad_mode': 'replicate',
            'stretch': 1.0,
            'resize': 'train/online_synth.py:resize_line',
            'normalize': 'x/127.5 - 1',
            'channel_order': 'BGR',
        },
        'shard_size': int(args.shard_size),
    }


def load_manifest(cache_dir: Path) -> list[dict[str, Any]]:
    path = cache_dir / 'manifest.jsonl'
    if not path.exists():
        return []
    rows = []
    for line in path.open(encoding='utf-8'):
        if line.strip():
            rows.append(json.loads(line))
    return rows


def append_manifest(cache_dir: Path, entries: list[dict[str, Any]]) -> None:
    path = cache_dir / 'manifest.jsonl'
    with path.open('a', encoding='utf-8') as stream:
        for entry in entries:
            stream.write(json.dumps(entry, ensure_ascii=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def verify_cache(cache_dir: Path) -> dict[str, Any]:
    """Read back the entire cache and validate shapes, dtypes and row sums."""
    config = json.loads((cache_dir / 'meta.json').read_text(encoding='utf-8'))
    manifest = load_manifest(cache_dir)
    shard_rows: dict[str, list[dict[str, Any]]] = {}
    for entry in manifest:
        shard_rows.setdefault(entry['shard'], []).append(entry)
    shards_dir = cache_dir / 'shards'
    max_row_sum_deviation = 0.0
    max_abs_prob = 0.0
    shapes = []
    rows_checked = 0
    for shard_name, entries in sorted(shard_rows.items()):
        with np.load(shards_dir / shard_name) as archive:
            indices = archive['indices']
            values = archive['values']
            keys = archive['keys']
        expected_shape = (len(entries), config['target_steps'], config['top_k'])
        if indices.shape != expected_shape or values.shape != expected_shape:
            raise ValueError(
                f'{shard_name}: shape {(indices.shape, values.shape)} '
                f'!= expected {expected_shape}')
        if indices.dtype != np.uint8 or values.dtype != np.float16:
            raise ValueError(
                f'{shard_name}: dtypes {indices.dtype}, {values.dtype}')
        if [str(key) for key in keys] != [entry['key'] for entry in entries]:
            raise ValueError(f'{shard_name}: keys do not match manifest')
        if indices.size == 0 or int(indices.max()) >= config['num_classes']:
            raise ValueError(f'{shard_name}: index out of range')
        if not np.isfinite(values.astype(np.float32)).all() or (values < 0).any():
            raise ValueError(f'{shard_name}: invalid packed values')
        dense = unpack_topk(
            torch.from_numpy(indices), torch.from_numpy(values),
            num_classes=config['num_classes'])
        row_sums = dense.sum(dim=-1)
        deviation = float((row_sums - 1.0).abs().max())
        max_row_sum_deviation = max(max_row_sum_deviation, deviation)
        max_abs_prob = max(max_abs_prob, float(dense.max()))
        rows_checked += len(entries)
        shapes.append(list(indices.shape))
    return {
        'cache_dir': str(cache_dir.relative_to(ROOT))
        if cache_dir.is_relative_to(ROOT) else str(cache_dir),
        'shards': len(shard_rows),
        'rows': rows_checked,
        'manifest_rows': len(manifest),
        'shapes': shapes[:8],
        'target_steps': config['target_steps'],
        'top_k': config['top_k'],
        'num_classes': config['num_classes'],
        'max_row_sum_deviation_unpacked': max_row_sum_deviation,
        'max_probability_unpacked': max_abs_prob,
        'all_nonnegative_and_sum_one': max_row_sum_deviation < 1e-5,
    }


def _write_shard(cache_dir: Path, shard_index: int,
                 batch_rows: list[dict[str, Any]],
                 index_chunks: list[np.ndarray],
                 value_chunks: list[np.ndarray],
                 teacher_preds: list[str]) -> tuple[str, bool]:
    """Atomically save one shard and verify byte-level array round-trip."""
    if len(teacher_preds) != len(batch_rows):
        raise ValueError('teacher_preds length mismatch')
    shards_dir = cache_dir / 'shards'
    shards_dir.mkdir(parents=True, exist_ok=True)
    shard_name = f'shard_{shard_index:06d}.npz'
    destination = shards_dir / shard_name
    temporary = shards_dir / f'shard_{shard_index:06d}.tmp.npz'
    indices = np.concatenate(index_chunks, axis=0).astype(np.uint8, copy=False)
    values = np.concatenate(value_chunks, axis=0).astype(np.float16, copy=False)
    keys = np.array([row['key'] for row in batch_rows])
    np.savez(temporary, indices=indices, values=values, keys=keys)
    temporary.replace(destination)
    with np.load(destination) as archive:
        arrays_equal = (
            np.array_equal(archive['indices'], indices)
            and np.array_equal(archive['values'], values)
            and [str(key) for key in archive['keys']] == list(keys)
        )
    if not arrays_equal:
        raise RuntimeError(f'{shard_name}: read-back mismatch after write')
    entries = [{
        'key': row['key'],
        'path': row['path'],
        'label': row['text'],
        'text': row['text'],
        'source': row['source'],
        'teacher_pred': teacher_preds[index],
        'teacher_match': teacher_preds[index] == row['text'],
        'shard': shard_name,
        'row': index,
        'index': index,
    } for index, row in enumerate(batch_rows)]
    append_manifest(cache_dir, entries)
    return shard_name, arrays_equal


_BUILD_WORKER: dict[str, Any] = {}


def _init_build_worker(threads: int, teacher_width: int, target_steps: int,
                       top_k: int, vocab_order: list[int],
                       model_dir: str, disable_spinning: bool) -> None:
    """Initialise one build worker with an isolated ORT session."""
    torch.set_num_threads(1)
    session = create_session(
        Path(model_dir), threads=threads, disable_spinning=disable_spinning)
    _BUILD_WORKER.update({
        'session': session,
        'input_name': session.get_inputs()[0].name,
        'teacher_width': int(teacher_width),
        'target_steps': int(target_steps),
        'top_k': int(top_k),
        'vocab_order': vocab_order,
    })


def _process_build_chunk(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Run one chunk of rows with single-image teacher inference."""
    session = _BUILD_WORKER['session']
    input_name = _BUILD_WORKER['input_name']
    width = _BUILD_WORKER['teacher_width']
    target_steps = _BUILD_WORKER['target_steps']
    top_k = _BUILD_WORKER['top_k']
    vocab_order = _BUILD_WORKER['vocab_order']

    outputs = []
    for row in rows:
        image = read_bgr(ROOT / row['path'])
        batch = preprocess_batch([image], width=width, height=HEIGHT)
        outputs.append(session.run(None, {input_name: batch})[0])
    output = np.concatenate(outputs, axis=0)
    tensor = torch.from_numpy(np.ascontiguousarray(output))
    dense = align_sequence_length(
        project_vocab_probs(tensor, vocab_order), target_steps)
    indices, values = pack_topk(dense, k=top_k)
    reconstructed = unpack_topk(indices, values, num_classes=NUM_CLASSES)

    diff = (dense - reconstructed).abs()
    kl = (
        dense.clamp_min(1e-8)
        * (torch.log(dense.clamp_min(1e-8))
           - torch.log(reconstructed.clamp_min(1e-8)))
    ).sum(dim=-1)
    tokens = dense.argmax(dim=-1).tolist()
    preds = [decode_ctc_63(list(sample_tokens)) for sample_tokens in tokens]
    return {
        'indices': indices.to(torch.uint8).numpy(),
        'values': values.to(torch.float16).numpy(),
        'preds': preds,
        'diff_abs_sum': float(diff.sum()),
        'diff_numel': diff.numel(),
        'max_abs_error': float(diff.max()),
        'max_row_sum_dev': float(
            (reconstructed.sum(dim=-1) - 1.0).abs().max()),
        'kl_sum': float(kl.sum()),
        'kl_count': kl.numel(),
    }


def run_build(args: argparse.Namespace) -> dict[str, Any]:
    """Build or resume a top-k KD cache from the pinned teacher."""
    cache_dir = Path(args.out)
    if not cache_dir.is_absolute():
        cache_dir = ROOT / cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)

    checked = check_teacher(probe=False, threads=args.threads)
    vocab = checked['vocab']
    vocab_order = vocab['vocab_order']
    workers = int(getattr(args, 'workers', 1))
    disable_spinning = bool(getattr(args, 'disable_spinning', False))

    selected_rows, prep_stats = select_build_rows(args)
    config = cache_config(args, vocab_order)
    meta_path = cache_dir / 'meta.json'
    manifest_path = cache_dir / 'manifest.jsonl'
    if args.resume:
        if meta_path.exists():
            existing = json.loads(meta_path.read_text(encoding='utf-8'))
            for key in ('teacher', 'num_classes', 'vocab_order', 'top_k',
                        'target_steps', 'teacher_input'):
                if existing.get(key) != config.get(key):
                    raise ValueError(
                        f'resume cache config mismatch for {key}: '
                        f'{existing.get(key)} != {config.get(key)}')
            config = existing
        else:
            meta_path.write_text(
                json.dumps(config, ensure_ascii=False, indent=2) + '\n',
                encoding='utf-8')
    else:
        if manifest_path.exists() and manifest_path.stat().st_size > 0:
            raise ValueError(
                f'{cache_dir} already has cached rows; pass --resume or use a new --out')
        meta_path.write_text(
            json.dumps(config, ensure_ascii=False, indent=2) + '\n',
            encoding='utf-8')
        if manifest_path.exists():
            manifest_path.unlink()

    existing_manifest = load_manifest(cache_dir)
    if args.resume and existing_manifest:
        verify_cache(cache_dir)
    done_keys = {entry['key'] for entry in existing_manifest}
    todo = [row for row in selected_rows if row['key'] not in done_keys]
    print(
        f'selected={len(selected_rows)} already_cached={len(done_keys)} todo={len(todo)} '
        f'workers={workers} prep={prep_stats}', flush=True)

    shards_dir = cache_dir / 'shards'
    existing_shards = sorted(shards_dir.glob('shard_*.npz')) if shards_dir.exists() else []
    next_shard = 0
    for path in existing_shards:
        try:
            next_shard = max(next_shard, int(path.stem.split('_')[1]) + 1)
        except (IndexError, ValueError):
            next_shard = max(next_shard, len(existing_shards))

    pending_rows: list[dict[str, Any]] = []
    pending_indices: list[np.ndarray] = []
    pending_values: list[np.ndarray] = []
    pending_preds: list[str] = []
    diff_abs_sum = 0.0
    diff_numel = 0
    max_abs_error = 0.0
    kl_sum = 0.0
    kl_count = 0
    max_row_sum_dev = 0.0
    readback_all_equal = True
    written_rows = 0

    def flush_pending() -> None:
        nonlocal next_shard, pending_rows, pending_indices, pending_values
        nonlocal pending_preds, readback_all_equal
        if not pending_rows:
            return
        _, equal = _write_shard(
            cache_dir, next_shard, pending_rows, pending_indices, pending_values,
            pending_preds)
        readback_all_equal = readback_all_equal and equal
        next_shard += 1
        pending_rows = []
        pending_indices = []
        pending_values = []
        pending_preds = []

    start_time = time.perf_counter()
    if workers > 1 and todo:
        from concurrent.futures import ProcessPoolExecutor
        chunk_size = max(int(args.shard_size), 1)
        chunks = [todo[start:start + chunk_size]
                  for start in range(0, len(todo), chunk_size)]
        processed = 0
        with ProcessPoolExecutor(
                max_workers=workers,
                initializer=_init_build_worker,
                initargs=(int(args.threads), int(args.teacher_width),
                          int(args.target_steps), int(args.top_k), vocab_order,
                          str(TEACHER_DIR), disable_spinning)) as executor:
            for chunk_rows, result in zip(
                    chunks, executor.map(_process_build_chunk, chunks)):
                diff_abs_sum += result['diff_abs_sum']
                diff_numel += result['diff_numel']
                max_abs_error = max(max_abs_error, result['max_abs_error'])
                max_row_sum_dev = max(
                    max_row_sum_dev, result['max_row_sum_dev'])
                kl_sum += result['kl_sum']
                kl_count += result['kl_count']

                pending_rows.extend(chunk_rows)
                pending_indices.append(result['indices'])
                pending_values.append(result['values'])
                pending_preds.extend(result['preds'])
                written_rows += len(chunk_rows)
                processed += len(chunk_rows)
                if len(pending_rows) >= int(args.shard_size):
                    flush_pending()
                if processed == len(todo) or processed % (
                        chunk_size * 10) == 0:
                    elapsed = time.perf_counter() - start_time
                    print(
                        f'progress={processed}/{len(todo)} elapsed_s={elapsed:.1f} '
                        f'ips={processed / elapsed:.1f}', flush=True)
        flush_pending()
    elif todo:
        session = create_session(
            threads=args.threads, disable_spinning=disable_spinning)
        batch_size = int(args.batch_size)
        for start in range(0, len(todo), batch_size):
            batch_rows = todo[start:start + batch_size]
            images = [read_bgr(ROOT / row['path']) for row in batch_rows]
            batch = preprocess_batch(
                images, width=int(args.teacher_width), height=HEIGHT)
            output = session.run(
                None, {session.get_inputs()[0].name: batch})[0]
            tensor = torch.from_numpy(np.ascontiguousarray(output))
            dense = align_sequence_length(
                project_vocab_probs(tensor, vocab_order), int(args.target_steps))
            indices, values = pack_topk(dense, k=int(args.top_k))
            reconstructed = unpack_topk(
                indices, values, num_classes=NUM_CLASSES)

            diff = (dense - reconstructed).abs()
            diff_abs_sum += float(diff.sum())
            diff_numel += diff.numel()
            max_abs_error = max(max_abs_error, float(diff.max()))
            max_row_sum_dev = max(
                max_row_sum_dev,
                float((reconstructed.sum(dim=-1) - 1.0).abs().max()))
            kl = (
                dense.clamp_min(1e-8)
                * (torch.log(dense.clamp_min(1e-8))
                   - torch.log(reconstructed.clamp_min(1e-8)))
            ).sum(dim=-1)
            kl_sum += float(kl.sum())
            kl_count += kl.numel()
            tokens = dense.argmax(dim=-1).tolist()
            preds = [decode_ctc_63(list(sample_tokens))
                     for sample_tokens in tokens]

            pending_rows.extend(batch_rows)
            pending_indices.append(indices.to(torch.uint8).numpy())
            pending_values.append(values.to(torch.float16).numpy())
            pending_preds.extend(preds)
            written_rows += len(batch_rows)
            if len(pending_rows) >= int(args.shard_size):
                flush_pending()
        flush_pending()

    readback = verify_cache(cache_dir)
    validation = {
        'cache_dir': str(cache_dir.relative_to(ROOT))
        if cache_dir.is_relative_to(ROOT) else str(cache_dir),
        'config': {
            'teacher': config['teacher'],
            'target_steps': config['target_steps'],
            'top_k': config['top_k'],
            'num_classes': config['num_classes'],
            'teacher_input': config['teacher_input'],
        },
        'selection': prep_stats,
        'new_rows_this_run': written_rows,
        'total_rows': len(existing_manifest) + written_rows,
        'elapsed_s': round(time.perf_counter() - start_time, 3),
        'reconstruction_error': {
            'max_abs': max_abs_error,
            'mean_abs': diff_abs_sum / diff_numel if diff_numel else None,
            'max_row_sum_deviation': max_row_sum_dev,
            'mean_kl_dense_to_unpacked': kl_sum / kl_count if kl_count else None,
        },
        'write_readback_arrays_equal': readback_all_equal,
        'readback': readback,
    }
    validation_path = cache_dir / 'validation.json'
    if written_rows or not validation_path.exists():
        validation_path.write_text(
            json.dumps(validation, ensure_ascii=False, indent=2) + '\n',
            encoding='utf-8')
    print(json.dumps(validation, ensure_ascii=False, indent=2), flush=True)
    return validation


# ---------------------------------------------------------------------------
# CLI


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='command', required=True)

    benchmark = subparsers.add_parser(
        'benchmark', help='Verify teacher and benchmark dev/cal subsets')
    benchmark.add_argument('--threads', type=int, default=0)
    benchmark.add_argument('--teacher-batch-size', type=int, default=1)
    benchmark.add_argument('--student-batch-size', type=int, default=64)
    benchmark.add_argument('--teacher-widths', default='224,320')

    build = subparsers.add_parser(
        'build', help='Build/resume a top-k teacher probability cache')
    build.add_argument('--manifest', action='append', default=[])
    build.add_argument('--pool', action='append', default=[], choices=POOL_NAMES)
    build.add_argument('--out', default=str(DEFAULT_OUTPUT))
    build.add_argument('--batch-size', type=int, default=4)
    build.add_argument('--top-k', type=int, default=8)
    build.add_argument('--target-steps', type=int, default=28)
    build.add_argument('--teacher-width', type=int, default=OFFICIAL_WIDTH)
    build.add_argument('--shard-size', type=int, default=512)
    build.add_argument('--threads', type=int, default=0)
    build.add_argument('--workers', type=int, default=1)
    build.add_argument('--disable-spinning', action='store_true')
    build.add_argument('--resume', action='store_true')
    build.add_argument('--limit', type=int, default=0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.command == 'benchmark':
        if args.teacher_batch_size < 1 or args.student_batch_size < 1:
            raise SystemExit('batch sizes must be positive')
        run_benchmark(args)
    elif args.command == 'build':
        if args.batch_size < 1:
            raise SystemExit('--batch-size must be positive')
        if args.top_k < 1 or args.top_k > NUM_CLASSES:
            raise SystemExit('--top-k must be in [1, 63]')
        if args.target_steps < 1:
            raise SystemExit('--target-steps must be positive')
        if args.workers < 1:
            raise SystemExit('--workers must be positive')
        if args.limit < 0:
            raise SystemExit('--limit must be >= 0')
        run_build(args)
    else:  # pragma: no cover
        raise SystemExit(f'unknown command {args.command}')


if __name__ == '__main__':
    main()
