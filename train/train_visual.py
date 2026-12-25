"""Phase 2 visual-only training pipeline (fully reproducible, train-split only).

Reads only the approved train shards, mixes online synthetic samples and
degraded real crops, trains all parameters on MPS (CPU CTC fallback),
maintains an EMA shadow weight, and evaluates pure visual greedy decoding
without any word-frequency or multi-view reranking.

All generated data and checkpoints stay under ``out/``.
"""

from __future__ import annotations

import argparse
import collections
import itertools
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _path in (str(HERE), str(ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from backbone import ALPHABET, Reader
from online_synth import (RENDER_MODES, TEXT_MODES, degrade_real, discover_fonts,
                          render_sample, resize_line, sample_text)
from tools.evaluate import detailed


# ---------------------------------------------------------------------------
# CTC / input helpers


def ctc_limit(width: int) -> int:
    return width // 8


def eligible_text(text: str, width: int) -> bool:
    """CTC requires len(label) + adjacent repeats <= output time steps."""
    if not text or any(ch not in ALPHABET for ch in text):
        return False
    repeats = sum(a == b for a, b in zip(text, text[1:]))
    return len(text) + repeats <= ctc_limit(width)


def decode(tokens) -> str:
    return ''.join(ALPHABET[c - 1] for c, _ in itertools.groupby(tokens) if c)


def to_input(img_bgr: np.ndarray, width: int, height: int, stretch: float,
             pad_mode: str) -> np.ndarray:
    """BGR uint8 image -> normalized CHW float32 matching reader.cpp."""
    image = np.asarray(img_bgr)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 4:
        image = image[:, :, :3]
    h, w = image.shape[:2]
    out = resize_line(image, width, height, stretch=stretch, pad_mode=pad_mode)
    out = out.astype(np.float32) / 127.5 - 1.0
    if pad_mode == 'zero':
        # resize_line fills 128 for the explicit zero-pad compatibility check;
        # reader.cpp and train/general.py use exact normalized 0.0 padding.
        size = max(12, min(width, round(w * height * stretch / h)))
        size = max(1, min(width, size))
        out[:, size:] = 0.0
    return np.ascontiguousarray(out.transpose(2, 0, 1))


# ---------------------------------------------------------------------------
# Strictly train-only shards


def load_train_pools(width: int):
    hier = []
    with (ROOT / 'out/v05/train.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            if row.get('split') != 'train':
                continue
            hier.append((ROOT / 'out/v05/train' / f"{row['id']}.png", row['text']))

    scenes_train = []
    with (ROOT / 'out/data/scenes.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            if row.get('split') == 'train':
                scenes_train.append(row)
    # Match train/general.py: exclude the first 1500 scene-train4-* rows in file order.
    train4_ids = [row['id'] for row in scenes_train if row['id'].startswith('scene-train4-')]
    hold_ids = set(train4_ids[:1500])
    textocr = [(ROOT / 'out/data' / row['path'], row['text'])
               for row in scenes_train if row['id'] not in hold_ids]

    real_natural, real_meter = [], []
    with (ROOT / 'out/v06-r2/real-train.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            if row.get('split') != 'train':
                continue
            item = (ROOT / row['path'], row['text'])
            if row.get('group') == 'meter':
                real_meter.append(item)
            else:
                real_natural.append(item)
    real = real_natural + real_meter * 4

    industrial = []
    with (ROOT / 'out/v06-r2/input12/industrial-train.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            if row.get('split') != 'train':
                continue
            industrial.append((ROOT / row['path'], row['text']))

    raw_pools = {
        'hiertext': hier,
        'textocr': textocr,
        'real_natural': real_natural,
        'real_meter_x4': real_meter * 4,
        'industrial': industrial,
    }
    combined = hier + textocr + real + industrial
    filtered = [(path, text) for path, text in combined if eligible_text(text, width)]
    stats = {
        'width': width,
        'ctc_steps': ctc_limit(width),
        'raw_counts': {k: len(v) for k, v in raw_pools.items()},
        'eligible_combined': len(filtered),
        'eligible_counts': {
            'hiertext': sum(eligible_text(t, width) for _, t in hier),
            'textocr': sum(eligible_text(t, width) for _, t in textocr),
            'real_natural': sum(eligible_text(t, width) for _, t in real_natural),
            'real_meter_x4': sum(eligible_text(t, width) for _, t in real_meter * 4),
            'industrial': sum(eligible_text(t, width) for _, t in industrial),
        },
    }
    if not filtered:
        raise RuntimeError('no eligible real training samples')
    return filtered, stats


# ---------------------------------------------------------------------------
# Online mixed data stream


class OnlineDataset(IterableDataset):
    def __init__(self, real_pool, fonts, *, width, height, pad_mode, stretch,
                 synth_ratio, degrade_real_prob, seed):
        self.real_pool = real_pool
        self.fonts = fonts
        self.width = width
        self.height = height
        self.pad_mode = pad_mode
        self.stretch = stretch
        self.synth_ratio = synth_ratio
        self.degrade_real_prob = degrade_real_prob
        self.seed = seed

    def __iter__(self):
        info = get_worker_info()
        worker_id = info.id if info is not None else 0
        rng = random.Random(self.seed * 1000003 + worker_id * 7919 + 17)
        pool = self.real_pool
        pool_len = len(pool)
        while True:
            if rng.random() < self.synth_ratio:
                text = sample_text(rng)
                if not eligible_text(text, self.width):
                    continue
                render_mode = rng.choice(RENDER_MODES)
                image, text, _ = render_sample(rng, self.fonts, mode=render_mode, text=text)
                if not eligible_text(text, self.width):
                    continue
            else:
                path, text = pool[rng.randrange(pool_len)]
                if not eligible_text(text, self.width):
                    continue
                image = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if image is None:
                    continue
                if rng.random() < self.degrade_real_prob:
                    image = degrade_real(image, rng)
            tensor = to_input(image, self.width, self.height, self.stretch, self.pad_mode)
            labels = torch.tensor([ALPHABET.index(ch) + 1 for ch in text], dtype=torch.long)
            yield torch.from_numpy(tensor), labels


def collate_batch(batch):
    images = torch.stack([item[0] for item in batch])
    targets = torch.cat([item[1] for item in batch])
    target_lengths = torch.tensor([len(item[1]) for item in batch], dtype=torch.long)
    return images, targets, target_lengths


# ---------------------------------------------------------------------------
# Evaluation sets (dev only, no word frequency, single view greedy)


def ensure_synth_dev(fonts):
    cache = ROOT / 'out/v07/synth_dev'
    manifest = cache / 'manifest.jsonl'
    if manifest.exists():
        try:
            rows = [json.loads(line) for line in manifest.read_text().splitlines() if line]
            if len(rows) == 900 and all((ROOT / row['path']).exists() for row in rows):
                return rows
        except (ValueError, KeyError):
            pass
    cache.mkdir(parents=True, exist_ok=True)
    rng = random.Random(702)
    rows = []
    for render_mode in RENDER_MODES:
        for index in range(300):
            text_mode = TEXT_MODES[index % len(TEXT_MODES)]
            text = sample_text(rng, mode=text_mode)
            image, text, _ = render_sample(rng, fonts, mode=render_mode, text=text)
            rel = f'out/v07/synth_dev/{render_mode}_{index:03d}.png'
            target = ROOT / rel
            if not cv2.imwrite(str(target), image):
                raise RuntimeError(f'failed to write {target}')
            rows.append({
                'id': f'synth_dev:{render_mode}:{index:03d}',
                'path': rel,
                'text': text,
                'render_mode': render_mode,
                'text_mode': text_mode,
            })
    manifest.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    return rows


def load_eval_records(fonts):
    records = []

    dev_rows = []
    with (ROOT / 'out/v05/train.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            if row.get('split') == 'dev':
                dev_rows.append(row)
    rng = random.Random(701)
    hier_dev = rng.sample(dev_rows, 1000)
    for row in hier_dev:
        records.append({
            'id': f"hiertext_dev:{row['id']}",
            'path': ROOT / 'out/v05/train' / f"{row['id']}.png",
            'text': row['text'],
            'groups': ['hiertext_dev'],
        })

    real_dev = []
    with (ROOT / 'out/v06-r2/real-dev.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            if row.get('split') != 'dev':
                raise ValueError('unexpected non-dev row in real-dev.jsonl')
            real_dev.append(row)
    for index, row in enumerate(real_dev):
        group = row.get('group', 'unknown')
        records.append({
            'id': f'real_dev:{index}',
            'path': ROOT / row['path'],
            'text': row['text'],
            'groups': [f'real_dev/{group}', 'real_dev/all'],
        })

    for row in ensure_synth_dev(fonts):
        render_mode = row['render_mode']
        records.append({
            'id': row['id'],
            'path': ROOT / row['path'],
            'text': row['text'],
            'groups': [f'synth_dev/{render_mode}', 'synth_dev/all'],
        })
    return records


GROUP_ORDER = (
    'hiertext_dev',
    'real_dev/all',
    'real_dev/natural',
    'real_dev/axis',
    'real_dev/meter',
    'synth_dev/all',
    'synth_dev/clean_varied',
    'synth_dev/scene_degraded',
    'synth_dev/distorted_captcha',
)


def evaluate_model(model, records, width, height, stretch, pad_mode, device,
                   batch_size=256):
    model.eval()
    predictions = {}
    with torch.no_grad():
        for start in range(0, len(records), batch_size):
            chunk = records[start:start + batch_size]
            tensors = []
            for record in chunk:
                image = cv2.imread(str(record['path']), cv2.IMREAD_COLOR)
                if image is None:
                    raise RuntimeError(f"cannot read {record['path']}")
                tensors.append(to_input(image, width, height, stretch, pad_mode))
            x = torch.from_numpy(np.stack(tensors)).to(device)
            logits = model(x)
            tokens = logits.argmax(-1).cpu().tolist()
            for record, row_tokens in zip(chunk, tokens):
                predictions[record['id']] = decode(row_tokens)

    references = collections.defaultdict(dict)
    outputs = collections.defaultdict(dict)
    for record in records:
        prediction = predictions[record['id']]
        for group in record['groups']:
            references[group][record['id']] = record['text']
            outputs[group][record['id']] = prediction

    ordered = [g for g in GROUP_ORDER if g in references]
    ordered += sorted(g for g in references if g not in GROUP_ORDER)
    results = {}
    for group in ordered:
        report = detailed(references[group], outputs[group])
        results[group] = {
            'samples': report['samples'],
            'EM': report['exact_match'],
            'EM_CI': report['exact_match_ci'],
            'case_only_errors': report['case_only_errors'],
            'CER': report['cer'],
            'rejected': report['rejected'],
        }
    return results


def print_metrics_table(label, results):
    print(f'== {label} ==', flush=True)
    print(f"{'group':<30}{'N':>6}{'EM':>9}{'EM_CI':>9}{'case':>7}{'CER':>9}")
    for group, metrics in results.items():
        print(f"{group:<30}{metrics['samples']:>6d}{metrics['EM']:>9.4f}"
              f"{metrics['EM_CI']:>9.4f}{metrics['case_only_errors']:>7d}"
              f"{metrics['CER']:>9.4f}", flush=True)


# ---------------------------------------------------------------------------
# Optimisation helpers


def detect_mps_ctc(device: str) -> bool:
    if device != 'mps':
        return False
    try:
        log_probs = torch.randn(8, 1, len(ALPHABET) + 1, device=device,
                                requires_grad=True).log_softmax(2)
        targets = torch.tensor([1, 2], dtype=torch.long, device=device)
        input_lengths = torch.tensor([8], dtype=torch.long, device=device)
        target_lengths = torch.tensor([2], dtype=torch.long, device=device)
        loss = nn.CTCLoss()(log_probs, targets, input_lengths, target_lengths)
        loss.backward()
        return bool(torch.isfinite(loss).item())
    except Exception:
        return False


class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        decay = self.decay
        for key, value in model.state_dict().items():
            shadow = self.shadow[key]
            if value.is_floating_point():
                shadow.mul_(decay).add_(value.detach(), alpha=1.0 - decay)
            else:
                shadow.copy_(value)


def cpu_state(state):
    return {k: (v.detach().cpu() if torch.is_tensor(v) else v)
            for k, v in state.items()}


def save_state(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cpu_state(state), path)


def resolve_init(name: str, height: int):
    model = Reader(height)
    if name and name != 'pretrained':
        path = Path(name)
        if not path.exists():
            for base in ('out/v05', 'out/v06', 'out/v06-r2', 'out/v07'):
                candidate = ROOT / base / name
                if candidate.exists():
                    path = candidate
                    break
        if not path.exists():
            raise FileNotFoundError(f'init checkpoint not found: {name}')
        state = torch.load(path, map_location='cpu', weights_only=True)
        model.load_state_dict(state)
        return model, str(path)
    return model, 'pretrained'


def memory_bytes(device: str):
    if device == 'mps':
        return (torch.mps.current_allocated_memory(),
                torch.mps.driver_allocated_memory())
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == 'darwin':
        rss *= 1
    else:
        rss *= 1024
    return rss, rss


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--init', default='pretrained',
                        help="checkpoint path/name or 'pretrained'")
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--eval-every', type=int, default=500)
    parser.add_argument('--out-dir', type=Path, default=Path('out/v07/train_visual'))
    parser.add_argument('--eval-only', action='store_true')
    parser.add_argument('--synth-ratio', type=float, default=0.45)
    parser.add_argument('--degrade-real-prob', type=float, default=0.50)
    parser.add_argument('--width', type=int, default=192)
    parser.add_argument('--height', type=int, default=32)
    parser.add_argument('--pad-mode', choices=('replicate', 'zero'), default='replicate')
    parser.add_argument('--stretch', type=float, default=1.0)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=2027)
    parser.add_argument('--ema-decay', type=float, default=0.999)
    parser.add_argument('--eval-batch', type=int, default=256)
    parser.add_argument('--device', choices=('auto', 'mps', 'cpu'), default='auto')
    args = parser.parse_args(argv)

    if args.width % 8:
        parser.error('--width must be divisible by 8')
    if args.height not in (32, 48):
        parser.error('--height must be 32 or 48')
    if not 0.0 <= args.synth_ratio <= 1.0:
        parser.error('--synth-ratio must lie in [0, 1]')
    if not 0.0 <= args.degrade_real_prob <= 1.0:
        parser.error('--degrade-real-prob must lie in [0, 1]')

    if args.device == 'auto':
        device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    else:
        device = args.device
    if device == 'mps' and not torch.backends.mps.is_available():
        parser.error('MPS is not available')
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    run_started = time.perf_counter()
    fonts = [str(path) for path in discover_fonts()]
    if not fonts:
        raise RuntimeError('no usable training fonts found')
    eval_records = load_eval_records(fonts)

    model, init_name = resolve_init(args.init, args.height)
    model.to(device)
    print(f'device={device} init={init_name} width={args.width} height={args.height} '
          f'pad={args.pad_mode} stretch={args.stretch} fonts={len(fonts)} '
          f'eval_records={len(eval_records)}', flush=True)

    eval_model = Reader(args.height).to(device)
    config = {
        'init': init_name,
        'steps': args.steps,
        'batch_size': args.batch_size,
        'lr': args.lr,
        'eval_every': args.eval_every,
        'synth_ratio': args.synth_ratio,
        'degrade_real_prob': args.degrade_real_prob,
        'width': args.width,
        'height': args.height,
        'pad_mode': args.pad_mode,
        'stretch': args.stretch,
        'workers': args.workers,
        'seed': args.seed,
        'ema_decay': args.ema_decay,
        'device': device,
        'eval_protocol': 'pure visual single-view greedy, no word frequency',
    }

    def run_states(states):
        results = {}
        for label, state in states.items():
            eval_model.load_state_dict(state)
            results[label] = evaluate_model(
                eval_model, eval_records, args.width, args.height, args.stretch,
                args.pad_mode, device, args.eval_batch)
        return results

    if args.eval_only:
        metrics = run_states({'raw': model.state_dict()})
        print_metrics_table('eval-only init', metrics['raw'])
        args.out_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            'config': config,
            'eval_only': True,
            'results': metrics,
            'total_seconds': time.perf_counter() - run_started,
        }
        (args.out_dir / 'metrics.json').write_text(json.dumps(payload, indent=2))
        print(f'wrote {args.out_dir / "metrics.json"}', flush=True)
        return

    real_pool, pool_stats = load_train_pools(args.width)
    print('train pools:', json.dumps(pool_stats), flush=True)
    config['pool_stats'] = pool_stats

    dataset = OnlineDataset(
        real_pool, fonts, width=args.width, height=args.height,
        pad_mode=args.pad_mode, stretch=args.stretch,
        synth_ratio=args.synth_ratio, degrade_real_prob=args.degrade_real_prob,
        seed=args.seed)
    loader_kwargs = dict(batch_size=args.batch_size, num_workers=args.workers,
                         collate_fn=collate_batch, pin_memory=False)
    if args.workers > 0:
        loader_kwargs.update(prefetch_factor=2, persistent_workers=True)
    loader = DataLoader(dataset, **loader_kwargs)

    ctc_on_mps = detect_mps_ctc(device)
    print(f'ctc_device={"mps" if ctc_on_mps else "cpu"}', flush=True)
    config['ctc_on_mps'] = ctc_on_mps
    ctc = nn.CTCLoss()

    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    warmup_steps = max(1, min(500, max(1, args.steps // 20)))
    cosine_steps = max(1, args.steps - warmup_steps)
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.05, end_factor=1.0, total_iters=warmup_steps)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cosine_steps, eta_min=args.lr * 0.02)
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps])
    ema = EMA(model, args.ema_decay)
    config['warmup_steps'] = warmup_steps

    history = []
    memory_samples = []
    peak_alloc = peak_driver = 0
    train_seconds = 0.0
    eval_seconds = 0.0
    log_every = max(1, min(10, max(1, args.steps // 20)))
    window_losses = []

    def record_eval(step, states, loss_values=None):
        nonlocal eval_seconds
        started = time.perf_counter()
        if step == 0 and 'ema' not in states:
            results = run_states({'raw': states['raw']})
            results['ema'] = results['raw']
        else:
            results = run_states(states)
        eval_seconds += time.perf_counter() - started
        entry = {
            'step': step,
            'recent_loss': (sum(loss_values) / len(loss_values)) if loss_values else None,
            'results': results,
            'elapsed_train_seconds': train_seconds,
        }
        history.append(entry)
        for label in results:
            print_metrics_table(f'step {step} [{label}]', results[label])
        args.out_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            'config': config,
            'step': step,
            'history': history,
            'peak_allocated_mb': peak_alloc / 1e6,
            'peak_driver_mb': peak_driver / 1e6,
            'train_seconds': train_seconds,
            'eval_seconds': eval_seconds,
        }
        (args.out_dir / 'metrics.json').write_text(json.dumps(payload, indent=2))

    record_eval(0, {'raw': model.state_dict()})

    loader_iter = iter(loader)
    step_started = time.perf_counter()
    for step in range(1, args.steps + 1):
        iter_started = time.perf_counter()
        images, targets, target_lengths = next(loader_iter)
        images = images.to(device, non_blocking=True)
        logits = model(images)
        if ctc_on_mps:
            log_probs = logits.transpose(0, 1).log_softmax(2)
            input_lengths = torch.full((images.size(0),), logits.size(1),
                                       dtype=torch.long, device=device)
            loss = ctc(log_probs, targets.to(device), input_lengths,
                       target_lengths.to(device))
        else:
            log_probs = logits.cpu().transpose(0, 1).contiguous().log_softmax(2)
            input_lengths = torch.full((images.size(0),), logits.size(1),
                                       dtype=torch.long)
            loss = ctc(log_probs, targets, input_lengths, target_lengths)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0,
                                       error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        ema.update(model)

        loss_value = float(loss.item())
        window_losses.append(loss_value)
        alloc, driver = memory_bytes(device)
        peak_alloc = max(peak_alloc, alloc)
        peak_driver = max(peak_driver, driver)
        train_seconds += time.perf_counter() - iter_started

        if step % log_every == 0 or step == 1 or step == args.steps:
            recent = window_losses[-log_every:]
            elapsed = train_seconds
            rate = step / max(1e-9, elapsed)
            print(f'step {step}/{args.steps} loss {loss_value:.4f} '
                  f'avg_loss {sum(recent)/len(recent):.4f} '
                  f'lr {optimizer.param_groups[0]["lr"]:.3e} '
                  f'{rate:.3f} steps/s '
                  f'mem {alloc/1e6:.1f}MB driver {driver/1e6:.1f}MB', flush=True)
            memory_samples.append({
                'step': step,
                'loss': sum(recent) / len(recent),
                'allocated_mb': alloc / 1e6,
                'driver_mb': driver / 1e6,
                'elapsed_train_seconds': train_seconds,
            })

        if (args.eval_every > 0 and step % args.eval_every == 0) or step == args.steps:
            save_state(args.out_dir / 'last.pt', model.state_dict())
            save_state(args.out_dir / 'ema.pt', ema.shadow)
            record_eval(step, {'raw': model.state_dict(), 'ema': ema.shadow},
                        window_losses[-args.eval_every:] if args.eval_every > 0
                        else window_losses)

    save_state(args.out_dir / 'last.pt', model.state_dict())
    save_state(args.out_dir / 'ema.pt', ema.shadow)
    total_seconds = time.perf_counter() - run_started
    rate = args.steps / max(1e-9, train_seconds)
    payload = {
        'config': config,
        'history': history,
        'memory_samples': memory_samples,
        'peak_allocated_mb': peak_alloc / 1e6,
        'peak_driver_mb': peak_driver / 1e6,
        'train_seconds': train_seconds,
        'eval_seconds': eval_seconds,
        'total_seconds': total_seconds,
        'steps_per_second': rate,
        'estimated_minutes': {
            str(n): n / rate / 60.0 for n in (5000, 10000, 20000)
        },
        'checkpoints': {
            'last': str(args.out_dir / 'last.pt'),
            'ema': str(args.out_dir / 'ema.pt'),
        },
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / 'metrics.json').write_text(json.dumps(payload, indent=2))
    print(f'done steps={args.steps} train={train_seconds:.2f}s '
          f'eval={eval_seconds:.2f}s total={total_seconds:.2f}s '
          f'rate={rate:.3f} steps/s', flush=True)
    for n in (5000, 10000, 20000):
        print(f'estimate {n} steps: {n / rate / 60.0:.1f} min', flush=True)


if __name__ == '__main__':
    main()
