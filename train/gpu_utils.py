"""Reusable GPU training helpers for FeatherOCR.

Extracted from the v0.18 GPU pipeline with zero hardcoded ``out/`` paths so
training scripts can share numerically safe AMP, TF32, initialization,
top-k KD cache loading, and EMA soup utilities.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import torch
from torch import nn

from distill import NUM_CLASSES, unpack_topk


def amp_context(device: torch.device | str, amp: str = 'bf16'):
    """Return an autocast context for CUDA ``bf16`` or a no-op context.

    Loss terms (CTCLoss, CrossEntropy, KL, log_softmax/softmax) should always
    be computed outside this context in ``float32``.
    """
    mode = str(amp).strip().lower()
    if mode == 'none':
        return contextlib.nullcontext()
    if mode != 'bf16':
        raise ValueError(f'unsupported amp mode: {amp!r} (expected "none" or "bf16")')
    dev = torch.device(device)
    if dev.type != 'cuda':
        return contextlib.nullcontext()
    return torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16)


def disable_tf32() -> None:
    """Disable CUDA TF32 so GPU evaluation matches full-precision references."""
    if hasattr(torch.backends, 'cudnn'):
        torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch.backends, 'cuda') and hasattr(torch.backends.cuda, 'matmul'):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch, 'set_float32_matmul_precision'):
        torch.set_float32_matmul_precision('highest')


def init_from_scratch(model: nn.Module) -> None:
    """Initialize Conv/Linear/LayerNorm/BatchNorm weights for scratch training.

    Preserves ``SpatialRectifier.fc2`` zero initialization so the affine STN
    starts from the identity transform.
    """
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, (nn.BatchNorm2d, nn.LayerNorm)):
            if module.weight is not None:
                nn.init.ones_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    stn = getattr(model, 'stn', None)
    if stn is not None and hasattr(stn, 'fc2'):
        with torch.no_grad():
            stn.fc2.weight.zero_()
            if stn.fc2.bias is not None:
                stn.fc2.bias.zero_()


def _extract_state_dict(payload: object) -> dict[str, torch.Tensor]:
    if isinstance(payload, Mapping):
        for key in ('model', 'state_dict', 'ema', 'backbone'):
            inner = payload.get(key)
            if isinstance(inner, Mapping) and inner:
                if all(isinstance(v, torch.Tensor) for v in inner.values()):
                    return {str(k): v for k, v in inner.items()}
        if payload and all(isinstance(v, torch.Tensor) for v in payload.values()):
            return {str(k): v for k, v in payload.items()}
    raise ValueError('checkpoint does not contain a valid tensor state_dict')


def build_ema_soup(
    checkpoints: Sequence[str | Path | Mapping[str, torch.Tensor]],
    weights: Sequence[float] | None = None,
) -> dict[str, torch.Tensor]:
    """Average model state dicts with optional non-negative weights."""
    if not checkpoints:
        raise ValueError('checkpoints must not be empty')
    if weights is None:
        raw_weights = [1.0] * len(checkpoints)
    else:
        if len(weights) != len(checkpoints):
            raise ValueError('weights and checkpoints must have the same length')
        raw_weights = [float(w) for w in weights]
        if any(w < 0 for w in raw_weights):
            raise ValueError('soup weights must be non-negative')
    total = sum(raw_weights)
    if total <= 0:
        raise ValueError('sum of soup weights must be positive')
    norm_weights = [w / total for w in raw_weights]

    states: list[dict[str, torch.Tensor]] = []
    for item in checkpoints:
        if isinstance(item, Mapping):
            states.append(_extract_state_dict(item))
        else:
            loaded = torch.load(Path(item), map_location='cpu', weights_only=True)
            states.append(_extract_state_dict(loaded))

    ref_keys = set(states[0].keys())
    for idx, state in enumerate(states[1:], start=1):
        if set(state.keys()) != ref_keys:
            raise ValueError(f'checkpoint {idx} keys do not match checkpoint 0')

    out: dict[str, torch.Tensor] = {}
    for key, ref in states[0].items():
        for idx, state in enumerate(states[1:], start=1):
            if state[key].shape != ref.shape:
                raise ValueError(
                    f'shape mismatch for {key} at checkpoint {idx}: '
                    f'{tuple(state[key].shape)} vs {tuple(ref.shape)}')
        if ref.is_floating_point():
            acc = torch.zeros_like(ref, dtype=torch.float32)
            for state, w in zip(states, norm_weights, strict=True):
                acc.add_(state[key].to(torch.float32), alpha=w)
            out[key] = acc.to(ref.dtype)
        else:
            out[key] = ref.clone()
    return out


class TopKKDCache:
    """RAM-resident loader for top-k offline distillation caches.

    Expects ``manifest.jsonl`` alongside ``shard_*.npz`` files containing
    ``indices`` (``uint8 [N, T, k]``) and ``values`` (``float16 [N, T, k]``).
    """

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        require_match: bool = True,
        num_classes: int = NUM_CLASSES,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.require_match = bool(require_match)
        self.num_classes = int(num_classes)
        manifest_path = self.cache_dir / 'manifest.jsonl'
        if not manifest_path.is_file():
            raise FileNotFoundError(f'KD cache manifest not found: {manifest_path}')

        self._shards: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._lookup: dict[str, tuple[int, int]] = {}
        with manifest_path.open(encoding='utf-8') as stream:
            for line in stream:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if self.require_match and not row.get('teacher_match', False):
                    continue
                key = str(row['key'])
                shard_id = int(row['shard'])
                offset = int(row['offset'])
                self._lookup[key] = (shard_id, offset)

        for shard_id in sorted({sid for sid, _ in self._lookup.values()}):
            shard_path = self.cache_dir / f'shard_{shard_id:04d}.npz'
            if not shard_path.is_file():
                raise FileNotFoundError(f'KD cache shard not found: {shard_path}')
            with np.load(shard_path) as data:
                self._shards[shard_id] = (
                    data['indices'].copy(),
                    data['values'].copy(),
                )

    def __len__(self) -> int:
        return len(self._lookup)

    def __contains__(self, key: object) -> bool:
        return str(key) in self._lookup

    def gather(
        self,
        keys: Sequence[str],
        *,
        device: torch.device | str | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Gather unpacked float32 teacher probabilities and a hit mask.

        Returns ``(probs_or_none, mask)`` where ``mask`` has shape ``[B]``.
        When no key hits the cache, ``probs_or_none`` is ``None`` and ``mask``
        is all zeros.
        """
        batch = len(keys)
        mask = torch.zeros(batch, dtype=torch.float32)
        if batch == 0 or not self._lookup:
            return (None, mask.to(device) if device is not None else mask)

        sample_idx = None
        sample_val = None
        for key in keys:
            loc = self._lookup.get(str(key))
            if loc is not None:
                sid, off = loc
                sample_idx = self._shards[sid][0][off]
                sample_val = self._shards[sid][1][off]
                break
        if sample_idx is None or sample_val is None:
            return (None, mask.to(device) if device is not None else mask)

        steps, top_k = sample_idx.shape
        packed_idx = np.zeros((batch, steps, top_k), dtype=np.uint8)
        packed_val = np.zeros((batch, steps, top_k), dtype=np.float16)
        for row_i, key in enumerate(keys):
            loc = self._lookup.get(str(key))
            if loc is None:
                continue
            sid, off = loc
            packed_idx[row_i] = self._shards[sid][0][off]
            packed_val[row_i] = self._shards[sid][1][off]
            mask[row_i] = 1.0

        probs = unpack_topk(
            torch.from_numpy(packed_idx),
            torch.from_numpy(packed_val),
            num_classes=self.num_classes,
        )
        if device is not None:
            probs = probs.to(device)
            mask = mask.to(device)
        return probs, mask
