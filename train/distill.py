"""Reusable, dependency-light knowledge-distillation helpers for FeatherOCR.

The module is intentionally pure PyTorch and CPU-friendly so it can be unit
tested without downloading any teacher model or touching image datasets.
FeatherOCR has 63 output classes: index 0 is CTC blank and indices 1..62 map
to ``ALPHABET`` (digits followed by ASCII letters).
"""

from __future__ import annotations

import string
from collections.abc import Sequence

import torch
from torch import Tensor
from torch.nn import functional as F

ALPHABET = string.digits + string.ascii_letters
NUM_CLASSES = 1 + len(ALPHABET)  # 63: [blank] + ALPHABET

# Sources whose teacher logits are trusted at full strength by default.
REAL_SOURCES = frozenset({
    'hiertext',
    'textocr',
    'real_natural',
    'real_meter',
    'industrial',
    'seg7',
    'iiit5k',
})


def _normalize_rows(probs: Tensor) -> Tensor:
    """Clamp negative values, normalize rows to 1 and use uniform for all-zero rows."""
    probs = probs.clamp_min(0)
    if probs.shape[-1] == 0:
        raise ValueError('probability tensor must have at least one class')
    total = probs.sum(dim=-1, keepdim=True)
    uniform = torch.full_like(probs, 1.0 / probs.shape[-1])
    safe = torch.where(total > 0, total, torch.ones_like(total))
    return torch.where(total > 0, probs / safe, uniform)


def project_vocab_probs(probs: Tensor, vocab_order: Sequence[int]) -> Tensor:
    """Project teacher full-vocabulary probabilities to FeatherOCR's 63 classes.

    Args:
        probs: Teacher probability tensor with vocabulary on the last dimension.
        vocab_order: Sequence of 63 teacher column indices corresponding to
            FeatherOCR classes ``[blank] + ALPHABET`` in order.

    Returns:
        Tensor with last dimension ``len(vocab_order)``. Values are non-negative
        and each row sums to one; rows whose selected teacher mass is zero are
        replaced with a uniform distribution over the projected vocabulary.
    """
    if not isinstance(probs, Tensor):
        raise TypeError('probs must be a torch.Tensor')
    if probs.ndim < 1:
        raise ValueError('probs must have at least one dimension')
    if not probs.is_floating_point():
        raise TypeError('probs must be a floating-point tensor')
    order = [int(index) for index in vocab_order]
    if not order:
        raise ValueError('vocab_order must not be empty')
    vocab_size = probs.shape[-1]
    if vocab_size < 1:
        raise ValueError('probs must have at least one vocabulary entry')
    if any(index < 0 or index >= vocab_size for index in order):
        raise IndexError(f'vocab_order indices must be in [0, {vocab_size})')
    indices = torch.tensor(order, dtype=torch.long, device=probs.device)
    selected = probs.index_select(-1, indices)
    return _normalize_rows(selected)


def align_sequence_length(probs: Tensor, target_steps: int) -> Tensor:
    """Align CTC time steps by linear interpolation and re-normalize rows.

    Args:
        probs: Tensor of shape ``[B, T_t, C]`` or ``[T_t, C]``.
        target_steps: Desired time length, must be positive.

    Returns:
        Tensor with time length ``target_steps``. If the input already has the
        requested length it is returned unchanged; otherwise linear
        interpolation along the time axis is followed by row re-normalization.
    """
    if not isinstance(probs, Tensor):
        raise TypeError('probs must be a torch.Tensor')
    if probs.ndim not in (2, 3):
        raise ValueError('probs must have shape [B, T, C] or [T, C]')
    target_steps = int(target_steps)
    if target_steps < 1:
        raise ValueError('target_steps must be positive')
    steps = probs.shape[-2]
    if steps == target_steps:
        return probs
    if steps < 1:
        raise ValueError('probs must have at least one time step')

    unbatched = probs.ndim == 2
    work = probs.unsqueeze(0) if unbatched else probs
    # F.interpolate expects [N, C, T] for 1-D temporal interpolation.
    aligned = F.interpolate(
        work.transpose(1, 2),
        size=target_steps,
        mode='linear',
        align_corners=False,
    ).transpose(1, 2)
    aligned = _normalize_rows(aligned)
    return aligned.squeeze(0) if unbatched else aligned


def pack_topk(probs: Tensor, k: int = 8) -> tuple[Tensor, Tensor]:
    """Pack the largest ``k`` classes per distribution into compact arrays.

    Args:
        probs: Probability tensor with classes on the last dimension.
        k: Number of top classes to retain.

    Returns:
        A tuple ``(indices, values)`` where ``indices`` has dtype ``uint8`` and
        shape ``probs.shape[:-1] + (k,)`` and ``values`` has dtype ``float16``
        with the same shape. Values are clipped at zero before casting.
    """
    if not isinstance(probs, Tensor):
        raise TypeError('probs must be a torch.Tensor')
    if probs.ndim < 1:
        raise ValueError('probs must have at least one dimension')
    k = int(k)
    if k < 1:
        raise ValueError('k must be positive')
    if k > probs.shape[-1]:
        raise ValueError('k must not exceed the number of classes')
    if k > 256:
        raise ValueError('k must be at most 256 for uint8 indices')
    values, indices = torch.topk(probs, k=k, dim=-1, largest=True, sorted=True)
    return indices.to(torch.uint8), values.clamp_min(0).to(torch.float16)


def unpack_topk(indices: Tensor, values: Tensor, num_classes: int = NUM_CLASSES) -> Tensor:
    """Restore packed top-k distributions to dense float32 probabilities.

    Selected classes receive their stored top-k probability mass. The remaining
    mass ``max(0, 1 - sum(topk))`` is spread uniformly across unselected
    classes so no class has probability exactly zero and rows sum to one.

    Args:
        indices: Integer top-k class indices of shape ``[..., k]``.
        values: Corresponding probabilities of shape ``[..., k]``.
        num_classes: Total dense class count.

    Returns:
        Float32 tensor of shape ``[..., num_classes]`` with non-negative entries
        and unit row sums.
    """
    if not isinstance(indices, Tensor) or not isinstance(values, Tensor):
        raise TypeError('indices and values must be torch.Tensors')
    if indices.shape != values.shape:
        raise ValueError('indices and values must have the same shape')
    if indices.ndim < 1:
        raise ValueError('indices and values must have at least one dimension')
    num_classes = int(num_classes)
    if num_classes < 1:
        raise ValueError('num_classes must be positive')
    k = indices.shape[-1]
    if k < 1 or k > num_classes:
        raise ValueError('top-k width must be in [1, num_classes]')
    if values.device != indices.device:
        raise ValueError('indices and values must be on the same device')

    index = indices.to(torch.long)
    if bool((index < 0).any()) or bool((index >= num_classes).any()):
        raise ValueError('top-k index outside num_classes range')
    weights = values.to(torch.float32).clamp_min(0)

    out = torch.zeros(
        *indices.shape[:-1], num_classes, dtype=torch.float32, device=values.device)
    out.scatter_add_(-1, index, weights)
    selected_mask = torch.zeros(
        *indices.shape[:-1], num_classes, dtype=torch.bool, device=values.device)
    selected_mask.scatter_(-1, index, torch.ones_like(weights, dtype=torch.bool))

    # A float16 sum can rarely exceed 1.0; rescale selected mass in that case.
    selected_sum = out.sum(dim=-1, keepdim=True)
    scale = torch.where(selected_sum > 1, 1.0 / selected_sum.clamp_min(1e-12), 1.0)
    out = out * scale
    residual = (1.0 - out.sum(dim=-1, keepdim=True)).clamp_min(0)
    unselected = (~selected_mask).to(torch.float32)
    count = unselected.sum(dim=-1, keepdim=True)
    out = out + (residual / count.clamp_min(1.0)) * unselected

    # Normalize handles the case where all classes were selected or float
    # rounding leaves a negligible drift from one.
    return _normalize_rows(out)


def frame_kl_loss(
    student_logits: Tensor,
    teacher_probs: Tensor,
    temperature: float = 2.0,
    mask: Tensor | None = None,
) -> Tensor:
    """Temperature-scaled per-frame KL loss, weighted by an optional mask.

    Args:
        student_logits: Student logits of shape ``[B, T, C]`` or ``[T, C]``.
        teacher_probs: Teacher probabilities with the same shape as student.
        temperature: Positive distillation temperature ``T``; loss is scaled by
            ``T ** 2`` to preserve gradient magnitude.
        mask: Optional sample weights of shape ``[B]`` (or scalar/``[1]`` for
            unbatched inputs). Weighted average over masked samples and frames;
            an all-zero mask returns zero.

    Returns:
        Scalar loss tensor. Each per-frame KL term is clamped non-negative and
        computed in a numerically stable manner using log-softmax.
    """
    if not isinstance(student_logits, Tensor) or not isinstance(teacher_probs, Tensor):
        raise TypeError('student_logits and teacher_probs must be torch.Tensors')
    if student_logits.shape != teacher_probs.shape:
        raise ValueError('student_logits and teacher_probs must have the same shape')
    if student_logits.ndim not in (2, 3):
        raise ValueError('inputs must have shape [B, T, C] or [T, C]')
    temperature = float(temperature)
    if temperature <= 0:
        raise ValueError('temperature must be positive')

    teacher_soft = F.softmax(
        torch.log(teacher_probs.clamp_min(1e-8)) / temperature, dim=-1)
    student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
    per_frame = F.kl_div(
        student_log_probs, teacher_soft, reduction='none', log_target=False
    ).sum(dim=-1)
    per_frame = per_frame.clamp_min(0) * (temperature ** 2)

    frames = per_frame.shape[-1]
    batch_shape = per_frame.shape[:-1]
    if mask is None:
        return per_frame.mean()

    mask_tensor = mask if isinstance(mask, Tensor) else torch.as_tensor(mask)
    if not mask_tensor.is_floating_point():
        mask_tensor = mask_tensor.to(student_logits.dtype)
    else:
        mask_tensor = mask_tensor.to(student_logits.dtype)
    mask_tensor = mask_tensor.to(student_logits.device).clamp_min(0)
    if not batch_shape:
        if mask_tensor.numel() != 1:
            raise ValueError('mask must be scalar for unbatched inputs')
        mask_tensor = mask_tensor.reshape(())
    else:
        if tuple(mask_tensor.shape) != tuple(batch_shape):
            raise ValueError(
                f'mask shape {tuple(mask_tensor.shape)} must match leading shape '
                f'{tuple(batch_shape)}')
    total_weight = mask_tensor.sum()
    if per_frame.ndim > 1:
        weighted = per_frame * mask_tensor.unsqueeze(-1)
    else:
        weighted = per_frame * mask_tensor
    denom = (total_weight * frames).clamp_min(1e-12)
    return weighted.sum() / denom


def collapsed_char_kl_loss(
    student_logits: Tensor,
    teacher_probs: Tensor,
    temperature: float = 2.0,
    mask: Tensor | None = None,
    blank_weight: float = 0.5,
) -> Tensor:
    """Alignment-free character-distribution KL loss invariant to time shifts.

    Non-blank character probability mass is summed over the time dimension for
    both student and teacher, renormalized into a per-sample character
    distribution, then compared with a temperature-scaled KL divergence. A
    separate mean-blank-occupancy MSE term softly calibrates overall text
    density; it is also averaged over time and therefore time-shift invariant.

    Args:
        student_logits: Student logits of shape ``[B, T, C]`` or ``[T, C]``.
        teacher_probs: Teacher probabilities with the same shape as student.
        temperature: Positive distillation temperature ``T``; the character KL
            term is scaled by ``T ** 2``.
        mask: Optional sample weights of shape ``[B]`` (or scalar/``[1]`` for
            unbatched inputs). Weighted average over masked samples; an
            all-zero mask returns zero.
        blank_weight: Weight applied to the mean blank-occupancy MSE term.

    Returns:
        Scalar loss tensor.
    """
    if not isinstance(student_logits, Tensor) or not isinstance(teacher_probs, Tensor):
        raise TypeError('student_logits and teacher_probs must be torch.Tensors')
    if student_logits.shape != teacher_probs.shape:
        raise ValueError('student_logits and teacher_probs must have the same shape')
    if student_logits.ndim not in (2, 3):
        raise ValueError('inputs must have shape [B, T, C] or [T, C]')
    temperature = float(temperature)
    if temperature <= 0:
        raise ValueError('temperature must be positive')
    blank_weight = float(blank_weight)
    if blank_weight < 0:
        raise ValueError('blank_weight must be non-negative')

    unbatched = student_logits.ndim == 2
    if unbatched:
        student_logits = student_logits.unsqueeze(0)
        teacher_probs = teacher_probs.unsqueeze(0)

    s_probs = F.softmax(student_logits / temperature, dim=-1)
    t_probs = F.softmax(
        teacher_probs.clamp_min(1e-8).log() / temperature, dim=-1)
    m_s = s_probs[..., 1:].sum(dim=1)
    m_t = t_probs[..., 1:].sum(dim=1)
    q_s = m_s / m_s.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    q_t = m_t / m_t.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    char_kl = (
        q_t * (q_t.clamp_min(1e-8).log() - q_s.clamp_min(1e-8).log())
    ).sum(dim=-1) * (temperature ** 2)
    blank_mse = (
        s_probs[..., 0].mean(dim=1) - t_probs[..., 0].mean(dim=1)
    ).pow(2)
    per_sample = char_kl + blank_weight * blank_mse

    if mask is None:
        return per_sample.mean()

    mask_tensor = mask if isinstance(mask, Tensor) else torch.as_tensor(mask)
    mask_tensor = mask_tensor.to(
        device=student_logits.device, dtype=student_logits.dtype).clamp_min(0)
    if unbatched:
        if mask_tensor.numel() != 1:
            raise ValueError('mask must be scalar for unbatched inputs')
        mask_tensor = mask_tensor.reshape(1)
    elif tuple(mask_tensor.shape) != tuple(per_sample.shape):
        raise ValueError(
            f'mask shape {tuple(mask_tensor.shape)} must match leading shape '
            f'{tuple(per_sample.shape)}')
    weighted = per_sample * mask_tensor
    return weighted.sum() / mask_tensor.sum().clamp_min(1e-12)


def teacher_gate_weights(
    teacher_preds: Sequence[str],
    labels: Sequence[str],
    sources: Sequence[str],
    real_weight: float = 1.0,
    captcha_weight: float = 0.25,
    require_match: bool = True,
    mismatch_weight: float = 0.0,
) -> Tensor:
    """Compute per-sample teacher distillation weights from domain and GT gates.

    Real-domain sources (``hiertext``, ``textocr``, ``real_natural``,
    ``real_meter``, ``industrial``, ``seg7``, ``iiit5k``) receive
    ``real_weight``; captcha/synth/other sources receive ``captcha_weight``.
    When ``require_match`` is true and the teacher prediction differs from the
    ground-truth label, the weight is lowered to ``mismatch_weight``.

    Args:
        teacher_preds: Teacher greedy predictions.
        labels: Ground-truth labels aligned with teacher predictions.
        sources: Dataset/source names aligned with predictions.
        real_weight: Weight for trusted real domains.
        captcha_weight: Weight for captcha/synthetic domains.
        require_match: Whether GT consistency gating is active.
        mismatch_weight: Replacement weight when prediction and label differ.

    Returns:
        Float32 tensor of shape ``[len(labels)]``.
    """
    if not (len(teacher_preds) == len(labels) == len(sources)):
        raise ValueError('teacher_preds, labels and sources must have equal lengths')
    weights = []
    for pred, label, source in zip(teacher_preds, labels, sources, strict=True):
        name = str(source).strip().lower()
        weight = real_weight if name in REAL_SOURCES else captcha_weight
        if require_match and pred != label:
            weight = mismatch_weight
        weights.append(float(weight))
    return torch.tensor(weights, dtype=torch.float32)
