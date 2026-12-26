"""Online multi-domain synthetic text and degradation pipeline.

All images returned here are uint8 BGR ndarrays (OpenCV convention), shape
(H, W, 3), unless explicitly noted.  Only the Python standard library plus
NumPy, OpenCV and Pillow are used; generation is deterministic for a given
``random.Random`` seed.  This module never writes to model or release caches.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import string
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ALPHABET = string.digits + string.ascii_letters  # matches train/labels.py
TEXT_MODES = (
    'random_mixed',
    'digits_only',
    'alpha_only',
    'repeat_heavy',
    'confusable_pairs',
    'long_code',
)
RENDER_MODES = ('clean_varied', 'scene_degraded', 'distorted_captcha')
CONFUSABLE_GROUPS = (
    ('0', 'O', 'o'),
    ('1', 'I', 'l'),
    ('5', 'S'),
    ('2', 'Z'),
    ('8', 'B'),
    ('c', 'C'),
    ('s', 'S'),
    ('o', 'O'),
    ('p', 'P'),
    ('v', 'V'),
    ('w', 'W'),
    ('x', 'X'),
    ('z', 'Z'),
    ('k', 'K'),
    ('k', 'x'),
    ('K', 'X'),
)
CONFUSABLE_CHARS = tuple(dict.fromkeys(c for group in CONFUSABLE_GROUPS for c in group))


def _confusable_pair_edges() -> tuple[tuple[str, str], ...]:
    edges = []
    seen = set()
    for group in CONFUSABLE_GROUPS:
        for i, first in enumerate(group):
            for second in group[i + 1:]:
                if first == second:
                    continue
                key = frozenset((first, second))
                if key not in seen:
                    seen.add(key)
                    edges.append((first, second))
    return tuple(edges)


_CONFUSABLE_PAIR_EDGES = _confusable_pair_edges()


def choose_text_mode(rng: random.Random) -> str:
    """Sample a text pattern mode uniformly."""
    return rng.choice(TEXT_MODES)


def _mixed_chars(rng: random.Random, length: int, *, need_upper_lower: bool = False) -> list[str]:
    chars = [rng.choice(string.digits), rng.choice(string.ascii_lowercase)]
    if need_upper_lower:
        chars.append(rng.choice(string.ascii_uppercase))
    while len(chars) < length:
        chars.append(rng.choice(ALPHABET))
    chars = chars[:length]
    rng.shuffle(chars)
    return chars


def sample_text(rng: random.Random, mode: str | None = None) -> str:
    """Sample a text string in one of the six modes (uniform when mode is None)."""
    if mode is None:
        mode = choose_text_mode(rng)
    if mode not in TEXT_MODES:
        raise ValueError(f'unknown text mode: {mode}')

    if mode == 'random_mixed':
        n = rng.randint(2, 14)
        return ''.join(_mixed_chars(rng, n, need_upper_lower=n >= 3))
    if mode == 'digits_only':
        n = rng.randint(2, 12)
        return ''.join(rng.choices(string.digits, k=n))
    if mode == 'alpha_only':
        n = rng.randint(2, 12)
        return ''.join(rng.choices(string.ascii_letters, k=n))
    if mode == 'repeat_heavy':
        n = rng.randint(4, 12)
        run_len = rng.randint(2, min(5, n - 1))
        char = rng.choice(ALPHABET)
        start = rng.randint(0, n - run_len)
        chars = []
        for i in range(n):
            if start <= i < start + run_len:
                chars.append(char)
            else:
                while True:
                    c = rng.choice(ALPHABET)
                    if c != char:
                        break
                chars.append(c)
        return ''.join(chars)
    if mode == 'confusable_pairs':
        n = rng.randint(4, 12)
        group = rng.choice(CONFUSABLE_GROUPS)
        a, b = rng.sample(group, 2) if len(group) >= 2 else (group[0], group[0])
        chars = [a, b] + [rng.choice(CONFUSABLE_CHARS) for _ in range(n - 2)]
        rng.shuffle(chars)
        return ''.join(chars)
    # long_code
    n = rng.randint(10, 16)
    chars = [rng.choice(string.digits), rng.choice(string.ascii_letters)]
    chars.extend(rng.choice(ALPHABET) for _ in range(n - 2))
    rng.shuffle(chars)
    return ''.join(chars)


def sample_text_with_mode(rng: random.Random, mode: str | None = None) -> tuple[str, str]:
    if mode is None:
        mode = choose_text_mode(rng)
    return sample_text(rng, mode), mode


# ---------------------------------------------------------------------------
# Fonts and drawing helpers


@lru_cache(maxsize=512)
def _cached_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


def _font_at(font, size: int):
    if isinstance(font, (str, Path)):
        return _cached_font(str(font), int(size))
    return font


def _reserved_font_hashes() -> set[str]:
    """Hashes of fonts reserved for blind/transfer evaluation (never train on)."""
    hashes: set[str] = set()
    root = Path('out')
    old = root / 'v06' / 'fonts.json'
    if old.exists():
        try:
            hashes.update(str(v) for v in json.loads(old.read_text()).values())
        except (ValueError, AttributeError):
            pass
    r2 = root / 'v06-r2' / 'fonts.json'
    if r2.exists():
        try:
            obj = json.loads(r2.read_text())
            if isinstance(obj, dict):
                hashes.update(obj.keys())
        except (ValueError, AttributeError):
            pass
    transfer = root / 'v06-r2' / 'transfer-fonts.json'
    if transfer.exists():
        try:
            hashes.update(str(v) for v in json.loads(transfer.read_text()).values())
        except (ValueError, AttributeError):
            pass
    # Explicitly reserve every held-out CAPTCHA evaluation font (zero train leakage).
    eval_meta = root / 'v10_captcha' / 'captcha_eval' / 'metadata.json'
    if eval_meta.exists():
        try:
            obj = json.loads(eval_meta.read_text(encoding='utf-8'))
            for row in obj.get('heldout_fonts', []):
                digest = row.get('sha256') if isinstance(row, dict) else None
                if digest:
                    hashes.add(str(digest))
        except (ValueError, AttributeError, OSError):
            pass
    return hashes


def discover_fonts(extra_dirs: list[str | Path] | None = None) -> list[Path]:
    """List usable training TTF fonts, excluding reserved blind/transfer fonts."""
    dirs = [Path('out/data/fonts'), Path('out/data'), Path('out/v07/fonts'),
            Path('out/v11/fonts')]
    if extra_dirs:
        dirs.extend(Path(p) for p in extra_dirs)
    reserved = _reserved_font_hashes()
    seen_hash: set[str] = set()
    fonts: list[Path] = []
    for folder in dirs:
        if not folder.exists():
            continue
        patterns = ['*.ttf'] if folder.name == 'data' else ['**/*.ttf']
        for path in sorted(p for pattern in patterns for p in folder.glob(pattern)):
            low = str(path).lower()
            if 'blind' in low or 'transfer' in low:
                continue
            try:
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                ImageFont.truetype(str(path), 16)
            except Exception:
                continue
            if digest in reserved or digest in seen_hash:
                continue
            seen_hash.add(digest)
            fonts.append(path)
    return fonts


def _background_rgb(rng: random.Random, width: int, height: int) -> np.ndarray:
    """Colored, inverted or gradient background as float RGB."""
    kind = rng.random()
    if kind < 0.38:
        # Light paper / pastel background.
        c1 = np.array([rng.randint(205, 255) for _ in range(3)], dtype=np.float32)
        c2 = np.clip(c1 + np.array([rng.randint(-32, 32) for _ in range(3)], np.float32), 170, 255)
        gradient = rng.random() < 0.65
    elif kind < 0.72:
        # Saturated / mid-tone colored background.
        c1 = np.array([rng.randint(25, 235) for _ in range(3)], dtype=np.float32)
        c2 = np.clip(c1 + np.array([rng.randint(-60, 60) for _ in range(3)], np.float32), 0, 255)
        gradient = rng.random() < 0.7
    else:
        # Inverted dark background.
        c1 = np.array([rng.randint(0, 70) for _ in range(3)], dtype=np.float32)
        c2 = np.clip(c1 + np.array([rng.randint(0, 42) for _ in range(3)], np.float32), 0, 100)
        gradient = rng.random() < 0.6

    if not gradient:
        return np.broadcast_to(c1, (height, width, 3)).astype(np.float32).copy()
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    orientation = rng.randrange(3)
    if orientation == 0:
        t = xx / max(1, width - 1)
    elif orientation == 1:
        t = yy / max(1, height - 1)
    else:
        t = (xx / max(1, width - 1) + yy / max(1, height - 1)) * 0.5
    t = t[..., None]
    return c1 * (1.0 - t) + c2 * t


def _foreground_rgb(rng: random.Random, background: np.ndarray) -> np.ndarray:
    mean = background.reshape(-1, 3).mean(axis=0)
    luma = 0.299 * mean[0] + 0.587 * mean[1] + 0.114 * mean[2]
    if luma < 128:
        return np.array([rng.randint(190, 255) for _ in range(3)], dtype=np.float32)
    return np.array([rng.randint(0, 72) for _ in range(3)], dtype=np.float32)


def _rgb_luma(rgb: np.ndarray) -> float:
    rgb = np.asarray(rgb, dtype=np.float32)
    return float(0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2])


def _background_luma(background: np.ndarray) -> float:
    mean = background.reshape(-1, 3).mean(axis=0)
    return _rgb_luma(mean)


def _contrastive_foreground_rgb(rng: random.Random, background: np.ndarray,
                                candidate: np.ndarray | None = None,
                                min_diff: float = 65.0) -> np.ndarray:
    """Return a foreground colour whose mean luma differs from background by >=65."""
    bg_luma = _background_luma(background)
    if candidate is not None:
        candidate = np.asarray(candidate, dtype=np.float32)
        if abs(_rgb_luma(candidate) - bg_luma) >= min_diff:
            return candidate
    prefer_dark = bg_luma >= 127.5
    best = None
    for _ in range(48):
        if prefer_dark:
            if rng.random() < 0.75:
                cand = _deep_foreground_rgb(rng)
            else:
                cand = np.array([rng.randint(0, 65) for _ in range(3)],
                                dtype=np.float32)
        else:
            cand = np.array([rng.randint(190, 255) for _ in range(3)],
                            dtype=np.float32)
        diff = abs(_rgb_luma(cand) - bg_luma)
        if diff >= min_diff:
            return cand
        if best is None or diff > best[0]:
            best = (diff, cand)
    if prefer_dark:
        if bg_luma >= min_diff:
            return np.zeros(3, dtype=np.float32)
        return np.full(3, 255.0, dtype=np.float32)
    if 255.0 - bg_luma >= min_diff:
        return np.full(3, 255.0, dtype=np.float32)
    return np.zeros(3, dtype=np.float32)


def _enforce_premult_contrast(rng: random.Random, background: np.ndarray,
                              mask: np.ndarray, premult: np.ndarray,
                              min_diff: float = 65.0) -> np.ndarray:
    ink = float(mask.sum())
    if ink <= 1e-6:
        return premult
    mean_color = premult.reshape(-1, 3).sum(axis=0) / ink
    if abs(_rgb_luma(mean_color) - _background_luma(background)) >= min_diff:
        return premult
    color = _contrastive_foreground_rgb(rng, background, None, min_diff)
    return color[None, None, :] * mask[..., None]


def _mask_to_bgr(mask: np.ndarray, background: np.ndarray, foreground: np.ndarray) -> np.ndarray:
    out = background * (1.0 - mask[..., None]) + foreground * mask[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)[..., ::-1].copy()


def _render_clean(rng: random.Random, fonts, text: str | None = None) -> np.ndarray:
    if not text:
        text = sample_text(rng)
    font_spec = rng.choice(fonts)
    size = rng.randint(20, 44)
    font = _font_at(font_spec, size)
    tracking = rng.uniform(-0.04, 0.12) * size

    ascent, descent = font.getmetrics()
    bboxes = [font.getbbox(ch, anchor='ls') for ch in text]
    advances = [max(1.0, font.getlength(ch)) for ch in text]

    cursor = 0.0
    min_left = 0.0
    max_right = 0.0
    for advance, bbox in zip(advances, bboxes):
        min_left = min(min_left, cursor + bbox[0])
        max_right = max(max_right, cursor + bbox[2])
        cursor += advance + tracking
    text_width = max(4.0, max_right - min_left)
    pad_x = rng.randint(5, 12)
    pad_y = rng.randint(3, 8)
    width = max(16, int(math.ceil(text_width)) + 2 * pad_x)
    height = max(16, ascent + descent + 2 * pad_y)

    mask_image = Image.new('L', (width, height), 0)
    draw = ImageDraw.Draw(mask_image)
    baseline = pad_y + ascent
    x = pad_x - min_left
    jitter = rng.choice((0.0, 0.0, 0.4, 0.8))
    for ch, advance in zip(text, advances):
        dy = rng.uniform(-jitter, jitter) if jitter else 0.0
        draw.text((x, baseline + dy), ch, font=font, fill=255, anchor='ls')
        x += advance + tracking
    mask = np.asarray(mask_image, dtype=np.float32) / 255.0
    background = _background_rgb(rng, width, height)
    foreground = _contrastive_foreground_rgb(
        rng, background, _foreground_rgb(rng, background))
    return _mask_to_bgr(mask, background, foreground)


CAPTCHA_STYLES = ('slanted_clean', 'slanted_noisy', 'overlapping',
                  'textured_bg', 'styled_degraded')
CAPTCHA_STYLE_WEIGHTS = (0.25, 0.25, 0.20, 0.15, 0.15)
DEEP_FOREGROUND_PALETTE = (
    (12, 38, 128),   # deep blue
    (142, 24, 28),   # deep red
    (14, 96, 46),    # deep green
    (82, 28, 128),   # purple
    (104, 62, 32),   # brown
    (44, 46, 52),    # dark gray
)


# Boost confusable characters (0/O/o, 1/I/l, 5/S, 2/Z, 8/B and case
# homoglyphs) for CAPTCHA training while keeping the full alphabet reachable.
_CAPTCHA_CHAR_POOL = tuple(ALPHABET) + CONFUSABLE_CHARS * 2
_CAPTCHA_DIGIT_POOL = tuple(c for c in _CAPTCHA_CHAR_POOL if c.isdigit())
_CAPTCHA_ALPHA_POOL = tuple(c for c in _CAPTCHA_CHAR_POOL if c.isalpha())
_CAPTCHA_UPPER_POOL = tuple(c for c in _CAPTCHA_CHAR_POOL if c.isupper())
_CAPTCHA_LOWER_POOL = tuple(c for c in _CAPTCHA_CHAR_POOL if c.islower())


def _weighted_mixed_captcha_text(rng: random.Random, length: int) -> str:
    chars = [rng.choice(_CAPTCHA_DIGIT_POOL), rng.choice(_CAPTCHA_ALPHA_POOL)]
    if length >= 4:
        chars.append(rng.choice(_CAPTCHA_UPPER_POOL))
        chars.append(rng.choice(_CAPTCHA_LOWER_POOL))
    while len(chars) < length:
        chars.append(rng.choice(_CAPTCHA_CHAR_POOL))
    chars = chars[:length]
    rng.shuffle(chars)
    return ''.join(chars)


# Moderate same-string confusable-pair co-occurrence without distorting the
# overall 62-character distribution.  With the natural pair rate of uniform
# strings this keeps roughly a quarter of CAPTCHA strings pair-bearing.
CAPTCHA_CONFUSABLE_PAIR_PROB = 0.18


def _sample_captcha_text(rng: random.Random) -> str:
    """Sample balanced 4-6 char mixed alphanumeric CAPTCHA strings.

    Characters come uniformly from ALPHABET; a moderate fraction of strings
    gets an explicit confusable pair from CONFUSABLE_GROUPS so confusables
    still co-occur in the same string without over-weighting them globally.
    """
    length = rng.randint(4, 6)
    chars = [rng.choice(ALPHABET) for _ in range(length)]
    if rng.random() < CAPTCHA_CONFUSABLE_PAIR_PROB:
        first, second = rng.choice(_CONFUSABLE_PAIR_EDGES)
        i, j = rng.sample(range(length), 2)
        chars[i] = first
        chars[j] = second
    return ''.join(chars)


def _light_background_rgb(rng: random.Random, width: int, height: int,
                          colorful: bool = False) -> np.ndarray:
    if rng.random() < 0.25:
        # Classic clean near-white web captcha background (246..255 per channel).
        c1 = np.array([rng.randint(246, 255) for _ in range(3)], dtype=np.float32)
        c2 = np.clip(c1 + np.array([rng.randint(-4, 4) for _ in range(3)], np.float32), 246, 255)
        solid_prob = 0.65
    elif colorful:
        c1 = np.array([rng.randint(195, 255) for _ in range(3)], dtype=np.float32)
        c2 = np.clip(c1 + np.array([rng.randint(-55, 55) for _ in range(3)], np.float32), 170, 255)
        solid_prob = 0.25
    else:
        c1 = np.array([rng.randint(210, 255) for _ in range(3)], dtype=np.float32)
        c2 = np.clip(c1 + np.array([rng.randint(-30, 30) for _ in range(3)], np.float32), 182, 255)
        solid_prob = 0.25
    if rng.random() < solid_prob:
        return np.broadcast_to(c1, (height, width, 3)).astype(np.float32).copy()
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    orientation = rng.randrange(3)
    if orientation == 0:
        t = xx / max(1, width - 1)
    elif orientation == 1:
        t = yy / max(1, height - 1)
    else:
        t = (xx / max(1, width - 1) + yy / max(1, height - 1)) * 0.5
    t = t[..., None]
    return c1 * (1.0 - t) + c2 * t


def _deep_foreground_rgb(rng: random.Random) -> np.ndarray:
    base = np.array(rng.choice(DEEP_FOREGROUND_PALETTE), dtype=np.float32)
    jitter = np.array([rng.randint(-14, 14) for _ in range(3)], dtype=np.float32)
    return np.clip(base + jitter, 0, 160)


def _textured_background_rgb(rng: random.Random, width: int, height: int) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    if rng.random() < 0.55:
        # Subtle grid / crosshatch / wave-line texture on a light background.
        background = _light_background_rgb(rng, width, height, colorful=rng.random() < 0.4)
        kind = rng.choice(('grid', 'crosshatch', 'wave'))
        spacing = rng.uniform(7.0, 15.0)
        half = spacing * 0.5
        line_w = rng.uniform(0.8, 1.7)
        if kind == 'grid':
            dx = np.abs(((xx + half) % spacing) - half)
            dy = np.abs(((yy + half) % spacing) - half)
            dist = np.minimum(dx, dy)
        elif kind == 'crosshatch':
            inv = 1.0 / math.sqrt(2.0)
            u = (xx + yy) * inv
            v = (xx - yy) * inv
            du = np.abs(((u + half) % spacing) - half)
            dv = np.abs(((v + half) % spacing) - half)
            dist = np.minimum(du, dv)
        else:
            period = rng.uniform(9.0, 18.0)
            phase = rng.uniform(0.0, 2.0 * math.pi)
            slope = rng.uniform(-0.25, 0.25)
            wave = yy - slope * xx - 0.35 * spacing * np.sin(
                2.0 * math.pi * xx / period + phase)
            dist = np.abs(((wave + half) % spacing) - half)
        pattern = np.clip(1.0 - dist / max(0.5, line_w), 0.0, 1.0)
        tint = np.array([rng.randint(20, 80) for _ in range(3)], dtype=np.float32)
        alpha = rng.uniform(0.30, 0.60)
        background = background - pattern[..., None] * tint * alpha
        return np.clip(background, 0, 255)

    # Light colorful gradient with an interfering wavy / diagonal / grid pattern.
    c1 = np.array([rng.randint(190, 255) for _ in range(3)], dtype=np.float32)
    c2 = np.clip(c1 + np.array([rng.randint(-60, 40) for _ in range(3)], np.float32), 165, 255)
    orientation = rng.randrange(3)
    if orientation == 0:
        t = xx / max(1, width - 1)
    elif orientation == 1:
        t = yy / max(1, height - 1)
    else:
        t = (xx / max(1, width - 1) + yy / max(1, height - 1)) * 0.5
    background = c1 * (1.0 - t[..., None]) + c2 * t[..., None]
    kind = rng.choice(('waves', 'diag', 'grid'))
    spacing = rng.uniform(8.0, 18.0)
    half = spacing * 0.5
    line_w = rng.uniform(1.0, 2.2)
    if kind == 'waves':
        period = rng.uniform(10.0, 22.0)
        phase = rng.uniform(0.0, 2.0 * math.pi)
        amp = rng.uniform(0.25, 0.65) * spacing
        wave = yy - amp * np.sin(2.0 * math.pi * xx / period + phase)
        dist = np.abs(((wave + half) % spacing) - half)
    elif kind == 'diag':
        inv = 1.0 / math.sqrt(2.0)
        dist = np.abs((((xx + yy) * inv + half) % spacing) - half)
    else:
        dx = np.abs(((xx + half) % spacing) - half)
        dy = np.abs(((yy + half) % spacing) - half)
        dist = np.minimum(dx, dy)
    pattern = np.clip(1.0 - dist / max(0.5, line_w), 0.0, 1.0)
    color = np.array([rng.randint(45, 205) for _ in range(3)], dtype=np.float32)
    alpha = (pattern * rng.uniform(0.18, 0.40))[..., None]
    return np.clip(background * (1.0 - alpha) + color * alpha, 0, 255)


def _shear_array(array: np.ndarray, shear: float) -> np.ndarray:
    if abs(shear) < 0.03:
        return array
    height, width = array.shape[:2]
    new_width = width + int(math.ceil(abs(shear) * height)) + 4
    tx = (new_width - width) / 2.0 - shear * (height - 1) / 2.0
    matrix = np.float32([[1.0, shear, tx], [0.0, 1.0, 0.0]])
    border_value = 0 if array.ndim == 2 else (0, 0, 0)
    return cv2.warpAffine(array, matrix, (new_width, height), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=border_value)


def _shear_image(image: np.ndarray, shear: float) -> np.ndarray:
    return _shear_array(image, shear)


def _rotate_glyph(glyph: np.ndarray, angle: float) -> np.ndarray:
    height, width = glyph.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, 1.0)
    cos = abs(matrix[0, 0])
    sin = abs(matrix[0, 1])
    new_w = max(1, int(math.ceil(height * sin + width * cos)))
    new_h = max(1, int(math.ceil(height * cos + width * sin)))
    matrix[0, 2] += new_w / 2.0 - width / 2.0
    matrix[1, 2] += new_h / 2.0 - height / 2.0
    return cv2.warpAffine(glyph, matrix, (new_w, new_h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _sample_crop_padding(rng: random.Random) -> tuple[int, int]:
    if rng.random() < 0.35:
        return rng.randint(8, 24), rng.randint(6, 14)
    return rng.randint(4, 12), rng.randint(3, 8)


def _tight_crop_mask(rng: random.Random, mask: np.ndarray) -> np.ndarray:
    """Crop the mask to its nonempty ink region so samples avoid blank margins."""
    height, width = mask.shape[:2]
    ink = mask > 0.05
    ys, xs = np.nonzero(ink)
    if not (xs.size and ys.size):
        return mask
    pad_x, pad_y = _sample_crop_padding(rng)
    x0 = max(0, int(xs.min()) - pad_x)
    x1 = min(width, int(xs.max()) + 1 + pad_x)
    y0 = max(0, int(ys.min()) - pad_y)
    y1 = min(height, int(ys.max()) + 1 + pad_y)
    return np.ascontiguousarray(mask[y0:y1, x0:x1])


def _tight_crop_layers(rng: random.Random, mask: np.ndarray,
                       premult: np.ndarray | None = None):
    height, width = mask.shape[:2]
    ink = mask > 0.05
    ys, xs = np.nonzero(ink)
    if not (xs.size and ys.size):
        return mask, premult
    pad_x, pad_y = _sample_crop_padding(rng)
    x0 = max(0, int(xs.min()) - pad_x)
    x1 = min(width, int(xs.max()) + 1 + pad_x)
    y0 = max(0, int(ys.min()) - pad_y)
    y1 = min(height, int(ys.max()) + 1 + pad_y)
    cropped_mask = np.ascontiguousarray(mask[y0:y1, x0:x1])
    if premult is None:
        return cropped_mask, None
    return cropped_mask, np.ascontiguousarray(premult[y0:y1, x0:x1])


def _compose_captcha_layers(
        rng: random.Random, fonts, text: str, *,
        tracking_range: tuple[float, float], scale_range: tuple[float, float],
        rotation_range: tuple[float, float], shear_range: tuple[float, float],
        shear_prob: float, global_shear_range: tuple[float, float],
        global_shear_prob: float, warp_amp: tuple[float, float], warp_arc: float,
        scale_x_range: tuple[float, float],
        per_char_colors: list[np.ndarray] | None = None,
        vertical_jitter: tuple[float, float] = (-0.11, 0.11),
        stagger_y: bool = False,
        size_range: tuple[int, int] = (22, 40),
        min_stride: float = 0.58):
    use_color = per_char_colors is not None
    if use_color and len(per_char_colors) != len(text):
        raise ValueError('per_char_colors length must match text length')
    font_spec = rng.choice(fonts)
    size = rng.randint(*size_range)
    font = _font_at(font_spec, size)
    tracking = rng.uniform(*tracking_range) * size

    ascent, descent = font.getmetrics()
    pad = 5
    cell_height = ascent + descent + 2 * pad
    advances = [max(4.0, font.getlength(ch)) for ch in text]
    # Clamp negative tracking per adjacent pair so narrow glyphs (I/1/l) do
    # not collapse into a single unreadable blotch.
    pair_trackings = []
    for idx in range(len(text) - 1):
        pair_tracking = tracking
        if pair_tracking < 0.0:
            span = min(advances[idx], advances[idx + 1])
            pair_tracking = max(pair_tracking, -0.38 * span)
        pair_trackings.append(pair_tracking)
    total_advance = sum(advances) + sum(pair_trackings)
    side_margin = int(size * 0.85 + total_advance * 0.16 + 12)
    v_margin = int(size * 0.55 + 10)
    width = max(24, int(math.ceil(total_advance * 1.18)) + 2 * (pad + side_margin))
    height = max(24, cell_height + 2 * v_margin)

    canvas = np.zeros((height, width), dtype=np.float32)
    premult = np.zeros((height, width, 3), dtype=np.float32) if use_color else None
    cursor = float(side_margin + pad)
    center_y = v_margin + cell_height / 2.0
    for idx, (ch, advance) in enumerate(zip(text, advances)):
        bbox = font.getbbox(ch, anchor='ls')
        left_shift = -min(0, bbox[0])
        cell_width = int(math.ceil(max(advance, bbox[2] - min(0, bbox[0])))) + 2 * pad
        glyph_image = Image.new('L', (max(1, cell_width), max(1, cell_height)), 0)
        draw = ImageDraw.Draw(glyph_image)
        draw.text((pad + left_shift, pad + ascent), ch, font=font, fill=255, anchor='ls')
        glyph = np.asarray(glyph_image, dtype=np.float32) / 255.0

        if abs(shear_range[0]) > 1e-3 or abs(shear_range[1]) > 1e-3:
            if rng.random() < shear_prob:
                glyph = _shear_image(glyph, rng.uniform(*shear_range))
        scale = rng.uniform(*scale_range)
        if abs(scale - 1.0) > 0.015:
            new_size = (max(1, round(glyph.shape[1] * scale)), max(1, round(glyph.shape[0] * scale)))
            glyph = cv2.resize(glyph, new_size, interpolation=cv2.INTER_LINEAR)
        angle = rng.uniform(*rotation_range)
        if abs(angle) > 0.2:
            glyph = _rotate_glyph(glyph, angle)

        cx = cursor + advance * scale / 2.0
        if stagger_y:
            direction = 1.0 if idx % 2 == 0 else -1.0
            dy = direction * rng.uniform(0.03, 0.14) * size
        else:
            dy = rng.uniform(*vertical_jitter) * size
        dy = max(-0.14 * size, min(0.14 * size, dy))
        cy = center_y + dy
        gx = int(round(cx - glyph.shape[1] / 2.0))
        gy = int(round(cy - glyph.shape[0] / 2.0))
        x0, y0 = max(0, gx), max(0, gy)
        x1, y1 = min(width, gx + glyph.shape[1]), min(height, gy + glyph.shape[0])
        if x1 > x0 and y1 > y0:
            patch = glyph[y0 - gy:y1 - gy, x0 - gx:x1 - gx]
            region = canvas[y0:y1, x0:x1]
            if use_color:
                stronger = patch > region
                if stronger.any():
                    color = per_char_colors[idx]
                    premult_region = premult[y0:y1, x0:x1]
                    premult_region[stronger] = color[None, :] * patch[stronger][:, None]
            canvas[y0:y1, x0:x1] = np.maximum(region, patch)
        pair_tracking = pair_trackings[idx] if idx < len(pair_trackings) else 0.0
        cursor += max(advance * min_stride, advance * scale + pair_tracking)

    if global_shear_prob > 0.0 and rng.random() < global_shear_prob:
        shear = rng.uniform(*global_shear_range)
        canvas = _shear_array(canvas, shear)
        if use_color:
            premult = _shear_array(premult, shear)

    # Sinusoidal / arc warp of the text mask.
    height, width = canvas.shape[:2]
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    phase = rng.uniform(0.0, 2.0 * math.pi)
    period = rng.uniform(max(24.0, width * 0.45), max(48.0, width * 1.15))
    amplitude = rng.uniform(*warp_amp)
    arc = rng.uniform(-warp_arc, warp_arc)
    xn = (xx - width / 2.0) / max(1.0, width / 2.0)
    map_x = xx + 0.35 * np.sin(2.0 * math.pi * yy / max(24.0, height * 1.5) + phase)
    map_y = yy + amplitude * np.sin(2.0 * math.pi * xx / period + phase) + arc * xn * xn
    warped = cv2.remap(canvas, map_x, map_y, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    warped_pre = None
    if use_color:
        warped_pre = cv2.remap(premult, map_x, map_y, cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))

    # Horizontal aspect-ratio jitter (improves k/x, p/b, 8/B, l/I invariance).
    scale_x = rng.uniform(*scale_x_range)
    if abs(scale_x - 1.0) > 0.01:
        new_width = max(8, int(round(warped.shape[1] * scale_x)))
        interp = cv2.INTER_AREA if scale_x < 1.0 else cv2.INTER_LINEAR
        warped = cv2.resize(warped, (new_width, warped.shape[0]), interpolation=interp)
        if use_color:
            warped_pre = cv2.resize(warped_pre, (new_width, warped_pre.shape[0]),
                                    interpolation=interp)
    mask, premult = _tight_crop_layers(rng, warped, warped_pre)
    return mask, premult


def _compose_captcha_mask(rng: random.Random, fonts, text: str, *, tracking_range: tuple[float, float],
                          scale_range: tuple[float, float], rotation_range: tuple[float, float],
                          shear_range: tuple[float, float], shear_prob: float,
                          global_shear_range: tuple[float, float], global_shear_prob: float,
                          warp_amp: tuple[float, float], warp_arc: float,
                          scale_x_range: tuple[float, float]) -> np.ndarray:
    mask, _ = _compose_captcha_layers(
        rng, fonts, text, tracking_range=tracking_range, scale_range=scale_range,
        rotation_range=rotation_range, shear_range=shear_range, shear_prob=shear_prob,
        global_shear_range=global_shear_range, global_shear_prob=global_shear_prob,
        warp_amp=warp_amp, warp_arc=warp_arc, scale_x_range=scale_x_range)
    return mask


def _draw_interference_lines(image: np.ndarray, rng: random.Random, n_lines: int, *,
                             alpha_range: tuple[float, float] = (0.35, 0.62),
                             thickness_choices: tuple[int, ...] = (1, 1, 2),
                             color_range: tuple[int, int] = (25, 225)) -> np.ndarray:
    if n_lines <= 0:
        return image
    height, width = image.shape[:2]
    for _ in range(n_lines):
        line_mask = np.zeros((height, width), dtype=np.uint8)
        y0 = rng.uniform(0.10, 0.90) * height
        slope = rng.uniform(-0.20, 0.20)
        bend = rng.uniform(-0.30, 0.30) * height
        line_phase = rng.uniform(0.0, 2.0 * math.pi)
        xs = np.linspace(0, width - 1, max(16, width // 4))
        kind = rng.random()
        if kind < 0.34:
            norm = (xs - width / 2.0) / max(1.0, width / 2.0)
            ys = y0 + slope * (xs - width / 2.0) + bend * norm * norm
        elif kind < 0.67:
            period = rng.uniform(max(18.0, width * 0.35), max(32.0, width * 0.95))
            ys = y0 + slope * (xs - width / 2.0) + bend * np.sin(
                2.0 * math.pi * xs / period + line_phase)
            if rng.random() < 0.45:
                period2 = period * rng.uniform(0.45, 0.62)
                phase2 = rng.uniform(0.0, 2.0 * math.pi)
                ys = ys + 0.35 * bend * np.sin(
                    2.0 * math.pi * xs / max(10.0, period2) + phase2)
        else:
            # Cubic Bezier through-line spanning the full width.
            p0 = np.array([0.0, y0], dtype=np.float32)
            p1 = np.array([width * rng.uniform(0.25, 0.38),
                           y0 + slope * width * 0.33 + rng.uniform(-0.30, 0.30) * height])
            p2 = np.array([width * rng.uniform(0.62, 0.75),
                           y0 + slope * width * 0.66 + rng.uniform(-0.30, 0.30) * height])
            p3 = np.array([width - 1.0, y0 + slope * width], dtype=np.float32)
            t = np.linspace(0.0, 1.0, len(xs), dtype=np.float32)[:, None]
            pts = ((1.0 - t) ** 3 * p0 + 3.0 * (1.0 - t) ** 2 * t * p1
                   + 3.0 * (1.0 - t) * t ** 2 * p2 + t ** 3 * p3)
            xs, ys = pts[:, 0], pts[:, 1]
        points = np.stack([xs, ys], axis=1).round().astype(np.int32)
        points[:, 0] = np.clip(points[:, 0], 0, max(0, width - 1))
        points[:, 1] = np.clip(points[:, 1], 0, max(0, height - 1))
        thickness = rng.choice(thickness_choices)
        cv2.polylines(line_mask, [points], False, 255, thickness, lineType=cv2.LINE_AA)
        line_color = np.array([rng.randint(*color_range) for _ in range(3)],
                              dtype=np.float32)[::-1]
        alpha = (line_mask.astype(np.float32) / 255.0 * rng.uniform(*alpha_range))[..., None]
        image = image * (1.0 - alpha) + line_color * alpha
    return image


def _add_salt_pepper(image: np.ndarray, np_rng: np.random.Generator, amount: float) -> np.ndarray:
    height, width = image.shape[:2]
    count = max(4, int(width * height * amount))
    ys = np_rng.integers(0, height, size=count)
    xs = np_rng.integers(0, width, size=count)
    vals = np.where(np_rng.random(count) < 0.5,
                    np_rng.uniform(0.0, 35.0, size=count),
                    np_rng.uniform(220.0, 255.0, size=count)).astype(np.float32)
    out = image.copy()
    out[ys, xs] = vals[:, None]
    return out


def _add_speckles(image: np.ndarray, rng: random.Random,
                  count_range: tuple[int, int] = (8, 28)) -> np.ndarray:
    height, width = image.shape[:2]
    hi = max(count_range[0], min(count_range[1], max(count_range[0], width * height // 80)))
    count = rng.randint(count_range[0], hi)
    speckle_mask = np.zeros((height, width), dtype=np.uint8)
    for _ in range(count):
        px = rng.randrange(width)
        py = rng.randrange(height)
        cv2.circle(speckle_mask, (px, py), rng.choice((1, 1, 2)), 255, -1, lineType=cv2.LINE_AA)
    speckle_color = np.array([rng.randint(20, 225) for _ in range(3)], dtype=np.float32)[::-1]
    alpha = (speckle_mask.astype(np.float32) / 255.0 * rng.uniform(0.35, 0.65))[..., None]
    return image * (1.0 - alpha) + speckle_color * alpha


def _stroke_or_outline_layers(rng: random.Random, mask: np.ndarray,
                              premult: np.ndarray | None = None):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    def morph(arr, op):
        if arr is None:
            return None
        return op(arr, kernel, iterations=1)

    ink = float(mask.sum())
    if rng.random() < 0.5:
        # Variable stroke thickness via morphological dilation or erosion.
        # Dilation is clamped to a single 3x3 pass so thin glyphs (I/1/l)
        # never thicken into solid blotches.
        if rng.random() < 0.55:
            dilated = cv2.dilate(mask, kernel, iterations=1)
            if ink > 0.0 and float(dilated.sum()) > 1.85 * ink:
                return mask, premult
            return dilated, morph(premult, cv2.dilate)
        eroded = cv2.erode(mask, kernel, iterations=1)
        if ink <= 0.0 or float(eroded.sum()) < 0.45 * ink:
            dilated = cv2.dilate(mask, kernel, iterations=1)
            if float(dilated.sum()) > 1.85 * ink:
                return mask, premult
            return dilated, morph(premult, cv2.dilate)
        return eroded, morph(premult, cv2.erode)
    # Hollow / outlined text: slightly thicken, then subtract the eroded interior.
    thick = cv2.dilate(mask, kernel, iterations=1)
    inner = cv2.erode(thick, kernel, iterations=1)
    outline = np.clip(thick - inner, 0.0, 1.0)
    fallback = float(outline.sum()) < 0.30 * float(thick.sum())
    if fallback:
        outline = np.clip(outline + 0.45 * mask, 0.0, 1.0)
    outline_pre = None
    if premult is not None:
        thick_pre = cv2.dilate(premult, kernel, iterations=1)
        inner_pre = cv2.erode(thick_pre, kernel, iterations=1)
        outline_pre = np.clip(thick_pre - inner_pre, 0.0, 255.0)
        if fallback:
            outline_pre = np.clip(outline_pre + 0.45 * premult, 0.0, 255.0)
    return outline, outline_pre


def _stroke_or_outline(rng: random.Random, mask: np.ndarray) -> np.ndarray:
    result, _ = _stroke_or_outline_layers(rng, mask, None)
    return result


def _per_char_foreground_colors(rng: random.Random, n: int) -> list[np.ndarray]:
    colors: list[np.ndarray] = []
    for _ in range(n):
        candidate = _deep_foreground_rgb(rng)
        for _ in range(2):
            if not colors or float(np.linalg.norm(candidate - colors[-1])) > 38.0:
                break
            candidate = _deep_foreground_rgb(rng)
        colors.append(candidate)
    return colors


def _draw_ghost_characters(rng: random.Random, fonts, background: np.ndarray) -> np.ndarray:
    """Draw faint, low-opacity background ghost glyphs behind the main text."""
    height, width = background.shape[:2]
    ghost_mask = np.zeros((height, width), dtype=np.float32)
    n_chars = rng.randint(1, 3)
    for _ in range(n_chars):
        ch = rng.choice(ALPHABET)
        size = max(12, int(height * rng.uniform(0.45, 0.80)))
        font = _font_at(rng.choice(fonts), size)
        bbox = font.getbbox(ch, anchor='ls')
        pad = 3
        gw = max(1, int(math.ceil(bbox[2] - bbox[0] + 2 * pad)))
        gh = max(1, int(math.ceil(bbox[3] - bbox[1] + 2 * pad)))
        glyph_image = Image.new('L', (gw, gh), 0)
        draw = ImageDraw.Draw(glyph_image)
        draw.text((pad - bbox[0], pad - bbox[1]), ch, font=font, fill=255, anchor='ls')
        glyph = np.asarray(glyph_image, dtype=np.float32) / 255.0
        angle = rng.uniform(-25.0, 25.0)
        if abs(angle) > 1.0:
            glyph = _rotate_glyph(glyph, angle)
        gx = rng.randint(-glyph.shape[1] // 3, max(0, width - glyph.shape[1] * 2 // 3))
        gy = rng.randint(-glyph.shape[0] // 3, max(0, height - glyph.shape[0] * 2 // 3))
        x0, y0 = max(0, gx), max(0, gy)
        x1, y1 = min(width, gx + glyph.shape[1]), min(height, gy + glyph.shape[0])
        if x1 > x0 and y1 > y0:
            patch = glyph[y0 - gy:y1 - gy, x0 - gx:x1 - gx]
            ghost_mask[y0:y1, x0:x1] = np.maximum(ghost_mask[y0:y1, x0:x1], patch)
    palette = ((120, 132, 145), (146, 134, 118), (128, 146, 126),
               (152, 128, 144), (168, 158, 120), (122, 142, 158))
    color = np.array(rng.choice(palette), dtype=np.float32)
    color = np.clip(color + np.array([rng.randint(-10, 10) for _ in range(3)],
                                     dtype=np.float32), 90, 190)
    alpha = (ghost_mask * rng.uniform(0.09, 0.16))[..., None]
    return np.clip(background * (1.0 - alpha) + color * alpha, 0.0, 255.0)


def _render_captcha_style(rng: random.Random, fonts, style: str, text: str) -> np.ndarray:
    per_char_colors = None
    if (style in ('slanted_noisy', 'overlapping', 'textured_bg', 'styled_degraded')
            and rng.random() < 0.40):
        per_char_colors = _per_char_foreground_colors(rng, len(text))
    if style in ('slanted_clean', 'slanted_noisy'):
        mask, premult = _compose_captcha_layers(
            rng, fonts, text,
            tracking_range=(-0.07, 0.02), scale_range=(0.88, 1.14),
            rotation_range=(-14.0, 14.0), shear_range=(-0.40, 0.40), shear_prob=0.72,
            global_shear_range=(-0.45, 0.45), global_shear_prob=1.0,
            warp_amp=(0.8, 3.2), warp_arc=4.0, scale_x_range=(0.75, 1.35),
            per_char_colors=per_char_colors)
    elif style == 'overlapping':
        mask, premult = _compose_captcha_layers(
            rng, fonts, text,
            tracking_range=(-0.22, -0.08), scale_range=(0.80, 1.22),
            rotation_range=(-22.0, 22.0), shear_range=(-0.20, 0.25), shear_prob=0.35,
            global_shear_range=(-0.20, 0.20), global_shear_prob=0.5,
            warp_amp=(0.4, 2.0), warp_arc=2.4, scale_x_range=(0.75, 1.35),
            per_char_colors=per_char_colors,
            vertical_jitter=(-0.14, 0.14), stagger_y=True)
    else:
        mask, premult = _compose_captcha_layers(
            rng, fonts, text,
            tracking_range=(-0.05, 0.04), scale_range=(0.88, 1.14),
            rotation_range=(-16.0, 16.0), shear_range=(-0.28, 0.28), shear_prob=0.55,
            global_shear_range=(-0.30, 0.30), global_shear_prob=0.5,
            warp_amp=(0.6, 2.6), warp_arc=3.0, scale_x_range=(0.75, 1.35),
            per_char_colors=per_char_colors)

    if style == 'styled_degraded':
        if premult is None:
            mask = _stroke_or_outline(rng, mask)
        else:
            mask, premult = _stroke_or_outline_layers(rng, mask, premult)
    height, width = mask.shape[:2]

    if style == 'slanted_clean':
        background = _light_background_rgb(rng, width, height, colorful=rng.random() < 0.35)
        foreground = _deep_foreground_rgb(rng)
    elif style == 'textured_bg':
        background = _textured_background_rgb(rng, width, height)
        foreground = _deep_foreground_rgb(rng)
    else:
        background = _light_background_rgb(rng, width, height, colorful=rng.random() < 0.45)
        foreground = (_deep_foreground_rgb(rng) if rng.random() < 0.65
                      else _foreground_rgb(rng, background))

    if style in ('textured_bg', 'slanted_noisy') and rng.random() < 0.25:
        background = _draw_ghost_characters(rng, fonts, background)

    if premult is None:
        foreground = _contrastive_foreground_rgb(rng, background, foreground)
        image = _mask_to_bgr(mask, background, foreground).astype(np.float32)
    else:
        premult = _enforce_premult_contrast(rng, background, mask, premult)
        composited = background * (1.0 - mask[..., None]) + premult
        image = np.clip(composited, 0.0, 255.0)[..., ::-1].astype(np.float32).copy()

    if style == 'slanted_clean':
        if rng.random() < 0.15:
            image = _draw_interference_lines(image, rng, 1, alpha_range=(0.18, 0.32),
                                             thickness_choices=(1,))
    elif style == 'slanted_noisy':
        image = _draw_interference_lines(image, rng, rng.randint(2, 5),
                                         alpha_range=(0.32, 0.62))
        if rng.random() < 0.30:
            image = _draw_interference_lines(
                image, rng, 1, alpha_range=(0.60, 0.90),
                thickness_choices=(1, 2, 3), color_range=(0, 45))
        np_rng = np.random.default_rng(rng.getrandbits(64))
        image = _add_salt_pepper(image, np_rng, rng.uniform(0.004, 0.016))
        if rng.random() < 0.5:
            image = _add_speckles(image, rng)
    elif style == 'overlapping':
        if rng.random() < 0.45:
            image = _draw_interference_lines(image, rng, rng.randint(1, 2),
                                             alpha_range=(0.22, 0.40),
                                             thickness_choices=(1,))
        if rng.random() < 0.30:
            image = _draw_interference_lines(
                image, rng, 1, alpha_range=(0.60, 0.90),
                thickness_choices=(1, 2, 3), color_range=(0, 45))
        if rng.random() < 0.5:
            np_rng = np.random.default_rng(rng.getrandbits(64))
            image = _add_salt_pepper(image, np_rng, rng.uniform(0.002, 0.008))
    elif style == 'textured_bg':
        if rng.random() < 0.40:
            image = _draw_interference_lines(image, rng, rng.randint(1, 2),
                                             alpha_range=(0.20, 0.35),
                                             thickness_choices=(1,))
        if rng.random() < 0.30:
            np_rng = np.random.default_rng(rng.getrandbits(64))
            image = _add_salt_pepper(image, np_rng, rng.uniform(0.002, 0.006))
    else:  # styled_degraded
        if rng.random() < 0.20:
            image = _draw_interference_lines(image, rng, 1, alpha_range=(0.18, 0.32),
                                             thickness_choices=(1,))
        if rng.random() < 0.30:
            image = _draw_interference_lines(
                image, rng, 1, alpha_range=(0.60, 0.90),
                thickness_choices=(1, 2, 3), color_range=(0, 45))
        if rng.random() < 0.25:
            np_rng = np.random.default_rng(rng.getrandbits(64))
            image = _add_salt_pepper(image, np_rng, rng.uniform(0.002, 0.006))

    out = np.clip(image, 0, 255).astype(np.uint8)
    if style == 'styled_degraded':
        if rng.random() < 0.50:
            out = cv2.GaussianBlur(out, (3, 3), rng.uniform(0.35, 0.85))
        if rng.random() < 0.40:
            height, width = out.shape[:2]
            factor = rng.uniform(0.55, 0.82)
            small = cv2.resize(out, (max(4, round(width * factor)), max(4, round(height * factor))),
                               interpolation=cv2.INTER_AREA)
            out = cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)
        if rng.random() < 0.45:
            out = _jpeg(out, rng, (42, 82))
    return np.ascontiguousarray(out, dtype=np.uint8)


def render_captcha_style(rng: random.Random, fonts, style: str,
                         text: str | None = None) -> tuple[np.ndarray, str, str]:
    """Render one captcha sample in a specific sub-style, deterministically."""
    if style not in CAPTCHA_STYLES:
        raise ValueError(f'unknown captcha style: {style}')
    if not fonts:
        raise ValueError('fonts must not be empty')
    if not text:
        text = _sample_captcha_text(rng)
    if any(ch not in ALPHABET for ch in text):
        raise ValueError(f'invalid text: {text!r}')
    image = _render_captcha_style(rng, fonts, style, text)
    return image, text, style


def _render_captcha(rng: random.Random, fonts, text: str | None = None) -> np.ndarray:
    style = rng.choices(CAPTCHA_STYLES, weights=CAPTCHA_STYLE_WEIGHTS, k=1)[0]
    if not text:
        text = _sample_captcha_text(rng)
    return _render_captcha_style(rng, fonts, style, text)


# ---------------------------------------------------------------------------
# Degradation


def _rotate_expand(image: np.ndarray, angle: float, scale: float = 1.0) -> np.ndarray:
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, scale)
    cos = abs(matrix[0, 0])
    sin = abs(matrix[0, 1])
    new_w = max(1, int(math.ceil(height * sin + width * cos)))
    new_h = max(1, int(math.ceil(height * cos + width * sin)))
    matrix[0, 2] += new_w / 2.0 - width / 2.0
    matrix[1, 2] += new_h / 2.0 - height / 2.0
    return cv2.warpAffine(image, matrix, (new_w, new_h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def _perspective_tilt(image: np.ndarray, rng: random.Random) -> np.ndarray:
    height, width = image.shape[:2]
    fx = rng.uniform(0.02, 0.075)
    fy = rng.uniform(0.02, 0.065)
    src = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    dst = src.copy()
    dst[0] += (rng.uniform(-fx, fx) * width, rng.uniform(-fy, fy) * height)
    dst[1] += (rng.uniform(-fx, fx) * width, rng.uniform(-fy, fy) * height)
    dst[2] += (rng.uniform(-fx, fx) * width, rng.uniform(-fy, fy) * height)
    dst[3] += (rng.uniform(-fx, fx) * width, rng.uniform(-fy, fy) * height)
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(image, matrix, (width, height), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)


def _motion_kernel(rng: random.Random) -> np.ndarray:
    length = rng.choice((3, 5, 7, 9))
    kernel = np.zeros((length, length), dtype=np.float32)
    angle = rng.uniform(0.0, math.pi)
    c = length // 2
    dx, dy = math.cos(angle), math.sin(angle)
    for i in range(length):
        t = i - c
        x = int(round(c + t * dx))
        y = int(round(c + t * dy))
        if 0 <= x < length and 0 <= y < length:
            kernel[y, x] = 1.0
    if kernel.sum() == 0:
        kernel[c, c] = 1.0
    return kernel / kernel.sum()


def _local_lighting(image: np.ndarray, rng: random.Random, strength: tuple[float, float]) -> np.ndarray:
    height, width = image.shape[:2]
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    cx = rng.uniform(0.0, width)
    cy = rng.uniform(0.0, height)
    sigma = max(2.0, max(width, height) * rng.uniform(0.28, 0.75))
    blob = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma * sigma)))[..., None]
    out = image.astype(np.float32)
    if rng.random() < 0.5:
        out *= 1.0 - blob * rng.uniform(*strength)
    else:
        amount = blob * rng.uniform(*strength)
        out = out * (1.0 - amount) + 255.0 * amount
    return np.clip(out, 0, 255).astype(np.uint8)


def _optical(image: np.ndarray, rng: random.Random, *, brightness: float,
             contrast: tuple[float, float], lighting: tuple[float, float]) -> np.ndarray:
    gain = rng.uniform(*contrast)
    bias = rng.uniform(-brightness, brightness)
    out = np.clip(image.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        out = _local_lighting(out, rng, lighting)
    return out


def _jpeg(image: np.ndarray, rng: random.Random, quality: tuple[int, int]) -> np.ndarray:
    q = rng.randint(*quality)
    ok, buffer = cv2.imencode('.jpg', image, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    if not ok:
        return image
    decoded = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    return decoded if decoded is not None else image


def _noise(image: np.ndarray, np_rng: np.random.Generator, sigma: tuple[float, float]) -> np.ndarray:
    amount = np_rng.normal(0.0, np_rng.uniform(*sigma), image.shape).astype(np.float32)
    return np.clip(image.astype(np.float32) + amount, 0, 255).astype(np.uint8)


def _crop_margins(image: np.ndarray, rng: random.Random, fraction: tuple[float, float]) -> np.ndarray:
    height, width = image.shape[:2]
    left = int(width * rng.uniform(*fraction))
    right = int(width * rng.uniform(*fraction))
    top = int(height * rng.uniform(*fraction))
    bottom = int(height * rng.uniform(*fraction))
    max_drop_x = max(0, width - max(6, int(width * 0.78)))
    max_drop_y = max(0, height - max(6, int(height * 0.78)))
    total_x = left + right
    if total_x > max_drop_x and total_x > 0:
        scale = max_drop_x / total_x
        left, right = int(left * scale), int(right * scale)
    total_y = top + bottom
    if total_y > max_drop_y and total_y > 0:
        scale = max_drop_y / total_y
        top, bottom = int(top * scale), int(bottom * scale)
    new_h, new_w = height - top - bottom, width - left - right
    if new_h < 6 or new_w < 6:
        return image
    return image[top:height - bottom, left:width - right].copy()


def _expand_margins(image: np.ndarray, rng: random.Random,
                    max_px: int = 6) -> np.ndarray:
    top = rng.randint(0, max_px)
    bottom = rng.randint(0, max_px)
    left = rng.randint(0, max_px)
    right = rng.randint(0, max_px)
    if not (top or bottom or left or right):
        return image
    if rng.random() < 0.6:
        return cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_REPLICATE)
    border = np.concatenate([
        image[0, :, :], image[-1, :, :], image[:, 0, :], image[:, -1, :]], axis=0)
    color = np.median(border.astype(np.float32), axis=0)
    value = tuple(int(round(float(v))) for v in color[:3])
    return cv2.copyMakeBorder(image, top, bottom, left, right,
                              cv2.BORDER_CONSTANT, value=value)


def _degrade_scene(image: np.ndarray, rng: random.Random, np_rng: np.random.Generator) -> np.ndarray:
    out = image
    # Perspective / affine tilt up to +-14 degrees.
    if rng.random() < 0.62:
        if rng.random() < 0.35:
            out = _perspective_tilt(out, rng)
        else:
            angle = rng.uniform(-14.0, 14.0)
            out = _rotate_expand(out, angle, rng.uniform(0.94, 1.06))
    # Blur: Gaussian or motion.
    if rng.random() < 0.38:
        if rng.random() < 0.55:
            k = rng.choice((3, 3, 5))
            out = cv2.GaussianBlur(out, (k, k), rng.uniform(0.4, 1.5))
        else:
            out = cv2.filter2D(out, -1, _motion_kernel(rng), borderType=cv2.BORDER_REPLICATE)
    # Low-resolution resampling.
    if rng.random() < 0.38:
        height, width = out.shape[:2]
        factor = rng.uniform(0.45, 0.85)
        small = cv2.resize(out, (max(4, round(width * factor)), max(4, round(height * factor))),
                           interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)
    # Brightness / contrast / local shadow or glare.
    if rng.random() < 0.62:
        out = _optical(out, rng, brightness=32.0, contrast=(0.72, 1.38), lighting=(0.12, 0.36))
    # JPEG compression artifacts.
    if rng.random() < 0.38:
        out = _jpeg(out, rng, (35, 88))
    # Sensor / print noise.
    if rng.random() < 0.48:
        out = _noise(out, np_rng, (1.5, 9.0))
    # Random margin crops on each side.
    if rng.random() < 0.55:
        out = _crop_margins(out, rng, (0.0, 0.075))
    return np.ascontiguousarray(out, dtype=np.uint8)


def render_sample(rng: random.Random, fonts, mode: str | None = None,
                  text: str | None = None) -> tuple[np.ndarray, str, str]:
    """Render one synthetic sample.

    Returns ``(img_bgr, text, render_mode)`` where ``img_bgr`` is uint8 BGR.
    ``fonts`` may contain font paths or PIL font objects.  ``mode`` is one of
    ``clean_varied``, ``scene_degraded``, ``distorted_captcha`` (randomly
    chosen when omitted).
    """
    if mode is None:
        mode = rng.choice(RENDER_MODES)
    if mode not in RENDER_MODES:
        raise ValueError(f'unknown render mode: {mode}')
    if not fonts:
        raise ValueError('fonts must not be empty')
    if text is None:
        if mode == 'distorted_captcha':
            text = _sample_captcha_text(rng)
        else:
            text = sample_text(rng)
    if not text or any(ch not in ALPHABET for ch in text):
        raise ValueError(f'invalid text: {text!r}')

    if mode == 'clean_varied':
        image = _render_clean(rng, fonts, text)
    elif mode == 'distorted_captcha':
        image = _render_captcha(rng, fonts, text)
    else:
        clean = _render_clean(rng, fonts, text)
        np_rng = np.random.default_rng(rng.getrandbits(64))
        image = _degrade_scene(clean, rng, np_rng)
    image = np.ascontiguousarray(image, dtype=np.uint8)
    if image.ndim != 3 or image.shape[2] != 3 or image.shape[0] < 2 or image.shape[1] < 2:
        raise RuntimeError(f'invalid rendered sample shape: {image.shape}')
    return image, text, mode


def degrade_real(img_bgr: np.ndarray, rng: random.Random) -> np.ndarray:
    """Apply light, controllable degradation to a real BGR training crop."""
    image = np.asarray(img_bgr)
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 4:
        image = image[:, :, :3]
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f'expected BGR image, got shape {image.shape}')
    out = np.ascontiguousarray(image.copy())
    np_rng = np.random.default_rng(rng.getrandbits(64))

    if rng.random() < 0.30 and min(out.shape[:2]) >= 8:
        if rng.random() < 0.25:
            out = _perspective_tilt(out, rng)
        else:
            out = _rotate_expand(out, rng.uniform(-5.0, 5.0), rng.uniform(0.97, 1.03))
    if rng.random() < 0.14:
        out = cv2.GaussianBlur(out, (3, 3), rng.uniform(0.3, 0.85))
    if rng.random() < 0.36:
        out = _optical(out, rng, brightness=18.0, contrast=(0.86, 1.16), lighting=(0.05, 0.16))
    if rng.random() < 0.26:
        out = _jpeg(out, rng, (50, 90))
    if rng.random() < 0.22:
        out = _noise(out, np_rng, (0.8, 4.5))
    if rng.random() < 0.40:
        out = _crop_margins(out, rng, (0.0, 0.05))
    if rng.random() < 0.35:
        out = _expand_margins(out, rng, max_px=6)
    return np.ascontiguousarray(out, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Unified preprocessing


def resize_line(img_bgr: np.ndarray, width: int, height: int, stretch: float = 1.0,
                pad_mode: str = 'replicate') -> np.ndarray:
    """Half-pixel bilinear resize and pad to (height, width).

    Returns uint8 BGR HxWx3.  Scaled content is clipped to at most ``width``
    columns (minimum 12) using the same aspect scaling as the runtime reader.
    ``pad_mode='zero'`` fills unused columns with 128 (the mid-gray equivalent
    of the legacy normalized zero-padding) for compatibility checks;
    ``pad_mode='replicate'`` repeats the last image column to avoid that
    mid-gray artifact.
    """
    if pad_mode not in ('zero', 'replicate'):
        raise ValueError(f'unknown pad_mode: {pad_mode}')
    image = np.asarray(img_bgr)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f'expected BGR image, got shape {image.shape}')
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if width < 1 or height < 1 or stretch <= 0:
        raise ValueError('width, height and stretch must be positive')
    h, w = image.shape[:2]
    if h < 1 or w < 1:
        raise ValueError('image must not be empty')
    size = max(12, min(width, round(w * height * stretch / h)))
    size = max(1, min(width, size))

    # Half-pixel coordinate mapping, matching src/reader.cpp and train/general.py.
    x = np.clip((np.arange(size, dtype=np.float64) + 0.5) * w / size - 0.5, 0.0, w - 1.0)
    y = np.clip((np.arange(height, dtype=np.float64) + 0.5) * h / height - 0.5, 0.0, h - 1.0)
    x0 = x.astype(np.int64)
    y0 = y.astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (x - x0)[None, :, None]
    fy = (y - y0)[:, None, None]

    top = image[y0[:, None], x0[None, :]].astype(np.float64)
    top_right = image[y0[:, None], x1[None, :]].astype(np.float64)
    bottom = image[y1[:, None], x0[None, :]].astype(np.float64)
    bottom_right = image[y1[:, None], x1[None, :]].astype(np.float64)
    upper = top + (top_right - top) * fx
    lower = bottom + (bottom_right - bottom) * fx
    sampled = np.floor(upper + (lower - upper) * fy + 0.5).astype(np.uint8)

    if pad_mode == 'zero':
        out = np.full((height, width, 3), 128, dtype=np.uint8)
    else:
        out = np.empty((height, width, 3), dtype=np.uint8)
        out[:] = sampled[:, -1:, :]
    out[:, :size] = sampled
    return out


# ---------------------------------------------------------------------------
# CLI preview and benchmark


def _load_label_font(fonts, size: int = 13):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        try:
            return _font_at(fonts[0], size)
        except Exception:
            return ImageFont.load_default()


def make_preview(path: str | Path, count: int = 48, fonts: list[str] | None = None,
                 seed: int = 2026, columns: int = 4) -> Path:
    fonts = fonts or [str(p) for p in discover_fonts()]
    if not fonts:
        raise RuntimeError('no usable training fonts found')
    if count < 1:
        raise ValueError('count must be positive')
    rng = random.Random(seed)
    tile_w, tile_img_h, caption_h, gap = 344, 62, 17, 4
    tile_h = tile_img_h + caption_h + gap
    columns = min(columns, max(1, count))
    rows = int(math.ceil(count / columns))
    sheet = Image.new('RGB', (columns * tile_w, rows * tile_h), (245, 245, 245))
    draw = ImageDraw.Draw(sheet)
    caption_font = _load_label_font(fonts, 12)

    for i in range(count):
        text_mode = TEXT_MODES[i % len(TEXT_MODES)]
        render_mode = RENDER_MODES[(i // len(TEXT_MODES)) % len(RENDER_MODES)]
        text = sample_text(rng, mode=text_mode)
        image, text, used_mode = render_sample(rng, fonts, mode=render_mode, text=text)
        rgb = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        scale = min((tile_w - 8) / rgb.width, (tile_img_h - 4) / rgb.height)
        new_size = (max(1, int(round(rgb.width * scale))), max(1, int(round(rgb.height * scale))))
        if new_size != rgb.size:
            rgb = rgb.resize(new_size, Image.Resampling.LANCZOS)
        cx = (i % columns) * tile_w
        cy = (i // columns) * tile_h
        cell = Image.new('RGB', (tile_w - 2, tile_img_h + caption_h), (255, 255, 255))
        cell.paste(rgb, ((cell.width - rgb.width) // 2, (tile_img_h - rgb.height) // 2))
        caption = f'{i:02d} {used_mode} | {text_mode} | {text}'
        cell_draw = ImageDraw.Draw(cell)
        cell_draw.text((4, tile_img_h + 1), caption, fill=(35, 35, 35), font=caption_font)
        cell_draw.rectangle((0, 0, cell.width - 1, cell.height - 1), outline=(205, 205, 205))
        sheet.paste(cell, (cx + 1, cy + 1))
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(target)
    return target


def bench(count: int = 240, fonts: list[str] | None = None, seed: int = 2027) -> float:
    """Measure single-core end-to-end synthesis throughput in samples/sec."""
    cv2.setNumThreads(1)
    fonts = fonts or [str(p) for p in discover_fonts()]
    if not fonts:
        raise RuntimeError('no usable training fonts found')
    rng = random.Random(seed)
    total_pixels = 0
    started = time.perf_counter()
    for i in range(count):
        text_mode = TEXT_MODES[i % len(TEXT_MODES)]
        render_mode = RENDER_MODES[i % len(RENDER_MODES)]
        text = sample_text(rng, mode=text_mode)
        image, _, _ = render_sample(rng, fonts, mode=render_mode, text=text)
        total_pixels += int(image.shape[0]) * int(image.shape[1])
    elapsed = max(1e-9, time.perf_counter() - started)
    rate = count / elapsed
    print(f'bench: {count} samples in {elapsed:.3f}s = {rate:.1f} samples/sec '
          f'(single core, {len(fonts)} fonts, {total_pixels} px)')
    return rate


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview', type=Path, help='write a preview collage PNG')
    parser.add_argument('--count', type=int, default=48, help='preview sample count')
    parser.add_argument('--seed', type=int, default=2026, help='preview/benchmark seed')
    parser.add_argument('--bench', action='store_true', help='measure single-core samples/sec')
    parser.add_argument('--bench-count', type=int, default=240, help='benchmark sample count')
    parser.add_argument('--font', action='append', default=None,
                        help='explicit TTF path (repeatable); default discovers train fonts')
    args = parser.parse_args(argv)

    fonts = args.font if args.font else discover_fonts()
    fonts = [str(p) for p in fonts]
    if not fonts:
        raise SystemExit('no usable training fonts found')
    if args.preview:
        target = make_preview(args.preview, args.count, fonts, args.seed)
        print(f'preview: {target} ({args.count} samples, {len(fonts)} training fonts)')
    if args.bench:
        bench(args.bench_count, fonts, args.seed + 1)
    if not args.preview and not args.bench:
        print(f'available training fonts: {len(fonts)}')
        for path in fonts:
            print(path)


if __name__ == '__main__':
    main()
