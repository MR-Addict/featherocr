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
)
CONFUSABLE_CHARS = tuple(dict.fromkeys(c for group in CONFUSABLE_GROUPS for c in group))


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
    return hashes


def discover_fonts(extra_dirs: list[str | Path] | None = None) -> list[Path]:
    """List usable training TTF fonts, excluding reserved blind/transfer fonts."""
    dirs = [Path('out/data/fonts'), Path('out/data'), Path('out/v07/fonts')]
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
    foreground = _foreground_rgb(rng, background)
    return _mask_to_bgr(mask, background, foreground)


def _render_captcha(rng: random.Random, fonts, text: str | None = None) -> np.ndarray:
    if not text:
        text = sample_text(rng)
    font_spec = rng.choice(fonts)
    size = rng.randint(22, 40)
    font = _font_at(font_spec, size)
    tracking = rng.uniform(-0.10, 0.02) * size

    ascent, descent = font.getmetrics()
    pad = 5
    cell_height = ascent + descent + 2 * pad
    advances = [max(4.0, font.getlength(ch)) for ch in text]
    total_advance = sum(advances) + tracking * (len(text) - 1)
    side_margin = int(size * 0.8 + total_advance * 0.14 + 10)
    v_margin = int(size * 0.5 + 8)
    width = max(24, int(math.ceil(total_advance * 1.14)) + 2 * (pad + side_margin))
    height = max(24, cell_height + 2 * v_margin)

    canvas = np.zeros((height, width), dtype=np.float32)
    cursor = float(side_margin + pad)
    center_y = v_margin + cell_height / 2.0
    for ch, advance in zip(text, advances):
        bbox = font.getbbox(ch, anchor='ls')
        left_shift = -min(0, bbox[0])
        cell_width = int(math.ceil(max(advance, bbox[2] - min(0, bbox[0])))) + 2 * pad
        glyph = Image.new('L', (max(1, cell_width), max(1, cell_height)), 0)
        draw = ImageDraw.Draw(glyph)
        draw.text((pad + left_shift, pad + ascent), ch, font=font, fill=255, anchor='ls')

        scale = rng.uniform(0.88, 1.14)
        if abs(scale - 1.0) > 0.015:
            new_size = (max(1, round(glyph.width * scale)), max(1, round(glyph.height * scale)))
            glyph = glyph.resize(new_size, Image.Resampling.LANCZOS)
        angle = rng.uniform(-18.0, 18.0)
        if abs(angle) > 0.2:
            glyph = glyph.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=0)

        cx = cursor + advance * scale / 2.0
        cy = center_y + rng.uniform(-0.11, 0.11) * size
        gx = int(round(cx - glyph.width / 2.0))
        gy = int(round(cy - glyph.height / 2.0))
        ga = np.asarray(glyph, dtype=np.float32) / 255.0
        x0, y0 = max(0, gx), max(0, gy)
        x1, y1 = min(width, gx + ga.shape[1]), min(height, gy + ga.shape[0])
        if x1 > x0 and y1 > y0:
            patch = ga[y0 - gy:y1 - gy, x0 - gx:x1 - gx]
            canvas[y0:y1, x0:x1] = np.maximum(canvas[y0:y1, x0:x1], patch)
        cursor += advance * scale + tracking

    # Light sinusoidal / arc warp of the text mask.
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    phase = rng.uniform(0.0, 2.0 * math.pi)
    period = rng.uniform(max(24.0, width * 0.45), max(48.0, width * 1.15))
    amplitude = rng.uniform(0.6, 2.8)
    arc = rng.uniform(-3.0, 3.0)
    xn = (xx - width / 2.0) / max(1.0, width / 2.0)
    map_x = xx + 0.35 * np.sin(2.0 * math.pi * yy / max(24.0, height * 1.5) + phase)
    map_y = yy + amplitude * np.sin(2.0 * math.pi * xx / period + phase) + arc * xn * xn
    warped = cv2.remap(canvas, map_x, map_y, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # Tight-crop the warped mask to its nonempty ink region so captcha samples
    # do not waste network width on large blank margins.
    ink = warped > 0.05
    ys, xs = np.nonzero(ink)
    if xs.size and ys.size:
        pad_x = rng.randint(4, 12)
        pad_y = rng.randint(3, 8)
        x0 = max(0, int(xs.min()) - pad_x)
        x1 = min(width, int(xs.max()) + 1 + pad_x)
        y0 = max(0, int(ys.min()) - pad_y)
        y1 = min(height, int(ys.max()) + 1 + pad_y)
        warped = np.ascontiguousarray(warped[y0:y1, x0:x1])
        height, width = warped.shape[:2]

    background = _background_rgb(rng, width, height)
    foreground = _foreground_rgb(rng, background)
    image = _mask_to_bgr(warped, background, foreground).astype(np.float32)

    # 1-3 light interference lines / arcs or sparse speckle noise.
    draw_lines = rng.random() < 0.68
    n_lines = rng.randint(1, 3) if draw_lines else 0
    if n_lines:
        line_color = np.array([rng.randint(35, 215) for _ in range(3)], dtype=np.float32)[::-1]
        for _ in range(n_lines):
            line_mask = np.zeros((height, width), dtype=np.uint8)
            y0 = rng.uniform(0.12, 0.88) * height
            slope = rng.uniform(-0.18, 0.18)
            bend = rng.uniform(-0.22, 0.22) * height
            line_phase = rng.uniform(0.0, 2.0 * math.pi)
            xs = np.linspace(0, width - 1, max(12, width // 4))
            ys = y0 + slope * (xs - width / 2.0) + bend * np.sin(
                2.0 * math.pi * xs / max(20.0, width) + line_phase)
            points = np.stack([xs, ys], axis=1).round().astype(np.int32)
            thickness = rng.choice((1, 1, 2))
            cv2.polylines(line_mask, [points], False, 255, thickness, lineType=cv2.LINE_AA)
            alpha = (line_mask.astype(np.float32) / 255.0 * rng.uniform(0.35, 0.62))[..., None]
            image = image * (1.0 - alpha) + line_color * alpha
    if (not n_lines) or rng.random() < 0.45:
        speckle_mask = np.zeros((height, width), dtype=np.uint8)
        count = rng.randint(10, max(14, int(width * height * 0.0014)))
        for _ in range(count):
            px = rng.randrange(width)
            py = rng.randrange(height)
            cv2.circle(speckle_mask, (px, py), rng.choice((1, 1, 2)), 255, -1, lineType=cv2.LINE_AA)
        speckle_color = np.array([rng.randint(20, 225) for _ in range(3)], dtype=np.float32)[::-1]
        alpha = (speckle_mask.astype(np.float32) / 255.0 * rng.uniform(0.35, 0.65))[..., None]
        image = image * (1.0 - alpha) + speckle_color * alpha

    return np.clip(image, 0, 255).astype(np.uint8).copy()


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

    if rng.random() < 0.22 and min(out.shape[:2]) >= 8:
        if rng.random() < 0.3:
            out = _perspective_tilt(out, rng)
        else:
            out = _rotate_expand(out, rng.uniform(-3.5, 3.5), rng.uniform(0.98, 1.02))
    if rng.random() < 0.14:
        out = cv2.GaussianBlur(out, (3, 3), rng.uniform(0.3, 0.85))
    if rng.random() < 0.36:
        out = _optical(out, rng, brightness=18.0, contrast=(0.86, 1.16), lighting=(0.05, 0.16))
    if rng.random() < 0.26:
        out = _jpeg(out, rng, (50, 90))
    if rng.random() < 0.22:
        out = _noise(out, np_rng, (0.8, 4.5))
    if rng.random() < 0.32:
        out = _crop_margins(out, rng, (0.0, 0.025))
        if rng.random() < 0.4:
            top = rng.randint(0, 3)
            bottom = rng.randint(0, 3)
            left = rng.randint(0, 3)
            right = rng.randint(0, 3)
            if top or bottom or left or right:
                out = cv2.copyMakeBorder(out, top, bottom, left, right, cv2.BORDER_REPLICATE)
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
