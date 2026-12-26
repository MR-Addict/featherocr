"""Multi-engine synthetic CAPTCHA renderer (v0.12).

Three structurally distinct rendering engines built on the existing
``train/online_synth.py`` drawing/font/degradation helpers:

* ``classic_bar_wave``      - classic PHP/Python/Java style: roomy paper
  background, independently rotated glyphs on a sine baseline, and 1-3
  high-opacity bars/curves crossing the middle of the text.
* ``tps_mesh_captcha``      - smooth random 2D mesh (TPS-like) distortion of
  the whole image with grid background, per-character colours and variable
  stroke weight; foreground/background luma contrast is >= 65.
* ``occluded_clutter_captcha`` - moderate negative tracking (single line,
  strictly left-to-right), Bezier arcs, thin circles/ellipses/polylines,
  low-opacity ghost glyphs, 20% dark-background inverted samples and
  blur/downsample/JPEG degradation.

All images returned are uint8 BGR ndarrays of shape (H, W, 3).  Text is
sampled uniformly from the 62-character alphabet (digits + ASCII letters);
``k``/``x`` counts stay balanced by construction.  Only fonts returned by
``online_synth.discover_fonts()`` are ever used.
"""

from __future__ import annotations

import argparse
import math
import random
import string
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:  # pragma: no cover - both script and package import styles
    from . import online_synth as synth
    from .online_synth import ALPHABET, discover_fonts
except ImportError:  # pragma: no cover
    import online_synth as synth
    from online_synth import ALPHABET, discover_fonts

ENGINES = ('classic_bar_wave', 'tps_mesh_captcha', 'occluded_clutter_captcha')
ENGINE_WEIGHTS = (0.34, 0.33, 0.33)


# ---------------------------------------------------------------------------
# Shared helpers


def sample_uniform_text(rng: random.Random, length_range: tuple[int, int] = (4, 6)) -> str:
    """Sample a CAPTCHA string with every character uniformly from ALPHABET."""
    length = rng.randint(*length_range)
    return ''.join(rng.choice(ALPHABET) for _ in range(length))


def _clamp_font_size(font_spec, size: int) -> ImageFont.FreeTypeFont:
    return synth._font_at(font_spec, max(8, int(size)))


def _glyph_mask(ch: str, font: ImageFont.FreeTypeFont) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Render one glyph to a tight-ish float mask with anchor 'ls'."""
    bbox = font.getbbox(ch, anchor='ls')
    pad = 3
    left = min(0, bbox[0])
    top = min(0, bbox[1])
    width = max(1, int(math.ceil(bbox[2] - left + 2 * pad)))
    height = max(1, int(math.ceil(bbox[3] - top + 2 * pad)))
    image = Image.new('L', (width, height), 0)
    draw = ImageDraw.Draw(image)
    draw.text((pad - left, pad - top), ch, font=font, fill=255, anchor='ls')
    glyph = np.asarray(image, dtype=np.float32) / 255.0
    return glyph, (left, top, bbox[2], bbox[3])


def _paper_background(rng: random.Random, np_rng: np.random.Generator,
                      width: int, height: int) -> np.ndarray:
    """Light noisy paper / near-white web captcha background (float RGB)."""
    base = np.array([rng.randint(232, 255) for _ in range(3)], dtype=np.float32)
    if rng.random() < 0.35:
        tint = np.array([rng.randint(-18, 10), rng.randint(-14, 14), rng.randint(-18, 10)],
                        dtype=np.float32)
        base = np.clip(base + tint, 205, 255)
    if rng.random() < 0.55:
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        if rng.random() < 0.5:
            t = xx / max(1, width - 1)
        else:
            t = yy / max(1, height - 1)
        delta = np.array([rng.randint(-12, 12) for _ in range(3)], dtype=np.float32)
        bg = base[None, None, :] + delta[None, None, :] * (t[..., None] - 0.5)
    else:
        bg = np.broadcast_to(base, (height, width, 3)).astype(np.float32).copy()
    # Fine paper grain + a few soft blotches.
    grain = np_rng.normal(0.0, rng.uniform(1.2, 3.6), (height, width, 1)).astype(np.float32)
    bg = bg + grain
    if rng.random() < 0.45:
        blotch = np_rng.normal(0.0, 1.0, (max(2, height // 6), max(2, width // 6), 1)).astype(np.float32)
        blotch = cv2.resize(blotch[:, :, 0], (width, height), interpolation=cv2.INTER_CUBIC)[..., None]
        bg = bg + blotch * rng.uniform(2.0, 5.0)
    return np.clip(bg, 0.0, 255.0)


def _dark_background(rng: random.Random, width: int, height: int) -> np.ndarray:
    c1 = np.array([rng.randint(8, 54) for _ in range(3)], dtype=np.float32)
    c2 = np.clip(c1 + np.array([rng.randint(-8, 28) for _ in range(3)], dtype=np.float32), 0, 90)
    if rng.random() < 0.55:
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        t = (xx / max(1, width - 1) + yy / max(1, height - 1)) * 0.5
        return c1[None, None, :] * (1.0 - t[..., None]) + c2[None, None, :] * t[..., None]
    return np.broadcast_to(c1, (height, width, 3)).astype(np.float32).copy()


def _paste_mask(canvas: np.ndarray, glyph: np.ndarray, cx: float, cy: float) -> None:
    height, width = canvas.shape[:2]
    gx = int(round(cx - glyph.shape[1] / 2.0))
    gy = int(round(cy - glyph.shape[0] / 2.0))
    x0, y0 = max(0, gx), max(0, gy)
    x1, y1 = min(width, gx + glyph.shape[1]), min(height, gy + glyph.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    patch = glyph[y0 - gy:y1 - gy, x0 - gx:x1 - gx]
    region = canvas[y0:y1, x0:x1]
    np.maximum(region, patch, out=region)


def _palette_color(rng: random.Random) -> np.ndarray:
    base = synth._deep_foreground_rgb(rng)
    return np.clip(base, 0.0, 190.0)


# ---------------------------------------------------------------------------
# Engine 1: classic_bar_wave


def _ink_bbox(mask: np.ndarray, threshold: float = 0.08):
    ys, xs = np.nonzero(mask > threshold)
    if not xs.size:
        return 0, mask.shape[1], 0, mask.shape[0]
    return int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1


def _render_classic_bar_wave(rng: random.Random, fonts, text: str) -> np.ndarray:
    width = rng.randint(140, 240)
    # Keep a natural CAPTCHA frame aspect so tall text (45-68% height) fits
    # horizontally without clipping.
    aspect = rng.uniform(2.80, 3.60)
    height = max(48, min(90, int(round(width / aspect))))
    np_rng = np.random.default_rng(rng.getrandbits(64))
    background = _paper_background(rng, np_rng, width, height)

    font_spec = rng.choice(fonts)
    target_h_frac = rng.uniform(0.45, 0.68)
    target_ink_h = height * target_h_frac
    # Approximate cap-height ratio (~0.72 * em) and fit within 88% frame width.
    font_size = max(12, int(round(target_ink_h / 0.72)))
    font = _clamp_font_size(font_spec, font_size)
    tracking = rng.uniform(-0.06, 0.03) * font_size
    advances = [max(3.0, font.getlength(ch)) for ch in text]
    total = sum(advances) + tracking * max(0, len(text) - 1)
    max_text_w = width * 0.92
    if total > max_text_w:
        font_size = max(8, int(font_size * max_text_w / max(1.0, total)))
        font = _clamp_font_size(font_spec, font_size)
        tracking = rng.uniform(-0.06, 0.03) * font_size
        advances = [max(3.0, font.getlength(ch)) for ch in text]
        total = sum(advances) + tracking * max(0, len(text) - 1)

    # Render onto a comfortable temporary canvas, then crop ink and scale to
    # the requested 45-68% frame height (width capped at 88%).
    canvas_h = max(height * 2, int(font_size * 2.6))
    canvas_w = max(width * 2, int(math.ceil(total)) + font_size * 2 + 16)
    mask = np.zeros((canvas_h, canvas_w), dtype=np.float32)
    start_x = max(font_size * 0.5, (canvas_w - total) / 2.0)
    center_y = canvas_h / 2.0 + rng.uniform(-0.04, 0.04) * height
    wave_amp = rng.uniform(0.025, 0.075) * height
    wave_period = rng.uniform(max(30.0, width * 0.45), max(55.0, width * 1.15))
    wave_phase = rng.uniform(0.0, 2.0 * math.pi)

    cursor = start_x
    for idx, (ch, advance) in enumerate(zip(text, advances)):
        glyph, _ = _glyph_mask(ch, font)
        angle = rng.uniform(-20.0, 20.0)
        if abs(angle) > 0.5:
            glyph = synth._rotate_glyph(glyph, angle)
        # Lighter scale jitter while keeping strict left-to-right order.
        scale = rng.uniform(0.92, 1.08)
        if abs(scale - 1.0) > 0.02:
            new_size = (max(1, round(glyph.shape[1] * scale)),
                        max(1, round(glyph.shape[0] * scale)))
            glyph = cv2.resize(glyph, new_size, interpolation=cv2.INTER_LINEAR)
        char_cx = cursor + advance / 2.0
        wave_dy = wave_amp * math.sin(2.0 * math.pi * char_cx / wave_period + wave_phase)
        dy = wave_dy + rng.uniform(-0.02, 0.02) * height
        _paste_mask(mask, glyph, char_cx, center_y + dy)
        cursor += advance + tracking

    x0, x1, y0, y1 = _ink_bbox(mask)
    cropped = np.ascontiguousarray(mask[y0:y1, x0:x1])
    scale = target_ink_h / max(1, cropped.shape[0])
    if cropped.shape[1] * scale > max_text_w:
        scale = max_text_w / max(1, cropped.shape[1])
    new_w = max(1, int(round(cropped.shape[1] * scale)))
    new_h = max(1, int(round(cropped.shape[0] * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    cropped = cv2.resize(cropped, (new_w, new_h), interpolation=interp)
    mask = np.zeros((height, width), dtype=np.float32)
    ox = (width - new_w) // 2
    oy = (height - new_h) // 2
    mask[oy:oy + new_h, ox:ox + new_w] = cropped

    # Slight horizontal aspect jitter, keeping the classic 140-240px frame width.
    scale_x = rng.uniform(0.94, 1.06)
    new_w = min(240, max(140, int(round(width * scale_x))))
    if new_w != width:
        mask = cv2.resize(mask, (new_w, height), interpolation=cv2.INTER_LINEAR)
        background = cv2.resize(background, (new_w, height), interpolation=cv2.INTER_LINEAR)
        width = new_w
        mask = np.ascontiguousarray(mask)

    foreground = synth._contrastive_foreground_rgb(rng, background, synth._deep_foreground_rgb(rng))
    image = background * (1.0 - mask[..., None]) + foreground[None, None, :] * mask[..., None]

    # 1-2 high-opacity bars/curves crossing the middle: either one thick
    # line (thickness 2-3) or two thinner lines (thickness 1-2).
    if rng.random() < 0.5:
        line_thicknesses = [rng.choice((2, 3))]
    else:
        line_thicknesses = [rng.choice((1, 2)), rng.choice((1, 2))]
    for thickness in line_thicknesses:
        line_mask = np.zeros((height, width), dtype=np.uint8)
        y0 = height * rng.uniform(0.32, 0.68)
        slope = rng.uniform(-0.20, 0.20)
        if rng.random() < 0.55:
            # Straight bar spanning the full frame.
            x0 = rng.uniform(-2.0, width * 0.08)
            x1 = width - rng.uniform(-2.0, width * 0.08)
            p0 = np.array([x0, y0 + slope * (x0 - width / 2.0)], dtype=np.float32)
            p1 = np.array([x1, y0 + slope * (x1 - width / 2.0)], dtype=np.float32)
            cv2.line(line_mask, (int(round(p0[0])), int(round(p0[1]))),
                     (int(round(p1[0])), int(round(p1[1]))), 255, thickness,
                     lineType=cv2.LINE_AA)
        else:
            # Smooth cubic Bezier arc.
            p0 = np.array([-4.0, height * rng.uniform(0.22, 0.78)], dtype=np.float32)
            p3 = np.array([width + 4.0, height * rng.uniform(0.22, 0.78)], dtype=np.float32)
            bend = height * rng.uniform(-0.42, 0.42)
            p1 = np.array([width * rng.uniform(0.25, 0.40), y0 + bend + slope * width * 0.3],
                          dtype=np.float32)
            p2 = np.array([width * rng.uniform(0.60, 0.75), y0 - bend * 0.6 + slope * width * 0.6],
                          dtype=np.float32)
            t = np.linspace(0.0, 1.0, max(20, width // 4), dtype=np.float32)[:, None]
            pts = ((1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1
                   + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3)
            pts[:, 0] = np.clip(pts[:, 0], 0, width - 1)
            pts[:, 1] = np.clip(pts[:, 1], 0, height - 1)
            cv2.polylines(line_mask, [pts.round().astype(np.int32)], False, 255,
                          thickness, lineType=cv2.LINE_AA)
        alpha = rng.uniform(0.65, 0.95)
        if rng.random() < 0.5:
            # Same-hue family with luminance kept dark enough to stay visible.
            line_color = np.clip(foreground + np.array(
                [rng.randint(-18, 18) for _ in range(3)], dtype=np.float32), 0, 120)
        else:
            line_color = np.array([rng.randint(0, 55) for _ in range(3)], dtype=np.float32)
        a = (line_mask.astype(np.float32) / 255.0 * alpha)[..., None]
        image = image * (1.0 - a) + line_color[None, None, :] * a

    out = np.clip(image, 0.0, 255.0).astype(np.uint8)
    # Light paper speckles / noise and JPEG compression.
    if rng.random() < 0.55:
        n_specks = rng.randint(4, 18)
        speckle = np.zeros((height, width), dtype=np.uint8)
        for _ in range(n_specks):
            cv2.circle(speckle, (rng.randrange(width), rng.randrange(height)),
                       rng.choice((1, 1, 2)), 255, -1, lineType=cv2.LINE_AA)
        tint = np.array([rng.randint(60, 200) for _ in range(3)], dtype=np.float32)
        sa = (speckle.astype(np.float32) / 255.0 * rng.uniform(0.15, 0.35))[..., None]
        out = np.clip(out.astype(np.float32) * (1.0 - sa) + tint * sa, 0, 255).astype(np.uint8)
    if rng.random() < 0.7:
        out = synth._jpeg(out, rng, (62, 92))
    return np.ascontiguousarray(out[..., ::-1], dtype=np.uint8)


# ---------------------------------------------------------------------------
# Engine 2: tps_mesh_captcha


def _mesh_displacement(rng: random.Random, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Smooth random 2D control-grid + double-frequency ripple + elastic twist."""
    np_rng = np.random.default_rng(rng.getrandbits(64))
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    xn = (xx - width / 2.0) / max(1.0, width / 2.0)
    yn = (yy - height / 2.0) / max(1.0, height / 2.0)

    # Smooth random control-point grid (bilinear/cubic upsampled noise).
    gx, gy = rng.randint(4, 6), rng.randint(3, 4)
    ctrl_x = np_rng.uniform(-1.0, 1.0, (gy, gx)).astype(np.float32)
    ctrl_y = np_rng.uniform(-1.0, 1.0, (gy, gx)).astype(np.float32)
    dx = cv2.resize(ctrl_x, (width, height), interpolation=cv2.INTER_CUBIC)
    dy = cv2.resize(ctrl_y, (width, height), interpolation=cv2.INTER_CUBIC)
    grid_amp = max(1.0, min(width, height) * rng.uniform(0.035, 0.085))
    dx = dx * grid_amp
    dy = dy * grid_amp * 0.85

    # Smooth double-frequency sine ripples.
    phase_x = rng.uniform(0.0, 2.0 * math.pi)
    phase_y = rng.uniform(0.0, 2.0 * math.pi)
    fade_x = rng.uniform(0.5, 1.5)
    fade_y = rng.uniform(0.5, 1.5)
    amp_r = max(0.6, min(width, height) * rng.uniform(0.016, 0.036))
    dx += amp_r * (0.65 * np.sin(2.0 * math.pi * fade_y * yn + phase_x)
                   + 0.35 * np.sin(2.0 * math.pi * 2.3 * fade_x * xn + phase_y))
    dy += amp_r * (0.65 * np.sin(2.0 * math.pi * fade_x * xn + phase_y)
                   + 0.35 * np.sin(2.0 * math.pi * 2.1 * fade_y * yn + phase_x))

    # Local elastic twist around a random centre.
    cx = rng.uniform(0.2, 0.8) * width
    cy = rng.uniform(0.2, 0.8) * height
    sigma = max(8.0, min(width, height) * rng.uniform(0.18, 0.32))
    bx = xx - cx
    by = yy - cy
    bump = np.exp(-(bx * bx + by * by) / (2.0 * sigma * sigma))
    twist = rng.uniform(-1.0, 1.0) * min(width, height) * rng.uniform(0.035, 0.075)
    dx += -by / max(1.0, sigma) * bump * twist
    dy += bx / max(1.0, sigma) * bump * twist * 0.8

    # Guarantee a monotonic horizontal mapping (strict character order).
    min_dx_diff = float(np.min(np.diff(dx, axis=1))) if width > 1 else -1.0
    if min_dx_diff < -0.30:
        scale = 0.30 / abs(min_dx_diff)
        dx *= scale
    map_x = xx + dx
    map_y = yy + dy
    return map_x.astype(np.float32), map_y.astype(np.float32)


def _perspective_shear(rng: random.Random, image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    src = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    dst = src.copy()
    shear = rng.uniform(-0.10, 0.10) * height
    dst[0, 0] += shear * rng.uniform(0.0, 0.5)
    dst[3, 0] += shear
    tilt_x = rng.uniform(-0.035, 0.035) * width
    tilt_y = rng.uniform(-0.035, 0.035) * height
    dst[0] += (rng.uniform(-0.025, 0.025) * width + tilt_x * 0.25,
               rng.uniform(-0.02, 0.02) * height)
    dst[1] += (rng.uniform(-0.025, 0.025) * width + tilt_x,
               rng.uniform(-0.02, 0.02) * height + tilt_y)
    dst[2] += (rng.uniform(-0.025, 0.025) * width,
               rng.uniform(-0.02, 0.02) * height + tilt_y)
    dst[3] += (rng.uniform(-0.025, 0.025) * width, rng.uniform(-0.02, 0.02) * height)
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(image, matrix, (width, height), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)


def _render_tps_mesh_captcha(rng: random.Random, fonts, text: str) -> np.ndarray:
    per_char_colors = None
    if rng.random() < 0.55:
        per_char_colors = synth._per_char_foreground_colors(rng, len(text))
    mask, premult = synth._compose_captcha_layers(
        rng, fonts, text,
        tracking_range=(-0.04, 0.07), scale_range=(0.86, 1.14),
        rotation_range=(-12.0, 12.0), shear_range=(-0.24, 0.24), shear_prob=0.55,
        global_shear_range=(-0.18, 0.18), global_shear_prob=0.35,
        warp_amp=(0.4, 1.8), warp_arc=2.0, scale_x_range=(0.86, 1.22),
        per_char_colors=per_char_colors, vertical_jitter=(-0.09, 0.09))

    # Variable stroke weight (mild dilation / erosion).
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    if rng.random() < 0.55:
        ink = float(mask.sum())
        if rng.random() < 0.5:
            dil = cv2.dilate(mask, kernel, iterations=1)
            if ink <= 0.0 or float(dil.sum()) <= 1.75 * ink:
                mask = dil
                if premult is not None:
                    premult = cv2.dilate(premult, kernel, iterations=1)
        else:
            ero = cv2.erode(mask, kernel, iterations=1)
            if ink > 0.0 and float(ero.sum()) >= 0.55 * ink:
                mask = ero
                if premult is not None:
                    premult = cv2.erode(premult, kernel, iterations=1)

    # Place the single-line text on a typical captcha frame.
    frame_w = max(120, min(240, int(round(mask.shape[1] + rng.randint(26, 54)))))
    frame_h = max(46, min(88, int(round(mask.shape[0] + rng.randint(18, 34)))))
    max_tw = frame_w * rng.uniform(0.78, 0.90)
    max_th = frame_h * rng.uniform(0.62, 0.80)
    scale = min(max_tw / max(1, mask.shape[1]), max_th / max(1, mask.shape[0]))
    scale = max(0.35, min(scale, 1.30))
    new_w = max(4, int(round(mask.shape[1] * scale)))
    new_h = max(4, int(round(mask.shape[0] * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    mask = cv2.resize(mask, (new_w, new_h), interpolation=interp)
    if premult is not None:
        premult = cv2.resize(premult, (new_w, new_h), interpolation=interp)

    full_mask = np.zeros((frame_h, frame_w), dtype=np.float32)
    ox = (frame_w - new_w) // 2
    oy = (frame_h - new_h) // 2
    full_mask[oy:oy + new_h, ox:ox + new_w] = mask
    full_premult = None
    if premult is not None:
        full_premult = np.zeros((frame_h, frame_w, 3), dtype=np.float32)
        full_premult[oy:oy + new_h, ox:ox + new_w] = premult

    # Grid / diagonal / noisy background; light enough for >=65 luma contrast.
    if rng.random() < 0.62:
        background = synth._textured_background_rgb(rng, frame_w, frame_h)
    else:
        background = synth._light_background_rgb(rng, frame_w, frame_h,
                                                 colorful=rng.random() < 0.55)
        if rng.random() < 0.55:
            np_rng = np.random.default_rng(rng.getrandbits(64))
            background = synth._add_salt_pepper(background, np_rng, rng.uniform(0.002, 0.006))
    background = np.clip(background, 0.0, 255.0).astype(np.float32)

    if full_premult is None:
        foreground = synth._contrastive_foreground_rgb(
            rng, background, synth._deep_foreground_rgb(rng), min_diff=72.0)
        image = background * (1.0 - full_mask[..., None]) + foreground[None, None, :] * full_mask[..., None]
    else:
        full_premult = synth._enforce_premult_contrast(
            rng, background, full_mask, full_premult, min_diff=72.0)
        image = background * (1.0 - full_mask[..., None]) + full_premult

    # Apply global perspective shear, then smooth TPS-like mesh remap.
    image = _perspective_shear(rng, np.clip(image, 0.0, 255.0))
    map_x, map_y = _mesh_displacement(rng, frame_w, frame_h)
    image = cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REPLICATE)
    out = np.clip(image, 0.0, 255.0).astype(np.uint8)
    if rng.random() < 0.30:
        out = synth._jpeg(out, rng, (70, 94))
    return np.ascontiguousarray(out[..., ::-1], dtype=np.uint8)


# ---------------------------------------------------------------------------
# Engine 3: occluded_clutter_captcha


def _ghost_characters(rng: random.Random, fonts, background: np.ndarray) -> np.ndarray:
    """Low-opacity ghost glyphs suited to both light and dark backgrounds."""
    height, width = background.shape[:2]
    bg_luma = synth._background_luma(background)
    ghost_mask = np.zeros((height, width), dtype=np.float32)
    for _ in range(rng.randint(1, 3)):
        ch = rng.choice(ALPHABET)
        size = max(12, int(height * rng.uniform(0.45, 0.78)))
        font = synth._font_at(rng.choice(fonts), size)
        glyph, _ = _glyph_mask(ch, font)
        angle = rng.uniform(-24.0, 24.0)
        if abs(angle) > 1.0:
            glyph = synth._rotate_glyph(glyph, angle)
        cx = rng.uniform(0, width)
        cy = rng.uniform(0, height)
        _paste_mask(ghost_mask, glyph, cx, cy)
    if bg_luma >= 128:
        base = np.array(rng.choice(((120, 132, 145), (146, 134, 118), (128, 146, 126),
                                    (152, 128, 144), (168, 158, 120))), dtype=np.float32)
        color = np.clip(base + np.array([rng.randint(-10, 10) for _ in range(3)],
                                        dtype=np.float32), 90, 200)
    else:
        base = np.array(rng.choice(((105, 115, 130), (130, 115, 100), (100, 130, 110),
                                    (135, 110, 125))), dtype=np.float32)
        color = np.clip(base + np.array([rng.randint(-10, 10) for _ in range(3)],
                                        dtype=np.float32), 75, 175)
    alpha = (ghost_mask * rng.uniform(0.08, 0.17))[..., None]
    return background * (1.0 - alpha) + color[None, None, :] * alpha


def _draw_clutter(image: np.ndarray, rng: random.Random) -> np.ndarray:
    height, width = image.shape[:2]
    mid_y = height / 2.0
    # Random Bezier interference arcs.
    for _ in range(rng.randint(1, 3)):
        arc_mask = np.zeros((height, width), dtype=np.uint8)
        p0 = np.array([rng.uniform(-0.1, 0.2) * width, rng.uniform(0.1, 0.9) * height], np.float32)
        p3 = np.array([rng.uniform(0.8, 1.1) * width, rng.uniform(0.1, 0.9) * height], np.float32)
        p1 = np.array([width * rng.uniform(0.2, 0.45), rng.uniform(-0.15, 1.15) * height], np.float32)
        p2 = np.array([width * rng.uniform(0.55, 0.8), rng.uniform(-0.15, 1.15) * height], np.float32)
        t = np.linspace(0.0, 1.0, max(18, width // 5), dtype=np.float32)[:, None]
        pts = ((1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1
               + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3)
        pts[:, 0] = np.clip(pts[:, 0], 0, width - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, height - 1)
        cv2.polylines(arc_mask, [pts.round().astype(np.int32)], False, 255,
                      rng.choice((1, 1, 2, 2, 3)), lineType=cv2.LINE_AA)
        color = np.array([rng.randint(20, 220) for _ in range(3)], dtype=np.float32)
        alpha = (arc_mask.astype(np.float32) / 255.0 * rng.uniform(0.35, 0.78))[..., None]
        image = image * (1.0 - alpha) + color[None, None, :] * alpha

    # Thin circles / ellipses.
    for _ in range(rng.randint(0, 3)):
        shape_mask = np.zeros((height, width), dtype=np.uint8)
        center = (rng.randrange(width), rng.randint(int(height * 0.15), int(height * 0.85)))
        axes = (rng.randint(8, max(10, width // 4)), rng.randint(6, max(8, height // 3)))
        angle = rng.uniform(0.0, 180.0)
        cv2.ellipse(shape_mask, center, axes, angle, 0, 360, 255,
                    rng.choice((1, 1, 2)), lineType=cv2.LINE_AA)
        color = np.array([rng.randint(30, 220) for _ in range(3)], dtype=np.float32)
        alpha = (shape_mask.astype(np.float32) / 255.0 * rng.uniform(0.25, 0.60))[..., None]
        image = image * (1.0 - alpha) + color[None, None, :] * alpha

    # Thin random polylines / zigzags.
    for _ in range(rng.randint(1, 3)):
        shape_mask = np.zeros((height, width), dtype=np.uint8)
        n_pts = rng.randint(3, 6)
        xs = np.linspace(rng.uniform(-0.05, 0.15) * width,
                         rng.uniform(0.85, 1.05) * width, n_pts)
        xs += np.array([rng.uniform(-0.04, 0.04) * width for _ in range(n_pts)], np.float32)
        ys = mid_y + np.array([rng.uniform(-0.42, 0.42) * height for _ in range(n_pts)],
                              np.float32)
        pts = np.stack([np.clip(xs, 0, width - 1), np.clip(ys, 0, height - 1)],
                       axis=1).round().astype(np.int32)
        cv2.polylines(shape_mask, [pts], False, 255, rng.choice((1, 1, 2)),
                      lineType=cv2.LINE_AA)
        color = np.array([rng.randint(20, 225) for _ in range(3)], dtype=np.float32)
        alpha = (shape_mask.astype(np.float32) / 255.0 * rng.uniform(0.28, 0.62))[..., None]
        image = image * (1.0 - alpha) + color[None, None, :] * alpha
    return image


def _render_occluded_clutter_captcha(rng: random.Random, fonts, text: str) -> np.ndarray:
    inverted = rng.random() < 0.20
    per_char_colors = None
    if not inverted and rng.random() < 0.45:
        per_char_colors = synth._per_char_foreground_colors(rng, len(text))
    mask, premult = synth._compose_captcha_layers(
        rng, fonts, text,
        tracking_range=(-0.10, 0.00), scale_range=(0.86, 1.14),
        rotation_range=(-14.0, 14.0), shear_range=(-0.22, 0.22), shear_prob=0.45,
        global_shear_range=(-0.18, 0.18), global_shear_prob=0.35,
        warp_amp=(0.5, 2.2), warp_arc=2.4, scale_x_range=(0.88, 1.18),
        per_char_colors=per_char_colors, vertical_jitter=(-0.09, 0.09), stagger_y=False,
        size_range=(30, 50), min_stride=0.74)

    x0, x1, y0, y1 = _ink_bbox(mask)
    mask = np.ascontiguousarray(mask[y0:y1, x0:x1])
    if premult is not None:
        premult = np.ascontiguousarray(premult[y0:y1, x0:x1])
    ink_h, ink_w = mask.shape[:2]

    # Choose frame + uniform scale so ink occupies width 60-82% and height
    # 48-72% of the canvas (no tiny shrunk text in the middle).
    best = None
    fallback = None
    for _ in range(24):
        w_frac = rng.uniform(0.60, 0.82)
        h_frac = rng.uniform(0.48, 0.72)
        frame_w = max(120, min(240, int(round(ink_w / w_frac))))
        frame_h = max(46, min(88, int(round(ink_h / h_frac))))
        lo = max(0.60 * frame_w / max(1, ink_w),
                 0.48 * frame_h / max(1, ink_h))
        hi = min(0.82 * frame_w / max(1, ink_w),
                 0.72 * frame_h / max(1, ink_h))
        if lo <= hi:
            best = (frame_w, frame_h, rng.uniform(lo, hi))
            break
        if fallback is None or (hi - lo) > fallback[3]:
            fallback = (frame_w, frame_h, 0.0, hi - lo)
    if best is None:
        frame_w, frame_h, _, _ = fallback
        scale = max(0.35, min(1.25, min(
            0.71 * frame_w / max(1, ink_w),
            0.60 * frame_h / max(1, ink_h))))
    else:
        frame_w, frame_h, scale = best
    new_w = max(4, int(round(ink_w * scale)))
    new_h = max(4, int(round(ink_h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    mask = cv2.resize(mask, (new_w, new_h), interpolation=interp)
    if premult is not None:
        premult = cv2.resize(premult, (new_w, new_h), interpolation=interp)
    full_mask = np.zeros((frame_h, frame_w), dtype=np.float32)
    ox, oy = (frame_w - new_w) // 2, (frame_h - new_h) // 2
    full_mask[oy:oy + new_h, ox:ox + new_w] = mask
    full_premult = None
    if premult is not None:
        full_premult = np.zeros((frame_h, frame_w, 3), dtype=np.float32)
        full_premult[oy:oy + new_h, ox:ox + new_w] = premult

    if inverted:
        background = _dark_background(rng, frame_w, frame_h)
        if rng.random() < 0.35:
            background = np.clip(
                background + np.random.default_rng(rng.getrandbits(64)).normal(
                    0.0, 2.5, (frame_h, frame_w, 1)).astype(np.float32), 0, 255)
    else:
        background = synth._light_background_rgb(rng, frame_w, frame_h,
                                                 colorful=rng.random() < 0.45)
        if rng.random() < 0.35:
            np_rng = np.random.default_rng(rng.getrandbits(64))
            background = synth._add_salt_pepper(background, np_rng, rng.uniform(0.002, 0.006))
    background = np.clip(background, 0.0, 255.0).astype(np.float32)
    if rng.random() < 0.70:
        background = _ghost_characters(rng, fonts, background)

    if full_premult is None:
        foreground = synth._contrastive_foreground_rgb(
            rng, background, synth._deep_foreground_rgb(rng), min_diff=72.0)
        image = background * (1.0 - full_mask[..., None]) + foreground[None, None, :] * full_mask[..., None]
    else:
        full_premult = synth._enforce_premult_contrast(
            rng, background, full_mask, full_premult, min_diff=72.0)
        image = background * (1.0 - full_mask[..., None]) + full_premult

    image = np.clip(image, 0.0, 255.0)
    image = _draw_clutter(image, rng)

    out = np.clip(image, 0.0, 255.0).astype(np.uint8)
    if rng.random() < 0.40:
        out = cv2.GaussianBlur(out, (3, 3), rng.uniform(0.30, 0.75))
    if rng.random() < 0.35:
        height, width = out.shape[:2]
        factor = rng.uniform(0.62, 0.85)
        small = cv2.resize(out, (max(4, round(width * factor)), max(4, round(height * factor))),
                           interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.45:
        out = synth._jpeg(out, rng, (50, 88))
    return np.ascontiguousarray(out[..., ::-1], dtype=np.uint8)


# ---------------------------------------------------------------------------
# Unified interface


_RENDERERS = {
    'classic_bar_wave': _render_classic_bar_wave,
    'tps_mesh_captcha': _render_tps_mesh_captcha,
    'occluded_clutter_captcha': _render_occluded_clutter_captcha,
}


def render_multi_engine_captcha(rng: random.Random, fonts, engine: str | None = None,
                                text: str | None = None) -> tuple[np.ndarray, str, str]:
    """Render one CAPTCHA sample with one of the three v0.12 engines.

    Returns ``(img_bgr, text, engine)``; ``img_bgr`` is contiguous uint8 BGR.
    """
    if engine is None:
        engine = rng.choices(ENGINES, weights=ENGINE_WEIGHTS, k=1)[0]
    if engine not in _RENDERERS:
        raise ValueError(f'unknown captcha engine: {engine}')
    if not fonts:
        raise ValueError('fonts must not be empty')
    if not text:
        text = sample_uniform_text(rng)
    if any(ch not in ALPHABET for ch in text):
        raise ValueError(f'invalid text: {text!r}')
    image = _RENDERERS[engine](rng, fonts, text)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise RuntimeError(f'invalid rendered sample: {image.shape} {image.dtype}')
    if image.shape[0] < 8 or image.shape[1] < 8:
        raise RuntimeError(f'rendered sample too small: {image.shape}')
    return image, text, engine


# ---------------------------------------------------------------------------
# Preview, benchmark and distribution statistics


def _load_label_font(fonts, size: int = 12):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        try:
            return synth._font_at(fonts[0], size)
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
    tile_w, tile_img_h, caption_h, gap = 344, 80, 17, 4
    tile_h = tile_img_h + caption_h + gap
    columns = min(columns, max(1, count))
    rows = int(math.ceil(count / columns))
    sheet = Image.new('RGB', (columns * tile_w, rows * tile_h), (245, 245, 245))
    caption_font = _load_label_font(fonts, 12)
    engine_counts = {name: 0 for name in ENGINES}

    for i in range(count):
        engine = ENGINES[i % len(ENGINES)]
        image, text, used_engine = render_multi_engine_captcha(rng, fonts, engine=engine)
        engine_counts[used_engine] += 1
        rgb = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        scale = min((tile_w - 8) / rgb.width, (tile_img_h - 4) / rgb.height)
        new_size = (max(1, int(round(rgb.width * scale))), max(1, int(round(rgb.height * scale))))
        if new_size != rgb.size:
            rgb = rgb.resize(new_size, Image.Resampling.LANCZOS)
        cx = (i % columns) * tile_w
        cy = (i // columns) * tile_h
        cell = Image.new('RGB', (tile_w - 2, tile_img_h + caption_h), (255, 255, 255))
        cell.paste(rgb, ((cell.width - rgb.width) // 2, (tile_img_h - rgb.height) // 2))
        caption = f'{i:02d} {used_engine} | {text} | {image.shape[1]}x{image.shape[0]}'
        cell_draw = ImageDraw.Draw(cell)
        cell_draw.text((4, tile_img_h + 1), caption, fill=(35, 35, 35), font=caption_font)
        cell_draw.rectangle((0, 0, cell.width - 1, cell.height - 1), outline=(205, 205, 205))
        sheet.paste(cell, (cx + 1, cy + 1))
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(target)
    print(f'engines: {engine_counts}')
    return target


def bench_text_distribution(samples: int = 10000, seed: int = 2028) -> dict:
    rng = random.Random(seed)
    counts = {ch: 0 for ch in ALPHABET}
    for _ in range(samples):
        for ch in sample_uniform_text(rng):
            counts[ch] += 1
    total = sum(counts.values())
    expected = total / len(ALPHABET)
    min_ch = min(counts, key=counts.get)
    max_ch = max(counts, key=counts.get)
    ratio = counts['k'] / max(1, counts['x'])
    chi2 = sum((counts[ch] - expected) ** 2 / expected for ch in ALPHABET)
    print(f'text distribution: {samples} samples, {total} chars, '
          f'{len(counts)}/62 seen, min={min_ch}:{counts[min_ch]} '
          f'max={max_ch}:{counts[max_ch]} expected={expected:.1f} '
          f'k={counts["k"]} x={counts["x"]} k/x={ratio:.3f} chi2={chi2:.1f}')
    if ratio < 0.85 or ratio > 1.15:
        print(f'WARNING: k/x ratio {ratio:.3f} outside [0.85, 1.15]')
    return counts


def bench(count: int = 240, fonts: list[str] | None = None, seed: int = 2027) -> float:
    """Measure single-core end-to-end synthesis throughput (samples/sec)."""
    cv2.setNumThreads(1)
    fonts = fonts or [str(p) for p in discover_fonts()]
    if not fonts:
        raise RuntimeError('no usable training fonts found')
    rng = random.Random(seed)
    # Warm up font cache so throughput reflects steady-state rendering.
    for engine in ENGINES:
        render_multi_engine_captcha(rng, fonts, engine=engine)
    total_pixels = 0
    per_engine = {name: 0 for name in ENGINES}
    started = time.perf_counter()
    for i in range(count):
        engine = ENGINES[i % len(ENGINES)]
        image, _, _ = render_multi_engine_captcha(rng, fonts, engine=engine)
        per_engine[engine] += 1
        total_pixels += int(image.shape[0]) * int(image.shape[1])
    elapsed = max(1e-9, time.perf_counter() - started)
    rate = count / elapsed
    print(f'bench: {count} samples in {elapsed:.3f}s = {rate:.1f} samples/sec '
          f'(single core, {len(fonts)} fonts, {total_pixels} px, {per_engine})')
    return rate


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview', type=Path, help='write a preview collage PNG')
    parser.add_argument('--count', type=int, default=48, help='preview sample count')
    parser.add_argument('--seed', type=int, default=2026, help='preview/benchmark seed')
    parser.add_argument('--bench', action='store_true', help='measure single-core samples/sec')
    parser.add_argument('--bench-count', type=int, default=240, help='benchmark sample count')
    parser.add_argument('--dist-count', type=int, default=10000,
                        help='text distribution statistic sample count')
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
        bench_text_distribution(args.dist_count, args.seed + 2)
    if not args.preview and not args.bench:
        print(f'available training fonts: {len(fonts)}')
        for path in fonts:
            print(path)


if __name__ == '__main__':
    main()
