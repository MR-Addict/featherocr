import assert from 'node:assert/strict';
import test from 'node:test';
import {
  backgroundLuma,
  cropRgbColumns,
  downsampleBox2x,
  MAX_DIMENSION,
  MAX_FILE_BYTES,
  resolveCropBounds,
  resizeLineToTensor,
  roundHalfToEven,
  scaledWidth,
  splitLongLine,
  trimUniformMargins,
  uniformCrop,
  validateImageMeta,
} from '../ocr/preprocess.ts';

test('roundHalfToEven matches IEEE-754 ties-to-even', () => {
  assert.equal(roundHalfToEven(2.5), 2);
  assert.equal(roundHalfToEven(3.5), 4);
  assert.equal(roundHalfToEven(4.4), 4);
  assert.equal(roundHalfToEven(4.6), 5);
});

test('scaledWidth clamps and stretches identically to native', () => {
  assert.equal(scaledWidth(100, 50, 224, 32, 1.5), 96);
  assert.equal(scaledWidth(1, 100, 224, 32, 1.5), 12);
  assert.equal(scaledWidth(1000, 32, 224, 32, 1.5), 224);
});

test('resizeLineToTensor returns null for solid color image', () => {
  const rgb = new Uint8Array(4 * 4 * 3).fill(128);
  assert.equal(resizeLineToTensor(rgb, 4, 4, 224, 32, 1.5), null);
});

test('resizeLineToTensor converts RGB to BGR and replicates right edge', () => {
  // 2x1 image: left=(255, 0, 0) [red], right=(0, 0, 255) [blue]
  const rgb = new Uint8Array([255, 0, 0, 0, 0, 255]);
  const out = resizeLineToTensor(rgb, 2, 1, 224, 32, 1.5);
  assert.ok(out);
  assert.equal(out.data.length, 3 * 32 * 224);
  const plane = 32 * 224;
  // First pixel (x=0) is pure red -> BGR = (0, 0, 255) -> (-1, -1, +1)
  assert.ok(out.data[0] < -0.99);
  assert.ok(out.data[plane] < -0.99);
  assert.ok(out.data[2 * plane] > 0.99);
  // Last column replicated from dw-1 is pure blue -> BGR = (255, 0, 0) -> (+1, -1, -1)
  assert.ok(Math.abs(out.data[223] - 1.0) < 1e-6);
  assert.ok(Math.abs(out.data[plane + 223] + 1.0) < 1e-6);
  assert.ok(Math.abs(out.data[2 * plane + 223] + 1.0) < 1e-6);
});

test('validateImageMeta accepts large images within limits and rejects oversized inputs', () => {
  assert.equal(MAX_DIMENSION, 8192);
  assert.equal(MAX_FILE_BYTES, 16 * 1024 * 1024);
  assert.doesNotThrow(() => validateImageMeta(1000, 1000));
  assert.doesNotThrow(() => validateImageMeta(8192, 8192));
  assert.doesNotThrow(() => validateImageMeta(100, 32, 16 * 1024 * 1024));
  assert.throws(() => validateImageMeta(8193, 10));
  assert.throws(() => validateImageMeta(10, 0));
  assert.throws(() => validateImageMeta(100, 32, 16 * 1024 * 1024 + 1));
});

test('resolveCropBounds maps normalized crop to clamped pixel rect', () => {
  assert.deepEqual(resolveCropBounds(100, 50, { x: 0.1, y: 0.2, width: 0.5, height: 0.4 }), {
    sx: 10,
    sy: 10,
    sw: 50,
    sh: 20,
  });
});

test('resolveCropBounds clamps out-of-range crop to image bounds', () => {
  assert.deepEqual(resolveCropBounds(100, 80, { x: -0.5, y: -1, width: 2, height: 2 }), {
    sx: 0,
    sy: 0,
    sw: 100,
    sh: 80,
  });
  assert.deepEqual(resolveCropBounds(100, 80, { x: 0.8, y: 0.75, width: 0.5, height: 0.5 }), {
    sx: 80,
    sy: 60,
    sw: 20,
    sh: 20,
  });
});

test('resolveCropBounds guarantees at least 1x1 for tiny regions', () => {
  const bounds = resolveCropBounds(100, 80, { x: 0.5, y: 0.5, width: 0, height: 0 });
  assert.ok(bounds.sw >= 1);
  assert.ok(bounds.sh >= 1);
  assert.ok(bounds.sx + bounds.sw <= 100);
  assert.ok(bounds.sy + bounds.sh <= 80);

  const edge = resolveCropBounds(100, 80, { x: 1, y: 1, width: 0, height: 0 });
  assert.deepEqual(edge, { sx: 99, sy: 79, sw: 1, sh: 1 });
});

function makeWhiteImage(width: number, height: number): Uint8Array {
  const rgb = new Uint8Array(width * height * 3).fill(255);
  return rgb;
}

function paintBlackRect(
  rgb: Uint8Array,
  width: number,
  x0: number,
  y0: number,
  w: number,
  h: number
): void {
  for (let y = y0; y < y0 + h; y++) {
    for (let x = x0; x < x0 + w; x++) {
      const offset = (y * width + x) * 3;
      rgb[offset] = 0;
      rgb[offset + 1] = 0;
      rgb[offset + 2] = 0;
    }
  }
}

test('trimUniformMargins crops white margins and keeps 3px padding', () => {
  const width = 40;
  const height = 30;
  const rgb = makeWhiteImage(width, height);
  paintBlackRect(rgb, width, 10, 5, 12, 10);

  const result = trimUniformMargins(rgb, width, height);
  assert.equal(result.trimmed, true);
  assert.equal(result.width, 12 + 6);
  assert.equal(result.height, 10 + 6);
  const topLeft = 0;
  assert.equal(result.rgb[topLeft], 255);
  const inner = ((3 + 0) * result.width + 3) * 3;
  assert.deepEqual(Array.from(result.rgb.slice(inner, inner + 3)), [0, 0, 0]);
});

test('trimUniformMargins leaves textured or mixed-corner backgrounds unchanged', () => {
  const width = 20;
  const height = 20;
  const rgb = makeWhiteImage(width, height);
  // Different corner color exceeds tolerance.
  const last = (height - 1) * width * 3 + (width - 1) * 3;
  rgb[last] = 0;
  rgb[last + 1] = 0;
  rgb[last + 2] = 0;
  const result = trimUniformMargins(rgb, width, height);
  assert.equal(result.trimmed, false);
  assert.equal(result.rgb, rgb);
  assert.equal(result.width, width);
  assert.equal(result.height, height);
});

test('trimUniformMargins does not crop solid image beyond bounds', () => {
  const rgb = makeWhiteImage(16, 16);
  const result = trimUniformMargins(rgb, 16, 16);
  assert.equal(result.trimmed, false);
  assert.equal(result.rgb, rgb);
  assert.equal(result.width, 16);
  assert.equal(result.height, 16);
});

test('downsampleBox2x averages 2x2 blocks repeatedly until target height', () => {
  // 160x128, targetHeight 16 -> 80x64 -> 40x32.
  const width = 160;
  const height = 128;
  const rgb = new Uint8Array(width * height * 3);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const offset = (y * width + x) * 3;
      const value = (x + y) % 2 === 0 ? 10 : 20;
      rgb[offset] = value;
      rgb[offset + 1] = value;
      rgb[offset + 2] = value;
    }
  }
  const result = downsampleBox2x(rgb, width, height, 16);
  assert.equal(result.width, 40);
  assert.equal(result.height, 32);
  assert.equal(result.rgb.length, 40 * 32 * 3);
  // Every 2x2 block has two 10s and two 20s, so average is 15.
  assert.equal(result.rgb[0], 15);
  assert.equal(result.rgb[1], 15);
  assert.equal(result.rgb[2], 15);
  assert.equal(result.rgb[result.rgb.length - 1], 15);
});

test('downsampleBox2x does not shrink when height is within target range', () => {
  const rgb = new Uint8Array(40 * 64 * 3).fill(7);
  const result = downsampleBox2x(rgb, 40, 64, 32);
  assert.equal(result.rgb, rgb);
  assert.equal(result.width, 40);
  assert.equal(result.height, 64);
});

function makeGrayImage(width: number, height: number, background: number): Uint8Array {
  const rgb = new Uint8Array(width * height * 3).fill(background);
  return rgb;
}

function paintGrayRect(
  rgb: Uint8Array,
  width: number,
  x0: number,
  x1: number,
  value: number
): void {
  for (let y = 0; y < rgb.length / (width * 3); y++) {
    for (let x = x0; x < x1; x++) {
      const offset = (y * width + x) * 3;
      rgb[offset] = value;
      rgb[offset + 1] = value;
      rgb[offset + 2] = value;
    }
  }
}

test('uniformCrop detects uniform column regions across all rows', () => {
  const width = 8;
  const height = 4;
  const rgb = makeGrayImage(width, height, 255);
  assert.equal(uniformCrop(rgb, width, height, 0, 4), true);

  // A single differing pixel on a later row makes the crop non-uniform.
  const mid = (2 * width + 3) * 3;
  rgb[mid] = 0;
  assert.equal(uniformCrop(rgb, width, height, 0, 4), false);
  assert.equal(uniformCrop(rgb, width, height, 4, 8), true);
});

test('backgroundLuma uses median luma for light and dark backgrounds', () => {
  const light = makeGrayImage(4, 1, 255);
  paintGrayRect(light, 4, 0, 2, 0);
  assert.equal(backgroundLuma(light, 4, 1), 255);

  const dark = makeGrayImage(5, 1, 0);
  paintGrayRect(dark, 5, 0, 1, 255);
  assert.equal(backgroundLuma(dark, 5, 1), 0);
});

test('splitLongLine cuts ultra-wide lines at low-energy valleys for both polarities', () => {
  const width = 200;
  const height = 8;
  const rects: Array<[number, number]> = [
    [10, 30],
    [60, 80],
    [110, 130],
    [160, 180],
  ];

  const light = makeGrayImage(width, height, 255);
  const dark = makeGrayImage(width, height, 0);
  for (const [x0, x1] of rects) {
    paintGrayRect(light, width, x0, x1, 0);
    paintGrayRect(dark, width, x0, x1, 255);
  }

  const expected = [
    { x0: 0, x1: 54 },
    { x0: 54, x1: 106 },
    { x0: 106, x1: 200 },
  ];
  const lightChunks = splitLongLine(light, width, height, 100);
  assert.deepEqual(lightChunks, expected);
  assert.deepEqual(splitLongLine(dark, width, height, 100), expected);
  // Cuts land inside white-space gaps and stay contiguous within image bounds.
  for (const chunk of lightChunks) {
    assert.ok(chunk.x1 > chunk.x0);
    assert.ok(chunk.x1 - chunk.x0 <= 100);
  }
  assert.ok(lightChunks[1].x0 > 30 && lightChunks[1].x0 < 60);
  assert.ok(lightChunks[2].x0 > 80 && lightChunks[2].x0 < 110);
});

test('splitLongLine skips splitting when the line fits maxChunkW', () => {
  const width = 100;
  const height = 4;
  const rgb = makeGrayImage(width, height, 255);
  paintGrayRect(rgb, width, 40, 60, 0);
  assert.deepEqual(splitLongLine(rgb, width, height, 100), [{ x0: 0, x1: 100 }]);
});

test('splitLongLine clamps valley extension and cut to the search window bounds', () => {
  // Every column has identical energy, so the valley expands to the full
  // [lo, hi] window and the cut is clamped to its midpoint.
  const width = 200;
  const height = 2;
  const rgb = new Uint8Array(width * height * 3);
  for (let x = 0; x < width; x++) {
    const top = x * 3;
    rgb.fill(0, top, top + 3);
    rgb.fill(255, width * 3 + top, width * 3 + top + 3);
  }
  assert.deepEqual(splitLongLine(rgb, width, height, 100), [
    { x0: 0, x1: 75 },
    { x0: 75, x1: 150 },
    { x0: 150, x1: 200 },
  ]);
});

test('cropRgbColumns copies the requested horizontal slice', () => {
  const width = 3;
  const height = 2;
  const rgb = new Uint8Array(width * height * 3);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const offset = (y * width + x) * 3;
      const value = y * 10 + x;
      rgb[offset] = value;
      rgb[offset + 1] = value + 1;
      rgb[offset + 2] = value + 2;
    }
  }
  const cropped = cropRgbColumns(rgb, width, height, 1, 3);
  assert.equal(cropped.length, 2 * height * 3);
  assert.deepEqual(Array.from(cropped.slice(0, 3)), [1, 2, 3]);
  assert.deepEqual(Array.from(cropped.slice(3, 6)), [2, 3, 4]);
  assert.deepEqual(Array.from(cropped.slice(6, 9)), [11, 12, 13]);
  assert.deepEqual(Array.from(cropped.slice(9, 12)), [12, 13, 14]);
});
