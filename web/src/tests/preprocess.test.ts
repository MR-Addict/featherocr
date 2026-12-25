import assert from 'node:assert/strict';
import test from 'node:test';
import {
  resizeLineToTensor,
  roundHalfToEven,
  scaledWidth,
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

test('validateImageMeta rejects oversized images', () => {
  assert.throws(() => validateImageMeta(2049, 10));
  assert.throws(() => validateImageMeta(1000, 1000));
  assert.throws(() => validateImageMeta(100, 32, 1024 * 1024 + 1));
});
