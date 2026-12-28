import type { CropRect } from './types.ts';

export const MAX_FILE_BYTES = 16 * 1024 * 1024;
export const MAX_DIMENSION = 8192;
export const MAX_DECODE_PIXELS = 262144;
export const ALLOWED_MIME_TYPES = new Set(['image/png', 'image/jpeg', 'image/webp']);

export function clamp(value: number, min: number, max: number): number {
  return value < min ? min : value > max ? max : value;
}

/** Matches C++ std::nearbyint under default IEEE-754 FE_TONEAREST rounding. */
export function roundHalfToEven(value: number): number {
  const floor = Math.floor(value);
  const diff = value - floor;
  if (diff < 0.5) return floor;
  if (diff > 0.5) return floor + 1;
  return floor % 2 === 0 ? floor : floor + 1;
}

export function scaledWidth(
  width: number,
  height: number,
  inputWidth: number,
  inputHeight: number,
  stretch: number
): number {
  return clamp(roundHalfToEven((width * inputHeight * stretch) / height), 12, inputWidth);
}

export function validateImageMeta(width: number, height: number, byteLength?: number): void {
  if (byteLength !== undefined && byteLength > MAX_FILE_BYTES) {
    throw new Error('图片超过 16 MiB 限制，请先裁剪为单行文字区域。');
  }
  if (
    !Number.isInteger(width) ||
    !Number.isInteger(height) ||
    width < 1 ||
    height < 1 ||
    width > MAX_DIMENSION ||
    height > MAX_DIMENSION
  ) {
    throw new Error(
      `图片尺寸无效或过大（${width}×${height}），要求每边不超过 ${MAX_DIMENSION} 像素。`
    );
  }
}

export function resolveCropBounds(
  srcWidth: number,
  srcHeight: number,
  crop: CropRect
): { sx: number; sy: number; sw: number; sh: number } {
  const sx = clamp(Math.round(crop.x * srcWidth), 0, Math.max(0, srcWidth - 1));
  const sy = clamp(Math.round(crop.y * srcHeight), 0, Math.max(0, srcHeight - 1));
  const ex = clamp(Math.round((crop.x + crop.width) * srcWidth), sx + 1, srcWidth);
  const ey = clamp(Math.round((crop.y + crop.height) * srcHeight), sy + 1, srcHeight);
  return { sx, sy, sw: ex - sx, sh: ey - sy };
}

export function trimUniformMargins(
  rgb: Uint8Array,
  width: number,
  height: number,
  options?: { tolerance?: number; pad?: number }
): { rgb: Uint8Array; width: number; height: number; trimmed: boolean } {
  const tolerance = options?.tolerance ?? 10;
  const pad = options?.pad ?? 3;
  const unchanged = { rgb, width, height, trimmed: false };
  if (width < 1 || height < 1 || rgb.length !== width * height * 3) {
    return unchanged;
  }

  const corners: Array<[number, number]> = [
    [0, 0],
    [width - 1, 0],
    [0, height - 1],
    [width - 1, height - 1],
  ];
  const cornerPixels = corners.map(([cx, cy]) => {
    const offset = (cy * width + cx) * 3;
    return [rgb[offset], rgb[offset + 1], rgb[offset + 2]];
  });

  for (let c = 0; c < 3; c++) {
    let min = cornerPixels[0][c];
    let max = cornerPixels[0][c];
    for (let i = 1; i < 4; i++) {
      const value = cornerPixels[i][c];
      if (value < min) min = value;
      if (value > max) max = value;
    }
    if (max - min > tolerance) {
      return unchanged;
    }
  }

  const bg = [0, 1, 2].map((c) =>
    Math.round(
      (cornerPixels[0][c] + cornerPixels[1][c] + cornerPixels[2][c] + cornerPixels[3][c]) / 4
    )
  );

  const matchesBg = (offset: number): boolean =>
    Math.abs(rgb[offset] - bg[0]) <= tolerance &&
    Math.abs(rgb[offset + 1] - bg[1]) <= tolerance &&
    Math.abs(rgb[offset + 2] - bg[2]) <= tolerance;

  const rowUniform = (y: number): boolean => {
    let offset = y * width * 3;
    for (let x = 0; x < width; x++, offset += 3) {
      if (!matchesBg(offset)) return false;
    }
    return true;
  };

  const colUniform = (x: number): boolean => {
    let offset = x * 3;
    const step = width * 3;
    for (let y = 0; y < height; y++, offset += step) {
      if (!matchesBg(offset)) return false;
    }
    return true;
  };

  let top = 0;
  while (top < height && rowUniform(top)) top++;
  if (top >= height) return unchanged;

  let bottom = height - 1;
  while (bottom > top && rowUniform(bottom)) bottom--;

  let left = 0;
  while (left < width && colUniform(left)) left++;
  if (left >= width) return unchanged;

  let right = width - 1;
  while (right > left && colUniform(right)) right--;

  const x0 = Math.max(0, left - pad);
  const y0 = Math.max(0, top - pad);
  const x1 = Math.min(width - 1, right + pad);
  const y1 = Math.min(height - 1, bottom + pad);
  const newW = x1 - x0 + 1;
  const newH = y1 - y0 + 1;

  if (newW < 8 || newH < 8 || (newW === width && newH === height)) {
    return unchanged;
  }

  const out = new Uint8Array(newW * newH * 3);
  for (let y = 0; y < newH; y++) {
    const srcStart = ((y0 + y) * width + x0) * 3;
    out.set(rgb.subarray(srcStart, srcStart + newW * 3), y * newW * 3);
  }
  return { rgb: out, width: newW, height: newH, trimmed: true };
}

export function downsampleBox2x(
  rgb: Uint8Array,
  width: number,
  height: number,
  targetHeight: number
): { rgb: Uint8Array; width: number; height: number } {
  let currentRgb = rgb;
  let w = width;
  let h = height;

  while (h > targetHeight * 2 && w >= 2 && h >= 2) {
    const nw = Math.floor(w / 2);
    const nh = Math.floor(h / 2);
    const next = new Uint8Array(nw * nh * 3);
    for (let y = 0; y < nh; y++) {
      const row0 = 2 * y * w * 3;
      const row1 = (2 * y + 1) * w * 3;
      for (let x = 0; x < nw; x++) {
        const offsets = [
          row0 + 2 * x * 3,
          row0 + (2 * x + 1) * 3,
          row1 + 2 * x * 3,
          row1 + (2 * x + 1) * 3,
        ];
        const outOffset = (y * nw + x) * 3;
        for (let c = 0; c < 3; c++) {
          const sum =
            currentRgb[offsets[0] + c] +
            currentRgb[offsets[1] + c] +
            currentRgb[offsets[2] + c] +
            currentRgb[offsets[3] + c];
          next[outOffset + c] = Math.floor(sum / 4 + 0.5);
        }
      }
    }
    currentRgb = next;
    w = nw;
    h = nh;
  }

  if (currentRgb === rgb) {
    return { rgb, width, height };
  }
  return { rgb: currentRgb, width: w, height: h };
}

export function isSolidColorRgb(rgb: Uint8Array, pixelCount: number): boolean {
  if (pixelCount <= 1) return true;
  const r0 = rgb[0];
  const g0 = rgb[1];
  const b0 = rgb[2];
  for (let i = 3; i < pixelCount * 3; i += 3) {
    if (rgb[i] !== r0 || rgb[i + 1] !== g0 || rgb[i + 2] !== b0) {
      return false;
    }
  }
  return true;
}

export interface LongLineSegment {
  x0: number;
  x1: number;
}

function computeLuma(rgb: Uint8Array, width: number, height: number): Float64Array {
  const luma = new Float64Array(width * height);
  for (let y = 0; y < height; y++) {
    const row = y * width * 3;
    for (let x = 0; x < width; x++) {
      const p = row + x * 3;
      luma[y * width + x] = 0.299 * rgb[p] + 0.587 * rgb[p + 1] + 0.114 * rgb[p + 2];
    }
  }
  return luma;
}

/** Matches src/reader.cpp::uniform_crop (all pixels in [x0, x1) share the first pixel's color). */
export function uniformCrop(
  rgb: Uint8Array,
  width: number,
  height: number,
  x0: number,
  x1: number
): boolean {
  const first = x0 * 3;
  const r0 = rgb[first];
  const g0 = rgb[first + 1];
  const b0 = rgb[first + 2];
  for (let y = 0; y < height; y++) {
    const row = y * width * 3;
    for (let x = x0; x < x1; x++) {
      const p = row + x * 3;
      if (rgb[p] !== r0 || rgb[p + 1] !== g0 || rgb[p + 2] !== b0) return false;
    }
  }
  return true;
}

/** Median column baseline luma, matching background_luma in src/reader.cpp::split_long_line. */
export function backgroundLuma(rgb: Uint8Array, width: number, height: number): number {
  const luma = computeLuma(rgb, width, height);
  const sorted = luma.slice().sort();
  return sorted[Math.floor(sorted.length / 2)];
}

/**
 * Matches src/reader.cpp::split_long_line exactly:
 * - Column energy is the sum of absolute deviations from median background luma.
 * - 5-column smoothing window (x-2 .. x+2).
 * - Cut at the midpoint of the low-energy valley around the minimum in
 *   [start + maxChunkW/2, start + maxChunkW], expanding while <= best + 25% of range.
 */
export function splitLongLine(
  rgb: Uint8Array,
  width: number,
  height: number,
  maxChunkW: number
): LongLineSegment[] {
  const luma = computeLuma(rgb, width, height);
  const sorted = luma.slice().sort();
  const background = sorted[Math.floor(sorted.length / 2)];

  const energy = new Float64Array(width);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      energy[x] += Math.abs(luma[y * width + x] - background);
    }
  }
  const smoothed = new Float64Array(width);
  for (let x = 0; x < width; x++) {
    const lo = Math.max(0, x - 2);
    const hi = Math.min(width, x + 3);
    let sum = 0;
    for (let i = lo; i < hi; i++) sum += energy[i];
    smoothed[x] = sum / (hi - lo);
  }

  const chunks: LongLineSegment[] = [];
  let start = 0;
  while (start < width) {
    if (width - start <= maxChunkW) {
      chunks.push({ x0: start, x1: width });
      break;
    }
    const lo = start + Math.trunc(maxChunkW / 2);
    const hi = start + maxChunkW;
    let best = lo;
    let bestValue = smoothed[lo];
    let maxValue = bestValue;
    for (let x = lo + 1; x <= hi; x++) {
      if (smoothed[x] < bestValue) {
        bestValue = smoothed[x];
        best = x;
      }
      if (smoothed[x] > maxValue) maxValue = smoothed[x];
    }
    const limit = bestValue + 0.25 * (maxValue - bestValue);
    let left = best;
    let right = best;
    while (left > lo && smoothed[left - 1] <= limit) left--;
    while (right < hi && smoothed[right + 1] <= limit) right++;
    const cut = clamp(Math.trunc((left + right) / 2), lo, hi);
    chunks.push({ x0: start, x1: cut });
    start = cut;
  }
  return chunks;
}

/** Horizontally slices columns [x0, x1) into a contiguous RGB buffer for resizeLineToTensor. */
export function cropRgbColumns(
  rgb: Uint8Array,
  width: number,
  height: number,
  x0: number,
  x1: number
): Uint8Array {
  const chunkWidth = x1 - x0;
  const out = new Uint8Array(chunkWidth * height * 3);
  for (let y = 0; y < height; y++) {
    const src = (y * width + x0) * 3;
    out.set(rgb.subarray(src, src + chunkWidth * 3), y * chunkWidth * 3);
  }
  return out;
}

export function rgbaToRgb(rgba: Uint8ClampedArray | Uint8Array): Uint8Array {
  const pixelCount = rgba.length / 4;
  const rgb = new Uint8Array(pixelCount * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    rgb[j] = rgba[i];
    rgb[j + 1] = rgba[i + 1];
    rgb[j + 2] = rgba[i + 2];
  }
  return rgb;
}

export interface PreprocessedTensor {
  data: Float32Array;
  resizedWidth: number;
}

/**
 * Matches src/reader.cpp::resize_line (FEATHER_VISUAL_V07 path) exactly:
 * - Half-pixel bilinear sampling in float64
 * - Round via floor(v + 0.5) and clamp to [0, 255]
 * - Edge-replicate remaining columns to inputWidth
 * - RGB -> BGR channel ordering
 * - Normalize: x / 127.5 - 1.0
 * - Layout: NCHW [1, 3, inputHeight, inputWidth]
 */
export function resizeLineToTensor(
  rgb: Uint8Array,
  width: number,
  height: number,
  inputWidth: number,
  inputHeight: number,
  stretch: number
): PreprocessedTensor | null {
  validateImageMeta(width, height);
  if (rgb.length !== width * height * 3) {
    throw new Error('Invalid RGB pixel buffer length');
  }
  if (isSolidColorRgb(rgb, width * height)) {
    return null;
  }

  let srcRgb = rgb;
  let srcWidth = width;
  let srcHeight = height;
  if (height > inputHeight * 2) {
    const downsampled = downsampleBox2x(rgb, width, height, inputHeight);
    srcRgb = downsampled.rgb;
    srcWidth = downsampled.width;
    srcHeight = downsampled.height;
  }

  const dw = scaledWidth(srcWidth, srcHeight, inputWidth, inputHeight, stretch);
  const left = new Int32Array(dw);
  const right = new Int32Array(dw);
  const fx = new Float64Array(dw);

  for (let x = 0; x < dw; x++) {
    const sx = clamp(((x + 0.5) * srcWidth) / dw - 0.5, 0, srcWidth - 1);
    const l = Math.trunc(sx);
    left[x] = l;
    right[x] = l + 1 < srcWidth ? l + 1 : srcWidth - 1;
    fx[x] = sx - l;
  }

  const plane = inputWidth * inputHeight;
  const data = new Float32Array(3 * plane);

  for (let y = 0; y < inputHeight; y++) {
    const sy = clamp(((y + 0.5) * srcHeight) / inputHeight - 0.5, 0, srcHeight - 1);
    const top = Math.trunc(sy);
    const bottom = top + 1 < srcHeight ? top + 1 : srcHeight - 1;
    const fy = sy - top;

    const topOffset = 3 * top * srcWidth;
    const bottomOffset = 3 * bottom * srcWidth;
    const rowOut = y * inputWidth;

    for (let x = 0; x < dw; x++) {
      const ptl = topOffset + left[x] * 3;
      const ptr = topOffset + right[x] * 3;
      const pbl = bottomOffset + left[x] * 3;
      const pbr = bottomOffset + right[x] * 3;
      const f = fx[x];

      for (let c = 0; c < 3; c++) {
        const chOffset = 2 - c; // RGB -> BGR
        const tl = srcRgb[ptl + chOffset];
        const a = tl + (srcRgb[ptr + chOffset] - tl) * f;
        const bl = srcRgb[pbl + chOffset];
        const b = bl + (srcRgb[pbr + chOffset] - bl) * f;
        let value = Math.floor(a + (b - a) * fy + 0.5);
        value = clamp(value, 0, 255);
        data[c * plane + rowOut + x] = Math.fround(value) / Math.fround(127.5) - 1.0;
      }
    }

    for (let c = 0; c < 3; c++) {
      const last = data[c * plane + rowOut + (dw - 1)];
      for (let x = dw; x < inputWidth; x++) {
        data[c * plane + rowOut + x] = last;
      }
    }
  }

  return { data, resizedWidth: dw };
}

function canvasToPngBlob(canvas: HTMLCanvasElement): Promise<Blob> {
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (blob) resolve(blob);
      else reject(new Error('图像编码失败。'));
    }, 'image/png');
  });
}

export async function cropImageBlob(blob: Blob, crop: CropRect): Promise<Blob> {
  const bitmap = await createImageBitmap(blob, {
    imageOrientation: 'from-image',
    colorSpaceConversion: 'none',
  });
  try {
    const { sx, sy, sw, sh } = resolveCropBounds(bitmap.width, bitmap.height, crop);
    const canvas = document.createElement('canvas');
    canvas.width = sw;
    canvas.height = sh;
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      throw new Error('浏览器不支持 Canvas 2D 图像处理。');
    }
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, sw, sh);
    ctx.drawImage(bitmap, sx, sy, sw, sh, 0, 0, sw, sh);
    return await canvasToPngBlob(canvas);
  } finally {
    bitmap.close();
  }
}

export async function trimImageBlob(blob: Blob): Promise<Blob> {
  const decoded = await decodeImageFile(blob);
  const trimmed = trimUniformMargins(decoded.rgb, decoded.width, decoded.height);
  if (!trimmed.trimmed) return blob;

  const canvas = document.createElement('canvas');
  canvas.width = trimmed.width;
  canvas.height = trimmed.height;
  const ctx = canvas.getContext('2d');
  if (!ctx) return blob;

  const rgba = new Uint8ClampedArray(trimmed.width * trimmed.height * 4);
  for (let i = 0, j = 0; i < trimmed.rgb.length; i += 3, j += 4) {
    rgba[j] = trimmed.rgb[i];
    rgba[j + 1] = trimmed.rgb[i + 1];
    rgba[j + 2] = trimmed.rgb[i + 2];
    rgba[j + 3] = 255;
  }
  ctx.putImageData(new ImageData(rgba, trimmed.width, trimmed.height), 0, 0);
  return await canvasToPngBlob(canvas);
}

export async function decodeImageFile(
  file: Blob
): Promise<{ rgb: Uint8Array; width: number; height: number }> {
  if (!ALLOWED_MIME_TYPES.has(file.type)) {
    throw new Error('仅支持 PNG、JPEG 和 WebP 图片格式。');
  }
  if (file.size > MAX_FILE_BYTES) {
    throw new Error('图片超过 16 MiB 限制，请先裁剪为单行文字区域。');
  }

  const bitmap = await createImageBitmap(file, {
    imageOrientation: 'from-image',
    colorSpaceConversion: 'none',
  });
  try {
    const { width, height } = bitmap;
    validateImageMeta(width, height, file.size);

    let targetW = width;
    let targetH = height;
    if (width * height > MAX_DECODE_PIXELS || Math.max(width, height) > 1024) {
      const scale = Math.min(
        1,
        1024 / Math.max(width, height),
        Math.sqrt(MAX_DECODE_PIXELS / (width * height))
      );
      targetW = Math.max(1, Math.round(width * scale));
      targetH = Math.max(1, Math.round(height * scale));
    }

    const canvas = document.createElement('canvas');
    canvas.width = targetW;
    canvas.height = targetH;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) {
      throw new Error('浏览器不支持 Canvas 2D 图像处理。');
    }
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, targetW, targetH);
    ctx.drawImage(bitmap, 0, 0, width, height, 0, 0, targetW, targetH);
    const imageData = ctx.getImageData(0, 0, targetW, targetH);
    return {
      rgb: rgbaToRgb(imageData.data),
      width: targetW,
      height: targetH,
    };
  } finally {
    bitmap.close();
  }
}
