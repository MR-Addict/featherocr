export const MAX_FILE_BYTES = 1024 * 1024;
export const MAX_DIMENSION = 2048;
export const MAX_PIXELS = 262144;
export const ALLOWED_MIME_TYPES = new Set(['image/png', 'image/jpeg']);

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
    throw new Error('图片超过 1 MiB 限制，请先裁剪为单行文字区域。');
  }
  if (
    !Number.isInteger(width) ||
    !Number.isInteger(height) ||
    width < 1 ||
    height < 1 ||
    width > MAX_DIMENSION ||
    height > MAX_DIMENSION ||
    width * height > MAX_PIXELS
  ) {
    throw new Error(
      `图片尺寸无效或过大（${width}×${height}），要求每边不超过 ${MAX_DIMENSION} 像素且总像素不超过 ${MAX_PIXELS}。`
    );
  }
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
  width: number;
  height: number;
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

  const dw = scaledWidth(width, height, inputWidth, inputHeight, stretch);
  const left = new Int32Array(dw);
  const right = new Int32Array(dw);
  const fx = new Float64Array(dw);

  for (let x = 0; x < dw; x++) {
    const sx = clamp(((x + 0.5) * width) / dw - 0.5, 0, width - 1);
    const l = Math.trunc(sx);
    left[x] = l;
    right[x] = l + 1 < width ? l + 1 : width - 1;
    fx[x] = sx - l;
  }

  const plane = inputWidth * inputHeight;
  const data = new Float32Array(3 * plane);

  for (let y = 0; y < inputHeight; y++) {
    const sy = clamp(((y + 0.5) * height) / inputHeight - 0.5, 0, height - 1);
    const top = Math.trunc(sy);
    const bottom = top + 1 < height ? top + 1 : height - 1;
    const fy = sy - top;

    const topOffset = 3 * top * width;
    const bottomOffset = 3 * bottom * width;
    const rowOut = y * inputWidth;

    for (let x = 0; x < dw; x++) {
      const ptl = topOffset + left[x] * 3;
      const ptr = topOffset + right[x] * 3;
      const pbl = bottomOffset + left[x] * 3;
      const pbr = bottomOffset + right[x] * 3;
      const f = fx[x];

      for (let c = 0; c < 3; c++) {
        const chOffset = 2 - c; // RGB -> BGR
        const tl = rgb[ptl + chOffset];
        const a = tl + (rgb[ptr + chOffset] - tl) * f;
        const bl = rgb[pbl + chOffset];
        const b = bl + (rgb[pbr + chOffset] - bl) * f;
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

  return { data, resizedWidth: dw, width: inputWidth, height: inputHeight };
}

export async function decodeImageFile(
  file: Blob
): Promise<{ rgb: Uint8Array; width: number; height: number; byteLength: number }> {
  if (!ALLOWED_MIME_TYPES.has(file.type)) {
    throw new Error('仅支持 PNG 和 JPEG 图片格式。');
  }
  if (file.size > MAX_FILE_BYTES) {
    throw new Error('图片超过 1 MiB 限制，请先裁剪为单行文字区域。');
  }

  const bitmap = await createImageBitmap(file, {
    premultiplyAlpha: 'none',
    colorSpaceConversion: 'none',
  });
  try {
    const { width, height } = bitmap;
    validateImageMeta(width, height, file.size);
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) {
      throw new Error('浏览器不支持 Canvas 2D 图像处理。');
    }
    ctx.drawImage(bitmap, 0, 0);
    const imageData = ctx.getImageData(0, 0, width, height);
    return {
      rgb: rgbaToRgb(imageData.data),
      width,
      height,
      byteLength: file.size,
    };
  } finally {
    bitmap.close();
  }
}
