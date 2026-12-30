import {
  ALLOWED_MIME_TYPES,
  MAX_DECODE_PIXELS,
  MAX_FILE_BYTES,
  resolveCropBounds,
  rgbaToRgb,
  trimUniformMargins,
  validateImageMeta,
} from './preprocess.ts';
import type { CropRect, DecodedImage } from './types.ts';

interface CanvasLike2D {
  fillStyle: string | CanvasGradient | CanvasPattern;
  fillRect(x: number, y: number, w: number, h: number): void;
  drawImage(
    image: ImageBitmap,
    sx: number,
    sy: number,
    sw: number,
    sh: number,
    dx: number,
    dy: number,
    dw: number,
    dh: number
  ): void;
  getImageData(sx: number, sy: number, sw: number, sh: number): ImageData;
  putImageData(imageData: ImageData, dx: number, dy: number): void;
}

interface CanvasLike {
  width: number;
  height: number;
  getContext(
    contextId: '2d',
    options?: { willReadFrequently?: boolean }
  ): CanvasLike2D | null;
  convertToBlob?: (options?: { type?: string }) => Promise<Blob>;
  toBlob?: (callback: (blob: Blob | null) => void, type?: string) => void;
}

interface DomDocumentLike {
  createElement(tag: 'canvas'): CanvasLike;
}

interface WorkCanvas {
  canvas: CanvasLike;
  ctx: CanvasLike2D;
}

function createWorkCanvas(width: number, height: number, willReadFrequently = false): WorkCanvas {
  if (typeof OffscreenCanvas !== 'undefined') {
    const canvas = new OffscreenCanvas(width, height) as unknown as CanvasLike;
    const ctx = canvas.getContext('2d', { willReadFrequently });
    if (!ctx) {
      throw new Error('浏览器不支持 OffscreenCanvas 2D 图像处理。');
    }
    return { canvas, ctx };
  }
  const doc = (globalThis as { document?: DomDocumentLike }).document;
  if (!doc) {
    throw new Error('当前运行环境不支持 Canvas 2D 图像处理。');
  }
  const canvas = doc.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d', { willReadFrequently });
  if (!ctx) {
    throw new Error('浏览器不支持 Canvas 2D 图像处理。');
  }
  return { canvas, ctx };
}

async function canvasToPngBlob(canvas: CanvasLike): Promise<Blob> {
  if (typeof canvas.convertToBlob === 'function') {
    return await canvas.convertToBlob({ type: 'image/png' });
  }
  if (typeof canvas.toBlob === 'function') {
    return await new Promise<Blob>((resolve, reject) => {
      canvas.toBlob!((blob) => {
        if (blob) resolve(blob);
        else reject(new Error('图像编码失败。'));
      }, 'image/png');
    });
  }
  throw new Error('当前运行环境不支持 PNG 编码。');
}

export async function cropImageBlob(blob: Blob, crop: CropRect): Promise<Blob> {
  const bitmap = await createImageBitmap(blob, {
    imageOrientation: 'from-image',
    colorSpaceConversion: 'none',
  });
  try {
    const { sx, sy, sw, sh } = resolveCropBounds(bitmap.width, bitmap.height, crop);
    const { canvas, ctx } = createWorkCanvas(sw, sh);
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

  let work: WorkCanvas;
  try {
    work = createWorkCanvas(trimmed.width, trimmed.height);
  } catch {
    return blob;
  }

  const rgba = new Uint8ClampedArray(trimmed.width * trimmed.height * 4);
  for (let i = 0, j = 0; i < trimmed.rgb.length; i += 3, j += 4) {
    rgba[j] = trimmed.rgb[i];
    rgba[j + 1] = trimmed.rgb[i + 1];
    rgba[j + 2] = trimmed.rgb[i + 2];
    rgba[j + 3] = 255;
  }
  work.ctx.putImageData(new ImageData(rgba, trimmed.width, trimmed.height), 0, 0);
  return await canvasToPngBlob(work.canvas);
}

export async function decodeImageFile(file: Blob): Promise<DecodedImage> {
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

    const { ctx } = createWorkCanvas(targetW, targetH, true);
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
