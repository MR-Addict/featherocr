import type { ImagePayload } from '../shared/messages.ts';

const lastFingerprintMap = new WeakMap<Element, string>();

function fnv1aHash(bytes: Uint8Array): string {
  let hash = 0x811c9dc5;
  for (let i = 0; i < bytes.length; i++) {
    hash ^= bytes[i];
    hash = Math.imul(hash, 0x01000193);
  }
  return (hash >>> 0).toString(16).padStart(8, '0');
}

function hashCanvasPixels(canvas: HTMLCanvasElement): string | null {
  try {
    const sample = document.createElement('canvas');
    sample.width = 32;
    sample.height = 12;
    const ctx = sample.getContext('2d', { willReadFrequently: true });
    if (!ctx) return null;
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, 32, 12);
    ctx.drawImage(canvas, 0, 0, 32, 12);
    const data = ctx.getImageData(0, 0, 32, 12).data;
    const gray = new Uint8Array(32 * 12);
    for (let i = 0, j = 0; i < data.length; i += 4, j++) {
      gray[j] = Math.round(0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2]);
    }
    return fnv1aHash(gray);
  } catch {
    return null;
  }
}

function drawElementToDataUrl(el: HTMLImageElement | HTMLCanvasElement): string | null {
  try {
    const width = el instanceof HTMLImageElement ? el.naturalWidth : el.width;
    const height = el instanceof HTMLImageElement ? el.naturalHeight : el.height;
    if (width <= 0 || height <= 0) return null;
    if (el instanceof HTMLCanvasElement) {
      return el.toDataURL('image/png');
    }
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    if (!ctx) return null;
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, width, height);
    ctx.drawImage(el, 0, 0, width, height);
    return canvas.toDataURL('image/png');
  } catch {
    // Tainted cross-origin canvas; caller falls back to SW credentialed fetch.
    return null;
  }
}

function extractBackgroundUrl(el: HTMLElement): string | null {
  const bg = getComputedStyle(el).backgroundImage;
  const match = bg.match(/url\((["']?)(.*?)\1\)/i);
  return match && match[2] ? match[2] : null;
}

async function svgElementToDataUrl(svg: SVGElement): Promise<string | null> {
  try {
    const serialized = new XMLSerializer().serializeToString(svg);
    const svgBlob = new Blob([serialized], { type: 'image/svg+xml;charset=utf-8' });
    const url = URL.createObjectURL(svgBlob);
    try {
      const img = new Image();
      await new Promise<void>((resolve, reject) => {
        img.onload = () => resolve();
        img.onerror = () => reject(new Error('SVG 渲染失败'));
        img.src = url;
      });
      const rect = svg.getBoundingClientRect();
      const width = Math.max(1, Math.round(rect.width || 120));
      const height = Math.max(1, Math.round(rect.height || 40));
      const canvas = document.createElement('canvas');
      canvas.width = width;
      canvas.height = height;
      const ctx = canvas.getContext('2d');
      if (!ctx) return null;
      ctx.fillStyle = '#ffffff';
      ctx.fillRect(0, 0, width, height);
      ctx.drawImage(img, 0, 0, width, height);
      return canvas.toDataURL('image/png');
    } finally {
      URL.revokeObjectURL(url);
    }
  } catch {
    return null;
  }
}

export interface ExtractedImage {
  payload: ImagePayload;
  fingerprint: string;
}

export function isDuplicateFingerprint(el: Element, fingerprint: string): boolean {
  return lastFingerprintMap.get(el) === fingerprint;
}

export function markRecognizedFingerprint(el: Element, fingerprint: string): void {
  lastFingerprintMap.set(el, fingerprint);
}

export async function extractCaptchaImage(el: HTMLElement): Promise<ExtractedImage | null> {
  if (el instanceof HTMLCanvasElement) {
    const dataUrl = drawElementToDataUrl(el);
    if (!dataUrl) return null;
    const hash = hashCanvasPixels(el) ?? `${el.width}x${el.height}:${dataUrl.length}`;
    return {
      payload: { kind: 'dataUrl', dataUrl },
      fingerprint: `canvas:${el.width}x${el.height}:${hash}`,
    };
  }

  if (el instanceof HTMLImageElement) {
    const src = el.currentSrc || el.src;
    if (!src) return null;
    const dataUrl = src.startsWith('data:') ? src : drawElementToDataUrl(el);
    if (dataUrl) {
      const sample = dataUrl.slice(-48);
      return {
        payload: { kind: 'dataUrl', dataUrl },
        fingerprint: `img:${el.naturalWidth}x${el.naturalHeight}:${dataUrl.length}:${sample}`,
      };
    }
    // 跨域图片被 Canvas 污染时交给 Service Worker 携带会话拉取
    return {
      payload: { kind: 'url', url: src },
      fingerprint: `url:${src}:${el.naturalWidth}x${el.naturalHeight}`,
    };
  }

  if (el instanceof SVGElement) {
    const dataUrl = await svgElementToDataUrl(el);
    if (!dataUrl) return null;
    return {
      payload: { kind: 'dataUrl', dataUrl },
      fingerprint: `svg:${dataUrl.length}:${dataUrl.slice(-48)}`,
    };
  }

  const bgUrl = extractBackgroundUrl(el);
  if (!bgUrl) return null;
  if (bgUrl.startsWith('data:')) {
    return {
      payload: { kind: 'dataUrl', dataUrl: bgUrl },
      fingerprint: `bg-data:${bgUrl.length}:${bgUrl.slice(-48)}`,
    };
  }
  return {
    payload: { kind: 'url', url: bgUrl },
    fingerprint: `bg-url:${bgUrl}`,
  };
}
