/// <reference lib="webworker" />
import { loadOcrEngine, type OcrEngine } from '@featherocr/common/ocr/engine';
import type { OcrResult } from '@featherocr/common/ocr/types';

export type WorkerRequest =
  | {
      type: 'RUN';
      id: string;
      buffer: ArrayBuffer;
      mimeType: string;
      wasmPaths: string;
      configUrl: string;
      modelUrl: string;
    }
  | { type: 'DISPOSE' };

export type WorkerResponse =
  | { type: 'STATUS'; state: 'loading' | 'ready'; modelVersion?: string; threshold?: number }
  | { type: 'RESULT'; id: string; result: OcrResult }
  | { type: 'ERROR'; id?: string; error: string; errorKey?: string }
  | { type: 'DISPOSED' };

const ctx = self as unknown as DedicatedWorkerGlobalScope;

let engine: OcrEngine | null = null;
let enginePromise: Promise<OcrEngine> | null = null;

async function ensureEngine(
  wasmPaths: string,
  configUrl: string,
  modelUrl: string
): Promise<OcrEngine> {
  if (engine) return engine;
  if (!enginePromise) {
    ctx.postMessage({ type: 'STATUS', state: 'loading' } satisfies WorkerResponse);
    enginePromise = loadOcrEngine({
      wasmPaths,
      configUrl,
      modelUrl,
      useCache: false,
      configCache: 'default',
      numThreads: 1,
      proxy: false,
    })
      .then((loaded) => {
        engine = loaded;
        ctx.postMessage({
          type: 'STATUS',
          state: 'ready',
          modelVersion: loaded.config.version,
          threshold: loaded.config.threshold,
        } satisfies WorkerResponse);
        return loaded;
      })
      .catch((err) => {
        enginePromise = null;
        throw err;
      });
  }
  return await enginePromise;
}

ctx.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const msg = event.data;
  if (msg.type === 'DISPOSE') {
    const active = engine;
    engine = null;
    enginePromise = null;
    try {
      if (active) await active.dispose();
    } catch {
      // Ignore disposal errors when shutting down worker.
    }
    ctx.postMessage({ type: 'DISPOSED' } satisfies WorkerResponse);
    return;
  }

  try {
    const ocr = await ensureEngine(msg.wasmPaths, msg.configUrl, msg.modelUrl);
    const blob = new Blob([msg.buffer], { type: msg.mimeType || 'image/png' });
    const result = await ocr.recognizeBlob(blob);
    ctx.postMessage({ type: 'RESULT', id: msg.id, result } satisfies WorkerResponse);
  } catch (err) {
    ctx.postMessage({
      type: 'ERROR',
      id: msg.id,
      error: err instanceof Error ? err.message : 'Offline OCR inference failed',
      errorKey: err instanceof Error ? undefined : 'errInferenceFailed',
    } satisfies WorkerResponse);
  }
};
