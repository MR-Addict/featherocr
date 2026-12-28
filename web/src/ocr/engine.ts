import * as ort from 'onnxruntime-web/wasm';
import { beamDecodeVisual } from './ctc';
import { decodeImageFile, resizeLineToTensor, trimUniformMargins } from './preprocess';
import type { CropRect, ModelConfig, OcrResult } from './types';

export interface OcrEngine {
  config: ModelConfig;
  recognizeBlob(blob: Blob, crop?: CropRect | null): Promise<OcrResult>;
}

export const MODEL_CACHE_PREFIX = 'featherocr-model-';

let cachedPromise: Promise<OcrEngine> | null = null;

function resolveRelativeUrl(path: string): string {
  return new URL(path, window.location.href).toString();
}

async function fetchModelResponse(modelUrl: string): Promise<Response> {
  const response = await fetch(modelUrl);
  if (!response.ok) {
    throw new Error(`模型文件加载失败 (HTTP ${response.status})`);
  }
  return response;
}

async function cleanupOldModelCaches(currentCacheName: string): Promise<void> {
  try {
    const keys = await caches.keys();
    await Promise.all(
      keys
        .filter((key) => key.startsWith(MODEL_CACHE_PREFIX) && key !== currentCacheName)
        .map((key) => caches.delete(key))
    );
  } catch {
    // Cache API unavailable (private mode/quota); ignore cleanup failures.
  }
}

async function fetchModelBytes(version: string, modelUrl: string): Promise<Uint8Array> {
  const cacheName = MODEL_CACHE_PREFIX + 'v' + version;
  if (typeof caches === 'undefined') {
    const response = await fetchModelResponse(modelUrl);
    return new Uint8Array(await response.arrayBuffer());
  }

  let cache: Cache | null = null;
  try {
    cache = await caches.open(cacheName);
  } catch {
    cache = null;
  }

  if (cache) {
    try {
      const cached = await cache.match(modelUrl);
      if (cached) {
        const bytes = new Uint8Array(await cached.arrayBuffer());
        await cleanupOldModelCaches(cacheName);
        return bytes;
      }
    } catch {
      // Cache read failed; fall through to a single network request.
    }
  }

  const response = await fetchModelResponse(modelUrl);
  if (cache) {
    try {
      await cache.put(modelUrl, response.clone());
    } catch {
      // Cache write failed; continue with the fetched response.
    }
  }
  const bytes = new Uint8Array(await response.arrayBuffer());
  await cleanupOldModelCaches(cacheName);
  return bytes;
}

export function loadOcrEngine(): Promise<OcrEngine> {
  if (cachedPromise) return cachedPromise;

  cachedPromise = (async () => {
    // Single-threaded WASM works cleanly on GitHub Pages without COOP/COEP headers.
    ort.env.wasm.wasmPaths = resolveRelativeUrl('./ort/');
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;

    const configResponse = await fetch('./model/config.json', { cache: 'no-cache' });
    if (!configResponse.ok) {
      throw new Error(`模型配置加载失败 (HTTP ${configResponse.status})`);
    }
    const config = (await configResponse.json()) as ModelConfig;

    const modelBytes = await fetchModelBytes(config.version, './model/featherocr.onnx');

    const session = await ort.InferenceSession.create(modelBytes, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });

    const inputName = session.inputNames[0];
    const outputName = session.outputNames[0];
    const stretch = config.stretch ?? 1.0;

    return {
      config,
      async recognizeBlob(blob: Blob, crop?: CropRect | null): Promise<OcrResult> {
        const start = performance.now();
        const decoded = await decodeImageFile(blob, crop);
        const trimmed = trimUniformMargins(decoded.rgb, decoded.width, decoded.height);
        const tensorData = resizeLineToTensor(
          trimmed.rgb,
          trimmed.width,
          trimmed.height,
          config.input_width,
          config.input_height,
          stretch
        );

        if (!tensorData) {
          return {
            text: '',
            candidate: '',
            status: 'empty',
            score: 0,
            threshold: config.threshold,
            elapsedMs: performance.now() - start,
            sourceWidth: decoded.sourceWidth,
            sourceHeight: decoded.sourceHeight,
            resizedWidth: 0,
            inputWidth: config.input_width,
            inputHeight: config.input_height,
            trimmed: trimmed.trimmed,
            cropped: decoded.cropped,
          };
        }

        const inputTensor = new ort.Tensor('float32', tensorData.data, [
          1,
          3,
          config.input_height,
          config.input_width,
        ]);
        const outputs = await session.run({ [inputName]: inputTensor });
        const output = outputs[outputName];
        const [, steps, classes] = output.dims;
        if (classes !== config.alphabet.length + 1) {
          throw new Error(`模型输出维度不匹配: ${classes}`);
        }

        const reading = beamDecodeVisual(
          output.data as Float32Array,
          steps,
          config.alphabet,
          24,
          'auto'
        );

        const elapsedMs = performance.now() - start;
        const reject = reading.text.length === 0 || reading.score < config.threshold;
        const status =
          reading.text.length === 0 ? 'empty' : reject ? 'low_confidence' : 'ok';

        return {
          text: reject ? '' : reading.text,
          candidate: reading.text,
          status,
          score: reading.score,
          threshold: config.threshold,
          elapsedMs,
          sourceWidth: decoded.sourceWidth,
          sourceHeight: decoded.sourceHeight,
          resizedWidth: tensorData.resizedWidth,
          inputWidth: config.input_width,
          inputHeight: config.input_height,
          trimmed: trimmed.trimmed,
          cropped: decoded.cropped,
        };
      },
    };
  })().catch((err) => {
    cachedPromise = null;
    throw err;
  });

  return cachedPromise;
}
