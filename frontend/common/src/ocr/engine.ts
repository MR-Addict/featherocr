import * as ort from 'onnxruntime-web/wasm';
import { beamDecodeVisual, type DecodedReading } from './ctc.ts';
import { decodeImageFile } from './image.ts';
import {
  cropRgbColumns,
  resizeLineToTensor,
  splitLongLine,
  uniformCrop,
} from './preprocess.ts';
import type {
  DecodedImage,
  ModelConfig,
  OcrResult,
  PreprocessedTensor,
} from './types.ts';

export interface OcrEngine {
  config: ModelConfig;
  recognizeBlob(blob: Blob): Promise<OcrResult>;
  recognizeDecoded(decoded: DecodedImage): Promise<OcrResult>;
  dispose(): Promise<void>;
}

export interface OcrEngineOptions {
  wasmPaths: string;
  configUrl: string;
  modelUrl: string;
  useCache?: boolean;
  configCache?: RequestCache;
  numThreads?: number;
  proxy?: boolean;
}

const MODEL_CACHE_PREFIX = 'featherocr-model-';
const engineCache = new Map<string, Promise<OcrEngine>>();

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

async function fetchModelBytes(
  version: string,
  modelUrl: string,
  useCache: boolean
): Promise<Uint8Array> {
  if (!useCache || typeof caches === 'undefined') {
    const response = await fetchModelResponse(modelUrl);
    return new Uint8Array(await response.arrayBuffer());
  }

  const cacheName = MODEL_CACHE_PREFIX + 'v' + version;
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

export function loadOcrEngine(options: OcrEngineOptions): Promise<OcrEngine> {
  const cacheKey = `${options.wasmPaths}|${options.configUrl}|${options.modelUrl}`;
  const existing = engineCache.get(cacheKey);
  if (existing) return existing;

  const promise = (async () => {
    ort.env.wasm.wasmPaths = options.wasmPaths;
    ort.env.wasm.numThreads = options.numThreads ?? 1;
    ort.env.wasm.proxy = options.proxy ?? false;

    const configResponse = await fetch(options.configUrl, {
      cache: options.configCache ?? 'no-cache',
    });
    if (!configResponse.ok) {
      throw new Error(`模型配置加载失败 (HTTP ${configResponse.status})`);
    }
    const config = (await configResponse.json()) as ModelConfig;

    const modelBytes = await fetchModelBytes(
      config.version,
      options.modelUrl,
      options.useCache ?? true
    );

    const session = await ort.InferenceSession.create(modelBytes, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });

    const inputName = session.inputNames[0];
    const outputName = session.outputNames[0];
    const stretch = config.stretch ?? 1.0;
    let disposed = false;

    const runTensor = async (tensorData: PreprocessedTensor): Promise<DecodedReading> => {
      if (disposed) {
        throw new Error('OCR 引擎已释放。');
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
      return beamDecodeVisual(
        output.data as Float32Array,
        steps,
        config.alphabet,
        24,
        'auto'
      );
    };

    const recognizeDecoded = async (
      decoded: DecodedImage,
      startTime?: number
    ): Promise<OcrResult> => {
      const start = startTime ?? performance.now();
      const tensorData = resizeLineToTensor(
        decoded.rgb,
        decoded.width,
        decoded.height,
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
          elapsedMs: performance.now() - start,
          sourceWidth: decoded.width,
          sourceHeight: decoded.height,
          resizedWidth: 0,
          inputHeight: config.input_height,
        };
      }

      let reading = await runTensor(tensorData);

      if (reading.text.length === 0 || reading.score < config.threshold) {
        const ultraWide =
          decoded.width * config.input_height >
          decoded.height * config.input_width * 1.25;
        if (ultraWide) {
          const maxChunkW = Math.trunc(
            (config.input_width * decoded.height) / config.input_height
          );
          if (maxChunkW > 0) {
            const chunks = splitLongLine(
              decoded.rgb,
              decoded.width,
              decoded.height,
              maxChunkW
            );
            let text = '';
            let score = 0;
            let segments = 0;
            for (const { x0, x1 } of chunks) {
              if (
                x1 <= x0 ||
                uniformCrop(decoded.rgb, decoded.width, decoded.height, x0, x1)
              ) {
                continue;
              }
              const cropped = cropRgbColumns(
                decoded.rgb,
                decoded.width,
                decoded.height,
                x0,
                x1
              );
              const partTensor = resizeLineToTensor(
                cropped,
                x1 - x0,
                decoded.height,
                config.input_width,
                config.input_height,
                stretch
              );
              if (!partTensor) continue;
              const part = await runTensor(partTensor);
              if (part.text.length === 0) continue;
              text += part.text;
              score = segments ? Math.min(score, part.score) : part.score;
              segments++;
            }
            if (segments >= 2 && text.length > 0 && score >= config.threshold) {
              reading = { text, score };
            }
          }
        }
      }

      const elapsedMs = performance.now() - start;
      const reject = reading.text.length === 0 || reading.score < config.threshold;
      const status =
        reading.text.length === 0 ? 'empty' : reject ? 'low_confidence' : 'ok';

      return {
        text: reject ? '' : reading.text,
        candidate: reading.text,
        status,
        score: reading.score,
        elapsedMs,
        sourceWidth: decoded.width,
        sourceHeight: decoded.height,
        resizedWidth: tensorData.resizedWidth,
        inputHeight: config.input_height,
      };
    };

    return {
      config,
      recognizeDecoded: (decoded: DecodedImage) => recognizeDecoded(decoded),
      async recognizeBlob(blob: Blob): Promise<OcrResult> {
        const start = performance.now();
        const decoded = await decodeImageFile(blob);
        return await recognizeDecoded(decoded, start);
      },
      async dispose(): Promise<void> {
        if (disposed) return;
        disposed = true;
        engineCache.delete(cacheKey);
        await session.release();
      },
    };
  })().catch((err) => {
    engineCache.delete(cacheKey);
    throw err;
  });

  engineCache.set(cacheKey, promise);
  return promise;
}
