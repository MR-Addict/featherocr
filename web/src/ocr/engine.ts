import * as ort from 'onnxruntime-web/wasm';
import { beamDecodeVisual } from './ctc';
import { decodeImageFile, resizeLineToTensor } from './preprocess';
import type { ModelConfig, OcrResult } from './types';

export interface OcrEngine {
  config: ModelConfig;
  recognizeBlob(blob: Blob): Promise<OcrResult>;
}

let cachedPromise: Promise<OcrEngine> | null = null;

function resolveRelativeUrl(path: string): string {
  return new URL(path, window.location.href).toString();
}

export function loadOcrEngine(): Promise<OcrEngine> {
  if (cachedPromise) return cachedPromise;

  cachedPromise = (async () => {
    // Single-threaded WASM works cleanly on GitHub Pages without COOP/COEP headers.
    ort.env.wasm.wasmPaths = resolveRelativeUrl('./ort/');
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;

    const configResponse = await fetch('./model/config.json');
    if (!configResponse.ok) {
      throw new Error(`模型配置加载失败 (HTTP ${configResponse.status})`);
    }
    const config = (await configResponse.json()) as ModelConfig;

    const modelResponse = await fetch('./model/featherocr.onnx');
    if (!modelResponse.ok) {
      throw new Error(`模型文件加载失败 (HTTP ${modelResponse.status})`);
    }
    const modelBytes = new Uint8Array(await modelResponse.arrayBuffer());

    const session = await ort.InferenceSession.create(modelBytes, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });

    const inputName = session.inputNames[0];
    const outputName = session.outputNames[0];
    const stretch = config.stretch ?? 1.0;

    return {
      config,
      async recognizeBlob(blob: Blob): Promise<OcrResult> {
        const start = performance.now();
        const decoded = await decodeImageFile(blob);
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
            threshold: config.threshold,
            elapsedMs: performance.now() - start,
            sourceWidth: decoded.width,
            sourceHeight: decoded.height,
            resizedWidth: 0,
            inputWidth: config.input_width,
            inputHeight: config.input_height,
            modelVersion: config.version,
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
          sourceWidth: decoded.width,
          sourceHeight: decoded.height,
          resizedWidth: tensorData.resizedWidth,
          inputWidth: config.input_width,
          inputHeight: config.input_height,
          modelVersion: config.version,
        };
      },
    };
  })().catch((err) => {
    cachedPromise = null;
    throw err;
  });

  return cachedPromise;
}
