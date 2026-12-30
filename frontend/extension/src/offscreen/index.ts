import type { OcrResult } from '@featherocr/common/ocr/types';
import type {
  EngineStatus,
  OffscreenRecognizeMessage,
  OffscreenRequest,
  RecognizeResponse,
} from '../shared/messages.ts';
import type { WorkerRequest, WorkerResponse } from './ocr.worker.ts';

interface QueuedTask {
  msg: OffscreenRecognizeMessage;
  resolve: (resp: RecognizeResponse) => void;
}

const status: EngineStatus = {
  state: 'unloaded',
  queueLength: 0,
};

let worker: Worker | null = null;
let activeTask: {
  id: string;
  resolve: (resp: RecognizeResponse) => void;
} | null = null;
const queue: QueuedTask[] = [];
let pumping = false;

function dataUrlToBuffer(dataUrl: string): { buffer: ArrayBuffer; mimeType: string } {
  const comma = dataUrl.indexOf(',');
  if (comma === -1) {
    throw Object.assign(new Error('Invalid image data URL'), { errorKey: 'errInvalidDataUrl' });
  }
  const header = dataUrl.slice(0, comma);
  const body = dataUrl.slice(comma + 1);
  const mimeMatch = header.match(/^data:([^;,]+)/i);
  const mimeType = mimeMatch ? mimeMatch[1].toLowerCase() : 'image/png';
  const isBase64 = /;base64$/i.test(header);
  const binary = isBase64 ? atob(body) : decodeURIComponent(body);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    bytes[i] = binary.charCodeAt(i);
  }
  return { buffer: bytes.buffer, mimeType };
}

function getOrCreateWorker(): Worker {
  if (worker) return worker;
  worker = new Worker(chrome.runtime.getURL('ocr.worker.js'), { type: 'module' });
  worker.onmessage = (event: MessageEvent<WorkerResponse>) => {
    const data = event.data;
    if (data.type === 'STATUS') {
      status.state = data.state;
      if (data.modelVersion) status.modelVersion = data.modelVersion;
      if (typeof data.threshold === 'number') status.threshold = data.threshold;
      status.lastError = undefined;
      return;
    }
    if (data.type === 'DISPOSED') {
      status.state = 'unloaded';
      return;
    }
    if (data.type === 'RESULT') {
      status.state = 'ready';
      status.lastError = undefined;
      if (activeTask && activeTask.id === data.id) {
        const done = activeTask;
        activeTask = null;
        done.resolve({ ok: true, result: data.result });
        void pumpQueue();
      }
      return;
    }
    if (data.type === 'ERROR') {
      status.lastError = data.error;
      if (!data.id) {
        status.state = 'error';
      }
      if (activeTask && (!data.id || activeTask.id === data.id)) {
        const done = activeTask;
        activeTask = null;
        done.resolve({ ok: false, error: data.error, errorKey: data.errorKey });
        void pumpQueue();
      }
    }
  };
  worker.onerror = (err) => {
    status.state = 'error';
    status.lastError = err.message || 'OCR worker exited unexpectedly';
    if (activeTask) {
      const done = activeTask;
      activeTask = null;
      done.resolve({
        ok: false,
        error: status.lastError,
        errorKey: err.message ? undefined : 'errWorkerExited',
      });
    }
    worker?.terminate();
    worker = null;
    void pumpQueue();
  };
  return worker;
}

function emptyStaleResult(): OcrResult {
  return {
    text: '',
    candidate: '',
    status: 'empty',
    score: 0,
    elapsedMs: 0,
    sourceWidth: 0,
    sourceHeight: 0,
    resizedWidth: 0,
    inputHeight: 0,
  };
}

function enqueue(msg: OffscreenRecognizeMessage): Promise<RecognizeResponse> {
  return new Promise((resolve) => {
    // 丢弃排队中同一 dedupKey 的过期旧任务，防止 DOM 抖动堆积
    for (let i = queue.length - 1; i >= 0; i--) {
      if (queue[i].msg.dedupKey && queue[i].msg.dedupKey === msg.dedupKey) {
        const [dropped] = queue.splice(i, 1);
        dropped.resolve({ ok: true, result: emptyStaleResult(), stale: true });
      }
    }
    queue.push({ msg, resolve });
    status.queueLength = queue.length + (activeTask ? 1 : 0);
    void pumpQueue();
  });
}

async function pumpQueue(): Promise<void> {
  if (pumping || activeTask || queue.length === 0) return;
  pumping = true;
  try {
    const next = queue.shift()!;
    status.queueLength = queue.length + 1;
    let payload: { buffer: ArrayBuffer; mimeType: string };
    try {
      payload = dataUrlToBuffer(next.msg.dataUrl);
    } catch (err) {
      const errorKey =
        err && typeof err === 'object' && 'errorKey' in err && typeof err.errorKey === 'string'
          ? err.errorKey
          : err instanceof Error
            ? undefined
            : 'errImageParseFailed';
      next.resolve({
        ok: false,
        error: err instanceof Error ? err.message : 'Failed to parse image data',
        errorKey,
      });
      status.queueLength = queue.length;
      if (queue.length > 0) void pumpQueue();
      return;
    }

    try {
      const activeWorker = getOrCreateWorker();
      activeTask = { id: next.msg.requestId, resolve: next.resolve };
      activeWorker.postMessage(
        {
          type: 'RUN',
          id: next.msg.requestId,
          buffer: payload.buffer,
          mimeType: payload.mimeType,
          wasmPaths: next.msg.wasmPaths,
          configUrl: next.msg.configUrl,
          modelUrl: next.msg.modelUrl,
        } satisfies WorkerRequest,
        [payload.buffer]
      );
    } catch (err) {
      activeTask = null;
      const message = err instanceof Error ? err.message : 'OCR worker exited unexpectedly';
      status.state = 'error';
      status.lastError = message;
      status.queueLength = queue.length;
      next.resolve({
        ok: false,
        error: message,
        errorKey: err instanceof Error ? undefined : 'errWorkerExited',
      });
      if (queue.length > 0) void pumpQueue();
    }
  } finally {
    pumping = false;
  }
}

async function disposeWorker(): Promise<void> {
  while (queue.length > 0) {
    const dropped = queue.shift()!;
    dropped.resolve({ ok: false, error: 'Engine released, please try again', errorKey: 'errEngineDisposed' });
  }
  if (activeTask) {
    const done = activeTask;
    activeTask = null;
    done.resolve({ ok: false, error: 'Engine released, please try again', errorKey: 'errEngineDisposed' });
  }
  if (worker) {
    const current = worker;
    worker = null;
    current.postMessage({ type: 'DISPOSE' } satisfies WorkerRequest);
    await new Promise((r) => setTimeout(r, 50));
    current.terminate();
  }
  status.state = 'unloaded';
  status.queueLength = 0;
}

chrome.runtime.onMessage.addListener((raw: OffscreenRequest, _sender, sendResponse) => {
  if (!raw || raw.target !== 'offscreen') return false;

  if (raw.type === 'OFFSCREEN_STATUS') {
    status.queueLength = queue.length + (activeTask ? 1 : 0);
    sendResponse({ ...status });
    return false;
  }

  if (raw.type === 'OFFSCREEN_DISPOSE') {
    void disposeWorker().then(() => sendResponse({ ok: true }));
    return true;
  }

  if (raw.type === 'OFFSCREEN_RECOGNIZE') {
    void enqueue(raw).then((resp) => sendResponse(resp));
    return true;
  }

  return false;
});
