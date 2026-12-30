import type { OcrResult } from '@featherocr/common/ocr/types';

export type ModelRuntimeState = 'unloaded' | 'loading' | 'ready' | 'error';

export interface EngineStatus {
  state: ModelRuntimeState;
  modelVersion?: string;
  threshold?: number;
  lastElapsedMs?: number;
  lastText?: string;
  filledCount?: number;
  lastError?: string;
  queueLength: number;
}

export type ImagePayload =
  | { kind: 'dataUrl'; dataUrl: string }
  | { kind: 'url'; url: string };

export interface RecognizeRequestMessage {
  type: 'OCR_RECOGNIZE';
  requestId: string;
  dedupKey: string;
  payload: ImagePayload;
}

export interface FetchImageMessage {
  type: 'FETCH_IMAGE_DATA_URL';
  url: string;
}

export interface GetStatusMessage {
  type: 'GET_ENGINE_STATUS';
  tabId?: number;
  origin?: string;
}

export interface ReleaseEngineMessage {
  type: 'RELEASE_ENGINE';
}

export interface UpdateBadgeMessage {
  type: 'UPDATE_BADGE';
  text: string;
  color?: string;
  clearAfterMs?: number;
}

export type RuntimeRequest =
  | RecognizeRequestMessage
  | FetchImageMessage
  | GetStatusMessage
  | ReleaseEngineMessage
  | UpdateBadgeMessage;

export interface OffscreenRecognizeMessage {
  target: 'offscreen';
  type: 'OFFSCREEN_RECOGNIZE';
  requestId: string;
  dedupKey: string;
  dataUrl: string;
  wasmPaths: string;
  configUrl: string;
  modelUrl: string;
}

export interface OffscreenStatusMessage {
  target: 'offscreen';
  type: 'OFFSCREEN_STATUS';
}

export interface OffscreenDisposeMessage {
  target: 'offscreen';
  type: 'OFFSCREEN_DISPOSE';
}

export type OffscreenRequest =
  | OffscreenRecognizeMessage
  | OffscreenStatusMessage
  | OffscreenDisposeMessage;

export interface ContentCommandMessage {
  type: 'CONTENT_RECOGNIZE';
  force?: boolean;
}

export type RecognizeResponse =
  | { ok: true; result: OcrResult; stale?: boolean }
  | { ok: false; error: string; errorKey?: string };
