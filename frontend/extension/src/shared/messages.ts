import type { OcrResult } from '@featherocr/common/ocr/types';
import type { SiteCaptchaRule } from './rules.ts';

export type ModelRuntimeState = 'unloaded' | 'loading' | 'ready' | 'error';

export interface EngineStatus {
  state: ModelRuntimeState;
  modelVersion?: string;
  threshold?: number;
  lastElapsedMs?: number;
  lastText?: string;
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
}

export interface ReleaseEngineMessage {
  type: 'RELEASE_ENGINE';
}

export interface SyncScriptsMessage {
  type: 'SYNC_CONTENT_SCRIPTS';
}

export interface SaveRuleMessage {
  type: 'SAVE_SITE_RULE';
  rule: SiteCaptchaRule;
}

export interface UpdateBadgeMessage {
  type: 'UPDATE_BADGE';
  text: string;
  color?: string;
}

export type RuntimeRequest =
  | RecognizeRequestMessage
  | FetchImageMessage
  | GetStatusMessage
  | ReleaseEngineMessage
  | SyncScriptsMessage
  | SaveRuleMessage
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
  type: 'CONTENT_RECOGNIZE' | 'CONTENT_START_PICK' | 'CONTENT_GET_PAGE_INFO';
  force?: boolean;
}

export type RecognizeResponse =
  | { ok: true; result: OcrResult; stale?: boolean }
  | { ok: false; error: string };
