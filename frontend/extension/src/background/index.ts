import { setActiveLocale, t } from '../shared/i18n.ts';
import type {
  EngineStatus,
  OffscreenRequest,
  RecognizeResponse,
  RuntimeRequest,
} from '../shared/messages.ts';
import { loadSettings, STORAGE_KEY } from '../shared/settings.ts';

const OFFSCREEN_PATH = 'offscreen.html';
const IDLE_ALARM_NAME = 'featherocr-idle-release';
const IDLE_RELEASE_MINUTES = 5;
const ALLOWED_MIME = new Set(['image/png', 'image/jpeg', 'image/webp']);
const MAX_FETCH_BYTES = 2 * 1024 * 1024;

interface TabLastResult {
  origin: string;
  elapsedMs: number;
  text: string;
  dedupKeys: Set<string>;
}

let creatingOffscreen: Promise<void> | null = null;
let lastStatus: EngineStatus = { state: 'unloaded', queueLength: 0 };
const lastResultByTab = new Map<number, TabLastResult>();

void loadSettings()
  .then((loaded) => setActiveLocale(loaded.locale))
  .catch(() => {});

chrome.storage.onChanged.addListener((changes, areaName) => {
  if (areaName !== 'local' || !changes[STORAGE_KEY]) return;
  void loadSettings()
    .then((loaded) => setActiveLocale(loaded.locale))
    .catch(() => {});
});

async function hasOffscreenDocument(): Promise<boolean> {
  if (typeof chrome.runtime.getContexts === 'function') {
    const contexts = await chrome.runtime.getContexts({
      contextTypes: [chrome.runtime.ContextType.OFFSCREEN_DOCUMENT],
      documentUrls: [chrome.runtime.getURL(OFFSCREEN_PATH)],
    });
    return contexts.length > 0;
  }
  return false;
}

async function ensureOffscreenDocument(): Promise<void> {
  if (await hasOffscreenDocument()) return;
  if (!creatingOffscreen) {
    creatingOffscreen = chrome.offscreen
      .createDocument({
        url: OFFSCREEN_PATH,
        reasons: [chrome.offscreen.Reason.WORKERS],
        justification: 'Host the offline FeatherOCR WebAssembly worker for local captcha recognition.',
      })
      .finally(() => {
        creatingOffscreen = null;
      });
  }
  await creatingOffscreen;
}

async function closeOffscreenDocument(): Promise<void> {
  await chrome.alarms.clear(IDLE_ALARM_NAME);
  if (await hasOffscreenDocument()) {
    try {
      await chrome.runtime.sendMessage({
        target: 'offscreen',
        type: 'OFFSCREEN_DISPOSE',
      } satisfies OffscreenRequest);
    } catch {
      // Ignore if already shutting down.
    }
    try {
      await chrome.offscreen.closeDocument();
    } catch {
      // Ignore if already closed.
    }
  }
  lastStatus = {
    state: 'unloaded',
    modelVersion: lastStatus.modelVersion,
    threshold: lastStatus.threshold,
    queueLength: 0,
  };
}

async function scheduleIdleRelease(): Promise<void> {
  await chrome.alarms.clear(IDLE_ALARM_NAME);
  await chrome.alarms.create(IDLE_ALARM_NAME, {
    delayInMinutes: IDLE_RELEASE_MINUTES,
  });
}

async function fetchImageAsDataUrl(url: string): Promise<string> {
  if (url.startsWith('data:')) return url;
  const parsed = new URL(url);
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new Error(t('errUnsupportedProtocol'));
  }
  const response = await fetch(url, { credentials: 'include' });
  if (!response.ok) {
    throw new Error(t('errFetchImage', String(response.status)));
  }
  const blob = await response.blob();
  if (blob.size > MAX_FETCH_BYTES) {
    throw new Error(t('errImageTooLarge'));
  }
  const mime = (blob.type || 'image/png').split(';')[0].toLowerCase();
  if (!ALLOWED_MIME.has(mime)) {
    throw new Error(t('errUnsupportedFormat', mime));
  }
  const bytes = new Uint8Array(await blob.arrayBuffer());
  let binary = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return `data:${mime};base64,${btoa(binary)}`;
}

async function handleRecognize(
  req: Extract<RuntimeRequest, { type: 'OCR_RECOGNIZE' }>,
  senderTabId?: number,
  senderOrigin?: string
): Promise<RecognizeResponse> {
  try {
    const dataUrl =
      req.payload.kind === 'dataUrl'
        ? req.payload.dataUrl
        : await fetchImageAsDataUrl(req.payload.url);

    await ensureOffscreenDocument();
    const resp = (await chrome.runtime.sendMessage({
      target: 'offscreen',
      type: 'OFFSCREEN_RECOGNIZE',
      requestId: req.requestId,
      dedupKey: req.dedupKey,
      dataUrl,
      wasmPaths: chrome.runtime.getURL('ort/'),
      configUrl: chrome.runtime.getURL('model/config.json'),
      modelUrl: chrome.runtime.getURL('model/featherocr.onnx'),
    } satisfies OffscreenRequest)) as RecognizeResponse;

    if (resp.ok && !resp.stale) {
      lastStatus = {
        ...lastStatus,
        state: 'ready',
        lastError: undefined,
      };
      if (senderTabId !== undefined && senderOrigin) {
        const existing = lastResultByTab.get(senderTabId);
        const dedupKeys =
          existing && existing.origin === senderOrigin ? existing.dedupKeys : new Set<string>();
        if (resp.result.text) {
          dedupKeys.add(req.dedupKey);
        }
        lastResultByTab.set(senderTabId, {
          origin: senderOrigin,
          elapsedMs: resp.result.elapsedMs,
          text: resp.result.text || resp.result.candidate || '',
          dedupKeys,
        });
      }
    } else if (!resp.ok) {
      const localized = resp.errorKey ? t(resp.errorKey) : resp.error;
      lastStatus = { ...lastStatus, lastError: localized };
      await scheduleIdleRelease();
      return { ok: false, error: localized, errorKey: resp.errorKey };
    }

    await scheduleIdleRelease();
    return resp;
  } catch (err) {
    const message = err instanceof Error ? err.message : t('errRequestFailed');
    lastStatus = { ...lastStatus, state: 'error', lastError: message };
    return { ok: false, error: message };
  }
}

async function getEngineStatus(tabId?: number, origin?: string): Promise<EngineStatus> {
  let base: EngineStatus = {
    state: 'unloaded',
    modelVersion: lastStatus.modelVersion,
    threshold: lastStatus.threshold,
    lastError: lastStatus.lastError,
    queueLength: 0,
  };
  if (await hasOffscreenDocument()) {
    try {
      const live = (await chrome.runtime.sendMessage({
        target: 'offscreen',
        type: 'OFFSCREEN_STATUS',
      } satisfies OffscreenRequest)) as EngineStatus;
      if (live) {
        lastStatus = live;
        base = {
          state: live.state,
          modelVersion: live.modelVersion,
          threshold: live.threshold,
          lastError: live.lastError,
          queueLength: live.queueLength,
        };
      }
    } catch {
      // Fall back to cached status snapshot.
    }
  }
  const tabResult = tabId !== undefined ? lastResultByTab.get(tabId) : undefined;
  if (tabResult && origin && tabResult.origin === origin) {
    base.lastElapsedMs = tabResult.elapsedMs;
    base.lastText = tabResult.text;
    base.filledCount = tabResult.dedupKeys.size;
  }
  return base;
}

const badgeClearTimers = new Map<number, ReturnType<typeof setTimeout>>();

function setTemporaryBadge(
  tabId: number | undefined,
  text: string,
  color?: string,
  clearAfterMs?: number
): void {
  const key = tabId ?? -1;
  const prev = badgeClearTimers.get(key);
  if (prev !== undefined) {
    clearTimeout(prev);
    badgeClearTimers.delete(key);
  }
  void chrome.action.setBadgeText({ text, tabId });
  if (color) {
    void chrome.action.setBadgeBackgroundColor({ color, tabId });
  }
  if (typeof chrome.action.setBadgeTextColor === 'function' && text) {
    void chrome.action.setBadgeTextColor({ color: '#ffffff', tabId });
  }
  if (text && clearAfterMs && clearAfterMs > 0) {
    const timer = setTimeout(() => {
      badgeClearTimers.delete(key);
      void chrome.action.setBadgeText({ text: '', tabId });
    }, clearAfterMs);
    badgeClearTimers.set(key, timer);
  }
}

chrome.alarms.onAlarm.addListener((alarm) => {
  if (alarm.name === IDLE_ALARM_NAME) {
    void closeOffscreenDocument();
  }
});

chrome.tabs.onRemoved.addListener((tabId) => {
  lastResultByTab.delete(tabId);
  const timer = badgeClearTimers.get(tabId);
  if (timer !== undefined) {
    clearTimeout(timer);
    badgeClearTimers.delete(tabId);
  }
});

chrome.tabs.onUpdated.addListener((tabId, changeInfo) => {
  if (!changeInfo.url) return;
  try {
    const nextOrigin = new URL(changeInfo.url).origin;
    const prev = lastResultByTab.get(tabId);
    if (prev && prev.origin !== nextOrigin) {
      lastResultByTab.delete(tabId);
      setTemporaryBadge(tabId, '');
    }
  } catch {
    lastResultByTab.delete(tabId);
    setTemporaryBadge(tabId, '');
  }
});

chrome.runtime.onMessage.addListener((raw: RuntimeRequest, sender, sendResponse) => {
  if (!raw || typeof raw !== 'object' || !('type' in raw)) return false;

  switch (raw.type) {
    case 'OCR_RECOGNIZE': {
      let senderOrigin: string | undefined;
      try {
        const rawUrl = sender.tab?.url || sender.url;
        if (rawUrl) senderOrigin = new URL(rawUrl).origin;
      } catch {
        senderOrigin = undefined;
      }
      void handleRecognize(raw, sender.tab?.id, senderOrigin).then(sendResponse);
      return true;
    }

    case 'FETCH_IMAGE_DATA_URL':
      void fetchImageAsDataUrl(raw.url)
        .then((dataUrl) => sendResponse({ ok: true, dataUrl }))
        .catch((err) =>
          sendResponse({
            ok: false,
            error: err instanceof Error ? err.message : t('errFetchFailed'),
          })
        );
      return true;

    case 'GET_ENGINE_STATUS':
      void getEngineStatus(raw.tabId, raw.origin).then(sendResponse);
      return true;

    case 'RELEASE_ENGINE':
      void closeOffscreenDocument().then(() => sendResponse({ ok: true }));
      return true;

    case 'UPDATE_BADGE': {
      const tabId = sender.tab?.id;
      setTemporaryBadge(tabId, raw.text, raw.color, raw.clearAfterMs);
      sendResponse({ ok: true });
      return false;
    }

    default:
      return false;
  }
});
