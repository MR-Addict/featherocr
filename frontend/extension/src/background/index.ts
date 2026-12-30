import type {
  ContentCommandMessage,
  EngineStatus,
  OffscreenRequest,
  RecognizeResponse,
  RuntimeRequest,
} from '../shared/messages.ts';
import { normalizeOrigin, originMatchPattern } from '../shared/rules.ts';
import { loadSettings, STORAGE_KEY, updateSettings } from '../shared/settings.ts';

const OFFSCREEN_PATH = 'offscreen.html';
const IDLE_ALARM_NAME = 'featherocr-idle-release';
const DYNAMIC_SCRIPT_ID = 'featherocr-whitelist-content';
const MENU_RECOGNIZE = 'featherocr-recognize';
const MENU_PICK = 'featherocr-pick';
const ALLOWED_MIME = new Set(['image/png', 'image/jpeg', 'image/webp']);

let creatingOffscreen: Promise<void> | null = null;
let lastStatus: EngineStatus = { state: 'unloaded', queueLength: 0 };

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
    lastElapsedMs: lastStatus.lastElapsedMs,
    lastText: lastStatus.lastText,
    queueLength: 0,
  };
}

async function scheduleIdleRelease(): Promise<void> {
  const settings = await loadSettings();
  await chrome.alarms.clear(IDLE_ALARM_NAME);
  if (settings.idleReleaseMinutes > 0) {
    await chrome.alarms.create(IDLE_ALARM_NAME, {
      delayInMinutes: settings.idleReleaseMinutes,
    });
  }
}

async function fetchImageAsDataUrl(url: string): Promise<string> {
  if (url.startsWith('data:')) return url;
  const parsed = new URL(url);
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new Error('不支持的图片协议。');
  }
  const response = await fetch(url, { credentials: 'include' });
  if (!response.ok) {
    throw new Error(`拉取验证码图片失败 (HTTP ${response.status})`);
  }
  const blob = await response.blob();
  const mime = (blob.type || 'image/png').split(';')[0].toLowerCase();
  if (!ALLOWED_MIME.has(mime)) {
    throw new Error(`不支持的图片格式: ${mime}`);
  }
  const bytes = new Uint8Array(await blob.arrayBuffer());
  let binary = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return `data:${mime};base64,${btoa(binary)}`;
}

async function syncContentScripts(): Promise<void> {
  const settings = await loadSettings();
  const permittedMatches: string[] = [];
  for (const origin of settings.enabledOrigins) {
    const pattern = originMatchPattern(origin);
    const granted = await chrome.permissions.contains({ origins: [pattern] });
    if (granted) permittedMatches.push(pattern);
  }

  try {
    await chrome.scripting.unregisterContentScripts({ ids: [DYNAMIC_SCRIPT_ID] });
  } catch {
    // Ignore when not registered yet.
  }

  if (permittedMatches.length > 0) {
    await chrome.scripting.registerContentScripts([
      {
        id: DYNAMIC_SCRIPT_ID,
        matches: permittedMatches,
        js: ['content.js'],
        runAt: 'document_idle',
        allFrames: false,
      },
    ]);
  }
}

async function ensureContentScriptInjected(tabId: number): Promise<void> {
  try {
    await chrome.tabs.sendMessage(tabId, {
      type: 'CONTENT_GET_PAGE_INFO',
    } satisfies ContentCommandMessage);
    return;
  } catch {
    // Content script not injected yet; inject on demand via activeTab/scripting.
  }
  await chrome.scripting.executeScript({
    target: { tabId },
    files: ['content.js'],
  });
}

async function sendTabCommand(
  tabId: number,
  command: ContentCommandMessage
): Promise<void> {
  await ensureContentScriptInjected(tabId);
  await chrome.tabs.sendMessage(tabId, command);
}

function setupContextMenus(): void {
  chrome.contextMenus.removeAll(() => {
    chrome.contextMenus.create({
      id: MENU_RECOGNIZE,
      title: '识别并填写验证码',
      contexts: ['page', 'image', 'editable'],
    });
    chrome.contextMenus.create({
      id: MENU_PICK,
      title: '手动点选绑定验证码',
      contexts: ['page', 'image', 'editable'],
    });
  });
}

async function handleRecognize(
  req: Extract<RuntimeRequest, { type: 'OCR_RECOGNIZE' }>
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
        lastElapsedMs: resp.result.elapsedMs,
        lastText: resp.result.text || resp.result.candidate || '',
        lastError: undefined,
      };
    } else if (!resp.ok) {
      lastStatus = { ...lastStatus, lastError: resp.error };
    }

    await scheduleIdleRelease();
    return resp;
  } catch (err) {
    const message = err instanceof Error ? err.message : '识别请求失败';
    lastStatus = { ...lastStatus, state: 'error', lastError: message };
    return { ok: false, error: message };
  }
}

async function getEngineStatus(): Promise<EngineStatus> {
  if (await hasOffscreenDocument()) {
    try {
      const live = (await chrome.runtime.sendMessage({
        target: 'offscreen',
        type: 'OFFSCREEN_STATUS',
      } satisfies OffscreenRequest)) as EngineStatus;
      if (live) {
        lastStatus = live;
        return live;
      }
    } catch {
      // Fall back to cached status snapshot.
    }
  }
  return { ...lastStatus, state: 'unloaded', queueLength: 0 };
}

chrome.runtime.onInstalled.addListener(() => {
  setupContextMenus();
  void syncContentScripts();
});

chrome.runtime.onStartup.addListener(() => {
  void syncContentScripts();
});

chrome.alarms.onAlarm.addListener((alarm) => {
  if (alarm.name === IDLE_ALARM_NAME) {
    void closeOffscreenDocument();
  }
});

chrome.contextMenus.onClicked.addListener((info, tab) => {
  if (!tab?.id) return;
  if (info.menuItemId === MENU_RECOGNIZE) {
    void sendTabCommand(tab.id, { type: 'CONTENT_RECOGNIZE', force: true });
  } else if (info.menuItemId === MENU_PICK) {
    void sendTabCommand(tab.id, { type: 'CONTENT_START_PICK' });
  }
});

chrome.commands.onCommand.addListener((command) => {
  void (async () => {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    if (!tab?.id) return;
    if (command === 'recognize-page') {
      await sendTabCommand(tab.id, { type: 'CONTENT_RECOGNIZE', force: true });
    } else if (command === 'pick-captcha') {
      await sendTabCommand(tab.id, { type: 'CONTENT_START_PICK' });
    }
  })();
});

chrome.storage.onChanged.addListener((changes, areaName) => {
  if (areaName === 'local' && changes[STORAGE_KEY]) {
    void syncContentScripts();
  }
});

chrome.permissions.onAdded.addListener(() => {
  void syncContentScripts();
});

chrome.permissions.onRemoved.addListener(() => {
  void syncContentScripts();
});

chrome.runtime.onMessage.addListener((raw: RuntimeRequest, sender, sendResponse) => {
  if (!raw || typeof raw !== 'object' || !('type' in raw)) return false;

  switch (raw.type) {
    case 'OCR_RECOGNIZE':
      void handleRecognize(raw).then(sendResponse);
      return true;

    case 'FETCH_IMAGE_DATA_URL':
      void fetchImageAsDataUrl(raw.url)
        .then((dataUrl) => sendResponse({ ok: true, dataUrl }))
        .catch((err) =>
          sendResponse({
            ok: false,
            error: err instanceof Error ? err.message : '图片拉取失败',
          })
        );
      return true;

    case 'GET_ENGINE_STATUS':
      void getEngineStatus().then(sendResponse);
      return true;

    case 'RELEASE_ENGINE':
      void closeOffscreenDocument().then(() => sendResponse({ ok: true }));
      return true;

    case 'SYNC_CONTENT_SCRIPTS':
      void syncContentScripts().then(() => sendResponse({ ok: true }));
      return true;

    case 'SAVE_SITE_RULE':
      void (async () => {
        const settings = await loadSettings();
        const nextRules = settings.rules.filter((r) => r.id !== raw.rule.id);
        nextRules.unshift(raw.rule);
        const origins = new Set(settings.enabledOrigins);
        const normalizedOrigin = normalizeOrigin(raw.rule.origin);
        if (normalizedOrigin) origins.add(normalizedOrigin);
        await updateSettings({
          rules: nextRules,
          enabledOrigins: Array.from(origins),
        });
        sendResponse({ ok: true });
      })();
      return true;

    case 'UPDATE_BADGE': {
      const tabId = sender.tab?.id;
      void (async () => {
        await chrome.action.setBadgeText({ text: raw.text, tabId });
        if (raw.color) {
          await chrome.action.setBadgeBackgroundColor({ color: raw.color, tabId });
        }
        sendResponse({ ok: true });
      })();
      return true;
    }

    default:
      return false;
  }
});
