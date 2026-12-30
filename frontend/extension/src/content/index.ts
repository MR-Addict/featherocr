import { setActiveLocale, t } from '../shared/i18n.ts';
import type {
  ContentCommandMessage,
  RecognizeResponse,
  RuntimeRequest,
} from '../shared/messages.ts';
import {
  DEFAULT_SETTINGS,
  isOriginIgnored,
  loadSettings,
  STORAGE_KEY,
  type ExtensionSettings,
} from '../shared/settings.ts';
import {
  findBestCaptchaPairs,
  findPendingCaptchaImages,
  invalidateRootCache,
} from './detector.ts';
import {
  extractCaptchaImage,
  getLastFingerprint,
  markRecognizedFingerprint,
} from './extractor.ts';
import { fillControlledInput, installCompositionGuard, trackUserEdits } from './filler.ts';
import { createDebouncedObserver } from './observer.ts';

declare global {
  interface Window {
    __featherOcrContentLoaded?: boolean;
  }
}

if (!window.__featherOcrContentLoaded) {
  window.__featherOcrContentLoaded = true;
  void bootstrap();
}

const REFRESH_TRIGGER_RE = /看不清|换一张|换一个|刷新|切换|重绘|refresh|reload|redraw|another/i;
const BADGE_CLEAR_MS = 3000;

let settings: ExtensionSettings = DEFAULT_SETTINGS;
let stopObserver: (() => void) | null = null;
let nextDedupId = 1;

const elementDedupKeys = new WeakMap<Element, string>();
const latestSeqMap = new WeakMap<Element, number>();
const pendingFingerprintMap = new WeakMap<Element, string>();
const refreshTimersMap = new WeakMap<Element, number[]>();
const boundRefreshTargets = new WeakSet<Element>();
const boundLoadImages = new WeakSet<HTMLImageElement>();
const boundRefreshButtons = new WeakSet<Element>();
const scannedContainers = new WeakSet<Element>();

function getDedupKey(el: Element): string {
  let key = elementDedupKeys.get(el);
  if (!key) {
    key = `el-${nextDedupId++}`;
    elementDedupKeys.set(el, key);
  }
  return key;
}

function isContextValid(): boolean {
  try {
    return typeof chrome !== 'undefined' && Boolean(chrome.runtime?.id);
  } catch {
    return false;
  }
}

function teardownStaleScript(): void {
  if (stopObserver) {
    stopObserver();
    stopObserver = null;
  }
}

async function sendRecognize(
  payload: Extract<RuntimeRequest, { type: 'OCR_RECOGNIZE' }>['payload'],
  dedupKey: string
): Promise<RecognizeResponse> {
  if (!isContextValid()) {
    teardownStaleScript();
    return { ok: false, error: t('errContextInvalidated') };
  }
  try {
    return (await chrome.runtime.sendMessage({
      type: 'OCR_RECOGNIZE',
      requestId: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
      dedupKey,
      payload,
    } satisfies RuntimeRequest)) as RecognizeResponse;
  } catch {
    teardownStaleScript();
    return { ok: false, error: t('errContextInvalidated') };
  }
}

function updateBadge(text: string, color?: string, clearAfterMs?: number): void {
  if (!isContextValid()) {
    teardownStaleScript();
    return;
  }
  try {
    void chrome.runtime
      .sendMessage({
        type: 'UPDATE_BADGE',
        text,
        color,
        clearAfterMs,
      } satisfies RuntimeRequest)
      .catch(() => {
        teardownStaleScript();
      });
  } catch {
    teardownStaleScript();
  }
}

function flashRecognizedBadge(): void {
  updateBadge('✓', '#059669', BADGE_CLEAR_MS);
}

function flashUncertainBadge(): void {
  updateBadge('?', '#d97706', BADGE_CLEAR_MS);
}

function scheduleRefreshScan(imageEl: HTMLElement, inputEl: HTMLInputElement): void {
  const prevTimers = refreshTimersMap.get(imageEl);
  if (prevTimers) {
    for (const id of prevTimers) window.clearTimeout(id);
  }
  const run = () => {
    if (isContextValid() && !isOriginIgnored(settings, location.href)) {
      void processTarget(imageEl, inputEl, false);
    }
  };
  // Canvas 重绘几乎瞬时完成；图片网络刷新稍慢，取消旧定时器后安排双时机覆盖
  const t1 = window.setTimeout(run, imageEl instanceof HTMLCanvasElement ? 80 : 220);
  const t2 = window.setTimeout(run, imageEl instanceof HTMLCanvasElement ? 260 : 600);
  refreshTimersMap.set(imageEl, [t1, t2]);
}

function attachRefreshListeners(imgEl: HTMLElement, inputEl: HTMLInputElement): void {
  if (!boundRefreshTargets.has(imgEl)) {
    boundRefreshTargets.add(imgEl);
    imgEl.addEventListener('click', () => {
      scheduleRefreshScan(imgEl, inputEl);
    });
  }

  if (imgEl instanceof HTMLImageElement && !boundLoadImages.has(imgEl)) {
    boundLoadImages.add(imgEl);
    imgEl.addEventListener('load', () => {
      if (!isContextValid()) {
        teardownStaleScript();
        return;
      }
      if (!isOriginIgnored(settings, location.href)) {
        void processTarget(imgEl, inputEl, false);
      }
    });
  }

  // 同时监听同容器内的“换一张/切换/重绘”按钮，每个容器只扫描一次
  const container = imgEl.closest('form, section, .card') ?? imgEl.parentElement?.parentElement;
  if (container && !scannedContainers.has(container)) {
    scannedContainers.add(container);
    const triggers = container.querySelectorAll('button, a, [role="button"]');
    for (let i = 0; i < triggers.length; i++) {
      const btn = triggers[i];
      if (boundRefreshButtons.has(btn)) continue;
      const label = `${btn.textContent ?? ''} ${btn.getAttribute('title') ?? ''} ${btn.getAttribute('aria-label') ?? ''}`;
      if (!REFRESH_TRIGGER_RE.test(label)) continue;
      boundRefreshButtons.add(btn);
      btn.addEventListener('click', () => {
        scheduleRefreshScan(imgEl, inputEl);
      });
    }
  }
}

async function processTarget(
  imageEl: HTMLElement,
  inputEl: HTMLInputElement,
  force = false
): Promise<{ ok: boolean; text?: string; error?: string }> {
  const prevFingerprint = getLastFingerprint(imageEl);
  let skipSet: Set<string> | undefined;
  if (!force) {
    skipSet = new Set<string>();
    if (prevFingerprint) skipSet.add(prevFingerprint);
    const pendingFp = pendingFingerprintMap.get(imageEl);
    if (pendingFp) skipSet.add(pendingFp);
  }

  const res = await extractCaptchaImage(imageEl, skipSet);
  if (!res) return { ok: false, error: t('errReadImage') };
  if (res.skipped || !res.extracted) return { ok: true };
  const extracted = res.extracted;

  const isRefresh = prevFingerprint !== undefined && prevFingerprint !== extracted.fingerprint;
  const seq = (latestSeqMap.get(imageEl) ?? 0) + 1;
  latestSeqMap.set(imageEl, seq);
  pendingFingerprintMap.set(imageEl, extracted.fingerprint);

  const resp = await sendRecognize(extracted.payload, getDedupKey(imageEl));

  if (pendingFingerprintMap.get(imageEl) === extracted.fingerprint) {
    pendingFingerprintMap.delete(imageEl);
  }
  // 期间已触发更新的验证码刷新，丢弃过期的旧响应
  if (latestSeqMap.get(imageEl) !== seq) {
    return { ok: true };
  }
  if (!resp.ok) {
    return { ok: false, error: resp.error };
  }
  if (resp.stale) {
    return { ok: true };
  }

  markRecognizedFingerprint(imageEl, extracted.fingerprint);

  const text = resp.result.text || '';
  if (!text) {
    // 验证码已刷新但新图被拒识时，清空已失效的旧值，避免误提交过期验证码
    if (isRefresh || force) {
      fillControlledInput(inputEl, '', {
        forceOverwrite: true,
        manageFocus: false,
        dispatchBlur: false,
      });
    }
    flashUncertainBadge();
    attachRefreshListeners(imageEl, inputEl);
    return { ok: false, error: t('errNoText') };
  }

  trackUserEdits(inputEl);
  const fillResult = fillControlledInput(inputEl, text, {
    forceOverwrite: force || isRefresh,
    manageFocus: force,
    dispatchBlur: force,
  });

  if (fillResult.ok) {
    flashRecognizedBadge();
  } else if (force) {
    const reasonText: Record<typeof fillResult.reason, string> = {
      dirty: t('errDirty'),
      non_empty: t('errNonEmpty'),
      composing: t('errComposing'),
      max_length: t('errMaxLength'),
      readonly: t('errReadonly'),
    };
    attachRefreshListeners(imageEl, inputEl);
    return { ok: false, error: reasonText[fillResult.reason] };
  }

  attachRefreshListeners(imageEl, inputEl);
  return { ok: true, text };
}

async function scanAndRecognize(
  force = false
): Promise<{ ok: boolean; text?: string; count?: number; error?: string }> {
  if (!isContextValid()) {
    teardownStaleScript();
    return { ok: false, error: t('errContextInvalidated') };
  }
  if (!force && isOriginIgnored(settings, location.href)) {
    return { ok: false, error: t('statusIgnored') };
  }

  const pendingImgs = findPendingCaptchaImages(document);
  for (let i = 0; i < pendingImgs.length; i++) {
    const img = pendingImgs[i];
    if (boundLoadImages.has(img)) continue;
    boundLoadImages.add(img);
    img.addEventListener(
      'load',
      () => {
        if (isContextValid() && !isOriginIgnored(settings, location.href)) {
          void scanAndRecognize(false);
        }
      },
      { once: true }
    );
  }

  const pairs = findBestCaptchaPairs(document);
  if (pairs.length === 0) {
    return { ok: false, error: t('errNoCaptcha') };
  }

  const targets = force ? pairs : pairs.filter((pair) => pair.tier === 'high');
  if (targets.length === 0) {
    return { ok: false };
  }

  // 先挂载监听，确保即使图片刚切换或刷新按钮被点击也能立即重识
  for (const pair of targets) {
    attachRefreshListeners(pair.imageEl, pair.inputEl);
  }

  let filledCount = 0;
  let lastText: string | undefined;
  let lastError: string | undefined;

  for (const pair of targets) {
    const res = await processTarget(pair.imageEl, pair.inputEl, force);
    if (res.ok && res.text) {
      filledCount++;
      lastText = res.text;
    } else if (!res.ok && res.error) {
      lastError = res.error;
    }
  }

  if (filledCount > 0) {
    return filledCount === 1
      ? { ok: true, text: lastText, count: 1 }
      : { ok: true, count: filledCount };
  }
  return lastError ? { ok: false, error: lastError } : { ok: true };
}

function syncObserverState(): void {
  const ignored = isOriginIgnored(settings, location.href);
  if (ignored) {
    if (stopObserver) {
      stopObserver();
      stopObserver = null;
    }
    updateBadge('');
    return;
  }
  if (!stopObserver) {
    stopObserver = createDebouncedObserver((hasAddedNodes) => {
      if (!isContextValid()) {
        teardownStaleScript();
        return;
      }
      if (hasAddedNodes) invalidateRootCache();
      void scanAndRecognize(false);
    }, 300);
  }
}

async function bootstrap(): Promise<void> {
  if (!isContextValid()) return;
  // 跳过过小的隐藏 iframe（如统计/广告像素框架）
  if (window !== window.top && (window.innerWidth < 120 || window.innerHeight < 60)) {
    return;
  }
  installCompositionGuard();
  try {
    settings = await loadSettings();
  } catch {
    teardownStaleScript();
    return;
  }
  if (!isContextValid()) return;
  setActiveLocale(settings.locale);
  syncObserverState();

  if (!isOriginIgnored(settings, location.href)) {
    void scanAndRecognize(false);
  }

  try {
    chrome.runtime.onMessage.addListener((raw: ContentCommandMessage, _sender, sendResponse) => {
      if (!isContextValid()) {
        teardownStaleScript();
        return false;
      }
      if (!raw || typeof raw !== 'object' || !('type' in raw)) return false;
      if (raw.type === 'CONTENT_RECOGNIZE') {
        void scanAndRecognize(Boolean(raw.force))
          .then((res) => {
            if (isContextValid()) {
              try {
                sendResponse(res);
              } catch {
                teardownStaleScript();
              }
            }
          })
          .catch(() => {
            teardownStaleScript();
          });
        return true;
      }
      return false;
    });

    chrome.storage.onChanged.addListener((changes, areaName) => {
      if (areaName !== 'local' || !changes[STORAGE_KEY]) return;
      if (!isContextValid()) {
        teardownStaleScript();
        return;
      }
      void loadSettings()
        .then((next) => {
          if (!isContextValid()) {
            teardownStaleScript();
            return;
          }
          const wasIgnored = isOriginIgnored(settings, location.href);
          settings = next;
          setActiveLocale(settings.locale);
          syncObserverState();
          if (wasIgnored && !isOriginIgnored(settings, location.href)) {
            void scanAndRecognize(false);
          }
        })
        .catch(() => {
          teardownStaleScript();
        });
    });
  } catch {
    teardownStaleScript();
  }
}
