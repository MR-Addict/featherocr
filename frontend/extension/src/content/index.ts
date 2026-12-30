import type {
  ContentCommandMessage,
  RecognizeResponse,
  RuntimeRequest,
} from '../shared/messages.ts';
import { findMatchingRules, type SiteCaptchaRule } from '../shared/rules.ts';
import {
  DEFAULT_SETTINGS,
  loadSettings,
  STORAGE_KEY,
  type ExtensionSettings,
} from '../shared/settings.ts';
import { findBestCaptchaPairs } from './detector.ts';
import {
  extractCaptchaImage,
  isDuplicateFingerprint,
  markRecognizedFingerprint,
} from './extractor.ts';
import { fillControlledInput, installCompositionGuard, trackUserEdits } from './filler.ts';
import { createDebouncedObserver } from './observer.ts';
import { CaptchaPicker, queryByElementSelector } from './picker.ts';
import { showToast } from './toast.ts';

declare global {
  interface Window {
    __featherOcrContentLoaded?: boolean;
  }
}

if (!window.__featherOcrContentLoaded) {
  window.__featherOcrContentLoaded = true;
  void bootstrap();
}

let settings: ExtensionSettings = DEFAULT_SETTINGS;
const boundRefreshTargets = new WeakSet<Element>();
const boundFocusInputs = new WeakSet<HTMLInputElement>();

async function sendRecognize(
  payload: Extract<RuntimeRequest, { type: 'OCR_RECOGNIZE' }>['payload'],
  dedupKey: string
): Promise<RecognizeResponse> {
  return (await chrome.runtime.sendMessage({
    type: 'OCR_RECOGNIZE',
    requestId: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
    dedupKey,
    payload,
  } satisfies RuntimeRequest)) as RecognizeResponse;
}

function updateBadge(text: string, color?: string): void {
  void chrome.runtime.sendMessage({
    type: 'UPDATE_BADGE',
    text,
    color,
  } satisfies RuntimeRequest);
}

function applyResultPolicy(
  rawText: string,
  expectedLength: [number, number] | null
): { text: string; lengthMismatch: boolean } {
  if (!rawText) return { text: '', lengthMismatch: false };
  const text = settings.caseSensitive ? rawText : rawText.toLowerCase();
  if (expectedLength && (text.length < expectedLength[0] || text.length > expectedLength[1])) {
    return { text, lengthMismatch: true };
  }
  return { text, lengthMismatch: false };
}

function attachRefreshListener(imgEl: HTMLElement, onRefresh: () => void): void {
  if (boundRefreshTargets.has(imgEl)) return;
  boundRefreshTargets.add(imgEl);
  imgEl.addEventListener('click', () => {
    window.setTimeout(() => onRefresh(), 420);
  });
}

async function processTarget(
  imageEl: HTMLElement,
  inputEl: HTMLInputElement | null,
  options: {
    force?: boolean;
    rule?: SiteCaptchaRule;
    manageFocus?: boolean;
  } = {}
): Promise<string | null> {
  const extracted = await extractCaptchaImage(imageEl);
  if (!extracted) return null;

  if (!options.force && isDuplicateFingerprint(imageEl, extracted.fingerprint)) {
    return null;
  }
  markRecognizedFingerprint(imageEl, extracted.fingerprint);

  const resp = await sendRecognize(extracted.payload, options.rule?.id || 'heuristic');
  if (!resp.ok) {
    if (settings.showToast && options.force) {
      showToast(resp.error, { kind: 'err' });
    }
    return null;
  }
  if (resp.stale) return null;

  const expectedLength = options.rule?.overrides?.expectedLength ?? settings.expectedLength;
  const candidate = resp.result.text || '';
  if (!candidate) {
    if (settings.showToast && options.force) {
      showToast('未达到置信度阈值，未自动填写', {
        kind: 'warn',
        actionLabel: '重识',
        onAction: () => void processTarget(imageEl, inputEl, { ...options, force: true }),
      });
    }
    return null;
  }

  const { text, lengthMismatch } = applyResultPolicy(candidate, expectedLength);
  if (lengthMismatch && expectedLength) {
    if (settings.showToast) {
      showToast(
        `识别长度(${text.length})不在预期 ${expectedLength[0]}-${expectedLength[1]} 内，已跳过`,
        {
          kind: 'warn',
          code: text,
          actionLabel: '重识',
          onAction: () => void processTarget(imageEl, inputEl, { ...options, force: true }),
        }
      );
    }
    return text;
  }

  if (inputEl) {
    trackUserEdits(inputEl);
    const fillResult = fillControlledInput(inputEl, text, {
      forceOverwrite: options.force || options.rule?.overrides?.autoOverwrite || settings.autoOverwrite,
      manageFocus: Boolean(options.manageFocus),
      dispatchBlur: Boolean(options.force),
      dispatchKeyup: settings.dispatchKeyup,
    });
    if (!fillResult.ok && settings.showToast && options.force) {
      const reasonText: Record<typeof fillResult.reason, string> = {
        dirty: '输入框已手动修改，未覆盖',
        non_empty: '输入框非空，未覆盖',
        composing: '正在使用输入法，已跳过',
        max_length: '超出输入框最大长度限制',
        readonly: '输入框为只读/禁用状态',
      };
      showToast(reasonText[fillResult.reason], { kind: 'warn', code: text });
    } else if (fillResult.ok && settings.showToast) {
      showToast(`已填入 (${resp.result.elapsedMs.toFixed(0)} ms):`, {
        code: fillResult.filledValue,
        actionLabel: '重识',
        onAction: () => void processTarget(imageEl, inputEl, { ...options, force: true }),
      });
    }
  } else if (settings.showToast) {
    showToast('识别结果:', {
      code: text,
      actionLabel: '重识',
      onAction: () => void processTarget(imageEl, inputEl, { ...options, force: true }),
    });
  }

  attachRefreshListener(imageEl, () => {
    void processTarget(imageEl, inputEl, { rule: options.rule, force: false });
  });
  return text;
}

async function scanAndRecognize(force = false): Promise<void> {
  const originEnabled = settings.enabledOrigins.includes(location.origin);
  const matchingRules = findMatchingRules(settings.rules, location.href);
  const triggerMode = matchingRules[0]?.overrides?.triggerMode ?? settings.triggerMode;

  if (!force) {
    if (!originEnabled) return;
    if (triggerMode === 'manual') return;
  }

  // 1. 优先命中手动绑定规则
  if (matchingRules.length > 0) {
    const rule = matchingRules[0];
    const imgEl = queryByElementSelector<HTMLElement>(rule.image);
    const inputEl = rule.input ? queryByElementSelector<HTMLInputElement>(rule.input) : null;
    if (imgEl) {
      updateBadge('');
      if (!force && triggerMode === 'focus' && inputEl) {
        if (!boundFocusInputs.has(inputEl)) {
          boundFocusInputs.add(inputEl);
          inputEl.addEventListener('focus', () => {
            void processTarget(imgEl, inputEl, { rule });
          });
        }
        return;
      }
      await processTarget(imgEl, inputEl, { rule, force, manageFocus: force });
      return;
    }
    // 规则失效提示角标
    updateBadge('!', '#d97706');
    if (!settings.fallbackToHeuristic && !force) return;
  }

  // 2. 启发式自动配对
  const pairs = findBestCaptchaPairs(document);
  if (pairs.length === 0) {
    if (force && settings.showToast) {
      showToast('未检测到验证码图片，可尝试手动点选绑定', { kind: 'warn' });
    }
    return;
  }

  const best = pairs[0];
  if (!force && best.tier === 'medium') {
    updateBadge('?', '#0d9488');
    return;
  }
  if (!force && best.tier === 'low') return;

  if (!force && triggerMode === 'focus') {
    if (!boundFocusInputs.has(best.inputEl)) {
      boundFocusInputs.add(best.inputEl);
      best.inputEl.addEventListener('focus', () => {
        void processTarget(best.imageEl, best.inputEl);
      });
    }
    return;
  }

  updateBadge('');
  await processTarget(best.imageEl, best.inputEl, { force, manageFocus: force });
}

async function bootstrap(): Promise<void> {
  installCompositionGuard();
  settings = await loadSettings();

  const picker = new CaptchaPicker({
    async onVerifyImage(imageEl, inputEl) {
      return await processTarget(imageEl, inputEl ?? null, { force: true, manageFocus: false });
    },
    async onSaveRule(rule) {
      await chrome.runtime.sendMessage({
        type: 'SAVE_SITE_RULE',
        rule,
      } satisfies RuntimeRequest);
      showToast('已保存当前站点验证码规则', { kind: 'info' });
    },
  });

  chrome.runtime.onMessage.addListener((raw: ContentCommandMessage, _sender, sendResponse) => {
    if (!raw || typeof raw !== 'object' || !('type' in raw)) return false;
    if (raw.type === 'CONTENT_GET_PAGE_INFO') {
      sendResponse({
        origin: location.origin,
        pathname: location.pathname,
        matchedRuleCount: findMatchingRules(settings.rules, location.href).length,
      });
      return false;
    }
    if (raw.type === 'CONTENT_RECOGNIZE') {
      void scanAndRecognize(Boolean(raw.force));
      sendResponse({ ok: true });
      return false;
    }
    if (raw.type === 'CONTENT_START_PICK') {
      picker.start();
      sendResponse({ ok: true });
      return false;
    }
    return false;
  });

  chrome.storage.onChanged.addListener((changes, areaName) => {
    if (areaName === 'local' && changes[STORAGE_KEY]) {
      void loadSettings().then((next) => {
        settings = next;
      });
    }
  });

  if (settings.enabledOrigins.includes(location.origin)) {
    void scanAndRecognize(false);
    createDebouncedObserver(() => {
      void scanAndRecognize(false);
    }, 300);
  }
}
