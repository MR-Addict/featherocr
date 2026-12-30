import type { SiteCaptchaRule } from './rules.ts';

export type TriggerMode = 'auto' | 'manual' | 'focus';

export interface ExtensionSettings {
  /** 已启用白名单自动识别的 origin 列表 */
  enabledOrigins: string[];
  /** 触发模式：auto=白名单自动，focus=输入框聚焦触发，manual=仅手动 */
  triggerMode: TriggerMode;
  /** 区分大小写（FeatherOCR 原生强项，默认开启） */
  caseSensitive: boolean;
  /** 保留前导零（FeatherOCR 原生强项，默认开启） */
  preserveLeadingZeros: boolean;
  /** 自动识别时是否覆盖输入框已有内容（默认关闭） */
  autoOverwrite: boolean;
  /** 预期长度区间（留空表示不限制） */
  expectedLength: [number, number] | null;
  /** 规则失效时是否回退到启发式自动检测 */
  fallbackToHeuristic: boolean;
  /** 是否在识别完成后展示轻量 Toast */
  showToast: boolean;
  /** 填充后是否补发 keyup（默认关闭，防止触发回车快捷键） */
  dispatchKeyup: boolean;
  /** Offscreen 模型闲置释放时间（分钟，0 表示不自动释放） */
  idleReleaseMinutes: number;
  /** 单站点手动绑定规则 */
  rules: SiteCaptchaRule[];
}

export const STORAGE_KEY = 'featherocr_settings_v1';

export const DEFAULT_SETTINGS: ExtensionSettings = {
  enabledOrigins: [],
  triggerMode: 'auto',
  caseSensitive: true,
  preserveLeadingZeros: true,
  autoOverwrite: false,
  expectedLength: null,
  fallbackToHeuristic: true,
  showToast: true,
  dispatchKeyup: false,
  idleReleaseMinutes: 5,
  rules: [],
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isElementSelector(value: unknown): boolean {
  if (!isRecord(value)) return false;
  if (typeof value.primary !== 'string' || !value.primary.trim()) return false;
  if (!Array.isArray(value.fallbacks) || !value.fallbacks.every((f) => typeof f === 'string')) {
    return false;
  }
  if (
    value.shadowHostPath !== undefined &&
    (!Array.isArray(value.shadowHostPath) || !value.shadowHostPath.every((s) => typeof s === 'string'))
  ) {
    return false;
  }
  if (value.frameUrlPattern !== undefined && typeof value.frameUrlPattern !== 'string') {
    return false;
  }
  return true;
}

export function isValidRule(value: unknown): value is SiteCaptchaRule {
  if (!isRecord(value)) return false;
  if (typeof value.id !== 'string' || !value.id.trim()) return false;
  if (typeof value.origin !== 'string' || !/^https?:\/\/[^/\s]+$/.test(value.origin)) return false;
  if (typeof value.pathPattern !== 'string') return false;
  if (typeof value.enabled !== 'boolean') return false;
  if (!isElementSelector(value.image)) return false;
  if (value.input !== undefined && !isElementSelector(value.input)) return false;
  if (typeof value.updatedAt !== 'number' || !Number.isFinite(value.updatedAt)) return false;
  return true;
}

export function normalizeExpectedLength(raw: unknown): [number, number] | null {
  if (!Array.isArray(raw) || raw.length !== 2) return null;
  const min = Number(raw[0]);
  const max = Number(raw[1]);
  if (!Number.isInteger(min) || !Number.isInteger(max) || min < 1 || max < min || max > 32) {
    return null;
  }
  return [min, max];
}

export function normalizeSettings(raw: unknown): ExtensionSettings {
  if (!isRecord(raw)) return { ...DEFAULT_SETTINGS, enabledOrigins: [], rules: [] };
  const enabledOrigins = Array.isArray(raw.enabledOrigins)
    ? Array.from(
        new Set(
          raw.enabledOrigins.filter(
            (v): v is string => typeof v === 'string' && /^https?:\/\/[^/\s]+$/.test(v)
          )
        )
      )
    : [];
  const triggerMode: TriggerMode =
    raw.triggerMode === 'manual' || raw.triggerMode === 'focus' || raw.triggerMode === 'auto'
      ? raw.triggerMode
      : DEFAULT_SETTINGS.triggerMode;
  const idle = Number(raw.idleReleaseMinutes);
  const idleReleaseMinutes =
    Number.isFinite(idle) && idle >= 0 && idle <= 120
      ? Math.round(idle)
      : DEFAULT_SETTINGS.idleReleaseMinutes;
  const rules = Array.isArray(raw.rules) ? raw.rules.filter(isValidRule) : [];

  return {
    enabledOrigins,
    triggerMode,
    caseSensitive:
      typeof raw.caseSensitive === 'boolean' ? raw.caseSensitive : DEFAULT_SETTINGS.caseSensitive,
    preserveLeadingZeros:
      typeof raw.preserveLeadingZeros === 'boolean'
        ? raw.preserveLeadingZeros
        : DEFAULT_SETTINGS.preserveLeadingZeros,
    autoOverwrite:
      typeof raw.autoOverwrite === 'boolean' ? raw.autoOverwrite : DEFAULT_SETTINGS.autoOverwrite,
    expectedLength: normalizeExpectedLength(raw.expectedLength),
    fallbackToHeuristic:
      typeof raw.fallbackToHeuristic === 'boolean'
        ? raw.fallbackToHeuristic
        : DEFAULT_SETTINGS.fallbackToHeuristic,
    showToast: typeof raw.showToast === 'boolean' ? raw.showToast : DEFAULT_SETTINGS.showToast,
    dispatchKeyup:
      typeof raw.dispatchKeyup === 'boolean' ? raw.dispatchKeyup : DEFAULT_SETTINGS.dispatchKeyup,
    idleReleaseMinutes,
    rules,
  };
}

export function parseImportedRulesJson(jsonText: string): SiteCaptchaRule[] {
  const parsed: unknown = JSON.parse(jsonText);
  const list = Array.isArray(parsed)
    ? parsed
    : isRecord(parsed) && Array.isArray(parsed.rules)
      ? parsed.rules
      : null;
  if (!list) {
    throw new Error('JSON 格式无效：应为规则数组或包含 rules 字段的对象。');
  }
  const valid = list.filter(isValidRule);
  if (valid.length === 0 && list.length > 0) {
    throw new Error('未找到有效的站点规则条目。');
  }
  return valid;
}

export async function loadSettings(): Promise<ExtensionSettings> {
  const data = await chrome.storage.local.get(STORAGE_KEY);
  return normalizeSettings(data[STORAGE_KEY]);
}

export async function saveSettings(settings: ExtensionSettings): Promise<ExtensionSettings> {
  const normalized = normalizeSettings(settings);
  await chrome.storage.local.set({ [STORAGE_KEY]: normalized });
  return normalized;
}

export async function updateSettings(
  patch: Partial<ExtensionSettings>
): Promise<ExtensionSettings> {
  const current = await loadSettings();
  return await saveSettings({ ...current, ...patch });
}
