import {
  normalizeLocalePreference,
  normalizeThemePreference,
  type LocalePreference,
  type ThemePreference,
} from '@featherocr/common/preferences';

export interface ExtensionSettings {
  /** 不进行自动识别的 origin 列表 */
  ignoredOrigins: string[];
  /** 界面语言偏好（默认跟随浏览器） */
  locale: LocalePreference;
  /** 界面主题偏好（默认跟随系统） */
  theme: ThemePreference;
}

export const STORAGE_KEY = 'featherocr_ignored_v1';

export const DEFAULT_SETTINGS: ExtensionSettings = {
  ignoredOrigins: [],
  locale: 'system',
  theme: 'system',
};

export function normalizeOrigin(rawUrl: string): string | null {
  const trimmed = rawUrl.trim();
  if (!trimmed) return null;
  const withScheme = trimmed.includes('://') ? trimmed : `https://${trimmed}`;
  try {
    const parsed = new URL(withScheme);
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return null;
    if (!parsed.hostname) return null;
    return parsed.origin;
  } catch {
    return null;
  }
}

export function isOriginIgnored(settings: ExtensionSettings, rawUrl: string): boolean {
  try {
    const parsed = new URL(rawUrl);
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return true;
    return settings.ignoredOrigins.includes(parsed.origin);
  } catch {
    return true;
  }
}

export function normalizeSettings(raw: unknown): ExtensionSettings {
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) {
    return { ...DEFAULT_SETTINGS, ignoredOrigins: [] };
  }
  const record = raw as Record<string, unknown>;
  const list = Array.isArray(record.ignoredOrigins) ? record.ignoredOrigins : [];
  const normalized = list
    .map((item) => {
      if (typeof item !== 'string') return null;
      try {
        const parsed = new URL(item);
        if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return null;
        return parsed.origin;
      } catch {
        return null;
      }
    })
    .filter((item): item is string => item !== null);
  return {
    ignoredOrigins: Array.from(new Set(normalized)),
    locale: normalizeLocalePreference(record.locale),
    theme: normalizeThemePreference(record.theme),
  };
}

export async function loadSettings(): Promise<ExtensionSettings> {
  const data = await chrome.storage.local.get(STORAGE_KEY);
  return normalizeSettings(data[STORAGE_KEY]);
}

export async function updateSettings(
  patch: Partial<ExtensionSettings>
): Promise<ExtensionSettings> {
  const current = await loadSettings();
  const next = normalizeSettings({ ...current, ...patch });
  await chrome.storage.local.set({ [STORAGE_KEY]: next });
  return next;
}

export async function setOriginIgnored(
  origin: string,
  ignored: boolean
): Promise<ExtensionSettings> {
  const normalized = normalizeOrigin(origin);
  const current = await loadSettings();
  if (!normalized) return current;
  const set = new Set(current.ignoredOrigins);
  if (ignored) set.add(normalized);
  else set.delete(normalized);
  return await updateSettings({ ignoredOrigins: Array.from(set) });
}
