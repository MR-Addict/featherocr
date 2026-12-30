export interface ExtensionSettings {
  /** 不进行自动识别的 origin 列表 */
  ignoredOrigins: string[];
}

export const STORAGE_KEY = 'featherocr_ignored_v1';

export const DEFAULT_SETTINGS: ExtensionSettings = {
  ignoredOrigins: [],
};

export function normalizeOrigin(rawUrl: string): string | null {
  try {
    const parsed = new URL(rawUrl);
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return null;
    return parsed.origin;
  } catch {
    return null;
  }
}

export function isOriginIgnored(settings: ExtensionSettings, rawUrl: string): boolean {
  const origin = normalizeOrigin(rawUrl);
  if (!origin) return true;
  return settings.ignoredOrigins.includes(origin);
}

export function normalizeSettings(raw: unknown): ExtensionSettings {
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) {
    return { ignoredOrigins: [] };
  }
  const record = raw as Record<string, unknown>;
  const list = Array.isArray(record.ignoredOrigins) ? record.ignoredOrigins : [];
  const normalized = list
    .map((item) => (typeof item === 'string' ? normalizeOrigin(item) : null))
    .filter((item): item is string => item !== null);
  return {
    ignoredOrigins: Array.from(new Set(normalized)),
  };
}

export async function loadSettings(): Promise<ExtensionSettings> {
  const data = await chrome.storage.local.get(STORAGE_KEY);
  return normalizeSettings(data[STORAGE_KEY]);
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
  const next: ExtensionSettings = { ignoredOrigins: Array.from(set) };
  await chrome.storage.local.set({ [STORAGE_KEY]: next });
  return next;
}
