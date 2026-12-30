import { resolveLocale, type LocalePreference, type ResolvedLocale } from '@featherocr/common/preferences';
import enMessages from '../../public/_locales/en/messages.json';
import zhMessages from '../../public/_locales/zh_CN/messages.json';

interface LocaleEntry {
  message: string;
  placeholders?: Record<string, { content: string }>;
}

type LocaleDict = Record<string, LocaleEntry>;

const DICTS: Record<ResolvedLocale, LocaleDict> = {
  en: enMessages as LocaleDict,
  zh_CN: zhMessages as LocaleDict,
};

let activePref: LocalePreference = 'system';

export function setActiveLocale(pref: LocalePreference): void {
  activePref = pref;
}

export function getActiveResolvedLocale(): ResolvedLocale {
  return resolveLocale(activePref);
}

function formatEntry(entry: LocaleEntry, substitutions?: string | string[]): string {
  let text = entry.message;
  if (!substitutions || !entry.placeholders) return text;
  const list = Array.isArray(substitutions) ? substitutions : [substitutions];
  for (const [name, meta] of Object.entries(entry.placeholders)) {
    const idxMatch = meta.content.match(/^\$(\d+)$/);
    const idx = idxMatch ? Number(idxMatch[1]) - 1 : -1;
    const replacement = idx >= 0 && list[idx] !== undefined ? list[idx] : '';
    text = text.replace(new RegExp(`\\$${name}\\$`, 'gi'), replacement);
  }
  return text;
}

export function t(key: string, substitutions?: string | string[]): string {
  if (activePref === 'system') {
    try {
      const value = chrome.i18n?.getMessage(key, substitutions);
      if (value) return value;
    } catch {
      // Ignore when extension context is invalidated.
    }
  }
  const dict = DICTS[resolveLocale(activePref)];
  const entry = dict[key];
  if (entry) return formatEntry(entry, substitutions);
  return key;
}
