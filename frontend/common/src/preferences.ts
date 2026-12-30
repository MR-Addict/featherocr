export type LocalePreference = 'system' | 'zh_CN' | 'en';
export type ResolvedLocale = 'zh_CN' | 'en';
export type ThemePreference = 'system' | 'light' | 'dark';

export const LOCALE_CYCLE: readonly LocalePreference[] = ['system', 'zh_CN', 'en'];

export function normalizeLocalePreference(raw: unknown): LocalePreference {
  return raw === 'zh_CN' || raw === 'en' ? raw : 'system';
}

export function normalizeThemePreference(raw: unknown): ThemePreference {
  return raw === 'light' || raw === 'dark' ? raw : 'system';
}

export function resolveLocale(pref: LocalePreference, browserLang?: string): ResolvedLocale {
  if (pref === 'zh_CN' || pref === 'en') return pref;
  const fallback =
    browserLang ??
    (typeof globalThis.navigator !== 'undefined' ? globalThis.navigator.language : 'en');
  return String(fallback).toLowerCase().startsWith('zh') ? 'zh_CN' : 'en';
}

export function cycleLocalePreference(current: LocalePreference): LocalePreference {
  const idx = LOCALE_CYCLE.indexOf(current);
  return LOCALE_CYCLE[(idx + 1) % LOCALE_CYCLE.length];
}

export function applyThemePreference(pref: ThemePreference): void {
  const doc = (globalThis as { document?: { documentElement?: { removeAttribute(k: string): void; setAttribute(k: string, v: string): void } } }).document;
  const root = doc?.documentElement;
  if (!root) return;
  if (pref === 'system') root.removeAttribute('data-theme');
  else root.setAttribute('data-theme', pref);
}
