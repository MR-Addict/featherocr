import { useCallback, useEffect, useState, type FormEvent } from 'react';
import {
  applyThemePreference,
  type LocalePreference,
  type ThemePreference,
} from '@featherocr/common/preferences';
import { getActiveResolvedLocale, setActiveLocale, t } from '../shared/i18n.ts';
import type { ContentCommandMessage, EngineStatus, RuntimeRequest } from '../shared/messages.ts';
import {
  DEFAULT_SETTINGS,
  loadSettings,
  normalizeOrigin,
  setOriginIgnored,
  STORAGE_KEY,
  updateSettings,
  type ExtensionSettings,
} from '../shared/settings.ts';

type PopupView = 'main' | 'settings';

const LOCALE_OPTIONS: Array<{ id: LocalePreference; labelKey: string }> = [
  { id: 'system', labelKey: 'langAuto' },
  { id: 'zh_CN', labelKey: 'langZh' },
  { id: 'en', labelKey: 'langEn' },
];

const THEME_OPTIONS: Array<{ id: ThemePreference; labelKey: string }> = [
  { id: 'system', labelKey: 'themeSystem' },
  { id: 'light', labelKey: 'themeLight' },
  { id: 'dark', labelKey: 'themeDark' },
];

function formatHost(origin: string): string {
  try {
    return new URL(origin).host;
  } catch {
    return origin;
  }
}

function GearIcon() {
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <circle cx="12" cy="12" r="3" stroke="currentColor" strokeWidth="1.8" />
      <path
        d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09a1.65 1.65 0 0 0-1-1.51 1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09a1.65 1.65 0 0 0 1.51-1 1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33h.01a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51h.01a1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82v.01a1.65 1.65 0 0 0 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1Z"
        stroke="currentColor"
        strokeWidth="1.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function BackIcon() {
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <path
        d="M15 18l-6-6 6-6"
        stroke="currentColor"
        strokeWidth="1.9"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function CloseIcon() {
  return (
    <svg width="12" height="12" viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <path d="M18 6L6 18M6 6l12 12" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
    </svg>
  );
}

export function App({ initialSettings = DEFAULT_SETTINGS }: { initialSettings?: ExtensionSettings }) {
  const [view, setView] = useState<PopupView>('main');
  const [tabId, setTabId] = useState<number | null>(null);
  const [origin, setOrigin] = useState<string | null>(null);
  const [settings, setSettings] = useState<ExtensionSettings>(initialSettings);
  const [status, setStatus] = useState<EngineStatus>({ state: 'unloaded', queueLength: 0 });
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [siteInput, setSiteInput] = useState('');
  const [siteFilter, setSiteFilter] = useState('');
  const [siteError, setSiteError] = useState<string | null>(null);
  const [, setTick] = useState(0);

  const version = chrome.runtime.getManifest().version;
  const isIgnored = origin ? settings.ignoredOrigins.includes(origin) : false;

  const applySettingsState = useCallback((next: ExtensionSettings) => {
    setActiveLocale(next.locale);
    applyThemePreference(next.theme);
    document.documentElement.lang = getActiveResolvedLocale() === 'zh_CN' ? 'zh-CN' : 'en';
    setSettings(next);
    setTick((v) => v + 1);
  }, []);

  const refreshStatus = useCallback(
    async (activeTabId: number | null, activeOrigin: string | null) => {
      try {
        const resp = (await chrome.runtime.sendMessage({
          type: 'GET_ENGINE_STATUS',
          tabId: activeTabId ?? undefined,
          origin: activeOrigin ?? undefined,
        } satisfies RuntimeRequest)) as EngineStatus;
        if (resp) setStatus(resp);
      } catch {
        // Ignore transient popup close errors.
      }
    },
    []
  );

  useEffect(() => {
    void (async () => {
      const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
      const loaded = await loadSettings();
      applySettingsState(loaded);
      const nextTabId = tab?.id ?? null;
      const nextOrigin = tab?.url ? normalizeOrigin(tab.url) : null;
      setTabId(nextTabId);
      setOrigin(nextOrigin);
      await refreshStatus(nextTabId, nextOrigin);
    })();

    const onChanged = (
      changes: Record<string, chrome.storage.StorageChange>,
      area: string
    ) => {
      if (area === 'local' && changes[STORAGE_KEY]) {
        void loadSettings().then(applySettingsState);
      }
    };
    chrome.storage.onChanged.addListener(onChanged);
    return () => chrome.storage.onChanged.removeListener(onChanged);
  }, [applySettingsState, refreshStatus]);

  const toggleCurrentSite = async () => {
    if (!origin) return;
    const next = await setOriginIgnored(origin, !isIgnored);
    applySettingsState(next);
    setMessage(!isIgnored ? t('siteIgnoredToast') : t('siteRestoredToast'));
  };

  const changeLocale = async (locale: LocalePreference) => {
    const next = await updateSettings({ locale });
    applySettingsState(next);
  };

  const changeTheme = async (theme: ThemePreference) => {
    const next = await updateSettings({ theme });
    applySettingsState(next);
  };

  const addIgnored = async (e: FormEvent) => {
    e.preventDefault();
    setSiteError(null);
    const normalized = normalizeOrigin(siteInput);
    if (!normalized) {
      setSiteError(t('invalidSite'));
      return;
    }
    const next = await setOriginIgnored(normalized, true);
    setSiteInput('');
    applySettingsState(next);
  };

  const removeIgnored = async (target: string) => {
    const next = await setOriginIgnored(target, false);
    const term = siteFilter.trim().toLowerCase();
    if (term && !next.ignoredOrigins.some((item) => item.toLowerCase().includes(term))) {
      setSiteFilter('');
    }
    applySettingsState(next);
  };

  const recognizeNow = async () => {
    if (!tabId || !origin) return;
    setBusy(true);
    setMessage(t('recognizing'));
    try {
      const resp = (await chrome.tabs.sendMessage(tabId, {
        type: 'CONTENT_RECOGNIZE',
        force: true,
      } satisfies ContentCommandMessage)) as
        | { ok: boolean; text?: string; count?: number; error?: string }
        | undefined;
      if (resp?.ok && resp.count && resp.count > 1) {
        setMessage(t('recognizedCount', String(resp.count)));
      } else if (resp?.ok && resp.text) {
        setMessage(t('recognizedResult', resp.text));
      } else if (resp?.error) {
        setMessage(resp.error);
      } else {
        setMessage(t('triggered'));
      }
      await refreshStatus(tabId, origin);
    } catch {
      setMessage(t('refreshHint'));
    } finally {
      setBusy(false);
    }
  };

  const releaseEngine = async () => {
    await chrome.runtime.sendMessage({ type: 'RELEASE_ENGINE' } satisfies RuntimeRequest);
    await refreshStatus(tabId, origin);
    setMessage(t('released'));
  };

  const statusLine = (() => {
    if (message) return message;
    if (!origin) return t('statusUnsupported');
    if (isIgnored) return t('statusIgnored');
    if (status.state === 'loading') return t('statusLoading');
    if (status.state === 'error') return status.lastError || t('statusError');
    if (status.lastElapsedMs !== undefined) {
      const ms = status.lastElapsedMs.toFixed(0);
      if (status.filledCount && status.filledCount > 1) {
        return t('statusLastMulti', [String(status.filledCount), ms]);
      }
      return status.lastText
        ? t('statusLastWithText', [status.lastText, ms])
        : t('statusLastMs', ms);
    }
    return t('statusIdle');
  })();

  if (view === 'settings') {
    const filterTerm = siteFilter.trim().toLowerCase();
    const filteredSites = filterTerm
      ? settings.ignoredOrigins.filter((item) => item.toLowerCase().includes(filterTerm))
      : settings.ignoredOrigins;

    return (
      <div className="popup">
        <header className="header">
          <div className="brand">
            <button
              type="button"
              className="icon-btn back-btn"
              aria-label={t('backBtn')}
              title={t('backBtn')}
              onClick={() => {
                setSiteError(null);
                setSiteFilter('');
                setView('main');
              }}
            >
              <BackIcon />
            </button>
            <h1>{t('settingsTitle')}</h1>
          </div>
          <span className="version">v{version}</span>
        </header>

        <div className="opt-group">
          <div className="opt-row">
            <span className="opt-label">{t('settingLanguage')}</span>
            <div className="seg" role="tablist" aria-label={t('settingLanguage')}>
              {LOCALE_OPTIONS.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  role="tab"
                  aria-selected={settings.locale === item.id}
                  className={`seg-btn ${settings.locale === item.id ? 'active' : ''}`}
                  onClick={() => void changeLocale(item.id)}
                >
                  {t(item.labelKey)}
                </button>
              ))}
            </div>
          </div>

          <div className="opt-row">
            <span className="opt-label">{t('settingTheme')}</span>
            <div className="seg" role="tablist" aria-label={t('settingTheme')}>
              {THEME_OPTIONS.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  role="tab"
                  aria-selected={settings.theme === item.id}
                  className={`seg-btn ${settings.theme === item.id ? 'active' : ''}`}
                  onClick={() => void changeTheme(item.id)}
                >
                  {t(item.labelKey)}
                </button>
              ))}
            </div>
          </div>
        </div>

        <section className="opt-sites">
          <div className="opt-sites-head">
            <span className="opt-label">{t('settingIgnoredSites')}</span>
            <span className="version">{settings.ignoredOrigins.length}</span>
          </div>

          <form className="opt-add" onSubmit={(e) => void addIgnored(e)}>
            <input
              type="text"
              value={siteInput}
              placeholder={t('ignoredSitesPlaceholder')}
              onChange={(e) => {
                setSiteInput(e.target.value);
                if (siteError) setSiteError(null);
              }}
            />
            <button type="submit" className="opt-add-btn">
              {t('addBtn')}
            </button>
          </form>
          {siteError && <p className="opt-error">{siteError}</p>}

          {settings.ignoredOrigins.length >= 5 && (
            <input
              type="search"
              className="opt-search"
              value={siteFilter}
              placeholder={t('filterSitesPlaceholder')}
              onChange={(e) => setSiteFilter(e.target.value)}
            />
          )}

          <div className="opt-list-wrap">
            {settings.ignoredOrigins.length === 0 ? (
              <p className="opt-empty">{t('ignoredEmpty')}</p>
            ) : filteredSites.length === 0 ? (
              <p className="opt-empty">{t('noMatchingSites')}</p>
            ) : (
              <ul className="opt-list">
                {filteredSites.map((item) => (
                  <li key={item}>
                    <span className="opt-host" title={item}>
                      {formatHost(item)}
                    </span>
                    <button
                      type="button"
                      className="opt-remove"
                      aria-label={`${t('removeBtn')} ${formatHost(item)}`}
                      title={t('removeBtn')}
                      onClick={() => void removeIgnored(item)}
                    >
                      <CloseIcon />
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </section>

        <footer className="popup-footer">
          <a
            href="https://mr-addict.github.io/featherocr/privacy.html"
            target="_blank"
            rel="noreferrer"
          >
            {t('privacyPolicy')}
          </a>
        </footer>
      </div>
    );
  }

  return (
    <div className="popup">
      <header className="header">
        <div className="brand">
          <img src="./icons/icon-32.png" alt="" width={18} height={18} />
          <h1>{t('popupTitle')}</h1>
          <span className="version">v{version}</span>
        </div>
        <button
          type="button"
          className="icon-btn"
          aria-label={t('openSettings')}
          title={t('openSettings')}
          onClick={() => setView('settings')}
        >
          <GearIcon />
        </button>
      </header>

      {origin && (
        <div className="site-row">
          <span className="host" title={origin}>
            {formatHost(origin)}
          </span>
          <button
            type="button"
            role="switch"
            aria-checked={!isIgnored}
            aria-label={isIgnored ? t('switchRestoreLabel') : t('switchIgnoreLabel')}
            className={`switch ${!isIgnored ? 'on' : ''}`}
            onClick={() => void toggleCurrentSite()}
          >
            <span className="thumb" />
          </button>
        </div>
      )}

      <button
        type="button"
        className="primary-btn"
        disabled={!origin || busy}
        onClick={() => void recognizeNow()}
      >
        {busy ? t('recognizing') : t('recognizeNow')}
      </button>

      <div className="status-row">
        <span className="status-text" title={statusLine}>
          {statusLine}
        </span>
        {status.state !== 'unloaded' && (
          <button type="button" className="text-btn" onClick={() => void releaseEngine()}>
            {t('releaseBtn')}
          </button>
        )}
      </div>
    </div>
  );
}
