import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { applyThemePreference } from '@featherocr/common/preferences';
import { getActiveResolvedLocale, setActiveLocale } from '../shared/i18n.ts';
import { DEFAULT_SETTINGS, loadSettings, type ExtensionSettings } from '../shared/settings.ts';
import { App } from './App';
import '../shared/theme.css';
import './App.css';

async function renderPopup(): Promise<void> {
  let initialSettings: ExtensionSettings = DEFAULT_SETTINGS;
  try {
    initialSettings = await loadSettings();
  } catch {
    // Fall back to defaults if storage is unavailable.
  }
  setActiveLocale(initialSettings.locale);
  applyThemePreference(initialSettings.theme);
  document.documentElement.lang = getActiveResolvedLocale() === 'zh_CN' ? 'zh-CN' : 'en';

  createRoot(document.getElementById('root')!).render(
    <StrictMode>
      <App initialSettings={initialSettings} />
    </StrictMode>
  );
}

void renderPopup();
