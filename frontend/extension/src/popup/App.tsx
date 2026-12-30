import { useCallback, useEffect, useState } from 'react';
import type { ContentCommandMessage, EngineStatus, RuntimeRequest } from '../shared/messages.ts';
import { loadSettings, normalizeOrigin, setOriginIgnored } from '../shared/settings.ts';

function formatHost(origin: string): string {
  try {
    return new URL(origin).host;
  } catch {
    return origin;
  }
}

export function App() {
  const [tabId, setTabId] = useState<number | null>(null);
  const [origin, setOrigin] = useState<string | null>(null);
  const [ignoredOrigins, setIgnoredOrigins] = useState<string[]>([]);
  const [status, setStatus] = useState<EngineStatus>({ state: 'unloaded', queueLength: 0 });
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [showIgnored, setShowIgnored] = useState(false);

  const version = chrome.runtime.getManifest().version;
  const isIgnored = origin ? ignoredOrigins.includes(origin) : false;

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
      const settings = await loadSettings();
      setIgnoredOrigins(settings.ignoredOrigins);
      const nextTabId = tab?.id ?? null;
      const nextOrigin = tab?.url ? normalizeOrigin(tab.url) : null;
      setTabId(nextTabId);
      setOrigin(nextOrigin);
      await refreshStatus(nextTabId, nextOrigin);
    })();
  }, [refreshStatus]);

  const toggleCurrentSite = async () => {
    if (!origin) return;
    const next = await setOriginIgnored(origin, !isIgnored);
    setIgnoredOrigins(next.ignoredOrigins);
    setMessage(!isIgnored ? '已忽略此站点' : '已恢复自动识别');
  };

  const restoreOrigin = async (target: string) => {
    const next = await setOriginIgnored(target, false);
    setIgnoredOrigins(next.ignoredOrigins);
    if (target === origin) setMessage('已恢复自动识别');
  };

  const recognizeNow = async () => {
    if (!tabId || !origin) return;
    setBusy(true);
    setMessage('识别中…');
    try {
      const resp = (await chrome.tabs.sendMessage(tabId, {
        type: 'CONTENT_RECOGNIZE',
        force: true,
      } satisfies ContentCommandMessage)) as
        | { ok: boolean; text?: string; error?: string }
        | undefined;
      if (resp?.ok && resp.text) {
        setMessage(`已识别 ${resp.text}`);
      } else if (resp?.error) {
        setMessage(resp.error);
      } else {
        setMessage('已触发识别');
      }
      await refreshStatus(tabId, origin);
    } catch {
      setMessage('请先刷新此页面后再试');
    } finally {
      setBusy(false);
    }
  };

  const releaseEngine = async () => {
    await chrome.runtime.sendMessage({ type: 'RELEASE_ENGINE' } satisfies RuntimeRequest);
    await refreshStatus(tabId, origin);
    setMessage('已释放内存');
  };

  const statusLine = (() => {
    if (message) return message;
    if (!origin) return '当前页面不支持自动识别';
    if (isIgnored) return '此站点已忽略';
    if (status.state === 'loading') return '加载模型…';
    if (status.state === 'error') return status.lastError || '模型异常';
    if (status.lastElapsedMs !== undefined) {
      return status.lastText
        ? `最近 ${status.lastText} · ${status.lastElapsedMs.toFixed(0)} ms`
        : `最近耗时 ${status.lastElapsedMs.toFixed(0)} ms`;
    }
    return '待机';
  })();

  return (
    <div className="popup">
      <header className="header">
        <div className="brand">
          <img src="./icons/icon-32.png" alt="" width={18} height={18} />
          <h1>FeatherOCR</h1>
        </div>
        <span className="version">v{version}</span>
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
            aria-label={isIgnored ? '恢复此站点自动识别' : '忽略此站点'}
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
        {busy ? '正在识别…' : '识别当前页'}
      </button>

      <div className="status-row">
        <span className="status-text" title={statusLine}>
          {statusLine}
        </span>
        {status.state !== 'unloaded' && (
          <button type="button" className="text-btn" onClick={() => void releaseEngine()}>
            释放
          </button>
        )}
      </div>

      {ignoredOrigins.length > 0 && (
        <div className="ignored">
          <button
            type="button"
            className="ignored-toggle"
            aria-expanded={showIgnored}
            onClick={() => setShowIgnored((v) => !v)}
          >
            <span>已忽略站点 ({ignoredOrigins.length})</span>
            <span className={`caret ${showIgnored ? 'open' : ''}`}>›</span>
          </button>
          {showIgnored && (
            <ul className="ignored-list">
              {ignoredOrigins.map((item) => (
                <li key={item}>
                  <span className="ignored-host" title={item}>
                    {formatHost(item)}
                  </span>
                  <button
                    type="button"
                    className="text-btn"
                    onClick={() => void restoreOrigin(item)}
                  >
                    恢复
                  </button>
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
    </div>
  );
}
