import { useCallback, useEffect, useState } from 'react';
import type { ContentCommandMessage, EngineStatus, RuntimeRequest } from '../shared/messages.ts';
import { normalizeOrigin, originMatchPattern } from '../shared/rules.ts';
import { loadSettings, updateSettings } from '../shared/settings.ts';

const STATE_LABEL: Record<EngineStatus['state'], string> = {
  unloaded: '未加载（按需启动）',
  loading: '模型加载中…',
  ready: '已就绪',
  error: '加载异常',
};

export function App() {
  const [tabId, setTabId] = useState<number | null>(null);
  const [origin, setOrigin] = useState<string | null>(null);
  const [siteEnabled, setSiteEnabled] = useState(false);
  const [ruleCount, setRuleCount] = useState(0);
  const [status, setStatus] = useState<EngineStatus>({ state: 'unloaded', queueLength: 0 });
  const [feedback, setFeedback] = useState<string | null>(null);

  const version = chrome.runtime.getManifest().version;

  const refreshStatus = useCallback(async () => {
    const resp = (await chrome.runtime.sendMessage({
      type: 'GET_ENGINE_STATUS',
    } satisfies RuntimeRequest)) as EngineStatus;
    if (resp) setStatus(resp);
  }, []);

  useEffect(() => {
    void (async () => {
      const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
      const settings = await loadSettings();
      if (tab?.id && tab.url) {
        setTabId(tab.id);
        const orig = normalizeOrigin(tab.url);
        setOrigin(orig);
        if (orig) {
          const hasPerm = await chrome.permissions.contains({
            origins: [originMatchPattern(orig)],
          });
          setSiteEnabled(hasPerm && settings.enabledOrigins.includes(orig));
          setRuleCount(settings.rules.filter((r) => r.origin === orig && r.enabled).length);
        }
      }
      await refreshStatus();
    })();
  }, [refreshStatus]);

  const sendToActiveTab = async (command: ContentCommandMessage) => {
    if (!tabId) {
      setFeedback('当前标签页不支持注入。');
      return;
    }
    try {
      await chrome.scripting.executeScript({
        target: { tabId },
        files: ['content.js'],
      });
      await chrome.tabs.sendMessage(tabId, command);
      window.close();
    } catch (err) {
      setFeedback(err instanceof Error ? err.message : '无法访问当前页面。');
    }
  };

  const toggleSite = async () => {
    if (!origin) return;
    setFeedback(null);
    const pattern = originMatchPattern(origin);
    const settings = await loadSettings();

    if (siteEnabled) {
      const nextOrigins = settings.enabledOrigins.filter((o) => o !== origin);
      await updateSettings({ enabledOrigins: nextOrigins });
      await chrome.permissions.remove({ origins: [pattern] }).catch(() => false);
      setSiteEnabled(false);
      setFeedback('已关闭并移除该站点自动权限。');
      return;
    }

    const granted = await chrome.permissions.request({ origins: [pattern] });
    if (!granted) {
      setFeedback('未授予站点访问权限。');
      return;
    }
    const nextOrigins = Array.from(new Set([...settings.enabledOrigins, origin]));
    await updateSettings({ enabledOrigins: nextOrigins });
    setSiteEnabled(true);
    setFeedback('已启用当前站点自动识别。');
  };

  const releaseEngine = async () => {
    await chrome.runtime.sendMessage({ type: 'RELEASE_ENGINE' } satisfies RuntimeRequest);
    await refreshStatus();
    setFeedback('已释放推理内存。');
  };

  return (
    <div className="popup">
      <header className="header">
        <div className="brand">
          <img src="./icons/icon-32.png" alt="" width={22} height={22} />
          <span className="title">FeatherOCR</span>
          <span className="version">v{version}</span>
        </div>
        <button
          type="button"
          className="link-btn"
          onClick={() => void chrome.runtime.openOptionsPage()}
        >
          设置
        </button>
      </header>

      <section className="card">
        <div className="row">
          <div>
            <div className="label">当前站点</div>
            <div className="origin">{origin ?? '受限页面（非 HTTP/HTTPS）'}</div>
            {origin && ruleCount > 0 && (
              <div className="hint">已绑定 {ruleCount} 条规则</div>
            )}
          </div>
          {origin && (
            <button
              type="button"
              className={`toggle ${siteEnabled ? 'on' : ''}`}
              aria-pressed={siteEnabled}
              onClick={() => void toggleSite()}
            >
              {siteEnabled ? '已启用' : '启用'}
            </button>
          )}
        </div>
      </section>

      <section className="actions">
        <button
          type="button"
          className="btn primary"
          disabled={!origin}
          onClick={() => void sendToActiveTab({ type: 'CONTENT_RECOGNIZE', force: true })}
        >
          识别并填写验证码
        </button>
        <button
          type="button"
          className="btn"
          disabled={!origin}
          onClick={() => void sendToActiveTab({ type: 'CONTENT_START_PICK' })}
        >
          手动点选绑定
        </button>
      </section>

      <section className="card status-card">
        <div className="row">
          <div>
            <div className="label">离线引擎</div>
            <div className="state">
              <span className={`dot ${status.state}`} />
              <span>{STATE_LABEL[status.state]}</span>
            </div>
            {status.lastElapsedMs !== undefined && (
              <div className="hint">
                最近耗时 {status.lastElapsedMs.toFixed(0)} ms
                {status.lastText ? ` · ${status.lastText}` : ''}
              </div>
            )}
            {status.lastError && <div className="error">{status.lastError}</div>}
          </div>
          {status.state !== 'unloaded' && (
            <button type="button" className="link-btn" onClick={() => void releaseEngine()}>
              释放内存
            </button>
          )}
        </div>
      </section>

      {feedback && <div className="feedback">{feedback}</div>}

      <footer className="footer">完全本地离线推理 · 图片不离开浏览器 · 只填不提交</footer>
    </div>
  );
}
