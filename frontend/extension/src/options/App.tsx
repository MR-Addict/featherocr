import { useCallback, useEffect, useState } from 'react';
import type { EngineStatus, RuntimeRequest } from '../shared/messages.ts';
import { originMatchPattern } from '../shared/rules.ts';
import {
  DEFAULT_SETTINGS,
  loadSettings,
  parseImportedRulesJson,
  updateSettings,
  type ExtensionSettings,
  type TriggerMode,
} from '../shared/settings.ts';

const STATE_TEXT: Record<EngineStatus['state'], string> = {
  unloaded: '未加载（懒加载）',
  loading: '加载中…',
  ready: '已就绪',
  error: '异常',
};

export function App() {
  const [settings, setSettings] = useState<ExtensionSettings>(DEFAULT_SETTINGS);
  const [status, setStatus] = useState<EngineStatus>({ state: 'unloaded', queueLength: 0 });
  const [minLen, setMinLen] = useState('');
  const [maxLen, setMaxLen] = useState('');
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [importText, setImportText] = useState('');

  const version = chrome.runtime.getManifest().version;

  const refresh = useCallback(async () => {
    const loaded = await loadSettings();
    setSettings(loaded);
    setMinLen(loaded.expectedLength ? String(loaded.expectedLength[0]) : '');
    setMaxLen(loaded.expectedLength ? String(loaded.expectedLength[1]) : '');
    const resp = (await chrome.runtime.sendMessage({
      type: 'GET_ENGINE_STATUS',
    } satisfies RuntimeRequest)) as EngineStatus;
    if (resp) setStatus(resp);
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const patch = async (next: Partial<ExtensionSettings>, msg?: string) => {
    setError(null);
    const saved = await updateSettings(next);
    setSettings(saved);
    if (msg) setNotice(msg);
  };

  const removeOrigin = async (origin: string) => {
    const nextOrigins = settings.enabledOrigins.filter((o) => o !== origin);
    await patch({ enabledOrigins: nextOrigins }, `已移除 ${origin}`);
    await chrome.permissions.remove({ origins: [originMatchPattern(origin)] }).catch(() => false);
  };

  const saveLengthRange = async () => {
    setError(null);
    const min = minLen.trim();
    const max = maxLen.trim();
    if (!min && !max) {
      await patch({ expectedLength: null }, '已清除长度限制');
      return;
    }
    const minNum = Number(min);
    const maxNum = Number(max);
    if (
      !Number.isInteger(minNum) ||
      !Number.isInteger(maxNum) ||
      minNum < 1 ||
      maxNum < minNum ||
      maxNum > 32
    ) {
      setError('请输入有效的整数长度范围（1 ≤ 最小 ≤ 最大 ≤ 32）。');
      return;
    }
    await patch({ expectedLength: [minNum, maxNum] }, `已设置预期长度 ${minNum}–${maxNum} 位`);
  };

  const toggleRule = async (id: string) => {
    const rules = settings.rules.map((r) => (r.id === id ? { ...r, enabled: !r.enabled } : r));
    await patch({ rules }, '已更新规则状态');
  };

  const deleteRule = async (id: string) => {
    const rules = settings.rules.filter((r) => r.id !== id);
    await patch({ rules }, '已删除规则');
  };

  const exportRules = () => {
    const blob = new Blob([JSON.stringify({ rules: settings.rules }, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `featherocr-rules-${version}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const importRules = async () => {
    setError(null);
    try {
      const imported = parseImportedRulesJson(importText);
      const mergedMap = new Map(settings.rules.map((r) => [r.id, r]));
      for (const rule of imported) mergedMap.set(rule.id, rule);
      await patch({ rules: Array.from(mergedMap.values()) }, `已导入 ${imported.length} 条规则`);
      setImportText('');
    } catch (err) {
      setError(err instanceof Error ? err.message : '导入失败');
    }
  };

  const releaseEngine = async () => {
    await chrome.runtime.sendMessage({ type: 'RELEASE_ENGINE' } satisfies RuntimeRequest);
    await refresh();
    setNotice('已释放推理内存');
  };

  return (
    <main className="page">
      <header className="top">
        <div className="brand">
          <img src="./icons/icon-48.png" alt="" width={28} height={28} />
          <div>
            <h1>FeatherOCR 设置</h1>
            <p className="subtitle">插件版本 v{version} · 纯浏览器端离线单行英数字 OCR</p>
          </div>
        </div>
      </header>

      {notice && <div className="banner ok">{notice}</div>}
      {error && <div className="banner err">{error}</div>}

      {/* 1. 站点与权限控制 */}
      <section className="section">
        <h2>1. 站点与权限控制</h2>
        <p className="desc">
          采用白名单与按需主机权限（<code>optional_host_permissions</code>），仅在你显式启用的站点注入脚本。
        </p>

        <div className="field">
          <label htmlFor="trigger-mode">默认触发模式</label>
          <select
            id="trigger-mode"
            value={settings.triggerMode}
            onChange={(e) =>
              void patch({ triggerMode: e.target.value as TriggerMode }, '已更新触发模式')
            }
          >
            <option value="auto">白名单站点自动识别</option>
            <option value="focus">聚焦验证码输入框时触发</option>
            <option value="manual">仅手动点击/快捷键触发</option>
          </select>
        </div>

        <div className="list">
          {settings.enabledOrigins.length === 0 ? (
            <div className="empty">暂未启用任何自动站点。可在浏览器工具栏弹窗中为指定网站启用。</div>
          ) : (
            settings.enabledOrigins.map((origin) => (
              <div key={origin} className="list-row">
                <code>{origin}</code>
                <button type="button" className="btn small" onClick={() => void removeOrigin(origin)}>
                  移除并撤销权限
                </button>
              </div>
            ))
          )}
        </div>
      </section>

      {/* 2. 引擎与内存管理 */}
      <section className="section">
        <h2>2. 引擎与内存管理</h2>
        <p className="desc">模型与 WASM 运行时全部随扩展本地打包，集中运行在 Offscreen Worker 中。</p>
        <div className="status-grid">
          <div>
            <span className="meta-label">运行状态</span>
            <strong>{STATE_TEXT[status.state]}</strong>
          </div>
          <div>
            <span className="meta-label">模型版本</span>
            <strong>{status.modelVersion ? `v${status.modelVersion}` : '启动后显示'}</strong>
          </div>
          <div>
            <span className="meta-label">最近耗时</span>
            <strong>
              {status.lastElapsedMs !== undefined ? `${status.lastElapsedMs.toFixed(1)} ms` : '—'}
            </strong>
          </div>
        </div>
        <div className="field inline">
          <label htmlFor="idle-min">闲置自动释放（分钟，0 为常驻）</label>
          <input
            id="idle-min"
            type="number"
            min={0}
            max={120}
            value={settings.idleReleaseMinutes}
            onChange={(e) =>
              void patch(
                { idleReleaseMinutes: Math.max(0, Math.min(120, Number(e.target.value) || 0)) },
                '已更新闲置释放策略'
              )
            }
          />
          <button type="button" className="btn small" onClick={() => void releaseEngine()}>
            立即释放内存
          </button>
        </div>
      </section>

      {/* 3. 识别与填充策略 */}
      <section className="section">
        <h2>3. 识别与填充策略</h2>
        <p className="desc">默认严格遵守“只填不提交”，避免误识别导致连续输错锁定账号。</p>

        <div className="checks">
          <label className="check">
            <input
              type="checkbox"
              checked={settings.caseSensitive}
              onChange={(e) => void patch({ caseSensitive: e.target.checked })}
            />
            <span>区分大小写（推荐开启）</span>
          </label>
          <label className="check">
            <input
              type="checkbox"
              checked={settings.preserveLeadingZeros}
              onChange={(e) => void patch({ preserveLeadingZeros: e.target.checked })}
            />
            <span>保留前导零（如 0042，禁止截断）</span>
          </label>
          <label className="check">
            <input
              type="checkbox"
              checked={settings.autoOverwrite}
              onChange={(e) => void patch({ autoOverwrite: e.target.checked })}
            />
            <span>自动识别时允许覆盖输入框已有内容</span>
          </label>
          <label className="check">
            <input
              type="checkbox"
              checked={settings.fallbackToHeuristic}
              onChange={(e) => void patch({ fallbackToHeuristic: e.target.checked })}
            />
            <span>站点规则失效时自动回退到启发式检测</span>
          </label>
          <label className="check">
            <input
              type="checkbox"
              checked={settings.showToast}
              onChange={(e) => void patch({ showToast: e.target.checked })}
            />
            <span>显示轻量识别结果 Toast（含重识按钮）</span>
          </label>
          <label className="check">
            <input
              type="checkbox"
              checked={settings.dispatchKeyup}
              onChange={(e) => void patch({ dispatchKeyup: e.target.checked })}
            />
            <span>填充后补发无害 keyup 事件（默认关闭，仅个别站点需要）</span>
          </label>
        </div>

        <div className="field inline">
          <label>预期长度过滤（留空不限制）</label>
          <input
            type="number"
            min={1}
            max={32}
            placeholder="最小"
            value={minLen}
            onChange={(e) => setMinLen(e.target.value)}
          />
          <span>–</span>
          <input
            type="number"
            min={1}
            max={32}
            placeholder="最大"
            value={maxLen}
            onChange={(e) => setMaxLen(e.target.value)}
          />
          <button type="button" className="btn small" onClick={() => void saveLengthRange()}>
            应用
          </button>
        </div>
      </section>

      {/* 4. 规则与隐私管理 */}
      <section className="section">
        <div className="section-head">
          <h2>4. 规则与隐私管理</h2>
          <button type="button" className="btn small" onClick={exportRules}>
            导出规则 JSON
          </button>
        </div>

        <div className="list">
          {settings.rules.length === 0 ? (
            <div className="empty">暂无手动绑定规则。可通过弹窗或右键菜单“手动点选绑定”创建。</div>
          ) : (
            settings.rules.map((rule) => (
              <div key={rule.id} className="list-row rule-row">
                <div className="rule-info">
                  <strong>
                    {rule.origin}
                    {rule.pathPattern}
                  </strong>
                  <span className="rule-sel">图：{rule.image.primary}</span>
                  {rule.input && <span className="rule-sel">框：{rule.input.primary}</span>}
                </div>
                <div className="rule-actions">
                  <button type="button" className="btn small" onClick={() => void toggleRule(rule.id)}>
                    {rule.enabled ? '禁用' : '启用'}
                  </button>
                  <button type="button" className="btn small danger" onClick={() => void deleteRule(rule.id)}>
                    删除
                  </button>
                </div>
              </div>
            ))
          )}
        </div>

        <div className="import-box">
          <textarea
            rows={3}
            placeholder='粘贴导出的 JSON 规则数组或 {"rules": [...]}'
            value={importText}
            onChange={(e) => setImportText(e.target.value)}
          />
          <button
            type="button"
            className="btn small"
            disabled={!importText.trim()}
            onClick={() => void importRules()}
          >
            导入规则
          </button>
        </div>

        <div className="privacy">
          <strong>本地隐私声明：</strong>
          所有图像裁剪与 OCR 推理均在你的浏览器本地 WebAssembly 环境中完成；本扩展不包含任何遥测、分析或第三方上传请求。
        </div>
      </section>
    </main>
  );
}
