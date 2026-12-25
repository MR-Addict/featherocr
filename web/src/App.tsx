import { useCallback, useEffect, useRef, useState } from 'react';
import { loadOcrEngine, type OcrEngine } from './ocr/engine';
import type { OcrResult, SampleItem } from './ocr/types';
import { SAMPLES } from './samples';

type EngineState =
  | { kind: 'loading' }
  | { kind: 'ready'; engine: OcrEngine }
  | { kind: 'error'; message: string };

const STATUS_LABEL: Record<OcrResult['status'], string> = {
  ok: '已识别',
  low_confidence: '低置信度已拒识',
  empty: '未检测到文字',
};

export function App() {
  const [engineState, setEngineState] = useState<EngineState>({ kind: 'loading' });
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [activeLabel, setActiveLabel] = useState<string>('');
  const [activeSampleId, setActiveSampleId] = useState<string | null>(null);
  const [result, setResult] = useState<OcrResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [isRunning, setIsRunning] = useState(false);
  const [showCandidate, setShowCandidate] = useState(false);
  const [copied, setCopied] = useState(false);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const objectUrlRef = useRef<string | null>(null);
  const runIdRef = useRef(0);

  useEffect(() => {
    let cancelled = false;
    loadOcrEngine()
      .then((engine) => {
        if (!cancelled) setEngineState({ kind: 'ready', engine });
      })
      .catch((err) => {
        if (!cancelled) {
          setEngineState({
            kind: 'error',
            message: err instanceof Error ? err.message : '模型加载失败，请刷新重试。',
          });
        }
      });
    return () => {
      cancelled = true;
      if (objectUrlRef.current) URL.revokeObjectURL(objectUrlRef.current);
    };
  }, []);

  const updatePreview = useCallback((url: string, isObjectUrl: boolean) => {
    if (objectUrlRef.current) {
      URL.revokeObjectURL(objectUrlRef.current);
      objectUrlRef.current = null;
    }
    if (isObjectUrl) objectUrlRef.current = url;
    setPreviewUrl(url);
  }, []);

  const runOnBlob = useCallback(
    async (blob: Blob, label: string, displayUrl: string, isObjectUrl: boolean, sampleId: string | null) => {
      if (engineState.kind !== 'ready') return;
      const runId = ++runIdRef.current;
      setError(null);
      setCopied(false);
      setShowCandidate(false);
      setActiveLabel(label);
      setActiveSampleId(sampleId);
      updatePreview(displayUrl, isObjectUrl);
      setIsRunning(true);
      try {
        const ocr = await engineState.engine.recognizeBlob(blob);
        if (runId === runIdRef.current) {
          setResult(ocr);
        }
      } catch (err) {
        if (runId === runIdRef.current) {
          setResult(null);
          setError(err instanceof Error ? err.message : '识别失败，请检查图片格式。');
        }
      } finally {
        if (runId === runIdRef.current) {
          setIsRunning(false);
        }
      }
    },
    [engineState, updatePreview]
  );

  const handleFile = useCallback(
    (file: File) => {
      const url = URL.createObjectURL(file);
      void runOnBlob(file, file.name, url, true, null);
    },
    [runOnBlob]
  );

  const handleSample = useCallback(
    async (sample: SampleItem) => {
      if (engineState.kind !== 'ready') return;
      setError(null);
      try {
        const res = await fetch(sample.url);
        if (!res.ok) throw new Error(`示例图片加载失败 (HTTP ${res.status})`);
        const blob = await res.blob();
        const typed = blob.type ? blob : new Blob([blob], { type: 'image/png' });
        await runOnBlob(typed, sample.title, sample.url, false, sample.id);
      } catch (err) {
        setError(err instanceof Error ? err.message : '示例图片加载失败。');
      }
    },
    [engineState, runOnBlob]
  );

  // Support Ctrl/Cmd+V image paste anywhere on the page
  useEffect(() => {
    const onPaste = (event: ClipboardEvent) => {
      const items = event.clipboardData?.items;
      if (!items) return;
      for (const item of items) {
        if (item.type === 'image/png' || item.type === 'image/jpeg') {
          const file = item.getAsFile();
          if (file) {
            event.preventDefault();
            handleFile(file);
            return;
          }
        }
      }
    };
    window.addEventListener('paste', onPaste);
    return () => window.removeEventListener('paste', onPaste);
  }, [handleFile]);

  const onCopy = async () => {
    if (!result?.text) return;
    try {
      await navigator.clipboard.writeText(result.text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    } catch {
      setCopied(false);
    }
  };

  const isReady = engineState.kind === 'ready';
  const scorePct = result ? Math.round(result.score * 1000) / 10 : 0;
  const thresholdPct = result ? Math.round(result.threshold * 1000) / 10 : 0;

  return (
    <div className="page">
      <header className="header">
        <div className="brand">
          <div className="logo" aria-hidden="true">F</div>
          <div>
            <h1>FeatherOCR</h1>
            <p className="subtitle">轻羽 OCR · 浏览器端本地单行英文与数字识别</p>
          </div>
        </div>
        <div className="header-meta">
          <span className="privacy-pill">
            <span className="dot" aria-hidden="true" />
            纯浏览器本地推理 · 图片不会上传
          </span>
          <a
            className="text-link"
            href="https://github.com/MR-Addict/featherocr"
            target="_blank"
            rel="noreferrer"
          >
            GitHub
          </a>
          <a
            className="text-link"
            href="https://github.com/MR-Addict/featherocr/releases"
            target="_blank"
            rel="noreferrer"
          >
            Releases
          </a>
        </div>
      </header>

      <main className="main">
        <section className="engine-bar" aria-live="polite">
          {engineState.kind === 'loading' && (
            <span className="engine-status loading">
              <span className="spinner" aria-hidden="true" />
              正在加载本地 ONNX 模型与 WebAssembly 运行时…
            </span>
          )}
          {engineState.kind === 'ready' && (
            <span className="engine-status ready">
              模型已就绪 · v{engineState.engine.config.version} · {engineState.engine.config.input_width}×
              {engineState.engine.config.input_height} 纯视觉 CTC · 拒识阈值{' '}
              {engineState.engine.config.threshold.toFixed(3)}
            </span>
          )}
          {engineState.kind === 'error' && (
            <span className="engine-status error">{engineState.message}</span>
          )}
        </section>

        <section
          className={`dropzone ${isDragging ? 'dragging' : ''} ${!isReady ? 'disabled' : ''}`}
          onDragOver={(e) => {
            e.preventDefault();
            if (isReady) setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setIsDragging(false);
            if (!isReady) return;
            const file = e.dataTransfer.files?.[0];
            if (file) handleFile(file);
          }}
          onClick={() => isReady && fileInputRef.current?.click()}
          role="button"
          tabIndex={isReady ? 0 : -1}
          onKeyDown={(e) => {
            if (isReady && (e.key === 'Enter' || e.key === ' ')) {
              e.preventDefault();
              fileInputRef.current?.click();
            }
          }}
          aria-label="上传或拖拽单行文字图片"
        >
          <input
            ref={fileInputRef}
            type="file"
            accept="image/png,image/jpeg"
            hidden
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) handleFile(file);
              e.target.value = '';
            }}
          />
          <div className="dropzone-icon" aria-hidden="true">↑</div>
          <p className="dropzone-title">点击上传、拖拽或直接粘贴单行文字图片</p>
          <p className="dropzone-hint">支持 PNG / JPEG · 文件 ≤ 1 MiB · 每边 ≤ 2048 px · 总像素 ≤ 262,144</p>
        </section>

        <section className="samples-section">
          <div className="section-head">
            <h2>典型场景示例</h2>
            <span>点击即刻在浏览器本地识别</span>
          </div>
          <div className="samples-grid">
            {SAMPLES.map((sample) => (
              <button
                key={sample.id}
                type="button"
                className={`sample-card ${activeSampleId === sample.id ? 'active' : ''}`}
                disabled={!isReady}
                onClick={() => void handleSample(sample)}
              >
                <div className="sample-thumb">
                  <img src={sample.url} alt={sample.title} loading="lazy" />
                </div>
                <div className="sample-info">
                  <span className="sample-category">{sample.category}</span>
                  <strong>{sample.title}</strong>
                  <span className="sample-desc">{sample.description}</span>
                </div>
              </button>
            ))}
          </div>
        </section>

        {(error || previewUrl || isRunning) && (
          <section className="result-card" aria-live="polite">
            <div className="result-header">
              <div>
                <span className="result-label">识别结果</span>
                {activeLabel && <span className="result-source"> · {activeLabel}</span>}
              </div>
              {result && (
                <span className={`status-badge status-${result.status}`}>
                  {STATUS_LABEL[result.status]}
                </span>
              )}
            </div>

            {error && <div className="error-box">{error}</div>}

            {previewUrl && (
              <div className="preview-box">
                <img src={previewUrl} alt={activeLabel || '待识别图片'} />
              </div>
            )}

            {isRunning && (
              <div className="running-row">
                <span className="spinner" aria-hidden="true" />
                正在本地推理…
              </div>
            )}

            {!isRunning && result && (
              <>
                <div className="output-panel">
                  {result.status === 'ok' ? (
                    <div className="output-ok">
                      <code className="output-text">{result.text}</code>
                      <button type="button" className="copy-btn" onClick={() => void onCopy()}>
                        {copied ? '已复制' : '复制'}
                      </button>
                    </div>
                  ) : result.status === 'low_confidence' ? (
                    <div className="output-reject">
                      <p>置信度低于阈值（{result.threshold.toFixed(3)}），结果已拒识为空。</p>
                      <button
                        type="button"
                        className="candidate-toggle"
                        onClick={() => setShowCandidate((v) => !v)}
                      >
                        {showCandidate ? '隐藏候选文本' : '查看候选文本（供人工复核）'}
                      </button>
                      {showCandidate && (
                        <div className="candidate-box">
                          <span>candidate：</span>
                          <code>{result.candidate}</code>
                        </div>
                      )}
                    </div>
                  ) : (
                    <div className="output-reject">
                      <p>未识别到有效文字内容（纯色背景或无明显字符）。</p>
                    </div>
                  )}
                </div>

                <div className="metrics">
                  <div className="metric metric-score">
                    <div className="metric-top">
                      <span>序列分数 score</span>
                      <strong>{result.score.toFixed(4)}</strong>
                    </div>
                    <div className="score-track" aria-hidden="true">
                      <div
                        className={`score-fill status-${result.status}`}
                        style={{ width: `${Math.min(100, Math.max(0, scorePct))}%` }}
                      />
                      <div
                        className="score-threshold"
                        style={{ left: `${Math.min(100, Math.max(0, thresholdPct))}%` }}
                        title={`阈值 ${result.threshold.toFixed(3)}`}
                      />
                    </div>
                  </div>
                  <div className="metric">
                    <span className="metric-key">本地耗时</span>
                    <strong>{result.elapsedMs.toFixed(1)} ms</strong>
                  </div>
                  <div className="metric">
                    <span className="metric-key">尺寸变换</span>
                    <strong>
                      {result.sourceWidth}×{result.sourceHeight} →{' '}
                      {result.resizedWidth > 0 ? `${result.resizedWidth}×${result.inputHeight}` : '跳过'}
                    </strong>
                  </div>
                  <div className="metric">
                    <span className="metric-key">模型版本</span>
                    <strong>v{result.modelVersion}</strong>
                  </div>
                </div>
              </>
            )}
          </section>
        )}
      </main>

      <footer className="footer">
        <p>
          仅识别已裁剪、方向正确的单行英文与数字（<code>0–9</code>、<code>A–Z</code>、<code>a–z</code>
          ），区分大小写并保留前导零。<code>score</code> 仅用于拒识，不能当作识别正确的概率。
        </p>
        <p className="footer-sub">
          基于 ONNX Runtime Web（单线程 WASM）完全离线推理 · 示例图来自 7SEG_OCR、ICDAR 2015、IIIT5K 等公开数据集
        </p>
      </footer>
    </div>
  );
}
