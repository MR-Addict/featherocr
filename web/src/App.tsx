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
  low_confidence: '已拒识',
  empty: '无文字',
};

function BrandMark() {
  return (
    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <path
        d="M4 8V6a2 2 0 0 1 2-2h2M16 4h2a2 2 0 0 1 2 2v2M20 16v2a2 2 0 0 1-2 2h-2M8 20H6a2 2 0 0 1-2-2v-2"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
      />
      <path
        d="M8.5 12h7M11 8.5l-2.5 7M15.5 8.5L13 15.5"
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function CopyIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <rect x="9" y="9" width="11" height="11" rx="2" stroke="currentColor" strokeWidth="1.8" />
      <path
        d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinecap="round"
      />
    </svg>
  );
}

function CheckIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <path
        d="M5 13l4 4L19 7"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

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
    async (
      blob: Blob,
      label: string,
      displayUrl: string,
      isObjectUrl: boolean,
      sampleId: string | null
    ) => {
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
  const hasContent = Boolean(error || previewUrl || isRunning || result);

  return (
    <div className="page">
      <header className="header">
        <div className="brand">
          <div className="logo">
            <BrandMark />
          </div>
          <div>
            <h1>FeatherOCR</h1>
            <p className="subtitle">浏览器本地单行识别 · 图片不会上传</p>
          </div>
        </div>
        <nav className="header-nav">
          {engineState.kind === 'loading' && (
            <span className="engine-pill loading">
              <span className="spinner" aria-hidden="true" />
              加载中
            </span>
          )}
          {engineState.kind === 'ready' && (
            <span className="engine-pill ready">
              <span className="dot" aria-hidden="true" />
              本地就绪
            </span>
          )}
          {engineState.kind === 'error' && (
            <span className="engine-pill error">加载失败</span>
          )}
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
        </nav>
      </header>

      <main className="main">
        {engineState.kind === 'error' && (
          <div className="error-box">{engineState.message}</div>
        )}

        <section className={`workspace ${hasContent ? 'has-result' : ''}`}>
          <div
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
            aria-label="上传、拖拽或粘贴单行文字图片"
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

            {previewUrl ? (
              <div className="preview-stage">
                <img src={previewUrl} alt={activeLabel || '待识别图片'} />
                <div className="preview-caption">
                  <span>{activeLabel}</span>
                  <span className="replace-hint">· 点击或拖拽替换</span>
                </div>
              </div>
            ) : (
              <div className="dropzone-empty">
                <div className="dropzone-icon" aria-hidden="true">↑</div>
                <p className="dropzone-title">点击上传、拖拽或粘贴图片</p>
                <p className="dropzone-hint">PNG / JPEG · ≤ 1 MiB · 单行英文或数字</p>
              </div>
            )}
          </div>

          {hasContent && (
            <div className="result-panel" aria-live="polite">
              <div className="result-header">
                <span className="result-label">
                  识别结果
                  {isRunning && <span className="spinner inline-spinner" aria-hidden="true" />}
                </span>
                {result && (
                  <span className={`status-badge status-${result.status}`}>
                    {STATUS_LABEL[result.status]}
                  </span>
                )}
              </div>

              {error && <div className="error-box">{error}</div>}

              {!result && isRunning && (
                <div className="result-body is-running">
                  <div className="output-area">
                    <div className="output-reject">
                      <p>正在本地识别…</p>
                    </div>
                  </div>
                  <div className="score-block">
                    <div className="score-head">
                      <span>置信度</span>
                      <strong>—</strong>
                    </div>
                    <div className="score-track" />
                  </div>
                  <div className="meta-row">
                    <span>—</span>
                  </div>
                </div>
              )}

              {result && (
                <div
                  className={`result-body ${isRunning ? 'is-running' : ''}`}
                  key={`${activeLabel}-${result.elapsedMs}`}
                >
                  <div className="output-area">
                    {result.status === 'ok' ? (
                      <div className="output-ok">
                        <code className="output-text">{result.text}</code>
                        <button
                          type="button"
                          className={`icon-copy-btn ${copied ? 'copied' : ''}`}
                          onClick={() => void onCopy()}
                          aria-label={copied ? '已复制' : '复制结果'}
                          title={copied ? '已复制' : '复制结果'}
                        >
                          {copied ? <CheckIcon /> : <CopyIcon />}
                        </button>
                      </div>
                    ) : result.status === 'low_confidence' ? (
                      <div className="output-reject">
                        <p>分数低于阈值 {result.threshold.toFixed(3)}，已拒识为空。</p>
                        <button
                          type="button"
                          className="candidate-toggle"
                          onClick={() => setShowCandidate((v) => !v)}
                        >
                          {showCandidate ? '隐藏候选' : '查看候选'}
                        </button>
                        {showCandidate && (
                          <div className="candidate-box">
                            <code>{result.candidate}</code>
                          </div>
                        )}
                      </div>
                    ) : (
                      <div className="output-reject">
                        <p>未识别到有效文字。</p>
                      </div>
                    )}
                  </div>

                  <div className="score-block">
                    <div className="score-head">
                      <span>置信度</span>
                      <strong>{result.score.toFixed(4)}</strong>
                    </div>
                    <div
                      className="score-track"
                      title={`拒识阈值 ${result.threshold.toFixed(3)}`}
                    >
                      <div
                        className={`score-fill status-${result.status}`}
                        style={{ width: `${Math.min(100, Math.max(0, scorePct))}%` }}
                      />
                      <div
                        className="score-threshold"
                        style={{ left: `${Math.min(100, Math.max(0, thresholdPct))}%` }}
                      />
                    </div>
                  </div>

                  <div className="meta-row">
                    <span>{result.elapsedMs.toFixed(1)} ms</span>
                    <span className="sep">·</span>
                    <span>
                      {result.sourceWidth}×{result.sourceHeight} →{' '}
                      {result.resizedWidth > 0 ? `${result.resizedWidth}×${result.inputHeight}` : '跳过'}
                    </span>
                  </div>
                </div>
              )}
            </div>
          )}
        </section>

        <section className="samples-section">
          <div className="section-head">
            <h2>示例图片</h2>
            <span>点击即刻在本地识别</span>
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
                  <strong>{sample.title}</strong>
                  <span className="sample-category">{sample.category}</span>
                </div>
              </button>
            ))}
          </div>
        </section>
      </main>

      <footer className="footer">
        <p>
          识别 <code>0–9</code>、<code>A–Z</code>、<code>a–z</code>，区分大小写并保留前导零 ·{' '}
          <code>score</code> 仅用于拒识 · ONNX Runtime Web 离线推理
        </p>
      </footer>
    </div>
  );
}
