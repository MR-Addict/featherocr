import { useCallback, useEffect, useRef, useState } from 'react';
import { ImageCropper } from './components/ImageCropper';
import { SampleGallery } from './components/SampleGallery';
import { loadOcrEngine, type OcrEngine } from '@featherocr/common/ocr/engine';
import { cropImageBlob, trimImageBlob } from '@featherocr/common/ocr/image';
import type { CropRect, OcrResult } from '@featherocr/common/ocr/types';
import type { SampleItem } from './samples';

type EngineState =
  | { kind: 'loading' }
  | { kind: 'ready'; engine: OcrEngine }
  | { kind: 'error'; message: string };

const STATUS_LABEL: Record<OcrResult['status'], string> = {
  ok: '已识别',
  low_confidence: '已拒识',
  empty: '无文字',
};

const ACCEPTED_IMAGE_TYPES = new Set(['image/png', 'image/jpeg', 'image/webp']);

function CopyIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" aria-hidden="true">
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
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" aria-hidden="true">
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

function CropIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <path
        d="M6 2v14a2 2 0 0 0 2 2h14"
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path
        d="M18 22V8a2 2 0 0 0-2-2H2"
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function ResetIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <path
        d="M3 12a9 9 0 1 0 3-6.7L3 8"
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path
        d="M3 3v5h5"
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function ReplaceIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <rect x="3" y="4" width="18" height="16" rx="2" stroke="currentColor" strokeWidth="1.8" />
      <path
        d="M12 15V9M9 12l3-3 3 3"
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

export function App() {
  const [engineState, setEngineState] = useState<EngineState>({ kind: 'loading' });
  const [sourceBlob, setSourceBlob] = useState<Blob | null>(null);
  const [sourceUrl, setSourceUrl] = useState<string | null>(null);
  const [croppedUrl, setCroppedUrl] = useState<string | null>(null);
  const [activeCrop, setActiveCrop] = useState<CropRect | null>(null);
  const [isCropping, setIsCropping] = useState(false);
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
  const croppedUrlRef = useRef<string | null>(null);
  const runIdRef = useRef(0);

  const revokeCroppedUrl = useCallback(() => {
    if (croppedUrlRef.current) {
      URL.revokeObjectURL(croppedUrlRef.current);
      croppedUrlRef.current = null;
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    loadOcrEngine({
      wasmPaths: new URL('./ort/', window.location.href).toString(),
      configUrl: './model/config.json',
      modelUrl: './model/featherocr.onnx',
      useCache: true,
      configCache: 'no-cache',
    })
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
      revokeCroppedUrl();
    };
  }, [revokeCroppedUrl]);

  const recognize = useCallback(
    async (blob: Blob, runId: number) => {
      if (engineState.kind !== 'ready') return;
      setError(null);
      setCopied(false);
      setShowCandidate(false);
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
    [engineState]
  );

  const replaceObjectUrl = useCallback((nextUrl: string | null) => {
    if (objectUrlRef.current) {
      URL.revokeObjectURL(objectUrlRef.current);
      objectUrlRef.current = null;
    }
    objectUrlRef.current = nextUrl;
  }, []);

  const beginTransition = useCallback(
    (previewUrl: string, isObjectUrl: boolean, label: string, sampleId: string | null): number => {
      const runId = ++runIdRef.current;
      replaceObjectUrl(isObjectUrl ? previewUrl : null);
      revokeCroppedUrl();
      setError(null);
      setCopied(false);
      setShowCandidate(false);
      setResult(null);
      setCroppedUrl(null);
      setActiveCrop(null);
      setIsCropping(false);
      setActiveLabel(label);
      setActiveSampleId(sampleId);
      setSourceBlob(null);
      setSourceUrl(previewUrl);
      setIsRunning(true);
      return runId;
    },
    [replaceObjectUrl, revokeCroppedUrl]
  );

  const processNewBlob = useCallback(
    async (blob: Blob, runId: number, currentUrl: string, isObjectUrl: boolean) => {
      let baseBlob = blob;
      try {
        baseBlob = await trimImageBlob(blob);
      } catch (err) {
        if (runId === runIdRef.current) {
          setResult(null);
          setIsRunning(false);
          setError(err instanceof Error ? err.message : '识别失败，请检查图片格式。');
        }
        return;
      }
      if (runId !== runIdRef.current) return;

      if (baseBlob !== blob) {
        const trimmedUrl = URL.createObjectURL(baseBlob);
        replaceObjectUrl(trimmedUrl);
        setSourceUrl(trimmedUrl);
      } else if (!isObjectUrl) {
        setSourceUrl(currentUrl);
      }

      setSourceBlob(baseBlob);
      void recognize(baseBlob, runId);
    },
    [replaceObjectUrl, recognize]
  );

  const handleFile = useCallback(
    (file: File) => {
      if (engineState.kind !== 'ready') return;
      if (!ACCEPTED_IMAGE_TYPES.has(file.type)) {
        setError('仅支持 PNG、JPEG 和 WebP 图片格式。');
        return;
      }
      const previewUrl = URL.createObjectURL(file);
      const runId = beginTransition(previewUrl, true, file.name, null);
      void processNewBlob(file, runId, previewUrl, true);
    },
    [engineState, beginTransition, processNewBlob]
  );

  const handleSample = useCallback(
    async (sample: SampleItem) => {
      if (engineState.kind !== 'ready') return;
      const runId = beginTransition(sample.url, false, sample.title, sample.id);
      try {
        const res = await fetch(sample.url);
        if (!res.ok) throw new Error(`示例加载失败 (${res.status})`);
        const blob = await res.blob();
        if (runId !== runIdRef.current) return;
        const typed = blob.type ? blob : new Blob([blob], { type: 'image/png' });
        await processNewBlob(typed, runId, sample.url, false);
      } catch (err) {
        if (runId === runIdRef.current) {
          setIsRunning(false);
          setError(err instanceof Error ? err.message : '示例加载失败。');
        }
      }
    },
    [engineState, beginTransition, processNewBlob]
  );

  const handleConfirmCrop = useCallback(
    async (crop: CropRect) => {
      if (!sourceBlob || engineState.kind !== 'ready') return;
      const runId = ++runIdRef.current;
      setResult(null);
      setError(null);
      setCopied(false);
      setShowCandidate(false);
      setActiveCrop(crop);
      setIsCropping(false);
      setIsRunning(true);
      try {
        const croppedBlob = await cropImageBlob(sourceBlob, crop);
        if (runId !== runIdRef.current) return;
        revokeCroppedUrl();
        const nextUrl = URL.createObjectURL(croppedBlob);
        croppedUrlRef.current = nextUrl;
        setCroppedUrl(nextUrl);
        void recognize(croppedBlob, runId);
      } catch (err) {
        if (runId === runIdRef.current) {
          setIsRunning(false);
          setError(err instanceof Error ? err.message : '裁剪失败。');
        }
      }
    },
    [sourceBlob, engineState, recognize, revokeCroppedUrl]
  );

  const handleResetCrop = useCallback(() => {
    if (!sourceBlob || engineState.kind !== 'ready') return;
    const runId = ++runIdRef.current;
    revokeCroppedUrl();
    setResult(null);
    setCroppedUrl(null);
    setActiveCrop(null);
    setIsCropping(false);
    void recognize(sourceBlob, runId);
  }, [sourceBlob, engineState, recognize, revokeCroppedUrl]);

  useEffect(() => {
    const onPaste = (event: ClipboardEvent) => {
      const items = event.clipboardData?.items;
      if (!items) return;
      for (const item of items) {
        if (ACCEPTED_IMAGE_TYPES.has(item.type)) {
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
  const threshold = engineState.kind === 'ready' ? engineState.engine.config.threshold : 0;
  const hasContent = Boolean(error || sourceUrl || isRunning || result);

  return (
    <div className="page">
      <header className="header">
        <div className="brand">
          <h1>FeatherOCR</h1>
          {engineState.kind === 'ready' && (
            <span className="version-tag">v{engineState.engine.config.version}</span>
          )}
        </div>

        <nav className="header-nav">
          {engineState.kind === 'error' && (
            <span className="status-text error">加载失败</span>
          )}
          <a className="text-link" href="https://github.com/MR-Addict/featherocr">
            GitHub
          </a>
        </nav>
      </header>

      <main className="main">
        {engineState.kind === 'error' && (
          <div className="error-box">{engineState.message}</div>
        )}

        <section className={`workspace ${hasContent ? 'has-result' : ''}`}>
          <div
            className={`dropzone ${isDragging ? 'dragging' : ''} ${
              !isReady ? 'disabled' : ''
            } ${sourceUrl ? 'has-image' : ''} ${isCropping ? 'cropping' : ''}`}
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
            onClick={() => {
              if (isReady && !sourceUrl && !isCropping) fileInputRef.current?.click();
            }}
            role={sourceUrl ? undefined : 'button'}
            tabIndex={isReady && !sourceUrl ? 0 : -1}
            onKeyDown={(e) => {
              if (isReady && !sourceUrl && (e.key === 'Enter' || e.key === ' ')) {
                e.preventDefault();
                fileInputRef.current?.click();
              }
            }}
            aria-label={sourceUrl ? undefined : '上传、拖拽或粘贴图片'}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept="image/png,image/jpeg,image/webp"
              hidden
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) handleFile(file);
                e.target.value = '';
              }}
            />

            {sourceUrl ? (
              isCropping ? (
                <ImageCropper
                  src={sourceUrl}
                  initialCrop={activeCrop}
                  onConfirm={handleConfirmCrop}
                  onClear={handleResetCrop}
                  onCancel={() => setIsCropping(false)}
                />
              ) : (
                <div className="pane-inner">
                  <div className="pane-header">
                    <span className="pane-label">{activeCrop ? '裁剪预览' : '原图'}</span>
                    <div className="pane-actions">
                      <button
                        type="button"
                        className="icon-btn"
                        aria-label={activeCrop ? '重新裁剪' : '裁剪'}
                        title={activeCrop ? '重新裁剪' : '裁剪'}
                        onClick={() => setIsCropping(true)}
                      >
                        <CropIcon />
                      </button>
                      {activeCrop && (
                        <button
                          type="button"
                          className="icon-btn"
                          aria-label="还原原图"
                          title="还原原图"
                          onClick={handleResetCrop}
                        >
                          <ResetIcon />
                        </button>
                      )}
                      <button
                        type="button"
                        className="icon-btn"
                        aria-label="更换图片"
                        title="更换图片"
                        onClick={() => fileInputRef.current?.click()}
                      >
                        <ReplaceIcon />
                      </button>
                    </div>
                  </div>
                  <div
                    className="pane-stage"
                    onClick={() => fileInputRef.current?.click()}
                    title="点击更换图片"
                  >
                    <img src={croppedUrl || sourceUrl} alt={activeLabel || '待识别图片'} />
                  </div>
                </div>
              )
            ) : (
              <div className="dropzone-empty">
                {engineState.kind === 'loading' ? (
                  <>
                    <span className="spinner dropzone-spinner" aria-hidden="true" />
                    <p className="dropzone-title">模型加载中…</p>
                    <p className="dropzone-hint">首次打开需要下载，后续自动缓存</p>
                  </>
                ) : engineState.kind === 'error' ? (
                  <>
                    <p className="dropzone-title">模型加载失败</p>
                    <p className="dropzone-hint">请刷新页面重试</p>
                  </>
                ) : (
                  <>
                    <p className="dropzone-title">拖入、粘贴或点击选择图片</p>
                    <p className="dropzone-hint">PNG / JPEG / WebP · 浏览器本地离线识别</p>
                  </>
                )}
              </div>
            )}
          </div>

          {hasContent && (
            <div className="result-panel" aria-live="polite">
              <div className="pane-header">
                <span className="pane-label">
                  识别结果
                  {result && (
                    <span className={`result-badge status-${result.status}`}>
                      {STATUS_LABEL[result.status]}
                    </span>
                  )}
                </span>
                {result?.status === 'ok' && (
                  <div className="pane-actions">
                    <button
                      type="button"
                      className={`icon-btn ${copied ? 'copied' : ''}`}
                      onClick={() => void onCopy()}
                      aria-label={copied ? '已复制' : '复制结果'}
                      title={copied ? '已复制' : '复制结果'}
                    >
                      {copied ? <CheckIcon /> : <CopyIcon />}
                    </button>
                  </div>
                )}
              </div>

              {error && <div className="error-box">{error}</div>}

              {!result && isRunning && (
                <div className="result-body is-running">
                  <div className="output-area">
                    <p className="output-muted">识别中…</p>
                  </div>
                </div>
              )}

              {result && (
                <div className={`result-body ${isRunning ? 'is-running' : ''}`}>
                  <div className="output-area">
                    {result.status === 'ok' ? (
                      <code className="output-text">{result.text}</code>
                    ) : result.status === 'low_confidence' ? (
                      <div className="output-reject">
                        <p className="output-muted">
                          低于阈值 {threshold.toFixed(3)}，已拒识
                        </p>
                        <button
                          type="button"
                          className="candidate-toggle"
                          onClick={() => setShowCandidate((v) => !v)}
                        >
                          {showCandidate ? '隐藏候选' : '查看候选'}
                        </button>
                        {showCandidate && (
                          <code className="candidate-code">{result.candidate}</code>
                        )}
                      </div>
                    ) : (
                      <p className="output-muted">未识别到文字</p>
                    )}
                  </div>

                  <div className="meta-row">
                    <span>
                      置信度 {result.score.toFixed(3)} / {threshold.toFixed(3)}
                    </span>
                    <span>{result.elapsedMs.toFixed(1)} ms</span>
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

        <SampleGallery activeSampleId={activeSampleId} disabled={!isReady} onSelect={handleSample} />
      </main>

      <footer className="footer">
        <p>
          本地离线推理 · 0–9 A–Z a–z 区分大小写 · ONNX Runtime Web · 置信度仅用于拒识，关键场景请人工复核 ·{' '}
          <a className="text-link" href="./privacy.html">
            隐私政策
          </a>
        </p>
      </footer>
    </div>
  );
}
