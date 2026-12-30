import { useCallback, useEffect, useRef, useState } from 'react';
import { ImageCropper } from './components/ImageCropper';
import { LangToggle } from './components/LangToggle';
import { SampleGallery } from './components/SampleGallery';
import { loadOcrEngine, type OcrEngine } from '@featherocr/common/ocr/engine';
import { cropImageBlob, trimImageBlob } from '@featherocr/common/ocr/image';
import type { CropRect, OcrResult } from '@featherocr/common/ocr/types';
import { getWebMessages, useLocale, type WebMessages } from './i18n';
import type { SampleItem } from './samples';

type UiError =
  | { kind: 'key'; key: 'loadFailed' | 'recognizeFailed' | 'unsupportedFormat' | 'sampleLoadFailed' | 'cropFailed' }
  | { kind: 'sampleStatus'; status: number }
  | { kind: 'raw'; message: string };

function formatUiError(err: UiError, msg: WebMessages): string {
  if (err.kind === 'raw') return err.message;
  if (err.kind === 'sampleStatus') return msg.sampleLoadStatus(err.status);
  return msg[err.key];
}

type EngineState =
  | { kind: 'loading' }
  | { kind: 'ready'; engine: OcrEngine }
  | { kind: 'error'; error: UiError };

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
  const { locale, cycle: cycleLocale, toggleLabel, toggleTitle } = useLocale();
  const msg = getWebMessages(locale);
  const statusLabel: Record<OcrResult['status'], string> = {
    ok: msg.statusOk,
    low_confidence: msg.statusLow,
    empty: msg.statusEmpty,
  };
  const [engineState, setEngineState] = useState<EngineState>({ kind: 'loading' });
  const [sourceBlob, setSourceBlob] = useState<Blob | null>(null);
  const [sourceUrl, setSourceUrl] = useState<string | null>(null);
  const [croppedUrl, setCroppedUrl] = useState<string | null>(null);
  const [activeCrop, setActiveCrop] = useState<CropRect | null>(null);
  const [isCropping, setIsCropping] = useState(false);
  const [activeLabel, setActiveLabel] = useState<string>('');
  const [activeSampleId, setActiveSampleId] = useState<string | null>(null);
  const [result, setResult] = useState<OcrResult | null>(null);
  const [error, setError] = useState<UiError | null>(null);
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
            error: err instanceof Error ? { kind: 'raw', message: err.message } : { kind: 'key', key: 'loadFailed' },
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
          setError(err instanceof Error ? { kind: 'raw', message: err.message } : { kind: 'key', key: 'recognizeFailed' });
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
          setError(err instanceof Error ? { kind: 'raw', message: err.message } : { kind: 'key', key: 'recognizeFailed' });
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
        setError({ kind: 'key', key: 'unsupportedFormat' });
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
        if (!res.ok) {
          if (runId === runIdRef.current) {
            setIsRunning(false);
            setError({ kind: 'sampleStatus', status: res.status });
          }
          return;
        }
        const blob = await res.blob();
        if (runId !== runIdRef.current) return;
        const typed = blob.type ? blob : new Blob([blob], { type: 'image/png' });
        await processNewBlob(typed, runId, sample.url, false);
      } catch (err) {
        if (runId === runIdRef.current) {
          setIsRunning(false);
          setError(err instanceof Error ? { kind: 'raw', message: err.message } : { kind: 'key', key: 'sampleLoadFailed' });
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
          setError(err instanceof Error ? { kind: 'raw', message: err.message } : { kind: 'key', key: 'cropFailed' });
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
            <span className="status-text error">{msg.loadFailedShort}</span>
          )}
          <a className="text-link" href="https://github.com/MR-Addict/featherocr">
            GitHub
          </a>
          <LangToggle label={toggleLabel} title={toggleTitle} onClick={cycleLocale} />
        </nav>
      </header>

      <main className="main">
        {engineState.kind === 'error' && (
          <div className="error-box">{formatUiError(engineState.error, msg)}</div>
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
            aria-label={sourceUrl ? undefined : msg.uploadAria}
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
                  msg={msg}
                  onConfirm={handleConfirmCrop}
                  onClear={handleResetCrop}
                  onCancel={() => setIsCropping(false)}
                />
              ) : (
                <div className="pane-inner">
                  <div className="pane-header">
                    <span className="pane-label">{activeCrop ? msg.cropPreview : msg.originalImage}</span>
                    <div className="pane-actions">
                      <button
                        type="button"
                        className="icon-btn"
                        aria-label={activeCrop ? msg.recrop : msg.crop}
                        title={activeCrop ? msg.recrop : msg.crop}
                        onClick={() => setIsCropping(true)}
                      >
                        <CropIcon />
                      </button>
                      {activeCrop && (
                        <button
                          type="button"
                          className="icon-btn"
                          aria-label={msg.restoreOriginal}
                          title={msg.restoreOriginal}
                          onClick={handleResetCrop}
                        >
                          <ResetIcon />
                        </button>
                      )}
                      <button
                        type="button"
                        className="icon-btn"
                        aria-label={msg.replaceImage}
                        title={msg.replaceImage}
                        onClick={() => fileInputRef.current?.click()}
                      >
                        <ReplaceIcon />
                      </button>
                    </div>
                  </div>
                  <div
                    className="pane-stage"
                    onClick={() => fileInputRef.current?.click()}
                    title={msg.clickReplace}
                  >
                    <img src={croppedUrl || sourceUrl} alt={activeLabel || msg.pendingAlt} />
                  </div>
                </div>
              )
            ) : (
              <div className="dropzone-empty">
                {engineState.kind === 'loading' ? (
                  <>
                    <span className="spinner dropzone-spinner" aria-hidden="true" />
                    <p className="dropzone-title">{msg.modelLoading}</p>
                    <p className="dropzone-hint">{msg.modelLoadingHint}</p>
                  </>
                ) : engineState.kind === 'error' ? (
                  <>
                    <p className="dropzone-title">{msg.loadFailedShort}</p>
                    <p className="dropzone-hint">{msg.refreshRetry}</p>
                  </>
                ) : (
                  <>
                    <p className="dropzone-title">{msg.dropTitle}</p>
                    <p className="dropzone-hint">{msg.dropHint}</p>
                  </>
                )}
              </div>
            )}
          </div>

          {hasContent && (
            <div className="result-panel" aria-live="polite">
              <div className="pane-header">
                <span className="pane-label">
                  {msg.resultTitle}
                  {result && (
                    <span className={`result-badge status-${result.status}`}>
                      {statusLabel[result.status]}
                    </span>
                  )}
                </span>
                {result?.status === 'ok' && (
                  <div className="pane-actions">
                    <button
                      type="button"
                      className={`icon-btn ${copied ? 'copied' : ''}`}
                      onClick={() => void onCopy()}
                      aria-label={copied ? msg.copied : msg.copyResult}
                      title={copied ? msg.copied : msg.copyResult}
                    >
                      {copied ? <CheckIcon /> : <CopyIcon />}
                    </button>
                  </div>
                )}
              </div>

              {error && <div className="error-box">{formatUiError(error, msg)}</div>}

              {!result && isRunning && (
                <div className="result-body is-running">
                  <div className="output-area">
                    <p className="output-muted">{msg.recognizing}</p>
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
                          {msg.belowThreshold(threshold.toFixed(3))}
                        </p>
                        <button
                          type="button"
                          className="candidate-toggle"
                          onClick={() => setShowCandidate((v) => !v)}
                        >
                          {showCandidate ? msg.hideCandidate : msg.showCandidate}
                        </button>
                        {showCandidate && (
                          <code className="candidate-code">{result.candidate}</code>
                        )}
                      </div>
                    ) : (
                      <p className="output-muted">{msg.noText}</p>
                    )}
                  </div>

                  <div className="meta-row">
                    <span>
                      {msg.confidence(result.score.toFixed(3), threshold.toFixed(3))}
                    </span>
                    <span>{result.elapsedMs.toFixed(1)} ms</span>
                    <span>
                      {result.sourceWidth}×{result.sourceHeight} →{' '}
                      {result.resizedWidth > 0 ? `${result.resizedWidth}×${result.inputHeight}` : msg.skipped}
                    </span>
                  </div>
                </div>
              )}
            </div>
          )}
        </section>

        <SampleGallery activeSampleId={activeSampleId} disabled={!isReady} msg={msg} onSelect={handleSample} />
      </main>

      <footer className="footer">
        <p>
          {msg.footerNote} ·{' '}
          <a className="text-link" href="./privacy.html">
            {msg.privacyLink}
          </a>
        </p>
      </footer>
    </div>
  );
}
