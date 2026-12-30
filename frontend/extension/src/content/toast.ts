let hostEl: HTMLDivElement | null = null;
let shadowRoot: ShadowRoot | null = null;
let hideTimer: number | null = null;

function ensureToastRoot(): ShadowRoot {
  if (shadowRoot && hostEl && document.documentElement.contains(hostEl)) {
    return shadowRoot;
  }
  hostEl = document.createElement('div');
  hostEl.id = 'featherocr-toast-host';
  hostEl.style.cssText = 'position:fixed;right:16px;bottom:16px;z-index:2147483647;pointer-events:none;';
  shadowRoot = hostEl.attachShadow({ mode: 'open' });
  const style = document.createElement('style');
  style.textContent = `
    .toast {
      pointer-events: auto;
      display: flex;
      align-items: center;
      gap: 10px;
      background: #18181b;
      color: #fafafa;
      font: 12px/1.4 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      padding: 8px 12px;
      border-radius: 10px;
      box-shadow: 0 8px 24px rgba(0, 0, 0, 0.22);
      max-width: 320px;
    }
    .toast.warn { background: #92400e; }
    .toast.err { background: #991b1b; }
    .text { word-break: break-all; }
    .code {
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-weight: 600;
      letter-spacing: 0.04em;
      color: #5eead4;
    }
    button {
      border: 1px solid rgba(255,255,255,0.22);
      background: transparent;
      color: #fff;
      font: inherit;
      font-size: 11px;
      padding: 2px 7px;
      border-radius: 6px;
      cursor: pointer;
      white-space: nowrap;
    }
    button:hover { background: rgba(255,255,255,0.14); }
  `;
  shadowRoot.appendChild(style);
  document.documentElement.appendChild(hostEl);
  return shadowRoot;
}

export interface ToastOptions {
  kind?: 'info' | 'warn' | 'err';
  code?: string;
  actionLabel?: string;
  onAction?: () => void;
  durationMs?: number;
}

export function showToast(message: string, options: ToastOptions = {}): void {
  const root = ensureToastRoot();
  const prev = root.querySelector('.toast');
  if (prev) prev.remove();
  if (hideTimer !== null) {
    window.clearTimeout(hideTimer);
    hideTimer = null;
  }

  const box = document.createElement('div');
  box.className = `toast ${options.kind ?? 'info'}`;

  const span = document.createElement('span');
  span.className = 'text';
  span.textContent = message;
  if (options.code) {
    const code = document.createElement('span');
    code.className = 'code';
    code.textContent = ` ${options.code}`;
    span.appendChild(code);
  }
  box.appendChild(span);

  if (options.actionLabel && options.onAction) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.textContent = options.actionLabel;
    btn.addEventListener('click', () => {
      box.remove();
      options.onAction?.();
    });
    box.appendChild(btn);
  }

  root.appendChild(box);
  const duration = options.durationMs ?? 3200;
  if (duration > 0) {
    hideTimer = window.setTimeout(() => {
      box.remove();
      hideTimer = null;
    }, duration);
  }
}
