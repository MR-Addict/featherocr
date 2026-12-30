import type { ElementSelector, SiteCaptchaRule } from '../shared/rules.ts';
import {
  extractStableSrcPattern,
  filterSemanticClasses,
  isStableId,
} from './selector.ts';

type PickerState = 'IDLE' | 'PICKING_IMAGE' | 'PICKING_INPUT' | 'VERIFYING';

export interface PickerCallbacks {
  onVerifyImage: (imageEl: HTMLElement, inputEl?: HTMLInputElement) => Promise<string | null>;
  onSaveRule: (rule: SiteCaptchaRule) => Promise<void>;
}

function isUniqueSelector(root: Document | ShadowRoot, selector: string): boolean {
  try {
    return root.querySelectorAll(selector).length === 1;
  } catch {
    return false;
  }
}

function escapeAttr(value: string): string {
  return value.replace(/\\/g, '\\\\').replace(/"/g, '\\"');
}

function buildShortPath(root: Document | ShadowRoot, el: Element): string {
  const segments: string[] = [];
  let cur: Element | null = el;
  for (let depth = 0; cur && depth < 4; depth++) {
    const tag = cur.tagName.toLowerCase();
    if (cur.id && isStableId(cur.id)) {
      segments.unshift(`#${CSS.escape(cur.id)}`);
      break;
    }
    const testId = cur.getAttribute('data-testid');
    if (testId) {
      segments.unshift(`${tag}[data-testid="${escapeAttr(testId)}"]`);
      break;
    }
    if (tag === 'form') {
      const name = cur.getAttribute('name');
      segments.unshift(name ? `form[name="${escapeAttr(name)}"]` : 'form');
      break;
    }
    const parent: HTMLElement | null = cur.parentElement;
    if (!parent) {
      segments.unshift(tag);
      break;
    }
    const siblings = Array.from(parent.children).filter((s) => s.tagName === cur!.tagName);
    const index = siblings.indexOf(cur) + 1;
    segments.unshift(siblings.length > 1 ? `${tag}:nth-of-type(${index})` : tag);
    cur = parent;
  }
  const candidate = segments.join(' > ');
  return isUniqueSelector(root, candidate) ? candidate : segments.slice(-4).join(' > ');
}

function generateSelectorsInRoot(root: Document | ShadowRoot, el: Element): string[] {
  const candidates: string[] = [];
  const tag = el.tagName.toLowerCase();

  // 1. 稳定语义 id
  if (el.id && isStableId(el.id)) {
    const sel = `#${CSS.escape(el.id)}`;
    if (isUniqueSelector(root, sel)) candidates.push(sel);
  }

  // 2. 稳定语义属性
  const attrOrder =
    el instanceof HTMLInputElement
      ? ['name', 'data-testid', 'placeholder', 'aria-label']
      : ['data-testid', 'name', 'alt', 'title', 'aria-label'];
  for (const attr of attrOrder) {
    const val = el.getAttribute(attr);
    if (!val || val.length > 60) continue;
    const sel = `${tag}[${attr}="${escapeAttr(val)}"]`;
    if (isUniqueSelector(root, sel) && !candidates.includes(sel)) {
      candidates.push(sel);
    }
  }

  if (el instanceof HTMLImageElement) {
    const srcPattern = extractStableSrcPattern(el.getAttribute('src') || el.src);
    if (srcPattern) {
      const sel = `img[src*="${escapeAttr(srcPattern)}"]`;
      if (isUniqueSelector(root, sel) && !candidates.includes(sel)) {
        candidates.push(sel);
      }
    }
  }

  // 3. 语义类名组合
  const semanticClasses = filterSemanticClasses(el.classList);
  if (semanticClasses.length > 0) {
    const sel = `${tag}.${semanticClasses.slice(0, 2).map((c) => CSS.escape(c)).join('.')}`;
    if (isUniqueSelector(root, sel) && !candidates.includes(sel)) {
      candidates.push(sel);
    }
  }

  // 4. 锚点短路径回退
  const pathSel = buildShortPath(root, el);
  if (!candidates.includes(pathSel)) {
    candidates.push(pathSel);
  }

  return candidates;
}

export function buildElementSelector(el: Element): ElementSelector {
  const shadowHostPath: string[] = [];
  let rootNode = el.getRootNode();
  let curRoot: Document | ShadowRoot = rootNode instanceof ShadowRoot ? rootNode : document;
  const localSelectors = generateSelectorsInRoot(curRoot, el);

  while (rootNode instanceof ShadowRoot) {
    const host = rootNode.host;
    const hostRoot = host.getRootNode();
    const parentRoot: Document | ShadowRoot = hostRoot instanceof ShadowRoot ? hostRoot : document;
    const hostCandidates = generateSelectorsInRoot(parentRoot, host);
    shadowHostPath.unshift(hostCandidates[0]);
    rootNode = hostRoot;
  }

  return {
    primary: localSelectors[0],
    fallbacks: localSelectors.slice(1),
    ...(shadowHostPath.length > 0 ? { shadowHostPath } : {}),
  };
}

export function queryByElementSelector<T extends Element = Element>(
  selector: ElementSelector
): T | null {
  let root: Document | ShadowRoot = document;
  if (selector.shadowHostPath) {
    for (const hostSel of selector.shadowHostPath) {
      const host: Element | null = root.querySelector(hostSel);
      if (!host || !host.shadowRoot) return null;
      root = host.shadowRoot;
    }
  }
  const all = [selector.primary, ...selector.fallbacks];
  for (const sel of all) {
    try {
      const found = root.querySelector<T>(sel);
      if (found) return found;
    } catch {
      // Skip invalid fallback selector.
    }
  }
  return null;
}

export class CaptchaPicker {
  private state: PickerState = 'IDLE';
  private hostEl: HTMLDivElement | null = null;
  private shadow: ShadowRoot | null = null;
  private hoverBox: HTMLDivElement | null = null;
  private lockedBox: HTMLDivElement | null = null;
  private barEl: HTMLDivElement | null = null;
  private hoveredEl: HTMLElement | null = null;
  private selectedImage: HTMLElement | null = null;
  private selectedInput: HTMLInputElement | null = null;
  private previewText: string | null = null;
  private callbacks: PickerCallbacks;

  constructor(callbacks: PickerCallbacks) {
    this.callbacks = callbacks;
  }

  start(): void {
    if (this.state !== 'IDLE') this.stop();
    this.selectedImage = null;
    this.selectedInput = null;
    this.previewText = null;
    this.state = 'PICKING_IMAGE';
    this.mountOverlay();
    this.bindEvents();
    this.renderBar();
  }

  stop(): void {
    this.state = 'IDLE';
    this.unbindEvents();
    this.hostEl?.remove();
    this.hostEl = null;
    this.shadow = null;
    this.hoverBox = null;
    this.lockedBox = null;
    this.barEl = null;
    this.hoveredEl = null;
  }

  private mountOverlay(): void {
    this.hostEl = document.createElement('div');
    this.hostEl.id = 'featherocr-picker-host';
    this.hostEl.style.cssText =
      'position:fixed;inset:0;pointer-events:none;z-index:2147483647;';
    this.shadow = this.hostEl.attachShadow({ mode: 'open' });
    const style = document.createElement('style');
    style.textContent = `
      .box {
        position: fixed;
        pointer-events: none;
        box-sizing: border-box;
        border: 2px solid #0d9488;
        background: rgba(13, 148, 136, 0.14);
        border-radius: 4px;
        display: none;
      }
      .box.locked {
        border-style: dashed;
        border-color: #0284c7;
        background: rgba(2, 132, 199, 0.10);
      }
      .tag {
        position: absolute;
        left: -2px;
        top: -22px;
        background: #0d9488;
        color: #fff;
        font: 11px/1.2 -apple-system, BlinkMacSystemFont, sans-serif;
        padding: 3px 6px;
        border-radius: 4px;
        white-space: nowrap;
      }
      .bar {
        position: fixed;
        top: 14px;
        left: 50%;
        transform: translateX(-50%);
        pointer-events: auto;
        display: flex;
        align-items: center;
        gap: 10px;
        background: #18181b;
        color: #fafafa;
        font: 12px/1.4 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        padding: 9px 14px;
        border-radius: 10px;
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.3);
        max-width: min(92vw, 640px);
      }
      .bar strong { color: #5eead4; font-family: ui-monospace, Menlo, monospace; }
      button {
        border: 1px solid rgba(255,255,255,0.22);
        background: rgba(255,255,255,0.08);
        color: #fff;
        font: inherit;
        font-size: 12px;
        padding: 3px 9px;
        border-radius: 6px;
        cursor: pointer;
        white-space: nowrap;
      }
      button.primary { background: #0d9488; border-color: #0d9488; }
      button:hover { filter: brightness(1.1); }
    `;
    this.hoverBox = document.createElement('div');
    this.hoverBox.className = 'box';
    this.lockedBox = document.createElement('div');
    this.lockedBox.className = 'box locked';
    this.barEl = document.createElement('div');
    this.barEl.className = 'bar';
    this.shadow.append(style, this.hoverBox, this.lockedBox, this.barEl);
    document.documentElement.appendChild(this.hostEl);
  }

  private renderBar(): void {
    if (!this.barEl) return;
    this.barEl.replaceChildren();
    const label = document.createElement('span');

    if (this.state === 'PICKING_IMAGE') {
      label.textContent = '第 1/2 步：点击验证码图片（↑/↓ 或滚轮切换层级，Esc 退出）';
      this.barEl.append(label, this.makeBtn('取消', () => this.stop()));
    } else if (this.state === 'PICKING_INPUT') {
      label.textContent = '第 2/2 步：点击对应输入框（按 Enter 可仅识别不回填）';
      this.barEl.append(
        label,
        this.makeBtn('重选图片', () => {
          this.selectedImage = null;
          this.updateBox(this.lockedBox, null);
          this.state = 'PICKING_IMAGE';
          this.renderBar();
        }),
        this.makeBtn('取消', () => this.stop())
      );
    } else if (this.state === 'VERIFYING') {
      label.textContent = this.previewText ? '试识别结果：' : '试识别未读出文字，是否仍保存该规则？';
      if (this.previewText) {
        const strong = document.createElement('strong');
        strong.textContent = this.previewText;
        label.appendChild(strong);
      }
      this.barEl.append(
        label,
        this.makeBtn('确认保存', () => void this.confirmSave(), true),
        this.makeBtn('重选', () => {
          this.selectedImage = null;
          this.selectedInput = null;
          this.previewText = null;
          this.updateBox(this.lockedBox, null);
          this.state = 'PICKING_IMAGE';
          this.renderBar();
        }),
        this.makeBtn('退出', () => this.stop())
      );
    }
  }

  private makeBtn(text: string, onClick: () => void, primary = false): HTMLButtonElement {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.textContent = text;
    if (primary) btn.className = 'primary';
    btn.addEventListener('click', (e) => {
      e.preventDefault();
      e.stopPropagation();
      onClick();
    });
    return btn;
  }

  private updateBox(box: HTMLDivElement | null, el: HTMLElement | null): void {
    if (!box) return;
    if (!el) {
      box.style.display = 'none';
      return;
    }
    const rect = el.getBoundingClientRect();
    box.style.display = 'block';
    box.style.left = `${rect.left}px`;
    box.style.top = `${rect.top}px`;
    box.style.width = `${rect.width}px`;
    box.style.height = `${rect.height}px`;
    let tag = box.querySelector('.tag');
    if (!tag) {
      tag = document.createElement('div');
      tag.className = 'tag';
      box.appendChild(tag);
    }
    tag.textContent = `${el.tagName.toLowerCase()} · ${Math.round(rect.width)}×${Math.round(rect.height)}`;
  }

  private deepElementFromPoint(x: number, y: number): HTMLElement | null {
    const prevPointer = this.hostEl?.style.pointerEvents;
    if (this.hostEl) this.hostEl.style.pointerEvents = 'none';
    let el = document.elementFromPoint(x, y) as HTMLElement | null;
    if (this.hostEl && prevPointer !== undefined) {
      this.hostEl.style.pointerEvents = prevPointer;
    }
    while (el && el.shadowRoot && el !== this.hostEl) {
      const inner = el.shadowRoot.elementFromPoint(x, y) as HTMLElement | null;
      if (!inner || inner === el) break;
      el = inner;
    }
    if (!el || el === this.hostEl) return null;

    // 透明遮罩探测：若命中非 img/canvas 容器且内部存在唯一验证码候选图，优先穿透指向它
    if (
      this.state === 'PICKING_IMAGE' &&
      !(el instanceof HTMLImageElement) &&
      !(el instanceof HTMLCanvasElement)
    ) {
      const media = el.querySelectorAll<HTMLElement>('img, canvas');
      if (media.length === 1) {
        return media[0];
      }
    }
    return el;
  }

  private onMouseMove = (e: MouseEvent): void => {
    if (this.state !== 'PICKING_IMAGE' && this.state !== 'PICKING_INPUT') return;
    const el = this.deepElementFromPoint(e.clientX, e.clientY);
    if (!el) return;
    this.hoveredEl = el;
    this.updateBox(this.hoverBox, el);
  };

  private onClick = (e: MouseEvent): void => {
    if (this.state !== 'PICKING_IMAGE' && this.state !== 'PICKING_INPUT') return;
    const path = e.composedPath();
    if (this.hostEl && path.includes(this.hostEl)) return;

    e.preventDefault();
    e.stopPropagation();

    const target = this.hoveredEl ?? this.deepElementFromPoint(e.clientX, e.clientY);
    if (!target) return;

    if (this.state === 'PICKING_IMAGE') {
      this.selectedImage = target;
      this.updateBox(this.lockedBox, target);
      this.state = 'PICKING_INPUT';
      this.renderBar();
      return;
    }

    if (this.state === 'PICKING_INPUT') {
      if (target instanceof HTMLInputElement || target instanceof HTMLTextAreaElement) {
        this.selectedInput = target as HTMLInputElement;
        void this.enterVerifying();
      }
    }
  };

  private onKeyDown = (e: KeyboardEvent): void => {
    if (this.state === 'IDLE') return;
    if (e.key === 'Escape') {
      e.preventDefault();
      e.stopPropagation();
      this.stop();
      return;
    }
    if (this.state === 'PICKING_INPUT' && e.key === 'Enter' && this.selectedImage) {
      e.preventDefault();
      e.stopPropagation();
      this.selectedInput = null;
      void this.enterVerifying();
      return;
    }
    if (
      (this.state === 'PICKING_IMAGE' || this.state === 'PICKING_INPUT') &&
      this.hoveredEl
    ) {
      if (e.key === 'ArrowUp' && this.hoveredEl.parentElement) {
        e.preventDefault();
        this.hoveredEl = this.hoveredEl.parentElement;
        this.updateBox(this.hoverBox, this.hoveredEl);
      } else if (e.key === 'ArrowDown' && this.hoveredEl.firstElementChild instanceof HTMLElement) {
        e.preventDefault();
        this.hoveredEl = this.hoveredEl.firstElementChild;
        this.updateBox(this.hoverBox, this.hoveredEl);
      }
    }
  };

  private onWheel = (e: WheelEvent): void => {
    if (this.state !== 'PICKING_IMAGE' && this.state !== 'PICKING_INPUT') return;
    if (!this.hoveredEl) return;
    if (e.deltaY < 0 && this.hoveredEl.parentElement) {
      e.preventDefault();
      this.hoveredEl = this.hoveredEl.parentElement;
      this.updateBox(this.hoverBox, this.hoveredEl);
    } else if (e.deltaY > 0 && this.hoveredEl.firstElementChild instanceof HTMLElement) {
      e.preventDefault();
      this.hoveredEl = this.hoveredEl.firstElementChild;
      this.updateBox(this.hoverBox, this.hoveredEl);
    }
  };

  private async enterVerifying(): Promise<void> {
    if (!this.selectedImage) return;
    this.state = 'VERIFYING';
    this.updateBox(this.hoverBox, null);
    this.previewText = null;
    if (this.barEl) {
      this.barEl.textContent = '正在调用本地 FeatherOCR 试识别…';
    }
    try {
      this.previewText = await this.callbacks.onVerifyImage(
        this.selectedImage,
        this.selectedInput ?? undefined
      );
    } catch {
      this.previewText = null;
    }
    this.renderBar();
  }

  private async confirmSave(): Promise<void> {
    if (!this.selectedImage) return;
    const rule: SiteCaptchaRule = {
      id: `${location.origin}:${Date.now()}`,
      origin: location.origin,
      pathPattern: location.pathname,
      matchHashRoute: Boolean(location.hash && location.hash.startsWith('#/')),
      enabled: true,
      image: buildElementSelector(this.selectedImage),
      ...(this.selectedInput ? { input: buildElementSelector(this.selectedInput) } : {}),
      updatedAt: Date.now(),
    };
    await this.callbacks.onSaveRule(rule);
    this.stop();
  }

  private bindEvents(): void {
    window.addEventListener('mousemove', this.onMouseMove, { capture: true });
    window.addEventListener('click', this.onClick, { capture: true });
    window.addEventListener('keydown', this.onKeyDown, { capture: true });
    window.addEventListener('wheel', this.onWheel, { capture: true, passive: false });
  }

  private unbindEvents(): void {
    window.removeEventListener('mousemove', this.onMouseMove, { capture: true });
    window.removeEventListener('click', this.onClick, { capture: true });
    window.removeEventListener('keydown', this.onKeyDown, { capture: true });
    window.removeEventListener('wheel', this.onWheel, { capture: true });
  }
}
