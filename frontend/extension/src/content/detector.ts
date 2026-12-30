import {
  classifyConfidence,
  greedySelectPairs,
  scoreCouplingMeta,
  scoreImageMeta,
  scoreInputMeta,
  type ConfidenceTier,
  type ImageCandidateMeta,
  type ScoredPairIndex,
} from './scoring.ts';

export interface CaptchaPair {
  imageEl: HTMLElement;
  inputEl: HTMLInputElement;
  imageScore: number;
  inputScore: number;
  couplingScore: number;
  totalScore: number;
  tier: ConfidenceTier;
}

const IMAGE_QUERY = 'img, canvas, svg, [style*="background-image"]';
const ALLOWED_INPUT_TYPES = new Set(['text', 'search', '']);

function getAttrSignals(el: Element): string {
  const attrs = ['id', 'name', 'class', 'alt', 'title', 'placeholder', 'aria-label', 'onclick'];
  const parts = attrs.map((a) => el.getAttribute(a) ?? '');
  if (el instanceof HTMLImageElement) {
    parts.push(el.src.startsWith('data:') ? 'data-image' : el.src.slice(0, 220));
  }
  return parts.join(' ');
}

function getElementSignals(el: Element): string {
  const parts = [getAttrSignals(el)];
  // 很多老网站把验证码 <img> 包在 <a onclick="refresh()" title="点击刷新"> 中
  const parent = el.parentElement;
  if (parent && (parent.tagName === 'A' || parent.children.length === 1)) {
    parts.push(getAttrSignals(parent));
  }
  return parts.join(' ');
}

function getNearbyImageText(el: HTMLElement): string {
  const p1 = el.parentElement;
  const t1 = (p1?.innerText ?? '').trim();
  if (t1.length >= 2) return t1.slice(0, 100);
  const p2 = p1?.parentElement;
  return (p2?.innerText ?? '').trim().slice(0, 100);
}

function getLabelText(input: HTMLInputElement): string {
  const parts: string[] = [];
  if (input.labels && input.labels.length > 0) {
    for (let i = 0; i < input.labels.length; i++) {
      parts.push(input.labels[i].textContent ?? '');
    }
  }
  if (input.id) {
    const root = input.getRootNode() as Document | ShadowRoot;
    const label = root.querySelector?.(`label[for="${CSS.escape(input.id)}"]`);
    if (label?.textContent) parts.push(label.textContent);
  }
  // 兼容表格/表单组件库（无 for= 属性）：<td>验证码</td><td><input></td> 或 .el-form-item
  if (parts.join('').trim().length === 0) {
    const group = input.closest('tr, .el-form-item, .ant-form-item, .form-group, .form-item');
    if (group) {
      const labelEl = group.querySelector('label, th, td:first-child');
      if (labelEl?.textContent) {
        parts.push(labelEl.textContent.trim().slice(0, 40));
      }
    }
  }
  return parts.join(' ');
}

function isVisible(el: HTMLElement): { visible: boolean; rect: DOMRect } {
  const rect = el.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return { visible: false, rect };
  const style = getComputedStyle(el);
  const visible =
    style.display !== 'none' &&
    style.visibility !== 'hidden' &&
    parseFloat(style.opacity || '1') > 0.05;
  return { visible, rect };
}

function getAncestorDepth(a: Element, b: Element, maxDepth = 6): number | null {
  const ancestors = new Map<Element, number>();
  let cur: Element | null = a;
  for (let d = 0; cur && d <= maxDepth; d++) {
    ancestors.set(cur, d);
    cur = cur.parentElement;
  }
  cur = b;
  for (let d = 0; cur && d <= maxDepth; d++) {
    const hit = ancestors.get(cur);
    if (hit !== undefined) return hit + d;
    cur = cur.parentElement;
  }
  return null;
}

let cachedShadowRoots: Array<Document | ShadowRoot> | null = null;

export function invalidateRootCache(): void {
  cachedShadowRoots = null;
}

function collectRoots(root: Document | ShadowRoot): Array<Document | ShadowRoot> {
  if (root === document && cachedShadowRoots) {
    // 剔除已从 DOM 卸载的 ShadowRoot
    cachedShadowRoots = cachedShadowRoots.filter(
      (r) => r === document || (r instanceof ShadowRoot && r.host.isConnected)
    );
    return cachedShadowRoots;
  }
  const roots: Array<Document | ShadowRoot> = [root];
  const queue: Array<Document | ShadowRoot> = [root];
  while (queue.length > 0 && roots.length < 32) {
    const current = queue.shift()!;
    const all = current.querySelectorAll('*');
    for (let i = 0; i < all.length; i++) {
      const sr = (all[i] as HTMLElement).shadowRoot;
      if (sr) {
        roots.push(sr);
        queue.push(sr);
      }
    }
  }
  if (root === document) cachedShadowRoots = roots;
  return roots;
}

function resolveTagKind(el: HTMLElement): ImageCandidateMeta['tag'] | null {
  const tag = el.tagName.toLowerCase();
  if (tag === 'img') return 'img';
  if (tag === 'canvas') return 'canvas';
  if (tag === 'svg') return 'svg';
  const bg = getComputedStyle(el).backgroundImage;
  if (bg && bg !== 'none' && bg.includes('url(')) return 'bg';
  return null;
}

export function scoreImageCandidate(el: HTMLElement): number {
  if (el instanceof HTMLImageElement && (!el.complete || el.naturalWidth === 0)) {
    return -999;
  }
  const { visible, rect } = isVisible(el);
  if (!visible) return -999;
  const tag = resolveTagKind(el);
  if (!tag) return -999;
  const style = getComputedStyle(el);
  return scoreImageMeta({
    tag,
    rect,
    signals: getElementSignals(el),
    src: el instanceof HTMLImageElement ? el.currentSrc || el.src : undefined,
    cursorPointer: style.cursor === 'pointer' || el.parentElement?.tagName === 'A',
    nearbyText: getNearbyImageText(el),
  });
}

export function scoreInputCandidate(el: HTMLInputElement): number {
  if (el.disabled || el.readOnly) return -999;
  const t = (el.type || 'text').toLowerCase();
  if (!ALLOWED_INPUT_TYPES.has(t)) return -999;
  const { visible, rect } = isVisible(el);
  if (!visible) return -999;
  return scoreInputMeta({
    rect,
    signals: getElementSignals(el),
    labelText: getLabelText(el),
    maxLength: el.maxLength,
    autocomplete: el.autocomplete,
  });
}

export function findPendingCaptchaImages(root: Document = document): HTMLImageElement[] {
  const pending: HTMLImageElement[] = [];
  const imgs = root.querySelectorAll<HTMLImageElement>('img');
  for (let i = 0; i < imgs.length; i++) {
    const img = imgs[i];
    if (!img.complete) pending.push(img);
  }
  return pending;
}

export function findBestCaptchaPairs(root: Document = document): CaptchaPair[] {
  const roots = collectRoots(root);
  const imgs: Array<{ el: HTMLElement; score: number }> = [];
  const inputs: Array<{ el: HTMLInputElement; score: number }> = [];

  for (const r of roots) {
    const imgNodes = r.querySelectorAll<HTMLElement>(IMAGE_QUERY);
    for (let i = 0; i < imgNodes.length; i++) {
      const el = imgNodes[i];
      const score = scoreImageCandidate(el);
      if (score >= 15) imgs.push({ el, score });
    }
    const inputNodes = r.querySelectorAll<HTMLInputElement>('input');
    for (let i = 0; i < inputNodes.length; i++) {
      const el = inputNodes[i];
      const score = scoreInputCandidate(el);
      // 保留所有非负分输入框（排除用户名/密码/手机/短信/搜索等负分项）
      // 当它紧邻高分验证码图时也能正确配对
      if (score >= 0) inputs.push({ el, score });
    }
  }

  const candidates: ScoredPairIndex[] = [];
  for (let i = 0; i < imgs.length; i++) {
    const img = imgs[i];
    const formA = img.el.closest('form');
    const imgRect = img.el.getBoundingClientRect();
    for (let j = 0; j < inputs.length; j++) {
      const inp = inputs[j];
      const formB = inp.el.closest('form');
      const inputRect = inp.el.getBoundingClientRect();
      const couplingScore = scoreCouplingMeta({
        sameForm: Boolean(formA && formA === formB),
        differentForms: Boolean(formA && formB && formA !== formB),
        ancestorDepth: getAncestorDepth(img.el, inp.el, 6),
        imgRect,
        inputRect,
      });
      const totalScore = img.score + inp.score + couplingScore;
      candidates.push({
        imageIndex: i,
        inputIndex: j,
        breakdown: {
          imageScore: img.score,
          inputScore: inp.score,
          couplingScore,
          totalScore,
          tier: classifyConfidence(img.score, inp.score, totalScore, couplingScore),
        },
      });
    }
  }

  return greedySelectPairs(candidates).map((item) => ({
    imageEl: imgs[item.imageIndex].el,
    inputEl: inputs[item.inputIndex].el,
    imageScore: item.breakdown.imageScore,
    inputScore: item.breakdown.inputScore,
    couplingScore: item.breakdown.couplingScore,
    totalScore: item.breakdown.totalScore,
    tier: item.breakdown.tier,
  }));
}
