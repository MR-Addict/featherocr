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

function getElementSignals(el: Element): string {
  const attrs = ['id', 'name', 'class', 'alt', 'title', 'placeholder', 'aria-label'];
  const parts = attrs.map((a) => el.getAttribute(a) ?? '');
  if (el instanceof HTMLImageElement) {
    parts.push(el.src.startsWith('data:') ? 'data-image' : el.src.slice(0, 200));
  }
  return parts.join(' ');
}

function getLabelText(input: HTMLInputElement): string {
  if (input.labels && input.labels.length > 0) {
    return Array.from(input.labels)
      .map((l) => l.textContent ?? '')
      .join(' ');
  }
  if (input.id) {
    const root = input.getRootNode() as Document | ShadowRoot;
    const label = root.querySelector?.(`label[for="${CSS.escape(input.id)}"]`);
    if (label?.textContent) return label.textContent;
  }
  return '';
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

function collectRoots(root: Document | ShadowRoot): Array<Document | ShadowRoot> {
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
  const { visible, rect } = isVisible(el);
  if (!visible) return -999;
  const tag = resolveTagKind(el);
  if (!tag) return -999;
  if (el instanceof HTMLImageElement && (!el.complete || el.naturalWidth === 0)) {
    return -999;
  }
  const style = getComputedStyle(el);
  return scoreImageMeta({
    tag,
    rect,
    signals: getElementSignals(el),
    src: el instanceof HTMLImageElement ? el.currentSrc || el.src : undefined,
    cursorPointer: style.cursor === 'pointer',
    nearbyText: (el.parentElement?.innerText ?? '').slice(0, 80),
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
      if (score >= 15) inputs.push({ el, score });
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
          tier: classifyConfidence(img.score, inp.score, totalScore),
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
