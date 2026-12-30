export const STRONG_RE =
  /captcha|vcode|verify[_-]?code|check[_-]?code|auth[_-]?code|sec[_-]?code|kaptcha|yzm|验证码|校验码|图形码/i;
export const WEAK_RE = /\b(code|verify|valid|rand|imgcode|pin)\b/i;
export const IMG_NEG_RE =
  /logo|avatar|icon|qr[_-]?code|\bqr\b|banner|poster|wechat|alipay|payment|emoji|badge/i;
export const INPUT_NEG_RE =
  /sms|mobile|phone|email|mail|otp|短信|手机|邮箱|搜索|search|user|account|pwd|pass/i;
export const REFRESH_HINT_RE =
  /看不清|换一张|换一个|点击刷新|refresh|reload|another|change/i;
export const DYNAMIC_SRC_RE = /[?&](r|rand|random|t|_t|timestamp|v)=\w+/i;

export type ConfidenceTier = 'high' | 'medium' | 'low';

export interface SimpleRect {
  left: number;
  top: number;
  right: number;
  bottom: number;
  width: number;
  height: number;
}

export interface ImageCandidateMeta {
  tag: 'img' | 'canvas' | 'svg' | 'bg';
  rect: SimpleRect;
  signals: string;
  src?: string;
  cursorPointer?: boolean;
  nearbyText?: string;
}

export interface InputCandidateMeta {
  rect: SimpleRect;
  signals: string;
  labelText?: string;
  maxLength: number;
  autocomplete?: string;
}

export interface CouplingMeta {
  sameForm: boolean;
  differentForms: boolean;
  ancestorDepth: number | null;
  imgRect: SimpleRect;
  inputRect: SimpleRect;
}

export interface PairScoreBreakdown {
  imageScore: number;
  inputScore: number;
  couplingScore: number;
  totalScore: number;
  tier: ConfidenceTier;
}

export function classifyConfidence(
  imageScore: number,
  inputScore: number,
  totalScore: number
): ConfidenceTier {
  if (totalScore >= 110 && imageScore >= 30 && inputScore >= 30) return 'high';
  if (totalScore >= 75) return 'medium';
  return 'low';
}

export function scoreImageMeta(meta: ImageCandidateMeta): number {
  const { width: w, height: h } = meta.rect;
  if (w < 40 || w > 320 || h < 18 || h > 110) return -999;
  const ratio = w / h;
  if (ratio < 1.1 || ratio > 7) return -999;

  let score = 0;
  if (STRONG_RE.test(meta.signals)) score += 45;
  else if (WEAK_RE.test(meta.signals)) score += 20;

  if (IMG_NEG_RE.test(meta.signals)) score -= 45;
  if (ratio >= 0.85 && ratio <= 1.2 && Math.max(w, h) >= 85) score -= 50;

  if (meta.tag === 'canvas') score += 15;
  if (meta.src) {
    if (/^(data:image|blob:)/i.test(meta.src)) score += 15;
    else if (DYNAMIC_SRC_RE.test(meta.src)) score += 12;
  }

  if (w >= 60 && w <= 220 && h >= 24 && h <= 70 && ratio >= 1.6 && ratio <= 4.8) {
    score += 15;
  }
  if (meta.cursorPointer) score += 5;

  if (meta.nearbyText && REFRESH_HINT_RE.test(meta.nearbyText.slice(0, 80))) {
    score += 20;
  }
  return score;
}

export function scoreInputMeta(meta: InputCandidateMeta): number {
  let score = 0;
  const combined = `${meta.signals} ${meta.labelText ?? ''}`;
  if (STRONG_RE.test(combined)) score += 45;
  else if (WEAK_RE.test(combined)) score += 20;
  if (INPUT_NEG_RE.test(combined)) score -= 50;

  if (meta.maxLength >= 3 && meta.maxLength <= 8) score += 15;
  if ((meta.autocomplete ?? '').toLowerCase() === 'off') score += 5;
  return score;
}

export function scoreCouplingMeta(meta: CouplingMeta): number {
  let score = 0;
  if (meta.sameForm) score += 20;
  else if (meta.differentForms) return -60;

  if (meta.ancestorDepth !== null) {
    if (meta.ancestorDepth <= 2) score += 20;
    else if (meta.ancestorDepth <= 4) score += 10;
  }

  const rImg = meta.imgRect;
  const rIn = meta.inputRect;
  const yCenterDiff = Math.abs(rImg.top + rImg.height / 2 - (rIn.top + rIn.height / 2));
  const xGap = Math.max(0, rImg.left - rIn.right, rIn.left - rImg.right);
  if (yCenterDiff <= 36 && xGap <= 180) {
    score += 30 - Math.min(20, Math.floor(xGap / 10));
  } else {
    const yGap = Math.max(0, rImg.top - rIn.bottom, rIn.top - rImg.bottom);
    const xOverlap = Math.min(rImg.right, rIn.right) - Math.max(rImg.left, rIn.left);
    if (yGap <= 60 && xOverlap > -20) score += 15;
  }
  return score;
}

export interface ScoredPairIndex {
  imageIndex: number;
  inputIndex: number;
  breakdown: PairScoreBreakdown;
}

export function greedySelectPairs(candidates: ScoredPairIndex[]): ScoredPairIndex[] {
  const sorted = [...candidates]
    .filter((c) => c.breakdown.totalScore >= 75)
    .sort((a, b) => b.breakdown.totalScore - a.breakdown.totalScore);
  const usedImages = new Set<number>();
  const usedInputs = new Set<number>();
  const chosen: ScoredPairIndex[] = [];
  for (const item of sorted) {
    if (usedImages.has(item.imageIndex) || usedInputs.has(item.inputIndex)) continue;
    usedImages.add(item.imageIndex);
    usedInputs.add(item.inputIndex);
    chosen.push(item);
  }
  return chosen;
}
