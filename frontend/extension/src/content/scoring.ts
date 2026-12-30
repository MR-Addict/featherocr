export const STRONG_RE =
  /captcha|vcode|verify[_-]?code|check[_-]?code|auth[_-]?code|sec[_-]?code|security[_-]?code|validate[_-]?code|safe[_-]?code|ver[_-]?code|kaptcha|securimage|botdetect|yzm|验证码|校验码|图形码|图片验证|验证码图|认证码|附加码|动态码|随机码/i;
export const WEAK_RE =
  /(?:^|[^a-z])(code|verify|valid|validate|rand|imgcode|codeimg|authimg|verifyimg|yzmimg|pin|check)(?:[^a-z]|$)|randcode|img_?code|code_?img|auth_?img|verify_?img|yzm_?img|captcha_?img|j_captcha/i;
export const IMG_NEG_RE =
  /logo|avatar|icon|qr[_-]?code|\bqr\b|banner|poster|wechat|alipay|payment|emoji|badge|thumb/i;
export const INPUT_NEG_RE =
  /sms|mobile|phone|email|mail|otp|短信|手机|邮箱|搜索|search|\buser(name)?\b|\baccount\b|\bpwd\b|\bpass(word)?\b|用户名|账号|密码|手机号/i;
export const REFRESH_HINT_RE =
  /看不清|换一张|换一个|点击刷新|换一换|切换|重绘|refresh|reload|another|change|different image/i;
export const DYNAMIC_SRC_RE =
  /[?&](r|rand|random|t|_t|ts|timestamp|v|s|id)=\w+|\?\d*\.?\d+$|\.(php|jsp|ashx|aspx|do|action)(\?|$)|get(verify)?code|create(image|code)|drawcode|checkcode|vercode/i;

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
  totalScore: number,
  couplingScore = 0
): ConfidenceTier {
  if (totalScore >= 100 && imageScore >= 30 && inputScore >= 20) return 'high';
  // 图片特征极强且紧邻一个干净的普通输入框（无负向干扰词、无 placeholder/name 的常见老站点）
  if (imageScore >= 55 && inputScore >= 0 && couplingScore >= 40 && totalScore >= 100) {
    return 'high';
  }
  if (totalScore >= 75) return 'medium';
  return 'low';
}

export function scoreImageMeta(meta: ImageCandidateMeta): number {
  const { width: w, height: h } = meta.rect;
  if (w < 36 || w > 380 || h < 16 || h > 120) return -999;
  const ratio = w / h;
  if (ratio < 1.1 || ratio > 7.5) return -999;

  let score = 0;
  if (STRONG_RE.test(meta.signals)) score += 45;
  else if (WEAK_RE.test(meta.signals)) score += 25;

  if (IMG_NEG_RE.test(meta.signals)) score -= 45;
  if (ratio >= 0.85 && ratio <= 1.2 && Math.max(w, h) >= 85) score -= 50;

  if (meta.tag === 'canvas') score += 15;
  if (meta.src) {
    if (/^(data:image|blob:)/i.test(meta.src)) score += 15;
    else if (DYNAMIC_SRC_RE.test(meta.src)) score += 15;
  }

  if (w >= 56 && w <= 260 && h >= 22 && h <= 85 && ratio >= 1.4 && ratio <= 5.5) {
    score += 15;
  }
  if (meta.cursorPointer) score += 5;

  if (meta.nearbyText && REFRESH_HINT_RE.test(meta.nearbyText.slice(0, 100))) {
    score += 20;
  }
  return score;
}

export function scoreInputMeta(meta: InputCandidateMeta): number {
  let score = 0;
  const combined = `${meta.signals} ${meta.labelText ?? ''}`;
  if (STRONG_RE.test(combined)) score += 45;
  else if (WEAK_RE.test(combined)) score += 25;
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
    else if (meta.ancestorDepth <= 4) score += 12;
  }

  const rImg = meta.imgRect;
  const rIn = meta.inputRect;
  const yCenterDiff = Math.abs(rImg.top + rImg.height / 2 - (rIn.top + rIn.height / 2));
  const xGap = Math.max(0, rImg.left - rIn.right, rIn.left - rImg.right);
  if (yCenterDiff <= 40 && xGap <= 220) {
    score += 30 - Math.min(20, Math.floor(xGap / 12));
  } else {
    const yGap = Math.max(0, rImg.top - rIn.bottom, rIn.top - rImg.bottom);
    const xOverlap = Math.min(rImg.right, rIn.right) - Math.max(rImg.left, rIn.left);
    if (yGap <= 72 && xOverlap > -24) score += 15;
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
