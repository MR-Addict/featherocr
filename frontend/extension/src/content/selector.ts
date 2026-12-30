const DYNAMIC_ID_RE = /(^[0-9a-f]{6,}$)|(^el-id-\d+)|(^:r[0-9a-z]+:$)|(\d{7,})|(^__[a-z]+_\d+$)/i;
const HASHED_CLASS_RE = /(^_[a-zA-Z0-9]+_[a-f0-9]{4,}$)|(^css-[a-z0-9]{5,}$)|(^sc-[a-zA-Z0-9]+$)/;
const STATE_CLASS_RE = /^(active|focus|focused|hover|selected|error|invalid|valid|open|disabled|is-)/i;

export function isStableId(id: string): boolean {
  const trimmed = id.trim();
  if (!trimmed) return false;
  if (DYNAMIC_ID_RE.test(trimmed)) return false;
  return true;
}

export function filterSemanticClasses(classList: Iterable<string>): string[] {
  const kept: string[] = [];
  for (const cls of classList) {
    const trimmed = cls.trim();
    if (!trimmed) continue;
    if (trimmed.includes(':') || trimmed.includes('/') || trimmed.includes('[')) continue;
    if (trimmed.startsWith('data-v-')) continue;
    if (HASHED_CLASS_RE.test(trimmed)) continue;
    if (STATE_CLASS_RE.test(trimmed)) continue;
    if (trimmed.length > 40) continue;
    kept.push(trimmed);
  }
  return kept;
}

/**
 * 提取去掉 query 与尾部随机数字后的稳定 src 路径特征，用于 img[src*="..."]。
 */
export function extractStableSrcPattern(rawSrc: string): string | null {
  if (!rawSrc || rawSrc.startsWith('data:') || rawSrc.startsWith('blob:')) {
    return null;
  }
  let pathname = rawSrc;
  try {
    pathname = new URL(rawSrc, 'http://placeholder.local').pathname;
  } catch {
    pathname = rawSrc.split('?')[0].split('#')[0];
  }
  const cleaned = pathname.replace(/\/\d{4,}(?=\/|$)/g, '').replace(/\d{6,}/g, '');
  if (!cleaned || cleaned === '/' || cleaned.length < 4) return null;
  return cleaned;
}
