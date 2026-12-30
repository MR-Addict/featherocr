export interface ElementSelector {
  /** 主选择器，按稳定性优先级生成 */
  primary: string;
  /** 备选降级选择器 */
  fallbacks: string[];
  /** 开放 Shadow DOM 逐层宿主选择器 */
  shadowHostPath?: string[];
  /** 子 iframe URL 特征 */
  frameUrlPattern?: string;
}

export interface RuleOverrides {
  expectedLength?: [number, number];
  triggerMode?: 'auto' | 'manual' | 'focus';
  autoOverwrite?: boolean;
}

export interface SiteCaptchaRule {
  id: string;
  origin: string;
  pathPattern: string;
  matchHashRoute?: boolean;
  enabled: boolean;
  image: ElementSelector;
  input?: ElementSelector;
  overrides?: RuleOverrides;
  updatedAt: number;
}

export function normalizeOrigin(rawUrl: string): string | null {
  try {
    const parsed = new URL(rawUrl);
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return null;
    return parsed.origin;
  } catch {
    return null;
  }
}

export function originMatchPattern(origin: string): string {
  return `${origin}/*`;
}

export function matchPathPattern(pathname: string, pattern: string): boolean {
  const normalizedPattern = pattern.trim() || '*';
  if (normalizedPattern === '*') return true;
  if (normalizedPattern.endsWith('*')) {
    return pathname.startsWith(normalizedPattern.slice(0, -1));
  }
  return pathname === normalizedPattern;
}

export function matchSiteRule(rule: SiteCaptchaRule, urlString: string): boolean {
  if (!rule.enabled) return false;
  let parsed: URL;
  try {
    parsed = new URL(urlString);
  } catch {
    return false;
  }
  if (parsed.origin !== rule.origin) return false;
  const targetPath = rule.matchHashRoute && parsed.hash
    ? parsed.hash.replace(/^#/, '').split('?')[0] || '/'
    : parsed.pathname;
  return matchPathPattern(targetPath, rule.pathPattern);
}

export function findMatchingRules(rules: SiteCaptchaRule[], urlString: string): SiteCaptchaRule[] {
  return rules
    .filter((rule) => matchSiteRule(rule, urlString))
    .sort((a, b) => {
      // 更具体的路径（非通配且更长）优先
      const aWild = a.pathPattern.endsWith('*') ? 1 : 0;
      const bWild = b.pathPattern.endsWith('*') ? 1 : 0;
      if (aWild !== bWild) return aWild - bWild;
      if (b.pathPattern.length !== a.pathPattern.length) {
        return b.pathPattern.length - a.pathPattern.length;
      }
      return b.updatedAt - a.updatedAt;
    });
}
