import { useCallback, useEffect, useState } from 'react';
import {
  cycleLocalePreference,
  normalizeLocalePreference,
  resolveLocale,
  type LocalePreference,
  type ResolvedLocale,
} from '@featherocr/common/preferences';

const STORAGE_KEY = 'featherocr_locale';

export function readLocalePreference(): LocalePreference {
  try {
    return normalizeLocalePreference(window.localStorage.getItem(STORAGE_KEY));
  } catch {
    return 'system';
  }
}

export function writeLocalePreference(pref: LocalePreference): void {
  try {
    window.localStorage.setItem(STORAGE_KEY, pref);
  } catch {
    // Ignore storage quota/privacy mode errors.
  }
}

export function useLocale(): {
  pref: LocalePreference;
  locale: ResolvedLocale;
  cycle: () => void;
  toggleLabel: string;
  toggleTitle: string;
} {
  const [pref, setPref] = useState<LocalePreference>(() => readLocalePreference());
  const locale = resolveLocale(pref);

  useEffect(() => {
    document.documentElement.lang = locale === 'zh_CN' ? 'zh-CN' : 'en';
  }, [locale]);

  useEffect(() => {
    const onStorage = (e: StorageEvent) => {
      if (e.key === STORAGE_KEY) {
        setPref(normalizeLocalePreference(e.newValue));
      }
    };
    window.addEventListener('storage', onStorage);
    return () => window.removeEventListener('storage', onStorage);
  }, []);

  const cycle = useCallback(() => {
    setPref((current) => {
      const next = cycleLocalePreference(current);
      writeLocalePreference(next);
      return next;
    });
  }, []);

  const toggleLabel =
    pref === 'system' ? (locale === 'zh_CN' ? '自动' : 'Auto') : pref === 'zh_CN' ? '中文' : 'EN';
  const toggleTitle =
    locale === 'zh_CN'
      ? '切换语言（自动 / 中文 / EN）'
      : 'Switch language (Auto / 中文 / EN)';

  return { pref, locale, cycle, toggleLabel, toggleTitle };
}

export interface WebMessages {
  loadFailed: string;
  loadFailedShort: string;
  recognizeFailed: string;
  unsupportedFormat: string;
  sampleLoadFailed: string;
  sampleLoadStatus: (status: number) => string;
  cropFailed: string;
  uploadAria: string;
  cropPreview: string;
  originalImage: string;
  recrop: string;
  crop: string;
  restoreOriginal: string;
  replaceImage: string;
  clickReplace: string;
  pendingAlt: string;
  modelLoading: string;
  modelLoadingHint: string;
  refreshRetry: string;
  dropTitle: string;
  dropHint: string;
  resultTitle: string;
  statusOk: string;
  statusLow: string;
  statusEmpty: string;
  copied: string;
  copyResult: string;
  recognizing: string;
  belowThreshold: (t: string) => string;
  hideCandidate: string;
  showCandidate: string;
  noText: string;
  confidence: (score: string, threshold: string) => string;
  skipped: string;
  footerNote: string;
  privacyLink: string;
  cropLabel: string;
  cancel: string;
  confirmCrop: string;
  cropAlt: string;
  samplesHeading: string;
  samplesFilterAria: string;
  rejectHint: string;
  scenarios: Record<'all' | 'meters' | 'labels' | 'scenes' | 'captcha' | 'reject', string>;
  sampleMeta: Record<string, { title: string; category: string }>;
  backToDemo: string;
  privacyTitle: string;
  privacyUpdated: string;
  privacyIntro: string;
  privacySections: Array<{ heading: string; body?: string; items?: Array<{ code?: string; text: string }> }>;
  privacyContactHeading: string;
  privacyContactPrefix: string;
  privacyContactMiddle: string;
}

const ZH: WebMessages = {
  loadFailed: '模型加载失败，请刷新重试。',
  loadFailedShort: '加载失败',
  recognizeFailed: '识别失败，请检查图片格式。',
  unsupportedFormat: '仅支持 PNG、JPEG 和 WebP 图片格式。',
  sampleLoadFailed: '示例加载失败。',
  sampleLoadStatus: (status) => `示例加载失败 (${status})`,
  cropFailed: '裁剪失败。',
  uploadAria: '上传、拖拽或粘贴图片',
  cropPreview: '裁剪预览',
  originalImage: '原图',
  recrop: '重新裁剪',
  crop: '裁剪',
  restoreOriginal: '还原原图',
  replaceImage: '更换图片',
  clickReplace: '点击更换图片',
  pendingAlt: '待识别图片',
  modelLoading: '模型加载中…',
  modelLoadingHint: '首次打开需要下载，后续自动缓存',
  refreshRetry: '请刷新页面重试',
  dropTitle: '拖入、粘贴或点击选择图片',
  dropHint: 'PNG / JPEG / WebP · 浏览器本地离线识别',
  resultTitle: '识别结果',
  statusOk: '已识别',
  statusLow: '已拒识',
  statusEmpty: '无文字',
  copied: '已复制',
  copyResult: '复制结果',
  recognizing: '识别中…',
  belowThreshold: (t) => `低于阈值 ${t}，已拒识`,
  hideCandidate: '隐藏候选',
  showCandidate: '查看候选',
  noText: '未识别到文字',
  confidence: (s, t) => `置信度 ${s} / ${t}`,
  skipped: '跳过',
  footerNote: '本地离线推理 · 0–9 A–Z a–z 区分大小写 · ONNX Runtime Web · 置信度仅用于拒识，关键场景请人工复核',
  privacyLink: '隐私政策',
  cropLabel: '框选区域',
  cancel: '取消',
  confirmCrop: '识别选区',
  cropAlt: '待裁剪原图',
  samplesHeading: '示例',
  samplesFilterAria: '筛选示例',
  rejectHint: '拒识',
  scenarios: {
    all: '全部',
    meters: '仪表',
    labels: '标牌',
    scenes: '场景',
    captcha: '验证码',
    reject: '拒识',
  },
  sampleMeta: {
    'seven-seg': { title: '数码管读数', category: 'LED 数码管' },
    meter: { title: '仪表滚轮', category: '机械计数' },
    'meter-leading-zero': { title: '前导零读数', category: '机械计数' },
    'sign-alnum': { title: '英数标牌', category: '标识' },
    'plate-507a': { title: '倾斜编号牌', category: '标牌' },
    'word-rescue': { title: '英文单词', category: '街景' },
    'sign-sept2': { title: '装饰招牌', category: '纹理' },
    'captcha-bar-wave': { title: '干扰线验证码', category: '干扰线' },
    'captcha-mesh': { title: '网格扭曲验证码', category: '扭曲' },
    'captcha-clutter': { title: '杂线遮挡验证码', category: '遮挡' },
    background: { title: '无文字背景', category: '背景' },
    'word-blur': { title: '模糊文字', category: '模糊' },
  },
  backToDemo: '返回在线体验',
  privacyTitle: '隐私政策',
  privacyUpdated: '更新日期：2026-12-30',
  privacyIntro:
    'FeatherOCR（含网页演示与浏览器扩展）是一款完全本地离线运行的单行英数字识别工具。我们重视你的隐私，本政策说明扩展如何处理页面内容与本地数据。',
  privacySections: [
    {
      heading: '1. 数据收集与上传',
      body: 'FeatherOCR 不收集、不存储、不上传任何图片、验证码内容、表单输入、浏览历史或个人身份信息。所有图像解码与 OCR 推理均在你的浏览器本地 WebAssembly 中完成。扩展不包含任何遥测、统计分析、广告或第三方追踪代码。',
    },
    {
      heading: '2. 本地存储',
      body: '浏览器扩展仅使用 chrome.storage.local 在本地保存你的界面偏好（语言、主题）与「已忽略站点」列表，不会离开你的设备，也不会同步至外部服务器。',
    },
    {
      heading: '3. 权限用途说明',
      items: [
        {
          code: 'host_permissions (http/https)',
          text: '用于在访问的网页中检测传统单行图形验证码，并在跨域图片受 Canvas 限制时由后台携带当前会话读取字节以供本地识别。',
        },
        {
          code: 'offscreen',
          text: '在独立的离屏文档与 Web Worker 中运行单个本地 ONNX Runtime Web 模型，避免多标签页重复加载或受页面 CSP 限制。',
        },
        {
          code: 'storage',
          text: '仅用于在本地保存语言、主题和「已忽略站点」列表。',
        },
        {
          code: 'alarms',
          text: '在无识别请求 5 分钟后自动关闭离屏推理文档以释放内存。',
        },
        {
          code: 'wasm-unsafe-eval (CSP)',
          text: '仅用于执行随扩展本地打包的 WebAssembly 引擎，不加载或执行任何远程代码。',
        },
      ],
    },
  ],
  privacyContactHeading: '4. 联系方式',
  privacyContactPrefix: '如对本隐私政策或 FeatherOCR 有任何疑问，请发送邮件至 ',
  privacyContactMiddle: '，或访问开源仓库 ',
};

const EN: WebMessages = {
  loadFailed: 'Failed to load model. Please refresh and try again.',
  loadFailedShort: 'Load failed',
  recognizeFailed: 'Recognition failed. Please check the image format.',
  unsupportedFormat: 'Only PNG, JPEG, and WebP images are supported.',
  sampleLoadFailed: 'Failed to load sample image.',
  sampleLoadStatus: (status) => `Failed to load sample (${status})`,
  cropFailed: 'Failed to crop image.',
  uploadAria: 'Upload, drop, or paste an image',
  cropPreview: 'Cropped',
  originalImage: 'Original',
  recrop: 'Re-crop',
  crop: 'Crop',
  restoreOriginal: 'Reset crop',
  replaceImage: 'Replace image',
  clickReplace: 'Click to replace image',
  pendingAlt: 'Image to recognize',
  modelLoading: 'Loading model…',
  modelLoadingHint: 'Downloaded once and cached locally',
  refreshRetry: 'Refresh the page to retry',
  dropTitle: 'Drop, paste, or click to select an image',
  dropHint: 'PNG / JPEG / WebP · Runs offline in your browser',
  resultTitle: 'Result',
  statusOk: 'Recognized',
  statusLow: 'Rejected',
  statusEmpty: 'No text',
  copied: 'Copied',
  copyResult: 'Copy result',
  recognizing: 'Recognizing…',
  belowThreshold: (t) => `Below threshold ${t}, rejected`,
  hideCandidate: 'Hide candidate',
  showCandidate: 'Show candidate',
  noText: 'No text detected',
  confidence: (s, t) => `Score ${s} / ${t}`,
  skipped: 'Skipped',
  footerNote: 'Offline inference · Case-sensitive 0–9 A–Z a–z · ONNX Runtime Web · Score is for rejection only',
  privacyLink: 'Privacy',
  cropLabel: 'Select region',
  cancel: 'Cancel',
  confirmCrop: 'Recognize selection',
  cropAlt: 'Source image for cropping',
  samplesHeading: 'Samples',
  samplesFilterAria: 'Filter samples',
  rejectHint: 'Reject',
  scenarios: {
    all: 'All',
    meters: 'Meters',
    labels: 'Labels',
    scenes: 'Scenes',
    captcha: 'CAPTCHA',
    reject: 'Reject',
  },
  sampleMeta: {
    'seven-seg': { title: '7-segment display', category: 'LED' },
    meter: { title: 'Meter rollers', category: 'Analog' },
    'meter-leading-zero': { title: 'Leading zeros', category: 'Analog' },
    'sign-alnum': { title: 'Alphanumeric sign', category: 'Label' },
    'plate-507a': { title: 'Tilted plate', category: 'Label' },
    'word-rescue': { title: 'English word', category: 'Street' },
    'sign-sept2': { title: 'Stylized sign', category: 'Texture' },
    'captcha-bar-wave': { title: 'Wave lines', category: 'Lines' },
    'captcha-mesh': { title: 'Mesh distortion', category: 'Warped' },
    'captcha-clutter': { title: 'Cluttered strokes', category: 'Occluded' },
    background: { title: 'Blank background', category: 'Empty' },
    'word-blur': { title: 'Blurred text', category: 'Blur' },
  },
  backToDemo: 'Back to demo',
  privacyTitle: 'Privacy Policy',
  privacyUpdated: 'Last updated: 2026-12-30',
  privacyIntro:
    'FeatherOCR (both the web demo and browser extension) is a fully offline single-line alphanumeric OCR tool. All processing stays strictly on your device.',
  privacySections: [
    {
      heading: '1. Data Collection & Transmission',
      body: 'FeatherOCR does not collect, store, or transmit any images, CAPTCHA content, form inputs, browsing history, or personal information. Image decoding and OCR inference run strictly inside your browser using local WebAssembly. There is no telemetry, analytics, advertising, or third-party tracking.',
    },
    {
      heading: '2. Local Storage',
      body: 'The browser extension only uses chrome.storage.local to store your local preferences (language, theme) and your list of ignored site origins. This data never leaves your browser or syncs to any external server.',
    },
    {
      heading: '3. Permissions Usage',
      items: [
        {
          code: 'host_permissions (http/https)',
          text: 'Detects traditional single-line image verification codes on visited pages and reads cross-origin image bytes with the active session solely for local inference.',
        },
        {
          code: 'offscreen',
          text: 'Hosts a single local ONNX Runtime Web worker in an offscreen document so tabs do not duplicate model memory or hit page CSP restrictions.',
        },
        {
          code: 'storage',
          text: 'Saves language, theme, and ignored site origins locally.',
        },
        {
          code: 'alarms',
          text: 'Closes the offscreen inference document after 5 minutes of inactivity to free memory.',
        },
        {
          code: 'wasm-unsafe-eval (CSP)',
          text: 'Required only to execute the bundled local WebAssembly OCR engine; no remote code is ever loaded or executed.',
        },
      ],
    },
  ],
  privacyContactHeading: '4. Contact',
  privacyContactPrefix: 'If you have any questions, please email ',
  privacyContactMiddle: ' or visit the repository at ',
};

export function getWebMessages(locale: ResolvedLocale): WebMessages {
  return locale === 'zh_CN' ? ZH : EN;
}
