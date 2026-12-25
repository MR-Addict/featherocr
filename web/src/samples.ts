import backgroundUrl from './assets/samples/background.png';
import meterUrl from './assets/samples/meter.png';
import sevenSegUrl from './assets/samples/seven-seg.png';
import signAlnumUrl from './assets/samples/sign-alnum.png';
import wordRescueUrl from './assets/samples/word-rescue.png';
import type { SampleItem } from './ocr/types';

export const SAMPLES: SampleItem[] = [
  {
    id: 'seven-seg',
    title: '数码管读数',
    category: 'LED 数码管',
    description: '暗底高亮七段数码管数字',
    url: sevenSegUrl,
    sourceNote: '7SEG_OCR',
    expectedHint: '3424',
  },
  {
    id: 'meter',
    title: '仪表滚轮数字',
    category: '实拍仪表',
    description: '低对比度机械计数器刻度',
    url: meterUrl,
    sourceNote: 'Meter ROI',
    expectedHint: '18395',
  },
  {
    id: 'sign-alnum',
    title: '英数混合标牌',
    category: '场景标识',
    description: '大写字母与数字混合招牌',
    url: signAlnumUrl,
    sourceNote: 'ICDAR 2015',
    expectedHint: 'OPTICAL88',
  },
  {
    id: 'word-rescue',
    title: '英文单词',
    category: '自然场景',
    description: '街景裁剪的大小写混合单词',
    url: wordRescueUrl,
    sourceNote: 'IIIT5K',
    expectedHint: 'Rescue',
  },
  {
    id: 'background',
    title: '无文字背景',
    category: '拒识示例',
    description: '真实纹理背景，预期触发拒识',
    url: backgroundUrl,
    sourceNote: 'Non-text background',
    expectedHint: '拒识',
  },
];
