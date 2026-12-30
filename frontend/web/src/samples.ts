import backgroundUrl from './assets/samples/background.png';
import captchaBarWaveUrl from './assets/samples/captcha-bar-wave.png';
import captchaClutterUrl from './assets/samples/captcha-clutter.png';
import captchaMeshUrl from './assets/samples/captcha-mesh.png';
import meterUrl from './assets/samples/meter.png';
import meterLeadingZeroUrl from './assets/samples/meter-leading-zero.png';
import plate507aUrl from './assets/samples/plate-507a.png';
import sevenSegUrl from './assets/samples/seven-seg.png';
import signAlnumUrl from './assets/samples/sign-alnum.png';
import signSept2Url from './assets/samples/sign-sept2.png';
import wordBlurUrl from './assets/samples/word-blur.png';
import wordRescueUrl from './assets/samples/word-rescue.png';
export type SampleScenarioId = 'meters' | 'labels' | 'scenes' | 'captcha' | 'reject';
export type ScenarioFilter = 'all' | SampleScenarioId;

export interface SampleScenario {
  id: ScenarioFilter;
  label: string;
}

export interface SampleItem {
  id: string;
  scenario: SampleScenarioId;
  title: string;
  category: string;
  url: string;
}

export const SCENARIOS: SampleScenario[] = [
  { id: 'all', label: '全部' },
  { id: 'meters', label: '仪表' },
  { id: 'labels', label: '标牌' },
  { id: 'scenes', label: '场景' },
  { id: 'captcha', label: '验证码' },
  { id: 'reject', label: '拒识' },
];

export const SAMPLES: SampleItem[] = [
  {
    id: 'seven-seg',
    scenario: 'meters',
    title: '数码管读数',
    category: 'LED 数码管',
    url: sevenSegUrl,
  },
  {
    id: 'meter',
    scenario: 'meters',
    title: '仪表滚轮',
    category: '机械计数',
    url: meterUrl,
  },
  {
    id: 'meter-leading-zero',
    scenario: 'meters',
    title: '前导零读数',
    category: '机械计数',
    url: meterLeadingZeroUrl,
  },
  {
    id: 'sign-alnum',
    scenario: 'labels',
    title: '英数标牌',
    category: '标识',
    url: signAlnumUrl,
  },
  {
    id: 'plate-507a',
    scenario: 'labels',
    title: '倾斜编号牌',
    category: '标牌',
    url: plate507aUrl,
  },
  {
    id: 'word-rescue',
    scenario: 'scenes',
    title: '英文单词',
    category: '街景',
    url: wordRescueUrl,
  },
  {
    id: 'sign-sept2',
    scenario: 'scenes',
    title: '装饰招牌',
    category: '纹理',
    url: signSept2Url,
  },
  {
    id: 'captcha-bar-wave',
    scenario: 'captcha',
    title: '干扰线验证码',
    category: '干扰线',
    url: captchaBarWaveUrl,
  },
  {
    id: 'captcha-mesh',
    scenario: 'captcha',
    title: '网格扭曲验证码',
    category: '扭曲',
    url: captchaMeshUrl,
  },
  {
    id: 'captcha-clutter',
    scenario: 'captcha',
    title: '杂线遮挡验证码',
    category: '遮挡',
    url: captchaClutterUrl,
  },
  {
    id: 'background',
    scenario: 'reject',
    title: '无文字背景',
    category: '背景',
    url: backgroundUrl,
  },
  {
    id: 'word-blur',
    scenario: 'reject',
    title: '模糊文字',
    category: '模糊',
    url: wordBlurUrl,
  },
];
