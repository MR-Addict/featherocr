import assert from 'node:assert/strict';
import test from 'node:test';
import {
  classifyConfidence,
  greedySelectPairs,
  scoreCouplingMeta,
  scoreImageMeta,
  scoreInputMeta,
} from '../content/scoring.ts';

test('scoreImageMeta gives high score to classic captcha image and rejects logo/qr', () => {
  const captchaScore = scoreImageMeta({
    tag: 'img',
    rect: { left: 200, top: 100, right: 320, bottom: 140, width: 120, height: 40 },
    signals: 'captchaImg verify-code',
    src: 'https://example.com/api/captcha?rand=1234',
    cursorPointer: true,
    nearbyText: '看不清？换一张',
  });
  assert.ok(captchaScore >= 90);

  const logoScore = scoreImageMeta({
    tag: 'img',
    rect: { left: 0, top: 0, right: 120, bottom: 40, width: 120, height: 40 },
    signals: 'site-logo header',
    src: 'https://example.com/assets/logo.png',
  });
  assert.ok(logoScore < 0);

  const qrScore = scoreImageMeta({
    tag: 'img',
    rect: { left: 0, top: 0, right: 120, bottom: 120, width: 120, height: 120 },
    signals: 'wechat qr_code',
  });
  assert.equal(qrScore, -999);
});

test('scoreInputMeta distinguishes graphic captcha input from sms/email/search', () => {
  const captchaInput = scoreInputMeta({
    rect: { left: 50, top: 100, right: 180, bottom: 140, width: 130, height: 40 },
    signals: 'name=captcha placeholder=验证码',
    labelText: '图形验证码',
    maxLength: 4,
    autocomplete: 'off',
  });
  assert.ok(captchaInput >= 60);

  const smsInput = scoreInputMeta({
    rect: { left: 50, top: 100, right: 180, bottom: 140, width: 130, height: 40 },
    signals: 'sms_code',
    labelText: '短信验证码',
    maxLength: 6,
  });
  assert.ok(smsInput < 30);
});

test('coupling and greedySelectPairs pick highest non-overlapping high-confidence pair', () => {
  const coupling = scoreCouplingMeta({
    sameForm: true,
    differentForms: false,
    ancestorDepth: 2,
    imgRect: { left: 200, top: 100, right: 320, bottom: 140, width: 120, height: 40 },
    inputRect: { left: 50, top: 100, right: 180, bottom: 140, width: 130, height: 40 },
  });
  assert.ok(coupling >= 65);
  assert.equal(classifyConfidence(60, 50, 110 + 50), 'high');
  assert.equal(classifyConfidence(40, 20, 90), 'medium');
  assert.equal(classifyConfidence(15, 15, 60), 'low');

  const picked = greedySelectPairs([
    {
      imageIndex: 0,
      inputIndex: 0,
      breakdown: { imageScore: 60, inputScore: 60, couplingScore: 60, totalScore: 180, tier: 'high' },
    },
    {
      imageIndex: 0,
      inputIndex: 1,
      breakdown: { imageScore: 60, inputScore: 30, couplingScore: 20, totalScore: 110, tier: 'high' },
    },
    {
      imageIndex: 1,
      inputIndex: 2,
      breakdown: { imageScore: 35, inputScore: 35, couplingScore: 20, totalScore: 90, tier: 'medium' },
    },
  ]);
  assert.equal(picked.length, 2);
  assert.equal(picked[0].imageIndex, 0);
  assert.equal(picked[0].inputIndex, 0);
  assert.equal(picked[1].imageIndex, 1);
  assert.equal(picked[1].inputIndex, 2);
});

test('strong captcha image pairs with plain unlabeled adjacent input', () => {
  const imgScore = scoreImageMeta({
    tag: 'img',
    rect: { left: 200, top: 100, right: 328, bottom: 140, width: 128, height: 40 },
    signals: 'securimage_show.php',
    src: '/securimage/securimage_show.php?0.8312',
    cursorPointer: true,
    nearbyText: 'Different Image',
  });
  const plainInputScore = scoreInputMeta({
    rect: { left: 50, top: 100, right: 180, bottom: 140, width: 130, height: 40 },
    signals: '',
    labelText: '',
    maxLength: -1,
  });
  const coupling = scoreCouplingMeta({
    sameForm: true,
    differentForms: false,
    ancestorDepth: 2,
    imgRect: { left: 200, top: 100, right: 328, bottom: 140, width: 128, height: 40 },
    inputRect: { left: 50, top: 100, right: 180, bottom: 140, width: 130, height: 40 },
  });
  assert.ok(imgScore >= 55);
  assert.equal(plainInputScore, 0);
  assert.equal(classifyConfidence(imgScore, plainInputScore, imgScore + plainInputScore + coupling, coupling), 'high');
});

test('underscore/camelCase captcha names and Chinese table labels match cleanly', () => {
  const imgScore = scoreImageMeta({
    tag: 'img',
    rect: { left: 200, top: 100, right: 310, bottom: 136, width: 110, height: 36 },
    signals: 'randCode j_captcha',
    src: '/getVerifyCode.do?1735542000',
  });
  const inpScore = scoreInputMeta({
    rect: { left: 50, top: 100, right: 180, bottom: 136, width: 130, height: 36 },
    signals: 'txtCode',
    labelText: '验证码：',
    maxLength: 4,
  });
  assert.ok(imgScore >= 50);
  assert.ok(inpScore >= 60);
});
