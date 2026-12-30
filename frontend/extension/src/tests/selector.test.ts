import assert from 'node:assert/strict';
import test from 'node:test';
import {
  extractStableSrcPattern,
  filterSemanticClasses,
  isStableId,
} from '../content/selector.ts';

test('isStableId rejects dynamic/hashed/framework ids', () => {
  assert.equal(isStableId('captchaImg'), true);
  assert.equal(isStableId('login-code'), true);
  assert.equal(isStableId('a1b2c3d4e5'), false);
  assert.equal(isStableId('el-id-1234-5'), false);
  assert.equal(isStableId(':r0:'), false);
  assert.equal(isStableId('code_1735542000123'), false);
});

test('filterSemanticClasses strips utility, scoped, hashed, and state classes', () => {
  const result = filterSemanticClasses([
    'captcha-img',
    'md:flex',
    'w-[120px]',
    'bg-white/50',
    'data-v-12ab34cd',
    '_loginBtn_1a2b3',
    'css-1x9abc',
    'active',
    'is-focused',
    'verify-box',
  ]);
  assert.deepEqual(result, ['captcha-img', 'verify-box']);
});

test('extractStableSrcPattern drops query strings and long numeric segments', () => {
  assert.equal(
    extractStableSrcPattern('https://example.com/api/captcha?t=1735542000'),
    '/api/captcha'
  );
  assert.equal(extractStableSrcPattern('data:image/png;base64,AAAA'), null);
  assert.equal(extractStableSrcPattern('blob:https://example.com/1234'), null);
});
