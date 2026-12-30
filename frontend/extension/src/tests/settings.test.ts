import assert from 'node:assert/strict';
import test from 'node:test';
import {
  isOriginIgnored,
  normalizeOrigin,
  normalizeSettings,
} from '../shared/settings.ts';

test('normalizeOrigin accepts http/https origins and bare domains', () => {
  assert.equal(normalizeOrigin('https://example.com/login?a=1'), 'https://example.com');
  assert.equal(normalizeOrigin('http://127.0.0.1:4177/'), 'http://127.0.0.1:4177');
  assert.equal(normalizeOrigin('example.com'), 'https://example.com');
  assert.equal(normalizeOrigin('chrome://extensions'), null);
  assert.equal(normalizeOrigin('file:///tmp/test.html'), null);
});

test('normalizeSettings deduplicates and preserves locale/theme defaults', () => {
  const settings = normalizeSettings({
    ignoredOrigins: [
      'https://bank.example.com/path',
      'https://bank.example.com',
      'chrome://settings',
      123,
    ],
  });
  assert.deepEqual(settings.ignoredOrigins, ['https://bank.example.com']);
  assert.equal(settings.locale, 'system');
  assert.equal(settings.theme, 'system');
});

test('isOriginIgnored matches by origin and skips non-http URLs', () => {
  const settings = {
    ignoredOrigins: ['https://ignored.example.com'],
    locale: 'system' as const,
    theme: 'system' as const,
  };
  assert.equal(isOriginIgnored(settings, 'https://ignored.example.com/login'), true);
  assert.equal(isOriginIgnored(settings, 'https://active.example.com/login'), false);
  assert.equal(isOriginIgnored(settings, 'chrome://extensions'), true);
});
