import assert from 'node:assert/strict';
import test from 'node:test';
import {
  findMatchingRules,
  matchPathPattern,
  matchSiteRule,
  normalizeOrigin,
  type SiteCaptchaRule,
} from '../shared/rules.ts';
import { normalizeSettings, parseImportedRulesJson } from '../shared/settings.ts';

const baseRule: SiteCaptchaRule = {
  id: 'r1',
  origin: 'https://portal.example.com',
  pathPattern: '/auth/*',
  enabled: true,
  image: { primary: '#captchaImg', fallbacks: [] },
  input: { primary: 'input[name="captcha"]', fallbacks: [] },
  updatedAt: 100,
};

test('normalizeOrigin only accepts http/https origins', () => {
  assert.equal(normalizeOrigin('https://example.com/login?a=1'), 'https://example.com');
  assert.equal(normalizeOrigin('http://127.0.0.1:8080/a'), 'http://127.0.0.1:8080');
  assert.equal(normalizeOrigin('chrome://extensions'), null);
  assert.equal(normalizeOrigin('file:///tmp/a.html'), null);
});

test('matchPathPattern and findMatchingRules prefer more specific rules', () => {
  assert.equal(matchPathPattern('/auth/login', '/auth/*'), true);
  assert.equal(matchPathPattern('/home', '/auth/*'), false);
  assert.equal(matchSiteRule(baseRule, 'https://portal.example.com/auth/login'), true);
  assert.equal(matchSiteRule(baseRule, 'https://other.example.com/auth/login'), false);

  const exactRule: SiteCaptchaRule = {
    ...baseRule,
    id: 'r2',
    pathPattern: '/auth/login',
    updatedAt: 50,
  };
  const matches = findMatchingRules([baseRule, exactRule], 'https://portal.example.com/auth/login');
  assert.deepEqual(
    matches.map((r) => r.id),
    ['r2', 'r1']
  );
});

test('matchSiteRule supports hash-route SPAs', () => {
  const hashRule: SiteCaptchaRule = {
    ...baseRule,
    pathPattern: '/login',
    matchHashRoute: true,
  };
  assert.equal(matchSiteRule(hashRule, 'https://portal.example.com/#/login?next=/home'), true);
  assert.equal(matchSiteRule(hashRule, 'https://portal.example.com/#/settings'), false);
});

test('normalizeSettings and parseImportedRulesJson enforce safe defaults', () => {
  const settings = normalizeSettings({
    enabledOrigins: ['https://a.example.com', 'chrome://bad', 'https://a.example.com'],
    idleReleaseMinutes: 999,
    expectedLength: [4, 6],
  });
  assert.deepEqual(settings.enabledOrigins, ['https://a.example.com']);
  assert.equal(settings.caseSensitive, true);
  assert.equal(settings.preserveLeadingZeros, true);
  assert.equal(settings.autoOverwrite, false);
  assert.equal(settings.dispatchKeyup, false);
  assert.equal(settings.idleReleaseMinutes, 5);
  assert.deepEqual(settings.expectedLength, [4, 6]);

  const imported = parseImportedRulesJson(JSON.stringify({ rules: [baseRule, { bad: true }] }));
  assert.equal(imported.length, 1);
  assert.equal(imported[0].id, 'r1');
});
