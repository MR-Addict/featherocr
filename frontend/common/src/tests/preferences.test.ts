import assert from 'node:assert/strict';
import test from 'node:test';
import {
  cycleLocalePreference,
  normalizeLocalePreference,
  normalizeThemePreference,
  resolveLocale,
} from '../preferences.ts';

test('normalizeLocalePreference and normalizeThemePreference fall back to system', () => {
  assert.equal(normalizeLocalePreference('zh_CN'), 'zh_CN');
  assert.equal(normalizeLocalePreference('en'), 'en');
  assert.equal(normalizeLocalePreference('fr'), 'system');
  assert.equal(normalizeLocalePreference(null), 'system');

  assert.equal(normalizeThemePreference('light'), 'light');
  assert.equal(normalizeThemePreference('dark'), 'dark');
  assert.equal(normalizeThemePreference('auto'), 'system');
});

test('resolveLocale respects explicit preference and browser language', () => {
  assert.equal(resolveLocale('zh_CN', 'en-US'), 'zh_CN');
  assert.equal(resolveLocale('en', 'zh-CN'), 'en');
  assert.equal(resolveLocale('system', 'zh-CN'), 'zh_CN');
  assert.equal(resolveLocale('system', 'zh-TW'), 'zh_CN');
  assert.equal(resolveLocale('system', 'en-US'), 'en');
  assert.equal(resolveLocale('system', 'ja-JP'), 'en');
});

test('cycleLocalePreference rotates system -> zh_CN -> en -> system', () => {
  assert.equal(cycleLocalePreference('system'), 'zh_CN');
  assert.equal(cycleLocalePreference('zh_CN'), 'en');
  assert.equal(cycleLocalePreference('en'), 'system');
});
