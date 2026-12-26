import assert from 'node:assert/strict';
import test from 'node:test';
import { compareWithSample } from '../ocr/compare.ts';
import type { SampleItem } from '../ocr/types.ts';

function sample(expectedStatus: SampleItem['expectedStatus'], expectedHint: string): SampleItem {
  return {
    id: 'test',
    scenario: 'meters',
    title: 'test',
    category: 'test',
    description: 'test',
    feature: 'test',
    tags: [],
    url: '',
    sourceNote: 'test',
    expectedHint,
    expectedStatus,
  };
}

test('compareWithSample marks exact recognized text as a match', () => {
  const verdict = compareWithSample(sample('ok', '3424'), { status: 'ok', text: '3424' });
  assert.equal(verdict.state, 'match');
});

test('compareWithSample detects wrong text and unexpected rejection', () => {
  assert.equal(
    compareWithSample(sample('ok', '3424'), { status: 'ok', text: '3421' }).state,
    'mismatch'
  );
  assert.equal(
    compareWithSample(sample('ok', '3424'), { status: 'low_confidence', text: '' }).state,
    'mismatch'
  );
});

test('compareWithSample treats rejection as expected for reject samples', () => {
  assert.equal(
    compareWithSample(sample('reject', '拒识'), { status: 'low_confidence', text: '' }).state,
    'match'
  );
  assert.equal(
    compareWithSample(sample('reject', '拒识'), { status: 'empty', text: '' }).state,
    'match'
  );
  assert.equal(
    compareWithSample(sample('reject', '拒识'), { status: 'ok', text: 'X' }).state,
    'mismatch'
  );
});
