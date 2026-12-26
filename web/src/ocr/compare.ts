import type { OcrResult, SampleItem } from './types';

export interface ExpectationVerdict {
  state: 'match' | 'mismatch';
  label: string;
}

export function compareWithSample(
  sample: SampleItem,
  result: Pick<OcrResult, 'status' | 'text'>
): ExpectationVerdict {
  if (sample.expectedStatus === 'reject') {
    return result.status !== 'ok'
      ? { state: 'match', label: '符合预期 · 已拒识' }
      : { state: 'mismatch', label: '与预期不同' };
  }
  const matched = result.status === 'ok' && result.text === sample.expectedHint;
  return matched
    ? { state: 'match', label: '符合预期' }
    : { state: 'mismatch', label: '与预期不同' };
}
