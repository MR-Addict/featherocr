import assert from 'node:assert/strict';
import test from 'node:test';
import { beamDecodeVisual, sequenceLogProb, toLogProbs } from '../ocr/ctc.ts';

test('beamDecodeVisual decodes a clear repeated-character sequence', () => {
  const alphabet = '0123456789abc';
  const classes = alphabet.length + 1;
  // Target: "abbc" -> [a, blank, b, blank, b, blank, c]
  const path = [11, 0, 12, 0, 12, 0, 13];
  const probs = new Float32Array(path.length * classes);
  for (let t = 0; t < path.length; t++) {
    for (let c = 0; c < classes; c++) {
      probs[t * classes + c] = c === path[t] ? 0.99 : 0.01 / (classes - 1);
    }
  }
  const result = beamDecodeVisual(probs, path.length, alphabet, 24, 'probs');
  assert.equal(result.text, 'abbc');
  assert.ok(result.score > 0.9 && result.score <= 1.0);
});

test('beamDecodeVisual accepts raw logits identically to probabilities', () => {
  const alphabet = 'ab';
  const logits = new Float32Array([
    -2, 4, -2,
    4, -2, -2,
    -2, 4, -2,
    -2, -2, 4,
  ]);
  const rLogits = beamDecodeVisual(logits, 4, alphabet, 24, 'logits');
  const probs = new Float32Array(logits.length);
  for (let t = 0; t < 4; t++) {
    let sum = 0;
    for (let c = 0; c < 3; c++) sum += Math.exp(logits[t * 3 + c]);
    for (let c = 0; c < 3; c++) probs[t * 3 + c] = Math.exp(logits[t * 3 + c]) / sum;
  }
  const rProbs = beamDecodeVisual(probs, 4, alphabet, 24, 'auto');
  assert.equal(rLogits.text, 'aab');
  assert.equal(rProbs.text, 'aab');
  assert.ok(Math.abs(rLogits.score - rProbs.score) < 1e-6);
});

test('sequenceLogProb sums all valid CTC alignments', () => {
  const alphabet = 'a';
  // T=2, probs = [[0.5, 0.5], [0.5, 0.5]]; valid alignments for "a" are (b,a), (a,b), (a,a) -> 3/4
  const probs = new Float32Array([0.5, 0.5, 0.5, 0.5]);
  const lp = toLogProbs(probs, 2, 2, 'probs');
  const seqLp = sequenceLogProb(lp, 2, 2, alphabet, 'a');
  assert.ok(Math.abs(Math.exp(seqLp) - 0.75) < 1e-12);
});
