const NEG_INF = -Infinity;

export function logAddExp(a: number, b: number): number {
  if (a === NEG_INF) return b;
  if (b === NEG_INF) return a;
  if (a < b) {
    const tmp = a;
    a = b;
    b = tmp;
  }
  return a + Math.log1p(Math.exp(b - a));
}

/**
 * Log-domain CTC forward probability of the complete decoded sequence.
 * Matches src/ctc.h::sequence_log_prob.
 */
export function sequenceLogProb(
  logProbs: Float64Array,
  steps: number,
  classes: number,
  alphabet: string,
  text: string
): number {
  if (steps < 0 || classes <= 0 || logProbs.length !== steps * classes) {
    throw new Error('invalid log probability matrix');
  }
  const states = new Int32Array(2 * text.length + 1);
  for (let i = 0; i < text.length; i++) {
    const pos = alphabet.indexOf(text[i]);
    if (pos < 0) return NEG_INF;
    states[2 * i + 1] = pos + 1;
  }
  const size = states.length;
  if (steps === 0) return size === 1 ? 0.0 : NEG_INF;

  let current = new Float64Array(size).fill(NEG_INF);
  let next = new Float64Array(size).fill(NEG_INF);
  current[0] = logProbs[states[0]];
  if (size > 1) current[1] = logProbs[states[1]];

  for (let t = 1; t < steps; t++) {
    const rowOffset = t * classes;
    next.fill(NEG_INF);
    for (let i = 0; i < size; i++) {
      let value = current[i];
      if (i > 0) value = logAddExp(value, current[i - 1]);
      if (i >= 2 && states[i] !== 0 && states[i] !== states[i - 2]) {
        value = logAddExp(value, current[i - 2]);
      }
      const lp = logProbs[rowOffset + states[i]];
      if (value !== NEG_INF && lp !== NEG_INF) {
        next[i] = value + lp;
      }
    }
    const tmp = current;
    current = next;
    next = tmp;
  }

  return size === 1 ? current[0] : logAddExp(current[size - 1], current[size - 2]);
}

function isProbabilityMatrix(values: Float32Array | Float64Array, steps: number, classes: number): boolean {
  if (steps === 0) return false;
  for (let t = 0; t < steps; t++) {
    let sum = 0;
    const base = t * classes;
    for (let c = 0; c < classes; c++) {
      const v = values[base + c];
      if (!Number.isFinite(v) || v < -1e-6) return false;
      sum += v;
    }
    if (Math.abs(sum - 1.0) > 1e-2) return false;
  }
  return true;
}

export function toLogProbs(
  values: Float32Array | Float64Array,
  steps: number,
  classes: number,
  mode: 'auto' | 'logits' | 'probs' = 'auto'
): Float64Array {
  const out = new Float64Array(steps * classes);
  const treatAsProbs =
    mode === 'probs' || (mode === 'auto' && isProbabilityMatrix(values, steps, classes));

  if (treatAsProbs) {
    for (let i = 0; i < out.length; i++) {
      const p = values[i];
      if (!Number.isFinite(p)) throw new Error('invalid probabilities');
      out[i] = p > 0 ? Math.log(p) : NEG_INF;
    }
    return out;
  }

  for (let t = 0; t < steps; t++) {
    const base = t * classes;
    let maxVal = NEG_INF;
    for (let c = 0; c < classes; c++) {
      const v = values[base + c];
      if (!Number.isFinite(v)) throw new Error('invalid logits');
      if (v > maxVal) maxVal = v;
    }
    let sum = 0;
    for (let c = 0; c < classes; c++) {
      sum += Math.exp(values[base + c] - maxVal);
    }
    const logZ = maxVal + Math.log(sum);
    for (let c = 0; c < classes; c++) {
      out[base + c] = values[base + c] - logZ;
    }
  }
  return out;
}

function compareLex(a: string, b: string): number {
  if (a === b) return 0;
  return a < b ? -1 : 1;
}

export interface DecodedReading {
  text: string;
  score: number;
}

/**
 * Pure-visual CTC prefix beam search matching src/ctc.h::beam_decode_visual:
 * beam_width = 24, top_k = 10, min_probability = 1e-4, exact tie-breaking.
 */
export function beamDecodeVisual(
  values: Float32Array | Float64Array,
  steps: number,
  alphabet: string,
  width = 24,
  inputMode: 'auto' | 'logits' | 'probs' = 'auto'
): DecodedReading {
  if (width <= 0) throw new Error('invalid beam width');
  const classes = alphabet.length + 1;
  if (values.length !== steps * classes) {
    throw new Error('invalid output shape');
  }
  if (steps === 0) {
    return { text: '', score: 0 };
  }

  const logProbs = toLogProbs(values, steps, classes, inputMode);
  const topK = 10;
  const cutoffOffset = Math.log(1e-4);

  let beam = new Map<string, [number, number]>([['', [0.0, NEG_INF]]]);

  for (let t = 0; t < steps; t++) {
    const base = t * classes;
    let bestLogp = logProbs[base];
    for (let c = 1; c < classes; c++) {
      if (logProbs[base + c] > bestLogp) bestLogp = logProbs[base + c];
    }
    const cutoff = bestLogp + cutoffOffset;

    const kept: Array<{ id: number; logp: number }> = [];
    for (let c = 1; c < classes; c++) {
      const lp = logProbs[base + c];
      if (lp !== NEG_INF && lp >= cutoff) {
        kept.push({ id: c, logp: lp });
      }
    }
    kept.sort((a, b) => (b.logp !== a.logp ? b.logp - a.logp : a.id - b.id));
    if (kept.length > topK) kept.length = topK;
    kept.sort((a, b) => a.id - b.id);

    const pending = new Map<string, [number, number]>();
    const addPending = (text: string, blankDelta: number, symbolDelta: number) => {
      let entry = pending.get(text);
      if (!entry) {
        entry = [NEG_INF, NEG_INF];
        pending.set(text, entry);
      }
      if (blankDelta !== NEG_INF) entry[0] = logAddExp(entry[0], blankDelta);
      if (symbolDelta !== NEG_INF) entry[1] = logAddExp(entry[1], symbolDelta);
    };

    const blankLogp = logProbs[base];
    for (const [prefix, [blankMass, symbolMass]] of beam) {
      const total = logAddExp(blankMass, symbolMass);
      if (blankLogp !== NEG_INF) {
        addPending(prefix, total + blankLogp, NEG_INF);
      }
      for (let s = 0; s < kept.length; s++) {
        const { id, logp } = kept[s];
        const ch = alphabet[id - 1];
        const repeated = prefix.length > 0 && prefix[prefix.length - 1] === ch;
        if (repeated && symbolMass !== NEG_INF) {
          addPending(prefix, NEG_INF, symbolMass + logp);
        }
        const mass = repeated ? blankMass : total;
        if (mass !== NEG_INF) {
          addPending(prefix + ch, NEG_INF, mass + logp);
        }
      }
    }

    if (pending.size === 0) {
      beam = new Map();
      break;
    }

    const ranked = Array.from(pending.entries()).map(([text, masses]) => ({
      text,
      masses,
      total: logAddExp(masses[0], masses[1]),
    }));
    ranked.sort((a, b) =>
      a.total !== b.total ? b.total - a.total : compareLex(a.text, b.text)
    );
    const nextBeam = new Map<string, [number, number]>();
    const limit = Math.min(width, ranked.length);
    for (let i = 0; i < limit; i++) {
      nextBeam.set(ranked[i].text, ranked[i].masses);
    }
    beam = nextBeam;
  }

  if (beam.size === 0) return { text: '', score: 0 };

  let winnerText = '';
  let best = NEG_INF;
  let first = true;
  // Tie-break matches src/ctc.h:270 (larger total, or lexicographically greater text on exact tie).
  for (const [text, [blankMass, symbolMass]] of beam) {
    const total = logAddExp(blankMass, symbolMass);
    if (first || total > best || (total === best && compareLex(text, winnerText) > 0)) {
      best = total;
      winnerText = text;
      first = false;
    }
  }

  const logp = sequenceLogProb(logProbs, steps, classes, alphabet, winnerText);
  return {
    text: winnerText,
    score: logp === NEG_INF ? 0 : Math.min(1.0, Math.exp(logp)),
  };
}
