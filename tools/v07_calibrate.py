"""Pure-visual CTC decoding, confidence features and calibration for Phase 3.

The confidence features in this module depend only on one CTC probability
matrix and the decoded/reference text; no dictionary or language model is used.
"""

import math
import numbers

import numpy as np

try:
    from tools.evaluate import aurc, coverage_at_precision
except ModuleNotFoundError:  # Running as ``python3 tools/v07_calibrate.py``.
    from evaluate import aurc, coverage_at_precision


FEATURE_NAMES = ("seq_prob", "len_norm_logp", "min_step_prob", "min_step_margin")
PRECISION_TARGETS = (0.95, 0.98, 0.99)
_NEG_INF = float("-inf")


def _validate_alphabet(alphabet):
    if not isinstance(alphabet, str) or not alphabet:
        raise ValueError("alphabet must be a nonempty string")
    if len(set(alphabet)) != len(alphabet):
        raise ValueError("alphabet characters must be unique")
    return alphabet


def _validate_probs(probs, alphabet):
    alphabet = _validate_alphabet(alphabet)
    array = np.asarray(probs, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != len(alphabet) + 1:
        raise ValueError("probability matrix must have shape [T, C+1]")
    if not np.all(np.isfinite(array)):
        raise ValueError("probability matrix must be finite")
    if np.any(array < 0):
        raise ValueError("probability matrix must be nonnegative")
    if array.shape[0] and np.any(array.sum(axis=1) <= 0):
        raise ValueError("probability rows must have positive mass")
    return array, alphabet


def _text_states(text, alphabet):
    """Return CTC extended states [blank, c1, blank, ..., cL, blank]."""
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    states = np.zeros(2 * len(text) + 1, dtype=np.int64)
    for index, char in enumerate(text):
        symbol = alphabet.find(char)
        if symbol < 0:
            return None
        states[2 * index + 1] = symbol + 1
    return states


def _logaddexp(first, second):
    if first == _NEG_INF:
        return second
    if second == _NEG_INF:
        return first
    if first < second:
        first, second = second, first
    return first + math.log1p(math.exp(second - first))


def _ctc_forward_log_states(log_probs, states):
    """Log-domain CTC forward probability for precomputed extended states."""
    if states is None:
        return _NEG_INF
    steps = log_probs.shape[0]
    if steps == 0:
        return 0.0 if len(states) == 1 else _NEG_INF
    size = len(states)
    dp = [_NEG_INF] * size
    dp[0] = float(log_probs[0, states[0]])
    if size > 1:
        dp[1] = float(log_probs[0, states[1]])
    for step in range(1, steps):
        row = log_probs[step]
        current = [_NEG_INF] * size
        for index in range(size):
            value = dp[index]
            if index:
                value = _logaddexp(value, dp[index - 1])
            if (index >= 2 and states[index] != 0
                    and states[index] != states[index - 2]):
                value = _logaddexp(value, dp[index - 2])
            if value != _NEG_INF:
                symbol_logp = float(row[states[index]])
                current[index] = (value + symbol_logp
                                  if symbol_logp != _NEG_INF else _NEG_INF)
        dp = current
    if size == 1:
        return dp[0]
    return _logaddexp(dp[-1], dp[-2])


def ctc_log_prob(probs, text, alphabet):
    """Return log P(text | probs) using a numerical-stable CTC forward pass."""
    array, alphabet = _validate_probs(probs, alphabet)
    states = _text_states(text, alphabet)
    if states is None:
        return _NEG_INF
    with np.errstate(divide="ignore"):
        log_probs = np.log(array)
    return float(_ctc_forward_log_states(log_probs, states))


def greedy_decode(probs, alphabet):
    """Pure-visual CTC greedy decoding (blank is index 0)."""
    array, alphabet = _validate_probs(probs, alphabet)
    output = []
    previous = 0
    for row in array:
        best = int(np.argmax(row))
        if best and best != previous:
            output.append(alphabet[best - 1])
        previous = best
    return "".join(output)


def beam_decode(probs, alphabet, beam_width=24):
    """Pure-visual CTC prefix beam decoding without a dictionary or LM."""
    array, alphabet = _validate_probs(probs, alphabet)
    if isinstance(beam_width, bool) or not isinstance(beam_width, numbers.Integral):
        raise ValueError("beam_width must be a positive integer")
    if beam_width < 1:
        raise ValueError("beam_width must be a positive integer")
    with np.errstate(divide="ignore"):
        log_probs = np.log(array)
    # prefix -> [log mass ending in blank, log mass ending in last char]
    beam = {"": [0.0, _NEG_INF]}
    for row in log_probs:
        pending = {}
        for prefix, (blank_mass, char_mass) in beam.items():
            total = _logaddexp(blank_mass, char_mass)
            if row[0] != _NEG_INF:
                masses = pending.setdefault(prefix, [_NEG_INF, _NEG_INF])
                masses[0] = _logaddexp(masses[0], total + float(row[0]))
            for symbol in range(1, len(alphabet) + 1):
                if row[symbol] == _NEG_INF:
                    continue
                symbol_logp = float(row[symbol])
                char = alphabet[symbol - 1]
                if prefix and prefix[-1] == char:
                    masses = pending.setdefault(prefix, [_NEG_INF, _NEG_INF])
                    if char_mass != _NEG_INF:
                        masses[1] = _logaddexp(masses[1], char_mass + symbol_logp)
                    if blank_mass != _NEG_INF:
                        extended = prefix + char
                        masses = pending.setdefault(extended, [_NEG_INF, _NEG_INF])
                        masses[1] = _logaddexp(masses[1], blank_mass + symbol_logp)
                elif total != _NEG_INF:
                    extended = prefix + char
                    masses = pending.setdefault(extended, [_NEG_INF, _NEG_INF])
                    masses[1] = _logaddexp(masses[1], total + symbol_logp)
        ranked = sorted(pending.items(), key=lambda item: (
            -_logaddexp(item[1][0], item[1][1]), item[0]))
        beam = {prefix: masses for prefix, masses in ranked[:int(beam_width)]}
    return max(beam.items(), key=lambda item: (
        _logaddexp(item[1][0], item[1][1]), item[0]))[0]


def visual_features(probs, alphabet, text=None):
    """Return the four pure-visual confidence features for one matrix.

    ``seq_prob`` stores ``log_seq_prob``; ``len_norm_logp`` is the length
    normalised log probability.  The two minimum step features only inspect
    frames whose greedy top-1 decision is non-blank and are 0.0 for empty text.
    """
    array, alphabet = _validate_probs(probs, alphabet)
    if text is None:
        text = greedy_decode(array, alphabet)
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    log_seq_prob = ctc_log_prob(array, text, alphabet)
    length_norm = (log_seq_prob if log_seq_prob == _NEG_INF
                   else log_seq_prob / max(1, len(text)))
    if not text or array.shape[0] == 0 or array.shape[1] < 2:
        min_step_prob = min_step_margin = 0.0
    else:
        top_index = np.argmax(array, axis=1)
        decisions = top_index != 0
        if not np.any(decisions):
            min_step_prob = min_step_margin = 0.0
        else:
            top1 = array[np.arange(array.shape[0]), top_index]
            if array.shape[1] >= 2:
                top2 = np.partition(array, array.shape[1] - 2, axis=1)[
                    :, array.shape[1] - 2]
            else:
                top2 = np.zeros_like(top1)
            margins = top1 - top2
            min_step_prob = float(np.min(top1[decisions]))
            min_step_margin = float(np.min(margins[decisions]))
    return {
        "seq_prob": float(log_seq_prob),
        "len_norm_logp": float(length_norm),
        "min_step_prob": float(min_step_prob),
        "min_step_margin": float(min_step_margin),
    }


confidence_features = visual_features
decode_greedy = greedy_decode
decode_beam = beam_decode


def _row_text_prediction(row):
    if not isinstance(row, dict):
        raise ValueError("rows must be objects")
    text = row.get("text")
    if not isinstance(text, str):
        raise ValueError("rows must contain a text string")
    if "prediction" in row:
        prediction = row["prediction"]
    elif "pred" in row:
        prediction = row["pred"]
    else:
        raise ValueError("rows must contain prediction or pred")
    if not isinstance(prediction, str):
        raise ValueError("prediction must be a string")
    return text, prediction


def _row_feature(row, name):
    if not isinstance(row, dict):
        raise ValueError("rows must be objects")
    if isinstance(row.get("features"), dict):
        if name not in row["features"]:
            raise ValueError(f"missing feature: {name}")
        value = row["features"][name]
    elif name in row:
        value = row[name]
    else:
        raise ValueError(f"missing feature: {name}")
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        try:
            if isinstance(value, (str, bytes)) or value is None:
                raise TypeError
            value = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"invalid feature value: {name}") from None
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"non-finite feature value: {name}")
    return value


def _sigmoid(values):
    result = np.empty_like(values, dtype=np.float64)
    positive = values >= 0
    result[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exp_values = np.exp(values[~positive])
    result[~positive] = exp_values / (1.0 + exp_values)
    return result


def _fit_logistic(rows, feature_names):
    x = np.array([[_row_feature(row, name) for name in feature_names]
                  for row in rows], dtype=np.float64)
    y = np.array([row["text"] == row["__prediction__"] for row in rows],
                 dtype=np.float64)
    count, width = x.shape
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-8] = 1.0
    standardized = (x - mean) / std
    design = np.column_stack([np.ones(count), standardized])
    penalty = np.full(width + 1, 2.0)
    penalty[0] = 1e-6
    theta = np.zeros(width + 1)
    for _ in range(50):
        logits = design @ theta
        p = _sigmoid(logits)
        gradient = design.T @ (p - y) + penalty * theta
        weights = p * (1.0 - p)
        hessian = (design.T * weights) @ design + np.diag(penalty)
        try:
            update = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            update = np.linalg.lstsq(hessian, gradient, rcond=None)[0]
        objective = np.sum(np.logaddexp(0.0, logits) - y * logits) \
            + 0.5 * np.sum(penalty * theta * theta)
        step = 1.0
        candidate = theta - step * update
        for _ in range(20):
            candidate_logits = design @ candidate
            candidate_objective = np.sum(
                np.logaddexp(0.0, candidate_logits) - y * candidate_logits) \
                + 0.5 * np.sum(penalty * candidate * candidate)
            if candidate_objective <= objective + 1e-12:
                break
            step *= 0.5
            candidate = theta - step * update
        theta = candidate
        if not np.all(np.isfinite(theta)):
            raise ValueError("non-finite logistic weights")
        if np.max(np.abs(step * update)) < 1e-9:
            break
    scaled_weights = theta[1:] / std
    bias = theta[0] - float(np.sum(theta[1:] * mean / std))
    result = [float(value) for value in scaled_weights]
    if not math.isfinite(bias) or not all(math.isfinite(v) for v in result):
        raise ValueError("non-finite logistic weights")
    return result, float(bias)


def fit_visual_scorer(fit_rows, feature_names):
    """Fit a 1-3 feature logistic scorer on split=='fit' rows only."""
    rows = list(fit_rows)
    names = list(feature_names)
    if not rows or any(not isinstance(row, dict) or row.get("split") != "fit"
                       for row in rows):
        raise ValueError("score fitting rows only")
    if not 1 <= len(names) <= 3:
        raise ValueError("feature_names must contain 1 to 3 features")
    if len(set(names)) != len(names):
        raise ValueError("feature_names must be unique")
    valid = []
    for row in rows:
        text, prediction = _row_text_prediction(row)
        if prediction:
            valid.append(dict(row, text=text, __prediction__=prediction))
    if not valid:
        raise ValueError("no nonempty candidates")
    weights, bias = _fit_logistic(valid, names)
    return {"feature_names": names, "weights": weights, "bias": bias}


def _prepare_logits(logits_list, alphabet):
    alphabet = _validate_alphabet(alphabet)
    items = list(logits_list)
    arrays = []
    for item in items:
        array = np.asarray(item, dtype=np.float64)
        if array.ndim != 2 or array.shape[1] != len(alphabet) + 1:
            raise ValueError("logits must have shape [T, C+1]")
        if not np.all(np.isfinite(array)):
            raise ValueError("logits must be finite")
        arrays.append(array)
    return arrays, alphabet


def _log_softmax_scaled(logits, temperature):
    scaled = logits / temperature
    maximum = np.max(scaled, axis=1, keepdims=True)
    shifted = scaled - maximum
    logsum = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    return shifted - logsum


def temperature_nll(logits_list, texts, alphabet, temperature=1.0):
    """Mean calibrated CTC negative log-likelihood at scalar temperature T."""
    arrays, alphabet = _prepare_logits(logits_list, alphabet)
    texts = list(texts)
    if not arrays or len(arrays) != len(texts):
        raise ValueError("logits_list and texts must be nonempty and aligned")
    if (isinstance(temperature, bool)
            or not isinstance(temperature, numbers.Real)
            or not math.isfinite(float(temperature))
            or float(temperature) <= 0):
        raise ValueError("temperature must be finite and positive")
    states = []
    for text in texts:
        state = _text_states(text, alphabet)
        if state is None:
            raise ValueError("text contains a character outside alphabet")
        states.append(state)
    total = 0.0
    for logits, state in zip(arrays, states):
        log_probs = _log_softmax_scaled(logits, float(temperature))
        total -= _ctc_forward_log_states(log_probs, state)
    return total / len(arrays)


def fit_temperature(logits_list, texts, alphabet):
    """Find T>0 minimising CTC NLL by log-grid search plus box refinement."""
    arrays, alphabet = _prepare_logits(logits_list, alphabet)
    texts = list(texts)
    if not arrays or len(arrays) != len(texts):
        raise ValueError("logits_list and texts must be nonempty and aligned")
    states = []
    for text in texts:
        state = _text_states(text, alphabet)
        if state is None:
            raise ValueError("text contains a character outside alphabet")
        states.append(state)

    def objective(temperature):
        total = 0.0
        for logits, state in zip(arrays, states):
            log_probs = _log_softmax_scaled(logits, temperature)
            total -= _ctc_forward_log_states(log_probs, state)
        return total / len(arrays)

    grid = np.unique(np.concatenate([
        np.geomspace(0.05, 50.0, 65), [1.0]]))
    log_grid = np.log(grid)
    values = [objective(float(value)) for value in grid]
    best = int(np.argmin(values))
    if best == 0:
        left = log_grid[0] - (log_grid[1] - log_grid[0])
        right = log_grid[1]
    elif best == len(grid) - 1:
        left = log_grid[-2]
        right = log_grid[-1] + (log_grid[-1] - log_grid[-2])
    else:
        left = log_grid[best - 1]
        right = log_grid[best + 1]
    # Golden-section search in log-temperature space.
    ratio = (math.sqrt(5.0) - 1.0) / 2.0
    first = right - ratio * (right - left)
    second = left + ratio * (right - left)
    first_value = objective(math.exp(first))
    second_value = objective(math.exp(second))
    for _ in range(48):
        if first_value < second_value:
            right, second, second_value = second, first, first_value
            first = right - ratio * (right - left)
            first_value = objective(math.exp(first))
        else:
            left, first, first_value = first, second, second_value
            second = left + ratio * (right - left)
            second_value = objective(math.exp(second))
    result = math.exp(0.5 * (left + right))
    if not math.isfinite(result) or result <= 0:
        raise ValueError("failed to fit temperature")
    return float(result)


def _infer_feature_names(rows):
    for row in rows:
        if not isinstance(row, dict):
            continue
        if isinstance(row.get("features"), dict):
            keys = list(row["features"])
            if keys:
                ordered = [name for name in FEATURE_NAMES if name in keys]
                ordered.extend(name for name in keys if name not in ordered)
                return ordered
        present = [name for name in FEATURE_NAMES if name in row]
        if present:
            return present
    raise ValueError("rows must contain visual features")


def _metric_summary(records):
    return {
        "aurc": float(aurc(records)),
        "coverage_at_precision": {
            float(target): float(value) for target, value in
            coverage_at_precision(records, PRECISION_TARGETS).items()
        },
    }


def compare_scorers(eval_rows, feature_names=None):
    """Compare individual features and a fitted logistic combination.

    If rows contain ``split=='fit'`` alongside evaluation rows, the combined
    scorer is fitted on the fit rows only.  For a pure evaluation list the
    combination is fitted in-sample as a lightweight diagnostic fallback.
    """
    rows = list(eval_rows)
    if not rows:
        raise ValueError("eval_rows must be nonempty")
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("rows must be objects")
    names = list(feature_names) if feature_names is not None \
        else _infer_feature_names(rows)
    if not names:
        raise ValueError("feature_names must be nonempty")
    if len(set(names)) != len(names):
        raise ValueError("feature_names must be unique")

    fit_rows = [row for row in rows if row.get("split") == "fit"]
    eval_only = [row for row in rows if row.get("split") == "eval"]
    if eval_only:
        target = eval_only
        train = fit_rows or eval_only
    elif fit_rows and len(fit_rows) < len(rows):
        target = [row for row in rows if row.get("split") != "fit"]
        train = fit_rows
    else:
        target = rows
        train = rows

    records = {name: [] for name in names}
    for row in target:
        text, prediction = _row_text_prediction(row)
        for name in names:
            value = _row_feature(row, name)
            records[name].append(dict(score=value, text=text,
                                      prediction=prediction))

    training = []
    for row in train:
        text, prediction = _row_text_prediction(row)
        if not prediction:
            continue
        values = {name: _row_feature(row, name) for name in names}
        training.append(dict(split="fit", text=text,
                              __prediction__=prediction, **values))
    if not training:
        raise ValueError("no nonempty candidates for combined scorer")
    weights, bias = _fit_logistic(training, names)
    combined_records = []
    for row in target:
        text, prediction = _row_text_prediction(row)
        values = {name: _row_feature(row, name) for name in names}
        score = bias + sum(weight * values[name]
                           for name, weight in zip(names, weights))
        combined_records.append(dict(score=score, text=text,
                                     prediction=prediction))

    result = {name: _metric_summary(records[name]) for name in names}
    result["combined"] = _metric_summary(combined_records)
    return result
