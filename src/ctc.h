#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <algorithm>
#include <utility>
#include <vector>
#include <array>

struct Reading {
    std::string text;
    double score = 0;
};

template<class Logit>
Reading decode(int steps, const std::string& alphabet, Logit logit) {
    Reading result;
    size_t previous = 0;
    // Include the best blank decisions: uncertain omissions also affect word reliability.
    for (int t = 0; t < steps; ++t) {
        size_t best = 0;
        for (size_t c = 0; c <= alphabet.size(); ++c) {
            if (!std::isfinite(logit(c, t))) throw std::runtime_error("invalid logits");
            if (logit(c, t) > logit(best, t)) best = c;
        }
        double sum = 0;
        for (size_t c = 0; c <= alphabet.size(); ++c)
            sum += std::exp(logit(c, t) - logit(best, t));
        result.score -= std::log(sum);
        if (best && best != previous) {
            result.text += alphabet[best - 1];
        }
        previous = best;
    }
    result.score = result.text.empty() ? 0 : std::exp(result.score);
    return result;
}

inline double log_add_exp(double a, double b) {
    if (a == -std::numeric_limits<double>::infinity()) return b;
    if (b == -std::numeric_limits<double>::infinity()) return a;
    if (a < b) std::swap(a, b);
    return a + std::log1p(std::exp(b - a));
}

// Log-domain CTC forward probability of the complete decoded sequence.
inline double sequence_log_prob(const std::vector<double>& log_probs, int steps, int classes,
                                const std::string& alphabet, const std::string& text) {
    if (steps < 0 || classes <= 0 || log_probs.size() != size_t(steps) * size_t(classes))
        throw std::invalid_argument("invalid log probability matrix");
    const double neg_inf = -std::numeric_limits<double>::infinity();
    std::vector<int> states(2*text.size()+1, 0);
    for (size_t i = 0; i < text.size(); ++i) {
        const auto pos = alphabet.find(text[i]);
        if (pos == std::string::npos) return neg_inf;
        states[2*i+1] = int(pos) + 1;
    }
    const size_t size = states.size();
    if (steps == 0) return size == 1 ? 0.0 : neg_inf;
    std::vector<double> dp(size * 2, neg_inf);
    double* current = dp.data();
    double* next = current + size;
    current[0] = log_probs[states[0]];
    if (size > 1) current[1] = log_probs[states[1]];
    for (int t = 1; t < steps; ++t) {
        const double* row = log_probs.data() + size_t(t) * classes;
        std::fill(next, next + size, neg_inf);
        for (size_t i = 0; i < size; ++i) {
            double value = current[i];
            if (i) value = log_add_exp(value, current[i-1]);
            if (i >= 2 && states[i] != 0 && states[i] != states[i-2])
                value = log_add_exp(value, current[i-2]);
            if (value != neg_inf && row[states[i]] != neg_inf)
                next[i] = value + row[states[i]];
        }
        std::swap(current, next);
    }
    return size == 1 ? current[0] : log_add_exp(current[size-1], current[size-2]);
}

// Pure-visual CTC prefix beam search (beam_width=24) in log domain.
// Hypotheses live in flat preallocated buffers with open-addressed deduplication,
// so the hot loop does no per-extension string allocation. Symbol pruning per
// frame keeps the best few symbols above a tiny probability floor; the final
// sequence_log_prob score still uses the complete, unpruned probability matrix.
template<class Logit>
Reading beam_decode_visual(int steps, const std::string& alphabet, Logit logit, size_t width = 24) {
    if (width == 0) throw std::invalid_argument("invalid beam width");
    const int classes = int(alphabet.size() + 1);
    const double neg_inf = -std::numeric_limits<double>::infinity();
    std::vector<double> log_probs(size_t(steps) * size_t(classes));
    for (int t = 0; t < steps; ++t) {
        double* row = log_probs.data() + size_t(t) * classes;
        double maximum = neg_inf;
        for (int c = 0; c < classes; ++c) {
            const double value = logit(c, t);
            if (!std::isfinite(value)) throw std::runtime_error("invalid logits");
            row[c] = value;
            maximum = std::max(maximum, value);
        }
        double sum = 0.0;
        for (int c = 0; c < classes; ++c)
            sum += std::exp(row[c] - maximum);
        const double log_z = maximum + std::log(sum);
        for (int c = 0; c < classes; ++c)
            row[c] -= log_z;
    }

    constexpr int top_k = 10;
    constexpr double min_probability = 1e-4;
    const double cutoff_offset = std::log(min_probability);

    struct Symbol {
        double logp;
        int id;
    };
    std::vector<Symbol> symbols(static_cast<size_t>(classes), Symbol{});
    const size_t stride = size_t(steps) + 1;
    std::vector<char> extension(stride);

    std::vector<size_t> beam_len(width);
    std::vector<double> beam_blank(width, neg_inf), beam_symbol(width, neg_inf);
    std::vector<char> beam_text(width * stride);
    size_t beam_count = 1;
    beam_len[0] = 0;
    beam_blank[0] = 0.0;

    // Each beam contributes at most its own prefix plus one extension per kept symbol.
    const size_t pending_cap = width * size_t(top_k + 2) + 1;
    std::vector<size_t> pending_len(pending_cap);
    std::vector<double> pending_blank(pending_cap), pending_symbol(pending_cap);
    std::vector<double> pending_total(pending_cap);
    std::vector<char> pending_text(pending_cap * stride);
    std::vector<size_t> order(pending_cap);
    size_t table_size = 1;
    while (table_size < pending_cap * 2) table_size <<= 1;
    std::vector<int> table(table_size, -1);

    for (int t = 0; t < steps; ++t) {
        const double* row = log_probs.data() + size_t(t) * classes;
        double best_logp = row[0];
        for (int c = 1; c < classes; ++c) best_logp = std::max(best_logp, row[c]);
        const double cutoff = best_logp + cutoff_offset;
        int kept = 0;
        for (int c = 1; c < classes; ++c) {
            if (row[c] != neg_inf && row[c] >= cutoff)
                symbols[size_t(kept++)] = {row[c], c};
        }
        const int keep = std::min(kept, top_k);
        std::partial_sort(symbols.begin(), symbols.begin() + keep, symbols.begin() + kept,
            [](const Symbol& a, const Symbol& b) {
                return a.logp > b.logp || (a.logp == b.logp && a.id < b.id);
            });
        std::sort(symbols.begin(), symbols.begin() + keep,
            [](const Symbol& a, const Symbol& b) { return a.id < b.id; });

        std::fill(table.begin(), table.end(), -1);
        size_t pending_count = 0;
        auto find_pending = [&](const char* text, size_t len) {
            uint32_t hash = 2166136261u;
            for (size_t i = 0; i < len; ++i) {
                hash ^= static_cast<unsigned char>(text[i]);
                hash *= 16777619u;
            }
            size_t slot = hash & (table_size - 1);
            while (table[slot] >= 0) {
                const size_t index = size_t(table[slot]);
                if (pending_len[index] == len &&
                    std::memcmp(pending_text.data() + index * stride, text, len) == 0)
                    return index;
                slot = (slot + 1) & (table_size - 1);
            }
            if (pending_count == pending_cap)
                throw std::runtime_error("beam capacity exceeded");
            const size_t index = pending_count++;
            pending_len[index] = len;
            pending_blank[index] = neg_inf;
            pending_symbol[index] = neg_inf;
            if (len) std::memcpy(pending_text.data() + index * stride, text, len);
            table[slot] = int(index);
            return index;
        };

        for (size_t b = 0; b < beam_count; ++b) {
            const char* prefix = beam_text.data() + b * stride;
            const size_t len = beam_len[b];
            const double blank_mass = beam_blank[b];
            const double symbol_mass = beam_symbol[b];
            const double total = log_add_exp(blank_mass, symbol_mass);
            if (row[0] != neg_inf) {
                const size_t index = find_pending(prefix, len);
                pending_blank[index] = log_add_exp(pending_blank[index], total + row[0]);
            }
            for (int s = 0; s < keep; ++s) {
                const int symbol = symbols[size_t(s)].id;
                if (row[symbol] == neg_inf) continue;
                const char ch = alphabet[size_t(symbol - 1)];
                const bool repeated = len && prefix[len - 1] == ch;
                if (repeated && symbol_mass != neg_inf) {
                    const size_t index = find_pending(prefix, len);
                    pending_symbol[index] =
                        log_add_exp(pending_symbol[index], symbol_mass + row[symbol]);
                }
                if (repeated ? blank_mass != neg_inf : total != neg_inf) {
                    std::memcpy(extension.data(), prefix, len);
                    extension[len] = ch;
                    const size_t index = find_pending(extension.data(), len + 1);
                    const double mass = repeated ? blank_mass : total;
                    pending_symbol[index] =
                        log_add_exp(pending_symbol[index], mass + row[symbol]);
                }
            }
        }

        if (pending_count == 0) {
            beam_count = 0;
            break;
        }
        for (size_t i = 0; i < pending_count; ++i) {
            pending_total[i] = log_add_exp(pending_blank[i], pending_symbol[i]);
            order[i] = i;
        }
        auto better = [&](size_t a, size_t b) {
            if (pending_total[a] != pending_total[b])
                return pending_total[a] > pending_total[b];
            const char* ta = pending_text.data() + a * stride;
            const char* tb = pending_text.data() + b * stride;
            const size_t la = pending_len[a], lb = pending_len[b];
            const size_t common = std::min(la, lb);
            const int cmp = common ? std::memcmp(ta, tb, common) : 0;
            if (cmp != 0) return cmp < 0;
            return la < lb;
        };
        const size_t next_count = std::min(width, pending_count);
        if (next_count < pending_count)
            std::partial_sort(order.begin(), order.begin() + next_count,
                              order.begin() + pending_count, better);
        else
            std::sort(order.begin(), order.begin() + next_count, better);
        beam_count = next_count;
        for (size_t i = 0; i < next_count; ++i) {
            const size_t index = order[i];
            beam_len[i] = pending_len[index];
            beam_blank[i] = pending_blank[index];
            beam_symbol[i] = pending_symbol[index];
            if (pending_len[index])
                std::memcpy(beam_text.data() + i * stride,
                            pending_text.data() + index * stride, pending_len[index]);
        }
    }

    Reading result;
    if (beam_count == 0) return result;
    size_t winner = 0;
    double best = neg_inf;
    auto text_of = [&](size_t i) {
        return std::string_view(beam_text.data() + i * stride, beam_len[i]);
    };
    for (size_t b = 0; b < beam_count; ++b) {
        const double total = log_add_exp(beam_blank[b], beam_symbol[b]);
        if (total > best || (total == best && text_of(b) > text_of(winner))) {
            best = total;
            winner = b;
        }
    }
    result.text = std::string(text_of(winner));
    const double logp = sequence_log_prob(log_probs, steps, classes, alphabet, result.text);
    result.score = logp == neg_inf ? 0.0 : std::min(1.0, std::exp(logp));
    return result;
}
