#pragma once

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <algorithm>
#include <unordered_map>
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

// Sum all alignments for a single hypothesis, including alignments pruned by the beam.
inline double sequence_mass(const std::vector<double>& probabilities, int steps,
                            const std::string& alphabet, const std::string& text) {
    if (steps<0 || probabilities.size()!=size_t(steps)*(alphabet.size()+1))
        throw std::invalid_argument("invalid probability matrix");
    std::vector<size_t> state(2*text.size()+1);
    for (size_t i=0; i<text.size(); ++i) {
        auto symbol=alphabet.find(text[i]);
        if (symbol==std::string::npos) return 0.;
        state[2*i+1] = symbol+1;
    }
    std::vector<double> dp(state.size());
    dp[0] = 1;
    for (int t=0; t<steps; ++t) {
        for (size_t i=state.size(); i-- > 0;) {
            if (i) dp[i] += dp[i-1];
            if (i>=2 && state[i] && state[i]!=state[i-2]) dp[i] += dp[i-2];
            dp[i] *= probabilities[t*(alphabet.size()+1)+state[i]];
        }
    }
    return dp.back() + (text.empty() ? 0. : dp[state.size()-2]);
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
    std::vector<double> dp(size, neg_inf), next(size, neg_inf);
    dp[0] = log_probs[states[0]];
    if (size > 1) dp[1] = log_probs[states[1]];
    for (int t = 1; t < steps; ++t) {
        const double* row = log_probs.data() + size_t(t) * classes;
        std::fill(next.begin(), next.end(), neg_inf);
        for (size_t i = 0; i < size; ++i) {
            double value = dp[i];
            if (i) value = log_add_exp(value, dp[i-1]);
            if (i >= 2 && states[i] != 0 && states[i] != states[i-2])
                value = log_add_exp(value, dp[i-2]);
            if (value != neg_inf && row[states[i]] != neg_inf)
                next[i] = value + row[states[i]];
        }
        dp.swap(next);
    }
    return size == 1 ? dp[0] : log_add_exp(dp[size-1], dp[size-2]);
}

// Pure-visual CTC prefix beam search (beam_width=24) in log domain.
template<class Logit>
Reading beam_decode_visual(int steps, const std::string& alphabet, Logit logit, size_t width = 24) {
    if (width == 0) throw std::invalid_argument("invalid beam width");
    const int classes = int(alphabet.size() + 1);
    const double neg_inf = -std::numeric_limits<double>::infinity();
    std::vector<double> log_probs(size_t(steps) * size_t(classes));
    for (int t = 0; t < steps; ++t) {
        double maximum = neg_inf;
        for (int c = 0; c < classes; ++c) {
            const double value = logit(c, t);
            if (!std::isfinite(value)) throw std::runtime_error("invalid logits");
            log_probs[size_t(t) * classes + c] = value;
            maximum = std::max(maximum, value);
        }
        double sum = 0.0;
        for (int c = 0; c < classes; ++c)
            sum += std::exp(log_probs[size_t(t) * classes + c] - maximum);
        const double log_z = maximum + std::log(sum);
        for (int c = 0; c < classes; ++c)
            log_probs[size_t(t) * classes + c] -= log_z;
    }
    struct Mass {
        double blank = -std::numeric_limits<double>::infinity();
        double symbol = -std::numeric_limits<double>::infinity();
    };
    std::unordered_map<std::string, Mass> beam;
    beam.reserve(width * 2);
    beam[""].blank = 0.0;
    std::unordered_map<std::string, Mass> pending;
    pending.reserve(width * 70);
    for (int t = 0; t < steps; ++t) {
        const double* row = log_probs.data() + size_t(t) * classes;
        pending.clear();
        for (const auto& item : beam) {
            const std::string& prefix = item.first;
            const double blank_mass = item.second.blank;
            const double symbol_mass = item.second.symbol;
            const double total = log_add_exp(blank_mass, symbol_mass);
            if (row[0] != neg_inf) {
                Mass& m = pending[prefix];
                m.blank = log_add_exp(m.blank, total + row[0]);
            }
            for (int symbol = 1; symbol < classes; ++symbol) {
                if (row[symbol] == neg_inf) continue;
                const char ch = alphabet[size_t(symbol - 1)];
                if (!prefix.empty() && prefix.back() == ch) {
                    Mass& same = pending[prefix];
                    if (symbol_mass != neg_inf)
                        same.symbol = log_add_exp(same.symbol, symbol_mass + row[symbol]);
                    if (blank_mass != neg_inf) {
                        std::string extended = prefix;
                        extended.push_back(ch);
                        Mass& m = pending[extended];
                        m.symbol = log_add_exp(m.symbol, blank_mass + row[symbol]);
                    }
                } else if (total != neg_inf) {
                    std::string extended = prefix;
                    extended.push_back(ch);
                    Mass& m = pending[extended];
                    m.symbol = log_add_exp(m.symbol, total + row[symbol]);
                }
            }
        }
        std::vector<std::pair<std::string, Mass>> ranked;
        ranked.reserve(pending.size());
        for (auto& entry : pending) ranked.push_back(entry);
        std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
            const double ta = log_add_exp(a.second.blank, a.second.symbol);
            const double tb = log_add_exp(b.second.blank, b.second.symbol);
            if (ta != tb) return ta > tb;
            return a.first < b.first;
        });
        if (ranked.size() > width) ranked.resize(width);
        beam.clear();
        beam.reserve(ranked.size() * 2);
        for (auto& entry : ranked) beam.emplace(std::move(entry.first), entry.second);
    }
    const auto* winner = &*beam.begin();
    double best = neg_inf;
    for (const auto& item : beam) {
        const double total = log_add_exp(item.second.blank, item.second.symbol);
        if (total > best || (total == best && item.first > winner->first)) {
            best = total;
            winner = &item;
        }
    }
    Reading result;
    result.text = winner->first;
    const double logp = sequence_log_prob(log_probs, steps, classes, alphabet, result.text);
    result.score = logp == neg_inf ? 0.0 : std::min(1.0, std::exp(logp));
    return result;
}

// Feature order is part of the model configuration. Keep visual support separate
// from the word frequency boost, even when the two rankings disagree.
using Evidence = std::array<double, 15>;

// Keep CTC paths distinct by their last symbol until the final collapse.
// This allows a blank-separated repeated character to survive pruning.
template<class Logit, class Frequency>
Reading beam_decode(int steps, const std::string& alphabet, Logit logit, Frequency frequency,
                    Evidence* evidence=nullptr) {
    struct Path {
        std::string text;
        int last;
        double mass;
    };
    constexpr size_t width = 24;
    struct Symbol { int id; double probability; };
    std::vector<Symbol> symbols(alphabet.size()+1);
    std::vector<double> probs;
    if (evidence) {
        evidence->fill(0.);
        probs.reserve(steps*symbols.size());
    }
    double entropy=0, weakest=1;
    std::vector<Path> paths{{"", 0, 1.}}, next;
    next.reserve(width*7);
    auto higher = [](const Path& a, const Path& b) { return a.mass > b.mass; };
    for (int t = 0; t < steps; ++t) {
        double maximum = logit(0,t);
        for (size_t c = 0; c < symbols.size(); ++c) {
            const double value = logit(c,t);
            if (!std::isfinite(value)) throw std::runtime_error("invalid logits");
            maximum = std::max(maximum, value);
            symbols[c] = {int(c), value};
        }
        double sum = 0;
        for (auto& symbol : symbols) {
            symbol.probability = std::exp(symbol.probability-maximum);
            sum += symbol.probability;
        }
        if (evidence) {
            weakest = std::min(weakest,1/sum);
            for (auto s : symbols) {
                double p = s.probability/sum;
                probs.push_back(p);
                if (p>0) entropy -= p*std::log(p);
            }
        }
        const auto end = symbols.begin() + std::min<size_t>(7, symbols.size());
        std::partial_sort(symbols.begin(), end, symbols.end(), [](const Symbol& a, const Symbol& b) {
            return a.probability > b.probability || (a.probability == b.probability && a.id < b.id);
        });
        next.clear();
        for (auto it = symbols.begin(); it != end && it->probability >= .00015*sum; ++it) {
            const size_t first = next.size();
            for (const auto& path : paths) {
                auto text = path.text;
                if (it->id && it->id != path.last) text += alphabet[it->id-1];
                const double mass = path.mass*it->probability/sum;
                auto match = std::find_if(next.begin()+first, next.end(), [&](const Path& p) {
                    return p.text == text;
                });
                if (match != next.end()) match->mass += mass;
                else next.push_back({std::move(text), it->id, mass});
            }
        }
        if (next.size() > width) {
            std::partial_sort(next.begin(), next.begin()+width, next.end(), higher);
            next.resize(width);
        }
        paths.swap(next);
    }
    next.clear();
    for (const auto& path : paths) {
        auto match = std::find_if(next.begin(), next.end(), [&](const Path& p) { return p.text == path.text; });
        if (match == next.end()) next.push_back(path);
        else match->mass += path.mass;
    }
    const auto winner = std::max_element(next.begin(), next.end(), [](const Path& a, const Path& b) {
        return a.mass < b.mass;
    });
    const bool code = winner->text.find_first_of("0123456789") != std::string::npos;
    double total = 0, top = 0, second = 0, visual = 0, kept = 0;
    Reading result;
    for (const auto& path : next) {
        double mass = path.mass;
        kept += mass;
        if (!code) mass *= std::min(200., std::pow(1. + frequency(path.text), 1.25));
        total += mass;
        if (mass > top) {
            second=top; top=mass; result.text=path.text; visual=path.mass;
        } else second=std::max(second,mass);
    }
    if (!result.text.empty()) {
        double adjusted = top*(1+result.text.size());
        result.score = adjusted/(adjusted + total-top + 1e-5*top);
        if (evidence) {
            const auto& s=result.text;
            double p=sequence_mass(probs,steps,alphabet,s);
            bool digit=s.find_first_of("0123456789")!=std::string::npos;
            bool lower=s.find_first_of("abcdefghijklmnopqrstuvwxyz")!=std::string::npos;
            bool upper=s.find_first_of("ABCDEFGHIJKLMNOPQRSTUVWXYZ")!=std::string::npos;
            *evidence={1.,std::log(top/(total-top+1e-5*top)),std::log1p(s.size()),
                std::log((p+1e-10)/(1.-std::min(1.,p)+1e-10)),std::log(top/visual),
                std::log(winner->mass/visual),entropy,weakest,kept,
                std::log(top/(second+1e-5*top)),double(digit),double(digit&&(lower||upper)),
                double(lower&&upper),double(frequency(s)>0),double(s!=winner->text)};
        }
    }
    return result;
}
