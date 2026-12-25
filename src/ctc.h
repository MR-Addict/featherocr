#pragma once

#include <cmath>
#include <stdexcept>
#include <string>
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
