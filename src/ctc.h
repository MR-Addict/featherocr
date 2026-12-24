#pragma once

#include <cmath>
#include <stdexcept>
#include <string>
#include <algorithm>
#include <utility>
#include <vector>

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

// Keep CTC paths distinct by their last symbol until the final collapse.
// This allows a blank-separated repeated character to survive pruning.
template<class Logit, class Frequency>
Reading beam_decode(int steps, const std::string& alphabet, Logit logit, Frequency frequency) {
    struct Path {
        std::string text;
        int last;
        double mass;
    };
    constexpr size_t width = 24;
    struct Symbol { int id; double probability; };
    std::vector<Symbol> symbols(alphabet.size()+1);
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
    double total = 0, top = 0;
    Reading result;
    for (const auto& path : next) {
        double mass = path.mass;
        if (!code) mass *= std::pow(1. + frequency(path.text), 1.25);
        total += mass;
        if (mass > top) { top = mass; result.text = path.text; }
    }
    if (!result.text.empty()) {
        double adjusted = top*(1+result.text.size());
        result.score = adjusted/(adjusted + total-top + 1e-5*top);
    }
    return result;
}
