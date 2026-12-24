#include "ctc.h"
#include <vector>

int main() {
    auto read = [](std::vector<int> ids) {
        return decode(ids.size(), "01aA", [&](int c, int t) { return ids[t] == c ? 10.f : 0.f; });
    };
    if (!read({0, 0}).text.empty()) return 1;
    if (read({1, 1, 0, 1, 2, 2, 0, 3, 4}).text != "001aA") return 2;
    if (read({1}).score < .99) return 3;
    if (read({0, 0}).score != 0) return 4;
    auto uncertain = decode(2, "A", [](int c, int t) { return t ? 0.f : 10.f*c; });
    if (uncertain.text != "A" || std::abs(uncertain.score - .5) > .001) return 5;
    auto neutral = [](const std::string&) { return 0; };
    auto beam = [&](std::vector<int> ids) {
        return beam_decode(ids.size(), "01aA", [&](int c, int t) { return ids[t] == c ? 12.f : 0.f; }, neutral);
    };
    if (!beam({0,0,0}).text.empty()) return 6;
    if (beam({1,1,0,1,2,2,0,3,4}).text != "001aA") return 7;
    if (beam({1,2,3,4,1,2,3,4,1,2,3,4}).text != "01aA01aA01aA") return 8;
    auto common = [](const std::string& s) { return s == "AB" ? 50 : 0; };
    auto ambiguous = [](int c, int t) {
        if (t == 0) return c == 1 ? 2.f : (c == 2 ? 1.f : -12.f);
        return c == 3 ? 12.f : 0.f;
    };
    if (beam_decode(2, "1AB", ambiguous, common).text != "1B") return 9;
    if (beam_decode(2, "CAB", ambiguous, common).text != "AB") return 12;
    auto tie = beam_decode(1, "AB", [](int c,int){return c ? 1.f : 0.f;}, neutral);
    if (!(tie.score > 0 && tie.score < 1)) return 10;
    try {
        beam_decode(1, "A", [](int,int){return NAN;}, neutral);
        return 11;
    } catch (const std::runtime_error&) {}
    return 0;
}
