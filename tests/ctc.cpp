#include "ctc.h"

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
    auto visual = [&](std::vector<int> ids) {
        return beam_decode_visual(ids.size(), "01aA",
            [&](int c, int t) { return ids[t] == c ? 12.f : 0.f; }, 24);
    };
    if (!visual({0,0,0}).text.empty()) return 30;
    if (visual({1,1,0,1,2,2,0,3,4}).text != "001aA") return 31;
    if (visual({1,2,3,4,1,2,3,4,1,2,3,4,1,2,3,4,1,2,3,4,1,2,3,4}).text
            != "01aA01aA01aA01aA01aA01aA") return 32;
    auto uncertain_visual = beam_decode_visual(1, "AB", [](int c, int) { return c ? 1.f : 0.f; });
    if (!(uncertain_visual.score > 0 && uncertain_visual.score < 1)) return 33;
    auto confident_visual = visual({1});
    if (confident_visual.text != "0" || confident_visual.score < .99) return 34;
    try {
        beam_decode_visual(1, "A", [](int,int){return NAN;});
        return 35;
    } catch (const std::runtime_error&) {}
    // Full 62-symbol alphabet with low-probability noise symbols.
    std::string wide;
    for (char c = '0'; c <= '9'; ++c) wide += c;
    for (char c = 'a'; c <= 'z'; ++c) wide += c;
    for (char c = 'A'; c <= 'Z'; ++c) wide += c;
    const int id_h = 1 + 10 + 26 + ('H' - 'A');
    const int id_i = 1 + 10 + ('i' - 'a');
    auto wide_visual = [&](std::vector<int> ids) {
        return beam_decode_visual(ids.size(), wide,
            [&](int c, int t) { return ids[t] == c ? 10.f : 0.f; }, 24);
    };
    if (wide_visual({id_h, 0, id_i}).text != "Hi") return 36;
    return 0;
}
