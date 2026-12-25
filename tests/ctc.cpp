#include "ctc.h"
#include <vector>

int main() {
    // Two frames collapse to A in three ways; AA requires an intervening blank.
    std::vector<double> p{.3,.7,.4,.6,.2,.8};
    std::vector<double> two(p.begin(),p.begin()+4);
    if (std::abs(sequence_mass(two,2,"A","A")-.88)>1e-12) return 20;
    if (sequence_mass(two,2,"A","AA")!=0) return 21;
    if (std::abs(sequence_mass(p,3,"A","AA")-.224)>1e-12) return 22;
    if (std::abs(sequence_mass(p,3,"A","")-.024)>1e-12) return 23;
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
    Evidence e{};
    if (beam_decode(2,"CAB",ambiguous,common,&e).text!="AB" || !e[14]) return 24;
    for (double v : e) if (!std::isfinite(v)) return 25;
    auto tie = beam_decode(1, "AB", [](int c,int){return c ? 1.f : 0.f;}, neutral);
    if (!(tie.score > 0 && tie.score < 1)) return 10;
    try {
        beam_decode(1, "A", [](int,int){return NAN;}, neutral);
        return 11;
    } catch (const std::runtime_error&) {}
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
