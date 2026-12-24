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
    return 0;
}
