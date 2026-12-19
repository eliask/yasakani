// SPDX-License-Identifier: Apache-2.0
#include "../window.hpp"
#include <array>
#include <cstdio>
#include <stdexcept>

using namespace yskn::nano;

static void check(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}

int main() try {
    const std::array<Token, 6> input{9, 10, 20, 30, 40, 50};
    const std::array<Token, 6> draws{10, 20, 77, 40, 50, 60};
    check(verified(input, draws, 2) == 3, "discard every row after the first mismatch");
    check(verified(input, draws, 20) == 2, "stop at EOS even when later rows agree");
    check(verified(input, draws, 77) == 3, "keep EOS when it corrects a draft");
    check(verified(input, std::array<Token, 6>{10, 20, 30, 40, 50, 60}, 2) == 6,
          "bonus token after a fully accepted window");
    check(verified(input, std::array<Token, 6>{1, 20, 30, 40, 50, 60}, 2) == 1,
          "a wrong first draft still advances the target by one");

    // No known suffix: return control to the neural drafter.
    const std::array<Token, 16> line{31, 32, 33, 34, 35, 36, 37, 38, 81, 82, 83, 84, 85, 86, 87, 88};
    History history(line);
    check(history.propose(107, 16).empty(), "invented continuation");
    history.append(std::span(line).first(7));
    const auto draft = history.propose(38, 16);
    check(draft.size() >= 6 && std::equal(draft.begin(), draft.begin() + 6, line.begin() + 8),
          "lost the prior record's continuation");
    check(history.propose(38, 1).empty(), "one free row must hold the anchor");
    check(history.propose(38, 4).size() <= 3, "read beyond the context");
    History unrelated{Tokens(line).first(7)};
    check(unrelated.propose(38, 16).empty(), "a new request inherited the last answer");
    // The next record starts with a different field. Exact suffix copies
    // cannot follow it, but the other fields have followed a stable period.
    std::vector<Token> stream;
    const std::array<Token, 9> fields{61, 2, 77, 91, 23, 51, 42, 22, 73};
    for (int n = 0; n < 7; ++n) {
        stream.push_back(700 + 9 * n);
        stream.insert(stream.end(), fields.begin(), fields.end());
    }
    History series(stream);
    const auto next = series.propose(1229, 10);
    check(next.size() == fields.size() && std::equal(next.begin(), next.end(), fields.begin()),
          "failed to resume a repeating record after a changing field");
    check(series.propose(1229, 3).size() <= 2, "repeated record crossed the last two rows");
    std::puts("Nano: verified prefix, bonus, EOS, bounds and request isolation passed");
    return 0;
} catch (const std::exception& ex) {
    std::fprintf(stderr, "Nano test: %s\n", ex.what());
    return 1;
}
