// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <stdexcept>

#define YSKN_Q4_HYBRID_LOOKUP_ONLY
#include "../qwen4/engine_qwen4.hpp"
#undef YSKN_Q4_HYBRID_LOOKUP_ONLY

namespace yskn::nano {
using Token = int32_t;
using Tokens = std::span<const Token>;
constexpr int max_rows = 16;

// Only a matching prefix and the draw immediately following it are valid.
// Rejected rows never enter history, including when the correction is EOS.
inline int verified(Tokens input, Tokens draws, Token eos) {
    if (input.empty() || input.size() != draws.size()) throw std::invalid_argument("invalid verify window");
    size_t keep = 1;
    while (keep < input.size() && draws[keep - 1] != eos && input[keep] == draws[keep - 1]) ++keep;
    return static_cast<int>(keep);
}

class History {
    yskn_q4::PromptNgramLookup index_;
    std::array<Token, max_rows - 1> proposal_{};

    // Find a recent repeating record, allowing a few edited fields. Score
    // the recent suffix, not the entire chat. A short period is preferable
    // to an equally good multiple of it. Avoid scanning a large context.
    int stride() const {
        const auto& h = index_.tokens();
        const int n = index_.size();
        int best = 0, score = 0;
        for (int gap = 5; gap <= std::min(160, n / 3); ++gap) {
            const int length = std::min(64, 2 * gap);
            int hits = 0;
            for (int i = n - 1; i >= n - length; --i)
                hits += h[i] == h[i - gap];
            if (hits * 4 < 3 * length) continue;
            const int rank = hits * 1000 / length - gap;
            if (rank > score) { best = gap; score = rank; }
        }
        return best;
    }

public:
    explicit History(Tokens prompt) {
        index_.set_active_min_n(5);
        append(prompt);
    }
    void append(Tokens tokens) {
        for (Token token : tokens) index_.append_token(token);
    }
    // The index ends immediately before the frontier, not after it. A
    // contiguous suffix match proposes rows; it never commits any of them.
    Tokens propose(Token frontier, int room) {
        const int cap = std::min(room, max_rows) - 1;
        if (cap < 5) return {};
        const auto& h = index_.tokens();
        const int n = index_.size();
        if (const int gap = stride()) {
            // Never include an unobserved row. At a column which has been
            // changing, stop early and let the target supply the next value.
            int k = 0;
            for (; k < cap && k + 1 < gap; ++k) {
                const int i = n + k + 1 - gap;
                if (h[i] != h[i - gap] && h[i - gap] != h[i - 2 * gap]) break;
                proposal_[k] = h[i];
            }
            if (k >= 4) return Tokens(proposal_).first(k);
            return {};
        }
        int count, len, pos;
        uint64_t key;
        if (!index_.find_match_longest(frontier, 8, 5, cap, proposal_.data(), count, len, key, pos))
            return {};
        return Tokens(proposal_).first(count);
    }
};
}  // namespace yskn::nano
