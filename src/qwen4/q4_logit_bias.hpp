// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <vector>

namespace yskn_q4 {

struct Q4LogitBias {
  int32_t token_id;
  float bias;
};

inline std::vector<Q4LogitBias> q4_validate_logit_bias(
    const int32_t* ids, const float* biases, int n, int vocab_size) {
  if (n < 0 || n > vocab_size || (n > 0 && (!ids || !biases))) {
    throw std::invalid_argument("Invalid yskn_q4_set_logit_bias arguments");
  }
  std::vector<Q4LogitBias> entries;
  entries.reserve(n);
  for (int i = 0; i < n; ++i) {
    const int32_t id = ids[i];
    if (id < 0 || id >= vocab_size) {
      throw std::invalid_argument("Logit bias token ID out of range");
    }
    // Test the FP32 bits so validation also works in fast-math host builds.
    uint32_t bits;
    std::memcpy(&bits, &biases[i], sizeof(bits));
    if ((bits & 0x7fffffffu) >= 0x7f800000u && bits != 0xff800000u) {
      throw std::invalid_argument("Logit bias must be finite or negative infinity");
    }
    entries.push_back({id, biases[i]});
  }
  auto by_id = [](const Q4LogitBias& a, const Q4LogitBias& b) { return a.token_id < b.token_id; };
  std::sort(entries.begin(), entries.end(), by_id);
  if (std::adjacent_find(entries.begin(), entries.end(), [](const Q4LogitBias& a, const Q4LogitBias& b) {
        return a.token_id == b.token_id;
      }) != entries.end()) {
    throw std::invalid_argument("Duplicate logit bias token ID");
  }
  return entries;
}

struct Q4OutputLogitBias {
  std::vector<Q4LogitBias> entries;
  std::vector<int32_t> blocked;
  int32_t first_unblocked = 0;
};

// Both inputs are sorted and unique. Legacy suppression takes precedence on overlap.
inline Q4OutputLogitBias q4_output_logit_bias(const std::vector<Q4LogitBias>& bias,
                                             const std::vector<int32_t>& suppress, int vocab_size) {
  constexpr float neg_inf = -std::numeric_limits<float>::infinity();
  std::vector<Q4LogitBias> suppression;
  suppression.reserve(suppress.size());
  for (int32_t id : suppress) suppression.push_back({id, neg_inf});

  Q4OutputLogitBias out;
  std::set_union(suppression.begin(), suppression.end(), bias.begin(), bias.end(),
                 std::back_inserter(out.entries),
                 [](const Q4LogitBias& a, const Q4LogitBias& b) { return a.token_id < b.token_id; });
  for (const auto& entry : out.entries) {
    uint32_t bits;
    std::memcpy(&bits, &entry.bias, sizeof(bits));
    if (bits != 0xff800000u) continue;
    out.blocked.push_back(entry.token_id);
    if (entry.token_id == out.first_unblocked) ++out.first_unblocked;
  }
  if (out.first_unblocked == vocab_size) {
    throw std::invalid_argument("Logit bias and suppression must leave at least one unblocked token");
  }
  return out;
}

}  // namespace yskn_q4
