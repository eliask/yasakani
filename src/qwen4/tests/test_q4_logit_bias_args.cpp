// SPDX-License-Identifier: Apache-2.0
#include "q4_logit_bias.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>

using namespace yskn_q4;

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); std::exit(1); } } while (0)

template <typename F>
void expect_invalid(F fn) {
  try {
    fn();
  } catch (const std::invalid_argument&) {
    return;
  }
  CHECK(false);
}

int main() {
  constexpr int V = 248320;
  constexpr float inf = std::numeric_limits<float>::infinity();
  constexpr float nan = std::numeric_limits<float>::quiet_NaN();
  const int32_t ids[] = {V - 1, 0, 65536, 65535, 127};
  const float biases[] = {2.0f, -inf, -4.0f, -0.0f, +0.0f};
  const auto entries = q4_validate_logit_bias(ids, biases, 5, V);
  CHECK(entries.size() == 5);
  CHECK(entries[0].token_id == 0 && entries[0].bias == -inf);
  CHECK(entries[1].token_id == 127 && !std::signbit(entries[1].bias));
  CHECK(entries[2].token_id == 65535 && std::signbit(entries[2].bias));
  CHECK(entries[3].token_id == 65536 && entries[3].bias == -4.0f);
  CHECK(entries[4].token_id == V - 1 && entries[4].bias == 2.0f);

  const int32_t duplicates[] = {1, 3, 1};
  expect_invalid([&] { q4_validate_logit_bias(duplicates, biases, 3, V); });
  for (int32_t id : {-1, V, std::numeric_limits<int32_t>::max()}) {
    expect_invalid([&] { q4_validate_logit_bias(&id, biases, 1, V); });
  }
  for (float val : {inf, nan, -nan}) {
    expect_invalid([&] { q4_validate_logit_bias(ids, &val, 1, V); });
  }
  expect_invalid([&] { q4_validate_logit_bias(nullptr, biases, 1, V); });
  expect_invalid([&] { q4_validate_logit_bias(ids, nullptr, 1, V); });
  expect_invalid([&] { q4_validate_logit_bias(ids, biases, -1, V); });
  expect_invalid([&] { q4_validate_logit_bias(ids, biases, V + 1, V); });
  CHECK(q4_validate_logit_bias(nullptr, nullptr, 0, V).empty());
  CHECK(q4_validate_logit_bias(ids, biases, 0, V).empty());

  const auto merged = q4_output_logit_bias(entries, {1, V - 1}, V);
  CHECK(merged.entries.size() == 6);
  CHECK(merged.entries.back().bias == -inf);
  CHECK(merged.blocked == (std::vector<int32_t>{0, 1, V - 1}));
  CHECK(merged.first_unblocked == 2);
  const auto only_suppress = q4_output_logit_bias({}, {1, V - 1}, V);
  CHECK(only_suppress.entries.size() == 2 && only_suppress.first_unblocked == 0);
  const auto only_bias = q4_output_logit_bias(entries, {}, V);
  CHECK(only_bias.entries.back().bias == 2.0f);
  const auto cleared = q4_output_logit_bias({}, {}, V);
  CHECK(cleared.entries.empty() && cleared.blocked.empty());
  expect_invalid([&] { q4_output_logit_bias({{0, -inf}, {1, -inf}}, {2}, 3); });
  CHECK(q4_output_logit_bias({{0, -inf}, {1, -inf}}, {}, 3).first_unblocked == 2);
  std::puts("Qwen4 logit bias validation and suppression precedence passed");
}
