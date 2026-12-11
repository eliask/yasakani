// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#include "q4_logit_readout.hpp"

#include <cstdio>

#define CHECK(condition) do { \
  if (!(condition)) { \
    std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #condition); \
    return 1; \
  } \
} while (false)

int main() {
  using namespace yskn_q4;
  constexpr int vocab = YSKN_Q4_VOCAB_SIZE;
  const int32_t tokens[] = {vocab - 1, 0, vocab - 1};
  const int32_t negative[] = {0, -1};
  const int32_t out_of_range[] = {0, vocab};
  int32_t ids[YSKN_Q4_MAX_LOGITS_TOPK] = {};
  float values[YSKN_Q4_MAX_LOGITS_TOPK] = {};

  CHECK(yskn_q4_get_selected_logits(nullptr, tokens, 3, values) == YSKN_Q4_ERR_INVALID_ARG);
  CHECK(yskn_q4_get_topk_logits(nullptr, 1, ids, values) == YSKN_Q4_ERR_INVALID_ARG);
  CHECK(valid_selected_logits_args(vocab, tokens, 3, values));
  CHECK(valid_selected_logits_args(3, ids, 3, values));
  CHECK(!valid_selected_logits_args(vocab, tokens, 0, values));
  CHECK(!valid_selected_logits_args(vocab, tokens, -1, values));
  CHECK(!valid_selected_logits_args(vocab, tokens, vocab + 1, values));
  CHECK(!valid_selected_logits_args(vocab, nullptr, 3, values));
  CHECK(!valid_selected_logits_args(vocab, tokens, 3, nullptr));
  CHECK(!valid_selected_logits_args(vocab, negative, 2, values));
  CHECK(!valid_selected_logits_args(vocab, out_of_range, 2, values));

  CHECK(valid_topk_logits_args(vocab, 1, ids, values));
  CHECK(valid_topk_logits_args(vocab, YSKN_Q4_MAX_LOGITS_TOPK, ids, values));
  CHECK(!valid_topk_logits_args(vocab, -1, ids, values));
  CHECK(!valid_topk_logits_args(vocab, 0, ids, values));
  CHECK(!valid_topk_logits_args(vocab, YSKN_Q4_MAX_LOGITS_TOPK + 1, ids, values));
  CHECK(!valid_topk_logits_args(3, 4, ids, values));
  CHECK(!valid_topk_logits_args(vocab, 1, nullptr, values));
  CHECK(!valid_topk_logits_args(vocab, 1, ids, nullptr));
  std::puts("Qwen4 logit readout argument checks passed");
}
