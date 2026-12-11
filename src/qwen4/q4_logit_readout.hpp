// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#pragma once

#include "yskn_qwen4_abi.h"

#include <cuda_runtime_api.h>

namespace yskn_q4 {

inline bool valid_selected_logits_args(int vocab_size, const int32_t* ids, int n, const float* out) {
  if (!ids || !out || n < 1 || n > vocab_size) return false;
  for (int i = 0; i < n; ++i) {
    if (ids[i] < 0 || ids[i] >= vocab_size) return false;
  }
  return true;
}

inline bool valid_topk_logits_args(int vocab_size, int k, const int32_t* ids, const float* vals) {
  return ids && vals && k >= 1 && k <= vocab_size && k <= YSKN_Q4_MAX_LOGITS_TOPK;
}

constexpr int kLogitsPerTile = 1024;

inline int logit_tile_count(int vocab_size) { return 1 + (vocab_size - 1) / kLogitsPerTile; }

struct LogitTile {
  uint64_t keys[YSKN_Q4_MAX_LOGITS_TOPK];
  int cursor;
};

cudaError_t launch_q4_gather_logits(const float* logits, const int32_t* ids, int n, float* out, cudaStream_t stream);
cudaError_t launch_q4_topk_logits(const float* logits, int vocab_size, int k, LogitTile* tiles,
                                int32_t* out_ids, float* out_vals, cudaStream_t stream);

}  // namespace yskn_q4
