// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#include "q4_logit_readout.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

using namespace yskn_q4;

static void check_cuda(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
    std::exit(1);
  }
}

static void check_value(float actual, float expected, int index) {
  if (std::memcmp(&actual, &expected, sizeof(float)) != 0) {
    std::fprintf(stderr, "Logit %d: expected %a, got %a\n", index, expected, actual);
    std::exit(1);
  }
}

static void check_row(const std::vector<float>& row, cudaStream_t stream) {
  const int vocab = static_cast<int>(row.size());
  const int max_k = std::min(vocab, YSKN_Q4_MAX_LOGITS_TOPK);
  const int32_t queries[] = {vocab - 1, 0, vocab / 2, vocab - 1};
  int32_t ids[YSKN_Q4_MAX_LOGITS_TOPK];
  float vals[YSKN_Q4_MAX_LOGITS_TOPK];
  float *d_row, *d_vals;
  int32_t *d_queries, *d_ids;
  LogitTile* d_tiles;
  check_cuda(cudaMalloc(&d_row, row.size() * sizeof(float)));
  check_cuda(cudaMalloc(&d_queries, sizeof(queries)));
  check_cuda(cudaMalloc(&d_vals, sizeof(vals)));
  check_cuda(cudaMalloc(&d_ids, sizeof(ids)));
  check_cuda(cudaMalloc(&d_tiles, logit_tile_count(vocab) * sizeof(LogitTile)));

  check_cuda(cudaMemcpyAsync(d_row, row.data(), row.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  check_cuda(cudaMemcpyAsync(d_queries, queries, sizeof(queries), cudaMemcpyHostToDevice, stream));
  constexpr int n_queries = sizeof(queries) / sizeof(queries[0]);
  check_cuda(launch_q4_gather_logits(d_row, d_queries, n_queries, d_vals, stream));
  check_cuda(cudaMemcpyAsync(vals, d_vals, n_queries * sizeof(float), cudaMemcpyDeviceToHost, stream));
  check_cuda(cudaStreamSynchronize(stream));
  for (int i = 0; i < n_queries; ++i) check_value(vals[i], row[queries[i]], i);

  std::vector<int32_t> expected(vocab);
  std::iota(expected.begin(), expected.end(), 0);
  std::partial_sort(expected.begin(), expected.begin() + max_k, expected.end(), [&](int a, int b) {
    const float lhs = row[a], rhs = row[b];
    if (std::isnan(lhs)) return std::isnan(rhs) && a < b;
    if (std::isnan(rhs)) return true;
    return lhs == rhs ? a < b : lhs > rhs;
  });
  for (int k : {1, max_k}) {
    check_cuda(launch_q4_topk_logits(d_row, vocab, k, d_tiles, d_ids, d_vals, stream));
    check_cuda(cudaMemcpyAsync(ids, d_ids, k * sizeof(ids[0]), cudaMemcpyDeviceToHost, stream));
    check_cuda(cudaMemcpyAsync(vals, d_vals, k * sizeof(vals[0]), cudaMemcpyDeviceToHost, stream));
    check_cuda(cudaStreamSynchronize(stream));
    for (int i = 0; i < k; ++i) {
      if (ids[i] != expected[i]) {
        std::fprintf(stderr, "Top-k rank %d: expected token %d, got %d\n", i, expected[i], ids[i]);
        std::exit(1);
      }
      check_value(vals[i], row[ids[i]], i);
    }
  }
  check_cuda(cudaFree(d_tiles));
  check_cuda(cudaFree(d_ids));
  check_cuda(cudaFree(d_vals));
  check_cuda(cudaFree(d_queries));
  check_cuda(cudaFree(d_row));
}

int main() {
  cudaStream_t stream;
  check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float subnormal = std::numeric_limits<float>::denorm_min();
  check_row({nan, -0.0f, 0.0f, -inf, -subnormal, subnormal, inf, nan}, stream);
  check_row(std::vector<float>(YSKN_Q4_VOCAB_SIZE, -inf), stream);
  std::vector<float> row(257 * kLogitsPerTile + 1);
  for (int i = 0; i < static_cast<int>(row.size()); ++i) row[i] = float(i % 4093 - 2046);
  row[kLogitsPerTile] = row.back() = inf;
  check_row(row, stream);
  check_cuda(cudaStreamDestroy(stream));
  std::puts("Qwen4 GPU logit gather and top-k match the CPU reference");
}
