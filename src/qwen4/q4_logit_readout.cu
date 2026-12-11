// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#include "q4_logit_readout.hpp"

#include <cuda_runtime.h>

namespace yskn_q4 {
namespace {

constexpr int kThreads = 256;

__global__ void gather_logits(const float* logits, const int32_t* ids, int n, float* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = logits[ids[i]];
}

// Pack the score and reversed token ID so integer max implements the full ordering.
// Comparing bits also preserves subnormal ordering in fast-math builds.
__device__ uint64_t logit_key(float logit, int id) {
  const uint32_t bits = __float_as_uint(logit);
  const uint32_t magnitude = bits & 0x7fffffffu;
  uint32_t score;
  if (magnitude > 0x7f800000u) score = 0;  // NaN
  else if (magnitude == 0) score = 0x80000000u;  // Both signs of zero
  else score = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
  return (uint64_t(score) << 32) | ~uint32_t(id);
}

__global__ void sort_logit_tiles(const float* logits, int vocab_size, int k, LogitTile* tiles) {
  __shared__ uint64_t keys[kLogitsPerTile];
  const int thread = threadIdx.x;
  const int start = blockIdx.x * kLogitsPerTile;
  for (int i = thread; i < kLogitsPerTile; i += kThreads) {
    const int id = start + i;
    keys[i] = id < vocab_size ? logit_key(logits[id], id) : 0;
  }
  __syncthreads();

  // Bitonic sort in shared memory. Each thread owns both elements of a compare-and-swap pair.
  for (int width = 2; width <= kLogitsPerTile; width *= 2) {
    for (int stride = width / 2; stride > 0; stride /= 2) {
      for (int pair = thread; pair < kLogitsPerTile / 2; pair += kThreads) {
        const int left = (pair / stride) * (2 * stride) + pair % stride;
        const int right = left + stride;
        const uint64_t a = keys[left];
        const uint64_t b = keys[right];
        if ((a < b) == ((left & width) == 0)) {
          keys[left] = b;
          keys[right] = a;
        }
      }
      __syncthreads();
    }
  }
  if (thread < k) tiles[blockIdx.x].keys[thread] = keys[thread];
  if (thread == 0) tiles[blockIdx.x].cursor = 0;
}

__global__ void merge_logit_tiles(const float* logits, LogitTile* tiles, int n_tiles, int k,
                                  int32_t* out_ids, float* out_vals) {
  __shared__ uint64_t best[kThreads];
  const int thread = threadIdx.x;
  // The global top k can only contain entries from each tile's first k.
  // A tile has advanced at most rank positions before the next winner is read.
  for (int rank = 0; rank < k; ++rank) {
    uint64_t key = 0;
    for (int tile = thread; tile < n_tiles; tile += kThreads) {
      const uint64_t head = tiles[tile].keys[tiles[tile].cursor];
      if (head > key) key = head;
    }
    best[thread] = key;
    __syncthreads();
    for (int stride = kThreads / 2; stride > 0; stride /= 2) {
      if (thread < stride && best[thread + stride] > best[thread]) best[thread] = best[thread + stride];
      __syncthreads();
    }
    if (thread == 0) {
      const int32_t id = static_cast<int32_t>(~uint32_t(best[0]));
      out_ids[rank] = id;
      out_vals[rank] = logits[id];
      ++tiles[id / kLogitsPerTile].cursor;
    }
    __syncthreads();
  }
}

}  // namespace

cudaError_t launch_q4_gather_logits(const float* logits, const int32_t* ids, int n, float* out, cudaStream_t stream) {
  gather_logits<<<1 + (n - 1) / kThreads, kThreads, 0, stream>>>(logits, ids, n, out);
  return cudaGetLastError();
}

cudaError_t launch_q4_topk_logits(const float* logits, int vocab_size, int k, LogitTile* tiles,
                                int32_t* out_ids, float* out_vals, cudaStream_t stream) {
  const int n_tiles = logit_tile_count(vocab_size);
  sort_logit_tiles<<<n_tiles, kThreads, 0, stream>>>(logits, vocab_size, k, tiles);
  const cudaError_t status = cudaGetLastError();
  if (status != cudaSuccess) return status;
  merge_logit_tiles<<<1, kThreads, 0, stream>>>(logits, tiles, n_tiles, k, out_ids, out_vals);
  return cudaGetLastError();
}

}  // namespace yskn_q4
