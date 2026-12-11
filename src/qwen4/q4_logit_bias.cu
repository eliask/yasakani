// SPDX-License-Identifier: Apache-2.0
#include "q4_kernels.cuh"
#include "q4_logit_bias.hpp"

namespace yskn_q4 {
namespace {

__global__ void apply_logit_bias(float* logits, const Q4LogitBias* entries, int n) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= static_cast<unsigned>(n)) return;
  const Q4LogitBias entry = entries[i];
  if (__float_as_uint(entry.bias) == 0xff800000u) {
    logits[entry.token_id] = entry.bias;
  } else {
    logits[entry.token_id] = logits[entry.token_id] + entry.bias;
  }
}

}  // namespace

cudaError_t launch_q4_logit_bias(float* logits, const Q4LogitBias* entries, int n, cudaStream_t stream) {
  if (n == 0) return cudaSuccess;
  constexpr unsigned threads = 128;
  apply_logit_bias<<<(static_cast<unsigned>(n) + threads - 1) / threads, threads, 0, stream>>>(logits, entries, n);
  return cudaGetLastError();
}

}  // namespace yskn_q4
