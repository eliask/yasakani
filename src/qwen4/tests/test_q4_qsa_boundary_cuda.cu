// SPDX-License-Identifier: Apache-2.0
#include "q4_kernels.cuh"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace yskn_q4;

constexpr int kCtx = 2064;
constexpr int kWidth = 4096;
constexpr int kRows = 8;
constexpr int kSelected = 2051;

void check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(2);
  }
}

template <typename T> T* zeroed(size_t count) {
  T* result = nullptr;
  check(cudaMalloc(&result, count * sizeof(T)));
  check(cudaMemset(result, 0, count * sizeof(T)));
  return result;
}

int main() {
  constexpr size_t kv_size = 2 * kCtx * 256;
  auto* keys = zeroed<uint16_t>(kv_size);
  auto* vals = zeroed<uint16_t>(kv_size);
  auto* q = zeroed<float>(kRows * kWidth);
  auto* g = zeroed<float>(kRows * kWidth);
  auto* m = zeroed<float>(kRows * 16 * 64);
  auto* l = zeroed<float>(kRows * 16 * 64);
  auto* o = zeroed<float>(kRows * 16 * 64 * 256);
  auto* out = zeroed<float>(kRows * kWidth);
  auto* pos = zeroed<int32_t>(1);
  auto* selected = zeroed<int32_t>(kRows * kSelected);
  // Zero queries, keys, and gates make attention average its visible values and scale by 1/2.
  // Give key 0 a distinctive value and omit it from the supplied sparse indices.
  std::vector<uint16_t> host_vals(kv_size, 0x3f80u);  // BF16 1.0
  for (int h = 0; h < 2; ++h)
    for (int d = 0; d < 256; ++d)
      host_vals[(h * kCtx) * 256 + d] = 0x4480u;  // BF16 1024.0 at key 0
  std::vector<int32_t> indices(kRows * kSelected);
  for (int i = 0; i < int(indices.size()); ++i) indices[i] = 1 + i % kSelected;
  check(cudaMemcpy(vals, host_vals.data(), kv_size * sizeof(uint16_t), cudaMemcpyHostToDevice));
  check(cudaMemcpy(selected, indices.data(), indices.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
  cudaStream_t stream;
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

  std::vector<float> output(kRows * kWidth);
  int cases = 0;
  int mismatches = 0;
  float worst = 0.0f;
  for (int mask : {0, 4}) {
    q4_set_pdl_mask(mask);
    for (bool graph : {false, true}) {
      for (int rows : {1, 8}) {
        for (int start : {2044, 2047, 2050, 2051, 2052}) {
          check(cudaMemcpy(pos, &start, sizeof(start), cudaMemcpyHostToDevice));
          if (graph) check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
          launch_q4_qsa_attn(q, g, keys, vals, {}, start + rows - 1 >= 2051 ? selected : nullptr,
                             pos, rows, kCtx, m, l, o, out, nullptr, stream, nullptr, nullptr,
                             0, nullptr, true, Q4QsaRingSnapshot{});
          if (graph) {
            cudaGraph_t captured;
            cudaGraphExec_t executable;
            check(cudaStreamEndCapture(stream, &captured));
            check(cudaGraphInstantiate(&executable, captured, 0));
            check(cudaGraphLaunch(executable, stream));
            check(cudaStreamSynchronize(stream));
            check(cudaGraphExecDestroy(executable));
            check(cudaGraphDestroy(captured));
          } else {
            check(cudaStreamSynchronize(stream));
          }
          check(cudaMemcpy(output.data(), out, rows * kWidth * sizeof(float), cudaMemcpyDeviceToHost));
          for (int row = 0; row < rows; ++row) {
            const int position = start + row;
            const float expected = position < 2051 ? 0.5f * (1.0f + 1023.0f / (position + 1)) : 0.5f;
            float error = 0;
            for (int d = 0; d < kWidth; ++d) {
              const float value = output[row * kWidth + d];
              if (!std::isfinite(value)) return 2;
              error = std::fmax(error, std::abs(value - expected));
            }
            worst = std::fmax(worst, error);
            if (error > 1e-6f) {
              std::printf("Mismatch at position %d, batch %d, graph %d, PDL mask %d: error %.9g\n",
                          position, rows, graph, mask, error);
              ++mismatches;
            }
            ++cases;
          }
        }
      }
    }
  }
  std::printf("%d rows, %d mismatches, max absolute error %.9g\n", cases, mismatches, worst);
  check(cudaStreamDestroy(stream));
  check(cudaDeviceReset());
  return mismatches != 0;
}
