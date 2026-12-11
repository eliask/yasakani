// SPDX-License-Identifier: Apache-2.0
#include "q4_kernels.cuh"
#include "q4_logit_bias.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace yskn_q4;

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); std::exit(1); } } while (0)

void check_cuda(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(status));
    std::exit(1);
  }
}

uint32_t bits(float value) {
  uint32_t result;
  std::memcpy(&result, &value, sizeof(result));
  return result;
}

int main() {
  constexpr int V = 248320;
  constexpr float inf = std::numeric_limits<float>::infinity();
  constexpr float subnormal = std::numeric_limits<float>::denorm_min();
  constexpr size_t row_bytes = V * sizeof(float);
  cudaStream_t stream = nullptr;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t graph_exec = nullptr;
  float *raw = nullptr, *logits = nullptr, *tmp_val = nullptr;
  int32_t *tmp_idx = nullptr, *winner = nullptr;
  Q4LogitBias* entries = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  check_cuda(cudaMalloc(&raw, row_bytes));
  check_cuda(cudaMalloc(&logits, row_bytes));
  check_cuda(cudaMalloc(&entries, V * sizeof(Q4LogitBias)));
  check_cuda(cudaMalloc(&tmp_val, 256 * sizeof(float)));
  check_cuda(cudaMalloc(&tmp_idx, 256 * sizeof(int32_t)));
  check_cuda(cudaMalloc(&winner, sizeof(int32_t)));
  check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
  check_cuda(cudaMemcpyAsync(logits, raw, row_bytes, cudaMemcpyDeviceToDevice, stream));
  check_cuda(cudaStreamEndCapture(stream, &graph));
  check_cuda(cudaGraphInstantiate(&graph_exec, graph, 0));
  check_cuda(cudaGraphDestroy(graph));

  auto compare = [&](const std::vector<float>& row, const std::vector<int32_t>& ids,
                     const std::vector<float>& biases, const std::vector<int32_t>& suppress = {}) {
    const auto bias = q4_validate_logit_bias(ids.data(), biases.data(), static_cast<int>(ids.size()), V);
    const auto policy = q4_output_logit_bias(bias, suppress, V);
    std::vector<float> expected = row;
    for (size_t i = 0; i < ids.size(); ++i) {
      expected[ids[i]] = biases[i] == -inf ? -inf : row[ids[i]] + biases[i];
    }
    for (int32_t id : suppress) expected[id] = -inf;
    int32_t ref_winner = 0;
    float best = -inf;
    for (int i = 0; i < V; ++i) {
      if (expected[i] > best) {
        best = expected[i];
        ref_winner = i;
      }
    }

    check_cuda(cudaMemcpyAsync(raw, row.data(), row_bytes, cudaMemcpyHostToDevice, stream));
    if (!policy.entries.empty()) {
      check_cuda(cudaMemcpyAsync(entries, policy.entries.data(), policy.entries.size() * sizeof(Q4LogitBias),
                                 cudaMemcpyHostToDevice, stream));
    }
    check_cuda(cudaGraphLaunch(graph_exec, stream));
    check_cuda(launch_q4_logit_bias(logits, entries, static_cast<int>(policy.entries.size()), stream));
    launch_q4_argmax(logits, V, tmp_val, tmp_idx, winner, stream);
    check_cuda(cudaGetLastError());
    std::vector<float> actual(V);
    int32_t gpu_winner = -1;
    check_cuda(cudaMemcpyAsync(actual.data(), logits, row_bytes, cudaMemcpyDeviceToHost, stream));
    check_cuda(cudaMemcpyAsync(&gpu_winner, winner, sizeof(gpu_winner), cudaMemcpyDeviceToHost, stream));
    check_cuda(cudaStreamSynchronize(stream));
    if (gpu_winner != ref_winner) {
      std::fprintf(stderr, "argmax: GPU %d, CPU %d\n", gpu_winner, ref_winner);
      std::exit(1);
    }
    for (int i = 0; i < V; ++i) {
      if (bits(actual[i]) != bits(expected[i])) {
        std::fprintf(stderr, "logit %d: GPU 0x%08x, CPU 0x%08x\n", i, bits(actual[i]), bits(expected[i]));
        std::exit(1);
      }
    }
  };

  std::vector<float> row(V, -2.0f);
  row[0] = inf;
  row[127] = -0.0f;
  row[128] = -0.0f;
  row[65535] = 4.0f;
  row[65536] = 10.0f;
  row[131072] = std::numeric_limits<float>::quiet_NaN();
  row[V - 1] = 5.0f;
  compare(row, {V - 1, 0, 65536, 127, 128, 65535, 131072},
          {3.0f, -inf, -4.0f, +0.0f, -0.0f, 4.0f, -inf});
  compare(row, {V - 1, 0, 65536}, {20.0f, -inf, -4.0f}, {V - 1});
  compare(row, {}, {});

  row.assign(V, -3.0e30f);
  compare(row, {V - 1}, {1.0e30f});
  row.assign(V, -0.0f);
  compare(row, {65536}, {subnormal});
  compare(row, {0, V - 1}, {-inf, +0.0f});
  compare(row, {}, {});

  try {
    const int32_t ids[] = {7, 7};
    const float biases[] = {1.0f, -inf};
    q4_validate_logit_bias(ids, biases, 2, V);
    CHECK(false);
  } catch (const std::invalid_argument&) {
  }

  check_cuda(cudaGraphExecDestroy(graph_exec));
  check_cuda(cudaFree(winner));
  check_cuda(cudaFree(tmp_idx));
  check_cuda(cudaFree(tmp_val));
  check_cuda(cudaFree(entries));
  check_cuda(cudaFree(logits));
  check_cuda(cudaFree(raw));
  check_cuda(cudaStreamDestroy(stream));
  std::puts("Qwen4 GPU sparse logit bias and argmax match the FP32 reference");
}
