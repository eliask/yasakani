// SPDX-License-Identifier: Apache-2.0
#include "q4_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace yskn_q4;

namespace {

void check(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
  }
}

template <typename Create>
void expect_invalid(Create create, const char* reason) {
  try {
    q4_gdn_chunk_destroy(create());
  } catch (const std::invalid_argument& error) {
    if (std::strstr(error.what(), reason)) return;
    throw;
  }
  throw std::runtime_error(std::string("GDN workspace accepted invalid input: ") + reason);
}

void validate_host() {
  expect_invalid([] { return q4_gdn_chunk_create(0, nullptr); }, "positive chunk count");
  expect_invalid([] { return q4_gdn_chunk_create(-1, nullptr); }, "positive chunk count");
  expect_invalid([] { return q4_gdn_chunk_create(4, nullptr); }, "explicit stream");
  expect_invalid([] { return q4_gdn_chunk_try_create_fallback(nullptr); }, "explicit stream");
  q4_gdn_chunk_destroy(nullptr);
}

struct Prefill {
  cudaStream_t stream = nullptr;
  Q4GdnChunkHandle* scratch = nullptr;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t executable = nullptr;
  float* buffers = nullptr;
  float* results = nullptr;
  size_t result_count = 0;

  Prefill() = default;
  Prefill(const Prefill&) = delete;
  Prefill& operator=(const Prefill&) = delete;

  ~Prefill() {
    if (stream) (void)cudaStreamSynchronize(stream);
    if (executable) (void)cudaGraphExecDestroy(executable);
    if (graph) (void)cudaGraphDestroy(graph);
    q4_gdn_chunk_destroy(scratch);
    if (buffers) (void)cudaFree(buffers);
    if (stream) (void)cudaStreamDestroy(stream);
  }

  void init(int tokens, unsigned seed) {
    constexpr size_t kConvState = 8192 * 3;
    constexpr size_t kRecurrentState = 32 * 128 * 128;
    const size_t t = tokens;
    const size_t input_count = t * (12288 + 64) + 8192 * 4 + 32 + 32;
    const size_t intermediate_count = t * (2048 + 2048 + 4096 + 32 + 32);
    result_count = kConvState + kRecurrentState + t * 4096;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create prefill stream");
    scratch = q4_gdn_chunk_try_create_fallback(stream);
    if (!scratch) {
      throw std::runtime_error("Portable WY workspace unavailable. Run with YSKN_VOLTA_PATH=1 and YSKN_Q4_GDN_CHUNK64 unset.");
    }
    check(cudaMalloc(&buffers, (input_count + intermediate_count + result_count) * sizeof(float)),
          "allocate prefill buffers");

    float* next = buffers;
    auto take = [&](size_t count) {
      float* ptr = next;
      next += count;
      return ptr;
    };
    const float* qkvz = take(t * 12288);
    const float* ab = take(t * 64);
    const float* conv_w = take(8192 * 4);
    const float* a_log = take(32);
    const float* dt_bias = take(32);
    float* q = take(t * 2048);
    float* k = take(t * 2048);
    float* v = take(t * 4096);
    float* beta = take(t * 32);
    float* g = take(t * 32);
    results = next;
    float* conv_state = take(kConvState);
    float* state = take(kRecurrentState);
    float* core = take(t * 4096);

    std::mt19937 rng(seed);
    std::vector<float> input(input_count);
    for (auto& value : input) value = (int(rng() % 1024) - 512) / 2048.0f;
    check(cudaMemcpyAsync(buffers, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice, stream),
          "upload prefill input");
    check(cudaStreamSynchronize(stream), "finish prefill upload");

    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin prefill capture");
    // Poison the output to detect unwritten elements, including the final partial chunk.
    cudaError_t init_status = cudaMemsetAsync(core, 0xff, t * 4096 * sizeof(float), stream);
    cudaError_t state_status = cudaMemsetAsync(results, 0, (kConvState + kRecurrentState) * sizeof(float), stream);
    launch_q4_gdn_prefill_chunk64(qkvz, ab, conv_w, conv_state, a_log, dt_bias,
                                 q, k, v, nullptr, beta, g, state, core, tokens, *scratch);
    cudaError_t launch_status = cudaGetLastError();
    cudaError_t capture_status = cudaStreamEndCapture(stream, &graph);
    check(init_status, "poison prefill output");
    check(state_status, "reset prefill state");
    check(launch_status, "enqueue captured prefill");
    check(capture_status, "end prefill capture");
    check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0), "instantiate prefill graph");
  }

  void launch() const {
    check(cudaGraphLaunch(executable, stream), "launch prefill");
  }

  void sync() const {
    check(cudaStreamSynchronize(stream), "finish prefill");
  }

  void read(std::vector<float>& output) const {
    output.resize(result_count);
    check(cudaMemcpy(output.data(), results, result_count * sizeof(float), cudaMemcpyDeviceToHost),
          "download prefill results");
  }
};

std::vector<float> serial_reference(const Prefill& prefill) {
  prefill.launch();
  prefill.sync();
  std::vector<float> result;
  prefill.read(result);
  if (!std::all_of(result.begin(), result.end(), [](float value) { return std::isfinite(value); })) {
    throw std::runtime_error("Serial prefill produced non-finite output or state");
  }
  return result;
}

void match(const std::vector<float>& got, const std::vector<float>& expected, const char* label) {
  if (got.size() != expected.size() || std::memcmp(got.data(), expected.data(), got.size() * sizeof(float)) != 0) {
    throw std::runtime_error(std::string(label) + " changed output, convolution state or recurrent state");
  }
}

void validate_concurrent() {
  std::vector<float> first_ref, second_ref, output;
  for (int context = 0; context < 2; ++context) {
    check(cudaSetDevice(0), "select CUDA device 0");
    {
      Prefill first, second;
      // Both prefills exceed the four-chunk capacity and end with a tail token.
      first.init(257, 19);
      second.init(321, 41);
      if (context == 0) {
        first_ref = serial_reference(first);
        second_ref = serial_reference(second);
      }
      for (int round = 0; round < 12; ++round) {
        // Submit both prefills before waiting on either stream. Alternate enqueue order.
        const Prefill& lead = (round % 2 == 0) ? first : second;
        const Prefill& follow = (round % 2 == 0) ? second : first;
        lead.launch();
        follow.launch();
        lead.sync();
        follow.sync();
        first.read(output);
        match(output, first_ref, "First stream");
        second.read(output);
        match(output, second_ref, "Second stream");
      }
    }
    if (context == 0) check(cudaDeviceReset(), "reset CUDA context after workspace teardown");
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    validate_host();
    if (argc == 2 && std::strcmp(argv[1], "--host") == 0) {
      std::puts("Qwen4 GDN workspace host validation passed");
    } else if (argc == 1) {
      validate_concurrent();
      std::puts("Qwen4 concurrent portable GDN prefills match serial output and state before and after CUDA context reset");
    } else {
      std::fprintf(stderr, "Usage: %s [--host]\n", argv[0]);
      return 2;
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "Qwen4 GDN workspace test failed: %s\n", error.what());
    return 1;
  }
  return 0;
}
