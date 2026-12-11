// SPDX-License-Identifier: Apache-2.0
#include "q4_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace yskn_q4;

constexpr int kRows = 8;
constexpr int kContext = 4096;
constexpr int kSlotWords = 256;
constexpr int kWidth = 4096;
constexpr int kRing = Q4RotG4Layer::kRing;

void check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(1);
  }
}

template <typename T>
T* allocate(size_t count) {
  T* ptr = nullptr;
  check(cudaMalloc(&ptr, count * sizeof(T)));
  check(cudaMemset(ptr, 0, count * sizeof(T)));
  return ptr;
}

__global__ void store_int(int32_t* ptr, int value) { *ptr = value; }

// Store distinct exact BF16 values. The compressed buffers contain zeros so
// treating an evicted exact value as compressed changes the attention output.
__global__ void write_exact(Q4RotG4Layer state, int position) {
  const int d = threadIdx.x;
  const int head = blockIdx.x;
  const int slot = position % kRing;
  const int index = (head * kRing + slot) * kSlotWords + d;
  state.kring[index] = __bfloat16_as_ushort(__float2bfloat16(float((position + 3 * d) % 29) / 32));
  state.vring[index] = __bfloat16_as_ushort(__float2bfloat16(float(1 + (position + 7 * d + head) % 31) / 16));
  if (head == 0 && d == 0) state.rtag[slot] = position + 1;
}

__global__ void write_sparse_indices(int32_t* indices, int position) {
  const int entry = blockIdx.x * blockDim.x + threadIdx.x;
  if (entry >= 2051) return;
  const int recent_start = position + 1 - 2051;
  indices[entry] = recent_start + entry;
}

struct Fixture {
  Q4RotG4Layer layer;
  Q4QsaRingSnapshot snapshot;
  cudaStream_t stream = nullptr;
  Q4QsaVerifyMeta* device_meta = allocate<Q4QsaVerifyMeta>(1);
  int32_t* position = allocate<int32_t>(1);
  int32_t* accepted = allocate<int32_t>(1);
  int32_t* selections = allocate<int32_t>(kRows * 2051);
  float* queries = allocate<float>(kRows * kWidth);
  float* gates = allocate<float>(kRows * kWidth);
  float* part_m = allocate<float>(kRows * 16 * 64);
  float* part_l = allocate<float>(kRows * 16 * 64);
  float* part_o = allocate<float>(kRows * 16 * 64 * 256);
  float* outputs = allocate<float>((kRows + 1) * kWidth);

  Fixture() {
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    layer.enabled = true;
    layer.max_ctx = kContext;
    layer.kp = allocate<uint8_t>(2 * kContext * 128);
    layer.vp = allocate<uint8_t>(2 * kContext * 128);
    layer.ks = allocate<uint64_t>(2 * kContext);
    layer.vs = allocate<uint64_t>(2 * kContext);
    layer.ksink = allocate<uint16_t>(2 * Q4RotG4Layer::kSinks * kSlotWords);
    layer.vsink = allocate<uint16_t>(2 * Q4RotG4Layer::kSinks * kSlotWords);
    layer.kring = allocate<uint16_t>(2 * kRing * kSlotWords);
    layer.vring = allocate<uint16_t>(2 * kRing * kSlotWords);
    layer.rtag = allocate<int32_t>(kRing);
    snapshot.tags = allocate<int32_t>(kRows);
    snapshot.keys = allocate<uint16_t>(kRows * 2 * kSlotWords);
    snapshot.values = allocate<uint16_t>(kRows * 2 * kSlotWords);
    Q4QsaVerifyMeta meta{};
    meta.rotg4 = layer;
    meta.ring_snapshot = snapshot;
    meta.idx_tail_k = allocate<float>(128);
    meta.idx_tail_pos0 = allocate<int32_t>(1);
    meta.idx_tail_len = allocate<int32_t>(1);
    meta.snap_idx_k8 = allocate<float>(kRows * 128);
    meta.snap_idx_m8 = allocate<int32_t>(kRows * 2);
    check(cudaMemcpy(device_meta, &meta, sizeof(meta), cudaMemcpyHostToDevice));
  }

  void reset(int start) {
    check(cudaMemsetAsync(layer.rtag, 0, kRing * sizeof(int32_t), stream));
    for (int i = std::max(Q4RotG4Layer::kSinks, start - kRing); i < start; ++i) write(i);
    check(cudaStreamSynchronize(stream));
  }

  void write(int pos) { write_exact<<<2, kSlotWords, 0, stream>>>(layer, pos); }

  void attend(int pos, int rows, int output_row, bool use_snapshot) {
    store_int<<<1, 1, 0, stream>>>(position, pos);
    int32_t* selected = nullptr;
    if (pos >= 2051) {
      for (int row = 0; row < rows; ++row) {
        write_sparse_indices<<<9, 256, 0, stream>>>(selections + row * 2051, pos + row);
      }
      selected = selections;
    }
    launch_q4_qsa_attn(queries, gates, nullptr, nullptr, layer, selected, position, rows,
                       kContext, part_m, part_l, part_o, outputs + output_row * kWidth,
                       nullptr, stream, nullptr, nullptr, 0, nullptr, true,
                       use_snapshot ? snapshot : Q4QsaRingSnapshot{});
  }

  std::vector<float> results() {
    check(cudaStreamSynchronize(stream));
    std::vector<float> result((kRows + 1) * kWidth);
    check(cudaMemcpy(result.data(), outputs, result.size() * sizeof(float), cudaMemcpyDeviceToHost));
    return result;
  }

  std::vector<float> serial(int start, int count) {
    reset(start);
    for (int row = 0; row < kRows; ++row) {
      write(start + row);
      attend(start + row, 1, row, false);
    }
    reset(start);
    for (int row = 0; row <= count; ++row) write(start + row);
    attend(start + count, 1, kRows, false);
    return results();
  }

  std::vector<float> verify(int start, int count, bool graph, bool use_snapshot) {
    reset(start);
    if (graph) check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    store_int<<<1, 1, 0, stream>>>(position, start);
    store_int<<<1, 1, 0, stream>>>(accepted, count);
    launch_q4_qsa_rotg4_snap_all(device_meta, position, 1, stream);
    for (int row = 0; row < kRows; ++row) write(start + row);
    attend(start, kRows, 0, use_snapshot);
    launch_q4_qsa_restore_all(device_meta, position, accepted, 1, stream);
    write(start + count);
    attend(start + count, 1, kRows, false);
    if (graph) {
      cudaGraph_t captured;
      cudaGraphExec_t executable;
      check(cudaStreamEndCapture(stream, &captured));
      check(cudaGraphInstantiate(&executable, captured, 0));
      check(cudaGraphLaunch(executable, stream));
      check(cudaStreamSynchronize(stream));
      check(cudaGraphExecDestroy(executable));
      check(cudaGraphDestroy(captured));
    }
    return results();
  }
};

float max_error(const std::vector<float>& expected, const std::vector<float>& actual) {
  float error = 0;
  for (size_t i = 0; i < expected.size(); ++i) {
    if (!std::isfinite(expected[i]) || !std::isfinite(actual[i])) std::exit(2);
    error = std::max(error, std::abs(expected[i] - actual[i]));
  }
  return error;
}

int main() {
  q4_set_pdl_mask(0);
  cudaDeviceProp device{};
  check(cudaGetDeviceProperties(&device, 0));
  std::printf("%s\n", device.name);
  Fixture fixture;
  float worst = 0;
  float smallest_negative_control = 1e30f;
  int cases = 0;
  for (int start : {527, 1021, 2051, 3069}) {
    for (int count : {0, 3, 7}) {
      const auto expected = fixture.serial(start, count);
      for (bool graph : {false, true}) {
        const auto actual = fixture.verify(start, count, graph, true);
        worst = std::max(worst, max_error(expected, actual));
        smallest_negative_control = std::min(smallest_negative_control,
            max_error(expected, fixture.verify(start, count, graph, false)));
        ++cases;
      }
    }
  }
  std::printf("%d cases, max serial attention error %.9g, min error with snapshots disabled %.9g\n",
              cases, worst, smallest_negative_control);
  check(cudaStreamDestroy(fixture.stream));
  check(cudaDeviceReset());
  return !(worst <= 1e-6f && smallest_negative_control > 1e-5f);
}
