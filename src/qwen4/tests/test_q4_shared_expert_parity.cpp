// SPDX-License-Identifier: Apache-2.0
#include "q4_dense_turbo.cuh"
#include "q4_kernels.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using namespace yskn_q4;

constexpr int H = 2048;
constexpr int I = 512;
constexpr int MaxRows = 8;

void check(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
    throw std::runtime_error("CUDA call failed");
  }
}

template <typename T>
struct DeviceBuffer {
  T* ptr = nullptr;

  explicit DeviceBuffer(size_t count) {
    check(cudaMalloc(&ptr, count * sizeof(T)), "cudaMalloc");
  }
  ~DeviceBuffer() { cudaFree(ptr); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  void upload(const std::vector<T>& data) {
    check(cudaMemcpy(ptr, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
  }
};

struct Weights {
  DeviceBuffer<int8_t> bytes;
  DeviceBuffer<__half> scales;
  Q4Q8WeightView view;
  Q4Weight weight;

  Weights(int n, int k)
      : bytes(n * k), scales(n * k / 32), view{bytes.ptr, scales.ptr, n, k},
        weight{2, n, k, bytes.ptr, scales.ptr} {}
};

void make_weights(std::mt19937& rng, Weights& gu, Weights& down, bool contiguous) {
  std::vector<int8_t> gu_bytes(2 * I * H), down_bytes(H * I);
  std::vector<__half> gu_scales(2 * I * H / 32), down_scales(H * I / 32);
  auto fill = [&](auto& bytes, auto& scales) {
    for (auto& b : bytes) b = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
    for (auto& s : scales) {
      s = __float2half(std::ldexp(1.0f + (rng() % 1024) * 0x1p-10f,
                                  static_cast<int>(rng() % 15) - 10));
    }
  };
  fill(gu_bytes, gu_scales);
  fill(down_bytes, down_scales);

  auto row = [&](int j, bool up) { return contiguous ? j + (up ? I : 0) : 2 * j + up; };
  auto clear_row = [&](int r) {
    std::fill_n(gu_bytes.begin() + r * H, H, 0);
    std::fill_n(gu_scales.begin() + r * (H / 32), H / 32, __float2half(1.0f));
  };
  // g=64 gives a sigmoid rounded to 1. The first activation block has scale
  // 64 and values at quantization ties of 0.5, 1.5 and -1.5.
  for (int j = 0; j < 32; ++j) {
    const int g = row(j, false);
    const int u = row(j, true);
    clear_row(g);
    clear_row(u);
    gu_bytes[g * H] = 64;
    constexpr int8_t up[] = {127, 1, 3, -3};
    if (j < 4) {
      gu_bytes[u * H] = up[j];
      if (j) gu_scales[u * (H / 32)] = __float2half(0.5f);
    }
  }
  for (int j = 32; j < 64; ++j) {
    clear_row(row(j, false));
    clear_row(row(j, true));
    gu_bytes[row(j, true) * H] = -1;  // +0 gate times negative up gives -0.
  }
  // Each M=1 lane loses a small addend before the two large terms cancel.
  const int cancel = row(64, false);
  clear_row(cancel);
  gu_bytes[cancel * H + 1] = 127;
  gu_bytes[cancel * H + 32] = -127;
  gu_bytes[cancel * H + 1024] = gu_bytes[cancel * H + 1056] = 1;
  auto* scales = gu_scales.data() + cancel * (H / 32);
  scales[0] = scales[1] = __float2half(32768.0f);
  scales[32] = scales[33] = __float2half(0x1p-10f);
  gu.bytes.upload(gu_bytes);
  gu.scales.upload(gu_scales);
  down.bytes.upload(down_bytes);
  down.scales.upload(down_scales);
}

struct Scratch {
  DeviceBuffer<float> gu{MaxRows * 2 * I};
  DeviceBuffer<float> act{MaxRows * I};
  DeviceBuffer<int32_t> qx{MaxRows * H / 4};
  DeviceBuffer<float> scales{MaxRows * H / 32};
  DeviceBuffer<float> down{MaxRows * H};
  DeviceBuffer<float> sum{MaxRows * H};

  void poison_outputs(cudaStream_t stream) {
    auto poison = [stream](auto* ptr, size_t count) {
      check(cudaMemsetAsync(ptr, 0xff, count * sizeof(*ptr), stream), "poison output");
    };
    poison(gu.ptr, MaxRows * 2 * I);
    poison(act.ptr, MaxRows * I);
    poison(down.ptr, MaxRows * H);
  }
};

struct Result {
  std::vector<uint32_t> gu, act, qx, scales, down, sum;
};

std::vector<uint32_t> read_bits(const void* ptr, size_t count) {
  std::vector<uint32_t> bits(count);
  check(cudaMemcpy(bits.data(), ptr, count * sizeof(uint32_t), cudaMemcpyDeviceToHost), "read parity output");
  return bits;
}

Result read_result(const Scratch& scratch, int rows, bool fused) {
  return {
      read_bits(scratch.gu.ptr, rows * 2 * I),
      fused ? std::vector<uint32_t>{} : read_bits(scratch.act.ptr, rows * I),
      read_bits(scratch.qx.ptr, rows * I / 4),
      read_bits(scratch.scales.ptr, rows * I / 32),
      read_bits(scratch.down.ptr, rows * H),
      read_bits(scratch.sum.ptr, rows * H),
  };
}

void serial(const Weights& gu, const Weights& down, const float* x, Scratch& s,
            bool fused, bool contiguous, cudaStream_t stream) {
  check(q4_dense_quant_q8(x, s.qx.ptr, s.scales.ptr, 1, H, false, stream), "serial input Q8");
  check(q4_dense_gemv_q8(gu.view, s.qx.ptr, s.scales.ptr, s.gu.ptr, 1, false, stream), "serial GU");
  if (fused) {
    launch_q4_shared_swiglu_q8(s.gu.ptr, s.qx.ptr, s.scales.ptr, 1, I, contiguous, stream);
    check(cudaGetLastError(), "serial fused SwiGLU Q8");
  } else {
    launch_q4_shared_swiglu(s.gu.ptr, s.act.ptr, nullptr, 1, I, contiguous, stream);
    check(cudaGetLastError(), "serial SwiGLU");
    check(q4_dense_quant_q8(s.act.ptr, s.qx.ptr, s.scales.ptr, 1, I, false, stream), "serial activation Q8");
  }
  check(q4_dense_gemv_q8(down.view, s.qx.ptr, s.scales.ptr, s.down.ptr, 1, false, stream), "serial down");
}

void combine(const Scratch& s, const float* routed, const float* gate, int rows, cudaStream_t stream) {
  check(cudaMemcpyAsync(s.sum.ptr, routed, rows * H * sizeof(float), cudaMemcpyDeviceToDevice, stream),
        "copy routed output");
  launch_q4_shared_gate_add(nullptr, nullptr, gate, s.down.ptr, s.sum.ptr, rows, H, stream);
  check(cudaGetLastError(), "add shared output");
  check(cudaStreamSynchronize(stream), "shared output");
}

void compare(const std::vector<uint32_t>& ref, const std::vector<uint32_t>& got, int row, const char* name) {
  for (size_t i = 0; i < ref.size(); ++i) {
    const uint32_t v = got[row * ref.size() + i];
    if (ref[i] != v) {
      std::fprintf(stderr, "%s row %d index %zu: serial 0x%08x, batch 0x%08x\n", name, row, i, ref[i], v);
      throw std::runtime_error("bit mismatch");
    }
  }
}

void run(cudaStream_t stream) {
  std::mt19937 rng(14);
  std::vector<float> x(MaxRows * H), routed(MaxRows * H), gate(MaxRows);
  for (auto& v : x) v = (static_cast<int>(rng() % 4097) - 2048) * 0x1p-10f;
  for (auto& v : routed) v = (static_cast<int>(rng() % 513) - 256) * 0x1p-8f;
  for (int t = 0; t < MaxRows; ++t) gate[t] = 1.0f / (1.0f + std::exp(3.5f - t));
  std::fill_n(x.begin(), H, 0.0f);
  x[0] = 1.0f;
  x[1] = x[32] = x[1024] = x[1056] = 127.0f;
  for (int i = 0; i < H; ++i) x[(MaxRows - 1) * H + i] = (i & 1) ? -0.0f : 0.0f;

  DeviceBuffer<float> d_x(x.size()), d_routed(routed.size()), d_gate(gate.size());
  d_x.upload(x);
  d_routed.upload(routed);
  d_gate.upload(gate);
  Weights gu(2 * I, H), down(H, I);
  Scratch s;
  for (bool contiguous : {false, true}) {
    make_weights(rng, gu, down, contiguous);
    for (bool fused : {false, true}) {
      for (bool gated : {false, true}) {
        const float* gate_ptr = gated ? d_gate.ptr : nullptr;
        std::array<Result, MaxRows> ref;
        q4_set_pdl_mask(0);
        for (int t = 0; t < MaxRows; ++t) {
          serial(gu, down, d_x.ptr + t * H, s, fused, contiguous, stream);
          combine(s, d_routed.ptr + t * H, gated ? gate_ptr + t : nullptr, 1, stream);
          ref[t] = read_result(s, 1, fused);
        }
        if (ref[0].qx[0] != 0xfe02007fu || ref[0].scales[0] != 0x42800000u ||
            ref[0].scales[1] != 0u || ref[0].gu[contiguous ? 64 : 128] != 0u ||
            (!fused && ref[0].act[32] != 0x80000000u)) {
          throw std::runtime_error("serial reference did not produce the expected ties, cancellation or signed zero");
        }

        for (bool pdl : {false, true}) {
          q4_set_pdl_mask(pdl ? (8 | 16) : 0);
          for (int m = 1; m <= MaxRows; ++m) {
            try {
              s.poison_outputs(stream);
              check(launch_q4_shared_expert_q8(gu.weight, down.weight, d_x.ptr, s.gu.ptr,
                                               fused ? nullptr : s.act.ptr, s.qx.ptr, s.scales.ptr,
                                               s.down.ptr, m, contiguous, stream), "batch shared expert");
              combine(s, d_routed.ptr, gate_ptr, m, stream);
              const Result got = read_result(s, m, fused);
              for (int t = 0; t < m; ++t) {
                compare(ref[t].gu, got.gu, t, "GU FP32");
                compare(ref[t].act, got.act, t, "SwiGLU FP32");
                compare(ref[t].qx, got.qx, t, "SwiGLU Q8 packed bytes");
                compare(ref[t].scales, got.scales, t, "SwiGLU Q8 scales");
                compare(ref[t].down, got.down, t, "down FP32");
                compare(ref[t].sum, got.sum, t, "gated/routed sum FP32");
              }
            } catch (const std::exception&) {
              std::fprintf(stderr, "M=%d, PDL %s, %s SwiGLU quantization, %s GU, sigmoid gate %s\n",
                           m, pdl ? "on" : "off", fused ? "fused" : "separate",
                           contiguous ? "contiguous" : "interleaved", gated ? "on" : "off");
              throw;
            }
          }
        }
      }
    }
  }
}

}  // namespace

int main() {
  try {
    q4_set_pdl_mask(8 | 16);
    if (!YSKN_Q4_HAS_PDL || q4_get_pdl_mask() != (8 | 16)) {
      throw std::runtime_error("build the test with PDL-enabled CUDA kernels");
    }
    int device = 0;
    cudaDeviceProp props{};
    check(cudaGetDevice(&device), "get CUDA device");
    check(cudaGetDeviceProperties(&props, device), "get CUDA device properties");
    if (props.major < 9) throw std::runtime_error("the PDL test requires compute capability 9.0 or newer");
    std::printf("CUDA device: %s (sm_%d%d)\n", props.name, props.major, props.minor);
    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");
    run(stream);
    check(cudaStreamDestroy(stream), "destroy stream");
    std::puts("Qwen4 Q8 shared expert matches serial M=1 for M=1..8 (PDL off/on, sigmoid gate off/on)");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "Qwen4 Q8 shared expert parity failed: %s\n", e.what());
    return 1;
  }
}
