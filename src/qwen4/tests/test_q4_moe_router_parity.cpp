// SPDX-License-Identifier: Apache-2.0
#include "q4_kernels.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

constexpr int H = 2048, E = 256, K = 8, MaxRows = 8;
constexpr int Groups = H / 512, MaxPairs = MaxRows * K;
using Row = std::array<float, H>;
using Rows = std::array<Row, MaxRows>;
using Order = std::array<int, MaxRows>;

void check_cuda(cudaError_t status, const char* call) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", call, cudaGetErrorString(status));
    throw std::runtime_error("CUDA call failed");
  }
}
#define CUDA_CHECK(call) check_cuda((call), #call)

template <typename T>
struct DeviceBuffer {
  T* ptr = nullptr;
  explicit DeviceBuffer(size_t count = 1) { CUDA_CHECK(cudaMalloc(&ptr, count * sizeof(T))); }
  ~DeviceBuffer() { cudaFree(ptr); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

struct Output {
  float logits[MaxRows][E], gate[MaxRows], alpha[MaxRows][Groups], ew[MaxRows][K];
  uint32_t eid[MaxRows][K];
  int8_t qx[MaxRows][H];
  int32_t count, experts[MaxPairs], offsets[MaxPairs + 1], pairs[MaxPairs];
};

enum class Outputs { all, no_gate_weights, no_gate_out, no_alpha, no_group_pairs };

struct Router {
  cudaStream_t stream;
  DeviceBuffer<uint16_t> weights{E * H};
  DeviceBuffer<float> x{MaxRows * H}, gate{H};
  DeviceBuffer<int8_t> signs{H};
  DeviceBuffer<Output> output;

  Router(cudaStream_t s, const std::vector<uint16_t>& weights_host) : stream(s) {
    Row gate_host;
    std::array<int8_t, H> signs_host;
    for (int i = 0; i < H; ++i) {
      gate_host[i] = float(i % 23 - 11) * 0x1.123456p-10f;
      signs_host[i] = (i % 7 < 3) ? -1 : 1;
    }
    CUDA_CHECK(cudaMemcpy(weights.ptr, weights_host.data(), E * H * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(gate.ptr, gate_host.data(), sizeof(gate_host), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(signs.ptr, signs_host.data(), sizeof(signs_host), cudaMemcpyHostToDevice));
  }

  void upload(const Rows& rows) {
    CUDA_CHECK(cudaMemcpy(x.ptr, rows.data(), sizeof(rows), cudaMemcpyHostToDevice));
  }

  Output run(int m, int start = 0, Outputs requested = Outputs::all) {
    Output* out = output.ptr;
    CUDA_CHECK(cudaMemsetAsync(out, 0xff, sizeof(*out), stream));
    CUDA_CHECK(cudaMemsetAsync(out->qx, 0x80, sizeof(out->qx), stream));
    const yskn_q4::Q4Weight w{1, E, H, weights.ptr};
    yskn_q4::launch_q4_moe_router_route(
        w, x.ptr + start * H, requested == Outputs::no_gate_weights ? nullptr : gate.ptr,
        out->logits[0], out->eid[0], out->ew[0], requested == Outputs::no_gate_out ? nullptr : out->gate,
        m, E, K, H, stream, /*exact_short_rows=*/true,
        signs.ptr, out->qx[0], requested == Outputs::no_alpha ? nullptr : out->alpha[0],
        m > 1 ? &out->count : nullptr, m > 1 ? out->experts : nullptr, m > 1 ? out->offsets : nullptr,
        m > 1 && requested != Outputs::no_group_pairs ? out->pairs : nullptr);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));
    Output result;
    CUDA_CHECK(cudaMemcpy(&result, out, sizeof(result), cudaMemcpyDeviceToHost));
    return result;
  }
};

template <typename T>
void equal_bits(const char* field, int row, const T* expected, const T* actual, int n) {
  for (int i = 0; i < n; ++i) {
    if (std::memcmp(expected + i, actual + i, sizeof(T)) != 0) {
      uint32_t want = 0, got = 0;
      std::memcpy(&want, expected + i, sizeof(T));
      std::memcpy(&got, actual + i, sizeof(T));
      std::fprintf(stderr, "%s[%d][%d]: M=1 0x%08x, batch 0x%08x\n", field, row, i, want, got);
      throw std::runtime_error("router output differs");
    }
  }
}

void check_groups(const Output& out, int m) {
  const int n = m * K;
  if (out.count < 1 || out.count > n || out.offsets[0] != 0 || out.offsets[out.count] != n) {
    throw std::runtime_error("group offsets do not span every routed slot");
  }
  std::array<bool, MaxPairs> seen{};
  std::array<bool, E> experts{};
  for (int g = 0; g < out.count; ++g) {
    const int e = out.experts[g], begin = out.offsets[g], end = out.offsets[g + 1];
    if (e < 0 || e >= E || experts[e] || begin < 0 || end <= begin || end > n) {
      throw std::runtime_error("invalid expert group");
    }
    experts[e] = true;
    for (int i = begin; i < end; ++i) {
      const int p = out.pairs[i];
      if (p < 0 || p >= n || seen[p] || out.eid[p / K][p % K] != static_cast<uint32_t>(e)) {
        std::fprintf(stderr, "group %d expert %d, pair index %d, routed slot %d\n", g, e, i, p);
        throw std::runtime_error("grouping does not map each expert to its original token and top-k slot");
      }
      seen[p] = true;
    }
  }
}

void check_reference(const Output& out, int row, bool cutoff) {
  if (!std::isfinite(out.gate[0])) throw std::runtime_error("M=1 shared gate was not written");
  for (float v : out.logits[0]) {
    if (!std::isfinite(v)) throw std::runtime_error("invalid M=1 logit");
  }
  for (int g = 0; g < Groups; ++g) {
    if (!std::isfinite(out.alpha[0][g])) throw std::runtime_error("invalid M=1 input scale");
  }
  for (int8_t q : out.qx[0]) {
    if (q == -128) throw std::runtime_error("M=1 quantized input was not written");
  }
  for (int s = 0; s < K; ++s) {
    if (out.eid[0][s] >= E || !std::isfinite(out.ew[0][s])) throw std::runtime_error("invalid M=1 route");
    if (cutoff && out.eid[0][s] != static_cast<uint32_t>(row * 16 + s + (s == 7 ? row % 2 : 0))) {
      throw std::runtime_error("M=1 selected the wrong expert at the top-8 cutoff");
    }
  }
}

void check_batch(Router& router, const Rows& input, const std::array<Output, MaxRows>& ref,
                 const Order& order, int m, Outputs requested, const char* test) {
  try {
    Rows rows{};
    for (int t = 0; t < m; ++t) rows[t] = input[order[t]];
    router.upload(rows);
    const Output out = router.run(m, 0, requested);
    for (int t = 0; t < m; ++t) {
      const Output& single = ref[order[t]];
      equal_bits("logits", t, single.logits[0], out.logits[t], E);
      equal_bits("expert IDs", t, single.eid[0], out.eid[t], K);
      equal_bits("weights", t, single.ew[0], out.ew[t], K);
      if (requested == Outputs::no_gate_weights || requested == Outputs::no_gate_out) {
        if (!std::isnan(out.gate[t])) throw std::runtime_error("unrequested gate was written");
      } else {
        equal_bits("shared gate", t, single.gate, out.gate + t, 1);
      }
      if (requested == Outputs::no_alpha) {
        for (int8_t q : out.qx[t]) {
          if (q != -128) throw std::runtime_error("quantized input was written without a scale output");
        }
      } else {
        equal_bits("input scales", t, single.alpha[0], out.alpha[t], Groups);
        equal_bits("quantized input", t, single.qx[0], out.qx[t], H);
      }
    }
    if (m > 1 && requested != Outputs::no_group_pairs) {
      check_groups(out, m);
    } else if (out.count != -1) {
      throw std::runtime_error("incomplete grouping output was written");
    }
  } catch (const std::exception&) {
    std::fprintf(stderr, "M=%d, %s\n", m, test);
    throw;
  }
}

void check_fixture(cudaStream_t stream, const Rows& input, const std::vector<uint16_t>& weights, bool cutoff) {
  Router router(stream, weights);
  router.upload(input);
  std::array<Output, MaxRows> ref;
  for (int t = 0; t < MaxRows; ++t) {
    ref[t] = router.run(1, t);
    check_reference(ref[t], t, cutoff);
  }
  const Order original{0, 1, 2, 3, 4, 5, 6, 7};
  for (int m = 1; m <= MaxRows; ++m) {
    check_batch(router, input, ref, original, m, Outputs::all, "original order");
    check_batch(router, input, ref, original, m, Outputs::no_gate_weights, "missing gate weights");
    check_batch(router, input, ref, original, m, Outputs::no_gate_out, "missing gate output");
    check_batch(router, input, ref, original, m, Outputs::no_alpha, "missing input scale output");
    check_batch(router, input, ref, original, m, Outputs::no_group_pairs, "missing grouped pairs output");
    if (m > 1) {
      Order reversed = original;
      std::reverse(reversed.begin(), reversed.begin() + m);
      check_batch(router, input, ref, reversed, m, Outputs::all, "reversed order");
      Order changed = original;
      changed[m - 1] = m % MaxRows;
      check_batch(router, input, ref, changed, m, Outputs::all, "different neighboring row");
    }
  }
  check_batch(router, input, ref, Order{}, MaxRows, Outputs::all, "eight identical rows");
}

void run_fixtures(cudaStream_t stream) {
  Rows input{};
  std::vector<uint16_t> weights(E * H);
  std::mt19937 rng(18);
  for (uint16_t& w : weights) {
    const uint32_t bits = rng();
    w = uint16_t(((bits & 1u) << 15) | ((120u + ((bits >> 1) % 6u)) << 7) | ((bits >> 4) & 127u));
  }
  for (Row& row : input) {
    for (float& x : row) x = float(int(rng() % 65536u) - 32768) * 0x1.123456p-17f;
  }
  for (int i = 0; i < H; ++i) input[0][i] = i % 2 ? -0.0f : 0.0f;
  std::fill_n(input[1].begin(), 512, 0.0f);
  for (int i = 0; i < H / 2; ++i) {
    weights[i + H / 2] = weights[i];
    input[2][i + H / 2] = -input[2][i];
  }
  // Two signed impulses yield H512 values 1 and 0.5, giving A8 a 63.5 rounding case.
  constexpr float sqrt512 = 22.627417f;
  std::fill_n(input[3].begin(), 512, 0.0f);
  input[3][0] = -0.75f * sqrt512;
  input[3][1] = -0.25f * sqrt512;
  const float bf16_halfway = 1.0f + 0x1p-8f;
  input[4][0] = std::nextafter(bf16_halfway, 0.0f);
  input[4][1] = bf16_halfway;
  input[4][2] = std::nextafter(bf16_halfway, 2.0f);
  std::fill_n(input[5].begin(), 512, 0.0f);
  input[5][0] = -(1.0f + 0x1p-11f) * sqrt512;
  check_fixture(stream, input, weights, /*cutoff=*/false);

  // Give each row seven clear winners and two competing experts for rank eight.
  // Even rows use a tie across warp lanes. Odd rows give the higher ID a small lead.
  input = {};
  std::fill(weights.begin(), weights.end(), 0);
  for (int t = 0; t < MaxRows; ++t) {
    input[t][t] = 1.0f;
    input[t][H - 1] = t % 2 ? 0x1p-18f : -0.0f;
    for (int s = 0; s < 9; ++s) {
      const int e = t * 16 + s;
      weights[e * H + t] = s < 7 ? 0x3fa0 : 0x3f80;  // BF16 1.25 or 1.0
      if (s == 8) weights[e * H + H - 1] = 0x3f80;
    }
  }
  check_fixture(stream, input, weights, /*cutoff=*/true);
}

}  // namespace

int main() {
  cudaStream_t stream = nullptr;
  try {
    int device;
    CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    for (int pdl_mask : {0, 8}) {
      if (pdl_mask && properties.major < 9) continue;
      yskn_q4::q4_set_pdl_mask(pdl_mask);
      if (pdl_mask && !(yskn_q4::q4_get_pdl_mask() & pdl_mask)) continue;
      std::printf("Checking Qwen4 LNORD router on %s with PDL %s\n", properties.name, pdl_mask ? "on" : "off");
      std::fflush(stdout);
      run_fixtures(stream);
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
  } catch (const std::exception& e) {
    if (stream) cudaStreamDestroy(stream);
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
  std::puts("Qwen4 LNORD router matches serial M=1 bit-for-bit for M=1..8, with valid expert grouping");
  return 0;
}
