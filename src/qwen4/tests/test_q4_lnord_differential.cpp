// SPDX-License-Identifier: Apache-2.0
#include "q4_lnord_reference.hpp"
#include "q4_dense_turbo.cuh"
#include "q4_kernels.cuh"
#include "q4_moe_lnord.cuh"

#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <type_traits>
#include <utility>

using namespace lnord_test;
using namespace yskn_q4;

namespace {

constexpr int tokens = 8;
constexpr int gu_width = 2 * inner;
constexpr int hc_width = 4 * hidden;
constexpr int weight_experts = 16;

void cuda_check(cudaError_t error, const char* what) {
  if (error != cudaSuccess)
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(error));
}

struct Stream {
  cudaStream_t value = nullptr;
  Stream() { cuda_check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking), "create stream"); }
  ~Stream() { cudaStreamDestroy(value); }

  void finish(const char* operation) const {
    cuda_check(cudaGetLastError(), operation);
    cuda_check(cudaStreamSynchronize(value), operation);
  }
};

template <typename T>
struct Device {
  T* ptr = nullptr;
  explicit Device(size_t n) { cuda_check(cudaMalloc(&ptr, n * sizeof(T)), "allocate fixture"); }
  explicit Device(const std::vector<T>& data) : Device(data.size()) {
    cuda_check(cudaMemcpy(ptr, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice), "upload fixture");
  }
  ~Device() { cudaFree(ptr); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
};

struct Workspace : Q4MoeLnordWorkspace {
  explicit Workspace(int count) { cuda_check(allocate(count), "allocate LNORD workspace"); }
  ~Workspace() { free_all(); }
};

template <typename T>
std::vector<T> download(const T* ptr, size_t count) {
  std::vector<T> result(count);
  cuda_check(cudaMemcpy(result.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost), "read capture");
  return result;
}

template <typename T>
void append(std::vector<T>& dst, const T* ptr, size_t count) {
  const auto data = download(ptr, count);
  dst.insert(dst.end(), data.begin(), data.end());
}

void poison(float* ptr, size_t count, cudaStream_t stream) {
  cuda_check(cudaMemsetAsync(ptr, 0xff, count * sizeof(float), stream), "initialize capture to NaN");
}

uint32_t ulp_order(uint32_t word) {
  return word & 0x80000000u ? ~word : word | 0x80000000u;
}

struct Diff {
  unsigned failed = 0;

  template <typename T>
  void compare(const char* label, const std::vector<T>& expected, const std::vector<T>& actual,
               int ranks, int channels) {
    check(expected.size() == actual.size(), "capture size mismatch");
    size_t count = 0;
    uint32_t max_ulp = 0;
    double max_abs = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
      uint32_t a, b;
      if constexpr (std::is_same_v<T, float>) {
        a = bits(expected[i]);
        b = bits(actual[i]);
        if (a == b && std::isfinite(expected[i])) continue;
        const uint32_t oa = ulp_order(a), ob = ulp_order(b);
        max_ulp = std::max(max_ulp, std::max(oa, ob) - std::min(oa, ob));
        const double error = std::abs(double(expected[i]) - actual[i]);
        max_abs = std::max(max_abs, std::isfinite(error) ? error : std::numeric_limits<double>::infinity());
      } else {
        using U = std::make_unsigned_t<T>;
        a = U(expected[i]);
        b = U(actual[i]);
        if (a == b) continue;
      }

      if (count++ == 0) {
        const size_t row = i / (ranks * channels);
        const size_t rank = (i / channels) % ranks;
        std::printf("  %s first difference at token %zu, slot %zu, channel %zu: 0x%08x vs 0x%08x\n",
                    label, row, rank, i % channels, a, b);
      }
    }
    if (count != 0) {
      ++failed;
      std::printf("    %zu/%zu values differ", count, expected.size());
      if constexpr (std::is_same_v<T, float>) std::printf(", max ULP %u, max abs %.9g", max_ulp, max_abs);
      std::puts("");
    }
  }
};

template <typename T>
std::vector<T> random_dyadic(size_t count, int numerator, float unit, unsigned seed) {
  std::mt19937 rng(seed);
  std::vector<T> result(count);
  for (auto& value : result) value = T((int(rng() % (2 * numerator + 1)) - numerator) * unit);
  return result;
}

std::vector<int8_t> signs(int count, unsigned seed) {
  std::mt19937 rng(seed);
  std::vector<int8_t> result(count);
  for (auto& value : result) value = (rng() & 1) ? 1 : -1;
  return result;
}

struct Fixture {
  std::vector<float> x = random_dyadic<float>(tokens * hidden, 131071, 0x1p-19f, 113);
  std::vector<float> h = random_dyadic<float>(tokens * hc_width, 29, 0x1p-5f, 137);
  std::vector<float> injection = random_dyadic<float>(tokens * 4, 23, 0x1p-5f, 151);
  std::vector<int8_t> output_signs = signs(hidden, 199);
  Device<float> dx, dh, dinj, norm;
  Device<int8_t> sx{signs(hidden, 157)}, sg{signs(inner, 173)}, su{signs(inner, 179)},
                 sa{signs(inner, 191)}, sy{output_signs};

  Fixture()
      : dx(tokens * hidden), dh(h), dinj(injection),
        norm(std::vector<float>(hc_width, 1.0f)) {
    for (int c = 0; c < hidden; ++c) x[c] = c & 1 ? -0.0f : 0.0f;
    std::fill_n(x.data() + hidden, group, 0.0f);
    std::copy_n(x.data() + hidden, hidden, x.data() + 2 * hidden);
    cuda_check(cudaMemcpy(dx.ptr, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "upload rows");
  }
};

struct RouterCapture {
  std::vector<float> logits, weight, gate, alpha;
  std::vector<uint32_t> ids;
  std::vector<int8_t> qx;
};

RouterCapture capture_router(const Fixture& f, const Q4Weight& w, const float* shared_gate,
                             int batch, const Stream& stream) {
  constexpr int slices = 4;
  Device<float> logits(slices * batch * experts), weight(batch * top_k), gate(batch);
  Device<uint32_t> ids(batch * top_k);
  Workspace ws(batch);
  RouterCapture result;
  const bool grouped = batch != 1;
  for (int t = 0; t < tokens; t += batch) {
    poison(logits.ptr, (grouped ? slices : 1) * batch * experts, stream.value);
    launch_q4_moe_router_route(w, f.dx.ptr + t * hidden, shared_gate, logits.ptr,
        ids.ptr, weight.ptr, gate.ptr, batch, experts, top_k, hidden, stream.value,
        f.sx.ptr, ws.d_qx_in, ws.d_alpha_in, grouped ? ws.d_gcount : nullptr,
        grouped ? ws.d_gexp : nullptr, grouped ? ws.d_goff : nullptr, grouped ? ws.d_gpairs : nullptr);
    stream.finish("router");
    auto row_logits = download(logits.ptr, (grouped ? slices : 1) * batch * experts);
    // Match the CUDA route consumer's left fold of the four split-K planes.
    for (int i = 0; i < batch * experts; ++i) {
      float v = row_logits[i];
      if (grouped) {
        for (int k = 1; k < slices; ++k) v = add(v, row_logits[k * batch * experts + i]);
      }
      result.logits.push_back(v);
    }
    append(result.ids, ids.ptr, batch * top_k);
    append(result.weight, weight.ptr, batch * top_k);
    append(result.gate, gate.ptr, batch);
    append(result.qx, ws.d_qx_in, batch * hidden);
    append(result.alpha, ws.d_alpha_in, batch * (hidden / group));
  }

  check(std::all_of(result.logits.begin(), result.logits.begin() + experts, [](float x) { return x == 0; }),
        "zero input must produce tied zero logits");
  const auto tied = ranked_routes(result.logits.data());
  check(matches_routes(result.ids.data(), tied), "all-zero row route tie ordering");
  if (grouped) {
    const int count = download(ws.d_gcount, 1)[0];
    check(count > 0 && count <= batch * top_k, "router group count");
    const auto expert = download(ws.d_gexp, count);
    const auto offset = download(ws.d_goff, count + 1);
    const auto pair = download(ws.d_gpairs, batch * top_k);
    check(offset.front() == 0 && offset.back() == batch * top_k, "router group offsets");
    std::vector<bool> seen(batch * top_k);
    std::array<bool, experts> grouped_experts{};
    for (int g = 0; g < count; ++g) {
      const int e = expert[g];
      check(e >= 0 && e < experts && !grouped_experts[e], "one group per selected expert");
      grouped_experts[e] = true;
      check(offset[g] >= 0 && offset[g] < offset[g + 1] && offset[g + 1] <= batch * top_k, "router group extent");
      for (int i = offset[g]; i < offset[g + 1]; ++i) {
        const int p = pair[i];
        check(p >= 0 && p < batch * top_k && !seen[p] && result.ids[p] == uint32_t(e),
              "router grouping must preserve each pair once");
        seen[p] = true;
      }
    }
  }
  return result;
}

RouterCapture compare_router(Diff& diff, const Fixture& f, const Stream& stream) {
  const auto weights = random_dyadic<float>(experts * hidden, 63, 0x1p-9f, 211);
  std::vector<uint16_t> bf16(weights.size());
  for (size_t i = 0; i < bf16.size(); ++i) bf16[i] = uint16_t(bits(weights[i]) >> 16);
  const Device<uint16_t> dw(bf16);
  const Device<float> gate(random_dyadic<float>(hidden, 63, 0x1p-9f, 223));
  const Q4Weight w{1, experts, hidden, dw.ptr};
  std::puts("BF16 router and input A8 (eight M=1 calls vs M=8)");
  auto ref = capture_router(f, w, gate.ptr, 1, stream);
  const auto candidate = capture_router(f, w, gate.ptr, tokens, stream);
  diff.compare("logit", ref.logits, candidate.logits, 1, experts);
  diff.compare("shared sigmoid", ref.gate, candidate.gate, 1, 1);
  diff.compare("input A8", ref.qx, candidate.qx, 1, hidden);
  diff.compare("input A8 scale", ref.alpha, candidate.alpha, 1, hidden / group);
  diff.compare("ordered expert ID", ref.ids, candidate.ids, top_k, 1);
  diff.compare("route weight", ref.weight, candidate.weight, top_k, 1);
  for (int t = 0; t < tokens; ++t) {
    const float* a = ref.logits.data() + t * experts;
    const float* b = candidate.logits.data() + t * experts;
    const auto ra = ranked_routes(a), rb = ranked_routes(b);
    std::printf("  token %d 8th/9th logit margin: M=1 %.9g, M=8 %.9g\n",
                t, a[ra[7]] - a[ra[8]], b[rb[7]] - b[rb[8]]);
  }
  return ref;
}

struct LnordMatrix {
  PackedMatrix packed;
  int lut_stride;
  std::vector<uint16_t> lut;
  std::vector<float> tau;
  Device<uint32_t> dwords;
  Device<uint16_t> dlut;
  Device<float> dtau;

  static PackedMatrix make_packed(int k, int rows, int cols, int count, unsigned seed) {
    PackedMatrix result(k, rows, cols, count);
    std::vector<uint8_t> symbols(cols / 2);
    std::mt19937 rng(seed);
    for (int e = 0; e < count; ++e) {
      for (int row = 0; row < rows; ++row) {
        for (auto& s : symbols) s = uint8_t(rng() & ((1u << k) - 1));
        result.pack(e, row, symbols.data());
      }
    }
    return result;
  }

  static std::vector<uint16_t> make_lut(int count, unsigned seed) {
    std::mt19937 rng(seed);
    std::vector<uint16_t> result(count * lut_size);
    for (auto& pair : result) pair = uint16_t(rng());
    return result;
  }

  LnordMatrix(int k, int rows, int cols, int count, bool expert_luts, unsigned seed)
      : packed(make_packed(k, rows, cols, count, seed)), lut_stride(expert_luts ? lut_size : 0),
        lut(make_lut(expert_luts ? count : 1, seed + 1)),
        tau(random_dyadic<float>(count * rows, 17, 0x1p-15f, seed + 2)),
        dwords(packed.words), dlut(lut), dtau(tau.size()) {
    for (float& scale : tau) scale += 0x1p-9f;
    cuda_check(cudaMemcpy(dtau.ptr, tau.data(), tau.size() * sizeof(float), cudaMemcpyHostToDevice), "upload tau");
  }

  const uint4* lno() const { return reinterpret_cast<const uint4*>(dwords.ptr); }
  const uint16_t* codebook(int e) const { return lut.data() + e * lut_stride; }
  int dot(int e, int c, int start, const int8_t* qx) const {
    return packed.dot(e, c, start, codebook(e), qx);
  }
};

struct Routes {
  std::vector<uint32_t> ids = std::vector<uint32_t>(tokens * top_k);
  std::vector<float> weight = std::vector<float>(tokens * top_k);
  Device<uint32_t> dids{ids.size()};
  Device<float> dw{weight.size()};

  Routes() {
    // Experts 0..7 have group sizes 8..1; rotating the ranks tests the scatter.
    for (int t = 0; t < tokens; ++t) {
      for (int s = 0; s < top_k; ++s) {
        const int e = (s + t) % top_k;
        ids[t * top_k + s] = e + (e > 7 - t ? top_k : 0);
        weight[t * top_k + s] = float(15 - 2 * s) / 64;
      }
    }
    cuda_check(cudaMemcpy(dids.ptr, ids.data(), ids.size() * sizeof(uint32_t), cudaMemcpyHostToDevice), "freeze IDs");
    cuda_check(cudaMemcpy(dw.ptr, weight.data(), weight.size() * sizeof(float), cudaMemcpyHostToDevice), "freeze weights");
  }
};

struct ExpertCapture {
  std::vector<float> gu, act_scale, pair, out, norm, norm_scale;
  std::vector<int8_t> act;
  std::vector<uint16_t> norm_half;
  std::vector<int32_t> norm_q8;
};

ExpertCapture capture_experts(const Fixture& f, const RouterCapture& router, const Routes& routes,
                              const Q4MoeLnordWeights& w, const Q4MoeLnordShared* sh,
                              const float* unrotated_shared, const float* gate,
                              int batch, const Stream& stream) {
  const bool hc = sh || unrotated_shared;
  const int slots = top_k + (sh ? 1 : 0);
  Workspace ws(batch);
  Device<float> out(batch * (hc ? hc_width : hidden)), hn(batch * hc_width), sc(batch * hc_width / 32);
  Device<__half> half(batch * hc_width);
  Device<int32_t> q8(batch * hc_width / 4);
  ExpertCapture result;
  for (int t = 0; t < tokens; t += batch) {
    cuda_check(cudaMemcpyAsync(ws.d_qx_in, router.qx.data() + t * hidden, batch * hidden,
                               cudaMemcpyHostToDevice, stream.value), "freeze input A8 bytes");
    cuda_check(cudaMemcpyAsync(ws.d_alpha_in, router.alpha.data() + t * (hidden / group),
                               batch * (hidden / group) * sizeof(float),
                               cudaMemcpyHostToDevice, stream.value), "freeze input A8 scales");
    Q4MoeLnordShared shared;
    if (sh) {
      shared = *sh;
      shared.sh_g = gate + t;
    }
    Q4MoeLnordHcDesc desc;
    poison(ws.d_gu_rot, batch * slots * gu_width, stream.value);
    poison(ws.d_alpha_act, batch * slots, stream.value);
    poison(ws.d_pair_out, batch * slots * hidden, stream.value);
    if (hc) {
      poison(hn.ptr, batch * hc_width, stream.value);
      poison(sc.ptr, batch * hc_width / 32, stream.value);
      cuda_check(cudaMemcpyAsync(out.ptr, f.dh.ptr + t * hc_width, batch * hc_width * sizeof(float),
                                 cudaMemcpyDeviceToDevice, stream.value), "reset incoming HC");
      desc.H = out.ptr;
      desc.inj4 = f.dinj.ptr + t * 4;
      desc.next_w1p = f.norm.ptr;
      desc.Hn_next = hn.ptr;
      desc.Hn_h_next = half.ptr;
      desc.Hn_qx_next = q8.ptr;
      desc.Hn_xsc_next = sc.ptr;
      if (unrotated_shared) {
        desc.sh_out_unrot = unrotated_shared + t * hidden;
        desc.sh_g_unrot = gate + t;
      }
    } else {
      poison(out.ptr, batch * hidden, stream.value);
    }
    launch_q4_moe_lnord_fused9(f.dx.ptr + t * hidden, routes.dids.ptr + t * top_k,
        routes.dw.ptr + t * top_k, w, sh ? &shared : nullptr, hc ? &desc : nullptr,
        hc ? nullptr : out.ptr, batch, top_k, true, ws, stream.value);
    stream.finish("LNORD experts and combine");
    append(result.gu, ws.d_gu_rot, batch * slots * gu_width);
    append(result.act, ws.d_qx_act, batch * slots * inner);
    append(result.act_scale, ws.d_alpha_act, batch * slots);
    append(result.pair, ws.d_pair_out, batch * slots * hidden);
    append(result.out, out.ptr, batch * (hc ? hc_width : hidden));
    if (hc) {
      append(result.norm, hn.ptr, batch * hc_width);
      append(result.norm_half, reinterpret_cast<const uint16_t*>(half.ptr), batch * hc_width);
      append(result.norm_q8, q8.ptr, batch * hc_width / 4);
      append(result.norm_scale, sc.ptr, batch * hc_width / 32);
    }
  }
  return result;
}

void compare_cpu(Diff& diff, const Fixture& f, const RouterCapture& router, const Routes& routes,
                 const LnordMatrix& w13, const LnordMatrix& w2, const LnordMatrix* sh13,
                 const LnordMatrix* sh2, const std::vector<float>& unrotated_shared,
                 const ExpertCapture& cap) {
  const int slots = top_k + (sh13 ? 1 : 0);
  const bool hc = sh13 || !unrotated_shared.empty();
  std::vector<float> gu(cap.gu.size()), pair(cap.pair.size()), out(cap.out.size());
  for (int t = 0; t < tokens; ++t) {
    for (int s = 0; s < slots; ++s) {
      const bool shared = s == top_k;
      const int e = shared ? 0 : routes.ids[t * top_k + s];
      const float weight = shared ? router.gate[t] : routes.weight[t * top_k + s];
      const auto& gu_matrix = shared ? *sh13 : w13;
      const auto& down_matrix = shared ? *sh2 : w2;
      const int slot = slot_index(t, s, slots);
      for (int c = 0; c < gu_width; ++c) {
        std::array<int, 4> dots{};
        for (int g = 0; g < 4; ++g)
          dots[g] = gu_matrix.dot(e, c, g * group, router.qx.data() + t * hidden + g * group);
        gu[slot * gu_width + c] = w13_fold(dots, router.alpha.data() + t * 4, gu_matrix.tau[e * gu_width + c]);
      }
      for (int c = 0; c < hidden; ++c) {
        const int dot = down_matrix.dot(e, c, 0, cap.act.data() + slot * inner);
        pair[slot * hidden + c] = w2_fold(dot, cap.act_scale[slot], down_matrix.tau[e * hidden + c], weight);
      }
    }

    // Use this capture's pair output to isolate the combine from upstream errors.
    std::array<float, hidden> y{};
    for (int c = 0; c < hidden; ++c) y[c] = combine(cap.pair.data(), t, c, hidden, slots, hc);
    inverse_rotation(y.data(), f.output_signs.data());
    if (!unrotated_shared.empty()) {
      for (int c = 0; c < hidden; ++c)
        y[c] = std::fma(router.gate[t], unrotated_shared[t * hidden + c], y[c]);
    }
    if (hc) {
      for (int s = 0; s < 4; ++s) {
        for (int c = 0; c < hidden; ++c) {
          const int i = (t * 4 + s) * hidden + c;
          out[i] = std::fma(f.injection[t * 4 + s], y[c], f.h[i]);
        }
      }
    } else {
      std::copy(y.begin(), y.end(), out.begin() + t * hidden);
    }
  }
  diff.compare("CPU W13", gu, cap.gu, slots, gu_width);
  diff.compare("CPU W2", pair, cap.pair, slots, hidden);
  diff.compare(hc ? "CPU HC residual" : "CPU bare combine", out, cap.out, hc ? 4 : 1, hidden);
}

struct Q8Matrix {
  Device<int8_t> bytes;
  Device<__half> scale;
  Q4Q8WeightView view;
  Q4Weight weight;

  Q8Matrix(int rows, int cols, unsigned seed)
      : bytes(random_dyadic<int8_t>(size_t(rows) * cols, 127, 1, seed)),
        scale(std::vector<__half>(size_t(rows) * (cols / 32), __float2half(0x1p-10f))),
        view{bytes.ptr, scale.ptr, rows, cols},
        weight{2, rows, cols, bytes.ptr, scale.ptr} {}
};

struct Q8Capture {
  std::vector<float> gu, activation_scale, down;
  std::vector<int32_t> activation;
};

Q8Capture capture_q8(const Fixture& f, const Q8Matrix& gu, const Q8Matrix& down,
                     int batch, const Stream& stream) {
  Device<int32_t> qx(batch * hidden / 4);
  Device<float> sc(batch * hidden / 32), gu_out(batch * gu_width), sh_out(batch * hidden);
  Q8Capture result;
  for (int t = 0; t < tokens; t += batch) {
    const float* x = f.dx.ptr + t * hidden;
    cuda_check(q4_dense_quant_q8(x, qx.ptr, sc.ptr, batch, hidden, false, stream.value), "quantize shared input");
    if (batch == 1) {
      cuda_check(q4_dense_gemv_q8(gu.view, qx.ptr, sc.ptr, gu_out.ptr, batch, false, stream.value), "Q8 shared GU");
    } else {
      launch_q4_linear_tc_m8(gu.weight, x, nullptr, qx.ptr, sc.ptr, gu_out.ptr, batch, stream.value, false);
    }
    launch_q4_shared_swiglu_q8(gu_out.ptr, qx.ptr, sc.ptr, batch, inner, true, stream.value);
    stream.finish("Q8 shared GU and SwiGLU");
    append(result.gu, gu_out.ptr, batch * gu_width);
    append(result.activation, qx.ptr, batch * inner / 4);
    append(result.activation_scale, sc.ptr, batch * inner / 32);
    if (batch == 1) {
      cuda_check(q4_dense_gemv_q8(down.view, qx.ptr, sc.ptr, sh_out.ptr, batch, false, stream.value), "Q8 shared down");
    } else {
      launch_q4_linear_tc_m8(down.weight, nullptr, nullptr, qx.ptr, sc.ptr, sh_out.ptr, batch, stream.value, false);
    }
    stream.finish("Q8 shared down");
    append(result.down, sh_out.ptr, batch * hidden);
  }
  return result;
}

std::vector<float> compare_q8(Diff& diff, const Fixture& f, const Stream& stream) {
  const Q8Matrix gu(gu_width, hidden, 241), down(hidden, inner, 251);
  std::puts("Q8 shared expert (eight M=1 calls vs M=8)");
  auto ref = capture_q8(f, gu, down, 1, stream);
  const auto candidate = capture_q8(f, gu, down, tokens, stream);
  diff.compare("shared GU", ref.gu, candidate.gu, 1, gu_width);
  diff.compare("shared SwiGLU Q8 words", ref.activation, candidate.activation, 1, inner / 4);
  diff.compare("shared SwiGLU Q8 scales", ref.activation_scale, candidate.activation_scale, 1, inner / 32);
  diff.compare("shared down", ref.down, candidate.down, 1, hidden);
  return std::move(ref.down);
}

void compare_experts(Diff& diff, const Fixture& f, const RouterCapture& router, const Routes& routes,
                     const LnordMatrix& w13, const LnordMatrix& w2, const LnordMatrix* sh13,
                     const LnordMatrix* sh2, const std::vector<float>& unrotated_shared,
                     const Device<float>& gate, const Stream& stream) {
  Q4MoeLnordWeights w{};
  w.E = weight_experts;
  w.K_w13 = w13.packed.k;
  w.K_w2 = w2.packed.k;
  w.w13_lno = w13.lno();
  w.w13_lut8 = w13.dlut.ptr;
  w.w13_lut_stride = w13.lut_stride;
  w.w13_tau = w13.dtau.ptr;
  w.w2_lno = w2.lno();
  w.w2_lut8 = w2.dlut.ptr;
  w.w2_lut_stride = w2.lut_stride;
  w.w2_tau = w2.dtau.ptr;
  w.sg_in_w13 = f.sx.ptr;
  w.sg_out_g = f.sg.ptr;
  w.sg_out_u = f.su.ptr;
  w.sg_in_w2 = f.sa.ptr;
  w.sg_out_w2 = f.sy.ptr;

  const bool hc = sh13 || !unrotated_shared.empty();
  const int slots = top_k + (sh13 ? 1 : 0);
  Q4MoeLnordShared sh{};
  if (sh13)
    sh = {true, sh13->packed.k, sh13->lno(), sh13->dlut.ptr, sh13->dtau.ptr,
          sh2->lno(), sh2->dlut.ptr, sh2->dtau.ptr, nullptr};
  const Device<float> shared_out(unrotated_shared.empty() ? 1 : unrotated_shared.size());
  if (!unrotated_shared.empty()) {
    cuda_check(cudaMemcpy(shared_out.ptr, unrotated_shared.data(), unrotated_shared.size() * sizeof(float),
                          cudaMemcpyHostToDevice), "upload frozen shared output");
  }

  std::printf("Frozen experts K%d/K%d, %s LUT, %s\n", w.K_w13, w.K_w2,
              w13.lut_stride ? "per-expert" : "shared",
              sh13 ? "nine-slot HC" : hc ? "HC with frozen Q8 shared output" : "bare combine");
  const auto capture = [&](int batch) {
    return capture_experts(f, router, routes, w, sh13 ? &sh : nullptr,
                           unrotated_shared.empty() ? nullptr : shared_out.ptr, gate.ptr, batch, stream);
  };
  const auto ref = capture(1);
  const auto candidate = capture(tokens);
  const unsigned failures_before = diff.failed;
  diff.compare("W13", ref.gu, candidate.gu, slots, gu_width);
  diff.compare("SwiGLU A8", ref.act, candidate.act, slots, inner);
  diff.compare("SwiGLU A8 scale", ref.act_scale, candidate.act_scale, slots, 1);
  diff.compare("W2 weighted pair", ref.pair, candidate.pair, slots, hidden);
  diff.compare(hc ? "HC residual" : "bare output", ref.out, candidate.out, hc ? 4 : 1, hidden);
  if (hc) {
    diff.compare("HC normalized", ref.norm, candidate.norm, 4, hidden);
    diff.compare("HC normalized half", ref.norm_half, candidate.norm_half, 4, hidden);
    diff.compare("HC normalized Q8 words", ref.norm_q8, candidate.norm_q8, 4, hidden / 4);
    diff.compare("HC normalized Q8 scales", ref.norm_scale, candidate.norm_scale, 4, hidden / 32);
  }
  std::puts("  CPU vs M=1");
  compare_cpu(diff, f, router, routes, w13, w2, sh13, sh2, unrotated_shared, ref);
  std::puts("  CPU vs M=8");
  compare_cpu(diff, f, router, routes, w13, w2, sh13, sh2, unrotated_shared, candidate);
  if (diff.failed == failures_before) std::puts("  All comparisons passed");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 1) {
    std::fprintf(stderr, "Usage: %s\nCompare production Qwen4 LNORD M=1 and M=8 CUDA kernels.\n", argv[0]);
    return 2;
  }
  try {
    int device;
    cudaDeviceProp prop{};
    cuda_check(cudaGetDevice(&device), "get CUDA device");
    cuda_check(cudaGetDeviceProperties(&prop, device), "get CUDA device properties");
    std::printf("LNORD differential oracle on %s (SM %d.%d)\n", prop.name, prop.major, prop.minor);
    const Stream stream;
    const Fixture fixture;
    Diff diff;
    const auto router = compare_router(diff, fixture, stream);
    const auto unrotated_shared = compare_q8(diff, fixture, stream);
    const Routes routes;
    const Device<float> gate(router.gate);
    const LnordMatrix sh13(6, gu_width, hidden, 1, false, 281);
    const LnordMatrix sh2(6, hidden, inner, 1, false, 283);
    for (int k13 : {4, 6, 8}) {
      for (bool expert_luts : {false, true}) {
        const LnordMatrix w13(k13, gu_width, hidden, weight_experts, expert_luts, 263);
        for (int k2 : {4, 6, 8}) {
          const LnordMatrix w2(k2, hidden, inner, weight_experts, expert_luts, 269);
          compare_experts(diff, fixture, router, routes, w13, w2,
                          expert_luts ? &sh13 : nullptr, expert_luts ? &sh2 : nullptr, {}, gate, stream);
          if (k13 == 8 && k2 == 8 && !expert_luts)
            compare_experts(diff, fixture, router, routes, w13, w2, nullptr, nullptr, unrotated_shared, gate, stream);
        }
      }
    }
    if (diff.failed) {
      std::printf("LNORD differential oracle found differences in %u comparisons\n", diff.failed);
      return 1;
    }
    std::puts("LNORD differential oracle passed");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "LNORD differential oracle failed: %s\n", e.what());
    return 1;
  }
}
