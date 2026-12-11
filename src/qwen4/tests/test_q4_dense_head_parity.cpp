// SPDX-License-Identifier: Apache-2.0
#include "q4_dense_turbo.cuh"
#include "q4_kernels.cuh"
#include "q4_lnord_dense.cuh"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using namespace yskn_q4;
constexpr int kRows = 8;
constexpr int kHidden = 2048;
constexpr int kStreams = 4;
constexpr int kHcWidth = kHidden * kStreams;
constexpr float kEps = 1e-6f;

void check(cudaError_t status, const char* call) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", call, cudaGetErrorString(status));
    throw std::runtime_error("CUDA call failed");
  }
}
#define CUDA_CHECK(call) check((call), #call)

template <class T>
struct DeviceBuffer {
  explicit DeviceBuffer(size_t count) {
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&data), count * sizeof(T)));
  }
  explicit DeviceBuffer(const std::vector<T>& host) : DeviceBuffer(host.size()) {
    CUDA_CHECK(cudaMemcpy(data, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
  }
  ~DeviceBuffer() { cudaFree(data); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  std::vector<T> read(size_t count) const {
    std::vector<T> host(count);
    CUDA_CHECK(cudaMemcpy(host.data(), data, count * sizeof(T), cudaMemcpyDeviceToHost));
    return host;
  }

  T* data = nullptr;
};

struct Comparison {
  const char* fixture;
  int rows;
  bool pdl;
  bool graph = false;
};

template <class T>
struct Results {
  explicit Results(int width) : width(width), serial(size_t(kRows) * width), batch(size_t(kRows) * width) {}

  T* at(bool batched, int row) { return (batched ? batch : serial).data + size_t(row) * width; }

  void verify(Comparison c, const char* name) const {
    const size_t count = size_t(c.rows) * width;
    const auto expected = serial.read(count);
    const auto actual = batch.read(count);
    for (size_t i = 0; i < count; ++i) {
      if (std::memcmp(&expected[i], &actual[i], sizeof(T)) != 0) {
        uint32_t want = 0, got = 0;
        static_assert(sizeof(T) <= sizeof(want));
        std::memcpy(&want, &expected[i], sizeof(T));
        std::memcpy(&got, &actual[i], sizeof(T));
        std::fprintf(stderr, "%s %s M=%d PDL=%s graph=%s row=%zu col=%zu: expected 0x%08x, got 0x%08x\n",
                     c.fixture, name, c.rows, c.pdl ? "on" : "off", c.graph ? "yes" : "no",
                     i / width, i % width, unsigned(want), unsigned(got));
        throw std::runtime_error("bitwise mismatch");
      }
    }
  }

  int width;
  DeviceBuffer<T> serial;
  DeviceBuffer<T> batch;
};

template <class Launch, class Verify>
void check_rows(const char* fixture, cudaStream_t stream, Launch launch, Verify verify) {
  q4_set_pdl_mask(0);
  for (int row = 0; row < kRows; ++row) launch(false, row, 1, false);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  for (bool pdl : {false, true}) {
    q4_set_pdl_mask(pdl ? (1 | 8 | 32) : 0);
    for (int rows = 1; rows <= kRows; ++rows) {
      launch(true, 0, rows, pdl);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      verify({fixture, rows, pdl});
    }
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    launch(true, 0, kRows, pdl);
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    CUDA_CHECK(cudaGraphLaunch(exec, stream));
    CUDA_CHECK(cudaGraphLaunch(exec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    verify({fixture, kRows, pdl, true});
  }
  std::printf("%s passed at M=1..8 with PDL off and on\n", fixture);
}

std::vector<float> activations(int width) {
  std::vector<float> x(size_t(kRows) * width);
  std::mt19937 rng(31);
  for (int row = 0; row < kRows; ++row) {
    for (int c = 0; c < width; ++c) {
      float value = float(int(rng() % 4095) - 2047) * std::ldexp(1.0f, (c / 32 + row) % 17 - 18);
      if (row == 0 || (c / 32) % 13 == 0) value = (c & 1) ? -0.0f : 0.0f;
      if (row == 1) value = float(1 + c % 31) / 32.0f;
      x[size_t(row) * width + c] = value;
    }
  }
  // A block with scale near one and activations at and around rounding ties.
  float* ties = x.data() + 2 * width;
  ties[0] = 127.0f;
  ties[1] = 0.5f;
  ties[2] = std::nextafter(0.5f, 0.0f);
  ties[3] = std::nextafter(0.5f, 1.0f);
  ties[4] = -1.5f;
  return x;
}

struct Q8Weights {
  Q8Weights(int n, int k, bool head = false)
      : values(make_values(n, k, head)), scales(make_scales(n, k, head)), view{values.data, scales.data, n, k} {}

  Q4Weight weight() const { return {2, view.N, view.K, view.wq, view.ws}; }

  static std::vector<int8_t> make_values(int n, int k, bool head) {
    std::mt19937 rng(47);
    std::vector<int8_t> result(size_t(n) * k);
    for (auto& byte : result) byte = int8_t(head ? int(rng() % 11) - 5 : int(rng() % 255) - 127);
    if (head) {
      // These non-adjacent vocabulary IDs tie for the maximum on the positive row.
      for (int c = 0; c < k; ++c) result[k + c] = result[size_t(n - 1) * k + c] = 127;
    }
    return result;
  }

  static std::vector<__half> make_scales(int n, int k, bool head) {
    std::vector<__half> result(size_t(n) * (k / 32));
    for (size_t i = 0; i < result.size(); ++i) {
      const float scale = head ? 0x1p-10f : std::ldexp(float(32 + i % 11), int(i % 11) - 18);
      result[i] = __float2half_rn(i < size_t(k / 32) ? -0.0f : scale);
    }
    return result;
  }

  DeviceBuffer<int8_t> values;
  DeviceBuffer<__half> scales;
  Q4Q8WeightView view;
};

void test_dense(int n, int k, cudaStream_t stream) {
  const DeviceBuffer<float> x(activations(k));
  const Q8Weights w(n, k);
  Results<int32_t> qx(k / 4);
  Results<float> scales(k / 32), y(n);
  char fixture[64];
  std::snprintf(fixture, sizeof(fixture), "Q8 GEMV [%d, %d]", n, k);
  check_rows(fixture, stream, [&](bool batch, int row, int rows, bool pdl) {
    CUDA_CHECK(q4_dense_quant_q8(x.data + size_t(row) * k, qx.at(batch, row), scales.at(batch, row), rows, k, pdl, stream));
    CUDA_CHECK(q4_dense_gemv_q8(w.view, qx.at(batch, row), scales.at(batch, row), y.at(batch, row), rows, pdl, stream));
  }, [&](Comparison c) {
    qx.verify(c, "packed input");
    scales.verify(c, "input scales");
    y.verify(c, "projection");
  });
}

void test_hc(cudaStream_t stream) {
  const DeviceBuffer<float> initial(activations(kHcWidth));
  const DeviceBuffer<float> norm(std::vector<float>(kHcWidth, 0.875f));
  const DeviceBuffer<int8_t> signs([] {
    std::vector<int8_t> v(kHidden);
    for (int i = 0; i < kHidden; ++i) v[i] = i % 3 ? 1 : -1;
    return v;
  }());
  const Q8Weights down(256, kHcWidth), up(kHcWidth, 256);
  const DeviceBuffer<uint16_t> inj_weights([] {
    std::vector<uint16_t> v(kStreams * kHcWidth);
    for (size_t i = 0; i < v.size(); ++i) v[i] = i % 7 ? 0x3c00 : 0xbc10;
    return v;
  }());
  const Q4Weight inj{1, kStreams, kHcWidth, inj_weights.data};
  Results<float> residual(kHcWidth), residual_only(kHcWidth), rotated(kHcWidth);
  Results<float> hn(kHcWidth), lo(256), alpha(kStreams), mixed(kHidden);
  Results<__half> mixed_h(kHidden), hn_h(kHcWidth), rotated_h(kHcWidth);
  Results<int32_t> qx(kHcWidth / 4), rotated_qx(kHcWidth / 4);
  Results<float> scales(kHcWidth / 32), rotated_scales(kHcWidth / 32), rotated_hn(kHcWidth);
  check_rows("Q8 HC pre and residual combine", stream, [&](bool batch, int row, int rows, bool) {
    auto reset_h = [&](Results<float>& h) {
      CUDA_CHECK(cudaMemcpyAsync(h.at(batch, row), initial.data + size_t(row) * kHcWidth,
                                size_t(rows) * kHcWidth * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    };
    reset_h(residual);
    reset_h(residual_only);
    reset_h(rotated);
    launch_q4_hc_norm(residual.at(batch, row), norm.data, hn.at(batch, row), nullptr,
                      qx.at(batch, row), scales.at(batch, row), rows, kHidden, kStreams, kEps, stream);
    launch_q4_hc_down_inj_act(down.weight(), &inj, hn.at(batch, row), nullptr,
                             qx.at(batch, row), scales.at(batch, row), lo.at(batch, row), nullptr,
                             alpha.at(batch, row), rows, stream);
    launch_q4_hc_up_mix_mean(up.weight(), hn.at(batch, row), lo.at(batch, row), nullptr,
                            mixed.at(batch, row), mixed_h.at(batch, row), rows, stream);
    launch_q4_hc_combine_norm(residual.at(batch, row), mixed.at(batch, row), alpha.at(batch, row), norm.data,
                              hn.at(batch, row), hn_h.at(batch, row), qx.at(batch, row), scales.at(batch, row),
                              rows, kHidden, kStreams, kEps, stream);
    launch_q4_hc_combine_norm(residual_only.at(batch, row), mixed.at(batch, row), alpha.at(batch, row), nullptr,
                              nullptr, nullptr, nullptr, nullptr, rows, kHidden, kStreams, kEps, stream);
    launch_q4_lnord_rot_out_hc_combine_norm(
        mixed.at(batch, row), signs.data, rotated.at(batch, row), alpha.at(batch, row), norm.data,
        rotated_hn.at(batch, row), rotated_h.at(batch, row), rotated_qx.at(batch, row), rotated_scales.at(batch, row),
        rows, kEps, stream);
    CUDA_CHECK(cudaGetLastError());
  }, [&](Comparison c) {
    lo.verify(c, "down + activation");
    alpha.verify(c, "injection");
    mixed.verify(c, "up + mix");
    mixed_h.verify(c, "FP16 mix");
    residual.verify(c, "residual");
    residual_only.verify(c, "residual-only");
    hn.verify(c, "RMS output");
    hn_h.verify(c, "FP16 RMS output");
    qx.verify(c, "Q8 RMS output");
    scales.verify(c, "Q8 RMS scales");
    rotated.verify(c, "rotated residual");
    rotated_hn.verify(c, "rotated RMS output");
    rotated_h.verify(c, "rotated FP16 RMS output");
    rotated_qx.verify(c, "rotated Q8 RMS output");
    rotated_scales.verify(c, "rotated Q8 RMS scales");
  });
}

void test_head(cudaStream_t stream) {
  constexpr int vocab = 4099;
  const Q8Weights w(vocab, kHidden, true);
  const DeviceBuffer<float> x(activations(kHidden));
  Q4DenseTurboWorkspace ws;
  CUDA_CHECK(ws.allocate(kRows));
  Results<float> logits(vocab), scores(1);
  Results<int32_t> tokens(1), tokens_only(1);
  check_rows("Fused Q8 LM head", stream, [&](bool batch, int row, int rows, bool pdl) {
    const float* input = x.data + size_t(row) * kHidden;
    CUDA_CHECK(q4_lm_head_argmax_q8(ws, w.view, input, tokens.at(batch, row), scores.at(batch, row),
                                  logits.at(batch, row), pdl, stream, rows));
    CUDA_CHECK(q4_lm_head_argmax_q8(ws, w.view, input, tokens_only.at(batch, row), nullptr, nullptr, pdl, stream, rows));
  }, [&](Comparison c) {
    logits.verify(c, "logits");
    tokens.verify(c, "winning token");
    scores.verify(c, "winning score");
    tokens_only.verify(c, "argmax-only winning token");
    const auto predicted = tokens_only.batch.read(c.rows);
    if (predicted[0] != 0 || (c.rows >= 2 && predicted[1] != 1)) {
      throw std::runtime_error("expected the lowest vocabulary ID to win each head tie");
    }
  });
  ws.free_all();
}
}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::strcmp(argv[1], "--help") == 0) {
    std::puts("Usage: test_q4_dense_head_parity\n"
              "Compare Q8 dense GEMV, HC and LM head at M=1..8 against serial M=1.\n"
              "Requires a CUDA device with PDL support. Runs with PDL off and on.");
    return 0;
  }
  if (argc != 1) {
    std::fputs("Usage: test_q4_dense_head_parity [--help]\n", stderr);
    return 2;
  }
  try {
    int device = 0, major = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    if (major < 9) throw std::runtime_error("PDL requires compute capability 9.0 or newer");
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    test_dense(12288, 2048, stream);
    test_dense(9856, 2048, stream);
    test_dense(2048, 4096, stream);
    test_dense(2049, 512, stream);
    test_dense(35, 96, stream);
    test_hc(stream);
    test_head(stream);
    CUDA_CHECK(cudaStreamDestroy(stream));
    std::puts("Qwen4 Q8 dense, HC and LM head match serial M=1 bit-for-bit");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "Qwen4 dense/head parity failed: %s\n", e.what());
    return 1;
  }
}
