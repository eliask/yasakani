// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
// Host ASan/LSan lifecycle & fault-injection test for EngineGemma4 (NO libcudart).
#include "mock_cuda_runtime.hpp"
#include "core/steer_hook.cuh"
#include "devmem.hpp"
#include "engine_gemma4.hpp"
#include "gemma4_kernels.hpp"
#include "gpu_caps.hpp"
#include "q35.hpp"
#include <nlohmann/json.hpp>

#include <array>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
using yskn_mock_cuda::Fault;
using yskn_mock_cuda::Kind;
using yskn_mock_cuda::live_count;
using yskn_mock_cuda::require;
using yskn_mock_cuda::reset;
using yskn_mock_cuda::watch_teardown;
using nlohmann::json;

std::string g_last_err;
const char* last_err_cb() { return g_last_err.c_str(); }

struct G4Container {
  static constexpr int payload = 16384;
  json model = {
      {"arch", "gemma4"},
      {"layers", 0},
      {"hidden", yskn::G4_H},
      {"logical_hidden", yskn::G4_LH},
      {"ffn", yskn::G4_FFN},
      {"heads", yskn::G4_NH},
      {"kv_heads", yskn::G4_SL_KVH},
      {"head_dim", yskn::G4_SL_HD},
      {"vocab", 128},
      {"eps", 1e-6},
      {"rope_theta", 10000.0},
      {"global_rope_theta", 1000000.0},
      {"final_logit_softcapping", 30.0},
      {"layer_types", json::array()},
  };
  json tensors = json::array();
  json vectors = json::array();

  void add_linear(const std::string& name, int rows, int cols) {
    tensors.push_back({{"name", name}, {"role", "head"}, {"rows", rows}, {"cols", cols},
                       {"bits", 4}, {"lut_off", payload}, {"scale_off", payload},
                       {"stream_off", payload}, {"stream_bytes", static_cast<size_t>(rows) * (cols / 4)}});
  }

  void add_embed(const std::string& name, int rows, int cols) {
    tensors.push_back({{"name", name}, {"role", "embedding"}, {"layout", "row"},
                       {"rows", rows}, {"cols", cols}, {"bits", 4},
                       {"lut_off", payload}, {"scale_off", payload},
                       {"stream_off", payload}, {"stream_bytes", static_cast<size_t>(rows) * 16},
                       {"rot_in", {{"kind", "fwht"}, {"m", 512}, {"rule", "splitmix64"}, {"sign_seed", 1}, {"sign_offset", 0}}}});
  }

  void add_vec(const std::string& name, int n) {
    vectors.push_back({{"name", name}, {"dtype", "bf16"}, {"off", payload}, {"n", n}});
  }

  void write(const char* path) {
    const std::string metadata = json{{"model", model}, {"tensors", tensors}, {"vectors", vectors}}.dump();
    require(metadata.size() + 32 <= payload, "Gemma4 test container header exceeds payload offset");
    std::array<char, payload> header{};
    const uint32_t version = 1;
    const uint64_t length = metadata.size();
    std::memcpy(header.data(), "YSKN", 4);
    std::memcpy(header.data() + 4, &version, 4);
    std::memcpy(header.data() + 8, &length, 8);
    std::memcpy(header.data() + 32, metadata.data(), metadata.size());
    std::ofstream out(path, std::ios::binary);
    out.write(header.data(), header.size());
    std::array<uint16_t, 8192> lut;
    lut.fill(0x3c00);
    out.write(reinterpret_cast<const char*>(lut.data()), sizeof(lut));
    out.seekp(payload + 2 * 256 * yskn::G4_H - 1);
    out.put(0);
    require(out.good(), "could not write Gemma4 test container");
  }
};

void write_fixtures() {
  G4Container m;
  m.add_linear("lm_head", 128, 512);
  m.add_embed("embed_tokens", 128, yskn::G4_H);
  m.add_vec("norm", yskn::G4_H);
  m.write("gemma4-model.yskn");

  m.model["hidden"] = 256;
  m.write("gemma4-wrong-shape.yskn");
}

bool try_open(const char* path, std::unique_ptr<yskn::EngineGemma4>& out) {
  try {
    out = std::make_unique<yskn::EngineGemma4>(path, 2048, 0);
    return true;
  } catch (const std::exception& ex) {
    g_last_err = ex.what();
    out.reset();
    return false;
  }
}

void test_open_and_fault_injection() {
  reset();
  std::unique_ptr<yskn::EngineGemma4> eng;
  require(!try_open("gemma4-wrong-shape.yskn", eng), "wrong-shape Gemma4 open succeeded");
  require(g_last_err.find("Gemma 4 31B shapes") != std::string::npos, "wrong-shape error lost");
  reset();

  require(try_open("gemma4-model.yskn", eng), "valid mock Gemma4 did not open");
  require(live_count(Kind::stream) == 1, "expected 1 EngineGemma4 stream");
  const int stream_pin_count = yskn_mock_cuda::acquisition;
  watch_teardown();
  eng.reset();
  reset();

  // Sweep stream + pinned allocations
  for (int i = 1; i <= stream_pin_count; ++i) {
    reset(i, /*fail_dev=*/false);
    require(!try_open("gemma4-model.yskn", eng), "injected stream/pinned failure did not fail open");
    require(yskn_mock_cuda::acquisition == i, "open continued acquiring after failure");
  }
  reset();

  // Sweep ALL allocations including cudaMalloc
  require(try_open("gemma4-model.yskn", eng), "reopen Gemma4 failed");
  const int all_count = yskn_mock_cuda::acquisition;
  // Count with fail_device_allocs=true
  watch_teardown();
  eng.reset();
  reset(0, /*fail_dev=*/true);
  require(try_open("gemma4-model.yskn", eng), "reopen Gemma4 with dev tracking failed");
  const int full_acq = yskn_mock_cuda::acquisition;
  watch_teardown();
  eng.reset();
  for (int i = 1; i <= full_acq; ++i) {
    reset(i, /*fail_dev=*/true);
    require(!try_open("gemma4-model.yskn", eng), "injected device/host failure did not fail open");
  }
  reset();
  std::printf("Gemma4: wrong shape, %d stream/pinned + %d full acquisition failures passed (baseline=%d)\n",
              stream_pin_count, full_acq, all_count);
}

void test_graph_capture_faults() {
  reset();
  std::unique_ptr<yskn::EngineGemma4> eng;
  require(try_open("gemma4-model.yskn", eng), "open Gemma4 for graph test failed");

  for (auto failure : {Fault::begin, Fault::end, Fault::instantiate}) {
    yskn_mock_cuda::fault = failure;
    bool threw = false;
    try {
      eng->prepare_wide(32);
    } catch (const std::exception&) {
      threw = true;
    }
    require(threw, "injected graph fault did not throw in prepare_wide");
    require(live_count(Kind::graph) == 0 && live_count(Kind::exec) == 0, "failed graph retained");
    require(yskn_mock_cuda::graph_launches == 0, "failed graph launched");
  }

  // Successful retry populates 32-row graph and releases cleanly on destroy.
  eng->prepare_wide(32);
  require(live_count(Kind::graph) == 0 && live_count(Kind::exec) == 1, "expected 1 wide exec graph");
  int32_t tok = 1;
  int32_t am = 0;
  eng->verify(&tok, 1, /*use_graph=*/1, &am, nullptr, nullptr);
  require(yskn_mock_cuda::graph_launches == 1, "verify did not launch captured graph");
  eng->set_suppress(&tok, 1);
  require(live_count(Kind::exec) == 0, "set_suppress did not drop captured graphs");
  eng->reset();
  watch_teardown();
  eng.reset();
  reset();
  std::puts("Gemma4: graph capture begin/end/instantiate faults, retry, suppress drop, and close passed");
}

}  // namespace

// No-op stubs for CUDA kernel / helper TUs (ZERO .cu files / ZERO libcudart).
namespace yskn {
thread_local int g_pdl_rows = 0;

void gpu_code_arch(int* code_arch, int* sass_arch) {
  if (code_arch) *code_arch = 120;
  if (sass_arch) *sass_arch = 120;
}
bool gpu_volta_path() { return false; }
bool q35_smp2_on() { return false; }
size_t lnord_bytes(int N, int Kc, int bits) { return std::max<size_t>(256, static_cast<size_t>(N) * Kc * bits / 8); }
void lnord_build(const uint4*, int, int, int, uint4*, cudaStream_t) {}
void launch_lnord(const GemvLaunch&, cudaStream_t) {}
void launch_lnord_xw(const GemvLaunch&, cudaStream_t) {}
void launch_pfa_xw(const GemvLaunch&, int, cudaStream_t) {}
void launch_set_int(int*, int, cudaStream_t) {}
void launch_set_ints(const SetInts&, cudaStream_t) {}
void launch_q35_smp(const Q35SmpArgs&, cudaStream_t) {}
void launch_topk8(const TopkArgs&, cudaStream_t) {}
void launch_nll(const NllArgs&, cudaStream_t) {}

#if defined(_MSC_VER)
#define G4R __restrict
#else
#define G4R __restrict__
#endif
void g4_embed_ln1_a8_11_kernel(
    const uint32_t* G4R, int, const uint16_t* G4R, const uint16_t* G4R, const int8_t* G4R,
    const int* G4R, float* G4R, const uint16_t* G4R, float, const int8_t* G4R,
    int8_t* G4R, float* G4R, float*, unsigned*, unsigned*, int) {}
void g4_post_attn_pre_mlp_a8_11_kernel(
    long long* G4R, const float* G4R, const float* G4R, const int8_t* G4R, float* G4R,
    const uint16_t* G4R, const uint16_t* G4R, float, const int8_t* G4R, int8_t* G4R,
    float* G4R, float*, unsigned*, unsigned*, int, int) {}
void g4_post_mlp_next_ln_a8_11_kernel(
    long long* G4R, const float* G4R, const float* G4R, const int8_t* G4R, float* G4R,
    const uint16_t* G4R, const uint16_t* G4R, const uint16_t* G4R, float, const int8_t* G4R,
    int8_t* G4R, float* G4R, float* G4R, float*, unsigned*, unsigned*, int, int) {}
#undef G4R

void launch_g4_init_rope(float*, float, float*, float, cudaStream_t) {}
void launch_g4_embed_ln1_a8(const uint32_t*, int, const uint16_t*, const uint16_t*, const int8_t*,
                            const int*, int, float*, const uint16_t*, float, const int8_t*,
                            int8_t*, float*, float*, unsigned*, unsigned*, int, int, cudaStream_t) {}
void launch_g4_qkv_sl_post(long long*, long long*, long long*, const float*, const float*, const float*, const float*,
                           const int8_t*, const int8_t*, const int8_t*, const uint16_t*, const uint16_t*, float,
                           const float*, const int*, const uint8_t*, int, uint16_t*, uint16_t*, uint16_t*, cudaStream_t) {}
void launch_g4_qkv_gl_post(long long*, long long*, const float*, const float*, const float*,
                           const int8_t*, const int8_t*, const uint16_t*, const uint16_t*, float,
                           const float*, const int*, const uint8_t*, int, int, uint16_t*,
                           uint8_t*, uint16_t*, uint8_t*, uint16_t*, uint16_t*, uint16_t*, uint16_t*, uint16_t*, cudaStream_t) {}
void launch_g4_attn_sl(const uint16_t*, const uint16_t*, const uint16_t*, const int*, const uint8_t*, int,
                       float*, float*, float*, const int8_t*, int8_t*, float*, int, cudaStream_t) {}
void launch_g4_attn_gl(const uint16_t*, const uint8_t*, const uint16_t*, const uint8_t*, const uint16_t*,
                       const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*, const int*, const uint8_t*,
                       int, int, float*, float*, float*, const int8_t*, int8_t*, float*, int, cudaStream_t) {}
void launch_g4_post_attn_pre_mlp_a8(long long*, const float*, const float*, const int8_t*, float*,
                                    const uint16_t*, const uint16_t*, float, const int8_t*, int8_t*, float*,
                                    float*, unsigned*, unsigned*, int, int, int, cudaStream_t) {}
void launch_g4_gelu_mul_a8(long long*, long long*, const float*, const float*, const float*,
                           const int8_t*, const int8_t*, const int8_t*, int8_t*, float*, int, int, cudaStream_t) {}
void launch_g4_post_mlp_next_ln_a8(long long*, const float*, const float*, const int8_t*, float*,
                                   const uint16_t*, const uint16_t*, const uint16_t*, float, const int8_t*,
                                   int8_t*, float*, float*, float*, unsigned*, unsigned*, int, int, int, cudaStream_t) {}
void launch_g4_argmax_softcap(long long*, const float*, const float*, int, float, const uint8_t*, int, int,
                              float*, int*, float*, int*, unsigned*, int*, int*, int, cudaStream_t) {}
void launch_g4_kv_promote(const G4KvPromoteEntry*, int, float*, int, int, int*, int*, int, int, int, cudaStream_t) {}
size_t g4_bdr_attn_part_bytes() { return 256; }
int g4_bdr_shead_grid() { return 1; }
void launch_g4_bdr_embed(const uint32_t*, int, const uint16_t*, const uint16_t*, const int8_t*, const int*, float*, int, cudaStream_t) {}
void launch_g4_bdr_a8_cap(const float*, int, int, const int8_t*, int8_t*, float*, int, int, cudaStream_t) {}
void launch_g4_bdr_post(long long*, const float*, const float*, int, float*, int, int, cudaStream_t) {}
void launch_g4_bdr_a8n(const float*, int, float, const uint16_t*, const int8_t*, float*, int8_t*, float*, int, int, cudaStream_t) {}
void launch_g4_bdr_kv_ring(long long*, long long*, const float*, const float*, const float*, const uint16_t*, const int*, float, uint16_t*, uint16_t*, int, cudaStream_t) {}
void launch_g4_bdr_dynconv_a8(long long*, const float*, const float*, float*, const float*, const uint16_t*, const int8_t*, int8_t*, float*, int, int, cudaStream_t) {}
void launch_g4_bdr_qkv_post(long long*, long long*, long long*, const float*, const float*, const float*, const float*, const uint16_t*, const uint16_t*, const int*, float, float*, float*, float*, int, cudaStream_t) {}
void launch_g4_bdr_attn_part(const float*, const float*, const float*, const uint16_t*, const uint16_t*, const int*, int, float*, cudaStream_t) {}
void launch_g4_bdr_attn_comb_a8(const float*, const int8_t*, int8_t*, float*, int, int, cudaStream_t) {}
void launch_g4_bdr_post_conv_res(long long*, const float*, const float*, const float*, const uint16_t*, int, float*, cudaStream_t) {}
void launch_g4_bdr_glu_a8(long long*, long long*, const float*, const float*, const float*, int, const int8_t*, int8_t*, float*, int, int, cudaStream_t) {}
void launch_g4_bdr_hproj(const float*, const uint16_t*, float*, int, cudaStream_t) {}
void launch_g4_bdr_shead(const float*, const float*, const int8_t*, const float*, const int8_t*, const float*, int, int, int, float*, float*, unsigned*, int*, int*, float*, float*, int*, int, cudaStream_t) {}
size_t bdr_topk_cand() { return 256; }
void launch_g4_bdr_hcap(const float*, const float*, const int*, const uint16_t*, const uint16_t*, int*, const int*, const int*, const float*, const float*, uint8_t*, int*, const int*, const int*, int, cudaStream_t) {}
void launch_bdr_block_ids(const int*, int, int*, int, cudaStream_t) {}
void launch_bdr_topk16(float*, int, float*, int*, int, float*, int*, cudaStream_t) {}
void launch_bdr_select(const float*, const float*, const int*, const uint16_t*, const uint16_t*, int*, int*, const Q35SmpParams*, const int*, const int*, int, cudaStream_t, int*, float*, int*) {}

namespace core {
template <typename ActT>
void launch_steer_subblock(ActT*, int, int, const SteerLayerOp*, int, float*, size_t, cudaStream_t) {}
template void launch_steer_subblock<float>(float*, int, int, const SteerLayerOp*, int, float*, size_t, cudaStream_t);
void SteerHook::clear() noexcept { entries_.clear(); any_active_ = false; total_vram_bytes_ = 0; }
void SteerHook::add_spec(const std::string&, int, int, cudaStream_t, int) {}
uint64_t SteerHook::state_hash() const noexcept { return 0; }
void SteerHook::stats(uint64_t* f, uint64_t* t, cudaStream_t) const { if (f) *f = 0; if (t) *t = 0; }
void SteerHook::reset_stats(cudaStream_t) {}
}  // namespace core
}  // namespace yskn

extern "C" int yskn_repack_warp_to_frag(const uint32_t*, uint32_t*, int, int, int, void*) { return 0; }

int main() {
  yskn_mock_cuda::error_cb = last_err_cb;
  const auto build_dir = std::filesystem::current_path();
  const auto fixture_dir = yskn_mock_cuda::make_temp_dir("gemma4-fixtures");
  std::filesystem::current_path(fixture_dir);
  write_fixtures();
  test_open_and_fault_injection();
  test_graph_capture_faults();
  for (const char* p : {"gemma4-model.yskn", "gemma4-wrong-shape.yskn"}) std::filesystem::remove(p);
  std::filesystem::current_path(build_dir);
  std::filesystem::remove(fixture_dir);
  std::puts("EngineGemma4 failed open, graph capture, and teardown passed");
}
