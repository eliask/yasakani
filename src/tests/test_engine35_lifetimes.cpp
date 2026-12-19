// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#include "mock_cuda_runtime.hpp"
#include "core/steer_hook.cuh"
#include "gemma4_kernels.hpp"
#include "gpu_caps.hpp"
#include "q35.hpp"
#include "q35_g6.hpp"
#include "q35_loop.hpp"
#include <nlohmann/json.hpp>
#include "yskn_abi.h"

#include <array>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>

extern "C" int yskn_load_bdraft(yskn_engine*, const char*);
extern "C" int yskn_bdraft_step(yskn_engine*, int, int, int, int);
extern "C" int yskn_prefill_rows_k20(yskn_engine*, const int32_t*, int, int32_t*, int32_t*, int32_t*, float*);

namespace {
using yskn_mock_cuda::Fault;
using yskn_mock_cuda::Kind;
using yskn_mock_cuda::live_count;
using yskn_mock_cuda::require;
using yskn_mock_cuda::reset;
using yskn_mock_cuda::watch_teardown;
using nlohmann::json;

struct Container {
  static constexpr int payload = 16384;
  json model = {{"arch", "qwen3_5"}, {"layers", 0}, {"hidden", 5120}, {"ffn", 512},
                {"heads", 24}, {"kv_heads", 4}, {"head_dim", 256}, {"vocab", 128},
                {"eps", 1e-6}, {"rope_theta", 10000.0}, {"layer_types", json::array()}};
  json tensors = json::array();
  json vectors = json::array();

  void tensor(const std::string& name, int rows) {
    tensors.push_back({{"name", name}, {"role", "head"}, {"rows", rows}, {"cols", 512},
                       {"bits", 4}, {"lut_off", payload}, {"scale_off", payload},
                       {"stream_off", payload}, {"stream_bytes", rows * 128}});
  }

  void vector(const std::string& name, int n) {
    vectors.push_back({{"name", name}, {"dtype", "bf16"}, {"off", payload}, {"n", n}});
  }

  void write(const char* path) {
    const std::string metadata = json{{"model", model}, {"tensors", tensors}, {"vectors", vectors}}.dump();
    require(metadata.size() + 32 <= payload, "test container header exceeds payload offset");
    std::array<char, payload> header{};
    const uint32_t version = 1;
    const uint64_t length = metadata.size();
    std::memcpy(header.data(), "YSKN", 4);
    std::memcpy(header.data() + 4, &version, 4);
    std::memcpy(header.data() + 8, &length, 8);
    std::memcpy(header.data() + 32, metadata.data(), metadata.size());
    std::ofstream out(path, std::ios::binary);
    out.write(header.data(), header.size());
    // The host loader reads the LUT and scales. Kernel inputs share a zero-filled payload.
    std::array<uint16_t, 8192> lut;
    lut.fill(0x3c00);
    out.write(reinterpret_cast<const char*>(lut.data()), sizeof(lut));
    out.seekp(payload + 2 * 256 * 5120 - 1);
    out.put(0);
    require(out.good(), "could not write test container");
  }
};

void write_containers() {
  Container model;
  model.tensor("lm_head", 128);
  model.vector("norm", 5120);
  model.vector("embed_tokens", 128 * 5120);
  model.write("model.yskn");
  model.model["hidden"] = 256;
  model.write("wrong-shape.yskn");

  Container draft;
  draft.model["arch"] = "bdraft2";
  draft.tensor("bdraft2.fc", 64);
  draft.vector("bdraft2.hidden_norm", 5120);
  draft.vector("bdraft2.norm", 5120);
  draft.vector("bdraft2.sel.hp", 256 * 5120);
  draft.vector("bdraft2.sel.pred", 128 * 256);
  draft.vector("bdraft2.sel.succ", 128 * 256);
  for (int i = 0; i < 5; ++i) {
    const std::string prefix = "bdraft2.layers." + std::to_string(i) + ".";
    for (const char* name : {"q", "k", "v", "o", "gate", "up", "down", "akp", "mkp"})
      draft.tensor(prefix + name, 64);
    for (const char* name : {"ln1", "ln2"}) draft.vector(prefix + name, 5120);
    for (const char* name : {"q_norm", "k_norm"}) draft.vector(prefix + name, 128);
    for (const char* name : {"abase", "mbase"}) draft.vector(prefix + name, 4 * 5120);
  }
  draft.write("draft.yskn");
}

yskn_engine* open(const char* path, bool tp) {
  const int32_t devices[] = {0, 1};
  return tp ? yskn_open_tp(path, 64, devices, 2, 0) : yskn_open(path, 64, 0, 0);
}

void test_open(bool tp) {
  reset();
  require(open("wrong-shape.yskn", tp) == nullptr, "wrong-shape open succeeded");
  require(std::strstr(yskn_last_error(), "27B shapes"), "wrong-shape error was lost");
  reset();

  auto* engine = open("model.yskn", tp);
  require(engine, "valid mock model did not open");
  require(live_count(Kind::stream) == (tp ? 10 : 3), "expected Engine35 streams were not acquired");
  const int count = yskn_mock_cuda::acquisition;
  watch_teardown();
  yskn_close(engine);
  require(yskn_mock_cuda::device == 0, "close left the peer device selected");

  for (int i = 1; i <= count; ++i) {
    reset(i);
    require(open("model.yskn", tp) == nullptr, "injected acquisition failure did not fail open");
    require(yskn_mock_cuda::acquisition == i, "open continued acquiring after failure");
    require(yskn_mock_cuda::device == 0, "failed open left the peer device selected");
  }
  reset();
  std::printf("TP=%d: wrong shape, %d failed acquisitions, and normal close passed\n", tp ? 2 : 1, count);
}

void test_graphs() {
  auto* engine = open("model.yskn", false);
  require(engine && yskn_load_bdraft(engine, "draft.yskn") == 0, "could not load mock B-draft");
  for (auto failure : {Fault::begin, Fault::end, Fault::instantiate}) {
    yskn_mock_cuda::fault = failure;
    require(yskn_bdraft_step(engine, 1, 0, 0, 1) == -1, "injected graph failure did not propagate");
    require(live_count(Kind::graph) == 0 && live_count(Kind::exec) == 0, "failed graph was retained");
    require(yskn_mock_cuda::graph_launches == 0, "failed graph was launched");
  }

  require(yskn_bdraft_step(engine, 1, 0, 0, 1) == 0, "capture could not be retried");
  require(yskn_bdraft_step(engine, 1, 0, 0, 1) == 0, "cache could not be reused");
  require(live_count(Kind::exec) == 1 && yskn_mock_cuda::graph_launches == 2, "B-draft cache did not reuse executable");
  const int32_t layer = 0;
  require(yskn_set_capture(engine, &layer, 1) == 0, "could not invalidate captured passes");
  require(live_count(Kind::exec) == 0, "graph invalidation retained B-draft executable");
  require(yskn_set_opt(engine, 10, 1000) == 0, "could not enable sampling");
  const int allocations = live_count(Kind::device);
  int32_t first = 0;
  require(yskn_prefill_rows_k20(engine, nullptr, 0, &first, nullptr, nullptr, nullptr) == -1 &&
          std::strstr(yskn_last_error(), "context overflow"), "top-20 scratch path was not reached");
  require(live_count(Kind::device) == allocations + 2, "top-20 scratch was not acquired");
  require(yskn_bdraft_step(engine, 1, 0, 0, 1) == 0, "could not repopulate B-draft cache");
  watch_teardown();
  yskn_close(engine);
  reset();

  engine = open("model.yskn", true);
  require(engine && yskn_load_bdraft(engine, "draft.yskn") == 0, "could not load TP mock B-draft");
  // A sharded head without a drafter sub-head throws inside the capture body.
  require(yskn_bdraft_step(engine, 0, 0, 1, 1) == -1, "B-draft capture body should have thrown");
  require(std::strstr(yskn_last_error(), "sharded lm_head"), "capture body error was lost");
  require(live_count(Kind::graph) == 0, "aborted capture retained its temporary graph");
  require(yskn_bdraft_step(engine, 1, 0, 0, 1) == 0, "capture remained active after body exception");
  watch_teardown();
  yskn_close(engine);
  reset();
}
}  // namespace

// No-op stubs for Engine35 / Gemma4 CUDA kernel & helper TUs (ZERO .cu files / ZERO libcudart).
extern "C" int yskn_repack_warp_to_frag(const uint32_t*, uint32_t*, int, int, int, void*) { return 0; }

namespace yskn {
size_t bdr_attn_part_bytes() { return 256; }
int bdr_shead_grid() { return 1; }
size_t bdr_topk_cand() { return 256; }
size_t g4_bdr_attn_part_bytes() { return 256; }
int g4_bdr_shead_grid() { return 1; }
void g4_embed_ln1_a8_11_kernel(uint32_t const*, int, uint16_t const*, uint16_t const*, int8_t const*, int const*, float*, uint16_t const*, float, int8_t const*, int8_t*, float*, float*, uint32_t*, uint32_t*, int) {}
void g4_post_attn_pre_mlp_a8_11_kernel(long long*, float const*, float const*, int8_t const*, float*, uint16_t const*, uint16_t const*, float, int8_t const*, int8_t*, float*, float*, uint32_t*, uint32_t*, int, int) {}
void g4_post_mlp_next_ln_a8_11_kernel(long long*, float const*, float const*, int8_t const*, float*, uint16_t const*, uint16_t const*, uint16_t const*, float, int8_t const*, int8_t*, float*, float*, float*, uint32_t*, uint32_t*, int, int) {}
void gpu_code_arch(int* ptx, int* sass) { if (ptx) *ptx = 120; if (sass) *sass = 120; }
bool gpu_sm90_features() { return false; }
bool gpu_volta_path() { return false; }
void init_q35_atx_kvx_attrs() {}
void launch_argmax(yskn::ArgmaxArgs const&, cudaStream_t) {}
void launch_bdr_a8(float const*, int, int, float const*, uint16_t const*, int8_t const*, float*, int8_t*, float*, int, cudaStream_t) {}
void launch_bdr_a8_cap(float const*, int, int, int8_t const*, int8_t*, float*, int, cudaStream_t) {}
void launch_bdr_a8_cap_rows(float const*, int, int const*, int8_t const*, int8_t*, float*, int, cudaStream_t) {}
void launch_bdr_a8n(float const*, int, int, float, uint16_t const*, int8_t const*, float*, int8_t*, float*, int, cudaStream_t) {}
void launch_bdr_a8n_rows(float const*, int, int, float, uint16_t const*, int8_t const*, float*, int8_t*, float*, int, int const*, cudaStream_t) {}
void launch_bdr_attn_comb_a8(float const*, int8_t const*, int8_t*, float*, int, cudaStream_t) {}
void launch_bdr_attn_part(float const*, float const*, float const*, uint16_t const*, uint16_t const*, int const*, int, float*, cudaStream_t) {}
void launch_bdr_attn_part_ms(float const*, float const*, float const*, float*, yskn::BdrMs const&, cudaStream_t) {}
void launch_bdr_block_ids(int const*, int, int*, int, cudaStream_t) {}
void launch_bdr_block_ids_ms(int const*, int, int*, int, yskn::BdrMs const&, cudaStream_t) {}
void launch_bdr_dynconv_a8(long long*, float const*, float const*, float*, float const*, uint16_t const*, int8_t const*, int8_t*, float*, int, cudaStream_t) {}
void launch_bdr_dynconv_a8_ms(long long*, float const*, float const*, float*, float const*, uint16_t const*, int8_t const*, int8_t*, float*, int, int const*, cudaStream_t) {}
void launch_bdr_embed(uint16_t const*, int const*, float*, int, cudaStream_t) {}
void launch_bdr_glu_a8(long long*, long long*, float const*, float const*, float const*, int, int8_t const*, int8_t*, float*, int, cudaStream_t) {}
void launch_bdr_hcap(float const*, float const*, int const*, uint16_t const*, uint16_t const*, int*, int const*, int const*, float const*, float const*, uint8_t*, int*, int const*, int const*, int, cudaStream_t) {}
void launch_bdr_hproj(float const*, uint16_t const*, float*, int, cudaStream_t) {}
void launch_bdr_kv_ring(long long*, long long*, float const*, float const*, float const*, uint16_t const*, int const*, float, uint16_t*, uint16_t*, int, cudaStream_t) {}
void launch_bdr_kv_ring_ms(long long*, long long*, float const*, float const*, float const*, uint16_t const*, float, int, yskn::BdrMsCtx const&, cudaStream_t) {}
void launch_bdr_map_ids(int*, int const*, int, cudaStream_t) {}
void launch_bdr_post(long long*, float const*, float const*, int, float*, int, int, cudaStream_t) {}
void launch_bdr_post_conv_res(long long*, float const*, float const*, float const*, uint16_t const*, int, float*, cudaStream_t) {}
void launch_bdr_post_conv_res_ms(long long*, float const*, float const*, float const*, uint16_t const*, int, float*, int const*, cudaStream_t) {}
void launch_bdr_qkv_post(long long*, long long*, long long*, float const*, float const*, float const*, float const*, uint16_t const*, uint16_t const*, int const*, float, float*, float*, float*, int, cudaStream_t) {}
void launch_bdr_qkv_post_ms(long long*, long long*, long long*, float const*, float const*, float const*, float const*, uint16_t const*, uint16_t const*, int const*, float, float*, float*, float*, int, cudaStream_t) {}
void launch_bdr_select(float const*, float const*, int const*, uint16_t const*, uint16_t const*, int*, int*, yskn::Q35SmpParams const*, int const*, int const*, int, cudaStream_t, int*, float*, int*) {}
void launch_bdr_select_ms(float const*, float const*, int const*, uint16_t const*, uint16_t const*, int*, yskn::Q35SmpParams const*, int const*, yskn::BdrMs const&, cudaStream_t) {}
void launch_bdr_shead(float const*, float const*, int8_t const*, float const*, int8_t const*, float const*, int, int, int, float*, float*, uint32_t*, int*, int*, float*, float*, int*, int, cudaStream_t) {}
void launch_bdr_topk16(float*, int, float*, int*, int, float*, int*, cudaStream_t) {}
void launch_g4_argmax_softcap(long long*, float const*, float const*, int, float, uint8_t const*, int, int, float*, int*, float*, int*, uint32_t*, int*, int*, int, cudaStream_t) {}
void launch_g4_attn_gl(uint16_t const*, uint8_t const*, uint16_t const*, uint8_t const*, uint16_t const*, uint16_t const*, uint16_t const*, uint16_t const*, uint16_t const*, int const*, uint8_t const*, int, int, float*, float*, float*, int8_t const*, int8_t*, float*, int, cudaStream_t) {}
void launch_g4_attn_sl(uint16_t const*, uint16_t const*, uint16_t const*, int const*, uint8_t const*, int, float*, float*, float*, int8_t const*, int8_t*, float*, int, cudaStream_t) {}
void launch_g4_bdr_a8_cap(float const*, int, int, int8_t const*, int8_t*, float*, int, int, cudaStream_t) {}
void launch_g4_bdr_a8n(float const*, int, float, uint16_t const*, int8_t const*, float*, int8_t*, float*, int, int, cudaStream_t) {}
void launch_g4_bdr_attn_comb_a8(float const*, int8_t const*, int8_t*, float*, int, int, cudaStream_t) {}
void launch_g4_bdr_attn_part(float const*, float const*, float const*, uint16_t const*, uint16_t const*, int const*, int, float*, cudaStream_t) {}
void launch_g4_bdr_dynconv_a8(long long*, float const*, float const*, float*, float const*, uint16_t const*, int8_t const*, int8_t*, float*, int, int, cudaStream_t) {}
void launch_g4_bdr_embed(uint32_t const*, int, uint16_t const*, uint16_t const*, int8_t const*, int const*, float*, int, cudaStream_t) {}
void launch_g4_bdr_glu_a8(long long*, long long*, float const*, float const*, float const*, int, int8_t const*, int8_t*, float*, int, int, cudaStream_t) {}
void launch_g4_bdr_hcap(float const*, float const*, int const*, uint16_t const*, uint16_t const*, int*, int const*, int const*, float const*, float const*, uint8_t*, int*, int const*, int const*, int, cudaStream_t) {}
void launch_g4_bdr_hproj(float const*, uint16_t const*, float*, int, cudaStream_t) {}
void launch_g4_bdr_kv_ring(long long*, long long*, float const*, float const*, float const*, uint16_t const*, int const*, float, uint16_t*, uint16_t*, int, cudaStream_t) {}
void launch_g4_bdr_post(long long*, float const*, float const*, int, float*, int, int, cudaStream_t) {}
void launch_g4_bdr_post_conv_res(long long*, float const*, float const*, float const*, uint16_t const*, int, float*, cudaStream_t) {}
void launch_g4_bdr_qkv_post(long long*, long long*, long long*, float const*, float const*, float const*, float const*, uint16_t const*, uint16_t const*, int const*, float, float*, float*, float*, int, cudaStream_t) {}
void launch_g4_bdr_shead(float const*, float const*, int8_t const*, float const*, int8_t const*, float const*, int, int, int, float*, float*, uint32_t*, int*, int*, float*, float*, int*, int, cudaStream_t) {}
void launch_g4_embed_ln1_a8(uint32_t const*, int, uint16_t const*, uint16_t const*, int8_t const*, int const*, int, float*, uint16_t const*, float, int8_t const*, int8_t*, float*, float*, uint32_t*, uint32_t*, int, int, cudaStream_t) {}
void launch_g4_gelu_mul_a8(long long*, long long*, float const*, float const*, float const*, int8_t const*, int8_t const*, int8_t const*, int8_t*, float*, int, int, cudaStream_t) {}
void launch_g4_init_rope(float*, float, float*, float, cudaStream_t) {}
void launch_g4_kv_promote(yskn::G4KvPromoteEntry const*, int, float*, int, int, int*, int*, int, int, int, cudaStream_t) {}
void launch_g4_post_attn_pre_mlp_a8(long long*, float const*, float const*, int8_t const*, float*, uint16_t const*, uint16_t const*, float, int8_t const*, int8_t*, float*, float*, uint32_t*, uint32_t*, int, int, int, cudaStream_t) {}
void launch_g4_post_mlp_next_ln_a8(long long*, float const*, float const*, int8_t const*, float*, uint16_t const*, uint16_t const*, uint16_t const*, float, int8_t const*, int8_t*, float*, float*, float*, uint32_t*, uint32_t*, int, int, int, cudaStream_t) {}
void launch_g4_qkv_gl_post(long long*, long long*, float const*, float const*, float const*, int8_t const*, int8_t const*, uint16_t const*, uint16_t const*, float, float const*, int const*, uint8_t const*, int, int, uint16_t*, uint8_t*, uint16_t*, uint8_t*, uint16_t*, uint16_t*, uint16_t*, uint16_t*, uint16_t*, cudaStream_t) {}
void launch_g4_qkv_sl_post(long long*, long long*, long long*, float const*, float const*, float const*, float const*, int8_t const*, int8_t const*, int8_t const*, uint16_t const*, uint16_t const*, float, float const*, int const*, uint8_t const*, int, uint16_t*, uint16_t*, uint16_t*, cudaStream_t) {}
void launch_l2pf(yskn::Q35Pf const&, cudaStream_t) {}
void launch_lnord(yskn::GemvLaunch const&, cudaStream_t) {}
void launch_lnord_xw(yskn::GemvLaunch const&, cudaStream_t) {}
void launch_loop_cd_hidden(float*, float const*, float, int, int const*, int, cudaStream_t) {}
void launch_loop_cross_mixer(float*, float const*, yskn::LoopCrossMixer const&, int, float*, float*, int, cudaStream_t) {}
void launch_loop_lora_add_bf16(uint16_t const*, float const*, float, yskn::LoopLoraPair const&, float const*, float*, uint16_t*, int, int, int, cudaStream_t) {}
void launch_loop_lora_add_f32(uint16_t const*, float const*, float, yskn::LoopLoraPair const&, float const*, float*, float*, int, int, int, cudaStream_t) {}
void launch_loop_lora_write_f32(uint16_t const*, float const*, float, yskn::LoopLoraPair const&, float const*, float*, float*, int, cudaStream_t) {}
void launch_loop_think_commit(int const*, int, int*, cudaStream_t) {}
void launch_loop_think_mask(int const*, uint8_t const*, int, int, int, int, int*, int*, cudaStream_t) {}
void launch_loop_workspace_entry(float const*, float const*, yskn::LoopWorkspaceEntry const&, int, float*, float*, float*, float*, int, cudaStream_t) {}
void launch_nll(yskn::NllArgs const&, cudaStream_t) {}
void launch_pfa(yskn::GemvLaunch const&, int, int, cudaStream_t) {}
void launch_pfa_xw(yskn::GemvLaunch const&, int, cudaStream_t) {}
void launch_prompt_head_rows(yskn::PromptHeadRows const&, cudaStream_t) {}
void launch_prompt_logits(yskn::ArgmaxArgs const&, cudaStream_t) {}
void launch_q35_ab(yskn::Q35AbArgs const&, cudaStream_t) {}
void launch_q35_attn_post(yskn::Q35AttnPostArgs const&, cudaStream_t) {}
void launch_q35_attn_post_ms(yskn::Q35AttnPostArgs const&, yskn::Q35AttnPostMs const&, cudaStream_t) {}
void launch_q35_atx_rotg4_ms(yskn::Q35AtxKvxArgs const&, yskn::Q35RotG4Ms const&, cudaStream_t) {}
void launch_q35_capture_a8(float const*, int, int, int, int8_t const*, int8_t*, float*, int, cudaStream_t) {}
void launch_q35_combine(yskn::Q35CombineArgs const&, cudaStream_t) {}
void launch_q35_combine_ms(yskn::Q35CombineArgs const&, int const*, cudaStream_t) {}
void launch_q35_conv(yskn::Q35ConvArgs const&, cudaStream_t) {}
void launch_q35_conv_ms(yskn::Q35ConvArgs const&, yskn::Q35ConvMs const&, cudaStream_t) {}
void launch_q35_embed(yskn::Q35EmbArgs const&, int, cudaStream_t) {}
bool launch_q35_g6(yskn::GemvLaunch const&, yskn::Q35G6Workspace&, int, cudaStream_t, bool) { return false; }
void launch_q35_gdn_out(yskn::Q35GdnOutArgs const&, cudaStream_t) {}
void launch_q35_head_first_combine(yskn::Q35CombineArgs const&, cudaStream_t) {}
void launch_q35_iota(int*, int, cudaStream_t) {}
void launch_q35_mix(yskn::Q35MixArgs const&, cudaStream_t) {}
void launch_q35_mlp(yskn::Q35MlpArgs const&, cudaStream_t) {}
void launch_q35_ms_hist(yskn::Q35MsHistArgs const&, cudaStream_t) {}
void launch_q35_mtp_log(int const*, float const*, int const*, int*, float*, int*, cudaStream_t) {}
bool launch_q35_pf_fa2_rotg4(yskn::Q35PfFa2Args const&, cudaStream_t) { return false; }
void launch_q35_pick(int const*, int const*, int*, int*, cudaStream_t) {}
void launch_q35_pos_slices(int const*, int*, int, int, cudaStream_t) {}
bool launch_q35_prefill_atx_kvx(yskn::Q35AtxKvxArgs const&, cudaStream_t) { return false; }
void launch_q35_res_norm(yskn::Q35ResNormArgs const&, cudaStream_t) {}
void launch_q35_res_norm_row(yskn::Q35ResNormArgs const&, cudaStream_t) {}
void launch_q35_res_norm_xsm(yskn::Q35XsmResArgs const&, cudaStream_t) {}
void launch_q35_residual(yskn::Q35ResNormArgs const&, cudaStream_t) {}
void launch_q35_rope_table(float2*, int, cudaStream_t, int, bool) {}
void launch_q35_smp(yskn::Q35SmpArgs const&, cudaStream_t) {}
void launch_q35_smp_ms(yskn::Q35SmpArgs const&, int const*, yskn::Q35SmpParams const*, cudaStream_t) {}
void launch_q35_state(yskn::Q35StateArgs const&, cudaStream_t) {}
void launch_q35_state_ms(yskn::Q35StateArgs const&, yskn::Q35StateMs const&, cudaStream_t) {}
void launch_q35_state_nb(yskn::Q35StateArgs const&, cudaStream_t) {}
void launch_q35_visual_embed(uint16_t*, uint16_t const*, int const*, uint16_t const*, int const*, int const*, int, int, cudaStream_t) {}
void launch_q35_visual_rope(float2*, int, int const*, int, int, cudaStream_t, int, bool) {}
void launch_q35_xsm_xn(float const*, float const*, uint16_t const*, float, int, uint16_t*, cudaStream_t) {}
void launch_rotg4_ring_commit(uint16_t const*, uint16_t const*, uint16_t*, uint16_t*, int const*, int, int, int, int, cudaStream_t, int, int) {}
void launch_set_int(int*, int, cudaStream_t) {}
void launch_set_ints(yskn::SetInts const&, cudaStream_t) {}
void launch_topk8(yskn::TopkArgs const&, cudaStream_t) {}
void launch_topk8_stripe_merge(yskn::TopkStripeArgs const&, cudaStream_t) {}
void launch_tp2_add_bf16_to_f32(float const*, uint16_t const*, float*, int, cudaStream_t) {}
void launch_tp2_add_inplace_f32(float const*, float*, int, cudaStream_t) {}
void launch_tp2_add_inplace_i64(long long const*, long long*, int, cudaStream_t) {}
void launch_tp2_allreduce_p2p_pull(float const*, float const*, float*, int, cudaStream_t) {}
void launch_tp2_allreduce_p2p_pull_i64(long long const*, long long const*, long long*, int, cudaStream_t) {}
void launch_tp2_allreduce_same_gpu(float const*, float const*, float const*, float const*, float const*, float const*, float*, float*, int, int, cudaStream_t) {}
void launch_tp2_allreduce_same_gpu_i64_exact(float const*, float const*, float*, float*, int, int, cudaStream_t) {}
void launch_tp2_amax_local(float const*, float*, int, int, cudaStream_t) {}
void launch_tp2_amax_local_dual(float const*, float*, float*, int, int, cudaStream_t) {}
void launch_tp2_amax_merge(float const*, float const*, float*, int, cudaStream_t) {}
void launch_tp2_amax_same_gpu(float const*, float const*, float*, float*, int, int, cudaStream_t) {}
void launch_tp2_copy_zero_i64(float const*, long long*, int, int, cudaStream_t) {}
void launch_tp2_copy_zero_i64_dual(float const*, long long*, long long*, int, int, cudaStream_t) {}
void launch_tp2_f32_to_bf16(float const*, uint16_t*, int, cudaStream_t) {}
void launch_tp2_local_nll_stats(float const*, int const*, int, int, int, float*, float*, float*, cudaStream_t) {}
void launch_tp2_local_topk20(float const*, int, int, int, int, float*, int*, float*, int*, cudaStream_t) {}
void launch_tp2_merge_argmax(float const*, int const*, float const*, int const*, int*, int, int*, int*, int, cudaStream_t) {}
void launch_tp2_merge_nll(float const*, float const*, float const*, float const*, float const*, float const*, float*, int, cudaStream_t) {}
void launch_tp2_merge_sample(float const*, int const*, float const*, int const*, yskn::Q35SmpParams const*, int const*, uint8_t const*, int, int, int*, int*, int*, cudaStream_t, float*, int*) {}
void launch_tp2_merge_topk8(float const*, int const*, float const*, int const*, float*, int*, int*, int, int, cudaStream_t) {}
void launch_tp2_reduce_local_argmax(float const*, int const*, float*, int*, int, int, cudaStream_t) {}
void launch_wk_attn_post(yskn::Q35AttnPostArgs const&, uint8_t const*, cudaStream_t) {}
void launch_wk_conv(yskn::Q35ConvArgs const&, uint8_t const*, cudaStream_t) {}
void launch_wk_fill(int*, uint8_t const*, int const*, int, int, cudaStream_t) {}
void launch_wk_promote(yskn::WkCopy const*, int, int, int, int, int, cudaStream_t, int) {}
void launch_wk_state(yskn::Q35StateArgs const&, uint8_t const*, cudaStream_t) {}
void lnord_build(uint4 const*, int, int, int, uint4*, cudaStream_t) {}
size_t lnord_bytes(int N, int Kc, int K) { return std::max<size_t>(256, static_cast<size_t>(N) * Kc * K / 8); }
bool lnord_eligible(yskn::GemvLaunch const&) { return true; }
bool lnord_xw_eligible(yskn::GemvLaunch const&) { return false; }
bool pfa_eligible(yskn::GemvLaunch const&) { return false; }
void q35_g6_decode(yskn::TensorDev const&, uint4*, cudaStream_t) {}
void q35_g6_prepare(yskn::Q35G6Workspace&, int) {}
void q35_loop_load(yskn::Q35LoopState&, std::string const&, std::vector<bool> const&, int, int, int, size_t*) {}
void q35_set_pm(int, cudaStream_t) {}
bool q35_smp2_on() { return true; }
void select_gpu(int) {}

namespace core {
template <typename ActT>
void launch_steer_subblock(ActT*, int, int, const SteerLayerOp*, int, float*, size_t, cudaStream_t) {}
template void launch_steer_subblock<float>(float*, int, int, const SteerLayerOp*, int, float*, size_t, cudaStream_t);
void SteerHook::clear() noexcept { entries_.clear(); any_active_ = false; total_vram_bytes_ = 0; }
void SteerHook::add_spec(const std::string&, int, int, cudaStream_t, int) {}
uint64_t SteerHook::state_hash() const noexcept { return 0; }
}  // namespace core
}  // namespace yskn

int main() {
  yskn_mock_cuda::error_cb = yskn_last_error;
  yskn_mock_cuda::set_env("YSKN_Q35_XSUM", "1");
  const auto build_dir = std::filesystem::current_path();
  const auto fixture_dir = yskn_mock_cuda::make_temp_dir("engine35-fixtures");
  std::filesystem::current_path(fixture_dir);
  write_containers();
  test_open(false);
  test_open(true);
  test_graphs();
  for (const char* path : {"model.yskn", "wrong-shape.yskn", "draft.yskn"}) std::filesystem::remove(path);
  std::filesystem::current_path(build_dir);
  std::filesystem::remove(fixture_dir);
  std::puts("Engine35 failed open, graph capture, and two-device close passed");
}
