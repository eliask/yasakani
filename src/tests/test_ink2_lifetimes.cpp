// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
// Host ASan/LSan lifecycle, fault-injection, and ABI v2 test for Inkling-2 (NO libcudart).
#include "inkling2/ink2_api.h"
#include "inkling2/ink2_ext_api.h"
#include "inkling2/ink2_kargs.h"
#include "yskn_v2_abi.h"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using nlohmann::json;

void* g_last_ink2_h = nullptr;

void require(bool ok, const char* msg) {
  if (!ok) {
    std::fprintf(stderr, "test_ink2_lifetimes FAILED: %s (v2_err=%s, ink2_err=%s)\n",
                 msg, yskn_v2_last_error(), ink2_last_error(g_last_ink2_h));
    std::abort();
  }
}

struct MockInk2State {
  std::mutex mu;
  std::map<void*, size_t> allocs;
  std::map<void*, bool> graphs;
  size_t used = 0;
  int alloc_seq = 0;
  int fail_alloc_at = 0;
  int fail_graph_mode = 0;  // 0=ok, 1=begin fail, 2=end fail
  bool capturing = false;
  int graph_launches = 0;
  std::string err;
} g_be;

struct MockBackend final : Backend {
  const char* name() override { return "host"; }
  void* alloc(size_t bytes) override {
    std::lock_guard<std::mutex> lk(g_be.mu);
    if (++g_be.alloc_seq == g_be.fail_alloc_at) {
      g_be.err = "injected mock backend OOM";
      return nullptr;
    }
    const size_t n = std::max<size_t>((bytes + 255u) & ~size_t(255u), 256u);
    void* p = std::calloc(1, n);
    require(p != nullptr, "calloc failed in MockBackend");
    g_be.allocs[p] = n;
    g_be.used += n;
    return p;
  }
  void release(void* p) override {
    if (!p) return;
    std::lock_guard<std::mutex> lk(g_be.mu);
    const auto it = g_be.allocs.find(p);
    require(it != g_be.allocs.end(), "MockBackend::release unknown or double-freed pointer");
    g_be.used -= it->second;
    g_be.allocs.erase(it);
    std::free(p);
  }
  void upload(void* dst, const void* src, size_t bytes) override {
    if (dst && src && bytes) std::memcpy(dst, src, bytes);
  }
  void download(void* dst, const void* src, size_t bytes) override {
    if (dst && src && bytes) std::memcpy(dst, src, bytes);
  }
  void zero(void* dst, size_t bytes) override {
    if (dst && bytes) std::memset(dst, 0, bytes);
  }
  void sync() override {}
  void run(int, const void*, int, int) override {}
  size_t bytes_allocated() override {
    std::lock_guard<std::mutex> lk(g_be.mu);
    return g_be.used;
  }
  bool device_memory(long long*, long long*) override { return false; }
  const char* error() override {
    std::lock_guard<std::mutex> lk(g_be.mu);
    return g_be.err.empty() ? nullptr : g_be.err.c_str();
  }
  bool graph_supported() override { return true; }
  void graph_begin() override {
    std::lock_guard<std::mutex> lk(g_be.mu);
    require(!g_be.capturing, "previous capture left active");
    if (g_be.fail_graph_mode == 1) {
      g_be.fail_graph_mode = 0;
      g_be.err = "injected graph_begin failure";
      return;
    }
    g_be.capturing = true;
  }
  void* graph_end() override {
    std::lock_guard<std::mutex> lk(g_be.mu);
    if (!g_be.capturing && !g_be.err.empty()) {
      return nullptr;  // mirror CudaBackend when graph_begin failed cleanly
    }
    require(g_be.capturing, "graph_end without active capture");
    g_be.capturing = false;
    if (g_be.fail_graph_mode == 2) {
      g_be.fail_graph_mode = 0;
      g_be.err = "injected graph_end failure";
      return nullptr;
    }
    void* g = std::malloc(1);
    require(g != nullptr, "graph token alloc failed");
    g_be.graphs[g] = true;
    return g;
  }
  void graph_launch(void* g) override {
    std::lock_guard<std::mutex> lk(g_be.mu);
    require(g_be.graphs.count(g) == 1, "launched unknown or freed graph");
    ++g_be.graph_launches;
  }
  void graph_free(void* g) override {
    if (!g) return;
    std::lock_guard<std::mutex> lk(g_be.mu);
    require(g_be.graphs.erase(g) == 1, "freed unknown or double-freed graph");
    std::free(g);
  }
};

void reset_be(int fail_alloc = 0) {
  std::lock_guard<std::mutex> lk(g_be.mu);
  require(g_be.allocs.empty(), "MockBackend leaked allocations");
  require(g_be.graphs.empty(), "MockBackend leaked graphs");
  require(g_be.used == 0, "MockBackend bytes_allocated accounting mismatch");
  require(!g_be.capturing, "MockBackend left capture active");
  g_be.alloc_seq = 0;
  g_be.fail_alloc_at = fail_alloc;
  g_be.fail_graph_mode = 0;
  g_be.graph_launches = 0;
  g_be.err.clear();
}

Ink2Config tiny_cfg() {
  Ink2Config c{};
  c.vocab = 32;
  c.embed_rows = 32;
  c.hidden = 32;
  c.layers = 2;
  c.nh_full = 1;
  c.nkv_full = 1;
  c.hd_full = 128;
  c.nh_sw = 1;
  c.nkv_sw = 1;
  c.hd_sw = 128;
  c.window = 16;
  c.d_rel = 16;
  c.rel_extent = 16;
  c.conv_k = 2;
  c.expert_inner = 32;
  c.experts = 2;
  c.top_k = 2;
  c.bar_block = 1;
  c.loop_start = 1;
  c.loop_end = 2;
  c.loop_passes = 1;
  c.gate_rank = 8;
  c.n_floor = 16;
  c.max_positions = 64;
  c.eps = 1e-6f;
  c.qk_thr = 22.0f;
  c.rel_thr = 8.0f;
  c.alpha = 0.1f;
  c.route_scale = 1.0f;
  c.gate_cap = 4.0f;
  c.up_cap = 25.0f;
  c.logit_cap = 30.0f;
  c.sliding[0] = 1;
  c.sliding[1] = 0;
  return c;
}

void write_st_and_config(const std::filesystem::path& dir, const Ink2Config& c) {
  std::filesystem::create_directories(dir);
  json cfg = {
      {"model_type", "inkling2"},
      {"text_config", {
          {"unpadded_vocab_size", c.vocab},
          {"vocab_size", c.embed_rows},
          {"hidden_size", c.hidden},
          {"num_hidden_layers", c.layers},
          {"num_attention_heads", c.nh_full},
          {"num_key_value_heads", c.nkv_full},
          {"head_dim", c.hd_full},
          {"swa_num_attention_heads", c.nh_sw},
          {"swa_num_key_value_heads", c.nkv_sw},
          {"swa_head_dim", c.hd_sw},
          {"sliding_window_size", c.window},
          {"d_rel", c.d_rel},
          {"rel_extent", c.rel_extent},
          {"conv_kernel_size", c.conv_k},
          {"moe_intermediate_size", c.expert_inner},
          {"n_routed_experts", c.experts},
          {"num_experts_per_tok", c.top_k},
          {"n_layers_per_attn_res_block", c.bar_block},
          {"loop_layer_index_start", c.loop_start},
          {"loop_layer_index_end", c.loop_end},
          {"loop_num_passes", c.loop_passes},
          {"loop_gate_rank", c.gate_rank},
          {"log_scaling_n_floor", c.n_floor},
          {"max_positions", c.max_positions},
          {"layer_types", json::array({"hybrid_sliding", "hybrid"})},
      }},
  };
  {
    std::ofstream f(dir / "config.json");
    f << cfg.dump(2);
    require(f.good(), "could not write config.json");
  }

  // Minimal valid safetensors manifest containing tensors matching ink2_finalize.
  struct TensorSpec { std::string name; std::string dtype; std::vector<int64_t> shape; size_t bytes; };
  std::vector<TensorSpec> specs;
  auto add = [&](const std::string& name, const std::string& dt, std::vector<int64_t> sh) {
    size_t elem = (dt == "F32") ? 4 : ((dt == "BF16") ? 2 : 1);
    size_t n = 1;
    for (int64_t d : sh) n *= static_cast<size_t>(d);
    specs.push_back({name, dt, std::move(sh), n * elem});
  };
  const int H = c.hidden, E = c.experts, I = c.expert_inner, K = c.conv_k;
  add("embed", "BF16", {c.embed_rows, H});
  add("embed_norm", "BF16", {H});
  add("norm", "BF16", {H});
  add("unembed", "BF16", {c.vocab, H});
  add("output_query", "F32", {H});
  for (int l = 0; l < c.layers; ++l) {
    const std::string p = "L" + std::to_string(l) + ".";
    const bool sw = c.sliding[l] != 0;
    const int nh = sw ? c.nh_sw : c.nh_full;
    const int nkv = sw ? c.nkv_sw : c.nkv_full;
    const int hd = sw ? c.hd_sw : c.hd_full;
    const int nq = sw ? 1 : 3;
    const int A = nh * hd;
    const int C = nkv * hd;
    const int rel_extent = sw ? c.window : c.rel_extent;
    if (l > 0) add(p + "attn_query", "F32", {nq * H});
    add(p + "mlp_query", "F32", {H});
    if (sw) {
      add(p + "attn_norm", "BF16", {H});
      add(p + "k_conv", "BF16", {C * K});
      add(p + "v_conv", "BF16", {C * K});
    } else {
      add(p + "q_norm", "BF16", {H});
      add(p + "k_norm", "BF16", {H});
      add(p + "v_norm", "BF16", {H});
      add(p + "k_static", "BF16", {K * C});
      add(p + "v_static", "BF16", {K * C});
      add(p + "k_wproj", "BF16", {nkv * K, H});
      add(p + "v_wproj", "BF16", {nkv * K, H});
    }
    add(p + "mlp_norm", "BF16", {H});
    add(p + "wq", "BF16", {A, H});
    add(p + "wk", "BF16", {C, H});
    add(p + "wv", "BF16", {C, H});
    add(p + "wr", "BF16", {nh * c.d_rel, H});
    add(p + "wo", "BF16", {H, A});
    add(p + "w_gate", "BF16", {A, H});
    add(p + "w_sink", "BF16", {nh, H});
    add(p + "q_scale", "BF16", {A});
    add(p + "rel_scale", "BF16", {nh * c.d_rel});
    add(p + "rel_proj", "BF16", {c.d_rel * rel_extent});
    add(p + "attn_sconv", "BF16", {H * K});
    add(p + "mlp_sconv", "BF16", {H * K});
    add(p + "router_w", "BF16", {E, H});
    add(p + "router_bias", "F32", {E});
    add(p + "w13", "F8_E4M3", {E, 2 * I, H});
    add(p + "w13_scale", "U8", {E, 2 * I, H / 32});
    add(p + "w2", "F8_E4M3", {E, H, I});
    add(p + "w2_scale", "U8", {E, H, I / 32});
  }
  json header;
  size_t off = 0;
  for (const auto& s : specs) {
    header[s.name] = {{"dtype", s.dtype}, {"shape", s.shape}, {"data_offsets", {off, off + s.bytes}}};
    off += s.bytes;
  }
  const std::string hs = header.dump();
  const uint64_t hlen = hs.size();
  std::vector<uint8_t> zeros(off, 0);
  std::ofstream out(dir / "model.safetensors", std::ios::binary);
  out.write(reinterpret_cast<const char*>(&hlen), 8);
  out.write(hs.data(), static_cast<std::streamsize>(hs.size()));
  if (!zeros.empty()) out.write(reinterpret_cast<const char*>(zeros.data()), static_cast<std::streamsize>(zeros.size()));
  require(out.good(), "could not write model.safetensors");
}

void test_finalize_fault_injection(const std::filesystem::path& dir, const Ink2Config& cfg) {
  const std::string st_path = (dir / "model.safetensors").string();

  reset_be();
  void* h = ink2_create(&cfg, "host");
  g_last_ink2_h = h;
  require(h != nullptr, "ink2_create failed");
  require(ink2_load_file(h, st_path.c_str(), nullptr, nullptr, 0) >= 0, "ink2_load_file failed");
  require(ink2_finalize(h) == 0, "ink2_finalize failed");
  const int total_allocs = g_be.alloc_seq;
  require(ink2_memory_used(h) > 0, "memory_used should be positive after finalize");

  // Exercise graph capture begin/end failure injection and clean retry/destroy.
  require(ink2_set_option(h, "graph", 1) == 0, "ink2_set_option(graph=1) failed");
  std::vector<float> logits(static_cast<size_t>(cfg.vocab), 0.0f);
  for (int mode : {1, 2}) {
    {
      std::lock_guard<std::mutex> lk(g_be.mu);
      g_be.fail_graph_mode = mode;
      g_be.err.clear();
    }
    require(ink2_step(h, 1, logits.data()) != 0, "expected ink2_step to fail on injected graph fault");
    {
      std::lock_guard<std::mutex> lk(g_be.mu);
      require(g_be.graphs.empty() && !g_be.capturing, "failed graph capture leaked graph or stayed active");
      g_be.err.clear();
    }
  }
  require(ink2_reset(h) == 0, "ink2_reset failed after graph faults");
  require(ink2_step(h, 1, logits.data()) == 0, "ink2_step retry with graph=1 failed");
  {
    std::lock_guard<std::mutex> lk(g_be.mu);
    require(g_be.graphs.size() == 1 && g_be.graph_launches == 1, "expected 1 captured graph and 1 launch on retry");
  }

  g_last_ink2_h = nullptr;
  ink2_destroy(h);
  reset_be();

  for (int i = 1; i <= total_allocs; ++i) {
    reset_be(i);
    h = ink2_create(&cfg, "host");
    g_last_ink2_h = h;
    require(h != nullptr, "ink2_create failed in fault sweep");
    const int lr = ink2_load_file(h, st_path.c_str(), nullptr, nullptr, 0);
    if (lr >= 0) (void)ink2_finalize(h);
    g_last_ink2_h = nullptr;
    ink2_destroy(h);
    reset_be();
  }
  std::printf("Inkling-2: %d fault-injected load/finalize teardowns + graph capture faults passed with 0 leaked bytes\n", total_allocs);
}

void test_v2_abi_no_cuda(const std::filesystem::path& dir) {
  reset_be();
  require(yskn_v2_abi_version() == YSKN_V2_ABI_VERSION, "v2 abi version mismatch");
  const char* bi = yskn_v2_build_info();
  require(std::strstr(bi, "abi=20000") != nullptr && std::strstr(bi, "no_cuda=1") != nullptr,
          "expected no_cuda=1 in build_info");
  require(yskn_v2_open("missing_ink2_dir", nullptr) == nullptr, "missing dir should fail v2 open");

  yskn_v2_open_params params{};
  params.struct_size = sizeof(params);
  params.max_ctx = 64;
  params.backend = "host";

  yskn_v2_engine* h = yskn_v2_open(dir.string().c_str(), &params);
  require(h != nullptr, "yskn_v2_open(inkling2 dir) failed");
  yskn_v2_info info{};
  info.struct_size = sizeof(info);
  require(yskn_v2_get_info(h, &info) == YSKN_V2_OK, "yskn_v2_get_info failed");
  require(std::strcmp(info.arch, "inkling2") == 0, "arch != inkling2");
  require(info.vocab_size == 32 && info.hidden_size == 32, "unexpected Ink2 v2 geometry");
  const uint64_t caps = yskn_v2_caps(h);
  require((caps & YSKN_CAP_HOST_EMU) != 0, "missing YSKN_CAP_HOST_EMU");
  require((caps & YSKN_CAP_VERIFY_COMMIT) != 0, "missing YSKN_CAP_VERIFY_COMMIT");

  // Prefill, step, verify/commit, truncate, logits, suppress, state_hash, cancel
  int32_t prompt[3] = {1, 2, 3};
  int32_t first = -1;
  require(yskn_v2_prefill(h, prompt, 3, &first) == YSKN_V2_OK, "v2 prefill failed");
  require(yskn_v2_position(h) == 3, "position != 3 after prefill");

  int32_t next = -1;
  std::vector<float> logits(32, 0.0f);
  require(yskn_v2_step(h, 4, &next, logits.data()) == YSKN_V2_OK, "v2 step failed");
  require(yskn_v2_position(h) == 4, "position != 4 after step");

  int32_t v_ids[3] = {5, 6, 7};
  int32_t v_am[3] = {};
  int32_t v_top_i[3 * 8] = {};
  float v_top_v[3 * 8] = {};
  float v_nll[3] = {};
  require(yskn_v2_verify(h, v_ids, v_ids, 3, 1, v_am, v_top_i, v_top_v, v_nll) == YSKN_V2_OK, "v2 verify failed");
  require(yskn_v2_logits(h, 0, 1, logits.data()) == YSKN_V2_OK, "v2 logits failed");
  require(yskn_v2_commit(h, 1) == YSKN_V2_OK, "v2 commit failed");
  require(yskn_v2_position(h) == 6, "position != 6 after commit(1)");

  require(yskn_v2_truncate(h, 4) == YSKN_V2_OK && yskn_v2_position(h) == 4, "v2 truncate failed");
  const int32_t sup[2] = {0, 1};
  require(yskn_v2_set_suppress(h, sup, 2) == YSKN_V2_OK, "v2 set_suppress failed");
  uint64_t sh[4] = {};
  int32_t n_sh = 0;
  require(yskn_v2_state_hash(h, sh, 4, &n_sh) == YSKN_V2_OK && n_sh >= 2, "v2 state_hash failed");
  require(yskn_v2_cancel(h) == YSKN_V2_OK, "v2 cancel failed");
  require(yskn_v2_reset(h) == YSKN_V2_OK && yskn_v2_position(h) == 0, "v2 reset failed");

  yskn_v2_close(h);
  reset_be();
  std::puts("Inkling-2: v2 NO_CUDA ABI full lifecycle passed");
}

}  // namespace

Backend* ink2_make_host_backend() { return new MockBackend(); }

int main() {
  const auto build_dir = std::filesystem::current_path();
  const auto fixture_dir = build_dir / "ink2-fixtures-asan";
  std::error_code ec;
  std::filesystem::remove_all(fixture_dir, ec);
  const Ink2Config cfg = tiny_cfg();
  write_st_and_config(fixture_dir, cfg);

  test_finalize_fault_injection(fixture_dir, cfg);
  test_v2_abi_no_cuda(fixture_dir);

  std::filesystem::remove_all(fixture_dir, ec);
  std::puts("Inkling-2 failed finalize, graph capture, and v2 ABI passed");
}
