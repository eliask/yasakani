// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Unified v2 control-plane adapter for the Inkling-2 engine (ink2_* C API).
// Auto-registers "inkling2" with yskn::register_v2_engine_factory so both
// yskn_inkling2 (CUDA/HIP) and yskn_inkling2_host (YSKN_V2_NO_CUDA) export
// all 40 yskn_v2_* symbols alongside the existing ink2_* API.

#include "core/iengine.hpp"
#include "core/utf8_path.hpp"
#include "ink2_api.h"
#include "ink2_drafter_api.h"
#include "ink2_ext_api.h"
#include "ink2_vision_api.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;

std::string to_lower_ascii(std::string s) {
  for (char& ch : s) {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  return s;
}

bool ends_with_ci(const std::string& s, const char* suffix) {
  const size_t sl = std::strlen(suffix);
  if (s.size() < sl) return false;
  return to_lower_ascii(s.substr(s.size() - sl)) == suffix;
}

uint64_t fnv1a_bytes(uint64_t h, const void* data, size_t nbytes) noexcept {
  const auto* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < nbytes; ++i) {
    h ^= static_cast<uint64_t>(p[i]);
    h *= 1099511628211ULL;
  }
  return h;
}

int32_t argmax_f32(const float* v, int n) noexcept {
  if (!v || n <= 0) return 0;
  int32_t best = 0;
  float best_val = v[0];
  for (int i = 1; i < n; ++i) {
    if (v[i] > best_val) {
      best_val = v[i];
      best = static_cast<int32_t>(i);
    }
  }
  return best;
}

float compute_row_nll(const float* logits, int V, int32_t target) noexcept {
  if (!logits || V <= 0 || target < 0 || target >= V) {
    return std::numeric_limits<float>::quiet_NaN();
  }
  float max_v = -std::numeric_limits<float>::infinity();
  for (int i = 0; i < V; ++i) {
    const float v = logits[i];
    if (std::isfinite(v) && v > max_v) max_v = v;
  }
  if (!std::isfinite(max_v)) return std::numeric_limits<float>::quiet_NaN();
  double sum = 0.0;
  for (int i = 0; i < V; ++i) {
    const float v = logits[i];
    if (std::isfinite(v)) sum += std::exp(static_cast<double>(v - max_v));
  }
  if (!(sum > 0.0) || !std::isfinite(sum)) return std::numeric_limits<float>::quiet_NaN();
  const double lse = static_cast<double>(max_v) + std::log(sum);
  return static_cast<float>(lse - static_cast<double>(logits[target]));
}

void compute_row_topk8(const float* logits, int V, int32_t* out_ids, float* out_vals) noexcept {
  constexpr int K = 8;
  int32_t ids[K];
  float vals[K];
  for (int k = 0; k < K; ++k) {
    ids[k] = -1;
    vals[k] = -std::numeric_limits<float>::infinity();
  }
  for (int i = 0; i < V; ++i) {
    const float v = logits[i];
    if (!std::isfinite(v)) continue;
    if (v <= vals[K - 1]) continue;
    int pos = K - 1;
    while (pos > 0 && v > vals[pos - 1]) {
      vals[pos] = vals[pos - 1];
      ids[pos] = ids[pos - 1];
      --pos;
    }
    vals[pos] = v;
    ids[pos] = static_cast<int32_t>(i);
  }
  if (out_ids) std::memcpy(out_ids, ids, sizeof(ids));
  if (out_vals) std::memcpy(out_vals, vals, sizeof(vals));
}

bool is_inkling2_config_json(const nlohmann::json& j) {
  if (!j.is_object()) return false;
  const std::string arch = to_lower_ascii(j.value("arch", j.value("model_type", "")));
  if (arch.find("inkling") != std::string::npos || arch == "ink2") return true;
  if (j.contains("architectures") && j.at("architectures").is_array()) {
    for (const auto& a : j.at("architectures")) {
      if (a.is_string() && to_lower_ascii(a.get<std::string>()).find("inkling") != std::string::npos) {
        return true;
      }
    }
  }
  if (j.contains("text_config") && j.at("text_config").is_object()) {
    const auto& tc = j.at("text_config");
    const std::string ttype = to_lower_ascii(tc.value("model_type", ""));
    if (ttype.find("inkling") != std::string::npos) return true;
    if (tc.contains("loop_config") && tc.contains("n_layers_per_attn_res_block")) return true;
    if (tc.contains("swa_num_attention_heads") && tc.contains("rel_extent")) return true;
  }
  return false;
}

Ink2Config parse_ink2_config(const nlohmann::json& root, int32_t max_ctx_override) {
  const nlohmann::json& t = (root.contains("text_config") && root.at("text_config").is_object())
                                ? root.at("text_config")
                                : root;
  Ink2Config c{};
  c.vocab = t.value("unpadded_vocab_size", t.value("vocab", 200058));
  c.embed_rows = t.value("embed_rows", t.value("vocab_size", 201024));
  if (c.embed_rows < c.vocab) c.embed_rows = c.vocab;
  c.hidden = t.value("hidden_size", t.value("hidden", 2304));
  c.layers = t.value("num_hidden_layers", t.value("layers", 24));
  c.nh_full = t.value("num_attention_heads", t.value("nh_full", 24));
  c.nkv_full = t.value("num_key_value_heads", t.value("nkv_full", 8));
  c.hd_full = t.value("head_dim", t.value("hd_full", 128));
  c.nh_sw = t.value("swa_num_attention_heads", t.value("nh_sw", c.nh_full));
  c.nkv_sw = t.value("swa_num_key_value_heads", t.value("nkv_sw", c.nkv_full));
  c.hd_sw = t.value("swa_head_dim", t.value("hd_sw", c.hd_full));
  c.window = t.value("sliding_window_size", t.value("sliding_window", t.value("window", 1024)));
  c.d_rel = t.value("d_rel", 16);
  c.rel_extent = t.value("rel_extent", 1024);
  c.conv_k = t.value("conv_kernel_size", t.value("sconv_kernel_size", t.value("conv_k", 4)));
  c.expert_inner = t.value("moe_intermediate_size", t.value("intermediate_size", t.value("expert_inner", 1152)));
  c.experts = t.value("n_routed_experts", t.value("num_local_experts", t.value("experts", 128)));
  c.top_k = t.value("num_experts_per_tok", t.value("top_k", 8));
  c.bar_block = t.value("n_layers_per_attn_res_block", t.value("bar_block", 6));
  const nlohmann::json* loop = (t.contains("loop_config") && t.at("loop_config").is_object())
                                   ? &t.at("loop_config")
                                   : nullptr;
  c.loop_start = loop ? loop->value("core_start", t.value("loop_layer_index_start", 6))
                      : t.value("loop_layer_index_start", t.value("loop_start", 6));
  c.loop_end = loop ? loop->value("core_end", t.value("loop_layer_index_end", 18))
                    : t.value("loop_layer_index_end", t.value("loop_end", 18));
  c.loop_passes = loop ? loop->value("num_passes", t.value("loop_num_passes", 3))
                       : t.value("loop_num_passes", t.value("loop_passes", 3));
  c.gate_rank = loop ? loop->value("gate_rank", t.value("loop_gate_rank", 64))
                     : t.value("loop_gate_rank", t.value("gate_rank", 64));
  c.n_floor = t.value("log_scaling_n_floor", t.value("n_floor", 8192));
  c.max_positions = (max_ctx_override > 0) ? static_cast<int>(max_ctx_override)
                                           : t.value("max_positions", t.value("max_position_embeddings", 4096));
  c.eps = t.value("rms_norm_eps", t.value("eps", 1e-6f));
  c.qk_thr = t.value("qk_l2_clip_threshold", t.value("qk_thr", 22.627416997969522f));
  c.rel_thr = t.value("rel_l2_clip_threshold", t.value("rel_thr", 8.0f));
  c.alpha = t.value("log_scaling_alpha", t.value("alpha", 0.1f));
  c.route_scale = t.value("route_scale", t.value("routed_scaling_factor", 8.0f));
  c.gate_cap = t.value("mlp_gate_softcap", t.value("gate_cap", 4.0f));
  c.up_cap = t.value("mlp_up_softcap", t.value("up_cap", 25.0f));
  c.logit_cap = t.value("final_logit_softcapping", t.value("logit_cap", 30.0f));

  if (t.contains("sliding") && t.at("sliding").is_array()) {
    const auto& sl = t.at("sliding");
    const size_t n = std::min<size_t>(sl.size(), 64u);
    for (size_t i = 0; i < n; ++i) {
      c.sliding[i] = sl.at(i).is_boolean() ? (sl.at(i).get<bool>() ? 1 : 0) : sl.at(i).get<int>();
    }
  } else if (t.contains("layer_types") && t.at("layer_types").is_array()) {
    const auto& lt = t.at("layer_types");
    const size_t n = std::min<size_t>(lt.size(), 64u);
    for (size_t i = 0; i < n; ++i) {
      c.sliding[i] = (lt.at(i).is_string() && lt.at(i).get<std::string>() == "hybrid_sliding") ? 1 : 0;
    }
  } else {
    const int n = std::min(c.layers, 64);
    for (int i = 0; i < n; ++i) {
      c.sliding[i] = ((i + 1) % 6 == 0) ? 0 : 1;
    }
  }
  return c;
}

struct Ink2Resolved {
  bool matched = false;
  fs::path config_path;
  nlohmann::json config_json;
  std::vector<std::string> weight_files;
  std::string draft_path;
};

Ink2Resolved resolve_ink2_paths(const yskn::V2OpenRequest& req) {
  Ink2Resolved out{};
  if (!req.model_path || !req.model_path[0]) return out;
  const fs::path root = yskn::core::path_from_utf8(req.model_path);
  std::error_code ec;
  if (!fs::exists(root, ec) || ec) return out;

  fs::path dir;
  if (fs::is_directory(root, ec) && !ec) {
    dir = root;
  } else if (fs::is_regular_file(root, ec) && !ec) {
    Ink2FileProbe probe{};
    char err[256] = {};
    const std::string u8 = yskn::core::path_to_utf8(root);
    if (ink2_probe_file(u8.c_str(), &probe, err, static_cast<int>(sizeof(err))) != 0) {
      return out;
    }
    if (probe.format != INK2_FILE_YSKN_V2 && probe.format != INK2_FILE_SAFETENSORS) {
      return out;
    }
    dir = root.parent_path();
    out.weight_files.push_back(u8);
  } else {
    return out;
  }

  const fs::path cfg_p = dir / "config.json";
  const fs::path yas_p = dir / "yasakani.json";
  if (fs::is_regular_file(cfg_p, ec) && !ec) {
    try {
      std::ifstream f(cfg_p);
      if (f.good()) {
        nlohmann::json j = nlohmann::json::parse(f);
        if (is_inkling2_config_json(j)) {
          out.matched = true;
          out.config_path = cfg_p;
          out.config_json = std::move(j);
        }
      }
    } catch (...) {
      return out;
    }
  }
  if (!out.matched && fs::is_regular_file(yas_p, ec) && !ec) {
    try {
      std::ifstream f(yas_p);
      if (f.good()) {
        nlohmann::json j = nlohmann::json::parse(f);
        if (is_inkling2_config_json(j)) {
          out.matched = true;
          out.config_path = yas_p;
          out.config_json = std::move(j);
        }
      }
    } catch (...) {
      return out;
    }
  }
  if (!out.matched) return out;

  if (out.weight_files.empty()) {
    std::vector<std::string> yskn_files, st_files;
    for (const auto& ent : fs::directory_iterator(dir, ec)) {
      if (ec) break;
      std::error_code fec;
      if (!ent.is_regular_file(fec) || fec) continue;
      const std::string fn = yskn::core::path_to_utf8(ent.path().filename());
      const std::string low = to_lower_ascii(fn);
      if (low.find("mtp") != std::string::npos || low.find("draft") != std::string::npos ||
          low.find("vision") != std::string::npos) {
        continue;
      }
      if (ends_with_ci(fn, ".yskn")) yskn_files.push_back(yskn::core::path_to_utf8(ent.path()));
      else if (ends_with_ci(fn, ".safetensors")) st_files.push_back(yskn::core::path_to_utf8(ent.path()));
    }
    std::sort(yskn_files.begin(), yskn_files.end());
    std::sort(st_files.begin(), st_files.end());
    out.weight_files = !yskn_files.empty() ? std::move(yskn_files) : std::move(st_files);
  }
  if (req.draft_path && req.draft_path[0]) {
    out.draft_path = req.draft_path;
  }
  return out;
}

struct Ink2Deleter {
  void operator()(void* p) const noexcept {
    if (p) ink2_destroy(p);
  }
};

class Ink2V2Adapter final : public yskn::IEngine,
                            public yskn::ISpeculativeEngine,
                            public yskn::IVisionEngine,
                            public yskn::ISteerableEngine {
 public:
  Ink2V2Adapter(std::unique_ptr<void, Ink2Deleter> handle,
                const Ink2Config& cfg,
                int dev_id,
                bool is_host)
      : h_(std::move(handle)), cfg_(cfg), dev_id_(dev_id), is_host_(is_host) {}

  yskn::EngineInfo info() const noexcept override {
    yskn::EngineInfo out{};
    out.arch = "inkling2";
    out.kv_format = (ink2_capabilities() & INK2_CAP_KV) ? "rotg4" : "fp32";
    out.vocab_size = static_cast<int32_t>(cfg_.vocab);
    out.hidden_size = static_cast<int32_t>(cfg_.hidden);
    out.num_layers = static_cast<int32_t>(cfg_.layers);
    out.max_ctx = static_cast<int32_t>(cfg_.max_positions);
    out.tp_size = 1;
    out.caps = capabilities();
    return out;
  }

  uint64_t capabilities() const noexcept override {
    const int ic = ink2_capabilities();
    uint64_t c = YSKN_CAP_VERIFY_COMMIT |
                 YSKN_CAP_TRUNCATE |
                 YSKN_CAP_EXACT_SUM |
                 YSKN_CAP_LOOP_WEIGHTS;
    if (ic & INK2_CAP_KV) c |= YSKN_CAP_ROTG4_KV;
    if (ic & INK2_CAP_SUPPRESS) c |= YSKN_CAP_SUPPRESS;
    if (ic & INK2_CAP_STEER) c |= YSKN_CAP_STEER;
    if (ic & INK2_CAP_CANCEL) c |= YSKN_CAP_MID_PREFILL_CANCEL;
    if (ic & INK2_CAP_PREFIX_CACHE) c |= YSKN_CAP_PREFIX_CACHE;
    if (ic & INK2_CAP_PACKED_DENSE) c |= YSKN_CAP_PACKED_DENSE;
    if (ic & INK2_CAP_TREE) c |= YSKN_CAP_SPEC_TREE;
    if (ic & INK2_CAP_VISION) c |= YSKN_CAP_VISION;
    if ((ic & INK2_CAP_DRAFTER) && ink2_draft_loaded(h_.get()) != 0) c |= YSKN_CAP_SPEC_MTP;
    if ((ic & INK2_CAP_DFLASH2) && ink2_dflash_active(h_.get()) != 0) c |= YSKN_CAP_SPEC_DFLASH2;
    if (is_host_) c |= YSKN_CAP_HOST_EMU;
#if defined(YSKN_HIP) || defined(__HIP_PLATFORM_AMD__)
    c |= YSKN_CAP_HIP_BACKEND;
#endif
    return c & YSKN_CAP_KNOWN_MASK;
  }

  int device_id() const noexcept override { return dev_id_; }
  int32_t position() const noexcept override { return static_cast<int32_t>(ink2_position(h_.get())); }
  void request_cancel() noexcept override { (void)ink2_cancel(h_.get()); }
  void clear_cancel() noexcept override { (void)ink2_cancel_clear(h_.get()); }

  void reset() override {
    pending_M_ = 0;
    pending_pos0_ = 0;
    cached_rows_ = 0;
    if (ink2_reset(h_.get()) != 0) throw_last("reset");
  }

  int32_t prefill(const int32_t* ids, int32_t n) override {
    if (!ids || n < 1) {
      throw std::invalid_argument("prefill: ids must be non-null and n >= 1");
    }
    pending_M_ = 0;
    cached_rows_ = 0;
    (void)ink2_cancel_clear(h_.get());
    if (n > 1) {
      if (ink2_feed_many(h_.get(), ids, n - 1) != 0) throw_last("prefill(feed_many)");
    }
    logits_cache_.resize(static_cast<size_t>(cfg_.vocab));
    if (ink2_step(h_.get(), ids[n - 1], logits_cache_.data()) != 0) throw_last("prefill(step)");
    cached_rows_ = 1;
    return argmax_f32(logits_cache_.data(), cfg_.vocab);
  }

  int32_t step(int32_t token_id, float* out_logits_opt) override {
    pending_M_ = 0;
    cached_rows_ = 0;
    logits_cache_.resize(static_cast<size_t>(cfg_.vocab));
    float* dst = out_logits_opt ? out_logits_opt : logits_cache_.data();
    if (ink2_step(h_.get(), token_id, dst) != 0) throw_last("step");
    if (!out_logits_opt) cached_rows_ = 1;
    return argmax_f32(dst, cfg_.vocab);
  }

  void verify(const int32_t* ids, const int32_t* targets_opt, int32_t M,
              bool use_graph, yskn::VerifyResult& out) override {
    if (!ids || M < 1) {
      throw std::invalid_argument("verify: ids must be non-null and M >= 1");
    }
    const int pos0 = ink2_position(h_.get());
    const int want_graph = use_graph ? 1 : 0;
    if (last_graph_ != want_graph) {
      if (ink2_set_option(h_.get(), "graph", want_graph) == 0) last_graph_ = want_graph;
    }
    const bool need_logits = (out.nll != nullptr) || (out.top_ids != nullptr) || (out.top_vals != nullptr);
    float* logits_ptr = nullptr;
    if (need_logits) {
      logits_cache_.resize(static_cast<size_t>(M) * static_cast<size_t>(cfg_.vocab));
      logits_ptr = logits_cache_.data();
    } else {
      cached_rows_ = 0;
    }
    if (ink2_step_many(h_.get(), ids, M, logits_ptr, out.argmax, nullptr) != 0) {
      throw_last("verify(step_many)");
    }
    pending_pos0_ = pos0;
    pending_M_ = M;
    if (need_logits) {
      cached_rows_ = M;
      for (int32_t k = 0; k < M; ++k) {
        const float* row = logits_cache_.data() + static_cast<size_t>(k) * static_cast<size_t>(cfg_.vocab);
        if (out.top_ids || out.top_vals) {
          compute_row_topk8(
              row, cfg_.vocab,
              out.top_ids ? (out.top_ids + static_cast<size_t>(k) * 8) : nullptr,
              out.top_vals ? (out.top_vals + static_cast<size_t>(k) * 8) : nullptr);
        }
        if (out.nll) {
          out.nll[k] = targets_opt ? compute_row_nll(row, cfg_.vocab, targets_opt[k])
                                   : std::numeric_limits<float>::quiet_NaN();
        }
      }
    }
  }

  void commit(int32_t n_accept) override {
    if (pending_M_ <= 0 || n_accept < 0 || n_accept >= pending_M_) {
      throw std::invalid_argument("commit: n_accept out of range of last verify pass");
    }
    const int keep_pos = pending_pos0_ + static_cast<int>(n_accept) + 1;
    const int cur_pos = ink2_position(h_.get());
    pending_M_ = 0;
    if (keep_pos < cur_pos) {
      if (ink2_truncate(h_.get(), keep_pos) != 0) throw_last("commit(truncate)");
    }
    cached_rows_ = 0;
  }

  void truncate(int32_t new_pos) override {
    pending_M_ = 0;
    cached_rows_ = 0;
    if (ink2_truncate(h_.get(), new_pos) != 0) throw_last("truncate");
  }

  void copy_logits(int32_t row0, int32_t n_rows, float* out) override {
    if (!out || row0 < 0 || n_rows < 1) {
      throw std::invalid_argument("logits: invalid row range or null output");
    }
    const size_t V = static_cast<size_t>(cfg_.vocab);
    if (cached_rows_ > 0 && row0 + n_rows <= cached_rows_) {
      std::memcpy(out, logits_cache_.data() + static_cast<size_t>(row0) * V,
                  static_cast<size_t>(n_rows) * V * sizeof(float));
      return;
    }
    for (int32_t r = 0; r < n_rows; ++r) {
      if (ink2_get_row(h_.get(), INK2_GET_LOGITS, 0, row0 + r, out + static_cast<size_t>(r) * V,
                       static_cast<long long>(V * sizeof(float))) != 0) {
        throw_last("logits(get_row)");
      }
    }
  }

  void set_suppress(const int32_t* ids, int32_t n) override {
    if (ink2_set_suppress(h_.get(), ids, n) != 0) throw_last("set_suppress");
  }

  int set_opt(int32_t key, int32_t value) override {
    const char* name = nullptr;
    switch (key) {
      case 6:  name = "graph"; break;
      case 31: name = "pass_exact"; break;
      default: return YSKN_V2_ERR_UNSUPPORTED_CAP;
    }
    if (ink2_set_option(h_.get(), name, value) != 0) {
      throw_last("set_opt");
    }
    if (key == 6) last_graph_ = (value != 0) ? 1 : 0;
    return YSKN_V2_OK;
  }

  int state_hash(uint64_t* out, int32_t max_out) override {
    if (!out || max_out < 1) {
      throw std::invalid_argument("state_hash: invalid output buffer");
    }
    int n = 0;
    const int32_t pos = ink2_position(h_.get());
    out[n++] = static_cast<uint64_t>(pos);
    if (n < max_out) {
      uint64_t h = 14695981039346656037ULL;
      h = fnv1a_bytes(h, "inkling2", 8);
      const int32_t meta[4] = {pos, cfg_.vocab, cfg_.max_positions, steer_count()};
      h = fnv1a_bytes(h, meta, sizeof(meta));
      if (cached_rows_ > 0 && !logits_cache_.empty()) {
        h = fnv1a_bytes(h, logits_cache_.data(), static_cast<size_t>(cfg_.vocab) * sizeof(float));
      }
      out[n++] = h;
    }
    return n;
  }

  // --- Mixin accessors ---
  yskn::ISpeculativeEngine*       as_speculative()       noexcept override { return this; }
  const yskn::ISpeculativeEngine* as_speculative() const noexcept override { return this; }
  yskn::IVisionEngine*            as_vision()            noexcept override { return this; }
  const yskn::IVisionEngine*      as_vision()      const noexcept override { return this; }
  yskn::ISteerableEngine*         as_steerable()         noexcept override { return this; }
  const yskn::ISteerableEngine*   as_steerable()   const noexcept override { return this; }

  // --- ISteerableEngine ---
  void steer_add(const char* spec_utf8) override {
    if (ink2_steer_add(h_.get(), spec_utf8) != 0) throw_last("steer_add");
  }

  void steer_clear() noexcept override {
    (void)ink2_steer_clear(h_.get());
  }

  int32_t steer_count() const noexcept override {
    int cnt = 0;
    (void)ink2_steer_info(h_.get(), &cnt, nullptr);
    return static_cast<int32_t>(cnt);
  }

  uint64_t steer_vram_bytes() const noexcept override {
    long long vram = 0;
    (void)ink2_steer_info(h_.get(), nullptr, &vram);
    return vram > 0 ? static_cast<uint64_t>(vram) : 0ULL;
  }

  // --- ISpeculativeEngine ---
  int32_t load_drafter(const char* path, const char* head_ids_opt) override {
    (void)head_ids_opt;
    if (!path || !path[0]) {
      throw std::invalid_argument("load_drafter: empty path");
    }
    Ink2DFlashConfig dcfg{};
    if (ink2_dflash_load_config(h_.get(), path, &dcfg) != 0) throw_last("load_drafter");
    return YSKN_V2_OK;
  }

  bool has_drafter() const noexcept override {
    return ink2_draft_loaded(h_.get()) != 0 || ink2_dflash_active(h_.get()) != 0;
  }

  int32_t draft_step(int32_t n_ctx, int32_t pos_ctx, int32_t draft, int32_t use_graph) override {
    (void)n_ctx;
    (void)pos_ctx;
    (void)draft;
    (void)use_graph;
    return has_drafter() ? YSKN_V2_OK : YSKN_V2_ERR_UNSUPPORTED_CAP;
  }

  int32_t draft_propose(int32_t use_graph, int32_t* out_drafts, int32_t max_drafts) override {
    (void)use_graph;
    if (!out_drafts || max_drafts < 1) {
      throw std::invalid_argument("draft_propose: invalid output buffer");
    }
    if (ink2_draft_loaded(h_.get()) == 0) {
      return YSKN_V2_ERR_UNSUPPORTED_CAP;
    }
    const int depth = std::min<int>(static_cast<int>(max_drafts), 7);
    const int pos = ink2_position(h_.get());
    const int rc = ink2_draft_propose(h_.get(), 0, pos, depth, out_drafts);
    if (rc < 0) throw_last("draft_propose");
    return static_cast<int32_t>(depth);
  }

  // --- IVisionEngine ---
  int32_t vision_unload() override {
    if (ink2_vision_unload(h_.get()) != 0) throw_last("vision_unload");
    return YSKN_V2_OK;
  }

  int32_t vision_encode_rgb(const uint8_t* rgb, int32_t w, int32_t h, int32_t row0,
                            int32_t* out_rows, int32_t* out_cols) override {
    if (!rgb || w <= 0 || h <= 0 || row0 < 0) {
      throw std::invalid_argument("vision_encode_rgb: invalid image arguments");
    }
    const int rows = (h + 39) / 40;
    const int cols = (w + 39) / 40;
    const long long rgb_bytes = static_cast<long long>(w) * static_cast<long long>(h) * 3LL;
    if (ink2_vision_encode(h_.get(), rgb, w, h, rgb_bytes, rows, cols, row0) != 0) {
      throw_last("vision_encode_rgb");
    }
    if (out_rows) *out_rows = rows;
    if (out_cols) *out_cols = cols;
    return YSKN_V2_OK;
  }

  int32_t vision_prefill(const int32_t* ids, const int32_t* img_rows,
                         int32_t n, int32_t* out_first_tok) override {
    if (!ids || n < 1) {
      throw std::invalid_argument("vision_prefill: invalid ids or n");
    }
    pending_M_ = 0;
    cached_rows_ = 0;
    if (n > 1) {
      if (ink2_feed_many_img(h_.get(), ids, img_rows, n - 1) != 0) throw_last("vision_prefill(feed_many_img)");
    }
    logits_cache_.resize(static_cast<size_t>(cfg_.vocab));
    if (ink2_step(h_.get(), ids[n - 1], logits_cache_.data()) != 0) throw_last("vision_prefill(step)");
    cached_rows_ = 1;
    if (out_first_tok) *out_first_tok = argmax_f32(logits_cache_.data(), cfg_.vocab);
    return YSKN_V2_OK;
  }

  int32_t vision_set_features(const uint16_t* bf16_feats, const int32_t* slots, int32_t n_image,
                              const int32_t* positions, int32_t n_prompt, int32_t delta) override {
    (void)positions;
    (void)n_prompt;
    (void)delta;
    if (!bf16_feats || n_image <= 0) {
      throw std::invalid_argument("vision_set_features: invalid features");
    }
    const int row0 = slots ? slots[0] : 0;
    const long long nbytes = static_cast<long long>(n_image) * static_cast<long long>(cfg_.hidden) * 2LL;
    if (ink2_vision_set_rows(h_.get(), bf16_feats, row0, n_image, nbytes) != 0) {
      throw_last("vision_set_features");
    }
    return YSKN_V2_OK;
  }

 private:
  [[noreturn]] void throw_last(const char* where) const {
    const char* msg = ink2_last_error(h_.get());
    throw std::runtime_error(std::string("inkling2 ") + where + ": " + (msg && msg[0] ? msg : "unknown error"));
  }

  std::unique_ptr<void, Ink2Deleter> h_;
  Ink2Config cfg_{};
  int dev_id_ = -1;
  bool is_host_ = false;
  int last_graph_ = -1;
  int pending_pos0_ = 0;
  int pending_M_ = 0;
  std::vector<float> logits_cache_;
  int32_t cached_rows_ = 0;
};

std::unique_ptr<yskn::IEngine> open_ink2_v2(const yskn::V2OpenRequest& req) {
  const Ink2Resolved res = resolve_ink2_paths(req);
  if (!res.matched) return nullptr;

  if (req.n_tp_devs > 1) {
    throw std::runtime_error("inkling2: TP=2 open via v2_open is not supported");
  }

  const std::string be_req = (req.backend && req.backend[0]) ? to_lower_ascii(req.backend) : "auto";
  const char* be_name = nullptr;
  int dev_id = -1;
  bool is_host = false;

#if defined(YSKN_V2_NO_CUDA)
  if (be_req != "auto" && be_req != "host") {
    throw std::runtime_error("inkling2: backend '" + be_req + "' is not supported by this host-only build");
  }
  be_name = "host";
  dev_id = -1;
  is_host = true;
#else
  if (be_req == "host") {
    be_name = "host";
    dev_id = -1;
    is_host = true;
  } else if (be_req == "auto" || be_req == "cuda" || be_req == "hip") {
    be_name = "cuda";
    dev_id = (req.n_tp_devs == 1 && req.tp_devs) ? req.tp_devs[0] : (req.device >= 0 ? req.device : 0);
    is_host = false;
  } else {
    throw std::runtime_error("inkling2: unsupported backend '" + be_req + "'");
  }
#endif

  const Ink2Config cfg = parse_ink2_config(res.config_json, req.max_ctx);
  void* raw = ink2_create(&cfg, be_name);
  if (!raw) {
    const char* msg = ink2_last_error(nullptr);
    throw std::runtime_error(std::string("inkling2: ink2_create failed: ") + (msg && msg[0] ? msg : "unknown error"));
  }
  std::unique_ptr<void, Ink2Deleter> handle(raw);

  if (res.weight_files.empty()) {
    throw std::runtime_error("inkling2: no .yskn or .safetensors weight files found");
  }
  char err[512] = {};
  for (const std::string& wf : res.weight_files) {
    if (ink2_load_file(handle.get(), wf.c_str(), nullptr, err, static_cast<int>(sizeof(err))) < 0) {
      throw std::runtime_error(std::string("inkling2: ink2_load_file failed for ") + wf + ": " +
                               (err[0] ? err : "unknown error"));
    }
  }
  if (ink2_finalize(handle.get()) != 0) {
    const char* msg = ink2_last_error(handle.get());
    throw std::runtime_error(std::string("inkling2: ink2_finalize failed: ") + (msg && msg[0] ? msg : "unknown error"));
  }
  if (!res.draft_path.empty()) {
    Ink2DFlashConfig dcfg{};
    (void)ink2_dflash_load_config(handle.get(), res.draft_path.c_str(), &dcfg);
  }
  return std::make_unique<Ink2V2Adapter>(std::move(handle), cfg, dev_id, is_host);
}

const bool g_ink2_v2_registered = []() {
  yskn::register_v2_engine_factory("inkling2", open_ink2_v2);
  return true;
}();

}  // namespace
