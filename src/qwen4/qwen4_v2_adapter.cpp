// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Unified v2 control-plane adapter for yskn_q4::EngineQwen4.
// Auto-registers "qwen4" with yskn::register_v2_engine_factory so yskn_qwen4
// exposes all 40 yskn_v2_* exports alongside the existing yskn_q4_* exports.

#include "core/iengine.hpp"
#include "core/utf8_path.hpp"
#include "engine_qwen4.hpp"

#if defined(YSKN_HIP) || defined(__HIP_PLATFORM_AMD__)
#  include "hip/compat/cuda_runtime.h"
#else
#  include <cuda_runtime.h>
#endif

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

bool read_magic4(const fs::path& p, char out[4]) noexcept {
  out[0] = out[1] = out[2] = out[3] = 0;
  try {
    const std::string u8 = yskn::core::path_to_utf8(p);
    std::FILE* fp = yskn::core::fopen_utf8(u8.c_str(), "rb");
    if (!fp) return false;
    const size_t n = std::fread(out, 1, 4, fp);
    std::fclose(fp);
    return n == 4;
  } catch (...) {
    return false;
  }
}

bool has_magic4(const fs::path& p, const char* magic) noexcept {
  char buf[4];
  return read_magic4(p, buf) && std::memcmp(buf, magic, 4) == 0;
}

bool ends_with_ci(const std::string& s, const char* suffix) {
  const size_t sl = std::strlen(suffix);
  if (s.size() < sl) return false;
  return to_lower_ascii(s.substr(s.size() - sl)) == suffix;
}

struct Qwen4ResolvedPaths {
  bool matched = false;
  std::string yq4_path;
  std::string ple_path;
  std::string draft_path;
  std::string vision_path;
};

fs::path resolve_rel(const fs::path& dir, const std::string& val) {
  const fs::path p = yskn::core::path_from_utf8(val);
  return p.is_absolute() ? p : (dir / p);
}

Qwen4ResolvedPaths resolve_qwen4_paths(const yskn::V2OpenRequest& req) {
  Qwen4ResolvedPaths out{};
  if (!req.model_path || !req.model_path[0]) return out;

  const fs::path root = yskn::core::path_from_utf8(req.model_path);
  std::error_code ec;
  if (!fs::exists(root, ec) || ec) return out;

  if (fs::is_regular_file(root, ec) && !ec) {
    if (!has_magic4(root, "YQK4")) return out;
    out.matched = true;
    out.yq4_path = yskn::core::path_to_utf8(root);
    const fs::path parent = root.parent_path();
    const std::string stem = yskn::core::path_to_utf8(root.stem());

    const fs::path cand_p4 = parent / yskn::core::path_from_utf8(stem + ".ple4");
    const fs::path cand_p8 = parent / yskn::core::path_from_utf8(stem + ".ple8");
    if (fs::is_regular_file(cand_p4, ec) && !ec) {
      out.ple_path = yskn::core::path_to_utf8(cand_p4);
    } else if (fs::is_regular_file(cand_p8, ec) && !ec) {
      out.ple_path = yskn::core::path_to_utf8(cand_p8);
    } else {
      std::string ple4, ple8;
      for (const auto& ent : fs::directory_iterator(parent, ec)) {
        if (ec || !ent.is_regular_file(ec) || ec) continue;
        const std::string fn = yskn::core::path_to_utf8(ent.path().filename());
        if (ends_with_ci(fn, ".ple4") && ple4.empty()) ple4 = yskn::core::path_to_utf8(ent.path());
        else if (ends_with_ci(fn, ".ple8") && ple8.empty()) ple8 = yskn::core::path_to_utf8(ent.path());
      }
      out.ple_path = !ple4.empty() ? std::move(ple4) : std::move(ple8);
    }
    if (req.draft_path && req.draft_path[0]) out.draft_path = req.draft_path;
    if (req.vision_path && req.vision_path[0]) out.vision_path = req.vision_path;
    return out;
  }

  if (!fs::is_directory(root, ec) || ec) return out;

  // Check optional yasakani.json manifest first.
  const fs::path manifest_path = root / "yasakani.json";
  if (fs::is_regular_file(manifest_path, ec) && !ec) {
    try {
      std::ifstream mf(manifest_path);
      if (mf.good()) {
        const nlohmann::json j = nlohmann::json::parse(mf);
        const std::string arch = to_lower_ascii(j.value("arch", j.value("model_type", "")));
        if (!arch.empty() && arch.find("qwen4") != std::string::npos) {
          out.matched = true;
        }
        auto pick_key = [&](std::initializer_list<const char*> keys) -> std::string {
          for (const char* k : keys) {
            if (j.contains(k) && j.at(k).is_string()) {
              const std::string v = j.at(k).get<std::string>();
              if (!v.empty()) {
                const fs::path p = resolve_rel(root, v);
                std::error_code tec;
                if (fs::is_regular_file(p, tec) && !tec) {
                  return yskn::core::path_to_utf8(p);
                }
              }
            }
          }
          return std::string();
        };
        out.yq4_path = pick_key({"yq4", "weights", "model", "container"});
        out.ple_path = pick_key({"ple", "ple4", "ple8", "ple_path"});
        out.draft_path = pick_key({"draft", "dflash2", "draft_path"});
        out.vision_path = pick_key({"vision", "vision_path"});
      }
    } catch (...) {
      // Ignore malformed manifest here; fall back to magic-byte scan below.
    }
  }

  // Directory scan for *.yq4 / YQK4-magic .yskn, *.ple4/*.ple8, optional YQD2/YQV4.
  std::string yq4_ext, yq4_magic, ple4, ple8, draft_auto;
  for (const auto& ent : fs::directory_iterator(root, ec)) {
    if (ec) break;
    std::error_code fec;
    if (!ent.is_regular_file(fec) || fec) continue;
    const fs::path p = ent.path();
    const std::string fn = yskn::core::path_to_utf8(p.filename());
    if (ends_with_ci(fn, ".yq4") && has_magic4(p, "YQK4")) {
      if (yq4_ext.empty()) yq4_ext = yskn::core::path_to_utf8(p);
    } else if (ends_with_ci(fn, ".yskn")) {
      char mg[4];
      if (read_magic4(p, mg)) {
        if (std::memcmp(mg, "YQK4", 4) == 0 && yq4_magic.empty()) {
          yq4_magic = yskn::core::path_to_utf8(p);
        } else if (std::memcmp(mg, "YQD2", 4) == 0 && draft_auto.empty()) {
          draft_auto = yskn::core::path_to_utf8(p);
        }
      }
    } else if (ends_with_ci(fn, ".ple4") && ple4.empty()) {
      ple4 = yskn::core::path_to_utf8(p);
    } else if (ends_with_ci(fn, ".ple8") && ple8.empty()) {
      ple8 = yskn::core::path_to_utf8(p);
    }
  }

  if (out.yq4_path.empty()) {
    out.yq4_path = !yq4_ext.empty() ? std::move(yq4_ext) : std::move(yq4_magic);
  }
  if (!out.yq4_path.empty() && has_magic4(yskn::core::path_from_utf8(out.yq4_path), "YQK4")) {
    out.matched = true;
  }
  if (out.ple_path.empty()) {
    out.ple_path = !ple4.empty() ? std::move(ple4) : std::move(ple8);
  }
  if (req.draft_path && req.draft_path[0]) {
    out.draft_path = req.draft_path;
  } else if (out.draft_path.empty() && !draft_auto.empty()) {
    out.draft_path = std::move(draft_auto);
  }
  if (req.vision_path && req.vision_path[0]) {
    out.vision_path = req.vision_path;
  }
  return out;
}

uint64_t fnv1a_bytes(uint64_t h, const void* data, size_t nbytes) noexcept {
  const auto* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < nbytes; ++i) {
    h ^= static_cast<uint64_t>(p[i]);
    h *= 1099511628211ULL;
  }
  return h;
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

class Qwen4V2Adapter final : public yskn::IEngine,
                             public yskn::ISpeculativeEngine,
                             public yskn::IVisionEngine,
                             public yskn::ISteerableEngine {
 public:
  Qwen4V2Adapter(std::unique_ptr<yskn_q4::EngineQwen4> eng, int dev_id)
      : eng_(std::move(eng)), dev_id_(dev_id) {}

  yskn::EngineInfo info() const noexcept override {
    yskn::EngineInfo out{};
    out.arch = "qwen4";
    out.kv_format = eng_->kv_is_rotg4() ? "rotg4" : "bf16";
    out.vocab_size = static_cast<int32_t>(eng_->vocab_size());
    out.hidden_size = static_cast<int32_t>(eng_->hidden_size());
    out.num_layers = static_cast<int32_t>(eng_->num_layers());
    out.max_ctx = static_cast<int32_t>(eng_->max_ctx());
    out.tp_size = 1;
    out.caps = capabilities();
    return out;
  }

  uint64_t capabilities() const noexcept override {
    uint64_t c = YSKN_CAP_VERIFY_COMMIT |
                 YSKN_CAP_TRUNCATE |
                 YSKN_CAP_SUPPRESS |
                 YSKN_CAP_STEER |
                 YSKN_CAP_MID_PREFILL_CANCEL |
                 YSKN_CAP_PREFIX_CACHE |
                 YSKN_CAP_PACKED_DENSE |
                 YSKN_CAP_VISION;
    if (eng_->kv_is_rotg4()) c |= YSKN_CAP_ROTG4_KV;
    if (eng_->has_dflash2()) c |= YSKN_CAP_SPEC_DFLASH2;
    if (eng_->has_loop()) c |= YSKN_CAP_LOOP_WEIGHTS;
#if defined(YSKN_HIP) || defined(__HIP_PLATFORM_AMD__)
    c |= YSKN_CAP_HIP_BACKEND;
#endif
    return c & YSKN_CAP_KNOWN_MASK;
  }

  int device_id() const noexcept override { return dev_id_; }
  int32_t position() const noexcept override { return static_cast<int32_t>(eng_->position()); }
  void request_cancel() noexcept override { eng_->request_cancel(); }
  void clear_cancel() noexcept override { eng_->clear_cancel(); }

  void reset() override {
    logits_cache_rows_ = 0;
    eng_->reset();
  }

  int32_t prefill(const int32_t* ids, int32_t n) override {
    if (!ids || n < 1) {
      throw std::invalid_argument("prefill: ids must be non-null and n >= 1");
    }
    logits_cache_rows_ = 0;
    eng_->clear_cancel();
    std::vector<int32_t> v(ids, ids + n);
    return eng_->prefill(v, nullptr);
  }

  int32_t step(int32_t token_id, float* out_logits_opt) override {
    logits_cache_rows_ = 0;
    const int32_t next = eng_->decode_one(token_id, /*use_graph=*/true, /*update_draft=*/true);
    if (out_logits_opt) {
      std::vector<float> tmp;
      if (!eng_->get_logits(tmp)) {
        throw std::runtime_error("step: frontier logits unavailable");
      }
      std::memcpy(out_logits_opt, tmp.data(), static_cast<size_t>(eng_->vocab_size()) * sizeof(float));
    }
    return next;
  }

  void verify(const int32_t* ids, const int32_t* targets_opt, int32_t M,
              bool use_graph, yskn::VerifyResult& out) override {
    (void)use_graph;
    if (!ids || M < 1 || M > 8) {
      throw std::invalid_argument("verify: qwen4 requires non-null ids and 1 <= M <= 8");
    }
    const int V = eng_->vocab_size();
    const bool need_logits = (out.nll != nullptr) || (out.top_ids != nullptr) || (out.top_vals != nullptr);
    float* logits_dst = nullptr;
    if (need_logits) {
      logits_cache_.resize(static_cast<size_t>(M) * static_cast<size_t>(V));
      logits_dst = logits_cache_.data();
    } else {
      logits_cache_rows_ = 0;
    }
    eng_->verify_stage_m8(ids, M, logits_dst, out.argmax);
    if (need_logits) {
      logits_cache_rows_ = M;
      for (int32_t k = 0; k < M; ++k) {
        const float* row = logits_cache_.data() + static_cast<size_t>(k) * static_cast<size_t>(V);
        if (out.top_ids || out.top_vals) {
          compute_row_topk8(
              row, V,
              out.top_ids ? (out.top_ids + static_cast<size_t>(k) * 8) : nullptr,
              out.top_vals ? (out.top_vals + static_cast<size_t>(k) * 8) : nullptr);
        }
        if (out.nll) {
          out.nll[k] = targets_opt ? compute_row_nll(row, V, targets_opt[k])
                                   : std::numeric_limits<float>::quiet_NaN();
        }
      }
    }
  }

  void commit(int32_t n_accept) override {
    if (n_accept < 0) {
      throw std::invalid_argument("commit: n_accept must be >= 0");
    }
    logits_cache_rows_ = 0;
    eng_->verify_commit_m8(static_cast<int>(n_accept) + 1);
  }

  void truncate(int32_t new_pos) override {
    if (new_pos < 0 || new_pos > eng_->position()) {
      throw std::invalid_argument("truncate: new_pos out of range");
    }
    logits_cache_rows_ = 0;
    if (new_pos == 0) {
      eng_->reset();
      return;
    }
    if (!eng_->truncate(new_pos)) {
      throw std::runtime_error("truncate: not supported for current position/checkpoint state");
    }
  }

  void copy_logits(int32_t row0, int32_t n_rows, float* out) override {
    if (!out || row0 < 0 || n_rows < 1) {
      throw std::invalid_argument("logits: invalid row range or null output");
    }
    const size_t V = static_cast<size_t>(eng_->vocab_size());
    if (logits_cache_rows_ > 0 && row0 + n_rows <= logits_cache_rows_) {
      std::memcpy(out, logits_cache_.data() + static_cast<size_t>(row0) * V,
                  static_cast<size_t>(n_rows) * V * sizeof(float));
      return;
    }
    if (row0 == 0 && n_rows == 1) {
      std::vector<float> tmp;
      if (!eng_->get_logits(tmp)) {
        throw std::runtime_error("logits: frontier logits unavailable");
      }
      std::memcpy(out, tmp.data(), V * sizeof(float));
      return;
    }
    throw std::invalid_argument("logits: requested rows not available");
  }

  void set_suppress(const int32_t* ids, int32_t n) override {
    eng_->set_suppress(ids, n);
  }

  int set_opt(int32_t key, int32_t value) override {
    auto s = eng_->sampling_params();
    switch (key) {
      case 10:  // temperature x1000
        s.temperature = (value > 0) ? (static_cast<float>(value) / 1000.0f) : 0.0f;
        eng_->set_sampling(s.temperature, s.top_p, s.top_k, s.min_p, s.seed);
        return YSKN_V2_OK;
      case 11:  // top_p x1000
        if (value <= 0 || value > 1000) return YSKN_V2_ERR_INVALID_ARG;
        s.top_p = static_cast<float>(value) / 1000.0f;
        eng_->set_sampling(s.temperature, s.top_p, s.top_k, s.min_p, s.seed);
        return YSKN_V2_OK;
      case 12:  // top_k
        s.top_k = std::max<int32_t>(0, value);
        eng_->set_sampling(s.temperature, s.top_p, s.top_k, s.min_p, s.seed);
        return YSKN_V2_OK;
      case 13:  // seed
        s.seed = static_cast<uint64_t>(static_cast<uint32_t>(value));
        eng_->set_sampling(s.temperature, s.top_p, s.top_k, s.min_p, s.seed);
        return YSKN_V2_OK;
      case 29:  // min_p x1000
        if (value < 0 || value > 1000) return YSKN_V2_ERR_INVALID_ARG;
        s.min_p = static_cast<float>(value) / 1000.0f;
        eng_->set_sampling(s.temperature, s.top_p, s.top_k, s.min_p, s.seed);
        return YSKN_V2_OK;
      default:
        return YSKN_V2_ERR_UNSUPPORTED_CAP;
    }
  }

  int state_hash(uint64_t* out, int32_t max_out) override {
    if (!out || max_out < 1) {
      throw std::invalid_argument("state_hash: invalid output buffer");
    }
    int n = 0;
    const int32_t pos = eng_->position();
    out[n++] = static_cast<uint64_t>(pos);
    if (n < max_out) {
      uint64_t h = 14695981039346656037ULL;
      h = fnv1a_bytes(h, "qwen4", 5);
      const int32_t meta[4] = {pos, eng_->vocab_size(), eng_->max_ctx(), eng_->steer_count()};
      h = fnv1a_bytes(h, meta, sizeof(meta));
      if (pos > 0) {
        std::vector<float> logits;
        if (eng_->get_logits(logits) && !logits.empty()) {
          h = fnv1a_bytes(h, logits.data(), logits.size() * sizeof(float));
        }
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
    if (!spec_utf8 || !spec_utf8[0]) {
      throw std::invalid_argument("steer_add: empty spec");
    }
    eng_->add_steer(spec_utf8);
  }

  void steer_clear() noexcept override {
    try {
      eng_->clear_steer();
    } catch (...) {
    }
  }

  int32_t steer_count() const noexcept override {
    return static_cast<int32_t>(eng_->steer_count());
  }

  uint64_t steer_vram_bytes() const noexcept override {
    return static_cast<uint64_t>(eng_->steer_vram_bytes());
  }

  // --- ISpeculativeEngine ---
  int32_t load_drafter(const char* path, const char* head_ids_opt) override {
    (void)head_ids_opt;
    if (!path || !path[0]) {
      throw std::invalid_argument("load_drafter: empty path");
    }
    eng_->load_dflash2(path);
    return YSKN_V2_OK;
  }

  bool has_drafter() const noexcept override {
    return eng_->has_dflash2();
  }

  int32_t draft_step(int32_t n_ctx, int32_t pos_ctx, int32_t draft, int32_t use_graph) override {
    (void)n_ctx;
    (void)pos_ctx;
    (void)draft;
    (void)use_graph;
    if (!eng_->has_dflash2()) return YSKN_V2_ERR_UNSUPPORTED_CAP;
    return YSKN_V2_OK;
  }

  int32_t draft_propose(int32_t use_graph, int32_t* out_drafts, int32_t max_drafts) override {
    (void)use_graph;
    (void)out_drafts;
    (void)max_drafts;
    return YSKN_V2_ERR_UNSUPPORTED_CAP;
  }

  // --- IVisionEngine ---
  int32_t vision_load(const char* path_or_null, int32_t max_image_tokens, int32_t max_feature_rows) override {
    (void)max_image_tokens;
    (void)max_feature_rows;
    if (!path_or_null || !path_or_null[0]) {
      throw std::invalid_argument("vision_load: path is required for qwen4");
    }
    eng_->load_vision(path_or_null);
    return YSKN_V2_OK;
  }

  int32_t vision_unload() override {
    eng_->unload_vision();
    return YSKN_V2_OK;
  }

  int32_t vision_encode_rgb(const uint8_t* rgb, int32_t w, int32_t h, int32_t row0,
                            int32_t* out_rows, int32_t* out_cols) override {
    if (!rgb || w <= 0 || h <= 0 || row0 < 0) {
      throw std::invalid_argument("vision_encode_rgb: invalid image arguments");
    }
    if (!eng_->has_vision()) {
      return YSKN_V2_ERR_UNSUPPORTED_CAP;
    }
    const int rows = h / 32;
    const int cols = w / 32;
    const int n_toks_cap = rows * cols;
    if (rows <= 0 || cols <= 0) {
      throw std::invalid_argument("vision_encode_rgb: dimensions must be multiples of 32");
    }
    const size_t need = static_cast<size_t>(row0 + n_toks_cap) * static_cast<size_t>(eng_->hidden_size());
    if (vis_feats_bf16_.size() < need) vis_feats_bf16_.resize(need, 0);
    const int n_toks = eng_->encode_rgb_u8(
        rgb, 1, h, w,
        vis_feats_bf16_.data() + static_cast<size_t>(row0) * static_cast<size_t>(eng_->hidden_size()),
        n_toks_cap);
    vis_feats_count_ = std::max(vis_feats_count_, row0 + n_toks);
    if (out_rows) *out_rows = rows;
    if (out_cols) *out_cols = cols;
    return YSKN_V2_OK;
  }

  int32_t vision_prefill(const int32_t* ids, const int32_t* img_rows,
                         int32_t n, int32_t* out_first_tok) override {
    (void)img_rows;
    if (!ids || n < 1) {
      throw std::invalid_argument("vision_prefill: invalid ids or n");
    }
    logits_cache_rows_ = 0;
    eng_->clear_cancel();
    std::vector<int32_t> v(ids, ids + n);
    std::vector<yskn_q4::GridTHW> imgs;
    const int32_t first = eng_->prefill_multimodal(
        v,
        vis_feats_count_ > 0 ? vis_feats_bf16_.data() : nullptr,
        vis_feats_count_,
        imgs, {}, nullptr);
    if (out_first_tok) *out_first_tok = first;
    return YSKN_V2_OK;
  }

 private:
  std::unique_ptr<yskn_q4::EngineQwen4> eng_;
  int dev_id_ = 0;
  std::vector<float> logits_cache_;
  int32_t logits_cache_rows_ = 0;
  std::vector<uint16_t> vis_feats_bf16_;
  int32_t vis_feats_count_ = 0;
};

std::unique_ptr<yskn::IEngine> open_qwen4_v2(const yskn::V2OpenRequest& req) {
  const Qwen4ResolvedPaths paths = resolve_qwen4_paths(req);
  if (!paths.matched) return nullptr;

  if (req.backend && req.backend[0]) {
    const std::string be = to_lower_ascii(req.backend);
#if defined(YSKN_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (be != "auto" && be != "hip") {
      throw std::runtime_error("qwen4: backend '" + be + "' is not supported by this HIP build");
    }
#else
    if (be != "auto" && be != "cuda") {
      throw std::runtime_error("qwen4: backend '" + be + "' is not supported by this CUDA build");
    }
#endif
  }
  if (req.n_tp_devs > 1) {
    throw std::runtime_error("qwen4: TP=2 is not supported");
  }
  if (paths.yq4_path.empty()) {
    throw std::runtime_error("qwen4: missing YQK4 weights container");
  }
  if (paths.ple_path.empty()) {
    throw std::runtime_error("qwen4: missing *.ple4 / *.ple8 sidecar");
  }

  const int dev = (req.n_tp_devs == 1 && req.tp_devs) ? req.tp_devs[0] : (req.device >= 0 ? req.device : 0);
  const cudaError_t ce = cudaSetDevice(dev);
  if (ce != cudaSuccess) {
    throw std::runtime_error(std::string("qwen4: cudaSetDevice failed: ") + cudaGetErrorString(ce));
  }
  const int max_ctx = (req.max_ctx > 0) ? static_cast<int>(req.max_ctx) : 32768;
  auto eng = std::make_unique<yskn_q4::EngineQwen4>(
      paths.yq4_path, paths.ple_path, max_ctx, /*use_rotg4=*/true, paths.draft_path, /*ple_mode_req=*/0);
  if (!paths.vision_path.empty()) {
    eng->load_vision(paths.vision_path);
  }
  return std::make_unique<Qwen4V2Adapter>(std::move(eng), dev);
}

const bool g_qwen4_v2_registered = []() {
  yskn::register_v2_engine_factory("qwen4", open_qwen4_v2);
  return true;
}();

}  // namespace
