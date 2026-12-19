# Changelog

English index of YASAKANI release milestones. For complete per-release notes, checksums, and verification conditions, see [Full release history (English)](docs/RELEASE_NOTES.md), [公開版の更新記録（日本語）](docs/RELEASE_NOTES.ja.md), and [GitHub Releases](https://github.com/yasakani-dev/yasakani/releases).

## [v0.7.7] — December 19, 2026

[Release](https://github.com/yasakani-dev/yasakani/releases/tag/v0.7.7) · [EN](docs/RELEASE_NOTES.md) · [JA](docs/RELEASE_NOTES.ja.md)

Architecture v2 control-plane upgrades, seven integrated community PRs, and README streamlining. Existing downloaded model folders require no re-download. For final DLL byte sizes and SHA-256 checksums, see the GitHub release page and `SHA256SUMS.txt`.

### Integrated PRs

- **Clef-2 on Native Vulkan & CUDA Qwen4 Engines** ([PR #104](https://github.com/yasakani-dev/yasakani/pull/104), [PR #108](https://github.com/yasakani-dev/yasakani/pull/108), [PR #109](https://github.com/yasakani-dev/yasakani/pull/109), `@audreyt`; [docs/CLEF.md](docs/CLEF.md)): Serves `Cloudflare/clef-2` joint decisions on the native Vulkan Qwen4 backend (`#104`), captures Clef pointer affinities in native Vulkan prefill (`#108`, adding `yskn_qwen4_prefill_pointer`), and extends Clef-2 decision and pointer-v2 literal extraction support to the CUDA Qwen4 engine (`#109`, `python/yasakani/clef_engine.py`, `yskn_qwen4_abi.h` now 44 exports).
- **Qwen4 Frontier Logit Validity Across Rollback & Restore** ([PR #115](https://github.com/yasakani-dev/yasakani/pull/115), `@eliask`): Tracks whether Qwen4 frontier logits remain valid across `yskn_q4_truncate` rollback and ConvCache save/restore so conversations are retained safely when logits are unavailable.
- **Per-Row Dense/Sparse QSA Verification Boundary** ([PR #118](https://github.com/yasakani-dev/yasakani/pull/118), `@eliask`): Selects the dense or sparse QSA attention regime per verification row (matching pipelined PLE chunk prediction) and adds a CUDA boundary regression test (`src/qwen4/tests/test_q4_qsa_boundary_cuda.cu`).
- **Opt-In Vulkan `mtmd` Vision Backend for Qwen4** ([PR #120](https://github.com/yasakani-dev/yasakani/pull/120), `@xxPetrouchkaxx`): Adds `--vision-backend vk-mtmd` (`python/yasakani/qwen4_vision_vk.py`) to run Qwen4's `mmproj` projector on a user-supplied Vulkan build of `llama.cpp` (`mtmd` + `ggml-vulkan`, 0 MB vision VRAM on the main NVIDIA GPU). Default remains `cuda`.
- **Opt-In Mistral 5 Nano Linux Target (`yskn_nano`)** ([PR #124](https://github.com/yasakani-dev/yasakani/pull/124), `@audreyt`; [docs/MISTRAL5_NANO.md](docs/MISTRAL5_NANO.md)): Adds an optional standalone single-stream Linux CUDA executable (`-DYSKN_MISTRAL5_CORE=<Basalt v0.9.0>`, off by default) pairing Qwen4's `PromptNgramLookup` with a per-request periodic-record alignment proposer (`src/mistral5/window.hpp`, host test `src/mistral5/tests/test_window.cpp` verified under ASan/UBSan). Zero effect on Windows DLLs, Python server, or default builds; live Basalt/Mistral-5-Nano GPU execution is contributor-verified only.

### Architecture v2 Control-Plane Upgrades (L1 / L2 / L3)

- **Content-addressed `TranscriptStore` DAG**: `python/yasakani/transcript_store.py` adds ancestor-protected eviction backing `Qwen4CommittedTurnCache` for multi-turn prefix preservation.
- **Core / extension separation**: `python/yasakani/extensions/` introduces `ExtensionRegistry`, `systemone_ext.py`, and `opencc_ext.py` to keep optional integrations cleanly separated from the core inference loop.
- **Canonical configuration & diagnostics**: `python/yasakani/env_config.py` defines canonical `YSKN_*` settings (with legacy `YASAKANI_*` aliases), `--dump-config`, and authenticated `GET /v1/diagnostics`.
- **Unified v2 C99 ABI across all 3 engine libraries**: `include/yskn_v2_abi.h` (40 C99 exports) is now exported directly by `yskn.dll`, `yskn_qwen4.dll`, and `yskn_inkling2.dll` / `yskn_inkling2_host.dll` alongside 100%-compatible legacy ABIs (`yskn_q4_*` 44 exports, `ink2_*` 90 C99 exports), paired with multi-DLL `find_v2_library()` resolution.
- **Expanded ASan/LSan lifecycle fault injection**: Extends host-side fault-injection testing across all four engines (`src/tests/mock_cuda_runtime.hpp`, `test_engine35_lifetimes`, `test_gemma4_lifetimes`, `test_qwen4_lifetimes`, `test_ink2_lifetimes`).
- **Documentation streamlining**: Slims `README.md` / `README.ja.md` for faster onboarding, adds a 4-tier Qwen4-35B-A3B v2 model table and Hardware & Backend Verification Matrix, updates [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), and introduces this `CHANGELOG.md` index.

---

## [v0.7.6] — December 17, 2026

[Release](https://github.com/yasakani-dev/yasakani/releases/tag/v0.7.6) · [EN](docs/RELEASE_NOTES.md) · [JA](docs/RELEASE_NOTES.ja.md)

Merged 8 community PRs (`#96`, `#105`, `#106`, `#111`, `#112`, `#113`, `#114`, `#117`; resolves `#95`): Qwen4 multi-turn `<tool_call>` separator parity with `encoding_qwen4.py`, opt-in `min_answer_tokens`, opt-in `include_generation_details`, request-local prefill cancel (`yskn_prepare_cancel`), causal RotG4 ring snapshots past pos 512, per-stream GDN prefill scratch, CPU LNORD MoE reference/differential harness, Windows Clang `sse4.2` fix, and opt-in `yasakani serve-clef` (`Cloudflare/clef-2`).

## [v0.7.5] — December 13, 2026

[Release](https://github.com/yasakani-dev/yasakani/releases/tag/v0.7.5) · [EN](docs/RELEASE_NOTES.md) · [JA](docs/RELEASE_NOTES.ja.md)

Merged 5 PRs (`#91`, `#98`, `#99`, `#100`, `#103`; resolves `#97`): unified `Engine35` RAII failed-open/close cleanup and ASan/LSan fault-injection suite, lifted 4,096-token Qwen4 checkpoint replay cap, prompt-boundary ConvCache rewind on interleaving, retained `usage.reasoning_tokens` accounting on `tool_choice="required"` fallback, and `tools/quality/qwen4_tool_replay.py`.

## [v0.7.4] — December 12, 2026

[Release](https://github.com/yasakani-dev/yasakani/releases/tag/v0.7.4) · [EN](docs/RELEASE_NOTES.md) · [JA](docs/RELEASE_NOTES.ja.md)

Merged 14 PRs (`#75`, `#77`–`#79`, `#81`, `#82`, `#84`–`#90`, `#94`): opt-in 12 GB Qwen4 host-RAM expert offload (`--host-expert-layers`), VRAM LRU expert cache (`--expert-cache`, `--vram-budget-mib`), `YSKN_Q4_PF_TILE64`, `YSKN_Q4_PLE_PIPELINE`, restored 512-token prefill chunks above 131K ctx, multi-turn disconnect/image retention, opt-in committed-turn table, solo-prefill cancel fix, PLE barrier fixes, FP32-ordered GPU argmax, and `yasakani.qwen4_qualify`.

## [v0.7.3] — December 8, 2026

[Release](https://github.com/yasakani-dev/yasakani/releases/tag/v0.7.3) · [EN](docs/RELEASE_NOTES.md) · [JA](docs/RELEASE_NOTES.ja.md)

Multi-turn coding-agent prefix-cache reuse fix (`~20% → 95%+`): 4-slot host-pinned recurrent checkpoint rings across `EngineQwen4`, `EngineGemma4`, and `Engine35`; Qwen4 BPE template symmetry and 16-entry committed-token table; `--parallel 1` default `ConvCache`; longest-common-prefix slot selection; deferred `/v1/messages` `message_start`; `steer_v2` CAST in shared core; and rebuilt cuBLAS-free / OpenMP-free 3-arch Windows DLLs.

## [v0.7.2] — December 8, 2026

[Release](https://github.com/yasakani-dev/yasakani/releases/tag/v0.7.2) · [EN](docs/RELEASE_NOTES.md) · [JA](docs/RELEASE_NOTES.ja.md)

Merged 5 community PRs (`#68`–`#72`) and resolved `#73`: AMD RDNA 4 (`gfx12`) FP8/WMMA Qwen4 ~2× prompt-reading speedup, `/v1/systemone`, `/v1/clairic` & `/v1/extract`, `x-verbatim-in` grammar, `steer_v2` CAST, streaming `--opencc`, opt-in Vulkan 1.3 Qwen4 source backend (`src/qwen4_vk/`), removed Qwen4 DFlash2 latency-based auto-disable, and pinned Looped-Qwen4 `v2.2`.

## [v0.7.1] — December 7, 2026

[Release](https://github.com/yasakani-dev/yasakani/releases/tag/v0.7.1) · [EN](docs/RELEASE_NOTES.md) · [JA](docs/RELEASE_NOTES.ja.md)

Merged `#64`–`#67`: Qwen4 / Looped-Qwen4 pinned host-RAM `--conv-cache-mib` (saved-state v3 with CRC32C), Windows ROCm RDNA 4 build fix, `selfcheck` / `report` family M=1 vs M=8 limit fix, clean-`venv` `pyproject.toml` packaging fix, Vision sidecar fixes, and OpenMP-free `yskn_inkling2.dll`.

## [v0.7.0] — December 6, 2026

[Release](https://github.com/yasakani-dev/yasakani/releases/tag/v0.7.0) · [EN](docs/RELEASE_NOTES.md) · [JA](docs/RELEASE_NOTES.ja.md)

Major architecture unification across all 4 model families: unified Python `core/` (12-stage `TurnOrchestrator` FSM, `ModelRegistry`, `families/*`), `models_catalog.json` + `ResourcePlanner`, declarative `cli_common` / `api_common`, zero-cost native core (`src/core/`, `src/prim/`, `src/kv/`, `src/tp/`), cuBLAS-free Inkling-2 (`-DYSKN_BUILD_INK2=ON`), unified `include/yskn_v2_abi.h`, modular `quickstart_src/` bundler, `selfcheck v2`, and 8-gate CPU-only CI (`tools/ci/run_ci.py`).

## [v0.6.7] — December 6, 2026

[Release](https://github.com/yasakani-dev/yasakani/releases/tag/v0.6.7) · [EN](docs/RELEASE_NOTES.md) · [JA](docs/RELEASE_NOTES.ja.md)

Merged `#54`, `#55`, `#57`, `#58`, `#60`, `#61`, `#63`: Anthropic `/v1/messages`, OpenAI `/v1/responses`, server-wide `--seed`, stackable Qwen4 `--steer`, `--suppress-tokens`, pure-`gfx12` RDNA 4 WMMA Qwen4 fast path, V100/RDNA 3 WMMA & `dp4a` upgrades, `-DYSKN_HIP_INK2=ON`, `sm_121` staged H2D, paragraph `LoopGuard`, and 16 GB `--draft auto` / WSL2 PTX safeguards.

## [v0.6.6] — December 6, 2026

[Release](https://github.com/yasakani-dev/yasakani/releases/tag/v0.6.6) · [EN](docs/RELEASE_NOTES.md) · [JA](docs/RELEASE_NOTES.ja.md)

Merged `#51`, `#52`: Qwen4 load-race & split-K determinism fixes, lossless `temperature > 0` DFlash2 speculative sampling, Looped-Qwen4 (`T=1..3`, `--loop-adapter`), 1-click v1→v2 upgrade UI, V100 / AMD ROCm Qwen4 source builds, and DeepSeek Harness `"continue"` hang fix.

## [v0.6.5] — December 5, 2026

[Release](https://github.com/yasakani-dev/yasakani/releases/tag/v0.6.5) · [EN](docs/RELEASE_NOTES.md) · [JA](docs/RELEASE_NOTES.ja.md)

Qwen4-35B-A3B v2 asymmetric-MoE engine (`*-v2.yskn` 4-tier packs on Hugging Face, preserving v1 files), kernel turbo, bit-deterministic QSA Top-K compaction, lossless hybrid N-gram + DFlash2 lookup, and v2 VRAM/context calibration.

## [v0.6.4] — December 5, 2026

[Release](https://github.com/yasakani-dev/yasakani/releases/tag/v0.6.4) · [EN](docs/RELEASE_NOTES.md) · [JA](docs/RELEASE_NOTES.ja.md)

1-click browser download/launch/switching for all four Qwen4-35B-A3B tiers (`<storage>/qwen4_shared/` deduplication), major Web UI / Vision / security fixes, and community PRs `#35`, `#42`, `#43`, `#46`.

## [v0.6.3] — December 5, 2026

[Release](https://github.com/yasakani-dev/yasakani/releases/tag/v0.6.3) · [EN](docs/RELEASE_NOTES.md) · [JA](docs/RELEASE_NOTES.ja.md)

Qwen4-35B-A3B CUDA turbo kernels (+17–47% decode, ~3× prefill on RTX 5090), `--ple-mode mmap` C ABI, Qwen4 DFlash2 default-on, calibrated 16 GB/64K tier planning, and DeepSeek Harness `0.6.3` / runtime fixes.

## [v0.6.2] — December 4, 2026

[Release](https://github.com/yasakani-dev/yasakani/releases/tag/v0.6.2) · [EN](docs/RELEASE_NOTES.md) · [JA](docs/RELEASE_NOTES.ja.md)

Day-0 **Qwen4-35B-A3B** support (`yskn_qwen4.dll`, `YQK4` `.yskn` packs, Host-RAM PLE offload, 4-bit RotG4 KV, on-demand Vision Tower, DFlash2 Q8) and monochrome browser UI refresh.

## [v0.6.1] — December 4, 2026

[Release](https://github.com/yasakani-dev/yasakani/releases/tag/v0.6.1) · [EN](docs/RELEASE_NOTES.md) · [JA](docs/RELEASE_NOTES.ja.md)

Promoted AMD Radeon RDNA 3 / 4 to a full ROCm HIP engine (`-DYSKN_HIP=ON`), merged `#41` (physical 2× V100-SXM2-16GB `TP=2`), fixed `M >= 65` Volta/AMD sync bug, accelerated non-P2P `TP=2` host fallback, and fixed Inkling-2 `tools` HTTP 500.

## [v0.6.0] — December 3, 2026

[Release](https://github.com/yasakani-dev/yasakani/releases/tag/v0.6.0) · [EN](docs/RELEASE_NOTES.md) · [JA](docs/RELEASE_NOTES.ja.md)

Prefill Turbo across RTX 30 / 40 / 50 (Qwen3.8 up to `1.43×`, Inkling-2 `2.04–2.39×`), 2-GPU Tensor Parallelism (`TP=2`, `YSKN_DEVICES=0,1`), native NVIDIA V100 (`sm_70`) source builds, and initial AMD RDNA 3 / 4 HIP core kernels (`src/hip/`).

## [v0.5.2] — December 3, 2026

[Release](https://github.com/yasakani-dev/yasakani/releases/tag/v0.5.2) · [EN](docs/RELEASE_NOTES.md) · [JA](docs/RELEASE_NOTES.ja.md)

Complete zero-terminal browser GUI (`START.cmd` / `./START.sh`), zero-telemetry DeepSeek Harness integration, constrained structured outputs (`response_format`, `tool_choice: "required"`), exact stop pruning, 16 GB Linux safety margin (`#37`), and Prometheus `/metrics`.

## [v0.5.0] — December 2, 2026

[Release](https://github.com/yasakani-dev/yasakani/releases/tag/v0.5.0) · [EN](docs/RELEASE_NOTES.md) · [JA](docs/RELEASE_NOTES.ja.md)

Unified **Qwen3.8-27B**, **Gemma 4 31B**, and **Inkling-2 Mini** onto a single zero-calibration 4-bit **RotG4** (Rotated Gaussian 4-Bit) KV cache across Windows and Linux, cutting Qwen3.8 262K KV VRAM by `-46.8%` with zero model re-download.

## Earlier Releases (v0.1.5 – v0.4.4)

- **v0.4.4** — Looped Qwen3.8-27B (`T=2 / T=3`) native integration and one-click UI switching.
- **v0.4.3** — Experimental **Gemma 4 31B Dense** (3-bit + helper draft model) and cleanroom Linux Inkling-2 drafter tree.
- **v0.4.2** — 16 GB / 24 GB auto-context fix (`#37`), browser UI upgrade, 5-model harness.
- **v0.4.1** — 8.42 GB lightweight Qwen3.8 model and automatic 12 GB VRAM profile.
- **v0.4.0** — Multi-branch speculative look-ahead tree, bit-exact width invariance (2–64 rows), pattern edit copy.
- **v0.3.2 – v0.3.5** — Inkling-2 Mini support, still-image Vision, fast path, and prompt-reading upgrades.
- **v0.1.5 – v0.2.1** — 64-token wide edit-copy passes, max-quality model, automatic updates, and early RTX benchmarks.

See [docs/RELEASE_NOTES.md](docs/RELEASE_NOTES.md) and [docs/RELEASE_NOTES.ja.md](docs/RELEASE_NOTES.ja.md) for full details.
