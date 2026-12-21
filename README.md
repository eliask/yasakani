# Yasakani — independent fixes and experiments

This fork collects contributions to [Yasakani](https://github.com/yasakani-dev/yasakani). For installation, models and releases, start with the [upstream README](https://github.com/yasakani-dev/yasakani#readme). The code on this fork’s `main` is an [older integration preview](https://github.com/eliask/yasakani/commit/7955f49). Use the linked branches to try the experiments below.

## Under review

[#136 · Causal QSA prefill](https://github.com/yasakani-dev/yasakani/pull/136) preserves the history each query needs when a prefill chunk wraps the 512-slot ring. For example, position 528 can evict key 16 while query 527 still needs it. The CUDA fixture checks selected indices, fetched KV and attention outputs for matching dispatch. Full-model predictions can still vary with chunking.

## Merged upstream

| Release | Contributions |
| --- | --- |
| [v0.7.4](https://github.com/yasakani-dev/yasakani/tree/v0.7.4) | [Quickstart notification tests](https://github.com/yasakani-dev/yasakani/pull/86) · [SystemOne image argument](https://github.com/yasakani-dev/yasakani/pull/87) · [PLE shared-memory barriers](https://github.com/yasakani-dev/yasakani/pull/88) · [generic FP32 argmax ordering](https://github.com/yasakani-dev/yasakani/pull/89) · [Qwen4 differential diagnostics](https://github.com/yasakani-dev/yasakani/pull/90) |
| [v0.7.5](https://github.com/yasakani-dev/yasakani/tree/v0.7.5) | [Engine35 cleanup on failed open and normal close](https://github.com/yasakani-dev/yasakani/pull/91) |
| [v0.7.6](https://github.com/yasakani-dev/yasakani/tree/v0.7.6) | [Causal RotG4 ring](https://github.com/yasakani-dev/yasakani/pull/111) · [LNORD differential oracle](https://github.com/yasakani-dev/yasakani/pull/112) · [Per-stream GDN scratch](https://github.com/yasakani-dev/yasakani/pull/113) · [Request-local prefill cancellation](https://github.com/yasakani-dev/yasakani/pull/114) |
| [v0.7.7](https://github.com/yasakani-dev/yasakani/tree/v0.7.7) | [Frontier logit validity across rollback and restore](https://github.com/yasakani-dev/yasakani/pull/115) · [Per-row dense/sparse QSA boundary](https://github.com/yasakani-dev/yasakani/pull/118) |
| [v0.7.8](https://github.com/yasakani-dev/yasakani/tree/v0.7.8) | [Opt-in CUDA GDN prefill tail alignment](https://github.com/yasakani-dev/yasakani/pull/119) · [GPU selected logits and top-k](https://github.com/yasakani-dev/yasakani/pull/137) |

Upstream also addressed conversation recovery in [#84](https://github.com/yasakani-dev/yasakani/pull/84) and made committed-turn substitution opt-in in [#85](https://github.com/yasakani-dev/yasakani/pull/85). The earlier [state synchronization](https://github.com/eliask/yasakani/compare/0f75029...qwen4-python-native-state-sync) and [parent binding](https://github.com/eliask/yasakani/compare/0f75029...committed-turn-cache-parent-binding) branches document the related work on v0.7.3.

## Experiments

### [Qwen4 checkpoint diagnostics](https://github.com/eliask/yasakani/compare/8e993b1...qwen4-checkpoint-diagnostics)

What state did each path commit? On the [diagnostic branch](https://github.com/eliask/yasakani/tree/qwen4-checkpoint-diagnostics), run `PYTHONPATH=python uv run --no-project --with numpy python -m yasakani.qwen4_state_diff --help` from the repository root. The tool compares each checkpoint with eager serial decode, then feeds every path the same next token and compares logits.

On an RTX 5090 with the stock v0.7.8 engine, I used the [qualification tokens](https://github.com/yasakani-dev/yasakani/blob/8e993b1/bench/qwen4_qualification/tokens.json) with prefixes of 60, 252, 508 and 2,044 tokens and suffixes of 8 and 33 tokens. Serial replay after restore matched byte for byte in all eight cases. Verification and prefill both changed checkpoint bytes and continuation logits in all eight. The top prediction still agreed with serial in six cases for verification and seven for single-call prefill.

### [Numerical consistency](https://github.com/yasakani-dev/yasakani/discussions/93)

Different reduction orders can change a close routing decision. These experiments compare batched execution against single-row decode (M=1). Component agreement alone cannot establish full-model equivalence or a throughput gain.

| Diff | Mechanism | Evidence and limits |
| --- | --- | --- |
| [Short-row LNORD router](https://github.com/eliask/yasakani/compare/bd3bec0...exact-m1-short-row-lnord-router) | Accumulate each row in M=1 order and retain grouped expert dispatch. | Router parity for widths 1–8 with programmatic dependent launch (PDL) off and on. |
| [Q8 shared expert](https://github.com/eliask/yasakani/compare/bd3bec0...exact-m1-q8-shared-expert) | Share weight loads across rows while preserving each row’s FP32 reduction order. | Serial parity for widths 1–8 with PDL and sigmoid gating independently off and on. |
| [HC dependency ordering](https://github.com/eliask/yasakani/compare/0f75029...qwen4-hc-pdl-ordering) | Move mutable activation reads after the PDL wait. | Defensive ordering change. No production race reproduced. |
| [Dense, HC and vocabulary head](https://github.com/eliask/yasakani/compare/bd3bec0...exact-m1-dense-hc-head) | Use decode-style arithmetic across short batches. | Diagnostic reference. An earlier [implementation](https://github.com/eliask/yasakani/commit/6940019) reduced full-vocabulary M8 verification throughput by 28–36% in a fixed-input test. |

On the v0.7.5 fixture, the [oracle](https://github.com/yasakani-dev/yasakani/pull/112) found five differing comparisons on stock, three with only the router change, two with only the shared-expert change and zero with both. This held with PDL masks 0 and 24. For each changed path the test used the corresponding [router layout and shared-expert launcher](https://github.com/eliask/yasakani/commit/ba9e487). These counts measure arithmetic agreement on fixed inputs.

On v0.7.5 these counts measure agreement within the batch, before the forced continuation used above. On the [fixed token sequence](https://github.com/yasakani-dev/yasakani/blob/bd3bec0/bench/qwen4_qualification/tokens.json), eight-row verification matched serial decoding on the following rows. The counts held across three repetitions with PDL disabled and enabled on an RTX 5090 (Q8 head, PLE8 mmap).

| Prefix length | Stock | Router only | Shared expert only | Both |
| --- | ---: | ---: | ---: | ---: |
| 508 | 7/8 | 8/8 | 6/8 | 8/8 |
| 2,044 | 6/8 | 5/8 | 7/8 | 5/8 |

Device argmax agreed with the separately materialized logits in every case. These two batches illustrate why component parity alone cannot justify a default change.

### Other experiments

- [Ring geometry](https://github.com/eliask/yasakani/compare/0f75029...centralize-ring-geometry) shares the 512-slot geometry and guards the v3 state layout.
- [Sparse logit bias](https://github.com/eliask/yasakani/compare/0f75029...gpu-sparse-logit-bias) adjusts scores on the GPU. The [upstream readout API](https://github.com/yasakani-dev/yasakani/pull/137) returns raw scores.

## Reproducing the checks

On a CUDA checkout of the corresponding topic, configure with `cmake -S . -B build -DYSKN_WITH_QWEN4=ON`, then build the desired target with `cmake --build build --target <target>`. The PRs above include the exact SM 120 build commands.

| Topic | Executables relative to the build directory |
| --- | --- |
| Ring and boundary | `test_q4_qsa_ring_snapshot`, `test_q4_qsa_ring_cuda`, plus `test_q4_qsa_boundary_cuda` in v0.7.7 and later |
| Causal prefill | `test_q4_qsa_causal`, `test_q4_qsa_prefill_cuda` |
| Compact scores | `test_q4_logit_readout_args`, `test_q4_logit_readout` |
| LNORD oracle | `test_q4_lnord_reference`, `test_q4_lnord_differential` |
| Router and shared expert | `bin/test_q4_moe_router_parity`, `bin/test_q4_shared_expert_parity` on their respective branches |
| GDN | `YSKN_VOLTA_PATH=1 ./test_q4_gdn_concurrent_scratch` exercises the portable implementation on the RTX 5090 |

The [full-model fixture and DFlash2 driver](https://github.com/yasakani-dev/yasakani/tree/bd3bec0/bench/qwen4_qualification) exercise a different question — whether verification and committed continuation agree with serial decoding. CUDA results here do not establish HIP or Vulkan parity.

## Historical integrations

The [attention integration](https://github.com/eliask/yasakani/compare/648f8b7...causal-qsa-prefill-integration) and [LNORD integration](https://github.com/eliask/yasakani/compare/0f75029...lnord-parity-integration) combine changes for testing. The [combined experiment](https://github.com/eliask/yasakani/compare/7955f49...88f9417) measured agreement on one RTX 5090 fixture. These results belong to the two commits shown.

| Agreement with serial decode | Preview `7955f49` | Combined `88f9417` |
| --- | ---: | ---: |
| Device argmax, 512 wrap | 15/16 | 16/16 |
| Device argmax, 2,048 wrap | 12/16 | 15/16 |
| Short-commit continuation, 512 wrap | 4/7 | 7/7 |
| Short-commit continuation, 2,048 wrap | 0/7 | 5/7 |

The longer wrap still had disagreements. Free generation can change the tokens being timed, so implementation costs require replaying identical inputs.
