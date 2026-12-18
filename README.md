# Yasakani — independent fixes and experiments

This fork collects contributions to [Yasakani](https://github.com/yasakani-dev/yasakani). For installation, models and releases, start with the [upstream README](https://github.com/yasakani-dev/yasakani#readme). The code on this fork’s `main` is an [older integration preview](https://github.com/eliask/yasakani/commit/7955f49). Each topic below links to its own review diff.

## Under review

[#115 · Frontier logit validity](https://github.com/yasakani-dev/yasakani/pull/115) tracks whether scores belong to the current conversation position. After rollback, a conversation can still be reused even when the next-token scores are unavailable. The instance-local v3 header records that distinction across restore.

## Merged upstream

| Release | Contributions |
| --- | --- |
| [v0.7.4](https://github.com/yasakani-dev/yasakani/tree/v0.7.4) | [Quickstart notification tests](https://github.com/yasakani-dev/yasakani/pull/86) · [SystemOne image argument](https://github.com/yasakani-dev/yasakani/pull/87) · [PLE shared-memory barriers](https://github.com/yasakani-dev/yasakani/pull/88) · [generic FP32 argmax ordering](https://github.com/yasakani-dev/yasakani/pull/89) · [Qwen4 differential diagnostics](https://github.com/yasakani-dev/yasakani/pull/90) |
| [v0.7.5](https://github.com/yasakani-dev/yasakani/tree/v0.7.5) | [Engine35 cleanup on failed open and normal close](https://github.com/yasakani-dev/yasakani/pull/91) |
| [v0.7.6](https://github.com/yasakani-dev/yasakani/tree/v0.7.6) | [Causal RotG4 ring](https://github.com/yasakani-dev/yasakani/pull/111) · [LNORD differential oracle](https://github.com/yasakani-dev/yasakani/pull/112) · [Per-stream GDN scratch](https://github.com/yasakani-dev/yasakani/pull/113) · [Request-local prefill cancellation](https://github.com/yasakani-dev/yasakani/pull/114) |

Upstream also addressed conversation recovery in [#84](https://github.com/yasakani-dev/yasakani/pull/84) and made committed-turn substitution opt-in in [#85](https://github.com/yasakani-dev/yasakani/pull/85). The earlier [state synchronization](https://github.com/eliask/yasakani/compare/0f75029...qwen4-python-native-state-sync) and [parent binding](https://github.com/eliask/yasakani/compare/0f75029...committed-turn-cache-parent-binding) branches document the related work on v0.7.3.

## Active work

### [Causal attention](https://github.com/yasakani-dev/yasakani/discussions/92)

Each query should see the same history and attention mode it would have seen during serial decoding.

| Incremental diff | Problem and approach | Coverage |
| --- | --- | --- |
| [Per-row dense/sparse boundary](https://github.com/eliask/yasakani/compare/f599f2b...qsa-per-row-dense-sparse-boundary) | Builds on #111. Prepare indices for the batch, then use them only from zero-based query 2051 onward. | The [boundary fixture](https://github.com/eliask/yasakani/blob/cf68f44/src/qwen4/tests/test_q4_qsa_boundary_cuda.cu) went from 48 wrong rows out of 180 on stock v0.7.6 to zero. |
| [Causal prefill](https://github.com/eliask/yasakani/compare/qsa-per-row-dense-sparse-boundary...prefill-qsa-causal-view) | Preserve evicted entries for queries earlier in a prefill chunk. | The CUDA fixture checks selected indices, fetched KV and attention outputs for matching dispatch. Short-prefill dispatch stays unchanged. Full-model predictions can still vary with chunking. |
| [Ring geometry](https://github.com/eliask/yasakani/compare/0f75029...centralize-ring-geometry) | Share the 512-slot geometry and guard the v3 state layout. | Maintenance experiment with the existing capacity. |

### [Numerical consistency](https://github.com/yasakani-dev/yasakani/discussions/93)

Different reduction orders can change a close routing decision. These experiments compare batched execution against single-row decode (M=1). Component agreement alone cannot establish full-model equivalence or a throughput gain.

| Diff | Mechanism | Evidence and limits |
| --- | --- | --- |
| [Short-row LNORD router](https://github.com/eliask/yasakani/compare/bd3bec0...exact-m1-short-row-lnord-router) | Accumulate each row in M=1 order and retain grouped expert dispatch. | Router parity for widths 1–8 with programmatic dependent launch (PDL) off and on. |
| [Q8 shared expert](https://github.com/eliask/yasakani/compare/bd3bec0...exact-m1-q8-shared-expert) | Share weight loads across rows while preserving each row’s FP32 reduction order. | Serial parity for widths 1–8 with PDL and sigmoid gating independently off and on. |
| [HC dependency ordering](https://github.com/eliask/yasakani/compare/0f75029...qwen4-hc-pdl-ordering) | Move mutable activation reads after the PDL wait. | Defensive ordering change. No production race reproduced. |
| [Dense, HC and vocabulary head](https://github.com/eliask/yasakani/compare/bd3bec0...exact-m1-dense-hc-head) | Use decode-style arithmetic across short batches. | Diagnostic reference. An earlier [implementation](https://github.com/eliask/yasakani/commit/6940019) reduced full-vocabulary M8 verification throughput by 28–36% in a fixed-input test. |

On the v0.7.5 fixture, the [oracle](https://github.com/yasakani-dev/yasakani/pull/112) found five differing comparisons on stock, three with only the router change, two with only the shared-expert change and zero with both. This held with PDL masks 0 and 24. For each changed path the test used the corresponding [router layout and shared-expert launcher](https://github.com/eliask/yasakani/commit/ba9e487). These counts measure arithmetic agreement on fixed inputs.

Full-model predictions still differ. On the [fixed token sequence](https://github.com/yasakani-dev/yasakani/blob/bd3bec0/bench/qwen4_qualification/tokens.json), eight-row verification matched serial decoding on the following rows. The counts held across three repetitions with PDL disabled and enabled on an RTX 5090 (Q8 head, PLE8 mmap).

| Prefix length | Stock | Router only | Shared expert only | Both |
| --- | ---: | ---: | ---: | ---: |
| 508 | 7/8 | 8/8 | 6/8 | 8/8 |
| 2,044 | 6/8 | 5/8 | 7/8 | 5/8 |

Device argmax agreed with the separately materialized logits in every case. These two batches illustrate why component parity alone cannot justify a default change.

### Runtime and GPU scoring

| Diff | Problem and approach |
| --- | --- |
| [Raw selected logits and top-k](https://github.com/eliask/yasakani/compare/f599f2b...gpu-selected-logits-and-topk) | Includes #115. Return raw scores in caller order or the highest scores with deterministic ties. The engine computes the full head and transfers only the requested results. |
| [Sparse logit bias](https://github.com/eliask/yasakani/compare/0f75029...gpu-sparse-logit-bias) | Apply token policy on the GPU. Adjusted scores need a distinct contract from raw model scores. |

## Reproducing the checks

On a CUDA checkout of the corresponding topic, configure with `cmake -S . -B build -DYSKN_WITH_QWEN4=ON`, then build the desired target with `cmake --build build --target <target>`. The PRs above include the exact SM 120 build commands.

| Topic | Executables relative to the build directory |
| --- | --- |
| Ring and boundary | `test_q4_qsa_ring_snapshot`, `test_q4_qsa_ring_cuda`, plus `test_q4_qsa_boundary_cuda` on the boundary branch |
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
