# Yasakani — independent fixes and experiments

This fork collects contributions to [Yasakani](https://github.com/yasakani-dev/yasakani). For installation, models and releases, start with the [upstream README](https://github.com/yasakani-dev/yasakani#readme). The code on this fork’s `main` is an [older integration preview](https://github.com/eliask/yasakani/commit/7955f49). Each topic below links to its own review diff.

## Under review

| Upstream PR | What it changes | Evidence on an RTX 5090 |
| --- | --- | --- |
| [#111 · Causal RotG4 ring](https://github.com/yasakani-dev/yasakani/pull/111) · [diff](https://github.com/eliask/yasakani/compare/bd3bec0...m8-causal-ring-view) | An early verification query can lose an exact BF16 key/value pair when a later row overwrites its ring slot. Read the position-tagged rollback snapshot for those rows. | All 24 [CUDA cases](https://github.com/eliask/yasakani/blob/ae8233c/src/qwen4/tests/test_q4_qsa_ring_cuda.cu) matched serial attention. Disabling snapshot reads changed every case. Zero queries primarily test value residency. |
| [#112 · LNORD differential oracle](https://github.com/yasakani-dev/yasakani/pull/112) · [diff](https://github.com/eliask/yasakani/compare/bd3bec0...lnord-differential-oracle) | Compare eight serial calls with one eight-row call. Freeze routes to isolate expert arithmetic from expert selection. | The [opt-in diagnostic](https://github.com/eliask/yasakani/blob/46b3b43/src/qwen4/tests/test_q4_lnord_differential.cpp) exits with status 1 on stock arithmetic. Five comparisons differ in routing and shared projections. The CPU reference and frozen-route expert checks pass. |

## Merged upstream

| Release | Contributions |
| --- | --- |
| [v0.7.4](https://github.com/yasakani-dev/yasakani/tree/v0.7.4) | [Quickstart notification tests](https://github.com/yasakani-dev/yasakani/pull/86) · [SystemOne image argument](https://github.com/yasakani-dev/yasakani/pull/87) · [PLE shared-memory barriers](https://github.com/yasakani-dev/yasakani/pull/88) · [generic FP32 argmax ordering](https://github.com/yasakani-dev/yasakani/pull/89) · [Qwen4 differential diagnostics](https://github.com/yasakani-dev/yasakani/pull/90) |
| [v0.7.5](https://github.com/yasakani-dev/yasakani/tree/v0.7.5) | [Engine35 cleanup on failed open and normal close](https://github.com/yasakani-dev/yasakani/pull/91) |

Upstream also addressed conversation recovery in [#84](https://github.com/yasakani-dev/yasakani/pull/84) and made committed-turn substitution opt-in in [#85](https://github.com/yasakani-dev/yasakani/pull/85). The earlier [state synchronization](https://github.com/eliask/yasakani/compare/0f75029...qwen4-python-native-state-sync) and [parent binding](https://github.com/eliask/yasakani/compare/0f75029...committed-turn-cache-parent-binding) branches document the related work on v0.7.3.

## Active work

### [Causal attention](https://github.com/yasakani-dev/yasakani/discussions/92)

Each query should see the same history and attention mode it would have seen during serial decoding.

| Incremental diff | Problem and approach | Coverage |
| --- | --- | --- |
| [Per-row dense/sparse boundary](https://github.com/eliask/yasakani/compare/m8-causal-ring-view...qsa-per-row-dense-sparse-boundary) | Builds on #111. Prepare indices for the batch, then use them only from zero-based query 2051 onward. | The [boundary fixture](https://github.com/eliask/yasakani/blob/4fa4361/src/qwen4/tests/test_q4_qsa_boundary_cuda.cu) went from 48 wrong rows out of 180 on the ring-only build to zero. |
| [Causal prefill](https://github.com/eliask/yasakani/compare/bd3bec0...prefill-qsa-causal-view) | Preserve evicted entries for queries earlier in a prefill chunk. | Frozen-input checks cover selected indices, fetched bytes and attention outputs. This standalone variant also changes short-prefill dispatch. |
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
| [GDN scratch ownership](https://github.com/eliask/yasakani/compare/bd3bec0...q4-gdn-per-stream-scratch) | Concurrent streams can overwrite shared scratch. Bind a four-chunk workspace to each eligible portable fallback stream (10 MiB). The accelerated path already owns its workspace. Concurrent 257- and 321-token prefills matched serial output and state before and after CUDA context reset. |
| [Request-local cancellation](https://github.com/eliask/yasakani/compare/bd3bec0...local-prefill-cancellation) | Build on [#81](https://github.com/yasakani-dev/yasakani/pull/81) to associate interruption with the active request and keep capacity refusals local. Two RTX 5090 loopback runs served overlapping requests and recovered after solo and overlapping disconnects. |
| [Frontier logit validity](https://github.com/eliask/yasakani/compare/bd3bec0...frontier-logit-validity) | Reject stale scores after rollback and preserve availability across restore. An unavailable read leaves a valid conversation reusable. The instance-local v3 header uses a reserved word to record unavailable scores. |
| [Raw selected logits and top-k](https://github.com/eliask/yasakani/compare/frontier-logit-validity...gpu-selected-logits-and-topk) | Return only requested scores or ranked candidates. After a 2,044-token prefill, median RTX 5090 read time was 94 µs for two scores, 138 µs for top eight and 251 µs for the full row (100 samples each). The engine still computes the full head. |
| [Sparse logit bias](https://github.com/eliask/yasakani/compare/0f75029...gpu-sparse-logit-bias) | Apply token policy on the GPU. Adjusted scores need a distinct contract from raw model scores. |

## Reproducing the checks

On a CUDA checkout of the corresponding topic, configure with `cmake -S . -B build -DYSKN_WITH_QWEN4=ON`, then build the desired target with `cmake --build build --target <target>`. The PRs above include the exact SM 120 build commands.

| Topic | Executables relative to the build directory |
| --- | --- |
| Ring and boundary | `test_q4_qsa_ring_snapshot`, `test_q4_qsa_ring_cuda`, plus `test_q4_qsa_boundary_cuda` on the boundary branch |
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
