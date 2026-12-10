// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#ifndef YSKN_Q4_QSA_RING_H
#define YSKN_Q4_QSA_RING_H

// Exact BF16 QSA ring shared by the native backends and Vulkan shaders.
#define YSKN_Q4_QSA_RING_SLOTS 512

#ifdef __cplusplus
namespace yskn_q4::qsa_ring {
inline constexpr int kRing = YSKN_Q4_QSA_RING_SLOTS;
inline constexpr int kRingMask = kRing - 1;
static_assert(kRing > 0 && (kRing & kRingMask) == 0, "QSA ring size must be a power of two");
}  // namespace yskn_q4::qsa_ring
#else
const uint kRing = uint(YSKN_Q4_QSA_RING_SLOTS);
const uint kRingMask = kRing - 1u;
#endif

#undef YSKN_Q4_QSA_RING_SLOTS
#endif
