// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace yskn_q4 {

constexpr int kQsaSinks = 16;
constexpr int kQsaRing = 512;
constexpr int kQsaSelectedKeys = 2051;

#if defined(__CUDACC__) || defined(__HIPCC__)
#define Q4_QSA_HD __host__ __device__
#else
#define Q4_QSA_HD
#endif

// A zero-based position sees pos + 1 tokens, including the current token.
Q4_QSA_HD constexpr bool q4_qsa_is_sparse(int pos) {
  return pos >= kQsaSelectedKeys;
}

static_assert(!q4_qsa_is_sparse(2050));
static_assert(q4_qsa_is_sparse(2051));
static_assert(q4_qsa_is_sparse(2052));

// Slot t saves the key evicted by the write at pos0 + t.
Q4_QSA_HD constexpr int qsa_eviction_slot(int pos0, int end, int pos, int key) {
  if (key < kQsaSinks || key > pos) return -1;
  const int eviction = key + kQsaRing;
  return eviction > pos && eviction < end ? eviction - pos0 : -1;
}

Q4_QSA_HD constexpr bool qsa_ring_tag_matches(int tag, int key) {
  return tag == key + 1;
}

Q4_QSA_HD constexpr int qsa_complete_groups(int pos) {
  return (pos + 1) / 4;
}

Q4_QSA_HD constexpr int qsa_tail_key(int pos, int tail_slot) {
  const int key = qsa_complete_groups(pos) * 4 + tail_slot;
  return key <= pos ? key : -1;
}

#undef Q4_QSA_HD

}  // namespace yskn_q4
