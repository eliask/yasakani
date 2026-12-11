// SPDX-License-Identifier: Apache-2.0
// Host-only check of the split attention snapshot row selection. No GPU runtime is needed.
#include "q4_kernels.cuh"

#include <array>
#include <cstdio>

using yskn_q4::Q4QsaRingSnapshot;
using yskn_q4::Q4RotG4Layer;

int main() {
  constexpr int ring = Q4RotG4Layer::kRing;
  static_assert(ring == 512);

  // Row 15 is valid for M16, even though M8 on RDNA4 also allocates 16 rows per layer.
  static_assert(Q4QsaRingSnapshot::row_for_key(16, 513, 0, 16) == 15);
  static_assert(Q4QsaRingSnapshot::row_for_key(16, 513, 0, 8) == -1);
  static_assert(Q4QsaRingSnapshot::row_for_key(16, 521, 0, 8) == 7);
  static_assert(Q4QsaRingSnapshot::row_for_key(16, 521, 7, 8) == -1);

  for (const int T : {8, 16}) {
    for (int pos0 = 500; pos0 <= 1030; ++pos0) {
      std::array<int, ring> serial_tags{};
      for (int kp = 0; kp < pos0; ++kp) serial_tags[kp % ring] = kp + 1;
      auto batch_tags = serial_tags;
      std::array<int, 16> saved_tags{};
      for (int row = 0; row < T; ++row) {
        const int slot = (pos0 + row) % ring;
        saved_tags[row] = serial_tags[slot];
        batch_tags[slot] = pos0 + row + 1;
      }

      for (int row = 0; row < T; ++row) {
        serial_tags[(pos0 + row) % ring] = pos0 + row + 1;
        for (int kp = Q4RotG4Layer::kSinks; kp <= pos0 + row; ++kp) {
          const int saved_row = Q4QsaRingSnapshot::row_for_key(kp, pos0, row, T);
          const bool exact = (saved_row >= 0 && saved_tags[saved_row] == kp + 1) ||
                             batch_tags[kp % ring] == kp + 1;
          if (exact != (serial_tags[kp % ring] == kp + 1)) {
            std::fprintf(stderr, "M%d at %d, query row %d, key %d selected the wrong representation\n",
                         T, pos0, row, kp);
            return 1;
          }
        }
      }
    }
  }
  std::puts("M8 and M16 snapshot selection matches serial ring residency at both wraps");
}
