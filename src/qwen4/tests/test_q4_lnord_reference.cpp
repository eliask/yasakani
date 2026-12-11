// SPDX-License-Identifier: Apache-2.0
#include "q4_lnord_reference.hpp"

#include <cstdio>

using namespace lnord_test;

static void test_packing() {
  // Word digests from tools/convert/lnord_common.py::pack_lno_from_sym.
  const uint32_t expected[] = {0x1fe60dc5, 0x259408d5, 0x5b3b35c5};
  for (int k : {4, 6, 8}) {
    PackedMatrix matrix(k, 32, 1024, 2);
    const auto symbol = [k](int e, int row, int s) {
      return (e * 29 + row * 13 + s * 17 + (s >> 2) * 7) & ((1 << k) - 1);
    };
    uint8_t symbols[512];
    uint16_t lut[lut_size];
    for (int state = 0; state < lut_size; ++state)
      lut[state] = uint16_t((state & 255) | ((state >> 4) << 8));
    for (int e = 0; e < 2; ++e) {
      for (int row = 0; row < matrix.rows; ++row) {
        for (int s = 0; s < 512; ++s) symbols[s] = uint8_t(symbol(e, row, s));
        matrix.pack(e, row, symbols);
        for (int col = 0; col < matrix.cols; col += 2)
          check(matrix.symbol(e, row, col) == symbols[col / 2], "packed symbol roundtrip");
        for (int start = 0; start < matrix.cols; start += sequence) {
          int8_t decoded[sequence];
          matrix.decode_sequence(e, row, start, lut, decoded);
          for (int j = 0; j < sequence / 2; ++j) {
            const int s = start / 2 + j;
            const int previous = j > 0 ? symbols[s - 1] : 0;
            const int previous2 = j > 1 ? symbols[s - 2] : 0;
            const int symbols3 = (symbols[s] << (2 * k)) | (previous << k) | previous2;
            const int state = symbols3 >> (3 * k - 12);
            const int lo = (state % 256 + 128) % 256 - 128;
            const int hi = (state / 16 + 128) % 256 - 128;
            check(decoded[2 * j] == lo && decoded[2 * j + 1] == hi, "signed trellis decode");
          }
        }
      }
    }
    uint32_t digest = 2166136261u;
    for (uint32_t word : matrix.words) digest = (digest ^ word) * 16777619u;
    check(digest == expected[(k - 4) / 2], "converter packing digest");

    // Exercise both ends of a signed INT8 dot, including the maximum magnitude.
    std::array<int8_t, group> qx;
    qx.fill(-128);
    std::fill_n(lut, lut_size, uint16_t(0x8080));
    check(matrix.dot(1, 23, 512, lut, qx.data()) == 8388608, "positive integer dot");
    qx.fill(127);
    check(matrix.dot(1, 23, 512, lut, qx.data()) == -8323072, "negative integer dot");
    std::printf("K%d packed roundtrip, converter layout, trellis decode and signed dots passed\n", k);
  }
}

static void test_folds() {
  constexpr float large = 0x1p24f;
  const std::array<int, 4> dots{1, 1, -1, 1};
  const float alpha[] = {large, 1.0f, large, 0.5f};
  const float correct = w13_fold(dots, alpha, 1.0f);
  check(bits(correct) == 0, "W13 split fold");
  float injected = 0.0f;
  for (int g = 0; g < 4; ++g) injected = add(injected, mul(alpha[g], float(dots[g])));
  check(bits(injected) == bits(0.5f) && bits(injected) != bits(correct), "W13 left-fold mutation");

  const float w2 = w2_fold(-1001, 0.13f, 0.77f, 0.37f);
  check(bits(w2) == 0xc2144bd0, "W2 nested scale rounding");
  check(bits(w2_fold(0, -0.0f, 1.0f, 1.0f)) == 0, "W2 initial positive zero");
  std::puts("W13/W2 FP32 folds passed and detected an injected four-group left fold");
}

static void test_routes() {
  std::array<float, experts> scores{};
  scores.fill(-10.0f);
  for (int i = 0; i < 7; ++i) scores[i] = float(9 - i);
  scores[19] = scores[51] = 1.0f;
  const auto routes = ranked_routes(scores.data());
  const std::array<uint32_t, 9> expected{0, 1, 2, 3, 4, 5, 6, 19, 51};
  check(routes == expected, "route tie ordering");
  auto injected = routes;
  std::swap(injected[7], injected[8]);
  check(matches_routes(routes.data(), expected) && !matches_routes(injected.data(), expected),
        "8th/9th route mutation");
  scores[51] = std::nextafter(1.0f, 2.0f);
  check(ranked_routes(scores.data()) == injected, "near-tied route ordering");
  std::puts("Route ordering passed and detected an injected 8th/9th swap");
}

static void test_combine() {
  constexpr float large = 0x1p24f;
  const float bare[] = {large, 0, 0.5f, 0, -large, 0, 0.5f, 0};
  check(combine(bare, 0, 0, 1, 8, false) == 0.5f, "ordered bare combine");
  check(combine(bare, 0, 0, 1, 8, true) == 0.0f, "HC combine tree");

  const float pairs[] = {
      large, 0, -large, 0, 0, 0, 0, 0, 0.5f,
      1, 2, 3, 4, 5, 6, 7, 8, 64,
  };
  check(combine(pairs, 0, 0, 1, 9, true) == 0.0f, "HC shared addition before final tree");
  const float correct = combine(pairs, 1, 0, 1, 9, true);
  check(correct == 100.0f, "HC second token with shared slot");
  const float injected = combine(pairs + 8, 0, 0, 1, 9, true);
  check(injected == 36.5f && injected != correct, "eight-slot stride mutation");

  std::array<float, hidden> rotated{};
  std::array<int8_t, hidden> signs{};
  signs.fill(-1);
  rotated[group + 1] = 1;
  inverse_rotation(rotated.data(), signs.data());
  for (int c = 0; c < hidden; ++c) {
    const float expected = c / group == 1 ? (c % 2 ? 1 : -1) * 0.044194173824159216f : 0;
    check(rotated[c] == expected, "inverse H512 sign and group");
  }
  std::puts("Bare and HC combine trees passed and detected an injected slot-8 stride error");
}

int main() {
  try {
    test_packing();
    test_folds();
    test_routes();
    test_combine();
    std::puts("LNORD CPU reference checks passed");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "LNORD CPU reference failed: %s\n", e.what());
    return 1;
  }
}
