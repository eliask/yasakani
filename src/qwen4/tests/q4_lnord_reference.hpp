// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace lnord_test {

constexpr int group = 512;
constexpr int sequence = 256;
constexpr int lut_size = 4096;
constexpr int top_k = 8;
constexpr int experts = 256;
constexpr int hidden = 2048;
constexpr int inner = 512;

inline void check(bool valid, const char* message) {
  if (!valid) throw std::runtime_error(message);
}

inline uint32_t bits(float x) {
  uint32_t word;
  std::memcpy(&word, &x, sizeof(word));
  return word;
}

// Materialize each FP32 result so contraction cannot change either fold.
inline float add(float x, float y) {
  volatile float rounded = x + y;
  return rounded;
}

inline float mul(float x, float y) {
  volatile float rounded = x * y;
  return rounded;
}

inline int signed_byte(unsigned x) {
  return int(x & 127) - int(x & 128);
}

struct PackedMatrix {
  int k, rows, cols;
  std::vector<uint32_t> words;

  PackedMatrix(int k, int rows, int cols, int count)
      : k(k), rows(rows), cols(cols), words(size_t(count) * rows * (cols / 2) * k / 32) {}

  // Physical layout [expert, row tile, group, sequence, uint4 plane, lane, word].
  size_t word_index(int expert, int row, int col, int word) const {
    const int lane = (row % 8) * 4 + (col % sequence) / 64;
    const int lane_word = ((row % 16) / 8) * k + word;
    const size_t tile = size_t(expert) * (rows / 16) + row / 16;
    const size_t block = tile * (cols / sequence) + col / sequence;
    return ((block * (k / 2) + lane_word / 4) * 32 + lane) * 4 + lane_word % 4;
  }

  // Pack one symbol per pair of columns. Each lane holds 32 consecutive symbols.
  void pack(int expert, int row, const uint8_t* symbols) {
    for (int col = 0; col < cols; col += 64) {
      uint64_t lane = 0;
      int pending = 0;
      int word = 0;
      for (int j = 0; j < 32; ++j) {
        lane |= uint64_t(symbols[col / 2 + j]) << pending;
        pending += k;
        if (pending >= 32) {
          words[word_index(expert, row, col, word++)] = uint32_t(lane);
          lane >>= 32;
          pending -= 32;
        }
      }
    }
  }

  unsigned symbol(int expert, int row, int col) const {
    const int bit = (col % 64) / 2 * k;
    const int shift = bit % 32;
    unsigned value = words[word_index(expert, row, col, bit / 32)] >> shift;
    if (shift + k > 32) value |= words[word_index(expert, row, col, bit / 32 + 1)] << (32 - shift);
    return value & ((1u << k) - 1);
  }

  // The 12-bit state carries across lanes and resets for every 256 columns.
  void decode_sequence(int expert, int row, int start, const uint16_t* lut, int8_t* out) const {
    unsigned state = 0;
    for (int col = start; col < start + sequence; col += 2) {
      state = (state >> k) | (symbol(expert, row, col) << (12 - k));
      const unsigned pair = lut[state];
      *out++ = int8_t(signed_byte(pair));
      *out++ = int8_t(signed_byte(pair >> 8));
    }
  }

  int dot(int expert, int row, int channel, const uint16_t* lut, const int8_t* qx) const {
    int sum = 0;
    for (int start = channel; start < channel + group; start += sequence) {
      int8_t decoded[sequence];
      decode_sequence(expert, row, start, lut, decoded);
      for (int j = 0; j < sequence; ++j) sum += int(decoded[j]) * int(qx[start - channel + j]);
    }
    return sum;
  }
};

inline float w13_fold(const std::array<int, 4>& dots, const float* alpha, float tau) {
  const float lo = add(add(0.0f, mul(alpha[0], float(dots[0]))), mul(alpha[1], float(dots[1])));
  const float hi = add(add(0.0f, mul(alpha[2], float(dots[2]))), mul(alpha[3], float(dots[3])));
  return mul(add(lo, hi), tau);
}

inline float w2_fold(int dot, float alpha, float tau, float weight) {
  return mul(add(0.0f, mul(alpha, float(dot))), mul(tau, weight));
}

// Takes scores before any host softmax. Equal scores prefer the lower expert ID.
inline std::array<uint32_t, top_k + 1> ranked_routes(const float* scores) {
  check(std::all_of(scores, scores + experts, [](float score) { return std::isfinite(score); }),
        "nonfinite router scores");
  std::array<uint32_t, experts> sorted{};
  std::iota(sorted.begin(), sorted.end(), 0u);
  std::partial_sort(sorted.begin(), sorted.begin() + top_k + 1, sorted.end(),
                    [scores](uint32_t a, uint32_t b) {
                      return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
                    });
  std::array<uint32_t, top_k + 1> result{};
  std::copy_n(sorted.begin(), result.size(), result.begin());
  return result;
}

inline bool matches_routes(const uint32_t* ids, const std::array<uint32_t, top_k + 1>& ranked) {
  return std::equal(ids, ids + top_k, ranked.begin());
}

inline int slot_index(int token, int rank, int slots) {
  return token * slots + rank;
}

// pair_out is in original token and top-k order, with an optional ninth slot for HC.
inline float combine(const float* pair_out, int token, int channel, int channels, int slots, bool hc) {
  const float* row = pair_out + size_t(slot_index(token, 0, slots)) * channels + channel;
  if (!hc) {
    float sum = 0.0f;
    for (int s = 0; s < top_k; ++s) sum = add(sum, row[s * channels]);
    return sum;
  }
  float pair0 = add(row[0], row[channels]);
  if (slots == 9) pair0 = add(pair0, row[8 * channels]);
  const float pair1 = add(row[2 * channels], row[3 * channels]);
  const float pair2 = add(row[4 * channels], row[5 * channels]);
  const float pair3 = add(row[6 * channels], row[7 * channels]);
  return add(add(pair0, pair1), add(pair2, pair3));
}

inline void inverse_rotation(float* row, const int8_t* signs) {
  for (int start = 0; start < hidden; start += group) {
    float* x = row + start;
    for (int step = 1; step < group; step *= 2) {
      for (int base = 0; base < group; base += 2 * step) {
        for (int j = base; j < base + step; ++j) {
          const float a = x[j], b = x[j + step];
          x[j] = add(a, b);
          x[j + step] = add(a, -b);
        }
      }
    }
    for (int j = 0; j < group; ++j)
      x[j] = mul(mul(x[j], 0.044194173824159216f), float(signs[start + j]));
  }
}

}  // namespace lnord_test
