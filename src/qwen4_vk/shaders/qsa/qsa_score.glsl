// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Shared by split attention and Clef so both see the same cache values and reduction.
#ifdef QSA_ROTG4
uvec4 rotg4_decode_8_bf16(uint kv_idx, uint lane, bool is_v) {
  uint64_t pk = is_v ? vs_u64[kv_idx] : ks_u64[kv_idx];
  uint svb = uint(pk & uint64_t(0x7FFFu));
  uint rg = uint((pk >> uint(16u + 6u * (lane >> 2u))) & uint64_t(63u));
  if (svb == 0u || rg == 0u) return uvec4(0u);
  float gsc = q4_mul(bf16_to_f32(svb), q4_mul(float(rg), (1.0 / 63.0)));
  uint mode = uint((pk >> 15u) & uint64_t(1u));
  uint b4 = is_v ? vp_u32[kv_idx * 32u + lane] : kp_u32[kv_idx * 32u + lane];

  uint c0 = (b4       ) & 15u, c1 = (b4 >>  4u) & 15u;
  uint c2 = (b4 >>  8u) & 15u, c3 = (b4 >> 12u) & 15u;
  uint c4 = (b4 >> 16u) & 15u, c5 = (b4 >> 20u) & 15u;
  uint c6 = (b4 >> 24u) & 15u, c7 = (b4 >> 28u) & 15u;

  float v0 = q4_mul((mode != 0u) ? R4_M4[c0] : R4_G4[c0], gsc);
  float v1 = q4_mul((mode != 0u) ? R4_M4[c1] : R4_G4[c1], gsc);
  float v2 = q4_mul((mode != 0u) ? R4_M4[c2] : R4_G4[c2], gsc);
  float v3 = q4_mul((mode != 0u) ? R4_M4[c3] : R4_G4[c3], gsc);
  float v4 = q4_mul((mode != 0u) ? R4_M4[c4] : R4_G4[c4], gsc);
  float v5 = q4_mul((mode != 0u) ? R4_M4[c5] : R4_G4[c5], gsc);
  float v6 = q4_mul((mode != 0u) ? R4_M4[c6] : R4_G4[c6], gsc);
  float v7 = q4_mul((mode != 0u) ? R4_M4[c7] : R4_G4[c7], gsc);

  return uvec4(pack_bf16x2(v0, v1), pack_bf16x2(v2, v3), pack_bf16x2(v4, v5), pack_bf16x2(v6, v7));
}

uvec4 fetch_rotg4_u4(uint kvh, int kp, uint lane, bool is_v) {
  if (kp < 16) {
    uint idx = (kvh * 16u + uint(kp)) * 32u + lane;
    return is_v ? vsink_u4[idx] : ksink_u4[idx];
  }
  uint rslot = uint(kp) & 511u;
  if (rtag[rslot] == kp + 1) {
    uint idx = (kvh * 512u + rslot) * 32u + lane;
    return is_v ? vring_u4[idx] : kring_u4[idx];
  }
  return rotg4_decode_8_bf16(kvh * uint(pc.max_ctx) + uint(kp), lane, is_v);
}
#endif

float dot_u4_q(uvec4 kv, float q0, float q1, float q2, float q3, float q4, float q5, float q6, float q7) {
  vec2 a0 = unpack_bf16x2(kv.x);
  vec2 a1 = unpack_bf16x2(kv.y);
  vec2 a2 = unpack_bf16x2(kv.z);
  vec2 a3 = unpack_bf16x2(kv.w);
  float d = fma(a0.x, q0, fma(a0.y, q1, fma(a1.x, q2, fma(a1.y, q3,
            fma(a2.x, q4, fma(a2.y, q5, fma(a3.x, q6, a3.y * q7)))))));
  return q4_subgroup_sum(d) * Q4_INV_SQRT256;
}
