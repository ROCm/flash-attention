// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Shared implementation for MMA policies whose accumulator layout is "a logical row per lane pair":
//
//   lane l (0..31), h = l / 16, element i (0..7) of FragC holds C(row = l % 16, col = col_of(h, i))
//
// so row r lives entirely in lanes r and r + 16, 8 elements each. Every row operation the online
// softmax needs is then 7 in-lane ops plus one half-wave exchange (swap_halves), and a RowVec is a
// single float per lane (replicated in both lanes of the pair). wmma_gfx11, wmma_gfx12 and simt all
// use this shape (they differ in col_of and in the operand fragments), so the row ops live here.
//
// Derived must provide:  static __device__ int col_of(int h, int i);
//                        static constexpr bool kContigCols;   col_of(h, i) == col_of(h, 0) + i
// With kContigCols the unbounded store_c writes the 8 values of a lane as 16-byte vector stores.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>
#include <type_traits>
#include <utility>

#include "rdna_attn/arch.hpp"
#include "rdna_attn/types.hpp"

namespace rdna_attn::mma::detail {

template <class T, int N>
using vec = T __attribute__((ext_vector_type(N)));
using v8f = vec<float, 8>;

// The 16-bit input types every backend supports.
template <class T>
inline constexpr bool is_supported_input_v = std::is_same_v<T, _Float16> || std::is_same_v<T, __bf16>;

// Operand vector as the WMMA builtins want it: f16 builtins take _Float16 vectors, bf16 builtins take
// i16 vectors carrying the bf16 bits.
template <class T, int N>
__device__ __forceinline__ auto builtin_operand(const vec<T, N>& x) {
  if constexpr (std::is_same_v<T, __bf16>)
    return __builtin_bit_cast(vec<short, N>, x);
  else
    return x;
}

__device__ __forceinline__ int lane_row() { return lane_id() & 15; }
__device__ __forceinline__ int lane_half() { return lane_id() >> 4; }

// Load N elements p[0], p[step], ..., p[(N-1)*step] (a row or column of a tile, "line").
// Contig (step == 1): two 16-byte vector loads per 16 elements; requires 16-byte alignment.
template <int N, bool Contig, class T>
__device__ __forceinline__ T __attribute__((ext_vector_type(N))) load_line(const T* p, int step) {
  using V = T __attribute__((ext_vector_type(N)));
  V x;
  if constexpr (Contig && N % 8 == 0 && sizeof(T) == 2) {
    using V8 = T __attribute__((ext_vector_type(8)));
#pragma unroll
    for (int j = 0; j < N / 8; ++j) {
      V8 y = reinterpret_cast<const V8*>(p)[j];
#pragma unroll
      for (int e = 0; e < 8; ++e) x[8 * j + e] = y[e];
    }
  } else {
#pragma unroll
    for (int j = 0; j < N; ++j) x[j] = p[int64_t(j) * step];
  }
  return x;
}

// Bounded variant: element j is read only if line_ok && j < n_valid, else it is 0.
template <int N, class T>
__device__ __forceinline__ T __attribute__((ext_vector_type(N)))
load_line_bounded(const T* p, int step, bool line_ok, int n_valid) {
  using V = T __attribute__((ext_vector_type(N)));
  V x = {};
  if (line_ok) {
#pragma unroll
    for (int j = 0; j < N; ++j)
      if (j < n_valid) x[j] = p[int64_t(j) * step];
  }
  return x;
}

template <class Derived>
struct RowPerLanePair {
  using AccT = float;
  struct FragC {
    v8f v;
  };
  struct RowVec {
    float v;  // value of row lane_row(), identical in lanes r and r + 16
  };
  struct RowPartial {
    float v;  // this lane's share of row lane_row(): the sum over its own 8 elements (lanes r, r + 16 add up)
  };

  static __device__ __forceinline__ void fill(FragC& c, float x) {
#pragma unroll
    for (int i = 0; i < 8; ++i) c.v[i] = x;
  }

  // ---- elementwise -------------------------------------------------------------------------
  template <class F>
  static __device__ __forceinline__ void for_each(FragC& c, F&& f) {
    const int r = lane_row(), h = lane_half();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float x = c.v[i];  // (vector elements cannot bind to float&)
      f(r, Derived::col_of(h, i), x);
      c.v[i] = x;
    }
  }
  template <int N, class F>
  static __device__ __forceinline__ void for_each(FragC (&c)[N], F&& f) {
    const int r = lane_row(), h = lane_half();
#pragma unroll
    for (int n = 0; n < N; ++n)
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float x = c[n].v[i];
        f(r, 16 * n + Derived::col_of(h, i), x);
        c[n].v[i] = x;
      }
  }
  template <class F>
  static __device__ __forceinline__ void apply_rows(FragC& c, const RowVec& rv, F&& f) {
    for_each(c, [&](int r, int col, float& x) { f(r, col, x, rv.v); });
  }
  template <int N, class F>
  static __device__ __forceinline__ void apply_rows(FragC (&c)[N], const RowVec& rv, F&& f) {
    for_each(c, [&](int r, int col, float& x) { f(r, col, x, rv.v); });
  }
  static __device__ __forceinline__ void scale_rows(FragC& c, const RowVec& rv) {
#pragma unroll
    for (int i = 0; i < 8; ++i) c.v[i] *= rv.v;
  }

  // ---- row reductions: in-lane over 8*N values, then one exchange with lane ^ 16 -------------
  template <int N>
  static __device__ __forceinline__ RowVec row_reduce_max(const FragC (&c)[N]) {
    float m = c[0].v[0];
#pragma unroll
    for (int n = 0; n < N; ++n)
#pragma unroll
      for (int i = 0; i < 8; ++i) m = __builtin_fmaxf(m, c[n].v[i]);
    return {__builtin_fmaxf(m, swap_halves(m))};
  }
  template <int N>
  static __device__ __forceinline__ RowVec row_reduce_sum(const FragC (&c)[N]) {
    float s = 0.f;
#pragma unroll
    for (int n = 0; n < N; ++n)
#pragma unroll
      for (int i = 0; i < 8; ++i) s += c[n].v[i];
    return {s + swap_halves(s)};
  }
  static __device__ __forceinline__ RowVec row_reduce_max(const FragC& c) {
    return row_reduce_max<1>(reinterpret_cast<const FragC(&)[1]>(c));
  }
  static __device__ __forceinline__ RowVec row_reduce_sum(const FragC& c) {
    return row_reduce_sum<1>(reinterpret_cast<const FragC(&)[1]>(c));
  }

  // ---- RowVec algebra --------------------------------------------------------------------------
  static __device__ __forceinline__ RowVec row_fill(float x) { return {x}; }
  template <class F, class... R>
  static __device__ __forceinline__ RowVec row_map(F&& f, const R&... rv) {
    return {f(rv.v...)};
  }
  template <class F>
  static __device__ __forceinline__ void row_for_each(RowVec& rv, F&& f) {
    f(lane_row(), rv.v);
  }
  // ---- RowPartial: per-lane shares of a row sum (accum_to_operand_a_rowsum) ----------------------
  static __device__ __forceinline__ RowPartial row_partial_fill(float x) { return {x}; }
  static __device__ __forceinline__ void row_partial_scale(RowPartial& p, const RowVec& rv) { p.v *= rv.v; }
  static __device__ __forceinline__ RowVec row_partial_total(const RowPartial& p) {
    return {p.v + swap_halves(p.v)};
  }

  // Wave-uniform vote: true iff f(values of row r...) holds for at least one row r of the wave's
  // 16 rows. One v_cmp (into an SGPR mask) + s_cmp; both lanes of a pair hold the same values.
  template <class F, class... R>
  static __device__ __forceinline__ bool row_any(F&& f, const R&... rv) {
    return wave_any(f(rv.v...));
  }

  // ---- stores ----------------------------------------------------------------------------------
  template <class OutT>
  static __device__ __forceinline__ void store_c(OutT* p, int ld, const FragC& c) {
    const int r = lane_row(), h = lane_half();
    if constexpr (Derived::kContigCols && 16 % sizeof(OutT) == 0) {
      // 8 consecutive columns per lane: 16-byte vector stores (p, ld: memory access contract).
      constexpr int kV = 16 / sizeof(OutT);
      using V = vec<OutT, kV>;
      OutT* q = p + int64_t(r) * ld + Derived::col_of(h, 0);
#pragma unroll
      for (int i0 = 0; i0 < 8; i0 += kV) {
        V v;
#pragma unroll
        for (int e = 0; e < kV; ++e) v[e] = static_cast<OutT>(c.v[i0 + e]);
        *reinterpret_cast<V*>(q + i0) = v;
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) p[int64_t(r) * ld + Derived::col_of(h, i)] = static_cast<OutT>(c.v[i]);
    }
  }
  template <class OutT>
  static __device__ __forceinline__ void store_c(OutT* p, int ld, const FragC& c, Extent e) {
    const int r = lane_row(), h = lane_half();
    if (r >= e.rows) return;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int col = Derived::col_of(h, i);
      if (col < e.cols) p[int64_t(r) * ld + col] = static_cast<OutT>(c.v[i]);
    }
  }
  static __device__ __forceinline__ void store_rows(float* p, int stride, const RowVec& rv, int rows) {
    const int r = lane_row();
    if (lane_half() == 0 && r < rows) p[r * stride] = rv.v;
  }
};

#if RDNA_ATTN_BF16_CVT
// (lo, hi) -> packed bf16 pair (lo in bits 0-15), round to nearest even WITHOUT the NaN path (RDNA_ATTN_BF16_CVT=1).
// For u = bits(x): r = u + 0x7fff + bit 16 of u (mod 2^32), bf16 = r >> 16: v_bfe_u32 + v_add3_u32 per value, one
// v_perm_b32 per pair (5 VALU per pair; the static_cast lowering of gfx10-gfx12 also quiets NaN: 13 per pair).
// Result per input class (exhaustive check over all 2^32 floats against the static_cast):
//   - not NaN (finite, +-0, denormals, +-Inf): identical to static_cast<__bf16> (RNE; |x| that rounds past the largest
//     bf16 gives +-Inf, as the cast). P (exp2 output, finite, in [0, 2^15]) is always in this class.
//   - NaN: the payload is rounded (RNE) to 7 bits, not truncated, and the quiet bit is not forced: another NaN (an sNaN
//     stays signalling), +-Inf (mantissa < 2^15, or == 2^15 with bit 16 clear), or a carry into the sign bit
//     (|bits| >= 0x7fff8000: positive NaN -> -0, negative NaN -> +0). static_cast: a quiet NaN, payload truncated.
//     v_exp_f32 quiets a NaN P (only possible with NaN in Q or K) and keeps its payload, so it stays NaN except for
//     the payloads >= 0x7fff8000 / 0xffff8000 (2^16 per sign), which become -0 / +0 and drop out of P·V. With
//     RDNA_ATTN_ROWSUM_ROUNDED=1 or 2 (l sums the rounded P) they drop out of l too: that key is silently ignored and
//     O and LSE come out finite (3: LSE +inf). With the default 0, l is NaN: O = +-0 and LSE = +inf for that row.
// Targets with a native f32 -> bf16 pack (gfx950, gfx1250) keep the cast.
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
#if defined(__gfx950__) || defined(__gfx1250__)
  using v2 = vec<__bf16, 2>;
  return __builtin_bit_cast(uint32_t, v2{static_cast<__bf16>(lo), static_cast<__bf16>(hi)});
#else
  const uint32_t a = __builtin_bit_cast(uint32_t, lo), b = __builtin_bit_cast(uint32_t, hi);
  const uint32_t ra = a + 0x7fffu + ((a >> 16) & 1u);  // v_bfe_u32 + v_add3_u32
  const uint32_t rb = b + 0x7fffu + ((b >> 16) & 1u);
#if defined(__AMDGCN__)
  return __builtin_amdgcn_perm(rb, ra, 0x07060302u);  // bytes 2-3 of ra, then of rb: one v_perm_b32
#else
  return (ra >> 16) | (rb & 0xffff0000u);
#endif
#endif
}
#endif

// Pack an f32 C fragment (8 values) into 4 dwords of T pairs, d[j] = (x[2j], x[2j+1]), rounding to
// nearest even (clang lowers both float -> _Float16 and float -> __bf16 casts as RNE; bf16 on gfx11
// in software, checked by test_mma.py::test_accum_to_operand_a). bf16 with RDNA_ATTN_BF16_CVT=1: pack_bf16x2.
template <class T>
__device__ __forceinline__ void pack2(const v8f& x, uint32_t (&d)[4]) {
#if RDNA_ATTN_BF16_CVT
  if constexpr (std::is_same_v<T, __bf16>) {
#pragma unroll
    for (int j = 0; j < 4; ++j) d[j] = pack_bf16x2(x[2 * j], x[2 * j + 1]);
    return;
  }
#endif
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const vec<T, 2> p = {static_cast<T>(x[2 * j]), static_cast<T>(x[2 * j + 1])};
    d[j] = __builtin_bit_cast(uint32_t, p);
  }
}

// acc + lo + hi of a packed pair of T, *as stored* (the rounded values the A operand carries). gfx11 / gfx12:
// one v_dot2_f32_f16 / v_dot2_f32_bf16 with a ones operand (VOPD-eligible as v_dual_dot2acc_f32_*); products by
// 1 are exact, so the result is the fp32 sum of the two rounded values and acc. Elsewhere: two fp32 adds.
template <class T>
__device__ __forceinline__ float dot2_ones(uint32_t w, float acc) {
#if defined(__GFX11__) || defined(__GFX12__)
  if constexpr (std::is_same_v<T, _Float16>) {
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(vec<_Float16, 2>, w), vec<_Float16, 2>{1, 1}, acc, false);
  } else {
    return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(vec<__bf16, 2>, w), vec<__bf16, 2>{1, 1}, acc,
                                           false);
  }
#else
  const vec<T, 2> p = __builtin_bit_cast(vec<T, 2>, w);
  return acc + static_cast<float>(p[0]) + static_cast<float>(p[1]);
#endif
}

}  // namespace rdna_attn::mma::detail
