// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Online softmax (FA2), per wave, in the exp2 domain, written purely against the MMA policy's row
// interface (no register layout knowledge).
//
// State per query row: m = running max of the *raw* scores S = Q·Kᵀ, l = running sum of
// exp2((S - m) * scale_log2), where scale_log2 = softmax_scale * log2(e). The scale is applied in
// fp32 inside the exponent (one FMA per element: exp2(s * scale_log2 - m * scale_log2)); Q is not
// pre-scaled, so there is no extra fp16/bf16 rounding of Q.
//
// Per KV block:  m_new = max(m, rowmax(S));  alpha = exp2((m - m_new) * scale_log2)
//                P = exp2(S * scale_log2 - m_new * scale_log2);  l = alpha * l + rowsum(P);  O *= alpha
// Masked scores are -inf and give P = 0. A row that has only seen -inf so far has m_new = -inf; its
// offset is taken as 0 so (-inf) - (-inf) = NaN is never formed (P = 0, alpha = 0, l stays 0).
// Requires scale_log2 > 0.
//
// exp2 is a single v_exp_f32 (__builtin_amdgcn_exp2f), without the denormal-scaling wrapper that
// exp2f emits. Results below about 2^-126 flush to zero instead of producing denormals. This is
// intentional: P is rounded to fp16/bf16 anyway (upstream CUDA flash-attention does the same with
// --use_fast_math). exp2(-inf) = 0 still holds, so the masked-row handling above (offset 0 for rows
// that have seen only -inf) is unaffected.
//
// Finalize: O /= l, LSE = (m * scale_log2 + log2 l) * ln 2 (natural log, as flash_attn).
// Rows with l == 0 (no unmasked key) give O = 0 and LSE = +inf.
//
// ---- Lazy rescale (-DRDNA_ATTN_LAZY_RESCALE=1, env RDNA_ATTN_LAZY_RESCALE=1; default 0) ----------
// m becomes a per-row *reference* max m_ref (raw score units) that is only moved when it has fallen
// too far behind; T = RDNA_ATTN_LAZY_THRESHOLD (log2 units, default 8). Per KV block:
//   mb   = rowmax(S)                                        (as before)
//   need = mb > m_ref + T / scale_log2   per row            ((m_new - m_ref) * scale_log2 > T with
//                                                            m_new = max(m_ref, mb), up to fp32 rounding)
//   if (row_any(need))   // wave vote, scalar branch: skipped for the whole wave if no row needs it
//     m_new = max(m_ref, mb) for ALL 16 rows of the wave;  off = m_new * scale_log2 (0 if -inf)
//     alpha = exp2(m_ref * scale_log2 - off);  O *= alpha;  l *= alpha;  m_ref = m_new
//   P = exp2(S * scale_log2 - off);  l += rowsum(P)
// Every row is moved, not only the rows that exceed T: alpha is a per-lane value either way (no
// select needed, one VALU less), the O multiply runs for the whole wave anyway once one row needs it,
// and moving every row to its current max makes the next rescale as late as possible.
// Invariants: S <= m_ref + T / scale_log2 for every score of a block whose rescale was skipped, so
// P <= 2^T (about; fp32 rounding of the threshold) instead of P <= 1. P is rounded to fp16/bf16 by
// accum_to_operand_a, which assumes nothing about the range (fp16 max 65504 = 2^15.999: T <= 15).
// l <= Sk * 2^T and |O| <= Sk * 2^T * max|V| stay far inside fp32. m_ref = -inf (row has seen
// nothing yet) gives m_ref + thr = -inf, so the first block with a finite score always takes the
// rescale path (initialization, alpha = exp2(-inf) = 0); a block whose scores are all -inf never
// does (-inf > -inf is false), and its P is exp2(-inf - off) = 0 with off = 0 or finite. The LSE
// uses m_ref and l consistently: LSE = (m_ref * scale_log2 + log2 l) * ln 2.
// RDNA_ATTN_LAZY_RESCALE=0 compiles exactly the unconditional update above.
//
// ---- Row sum of the rounded P (-DRDNA_ATTN_ROWSUM_ROUNDED=1, env RDNA_ATTN_ROWSUM_ROUNDED=1; default 0) ---------
// l sums P *as rounded to InT*, the values that enter the P·V WMMA, so numerator and denominator of O = (P·V) / l
// use identical weights (otherwise the rounding error of the dominant P is not normalized away; with the lazy
// rescale that P is 2^delta instead of exactly 1). The sum is fused into
// the P conversion (convert_p -> Mma::accum_to_operand_a_rowsum: v_dot2 with ones on the packed pairs) and kept as a
// RowPartial: each lane of a row's lane pair accumulates its own elements, l_part = alpha * l_part + sum(P^) per
// block; the cross-lane reduction (row_partial_total) happens once in finalize. Rescaling the shares by alpha is
// exact algebra (alpha is the same for every share of a row), so this composes with the lazy rescale. Masked
// entries give P = 0 (exactly 0 after rounding) and add nothing; a row without any key keeps l = 0 (O = 0,
// LSE = +inf). update() then computes no row sum at all.
// Experiments: =2 places the dot2 after the gfx11 lane exchange (scheduling only); =3 also keeps the fp32 row
// sum of the unrounded P (as with 0) and uses it for the LSE only, while O is still normalized by the rounded sum.
#pragma once

#include <hip/hip_runtime.h>

#include <cmath>

#include "rdna_attn/types.hpp"  // RDNA_ATTN_LAZY_* defaults

namespace rdna_attn {

inline constexpr bool kLazyRescale = RDNA_ATTN_LAZY_RESCALE != 0;
// Lazy rescale threshold T in log2 units: P <= 2^T between rescales. fp16 P must stay below 65504.
inline constexpr float kLazyThreshold = float(RDNA_ATTN_LAZY_THRESHOLD);
static_assert(kLazyThreshold >= 0.f && kLazyThreshold <= 15.f, "RDNA_ATTN_LAZY_THRESHOLD must be in [0, 15]");

// 2^x as one v_exp_f32; flushes results below ~2^-126 to zero (see header comment).
__device__ __forceinline__ float fast_exp2(float x) { return __builtin_amdgcn_exp2f(x); }

template <class Mma>
struct OnlineSoftmax {
  using RowVec = typename Mma::RowVec;
  using FragC = typename Mma::FragC;

  RowVec m;  // running max of raw scores (lazy rescale: the reference max m_ref)
#if RDNA_ATTN_ROWSUM_ROUNDED
  typename Mma::RowPartial l;  // running sum of the rounded P, relative to m, as per-lane shares (see header)
#if RDNA_ATTN_ROWSUM_ROUNDED == 3
  RowVec l_lse;  // fp32 sum of the unrounded P, for the LSE only (experiment)
#endif
#else
  RowVec l;  // running sum, relative to m
#endif
  float scale_log2;
#if RDNA_ATTN_LAZY_RESCALE
  RowVec off;     // exp2 offset of m: m * scale_log2, 0 while m == -inf (state: changes only on a rescale)
  float thr_raw;  // T / scale_log2: the threshold in raw score units
#endif

  __device__ explicit OnlineSoftmax(float scale_log2_)
      : m(Mma::row_fill(-INFINITY)),
#if RDNA_ATTN_ROWSUM_ROUNDED
        l(Mma::row_partial_fill(0.f)),
#if RDNA_ATTN_ROWSUM_ROUNDED == 3
        l_lse(Mma::row_fill(0.f)),
#endif
#else
        l(Mma::row_fill(0.f)),
#endif
        scale_log2(scale_log2_)
#if RDNA_ATTN_LAZY_RESCALE
        ,
        off(Mma::row_fill(0.f)),
        thr_raw(kLazyThreshold / scale_log2_)
#endif
  {
  }

  // s: raw scores of one KV block (masked entries -inf), overwritten with P (fp32).
  // o: output accumulator, rescaled by alpha.
  // Returns whether O was rescaled (wave-uniform; always true without lazy rescale).
  template <int NS, int NO>
  __device__ __forceinline__ bool update(FragC (&s)[NS], FragC (&o)[NO]) {
    const float sl = scale_log2;
#if RDNA_ATTN_LAZY_RESCALE
    const RowVec mb = Mma::row_reduce_max(s);
    const float thr = thr_raw;
    // m == -inf: m + thr = -inf, so any finite score initializes; an all -inf block never rescales.
    const bool rescale = Mma::row_any([thr](float b, float mo) { return b > mo + thr; }, mb, m);
    if (rescale) {
      const RowVec m_new = Mma::row_map([](float a, float b) { return __builtin_fmaxf(a, b); }, m, mb);
      off = Mma::row_map([sl](float mn) { return mn == -INFINITY ? 0.f : mn * sl; }, m_new);
      // m == -inf (nothing seen yet) gives alpha = 0, which is exact since l == 0 and O == 0.
      const RowVec alpha = Mma::row_map([sl](float mo, float of) { return fast_exp2(mo * sl - of); }, m, off);
#if RDNA_ATTN_ROWSUM_ROUNDED
      Mma::row_partial_scale(l, alpha);
#if RDNA_ATTN_ROWSUM_ROUNDED == 3
      l_lse = Mma::row_map([](float a, float lo) { return a * lo; }, alpha, l_lse);
#endif
#else
      l = Mma::row_map([](float a, float lo) { return a * lo; }, alpha, l);
#endif
#pragma unroll
      for (int i = 0; i < NO; ++i) Mma::scale_rows(o[i], alpha);
      m = m_new;
    }
    Mma::apply_rows(s, off, [sl](int, int, float& x, float of) { x = fast_exp2(__builtin_fmaf(x, sl, -of)); });
#if !RDNA_ATTN_ROWSUM_ROUNDED  // else: the sum of the rounded P is added by convert_p
    l = Mma::row_map([](float lo, float r) { return lo + r; }, l, Mma::row_reduce_sum(s));
#elif RDNA_ATTN_ROWSUM_ROUNDED == 3
    l_lse = Mma::row_map([](float lo, float r) { return lo + r; }, l_lse, Mma::row_reduce_sum(s));
#endif
    return rescale;
#else
    const RowVec m_new = Mma::row_map([](float a, float b) { return __builtin_fmaxf(a, b); }, m,
                                      Mma::row_reduce_max(s));
    const RowVec off = Mma::row_map([sl](float mn) { return mn == -INFINITY ? 0.f : mn * sl; }, m_new);
    // m == -inf (nothing seen yet) gives alpha = 0, which is exact since l == 0 and O == 0. skip_masked() repeats
    // this expression verbatim (the compiler contracts it to fma(mo, sl, -of): alpha = 1 +- 1 ulp for an unchanged m).
    const RowVec alpha = Mma::row_map([sl](float mo, float of) { return fast_exp2(mo * sl - of); }, m, off);
    Mma::apply_rows(s, off, [sl](int, int, float& x, float of) { x = fast_exp2(__builtin_fmaf(x, sl, -of)); });
#if RDNA_ATTN_ROWSUM_ROUNDED  // the sum of the rounded P is added by convert_p
    Mma::row_partial_scale(l, alpha);
#if RDNA_ATTN_ROWSUM_ROUNDED == 3
    l_lse = Mma::row_map([](float a, float lo, float r) { return __builtin_fmaf(a, lo, r); }, alpha, l_lse,
                         Mma::row_reduce_sum(s));
#endif
#else
    l = Mma::row_map([](float a, float lo, float r) { return __builtin_fmaf(a, lo, r); }, alpha, l,
                     Mma::row_reduce_sum(s));
#endif
#pragma unroll
    for (int i = 0; i < NO; ++i) Mma::scale_rows(o[i], alpha);
    m = m_new;
    return true;
#endif
  }

  // The state change of update() for a block whose scores are all -inf (causal wave skip, fwd_kernel.hpp), without
  // the score tile: P = 0 adds nothing, but without the lazy rescale update() still rescales O and l by
  // alpha = exp2(fma(m, scale, -m * scale)) = 1 +- 1 ulp (m unchanged), or 0 while m == -inf (l = O = 0). Replayed here
  // bit for bit. With the lazy rescale an all -inf block never rescales: nothing to do.
  template <int NO>
  __device__ __forceinline__ void skip_masked(FragC (&o)[NO]) {
#if !RDNA_ATTN_LAZY_RESCALE
    const float sl = scale_log2;
    const RowVec off = Mma::row_map([sl](float mn) { return mn == -INFINITY ? 0.f : mn * sl; }, m);
    const RowVec alpha = Mma::row_map([sl](float mo, float of) { return fast_exp2(mo * sl - of); }, m, off);
#if RDNA_ATTN_ROWSUM_ROUNDED
    Mma::row_partial_scale(l, alpha);
#if RDNA_ATTN_ROWSUM_ROUNDED == 3
    l_lse = Mma::row_map([](float a, float lo) { return __builtin_fmaf(a, lo, 0.f); }, alpha, l_lse);
#endif
#else
    l = Mma::row_map([](float a, float lo) { return __builtin_fmaf(a, lo, 0.f); }, alpha, l);
#endif
#pragma unroll
    for (int i = 0; i < NO; ++i) Mma::scale_rows(o[i], alpha);
#else
    (void)o;
#endif
  }

  // P (fp32, after update) -> A operand; with RDNA_ATTN_ROWSUM_ROUNDED also adds the rounded P to l.
  template <bool KeySwap>
  __device__ __forceinline__ typename Mma::FragA convert_p(const FragC& p, typename Mma::InT* scratch) {
#if RDNA_ATTN_ROWSUM_ROUNDED
    return Mma::template accum_to_operand_a_rowsum<KeySwap>(p, scratch, l);
#else
    return Mma::template accum_to_operand_a<KeySwap>(p, scratch);
#endif
  }

  // O /= l; returns the LSE (natural log) per row.
  template <int NO>
  __device__ __forceinline__ RowVec finalize(FragC (&o)[NO]) const {
#if RDNA_ATTN_ROWSUM_ROUNDED
    const RowVec l = Mma::row_partial_total(this->l);  // shares -> row sum (one cross-lane step per tile)
#endif
    const RowVec inv = Mma::row_map([](float x) { return x > 0.f ? 1.f / x : 0.f; }, l);
#pragma unroll
    for (int i = 0; i < NO; ++i) Mma::scale_rows(o[i], inv);
    const float sl = scale_log2;
#if RDNA_ATTN_ROWSUM_ROUNDED == 3
    const RowVec& l_out = l_lse;  // LSE from the fp32 sum of the unrounded P
#else
    const RowVec& l_out = l;
#endif
    return Mma::row_map(
        [sl](float mx, float x) { return x > 0.f ? (mx * sl + log2f(x)) * float(M_LN2) : INFINITY; }, m, l_out);
  }
};

}  // namespace rdna_attn
