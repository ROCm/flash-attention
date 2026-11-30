// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Portable MMA policy without matrix instructions (plain FMA), wave32. Targets RDNA2 (gfx103x) and
// serves as a reference backend everywhere (it runs on gfx1100). Clarity over speed.
//
// ---- Layout (lane l, h = l / 16) ---------------------------------------------------------------
//   FragA (16 halves): a[k] = A(l % 16, k)      lanes l and l+16 hold the same row
//   FragB (16 halves): b[k] = B(k, l % 16)      lanes l and l+16 hold the same column
//   FragC ( 8 floats): c[i] = C(l % 16, 8h + i) lane pair (r, r+16) owns row r: cols 0-7 | 8-15
// The operand fragments match gfx11's on purpose (same loads); the accumulator does not: here each
// lane owns 8 *contiguous* columns. The row ops (detail::RowPerLanePair) only need "one row per lane
// pair", so the kernel never depends on where a column lives.
//
// mma: lane (r, h) computes C(r, 8h + i) = sum_k A(r, k) B(k, 8h + i). It owns A's row r. Column
// n = 8h + i of B lives in lane n, so it is broadcast with ds_bpermute (__shfl) as 8 packed dwords.
// That is 64 shuffles + 128 FMAs per 16x16x16 tile: slow but obviously correct. FMA order per
// accumulator is k ascending.
//
// accum_to_operand_a: lane r needs columns 0..15 of row r. It has 8 of them and lane r ^ 16 has the
// other 8, so exchange 4 packed f16x2 dwords with swap_halves and concatenate in column order.
#pragma once

#include "rdna_attn/mma/detail/row_per_lane_pair.hpp"
#include "rdna_attn/mma/mma_concept.hpp"

namespace rdna_attn::mma {

template <class InT_>
struct Simt : detail::RowPerLanePair<Simt<InT_>> {
  using InT = InT_;
  using Base = detail::RowPerLanePair<Simt<InT_>>;
  using typename Base::FragC;
  static_assert(detail::is_supported_input_v<InT>, "fp16 or bf16 inputs only");
  using VecIn = detail::vec<InT, 16>;
  static constexpr int kM = 16, kN = 16, kK = 16;
  static constexpr int kAccToAScratchBytes = 0;

  struct FragA {
    VecIn v;
  };
  struct FragB {
    VecIn v;
  };

  static __device__ __forceinline__ int col_of(int h, int i) { return 8 * h + i; }
  static constexpr bool kContigCols = true;
  using LineOrder = NaturalLines;

  template <Major M, Mem S = Mem::Any>
  static __device__ __forceinline__ FragA load_a(const InT* p, int ld) {
    const InT* q = tile_ptr<M>(p, ld, detail::lane_row(), 0);
    return {detail::load_line<16, M == Major::Row>(q, M == Major::Row ? 1 : ld)};
  }
  template <Major M, Mem S = Mem::Any>
  static __device__ __forceinline__ FragA load_a(const InT* p, int ld, Extent e) {
    const int m = detail::lane_row();
    return {detail::load_line_bounded<16>(tile_ptr<M>(p, ld, m, 0), M == Major::Row ? 1 : ld,
                                          m < e.rows, e.cols)};
  }
  template <Major M, Mem S = Mem::Any, Lines = Lines::Logical>  // NaturalLines: tag has no effect
  static __device__ __forceinline__ FragB load_b(const InT* p, int ld) {
    const InT* q = tile_ptr<M>(p, ld, 0, detail::lane_row());
    return {detail::load_line<16, M == Major::Col>(q, M == Major::Col ? 1 : ld)};
  }
  template <Major M, Mem S = Mem::Any, Lines = Lines::Logical>  // NaturalLines: tag has no effect
  static __device__ __forceinline__ FragB load_b(const InT* p, int ld, Extent e) {
    const int n = detail::lane_row();
    return {detail::load_line_bounded<16>(tile_ptr<M>(p, ld, 0, n), M == Major::Col ? 1 : ld,
                                          n < e.cols, e.rows)};
  }

  static __device__ __forceinline__ void mma(FragC& c, const FragA& a, const FragB& b) {
    using h2 = detail::vec<InT, 2>;
    using u8 = uint32_t __attribute__((ext_vector_type(8)));
    const u8 bw = __builtin_bit_cast(u8, b.v);
    const int h = detail::lane_half();
    // Register pressure: A fragments (Q in the FA2 loop) are loop-invariant across KV blocks, and the
    // compiler would hoist their f16 -> f32 conversions out of the loop, keeping 16 floats per
    // fragment live (128 VGPRs for D = 128 -> spills). The empty asm makes each packed A dword opaque
    // here, so conversions stay next to their FMAs. It emits no instruction.
    uint32_t aw[8];
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      aw[w] = __builtin_bit_cast(u8, a.v)[w];
      asm volatile("" : "+v"(aw[w]));
    }
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const h2 ak = __builtin_bit_cast(h2, aw[w]);  // A(r, 2w), A(r, 2w + 1)
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int n = 8 * h + i;  // column of C (and of B) element i needs; lane n holds B(:, n)
        const h2 bk = __builtin_bit_cast(h2, __shfl(static_cast<int>(bw[w]), n, 32));  // B(2w, n), B(2w+1, n)
        c.v[i] = __builtin_fmaf(static_cast<float>(ak[0]), static_cast<float>(bk[0]), c.v[i]);
        c.v[i] = __builtin_fmaf(static_cast<float>(ak[1]), static_cast<float>(bk[1]), c.v[i]);
      }
    }
  }

  template <bool KeySwap = false>  // NaturalLines: pv_key_xor = 0, same result
  static __device__ __forceinline__ FragA accum_to_operand_a(const FragC& c, InT* scratch) {
    return to_a<false>(c, scratch, nullptr);
  }
  // Same fragment; part += this lane's 8 values as rounded to InT (see RowPartial).
  template <bool KeySwap = false>
  static __device__ __forceinline__ FragA accum_to_operand_a_rowsum(const FragC& c, InT* scratch,
                                                                    typename Base::RowPartial& part) {
    return to_a<true>(c, scratch, &part.v);
  }

 private:
  template <bool RowSum>
  static __device__ __forceinline__ FragA to_a(const FragC& c, InT* /*scratch*/, float* part) {
    using u8 = uint32_t __attribute__((ext_vector_type(8)));
    uint32_t mine[4], other[4];
    detail::pack2<InT>(c.v, mine);  // cols 8h .. 8h+7
    if constexpr (RowSum) {
#pragma unroll
      for (int j = 0; j < 4; ++j) *part = detail::dot2_ones<InT>(mine[j], *part);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) other[j] = swap_halves(mine[j]);
    const bool h = detail::lane_half();
    u8 w;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      w[j] = h ? other[j] : mine[j];      // cols 0..7  (from the h = 0 lane)
      w[4 + j] = h ? mine[j] : other[j];  // cols 8..15 (from the h = 1 lane)
    }
    return {__builtin_bit_cast(VecIn, w)};
  }

 public:
};

static_assert(MmaPolicy<Simt<_Float16>>);
static_assert(MmaPolicy<Simt<__bf16>>);

}  // namespace rdna_attn::mma
