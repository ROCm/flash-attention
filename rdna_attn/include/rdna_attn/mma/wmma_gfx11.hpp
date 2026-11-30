// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// MMA policy for RDNA3 / RDNA3.5 (gfx11): v_wmma_f32_16x16x16_{f16,bf16}, wave32, InT = _Float16
// or __bf16 (the bf16 instruction has the identical register layout).
//
// ---- Hardware layout (wave32, builtin __builtin_amdgcn_wmma_f32_16x16x16_f16_w32) -------------
// D = A·B + C with A: 16x16 (M x K), B: 16x16 (K x N). For lane l, h = l / 16:
//   A operand  (16 halves/lane): a[k]  = A(l % 16, k)        lanes 16..31 replicate lanes 0..15
//   B operand  (16 halves/lane): b[k]  = B(k, l % 16)        lanes 16..31 replicate lanes 0..15
//   C/D        ( 8 floats/lane): c[i]  = C(2i + h, l % 16)   rows interleaved between the halves
// Sources: AMD GPUOpen "How to accelerate AI applications on RDNA 3 using WMMA" (RDNA3 ISA, WMMA
// section). Verified on gfx1100 by tests/test_mma.py::test_gfx11_raw_layout. Half-wave h computes the
// C rows 2i + h from lanes 16h..16h+15 of A and B only (tests/test_mma.py::test_gfx11_halfwave_*).
//
// ---- The layout trick: compute Cᵀ -------------------------------------------------------------
// In the hardware C layout a row of C (a query row of S) is spread over 16 lanes. A row max would
// take 4 cross-lane steps per fragment, and rescaling O by a per-row factor would need a different
// factor per element. The A and B operand layouts are mirror images (lane l holds line l % 16 of A
// as a row, and of B as a column), so we simply swap the operands:
//
//     wmma(hwA = Bᵀ, hwB = Aᵀ, Cᵀ) = (A·B + C)ᵀ
//
// hwA = Bᵀ is our logical B fragment (lane l: a column of B), and hwB = Aᵀ is our logical A fragment
// (lane l: A(l%16, k)). No data moves; only the accumulator is held transposed.
//
// ---- Line permutation pi (default build) ------------------------------------------------------
// A B fragment puts B's column (line) b_line(l % 16) = pi(l % 16) into lane l, pi(r) = 8 (r & 1) + (r >> 1),
// so hardware row 2i + h of Cᵀ is logical column pi(2i + h) = 8h + i:
//
//     FragC: c[i] = C(row = l % 16, col = col_of(h, i) = 8h + i)
//
// Query row r lives in lanes r and r+16 with the 8 consecutive columns 0..7 resp. 8..15. Consequences:
//   * row max / sum: 7 in-lane ops + one v_permlanex16 (swap_halves) per strip of fragments;
//   * the softmax state (m, l) and the O rescale factor are one float per lane (RowVec);
//   * store_c writes 8 consecutive columns per lane (16-byte stores);
//   * accum_to_operand_a needs one select per dword instead of a select + byte permute (below).
// Where pi is applied (LineOrder = PiLines, types.hpp "Lines"):
//   * Lines::Logical loads permute in the load: lane l reads line pi(l % 16). Free for the strided
//     2-byte gathers (Major::Row B, e.g. V in DirectLds). For contiguous 16-byte line reads (Major::Col,
//     e.g. K) it puts lines r and r + 8 into one 8-lane LDS phase: a 2-way bank conflict for any row
//     padding (measured on gfx1100: 8 instead of 4 cycles per ds_load_b128).
//   * Lines::Staged loads read lane-linearly (the legacy address pattern): the stager stored logical line
//     n at row PiLines::lds_row(n) = pi^-1(n) = 2 (n % 8) + n / 8 of each 16-line group (K in every LDS
//     stager, V in TransposeLds). That is a per-thread constant row index in the store, no VALU per block.
//
// ---- P -> A operand (accum_to_operand_a) ------------------------------------------------------
// A needs row r with all 16 columns in both lanes r and r+16. Lane (r, h) has columns 8h..8h+7: pack its
// 8 values into 4 dwords (f32 -> f16/bf16 pairs), fetch the partner lane's 4 dwords with 4 v_permlanex16,
// then one select per output dword puts columns 0..7 first: 8 conversions + 4 v_permlanex16 + 8 v_cndmask
// per fragment, no LDS (kAccToAScratchBytes = 0). The k order of the A operand is natural in both halves.
// accum_to_operand_a<true> (KeySwap) drops the select: a = {own, partner}, so the upper half-wave holds
// P(r, k ^ 8). Valid because each half-wave computes its rows of Cᵀ only from its own lanes of both operands:
// the V tile must then hold its lines 8..15 (the upper half's) with the two 8-key halves swapped, which the
// stagers do at store time (PiLines::pv_key_xor, stage_concept.hpp kPvKeySwap) so that the V reads stay
// replicated (reading V swapped per half-wave instead halves the LDS read rate).
//
// ---- Legacy scheme (-DRDNA_ATTN_LEGACY_PCONV=1, env RDNA_ATTN_LEGACY_PCONV=1) --------------------
// Reproduces the previous baseline: no pi (lane l holds line l % 16, col_of(h, i) = 2i + h, even/odd
// columns per lane, LineOrder = NaturalLines so stagers store in natural order), and accum_to_operand_a
// interleaves even/odd columns with a lane-dependent select + byte permute after the 4 v_permlanex16.
//
// Operand loads: A from Row-major and B from Col-major memory (Q and K in the FA2 loop) are 16
// contiguous halves per lane (two 16-byte loads). A Col / B Row (V) are strided per element.
#pragma once

#include "rdna_attn/mma/detail/row_per_lane_pair.hpp"
#include "rdna_attn/mma/mma_concept.hpp"

namespace rdna_attn::mma {

// Storage order of Lines::Staged tiles for the permuted gfx11 layout: logical line n at row pi^-1(n).
// pv_key_xor: the upper half-wave computes logical columns (V lines) 8..15 of each 16; a P-order V tile has the
// keys of those lines swapped by 8 (accum_to_operand_a<true> leaves the upper half's P in order k ^ 8).
struct PiLines {
  static constexpr bool kIdentity = false;
  static constexpr int kStride8 = 2;  // lds_row(8c + i) = lds_row(8c) + 2i
  static constexpr int lds_row(int n) { return 2 * (n & 7) + (n >> 3); }
  static constexpr int pv_key_xor(int n) { return n & 8; }
};

template <class InT_>
struct WmmaGfx11 : detail::RowPerLanePair<WmmaGfx11<InT_>> {
  using InT = InT_;
  using Base = detail::RowPerLanePair<WmmaGfx11<InT_>>;
  using typename Base::FragC;
  static_assert(detail::is_supported_input_v<InT>, "fp16 or bf16 inputs only");
  using VecIn = detail::vec<InT, 16>;
  static constexpr int kM = 16, kN = 16, kK = 16;
  static constexpr int kAccToAScratchBytes = 0;

  struct FragA {
    VecIn v;  // A(l % 16, k), k = 0..15
  };
  struct FragB {
    VecIn v;  // B(k, b_line(l % 16)), k = 0..15
  };

#if RDNA_ATTN_LEGACY_PCONV
  static constexpr bool kLegacyPconv = true;
  static constexpr bool kContigCols = false;
  using LineOrder = NaturalLines;
  static __device__ __forceinline__ int col_of(int h, int i) { return 2 * i + h; }
  static __device__ __forceinline__ int b_line(int r) { return r; }
#else
  static constexpr bool kLegacyPconv = false;
  static constexpr bool kContigCols = true;
  using LineOrder = PiLines;
  static __device__ __forceinline__ int col_of(int h, int i) { return 8 * h + i; }
  static __device__ __forceinline__ int b_line(int r) { return 8 * (r & 1) + (r >> 1); }  // pi
#endif

  // A: line = row m = l % 16, along k. Row: contiguous, Col: stride ld.
  template <Major M, Mem S = Mem::Any>
  static __device__ __forceinline__ FragA load_a(const InT* p, int ld) {
    const InT* q = tile_ptr<M>(p, ld, detail::lane_row(), 0);
    return {detail::load_line<16, M == Major::Row>(q, M == Major::Row ? 1 : ld)};
  }
  template <Major M, Mem S = Mem::Any>
  static __device__ __forceinline__ FragA load_a(const InT* p, int ld, Extent e) {
    const int m = detail::lane_row();
    const InT* q = tile_ptr<M>(p, ld, m, 0);
    return {detail::load_line_bounded<16>(q, M == Major::Row ? 1 : ld, m < e.rows, e.cols)};
  }
  // B: lane l holds logical column n = b_line(l % 16), along k. Col: contiguous, Row: stride ld. The column
  // sits at storage index n (Lines::Logical) or l % 16 (Lines::Staged, stored in LineOrder).
  template <Major M, Mem S = Mem::Any, Lines L = Lines::Logical>
  static __device__ __forceinline__ FragB load_b(const InT* p, int ld) {
    const int idx = L == Lines::Staged ? detail::lane_row() : b_line(detail::lane_row());
    const InT* q = tile_ptr<M>(p, ld, 0, idx);
    return {detail::load_line<16, M == Major::Col>(q, M == Major::Col ? 1 : ld)};
  }
  template <Major M, Mem S = Mem::Any, Lines L = Lines::Logical>
  static __device__ __forceinline__ FragB load_b(const InT* p, int ld, Extent e) {
    const int n = b_line(detail::lane_row());
    const InT* q = tile_ptr<M>(p, ld, 0, L == Lines::Staged ? detail::lane_row() : n);
    return {detail::load_line_bounded<16>(q, M == Major::Col ? 1 : ld, n < e.cols, e.rows)};
  }

  static __device__ __forceinline__ void mma(FragC& c, const FragA& a, const FragB& b) {
#if defined(__GFX11__)
    // Operands swapped: computes Cᵀ (see above). bf16 builtin takes the bits as i16 vectors.
    if constexpr (std::is_same_v<InT, __bf16>)
      c.v = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(detail::builtin_operand(b.v),
                                                         detail::builtin_operand(a.v), c.v);
    else
      c.v = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(b.v, a.v, c.v);
#else
    __builtin_trap();  // instantiated for another target (fat build / compile checks)
#endif
  }

  template <bool KeySwap = false>
  static __device__ __forceinline__ FragA accum_to_operand_a(const FragC& c, InT* /*scratch*/) {
    return to_a<KeySwap, false>(c, nullptr);
  }
  // Same fragment; part += this lane's 8 values as rounded to InT (4 v_dot2 with ones on the packed dwords that
  // feed the exchange, before any permlane: each lane sums its own half of the row, see RowPartial).
  template <bool KeySwap = false>
  static __device__ __forceinline__ FragA accum_to_operand_a_rowsum(const FragC& c, InT* /*scratch*/,
                                                                    typename Base::RowPartial& part) {
    return to_a<KeySwap, true>(c, &part.v);
  }

 private:
  template <bool KeySwap, bool RowSum>
  static __device__ __forceinline__ FragA to_a(const FragC& c, float* part) {
    uint32_t mine[4], other[4];
    const bool h = detail::lane_half();
#if RDNA_ATTN_LEGACY_PCONV
    using h2 = detail::vec<InT, 2>;
    detail::pack2<InT>(c.v, mine);  // mine[j] = cols (4j + h, 4j + 2 + h)
    if constexpr (RowSum) {
#pragma unroll
      for (int j = 0; j < 4; ++j) *part = detail::dot2_ones<InT>(mine[j], *part);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) other[j] = swap_halves(mine[j]);
    FragA a;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      // even = cols (4j, 4j+2) from the h = 0 lane, odd = cols (4j+1, 4j+3) from the h = 1 lane
      const h2 even = __builtin_bit_cast(h2, h ? other[j] : mine[j]);
      const h2 odd = __builtin_bit_cast(h2, h ? mine[j] : other[j]);
      a.v[4 * j + 0] = even[0];
      a.v[4 * j + 1] = odd[0];
      a.v[4 * j + 2] = even[1];
      a.v[4 * j + 3] = odd[1];
    }
    return a;
#else
    // mine[j] = cols (8h + 2j, 8h + 2j + 1); the partner lane's dwords hold cols 8(1 - h) + 2j, + 1.
    // permlanex16 with old = 0 and bound_ctrl: with identity selects and full exec every lane reads a
    // valid lane, so `old` is never used and the destination needs no copy of the source (no v_mov).
    using u8 = detail::vec<uint32_t, 8>;
    detail::pack2<InT>(c.v, mine);
    // RDNA_ATTN_ROWSUM_ROUNDED=2 (experiment): the dot2 after the exchange is issued instead of before it.
    constexpr bool kSumLate = RDNA_ATTN_ROWSUM_ROUNDED == 2;
    if constexpr (RowSum && !kSumLate) {
#pragma unroll
      for (int j = 0; j < 4; ++j) *part = detail::dot2_ones<InT>(mine[j], *part);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#if defined(__GFX11__)
      other[j] = __builtin_amdgcn_permlanex16(0u, mine[j], 0x76543210u, 0xfedcba98u, false, true);
#else
      other[j] = swap_halves(mine[j]);
#endif
    }
    if constexpr (RowSum && kSumLate) {
#pragma unroll
      for (int j = 0; j < 4; ++j) *part = detail::dot2_ones<InT>(mine[j], *part);
    }
    u8 w;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if constexpr (KeySwap) {  // a[k] = P(r, k ^ 8h)
        w[j] = mine[j];
        w[4 + j] = other[j];
      } else {
        w[j] = h ? other[j] : mine[j];      // cols 2j, 2j + 1      (from the h = 0 lane)
        w[4 + j] = h ? mine[j] : other[j];  // cols 8 + 2j, 9 + 2j  (from the h = 1 lane)
      }
    }
    return {__builtin_bit_cast(VecIn, w)};
#endif
  }

 public:
};

static_assert(MmaPolicy<WmmaGfx11<_Float16>>);
static_assert(MmaPolicy<WmmaGfx11<__bf16>>);

}  // namespace rdna_attn::mma
