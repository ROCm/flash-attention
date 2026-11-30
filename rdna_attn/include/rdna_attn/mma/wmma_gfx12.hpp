// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// MMA policy for RDNA4 (gfx12): v_wmma_f32_16x16x16_{f16,bf16} (gfx12 encoding), wave32,
// InT = _Float16 or __bf16.
// Validated on hardware: test_mma.py passes on gfx1201 (RX 9070 XT); gfx1200 is unmeasured.
//
// ---- Hardware layout (wave32, builtin __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12) -------
// There is no half-wave replication any more. For lane l, h = l / 16, j/i = 0..7:
//   A operand  (8 halves/lane): a[j] = A(l % 16, 8h + j)
//   B operand  (8 halves/lane): b[j] = B(8h + j, l % 16)
//   C/D        (8 floats/lane): c[i] = C(8h + i, l % 16)
// Source: AMD GPUOpen "Using the Matrix Cores of AMD RDNA 4 architecture GPUs" (the load/store
// index arithmetic of its wmma_matmul sample). Consistent with ROCm/ROCm issue #6025. Verified on
// hardware: the layouts above match tests/test_mma.py on gfx1201 (RX 9070 XT).
//
// ---- Same trick as gfx11: compute Cᵀ -------------------------------------------------------------
// Swapping the operands (hwA = Bᵀ is our FragB, hwB = Aᵀ is our FragA) gives the logical layout
//     FragA: a[j] = A(l%16, 8h + j)   FragB: b[j] = B(8h + j, l%16)   FragC: c[i] = C(l%16, 8h + i)
// So again there is one query row per lane pair (cheap row reductions, scalar RowVec). FragC and
// FragA now have *identical* index maps, so accum_to_operand_a is a pure in-lane f32 -> f16
// conversion.
#pragma once

#include "rdna_attn/mma/detail/row_per_lane_pair.hpp"
#include "rdna_attn/mma/mma_concept.hpp"

namespace rdna_attn::mma {

template <class InT_>
struct WmmaGfx12 : detail::RowPerLanePair<WmmaGfx12<InT_>> {
  using InT = InT_;
  using Base = detail::RowPerLanePair<WmmaGfx12<InT_>>;
  using typename Base::FragC;
  static_assert(detail::is_supported_input_v<InT>, "fp16 or bf16 inputs only");
  using VecIn = detail::vec<InT, 8>;
  static constexpr int kM = 16, kN = 16, kK = 16;
  static constexpr int kAccToAScratchBytes = 0;

  struct FragA {
    VecIn v;  // A(l % 16, 8h + j)
  };
  struct FragB {
    VecIn v;  // B(8h + j, l % 16)
  };

  static __device__ __forceinline__ int col_of(int h, int i) { return 8 * h + i; }
  static constexpr bool kContigCols = true;
  using LineOrder = NaturalLines;

  template <Major M, Mem S = Mem::Any>
  static __device__ __forceinline__ FragA load_a(const InT* p, int ld) {
    const InT* q = tile_ptr<M>(p, ld, detail::lane_row(), 8 * detail::lane_half());
    return {detail::load_line<8, M == Major::Row>(q, M == Major::Row ? 1 : ld)};
  }
  template <Major M, Mem S = Mem::Any>
  static __device__ __forceinline__ FragA load_a(const InT* p, int ld, Extent e) {
    const int m = detail::lane_row(), k0 = 8 * detail::lane_half();
    const InT* q = tile_ptr<M>(p, ld, m, k0);
    return {detail::load_line_bounded<8>(q, M == Major::Row ? 1 : ld, m < e.rows, e.cols - k0)};
  }
  // B from Row-major memory is a per-lane gather (one column of 8 k values). From global memory gfx12
  // can instead do it with one transposing load, global_load_tr_b128 (opt-in, see below).
  template <Major M, Mem S = Mem::Any, Lines = Lines::Logical>  // NaturalLines: tag has no effect
  static __device__ __forceinline__ FragB load_b(const InT* p, int ld) {
#if defined(__GFX12__) && RDNA_ATTN_GFX12_GLOBAL_TR
    if constexpr (M == Major::Row && S == Mem::Global) return load_b_global_tr(p, ld);
#endif
    const InT* q = tile_ptr<M>(p, ld, 8 * detail::lane_half(), detail::lane_row());
    return {detail::load_line<8, M == Major::Col>(q, M == Major::Col ? 1 : ld)};
  }
  template <Major M, Mem S = Mem::Any, Lines = Lines::Logical>  // NaturalLines: tag has no effect
  static __device__ __forceinline__ FragB load_b(const InT* p, int ld, Extent e) {
    const int n = detail::lane_row(), k0 = 8 * detail::lane_half();
    const InT* q = tile_ptr<M>(p, ld, k0, n);
    return {detail::load_line_bounded<8>(q, M == Major::Col ? 1 : ld, n < e.cols, e.rows - k0)};
  }

#if defined(__GFX12__) && RDNA_ATTN_GFX12_GLOBAL_TR
  // B(k, n) = p[k * ld + n] (Row-major, global) -> FragB b[j] = B(8h + j, l % 16) in ONE
  // global_load_tr_b128 per lane. Semantics (NOT in the ISA doc; measured on gfx1201 by a third party:
  // gstoner/tessera#781): lane L supplies a 16-byte address A(L) and receives
  //     received(L, j) = R(8 * (L / 8) + j)[L % 8]      (R(m) = the 8 elements at A(m))
  // i.e. an 8x8 transpose within each group of 8 lanes. Choosing
  //     A(L) = &B(8 * (L / 16) + L % 8,  8 * ((L / 8) % 2))
  // gives received(L, j) = B(8 * (L / 16) + j, 8 * ((L / 8) % 2) + L % 8) = B(8h + j, L % 16), which is
  // exactly FragB: no permutation needed. Requires 16-byte aligned rows (ld % 8 == 0, aligned p).
  // Opt-in with -DRDNA_ATTN_GFX12_GLOBAL_TR=1: passes test_mma.py's Mem::Global GEMM cases and test_vpath.py
  // on gfx1201, but is 20-25% slower than the transposed-V stager there, so it stays off by default.
  static __device__ __forceinline__ FragB load_b_global_tr(const InT* p, int ld) {
    using v8s = detail::vec<short, 8>;
    using global_v8s = __attribute__((address_space(1))) v8s;
    const int L = lane_id();
    const InT* a = p + int64_t(8 * (L / 16) + L % 8) * ld + 8 * ((L / 8) % 2);
    const v8s raw = __builtin_amdgcn_global_load_tr_b128_v8i16((global_v8s*)(a));
    return {__builtin_bit_cast(VecIn, raw)};
  }
#endif

  static __device__ __forceinline__ void mma(FragC& c, const FragA& a, const FragB& b) {
#if defined(__GFX12__)
    // Operands swapped: computes Cᵀ. bf16 builtin takes the bits as i16 vectors.
    if constexpr (std::is_same_v<InT, __bf16>)
      c.v = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(detail::builtin_operand(b.v),
                                                               detail::builtin_operand(a.v), c.v);
    else
      c.v = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(b.v, a.v, c.v);
#else
    __builtin_trap();  // instantiated for another target (fat build / compile checks)
#endif
  }

  template <bool KeySwap = false>  // NaturalLines: pv_key_xor = 0, same result
  static __device__ __forceinline__ FragA accum_to_operand_a(const FragC& c, InT* /*scratch*/) {
    return {convert(c)};  // same (row, col) map, no lane exchange
  }
  // Same fragment; part += this lane's 8 values as rounded (4 v_dot2 with ones on the converted pairs).
  template <bool KeySwap = false>
  static __device__ __forceinline__ FragA accum_to_operand_a_rowsum(const FragC& c, InT* /*scratch*/,
                                                                    typename Base::RowPartial& part) {
    const VecIn a = convert(c);
    const detail::vec<uint32_t, 4> w = __builtin_bit_cast(detail::vec<uint32_t, 4>, a);
#pragma unroll
    for (int j = 0; j < 4; ++j) part.v = detail::dot2_ones<InT>(w[j], part.v);
    return {a};
  }

 private:
  // f32 C fragment -> InT A fragment, element by element (RNE). bf16 with RDNA_ATTN_BF16_CVT=1: detail::pack2
  // (pack_bf16x2, no NaN path) instead of the compiler's conversion.
  static __device__ __forceinline__ VecIn convert(const FragC& c) {
#if RDNA_ATTN_BF16_CVT
    if constexpr (std::is_same_v<InT, __bf16>) {
      uint32_t d[4];
      detail::pack2<InT>(c.v, d);
      return __builtin_bit_cast(VecIn, (detail::vec<uint32_t, 4>{d[0], d[1], d[2], d[3]}));
    }
#endif
    return __builtin_convertvector(c.v, VecIn);
  }

 public:
};

static_assert(MmaPolicy<WmmaGfx12<_Float16>>);
static_assert(MmaPolicy<WmmaGfx12<__bf16>>);

}  // namespace rdna_attn::mma
