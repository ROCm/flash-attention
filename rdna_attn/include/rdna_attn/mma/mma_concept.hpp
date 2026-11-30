// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// The MMA policy: the main extension point of the kernel.
//
// An MMA policy is a stateless struct with static member functions that operate at *wave* level:
// all 32 lanes of a wave call each function together (uniform control flow) and collectively own
// the fragments. Fragments are opaque. Nothing outside mma/ may index a fragment, know how many
// elements a lane holds, or which lane holds which element. Everything the FA2 loop needs is
// expressed in *logical* matrix coordinates instead:
//
//     A: kM x kK   (rows m, cols k)        FragA   input operand, InT
//     B: kK x kN   (rows k, cols n)        FragB   input operand, InT
//     C: kM x kN   (rows m, cols n)        FragC   accumulator, AccT (float)
//     row vector:  one AccT per C row      RowVec  softmax state (m, l), row sums, ...
//
// All policies use kM = kN = kK = 16. In the forward kernel each wave owns 16 query rows, so C rows
// are query rows, and the loop is written once for every backend:
//
//     S[j]  = 0;  mma(S[j], Qa[k], load_b<Major::Col>(K_lds + key0*ld + k*16, ld))   // S = Q·Kᵀ
//     for_each(S, mask);  m_new = row_map(max, m, row_reduce_max(S));                  // softmax
//     apply_rows(S, m_new, (row,col,s,m) -> s = exp2(s - m));  l = ... row_reduce_sum(S)
//     scale_rows(O[n], alpha);  P[k] = accum_to_operand_a(S[k], scratch)               // P -> f16
//     mma(O[n], P[k], load_b<Major::Row>(V_lds + k*16*ld + n*16, ld))                  // O += P·V
//
// Each backend is free to pick the register layout that makes *these* operations cheap (for example
// the WMMA backends internally compute Cᵀ so that a query row lives in a single lane pair). The
// layout is documented in the backend header and nowhere else.
//
// ---- Memory access contract (load_a / load_b / store_c) ---------------------------------------
// * `p` points to the logical (0,0) element of the 16x16 tile, in global memory or LDS (generic
//   pointer; the compiler infers the address space after inlining). `ld` is in elements.
// * Unbounded overloads read/write the whole tile. They may use 16-byte vector accesses, so p must
//   be 16-byte aligned and ld a multiple of 8 elements (true for SmemTile and for BSHD tensors with
//   D % 8 == 0).
// * Bounded overloads take an Extent: elements outside [0,rows) x [0,cols) are not read and load as
//   0 (so a tail tile contributes nothing to an MMA), and are not written by store_c. Bounded
//   accesses have no alignment requirement.
//
// * Line order of B tiles: load_b takes a third template argument Lines (types.hpp, default Logical).
//   The backend declares `using LineOrder` (a type like NaturalLines: lds_row, kStride8, kIdentity). With
//   Lines::Staged the caller promises that the tile's lines are stored in LineOrder (a stager does this for
//   K), so the backend reads lane-linearly; the result is identical to the Logical load of the logical tile.
//   Backends with NaturalLines treat both alike.
//
// * Memory space hint: load_a/load_b take a second template argument Mem (default Mem::Any). With
//   Mem::Global / Mem::Lds the caller promises the address space, so a backend may use
//   space-specific instructions. The *result* must be identical for every Mem; only speed differs.
//   Slots: gfx12 load_b<Major::Row, Mem::Global> via global_load_tr_b128 (wmma_gfx12.hpp, opt-in);
//   gfx950 ds_read_tr16_b64 / gfx1250 ds_load_tr16_b128 belong in load_b<Major::Row, Mem::Lds> of
//   the respective backends (the strided case; Major::Col from LDS is already contiguous per lane).
//
// ---- Row operations -----------------------------------------------------------------------------
// * The row coordinate passed to callbacks is the logical row in [0, kM); the column is in [0, kN).
// * A RowVec holds one value per logical row; every lane that owns elements of row r sees the same
//   value for r. Reductions return fully replicated RowVecs.
// * Reductions over an array of N fragments (a 16 x 16N strip, e.g. S over a whole KV block) do the
//   cross-lane part once, so prefer them over reducing each fragment and combining.
// * Callbacks must be uniform functions of their arguments (they run for every element a lane owns,
//   including replicated copies).
// * row_any(f, rv...) is a wave-uniform vote: true in every lane iff f holds for at least one row.
//
// ---- P -> A conversion --------------------------------------------------------------------------
// accum_to_operand_a converts an f32 C fragment into an A operand fragment (rounding to InT). A
// backend may need LDS for this (layout transposition); it then declares kAccToAScratchBytes > 0
// and the kernel passes a per-wave LDS buffer of that size (else the pointer may be nullptr). The
// scratch is only used inside the call (the call synchronises the wave as needed).
//
// accum_to_operand_a<true> (KeySwap) may return the A operand in a lane-dependent k order that matches a V
// tile stored with the key swap of LineOrder::pv_key_xor (stage_concept.hpp kPvKeySwap): it may only be
// contracted against B fragments loaded from such a tile. It saves work where the natural order needs a
// lane-dependent select (gfx11). Backends whose pv_key_xor is 0 return the natural order for both.
//
// accum_to_operand_a_rowsum<KeySwap>(c, scratch, part) returns the same fragment as accum_to_operand_a<KeySwap>
// and also adds, for every row, the sum of that row's values *as rounded to InT* (exactly the values the A
// operand carries) to `part`. A RowPartial is a row sum spread over the lanes that own the row (each lane holds
// the sum of its own elements): row_partial_scale multiplies every share by the row's value of a RowVec, and
// row_partial_total reduces the shares to a replicated RowVec (one cross-lane step, done once per tile).
// row_partial_fill(x) sets every share to x, so its total depends on the share count (the softmax only uses 0).
// Used by the softmax with RDNA_ATTN_ROWSUM_ROUNDED=1 (l from the rounded P, fused into the conversion).
#pragma once

#include <concepts>

#include "rdna_attn/types.hpp"

namespace rdna_attn::mma {

namespace detail {
// Probe arguments for the concept.
inline constexpr auto probe_elem = [](int, int, float&) {};
inline constexpr auto probe_elem_row = [](int, int, float&, float) {};
inline constexpr auto probe_row = [](int, float&) {};
inline constexpr auto probe_map2 = [](float a, float b) { return a + b; };
inline constexpr auto probe_pred2 = [](float a, float b) { return a > b; };
}  // namespace detail

template <class M>
concept MmaPolicy =
    requires {
      typename M::InT;
      typename M::AccT;
      typename M::FragA;   // kM x kK operand
      typename M::FragB;   // kK x kN operand
      typename M::FragC;   // kM x kN accumulator
      typename M::RowVec;  // one AccT per row of C
      typename M::LineOrder;  // storage order of Lines::Staged B tiles
      { M::LineOrder::kIdentity } -> std::convertible_to<bool>;
      { M::LineOrder::kStride8 } -> std::convertible_to<int>;
      { M::LineOrder::lds_row(0) } -> std::convertible_to<int>;
      { M::LineOrder::pv_key_xor(0) } -> std::convertible_to<int>;
      requires M::kM == 16 && M::kN == 16 && M::kK == 16;
      { M::kAccToAScratchBytes } -> std::convertible_to<int>;
      typename M::RowPartial;  // a row sum spread over the lanes owning the row (see "P -> A conversion")
    } &&
    requires(const typename M::InT* src, typename M::InT* scratch, int ld, Extent e, float v,
             typename M::FragA a, typename M::FragB b, typename M::FragC c,
             const typename M::FragC cc, typename M::FragC (&cs)[2], const typename M::FragC (&ccs)[2],
             typename M::RowVec r, float* dst_f, typename M::InT* dst_h, typename M::RowPartial part,
             const typename M::RowPartial cpart) {
      // Operand loads (Major::Row / Major::Col storage, see types.hpp), unbounded and bounded.
      { M::template load_a<Major::Row>(src, ld) } -> std::same_as<typename M::FragA>;
      { M::template load_a<Major::Col>(src, ld, e) } -> std::same_as<typename M::FragA>;
      { M::template load_b<Major::Row>(src, ld) } -> std::same_as<typename M::FragB>;
      { M::template load_b<Major::Col>(src, ld, e) } -> std::same_as<typename M::FragB>;
      // Same, with the memory space known (see "Memory space hint" above).
      { M::template load_a<Major::Row, Mem::Global>(src, ld, e) } -> std::same_as<typename M::FragA>;
      { M::template load_b<Major::Row, Mem::Global>(src, ld) } -> std::same_as<typename M::FragB>;
      { M::template load_b<Major::Row, Mem::Global>(src, ld, e) } -> std::same_as<typename M::FragB>;
      { M::template load_b<Major::Col, Mem::Lds>(src, ld) } -> std::same_as<typename M::FragB>;
      { M::template load_b<Major::Row, Mem::Lds>(src, ld) } -> std::same_as<typename M::FragB>;
      // Tiles stored in the backend's line order (see "Line order of B tiles").
      { M::template load_b<Major::Col, Mem::Lds, Lines::Staged>(src, ld) } -> std::same_as<typename M::FragB>;
      { M::template load_b<Major::Row, Mem::Lds, Lines::Staged>(src, ld) } -> std::same_as<typename M::FragB>;

      // c += a * b, and c = v everywhere.
      M::mma(c, a, b);
      M::fill(c, v);

      // Elementwise with logical coordinates: f(row, col, AccT& x) on every element of c / cs[*]
      // (for the array form col counts across the strip: col + 16*i for fragment i).
      M::for_each(c, detail::probe_elem);
      M::for_each(cs, detail::probe_elem);
      // Elementwise with the row's value of a RowVec: f(row, col, AccT& x, AccT row_value).
      M::apply_rows(c, r, detail::probe_elem_row);
      M::apply_rows(cs, r, detail::probe_elem_row);
      // x *= r[row].
      M::scale_rows(c, r);

      // Row reductions over one fragment or a strip of fragments.
      { M::row_reduce_max(cc) } -> std::same_as<typename M::RowVec>;
      { M::row_reduce_sum(cc) } -> std::same_as<typename M::RowVec>;
      { M::row_reduce_max(ccs) } -> std::same_as<typename M::RowVec>;
      { M::row_reduce_sum(ccs) } -> std::same_as<typename M::RowVec>;

      // RowVec algebra (no layout exposed): broadcast, elementwise map of 1..n RowVecs, and
      // f(row, AccT& x) on every row (e.g. to apply row validity or compute LSE).
      { M::row_fill(v) } -> std::same_as<typename M::RowVec>;
      { M::row_map(detail::probe_map2, r, r) } -> std::same_as<typename M::RowVec>;
      M::row_for_each(r, detail::probe_row);
      // Wave-uniform vote over the rows: true iff f(row values...) holds for any row (all lanes agree,
      // so the caller may branch on it with scalar control flow; lazy rescale in softmax.hpp).
      { M::row_any(detail::probe_pred2, r, r) } -> std::same_as<bool>;

      // P (f32, C layout) -> A operand (InT). `scratch`: per-wave LDS, kAccToAScratchBytes bytes.
      { M::accum_to_operand_a(cc, scratch) } -> std::same_as<typename M::FragA>;
      { M::template accum_to_operand_a<true>(cc, scratch) } -> std::same_as<typename M::FragA>;
      // Same, plus part[row] += sum of the row's values rounded to InT; RowPartial algebra.
      { M::accum_to_operand_a_rowsum(cc, scratch, part) } -> std::same_as<typename M::FragA>;
      { M::template accum_to_operand_a_rowsum<true>(cc, scratch, part) } -> std::same_as<typename M::FragA>;
      { M::row_partial_fill(v) } -> std::same_as<typename M::RowPartial>;
      M::row_partial_scale(part, r);
      { M::row_partial_total(cpart) } -> std::same_as<typename M::RowVec>;

      // Row-major stores of C converted to float or InT, unbounded and bounded.
      M::store_c(dst_f, ld, cc);
      M::store_c(dst_h, ld, cc, e);
      // Store one value per row: dst[row * stride] = r[row] for row < rows (each row written once).
      M::store_rows(dst_f, ld, r, e.rows);
    };

}  // namespace rdna_attn::mma
