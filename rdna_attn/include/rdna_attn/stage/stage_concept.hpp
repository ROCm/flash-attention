// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// The K/V stager: gets K and V blocks from global memory to the MMA B operands of the whole
// workgroup, usually through LDS.
//
// One stager object per workgroup handles *both* K and V, because on every backend the copies share
// a completion mechanism (vmcnt for global loads, tensorcnt for TDM) and the bookkeeping of what is
// still in flight must see both. The kernel loop drives it through four operations modelled after
// commit-group style async copies, so that a synchronous copy, a register-prefetch pipeline and the
// asynchronous gfx1250 Tensor Data Mover (descriptor-based global->LDS DMA with its own wait
// counter) all fit the same loop:
//
//   issue<Kv::K>(blk, stage)  start copying KV block `blk` (keys [blk*Bc, blk*Bc + Bc)) of K into
//                             buffer `stage` (0 <= stage < kStages). Called by *all* threads of
//                             the workgroup with uniform arguments; the stager decides who does
//                             what (all lanes cooperatively, or one lane issuing a TDM descriptor).
//                             Precondition: no wave will read buffer (K, stage) again before the
//                             matching wait — the kernel guarantees it with a workgroup barrier
//                             (a preceding wait<> or __syncthreads()) after the last read.
//   commit()                  close the current group of issues (possibly empty).
//   wait<N>()                 block until at most N most recently committed groups are still in
//                             flight, then make the completed data visible to the whole workgroup
//                             (this includes the workgroup barrier). May do real work: a register-
//                             prefetch stager writes its staged registers to LDS here.
//   operand access            see "Operand delivery" below.
//
// ---- Operand delivery (per operand, compile time) ------------------------------------------------
//   template <Kv> static constexpr Delivery kDelivery;
//   template <Kv> static constexpr Major    kLdsMajor;    (only meaningful for Delivery::Lds)
//
// Delivery::Lds — the block lives in LDS, the kernel reads B fragments with Mma::load_b:
//   tile<Kv>(stage) -> SmemTile   the logical Bc x D block X(key, d) stored in order kLdsMajor<Kv>
//                                  (types.hpp: Row = [Bc][ld] natural copy, Col = [D][ld] transposed).
//   Valid after the wait that completed the group. The kernel derives the load order itself
//   (K is read as Xᵀ, V as X), so a stager may store either operand in either order, e.g. V
//   transposed so that P·V reads are contiguous per lane on RDNA3.
//   Optional line order (types.hpp "Lines"): `using LineOrder` (default NaturalLines) and
//   `template <Kv> static constexpr Lines kLdsLines` (default Lines::Logical, read via lds_lines_v). With
//   kLdsLines<W> == Lines::Staged the B operand's lines (keys of K, d of a transposed V: the storage rows
//   that the MMA reads as contiguous lines) are stored in LineOrder within every 16-row group of the tile,
//   and the kernel loads them with Mma::load_b<..., Lines::Staged>. The stager must then be built with the
//   MMA's order (KvStagerFor checks S::LineOrder == Mma::LineOrder). gfx11 needs it to keep its permuted
//   accumulator layout free of LDS bank conflicts (mma/wmma_gfx11.hpp).
//   Optional `static constexpr bool kPvKeySwap` (default false, read via pv_key_swap_v): V is stored in "P
//   order": key k of logical V line n (column d of the V tile) sits at key k ^ LineOrder::pv_key_xor(n % 16)
//   of its 16-key group (tails included). The kernel then converts P with Mma::accum_to_operand_a<true>, which
//   may skip work (gfx11: the select). Requires V delivered through LDS and LineOrder == Mma::LineOrder. The
//   swap is applied to the whole zero-filled tile, so the kernel's unbounded V loads see a consistent tile.
//
// Delivery::Fragments — the stager hands out MMA B fragments directly (LDS bypass, e.g. RDNA4
// global_load_tr straight into VGPRs, or a register-resident V block):
//   template <Kv W, class Mma> Mma::FragB fragment(int stage, int key0, int d0) const
//     wave-level (all lanes of a wave, uniform arguments). key0 / d0 are multiples of 16, key0
//     relative to the block in `stage`. Returns exactly what the LDS path would produce:
//       W == K:  B(k, n) = K[block key key0 + n][d0 + k]   (the Kᵀ tile of S = Q·Kᵀ)
//       W == V:  B(k, n) = V[block key key0 + k][d0 + n]   (the V tile of O += P·V)
//     with keys >= seqlen_k reading as 0. Callable between the wait that completed `stage` and
//     the next issue into `stage`. The stager builds the fragment with Mma's loads (e.g.
//     Mma::load_b<Major::Row, Mem::Global>, which gfx12 can implement with global_load_tr_b128)
//     or from registers it filled itself — it may depend on Mma's layout, the kernel never does.
// A stager may mix deliveries (e.g. K via LDS, V as fragments). issue/commit/wait still apply to
// fragment operands (they may be no-ops, or prefetch into registers).
//
// Tails: rows of the last block at or beyond seqlen_k are zero-filled (in LDS or in the
// fragments), never left stale, so S columns there are finite (and get masked) and V rows contribute
// exactly 0 to P·V even if a P entry were non-zero. D is a compile-time multiple of 16, never partial.
//
// A synchronous stager may implement issue() as a blocking copy and wait<N>() as a barrier.
// Groups complete in commit order (true for vmcnt loads and for tensorcnt), so wait<N> can be a
// single s_waitcnt with an immediate count. wait<N> with N >= the number of groups in flight
// (including N > groups ever committed) waits for nothing, but still performs the barrier.
//
// Optional trait `static constexpr bool kDeferredLdsWrite` (default false, read via
// defers_lds_write_v<S>): true means issue() never writes LDS (it only starts loads into private
// storage, e.g. registers) and the LDS writes of a group happen inside the wait<> that completes it,
// before that wait's barrier. For such a stager the issue() precondition relaxes to: the target
// buffer must no longer be read by any wave when the completing wait<> is called. This lets the
// kernel prefetch block j+1 while computing on block j even with a single LDS buffer (Stages == 1).
// Deferred stagers keep at most one issued-but-unflushed block per operand, so the kernel never has
// more than one block in flight with them.
//
// The kernel's schedule (fwd_kernel.hpp, kv_pipeline) issues K and V of a block in one group.
//
// Optional trait `static constexpr bool kSplitPhase` (default false, read via split_phase_v<S>): the split-phase
// schedule of kv_pipeline (one LDS stage, Delivery::Lds for both operands). K and V get separate register stages
// and are written to LDS at different points of a block, so that each load overlaps compute:
//   top of block j:  land<K>() (K(j) registers -> LDS), barrier
//                    issue<V>(j)                         V(j) loads overlap S(j) = Q·K(j)ᵀ
//   mid (after S):   land<V>() (V(j) -> LDS), barrier
//                    issue<K>(j + 1)                     K(j+1) loads overlap the softmax and P·V(j)
// Still two barriers per block and one LDS buffer per operand: K's tile is free once every wave is past the mid
// barrier (S(j) read it), V's once every wave is past the next top barrier (P·V(j) read it). issue<W>() only starts
// loads into the stager's registers (it never touches LDS); land<W>() writes the pending block of W (the s_waitcnt
// is implied by the register use). commit() / wait<N>() are not used by this schedule.
#pragma once

#include <concepts>
#include <cstdint>

#include "rdna_attn/types.hpp"

namespace rdna_attn::stage {

enum class Kv { K, V };
enum class Delivery { Lds, Fragments };

// Global source for one (batch, kv-head): pointers to key 0 of that head, layout [seqlen_k][D] with
// D contiguous and `row_stride` elements between consecutive keys (H_k * D for BSHD).
template <class T>
struct KvSource {
  const T* k;
  const T* v;
  int64_t k_row_stride;
  int64_t v_row_stride;
  int seqlen_k;
};

// Protocol + per-operand traits. Constructor contract (not expressible in the concept):
//   S(typename S::InT* lds, const KvSource<typename S::InT>& src)
// where `lds` is a 16-byte aligned LDS region of S::kLdsBytes bytes owned by the stager (may be 0
// bytes if nothing is staged in LDS). All threads of the workgroup construct the stager with the
// same arguments.
template <class S>
concept KvStager =
    requires {
      typename S::InT;
      typename S::Config;  // the FwdConfig it was built for (Bc, D, kSmemLd, kThreads, ...)
      { S::kStages } -> std::convertible_to<int>;
      { S::kLdsBytes } -> std::convertible_to<int>;
      { S::template kDelivery<Kv::K> } -> std::convertible_to<Delivery>;
      { S::template kDelivery<Kv::V> } -> std::convertible_to<Delivery>;
      { S::template kLdsMajor<Kv::K> } -> std::convertible_to<Major>;
      { S::template kLdsMajor<Kv::V> } -> std::convertible_to<Major>;
    } &&
    std::constructible_from<S, typename S::InT*, const KvSource<typename S::InT>&> &&
    requires(S& s, int blk, int stage) {
      s.template issue<Kv::K>(blk, stage);
      s.template issue<Kv::V>(blk, stage);
      s.commit();
      s.template wait<0>();
    };

// kLdsLines<W> of a stager (optional member, default Lines::Logical).
template <class S, Kv W>
consteval Lines lds_lines() {
  if constexpr (requires { S::template kLdsLines<W>; })
    return S::template kLdsLines<W>;
  else
    return Lines::Logical;
}
template <class S, Kv W>
inline constexpr Lines lds_lines_v = lds_lines<S, W>();

namespace detail {
template <class S, class Mma, Kv W>
consteval bool provides_operand() {
  if constexpr (S::template kDelivery<W> == Delivery::Lds) {
    if constexpr (lds_lines_v<S, W> == Lines::Staged) {
      if constexpr (!requires { typename S::LineOrder; }) return false;
      else if constexpr (!std::same_as<typename S::LineOrder, typename Mma::LineOrder>) return false;
    }
    return requires(const S& s, int stage) {
      { s.template tile<W>(stage) } -> std::same_as<SmemTile<typename S::InT>>;
    };
  }
  else
    return requires(const S& s, int stage, int key0, int d0) {
      { s.template fragment<W, Mma>(stage, key0, d0) } -> std::same_as<typename Mma::FragB>;
    };
}
// kPvKeySwap (V in P order) needs V in LDS, stored with the MMA's line order.
template <class S, class Mma>
consteval bool pv_order_ok() {
  if constexpr (requires { S::kPvKeySwap; }) {
    if constexpr (S::kPvKeySwap) {
      if constexpr (S::template kDelivery<Kv::V> != Delivery::Lds || !requires { typename S::LineOrder; })
        return false;
      else
        return std::same_as<typename S::LineOrder, typename Mma::LineOrder>;
    }
  }
  return true;
}
}  // namespace detail

// A stager usable with MMA policy Mma: every operand is accessible the way it is delivered (Lines::Staged
// operands and a P-order V in the MMA's line order).
template <class S, class Mma>
concept KvStagerFor = KvStager<S> && std::same_as<typename S::InT, typename Mma::InT> &&
                      detail::provides_operand<S, Mma, Kv::K>() && detail::provides_operand<S, Mma, Kv::V>() &&
                      detail::pv_order_ok<S, Mma>();

template <class S>
consteval bool pv_key_swap() {
  if constexpr (requires { S::kPvKeySwap; })
    return S::kPvKeySwap;
  else
    return false;
}
template <class S>
inline constexpr bool pv_key_swap_v = pv_key_swap<S>();

// K/V copy mode of an issue (stagers with kKvFastPath, RDNA_ATTN_KV_FASTPATH != 0; others ignore it):
//   Auto     the stager checks whether the block is full (all Bc keys < seqlen_k) with a wave-uniform branch
//   Full     the caller guarantees a full block and fast_ok() (32-bit offsets cannot overflow, see copy.hpp):
//            no per-element predicate, no zero-fill
//   Checked  the general path (predicate + zero-fill), the only one with RDNA_ATTN_KV_FASTPATH == 0
enum class CopyMode { Auto, Full, Checked };

template <class S>
consteval bool kv_fast_path() {
  if constexpr (requires { S::kKvFastPath; })
    return S::kKvFastPath;
  else
    return false;
}
template <class S>
inline constexpr bool kv_fast_path_v = kv_fast_path<S>();

template <class S>
consteval bool split_phase() {
  if constexpr (requires { S::kSplitPhase; })
    return S::kSplitPhase;
  else
    return false;
}
template <class S>
inline constexpr bool split_phase_v = split_phase<S>();

template <class S>
consteval bool defers_lds_write() {
  if constexpr (requires { S::kDeferredLdsWrite; })
    return S::kDeferredLdsWrite;
  else
    return false;
}
template <class S>
inline constexpr bool defers_lds_write_v = defers_lds_write<S>();

}  // namespace rdna_attn::stage
