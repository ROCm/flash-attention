// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// GlobalTrFragments: the RDNA4 (gfx12) "V bypass" stager. K goes through LDS in its natural Row
// order (exactly like DirectLds); V never touches LDS: each wave builds its P·V B fragments straight
// from global memory with Mma::load_b<Major::Row, Mem::Global>.
//
// On gfx12 built with -DRDNA_ATTN_GFX12_GLOBAL_TR=1, WmmaGfx12::load_b<Row, Mem::Global> is ONE
// global_load_tr_b128 per lane per 16x16 fragment: the hardware does the Row -> B-operand transpose
// during the load (see wmma_gfx12.hpp for the address pattern), so V needs neither an LDS round trip
// nor a transposing copy. Everywhere else (gfx11, simt, gfx12 without the flag) the same call is the
// generic per-lane gather (16 / 8 strided 2-byte global loads per lane): correct, slow, and exactly
// the code path that the TR instruction replaces, so this stager's logic (block bookkeeping, tails,
// pipelining) is fully testable on gfx1100.
//
// Trade-offs of bypassing LDS for V
//   + no V LDS buffer (LDS = K only: Stages = 2 fits for D = 128, Bc = 64), no V copy instructions,
//     no workgroup barrier dependence for V.
//   - every wave loads the whole V block itself: NumWaves x the global (L0/L2) traffic of V that a
//     shared LDS copy would have; the L0 vector cache / L2 serve the repeats.
//   - the V loads are issued inside the P·V loop (in fragment()), after the softmax, so their latency
//     is only hidden by other waves and by whatever the compiler hoists. The issue() of V is
//     bookkeeping only. (Open option: prefetch the V fragments of block j+1 into VGPRs during block
//     j - costs (Bc/16)(D/16) fragments x 4 VGPRs on gfx12, x 8 on gfx11, twice over; feasible for
//     D = 64 only.)
//
// Tails: a 16-key sub-tile with fewer than 16 valid keys (only in the last block) uses the bounded
// Mma::load_b (generic, zero-fills keys >= seqlen_k and never reads them); full sub-tiles use the
// unbounded (TR) load. The TR instruction has no per-element predicate, and its register layout is
// the backend's business, so the stager cannot zero individual elements afterwards.
//
// Flavours: GlobalTrFragments<Cfg> (synchronous K copy) and GlobalTrFragmentsRegPrefetch<Cfg> (K
// loaded into registers in issue(), written to LDS in wait<>, kDeferredLdsWrite = true). In the
// deferred flavour the V block number of an issue is also only published by the wait<> that
// completes its group: with Stages = 1 the kernel issues block j+1 into stage 0 while still
// computing on block j from stage 0, so fragment() must keep returning block j until then.
// Requirements: as DirectLds; for the TR path additionally 16-byte aligned V rows (row stride % 8 == 0,
// which fwd_torch.hpp enforces).
#pragma once

#include <cstdint>
#include <type_traits>

#include "rdna_attn/arch.hpp"
#include "rdna_attn/config.hpp"
#include "rdna_attn/stage/detail/copy.hpp"
#include "rdna_attn/stage/stage_concept.hpp"
#include "rdna_attn/types.hpp"

namespace rdna_attn::stage {

template <class Cfg, bool RegPrefetch = false, class LO = NaturalLines>
class GlobalTrFragmentsImpl {
 public:
  using Config = Cfg;
  using InT = typename Cfg::InT;
  using LineOrder = LO;  // K rows in LDS (stage_concept.hpp); V fragments are logical
  template <Kv W>
  static constexpr Lines kLdsLines = W == Kv::K ? Lines::Staged : Lines::Logical;
  static constexpr int kStages = Cfg::Stages;
  static constexpr bool kDeferredLdsWrite = RegPrefetch;
  template <Kv W>
  static constexpr Delivery kDelivery = W == Kv::K ? Delivery::Lds : Delivery::Fragments;
  template <Kv>
  static constexpr Major kLdsMajor = Major::Row;  // K; meaningless for V (fragments)

  static constexpr int kKTile = Cfg::Bc * Cfg::kSmemLd;
  static constexpr int kLdsBytes = kStages * kKTile * int(sizeof(InT));  // K only
  static_assert(kLdsBytes <= DeviceTraits::kLdsBytes, "K LDS buffers exceed the LDS budget");

  __device__ GlobalTrFragmentsImpl(InT* lds, const KvSource<InT>& src)
      : lds_(lds), src_(src), tid_(threadIdx.x) {}

  template <Kv W>
  __device__ void issue(int blk, int stage) {
    if constexpr (W == Kv::K) {
      if constexpr (!RegPrefetch) {
        typename KCopy::Regs r;
        KCopy::load(r, src_.k, src_.k_row_stride, blk, src_.seqlen_k, tid_);
        KCopy::store(tile<Kv::K>(stage).ptr, Cfg::kSmemLd, r, tid_);
      } else {
        if (pk_.valid) flush_k();
        KCopy::load(pk_.regs, src_.k, src_.k_row_stride, blk, src_.seqlen_k, tid_);
        pk_.valid = true;
        pk_.stage = stage;
        pk_.group = n_committed_;
      }
    } else {
      if constexpr (!RegPrefetch) {
        detail::assign_stage(v_blk_, stage, blk);  // V is read on demand by fragment()
      } else {
        if (pv_.valid) detail::assign_stage(v_blk_, pv_.stage, pv_.regs);
        pv_.regs = blk;
        pv_.valid = true;
        pv_.stage = stage;
        pv_.group = n_committed_;
      }
    }
  }

  __device__ void commit() { ++n_committed_; }

  template <int N>
  __device__ void wait() {
    if constexpr (RegPrefetch) {
      const int keep_from = n_committed_ - N;
      if (pk_.valid && pk_.group < keep_from) flush_k();
      if (pv_.valid && pv_.group < keep_from) {
        detail::assign_stage(v_blk_, pv_.stage, pv_.regs);
        pv_.valid = false;
      }
    }
    __syncthreads();
  }

  template <Kv W>
  __device__ SmemTile<InT> tile(int stage) const {
    static_assert(W == Kv::K, "V is delivered as fragments");
    return {lds_ + stage * kKTile, Cfg::kSmemLd};
  }

  // B(k, n) = V[block key key0 + k][d0 + n], keys >= seqlen_k read as 0. Wave-level, uniform args.
  template <Kv W, class Mma>
  __device__ typename Mma::FragB fragment(int stage, int key0, int d0) const {
    static_assert(W == Kv::V, "K is delivered through LDS");
    const int key = detail::select_stage(v_blk_, stage) * Cfg::Bc + key0;
    const InT* p = src_.v + int64_t(key) * src_.v_row_stride + d0;
    const int ld = int(src_.v_row_stride);
    if (Cfg::EvenN) return Mma::template load_b<Major::Row, Mem::Global>(p, ld);
    const int rows = src_.seqlen_k - key;
    return rows >= 16 ? Mma::template load_b<Major::Row, Mem::Global>(p, ld)
                      : Mma::template load_b<Major::Row, Mem::Global>(p, ld, Extent{rows, 16});
  }

 private:
  using KCopy = detail::RowCopy<Cfg, LO>;
  using KPending = std::conditional_t<RegPrefetch, detail::PendingBlock<typename KCopy::Regs>, detail::NoPending>;
  using VPending = std::conditional_t<RegPrefetch, detail::PendingBlock<int>, detail::NoPending>;

  __device__ void flush_k() {
    KCopy::store(tile<Kv::K>(pk_.stage).ptr, Cfg::kSmemLd, pk_.regs, tid_);
    pk_.valid = false;
  }

  InT* lds_;
  KvSource<InT> src_;
  int tid_;
  int n_committed_ = 0;
  int v_blk_[kStages] = {};  // V block number held by each stage (uniform; select_stage, no scratch)
  [[no_unique_address]] KPending pk_{};
  [[no_unique_address]] VPending pv_{};
};

template <class Cfg, class LO = NaturalLines>
using GlobalTrFragments = GlobalTrFragmentsImpl<Cfg, false, LO>;
template <class Cfg, class LO = NaturalLines>
using GlobalTrFragmentsRegPrefetch = GlobalTrFragmentsImpl<Cfg, true, LO>;

namespace detail {
using GtrChk1 = FwdConfig<64, 64, 128, _Float16, float, 2>;
using GtrChk2 = FwdConfig<128, 64, 64, __bf16, float, 1>;
}  // namespace detail
static_assert(KvStager<GlobalTrFragments<detail::GtrChk1>> && KvStager<GlobalTrFragmentsRegPrefetch<detail::GtrChk1>>);
static_assert(KvStager<GlobalTrFragments<detail::GtrChk2>> && KvStager<GlobalTrFragmentsRegPrefetch<detail::GtrChk2>>);

}  // namespace rdna_attn::stage
