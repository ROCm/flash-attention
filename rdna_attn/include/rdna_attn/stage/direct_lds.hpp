// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// DirectLds: workgroup-cooperative global -> VGPR -> LDS staging of K/V blocks (no TDM, no async
// copy engine). This is the RDNA2/3/4 stager.
//
// Copy scheme (both variants)
//   The K (or V) block is Bc rows of D 2-byte elements (fp16 or bf16), i.e. Bc * D/8 vectors of 16 bytes. Vector `i` goes to
//   thread (i % kThreads): consecutive threads read consecutive 16-byte chunks of a row, so global
//   loads are coalesced (D*2 contiguous bytes per key) and the LDS stores (ds_store_b128) are
//   contiguous too. Row r of the block is key blk*Bc + r; rows >= seqlen_k are not loaded and 0 is
//   stored instead (tail zero-fill). The LDS row stride is Config::kSmemLd (D + pad).
//   Requirements: source base pointers and row strides 16-byte aligned; 1D block of exactly
//   Config::kThreads threads.
//
// Two flavours, selected by the second template parameter:
//
//   DirectLds<Cfg>              (RegPrefetch = false)  "synchronous":
//     issue() does load -> store immediately (the thread stalls on vmcnt right there; the compiler
//     inserts s_waitcnt vmcnt). wait<N>() is just the workgroup barrier that publishes the LDS
//     writes. With Stages == 2 the other buffer can still be read by the MMAs while a later issue()
//     writes, so one barrier per block suffices; with Stages == 1 the kernel adds a barrier before
//     re-issuing (see stage_concept.hpp). Latency is hidden only by occupancy.
//
//   DirectLdsRegPrefetch<Cfg>   (RegPrefetch = true)  classic RDNA3 register-prefetch pipelining:
//     issue() only loads into VGPRs (global_load_b128 x kVecPerThread, no wait) and returns, so the
//     loads fly while the wave does MMAs / softmax on the previous block. wait<N>() writes the
//     registers to LDS (ds_store_b128) and then barriers. The first use of each register by the
//     ds_store makes the compiler emit the s_waitcnt vmcnt(k) itself, as late as possible. We
//     deliberately rely on this compiler-managed vmcnt instead of hand-written s_waitcnt: it is
//     exact by construction, and wait<N>'s N counts *commit groups* which a stager with registers as
//     its backing store maps to "flush every pending group older than the newest N" - a uniform
//     branch plus stores, not an immediate operand. Cost: kVecPerThread*4 VGPRs per operand in flight
//     (D=128, Bc=64, 128 threads: 8 vecs = 32 VGPRs each for K and V).
//     The registers are the second buffer, so Stages == 1 already overlaps loads with compute;
//     Stages == 2 additionally lets the flush of block j+1 target the buffer not being read.
//   Loop recipe: issue<K>(j+1); issue<V>(j+1); commit(); ...compute on block j...; wait<0>()
//   (LDS stores + barrier) before consuming j+1. At most one outstanding issue per operand: a second
//   issue<Kv> before its flush performs the earlier flush itself.
//
// LDS layout: [ K stage 0 | ... | K stage S-1 | V stage 0 | ... ], each tile Bc * kSmemLd elements.
// Line order (third template parameter LO, stage_concept.hpp): K key row r is stored at LDS row
// staged_row<LO>(r) (kLdsLines<K> = Staged), a per-thread constant row index; V lines (columns) stay in place
// (read with a strided gather that the MMA permutes for free), but V is stored in P order (kPvKeySwap for
// non-identity LO): the 16-byte vector of d columns 8vc..8vc+7 of key row r goes to row r ^ pv_key_xor(8vc % 16).
//
// Full-block fast path (RDNA_ATTN_KV_FASTPATH != 0): as TransposeLds (transpose_lds.hpp) and RowCopy::load_full
// (detail/copy.hpp): full blocks load without predicate and zero-fill from a uniform base + 32-bit thread offset.
#pragma once

#include <cstdint>
#include <type_traits>

#include "rdna_attn/arch.hpp"
#include "rdna_attn/config.hpp"
#include "rdna_attn/stage/detail/copy.hpp"
#include "rdna_attn/stage/stage_concept.hpp"
#include "rdna_attn/types.hpp"

namespace rdna_attn::stage {

namespace detail {
// The register type of the DirectLds copy. Not replaced by detail::u32x4 (copy.hpp) on purpose: with the ext-vector type
// the Direct* kernels compile to different code (signed instead of unsigned compares, a different register assignment;
// compile-only comparison on gfx1100 / gfx1151 / gfx1201), so the swap would not be a pure clean-up.
struct alignas(16) Vec16 {
  uint32_t x, y, z, w;
};
}  // namespace detail

template <class Cfg, bool RegPrefetch = false, class LO = NaturalLines>
class DirectLdsImpl {
 public:
  using Config = Cfg;
  using InT = typename Cfg::InT;
  using LineOrder = LO;
  template <Kv W>
  static constexpr Lines kLdsLines = W == Kv::K ? Lines::Staged : Lines::Logical;
  static constexpr bool kPvKeySwap = !LO::kIdentity;
  static constexpr int kStages = Cfg::Stages;
  static constexpr int kLdsBytes = Cfg::kKvLdsBytes;
  // Optional KvStager trait (stage_concept.hpp): the prefetch flavour writes LDS only in wait<>().
  static constexpr bool kDeferredLdsWrite = RegPrefetch;
  template <Kv>
  static constexpr Delivery kDelivery = Delivery::Lds;
  template <Kv>
  static constexpr Major kLdsMajor = Major::Row;  // natural [Bc][kSmemLd] copy of both K and V
  static_assert(kLdsBytes <= DeviceTraits::kLdsBytes, "K/V LDS buffers exceed the LDS budget");

  // Same vector -> thread map as RowCopy (rows coalesced along D); its constants, not a second copy of them.
  using Copy = detail::RowCopy<Cfg, LO>;
  static constexpr int kVecPerRow = Copy::kVecPerRow;  // 16-byte vectors per key row
  static constexpr int kVecTotal = Copy::kVecTotal;
  static constexpr int kVecPerThread = Copy::kVecPerThread;
  static constexpr bool kEvenSplit = Copy::kEvenSplit;

#if RDNA_ATTN_KV_FASTPATH
  static constexpr bool kKvFastPath = true;
  __device__ DirectLdsImpl(InT* lds, const KvSource<InT>& src) : lds_(lds), src_(src), tid_(threadIdx.x) {
    const int64_t kb = src.k_row_stride * int64_t(sizeof(InT)), vb = src.v_row_stride * int64_t(sizeof(InT));
    fast_ok_ = Copy::fast_ok(kb) && Copy::fast_ok(vb);
    voff_k_ = Copy::thread_offset(kb, tid_);
    voff_v_ = Copy::thread_offset(vb, tid_);
  }
  __device__ int full_blocks() const {  // see TransposeLds
#if RDNA_ATTN_KV_FASTPATH == 4 && RDNA_ATTN_KV_BUFFER_LOADS
    return fast_ok_ ? (src_.seqlen_k + Cfg::Bc - 1) / Cfg::Bc : 0;
#else
    return fast_ok_ ? src_.seqlen_k / Cfg::Bc : 0;
#endif
  }
#else
  __device__ DirectLdsImpl(InT* lds, const KvSource<InT>& src) : lds_(lds), src_(src), tid_(threadIdx.x) {}
#endif

  template <Kv which, CopyMode M = CopyMode::Auto>
  __device__ void issue(int blk, int stage) {
    if constexpr (!RegPrefetch) {
      detail::Vec16 r[kVecPerThread];
      load_regs<which, M>(blk, r);
      store_regs<which>(stage, r);
    } else {
      auto& p = pend<which>();
      if (p.valid) flush<which>();     // keep the one-outstanding-issue invariant
      load_regs<which, M>(blk, p.r);   // no wait here
      p.valid = true;
      p.stage = stage;
      p.group = n_committed_;
    }
  }

  __device__ void commit() { ++n_committed_; }

  // At most N most recent groups may still be outside LDS afterwards; then barrier.
  template <int N>
  __device__ void wait() {
    if constexpr (RegPrefetch) {
      const int keep_from = n_committed_ - N;  // groups with id < keep_from must be in LDS
      if (pk_.valid && pk_.group < keep_from) flush<Kv::K>();
      if (pv_.valid && pv_.group < keep_from) flush<Kv::V>();
    }
    __syncthreads();
  }

  template <Kv which>
  __device__ SmemTile<InT> tile(int stage) const {
    return {buf<which>(stage), Cfg::kSmemLd};
  }

 private:
  struct Pending {
    detail::Vec16 r[kVecPerThread];
    bool valid = false;
    int stage = 0;
    int group = 0;
  };
  struct Empty {};

  template <Kv which>
  __device__ InT* buf(int stage) const {
    return lds_ + ((which == Kv::K ? 0 : kStages) + stage) * (Cfg::Bc * Cfg::kSmemLd);
  }
  template <Kv which>
  __device__ auto& pend() {
    if constexpr (which == Kv::K) return pk_;
    else return pv_;
  }

  // Global -> registers. Vector i = tid + j*kThreads; row = i / kVecPerRow (coalesced along D).
  template <Kv which, CopyMode M>
  __device__ void load_regs(int blk, detail::Vec16 (&r)[kVecPerThread]) const {
#if RDNA_ATTN_KV_FASTPATH
    if constexpr (M != CopyMode::Checked) {
#if RDNA_ATTN_KV_FASTPATH == 4 && RDNA_ATTN_KV_BUFFER_LOADS
      const bool any_block = M == CopyMode::Full || fast_ok_;  // range-checked buffer loads zero-fill the tail
#else
      const bool any_block = false;
#endif
      if (any_block || M == CopyMode::Full || (fast_ok_ && (blk + 1) * Cfg::Bc <= src_.seqlen_k)) {  // uniform
        typename Copy::Regs x;
        Copy::load_full(x, which == Kv::K ? src_.k : src_.v,
                        (which == Kv::K ? src_.k_row_stride : src_.v_row_stride) * int64_t(sizeof(InT)), blk,
                        which == Kv::K ? voff_k_ : voff_v_, tid_,
                        any_block ? min(Cfg::Bc, src_.seqlen_k - blk * Cfg::Bc) : Cfg::Bc);
#pragma unroll
        for (int j = 0; j < kVecPerThread; ++j) r[j] = __builtin_bit_cast(detail::Vec16, x.r[j]);
        return;
      }
    }
#endif
    const InT* base = which == Kv::K ? src_.k : src_.v;
    const int64_t stride = which == Kv::K ? src_.k_row_stride : src_.v_row_stride;
#pragma unroll
    for (int j = 0; j < kVecPerThread; ++j) {
      const int i = tid_ + j * Cfg::kThreads;
      const int row = i / kVecPerRow, vc = i % kVecPerRow;
      const int key = blk * Cfg::Bc + row;
      detail::Vec16 v{0, 0, 0, 0};  // tail rows (key >= seqlen_k) stay zero
      if ((kEvenSplit || i < kVecTotal) && key < src_.seqlen_k)
        v = *reinterpret_cast<const detail::Vec16*>(base + int64_t(key) * stride + vc * (16 / sizeof(InT)));
      r[j] = v;
    }
  }
  // Registers -> LDS (ds_store_b128).
  template <Kv which>
  __device__ void store_regs(int stage, const detail::Vec16 (&r)[kVecPerThread]) const {
    InT* dst = buf<which>(stage);
#pragma unroll
    for (int j = 0; j < kVecPerThread; ++j) {
      const int i = tid_ + j * Cfg::kThreads;
      const int vc = i % kVecPerRow;  // rows: per-thread constants
      const int row = which == Kv::K ? staged_row<LO>(i / kVecPerRow)
                                     : (i / kVecPerRow) ^ LO::pv_key_xor((vc * (16 / int(sizeof(InT)))) & 15);
      if (kEvenSplit || i < kVecTotal)
        *reinterpret_cast<detail::Vec16*>(dst + row * Cfg::kSmemLd + vc * (16 / sizeof(InT))) = r[j];
    }
  }
  template <Kv which>
  __device__ void flush() {
    auto& p = pend<which>();
    store_regs<which>(p.stage, p.r);
    p.valid = false;
  }

  InT* lds_;
  KvSource<InT> src_;
  int tid_;
  int n_committed_ = 0;
  [[no_unique_address]] std::conditional_t<RegPrefetch, Pending, Empty> pk_{};
  [[no_unique_address]] std::conditional_t<RegPrefetch, Pending, Empty> pv_{};
#if RDNA_ATTN_KV_FASTPATH
  bool fast_ok_ = false;
  uint32_t voff_k_ = 0, voff_v_ = 0;
#endif
};

template <class Cfg, class LO = NaturalLines>
using DirectLds = DirectLdsImpl<Cfg, false, LO>;
template <class Cfg, class LO = NaturalLines>
using DirectLdsRegPrefetch = DirectLdsImpl<Cfg, true, LO>;

namespace detail {
using ChkCfg1 = FwdConfig<64, 64, 128, _Float16, float, 1>;
using ChkCfg2 = FwdConfig<64, 32, 64, _Float16, float, 2>;
using ChkCfgBf = FwdConfig<64, 64, 64, __bf16, float, 2>;
}  // namespace detail
static_assert(KvStager<DirectLds<detail::ChkCfgBf>>);
static_assert(KvStager<DirectLdsRegPrefetch<detail::ChkCfgBf>>);
static_assert(KvStager<DirectLds<detail::ChkCfg1>>);
static_assert(KvStager<DirectLds<detail::ChkCfg2>>);
static_assert(KvStager<DirectLdsRegPrefetch<detail::ChkCfg1>>);
static_assert(KvStager<DirectLdsRegPrefetch<detail::ChkCfg2>>);

}  // namespace rdna_attn::stage
