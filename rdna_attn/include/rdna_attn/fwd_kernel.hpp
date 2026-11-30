// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// The FA2 forward kernel, written once for every (Config, Mma, Stager).
//
// Grid (ceil(Sq / Br), Hq, B) (workgroup -> tile mapping: decode_workgroup()), Config::kThreads threads = Br / 16 waves. Each wave owns 16 query
// rows (FA2 Q-split: no inter-wave reduction). Per wave:
//   Q (16 x D) -> registers once (D/16 A fragments, unscaled).
//   for each KV block j (Bc keys), staged into LDS by the workgroup:
//     S = Q·Kᵀ (16 x Bc, fp32)   mask (key tail / causal)   online softmax (softmax.hpp; with
//     RDNA_ATTN_LAZY_RESCALE=1 the O rescale is a wave-uniform branch, skipped when no row's max moved by more
//     than the threshold)
//     P -> A fragments           O (16 x D, fp32) += P·V
//     (causal, RDNA_ATTN_CAUSAL_WAVE_SKIP=1: a wave only stages, without math, the trailing blocks that lie
//     entirely right of its diagonal; the workgroup stages every block up to the diagonal of its last row)
//   O /= l, store O (InT) and LSE (fp32, natural log).
// GQA/MQA: kv head = q head / (Hq / Hk). Layout (B, S, H, D) with element strides, D contiguous.
//
// ---- KV pipeline (kv_pipeline) -------------------------------------------------------------------
// K and V of one block are always issued in the same commit group, so a TDM stager can implement
// wait<N> as s_wait_tensorcnt(2N). Trade-off: V is not in flight separately while S/softmax run, so
// a stager without prefetch exposes the V load latency together with K's. Prefetching the whole
// next block (both K and V) during the current block's compute hides both, which is what the
// pipelined schedules below do; splitting K and V into separate groups would only pay off without
// any block-level prefetch.
//
// With lookahead L (blocks issued ahead of the one being consumed) and a stage ring of S buffers:
//   L = 1           for deferred-write stagers (DirectLdsRegPrefetch: registers are the extra buffer)
//   L = S - 1       otherwise (S = 1: L = 0, plain load-then-compute)
//   prologue: issue blocks 0 .. L-1, one commit each
//   iteration j:
//     [L == 0] issue(j); commit
//     wait<max(L - 1, 0)>          block j is in LDS and visible (barrier)
//     [L >= 1] issue(j + L) into buffer (j + L) % S (if it exists); commit (always: keeps the count)
//     compute on buffer j % S
//     [S == 1] __syncthreads()     every wave is done reading the single buffer before it is
//                                  rewritten (by the next issue, or the next wait's flush)
// Why the barriers suffice: for S >= 2 the buffer (j + L) % S written in iteration j was last read
// in iteration j + L - S <= j - 1, and the barrier inside iteration j's wait separates the two.
//
// K/V copy fast path (RDNA_ATTN_KV_FASTPATH, stagers with kKvFastPath; stage_concept.hpp CopyMode): only the
// block containing key seqlen_k - 1 can be partial, so with n_full = min(n_blocks, seqlen_k / Bc) at most one
// block is checked (n_blocks - n_full <= 1) - unless the stager disallows the fast path (full_blocks() == 0 when its
// 32-bit offsets could overflow), then every block is checked. Control-flow variants, for the L == 0 pipeline (S == 1):
//   1  peel:  for j < n_full: issue<Full>(j) ...;  if (n_full < n_blocks) one checked iteration (the last block);
//             plus a checked loop for the disallowed case
//   2  one loop as above, issue<Auto>: the stager branches on (blk + 1) * Bc <= seqlen_k (wave-uniform)
//   3  hoist: for j < n_full: issue<Full>;  for j in [n_full, n_blocks): issue<Checked>   (a loop, not an if)
// 1 and 3 duplicate the consume body (code size); pipelines with L >= 1 (prefetch / two stages) always use 2.
//   4  as 3, but full_blocks() covers every block (the partial last one too): the descriptor's num_records = the
//      block's valid bytes and the hardware range check zero-fills the tail (gfx11 / gfx120x). The checked loop
//      then only runs when the 32-bit offsets could overflow (full_blocks() == 0).
//
// Split-phase schedule (stagers with kSplitPhase, stage_concept.hpp; stager "transpose_sp"): K of block j+1 is loaded
// during the softmax and P·V of block j and stored at the top barrier of block j+1; V of block j is loaded during
// S(j) and stored at a mid-block barrier right after S(j) (consume calls mid() there). Two barriers per block as in
// the other single-stage schedules. Full blocks (the K/V fast path) run that overlapped loop (split again at n_math
// for the causal wave skip, the staging-only part still landing both operands); the cold blocks (the partial last
// block, or all blocks when full_blocks() == 0) load K and V together and are always consumed.
//
// Causal wave skip (RDNA_ATTN_CAUSAL_WAVE_SKIP, kv_pipeline<kSplit = true>): the blocks this wave computes are a
// prefix j < n_math of the workgroup's n_blocks (n_math: the wave's own causal block count; the rest lie entirely
// right of its diagonal, P = 0). The main loop (the full-block loop of the K/V fast path, the single loop
// otherwise) is split at n_math into a math loop and a staging-only loop with the same issue / commit / wait /
// barrier sequence, calling skip(j) instead of consume, so the hot loop has no extra branch and the waves still
// issue, wait and barrier in lockstep. The cold checked loop of the fast path is not split (always consumed).
// Exact: skip(j) replays the softmax state change of an all -inf block bit for bit.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

#include "rdna_attn/arch.hpp"
#include "rdna_attn/config.hpp"
#include "rdna_attn/mask.hpp"
#include "rdna_attn/mma/mma_concept.hpp"
#include "rdna_attn/softmax.hpp"
#include "rdna_attn/stage/stage_concept.hpp"
#include "rdna_attn/types.hpp"

namespace rdna_attn {

template <class InT>
struct FwdParams {
  const InT* q;
  const InT* k;
  const InT* v;
  InT* o;
  float* lse;  // (B, Hq, Sq) contiguous
  // Element strides: batch, sequence (row), head. Row strides must be multiples of 8 elements and
  // the base pointers 16-byte aligned (vectorised loads); the last dim is contiguous.
  int64_t q_batch, q_head, k_batch, k_head, v_batch, v_head, o_batch, o_head;
  int q_row, k_row, v_row, o_row;
  int seqlen_q, seqlen_k, h_q, h_k;
  float scale_log2;  // softmax_scale * log2(e), > 0
  // Workgroup dispatch order, see decode_workgroup(): -1 = automatic (default), 0 = legacy (q blocks fastest,
  // then heads, then batch), G > 0 = head-group swizzle with G query heads per group.
  int wg_order = kWgOrderAuto;
#if RDNA_ATTN_LAZY_STATS
  // Debug counters of the lazy rescale (measurement builds only, RDNA_ATTN_LAZY_STATS=1), summed over the waves
  // with at least one valid query row: [0] KV blocks visited, [1] blocks rescaled (incl. the first block of a
  // wave, which always initializes), [2] waves. nullptr: not counted.
  unsigned long long* lazy_stats = nullptr;
#endif
};

// kSplit (causal wave skip): blocks j >= n_math (wave-uniform, <= n_blocks) are staged with the workgroup but not
// consumed by this wave; skip(j) runs instead (no LDS access). Without kSplit n_math and skip are unused.
// consume(j, stage, mid): mid() must be called once after S = Q·Kᵀ and before the first P·V operand read (it is a
// no-op except for the split-phase schedule, where it lands V(j) behind a barrier and issues K(j+1)).
template <bool kSplit = false, class Stager, class Consume, class Skip>
__device__ __forceinline__ void kv_pipeline(Stager& st, int n_blocks, int n_math, Consume&& consume, Skip&& skip) {
  using stage::Kv;
  constexpr int S = Stager::kStages;
  constexpr bool kDeferred = stage::defers_lds_write_v<Stager>;
  constexpr int L = kDeferred ? 1 : S - 1;
  static_assert(!kDeferred || S <= 2, "deferred stagers hold one block in flight: Stages > 2 is useless");
  auto issue = [&](int blk) {
    st.template issue<Kv::K>(blk, blk % S);
    st.template issue<Kv::V>(blk, blk % S);
  };
  auto nomid = [] {};
  if constexpr (stage::split_phase_v<Stager>) {
    static_assert(S == 1, "the split-phase schedule uses one LDS stage");
    // Hot (full) blocks [0, nh): K(j+1) and V(j) in flight across compute, see the header.
    int nh = 0;
#if RDNA_ATTN_KV_FASTPATH == 1 || RDNA_ATTN_KV_FASTPATH == 3 || RDNA_ATTN_KV_FASTPATH == 4
    if constexpr (stage::kv_fast_path_v<Stager>) nh = min(n_blocks, st.full_blocks());
    if (nh > 0) st.template issue<Kv::K, stage::CopyMode::Full>(0, 0);
    auto hot = [&]<bool kMath>(int j) {
      st.template land<Kv::K>();
      __syncthreads();  // K(j) visible; every wave is done with P·V(j-1): V's tile is free
      st.template issue<Kv::V, stage::CopyMode::Full>(j, 0);
      __builtin_amdgcn_sched_barrier(0);  // keep V(j)'s loads here (the scheduler would sink them to the end of S)
      auto mid = [&] {
        st.template land<Kv::V>();
        __syncthreads();  // V(j) visible; every wave is done with S(j): K's tile is free
        if (j + 1 < nh) st.template issue<Kv::K, stage::CopyMode::Full>(j + 1, 0);
        __builtin_amdgcn_sched_barrier(0);  // keep K(j+1)'s loads ahead of the softmax and P·V
      };
      if constexpr (kMath) {
        consume(j, 0, mid);
      } else {
        mid();
        skip(j);
      }
    };
    const int a = kSplit ? min(nh, n_math) : nh;
    for (int j = 0; j < a; ++j) hot.template operator()<true>(j);
    if constexpr (kSplit)
      for (int j = a; j < nh; ++j) hot.template operator()<false>(j);
#endif
    // Cold blocks [nh, n_blocks): K and V loaded together, then stored behind a barrier; always consumed (a fully
    // masked block is exact when consumed, as in the fast path's checked loop).
    for (int j = nh; j < n_blocks; ++j) {
      st.template issue<Kv::K, stage::CopyMode::Checked>(j, 0);
      st.template issue<Kv::V, stage::CopyMode::Checked>(j, 0);
      __syncthreads();  // every wave is done with the previous block: both tiles are free
      st.template land<Kv::K>();
      st.template land<Kv::V>();
      __syncthreads();
      consume(j, 0, nomid);
    }
    return;
  }
#if RDNA_ATTN_KV_FASTPATH == 1 || RDNA_ATTN_KV_FASTPATH == 3 || RDNA_ATTN_KV_FASTPATH == 4
  if constexpr (L == 0 && stage::kv_fast_path_v<Stager>) {
    static_assert(S == 1, "L == 0 implies a single LDS stage");
    auto step = [&]<stage::CopyMode M, bool kMath = true>(int j) {
      st.template issue<Kv::K, M>(j, 0);
      st.template issue<Kv::V, M>(j, 0);
      st.commit();
      st.template wait<0>();
      if constexpr (kMath)
        consume(j, 0, nomid);
      else
        skip(j);
      __syncthreads();
    };
    const int n_full = min(n_blocks, st.full_blocks());  // 0 if the 32-bit offsets could overflow
    if constexpr (kSplit) {
      // Full blocks: math up to n_math, then staging only. The checked blocks (the partial last block, or every
      // block when full_blocks() == 0) are always consumed, exactly as without the skip: consuming a fully masked
      // block is exact too, and splitting this cold loop as well made the compiler schedule it (and so the whole
      // kernel) with up to 60 more VGPRs.
      const int a = min(n_full, n_math);
      for (int j = 0; j < a; ++j) step.template operator()<stage::CopyMode::Full>(j);
      for (int j = a; j < n_full; ++j) step.template operator()<stage::CopyMode::Full, false>(j);
      for (int j = n_full; j < n_blocks; ++j) step.template operator()<stage::CopyMode::Checked>(j);
      return;
    }
    for (int j = 0; j < n_full; ++j) step.template operator()<stage::CopyMode::Full>(j);
#if RDNA_ATTN_KV_FASTPATH == 1
    if (n_blocks - n_full <= 1) {  // the usual case: at most the last block is partial
      if (n_full < n_blocks) step.template operator()<stage::CopyMode::Checked>(n_full);
    } else {  // fast path not allowed (full_blocks() == 0: 32-bit offsets could overflow): all blocks checked
      for (int j = n_full; j < n_blocks; ++j) step.template operator()<stage::CopyMode::Checked>(j);
    }
#else
    for (int j = n_full; j < n_blocks; ++j) step.template operator()<stage::CopyMode::Checked>(j);
#endif
    return;
  }
#endif
#pragma unroll
  for (int i = 0; i < L; ++i) {
    if (i < n_blocks) issue(i);
    st.commit();  // even if empty: group i <-> block i keeps wait<L - 1> exact for short sequences
  }
  auto iteration = [&]<bool kMath>(int j) {
    if constexpr (L == 0) {
      issue(j);
      st.commit();
    }
    st.template wait<(L > 0 ? L - 1 : 0)>();
    if constexpr (L > 0) {
      if (j + L < n_blocks) issue(j + L);
      st.commit();
    }
    if constexpr (kMath)
      consume(j, j % S, nomid);
    else
      skip(j);
    if constexpr (S == 1) __syncthreads();
  };
  const int n_m = kSplit ? n_math : n_blocks;
  for (int j = 0; j < n_m; ++j) iteration.template operator()<true>(j);
  if constexpr (kSplit)
    for (int j = n_m; j < n_blocks; ++j) iteration.template operator()<false>(j);
}

// B operand (Mma::kK x Mma::kN) at (key0, d0) of the KV block in `stage`, however the stager delivers
// it (stage_concept.hpp): K gives the Kᵀ tile of S = Q·Kᵀ, V the V tile of O += P·V.
template <class Mma, stage::Kv W, class Stager>
__device__ __forceinline__ typename Mma::FragB kv_operand(const Stager& st, int stage_idx, int key0, int d0) {
  if constexpr (Stager::template kDelivery<W> == stage::Delivery::Fragments) {
    return st.template fragment<W, Mma>(stage_idx, key0, d0);
  } else {
    // X(key, d) is stored in order Sm; K is consumed as B = Xᵀ (k = d, n = key), V as B = X
    // (k = key, n = d). Both have their origin at X(key0, d0).
    constexpr Major Sm = Stager::template kLdsMajor<W>;
    constexpr Major Bm = W == stage::Kv::K ? transposed(Sm) : Sm;
    const SmemTile<typename Mma::InT> t = st.template tile<W>(stage_idx);
    return Mma::template load_b<Bm, Mem::Lds, stage::lds_lines_v<Stager, W>>(tile_ptr<Sm>(t.ptr, t.ld, key0, d0),
                                                                              t.ld);
  }
}

struct WgTile {
  int mb, h, b;  // query block, query head, batch
};

// Maps the hardware dispatch order (blockIdx.x fastest, then y, then z) onto (query block, head, batch).
// Legacy order (wg_order == 0): mb = x, h = y, b = z. Otherwise heads are swizzled in groups of G: the G
// heads of a group are dispatched fastest, then the query blocks, then the next group, then the batch.
// All workgroups resident at once then read the K/V of G (not 1) heads, whose rows sit G * D * 2 bytes
// apart instead of at the same addresses; at long Sk and 4 KiB-multiple row strides that restores the
// L2 hit rate. Causal: the heaviest (last) query block of a group goes first.
// Auto (wg_order < 0): G counts KV heads (G * Hq / Hk query heads) and G = max(8, pow2ceil(Sk * D / 2^18)),
// with 2^19 instead of 2^18 for causal. gfx1151 only: non-causal Sk >= kGfx1151WgFullSk starts from 16
// instead of 8 (kGfx1151WgFullG). Pure index remap: the output is bit-identical for every order.
// Assumes nq * Hq * batch < 2^31 and Sk * D < 2^31.
#if defined(__gfx1151__)
// gfx1151 (Radeon 8060S, 32 MiB last-level cache), measured with 16 heads: non-causal G = 16 against the
// G = 8 of the shared rule, D = 64 S = 16384 / 32768: +11% / +51%, D = 128 S = 16384: +17% (S = 32768 is
// G = 16 already). The threshold is Sk, not Sk * D: D = 128 S = 8192 (same Sk * D as D = 64 S = 16384)
// loses 23% with G = 16. Causal keeps the shared rule (G = 16 loses 16-34% at D = 128).
inline constexpr int kGfx1151WgFullSk = 16384;
inline constexpr int kGfx1151WgFullG = 16;
#endif
template <class Cfg, class InT>
__device__ __forceinline__ WgTile decode_workgroup(const FwdParams<InT>& p) {
  if (p.wg_order == 0) return {int(blockIdx.x), int(blockIdx.y), int(blockIdx.z)};
  const int nq = gridDim.x, hq = gridDim.y;
  int g = p.wg_order;
  if (g < 0) {
    const int need = (p.seqlen_k * Cfg::D) >> (18 + int(Cfg::Causal));
    g = 8;
#if defined(__gfx1151__)
    if (!Cfg::Causal && p.seqlen_k >= kGfx1151WgFullSk) g = kGfx1151WgFullG;
#endif
    while (g < need) g <<= 1;
    g = min(g, p.h_k) * (p.h_q / p.h_k);  // <= Hq: no int overflow for a large GQA ratio
  }
  g = min(g, hq);
  const int lin = blockIdx.x + nq * (blockIdx.y + hq * blockIdx.z);  // position in the dispatch order
  const int b = lin / (nq * hq);
  const int r = lin - b * (nq * hq);
  const int gi = r / (nq * g);         // head group
  const int rem = r - gi * (nq * g);   // position inside the group
  const int gs = min(g, hq - gi * g);  // the last group might be smaller
  const int m = rem / gs;
  return {Cfg::Causal ? nq - 1 - m : m, gi * g + rem % gs, b};
}

template <class Cfg, class Mma, class Stager>
__global__ void __launch_bounds__(Cfg::kThreads) fwd_kernel(const FwdParams<typename Cfg::InT> p) {
  static_assert(mma::MmaPolicy<Mma> && stage::KvStagerFor<Stager, Mma>);
  static_assert(std::is_same_v<typename Mma::InT, typename Cfg::InT> && std::is_same_v<typename Stager::Config, Cfg>);
  using InT = typename Cfg::InT;
  using FragA = typename Mma::FragA;
  using FragC = typename Mma::FragC;
  // MMA tile shape. S = Q·Kᵀ: M = query rows, K = D, N = keys. O += P·V: M = query rows, K = keys,
  // N = D. P is the S accumulator reused as an A operand, so its N must equal the PV K.
  constexpr int kM = Mma::kM, kN = Mma::kN, kK = Mma::kK;
  static_assert(kN == kK, "accum_to_operand_a turns a kM x kN accumulator into a kM x kK operand");
  // EXTENSION-POINT LIMITATION: one wave owns exactly kWaveTileM (16) query rows, which FwdConfig
  // bakes into NumWaves = Br / 16 and kThreads. A policy with kM != 16 needs FwdConfig to take the
  // per-wave row count from the policy (or several M tiles per wave) first.
  static_assert(kM == kWaveTileM, "FwdConfig assumes 16 query rows per wave");
  static_assert(Cfg::D % kK == 0 && Cfg::D % kN == 0 && Cfg::Bc % kN == 0, "tiles must divide D and Bc");
  constexpr int kQt = Cfg::D / kK;   // Q (A operand) fragments along D
  constexpr int kOt = Cfg::D / kN;   // O (accumulator) fragments along D
  constexpr int kNt = Cfg::Bc / kN;  // S / P fragments along the KV block
  constexpr int kScratch = Mma::kAccToAScratchBytes;
  static_assert(Stager::kLdsBytes + Cfg::NumWaves * kScratch <= DeviceTraits::kLdsBytes, "LDS budget");
  assert_wave32();

  __shared__ alignas(16) InT smem[Stager::kLdsBytes / sizeof(InT)];
  __shared__ alignas(16) InT scratch[kScratch > 0 ? Cfg::NumWaves * kScratch / sizeof(InT) : 1];

  const WgTile tile = decode_workgroup<Cfg>(p);
  const int mb = tile.mb, h = tile.h, b = tile.b;
  const int wave = threadIdx.x / kWaveSize;
  const int hk = h / (p.h_q / p.h_k);
  const int m0 = mb * Cfg::Br + wave * kM;  // first query row of this wave
  const int rows = p.seqlen_q - m0;         // valid rows of this wave (<= 0: none, >= kM: all)
  InT* const wave_scratch = scratch + wave * (kScratch / int(sizeof(InT)));

  // ---- Q -> registers (unscaled) ----
  FragA qf[kQt];
  {
    const InT* q = p.q + b * p.q_batch + h * p.q_head + int64_t(m0) * p.q_row;
#pragma unroll
    for (int i = 0; i < kQt; ++i)
      qf[i] = (Cfg::EvenM || rows >= kM)
                  ? Mma::template load_a<Major::Row>(q + kK * i, p.q_row)
                  : Mma::template load_a<Major::Row>(q + kK * i, p.q_row, Extent{rows, kK});
  }

  Stager st(smem, stage::KvSource<InT>{p.k + b * p.k_batch + hk * p.k_head, p.v + b * p.v_batch + hk * p.v_head,
                                       p.k_row, p.v_row, p.seqlen_k});
  const Mask<Cfg::Causal, Cfg::EvenN> mask{p.seqlen_q, p.seqlen_k};
  const int n_blocks = mask.n_blocks(min(mb * Cfg::Br + Cfg::Br, p.seqlen_q) - 1, Cfg::Bc);

  FragC o[kOt];
#pragma unroll
  for (int i = 0; i < kOt; ++i) Mma::fill(o[i], 0.f);
  OnlineSoftmax<Mma> sm(p.scale_log2);
#if RDNA_ATTN_LAZY_STATS
  unsigned n_rescaled = 0;  // wave-uniform
#endif

  // Causal wave skip: this wave consumes only the blocks up to the diagonal of its own last row (n_math <= n_blocks);
  // the later ones (e.g. the workgroup's last block for the upper waves) lie entirely right of its diagonal: all
  // scores -inf, P = 0, O += 0·V adds nothing (finite V). kv_pipeline still stages them with the workgroup (same
  // issues, waits and barriers) and calls skip_block instead of the consume step: no MMAs, LDS reads, P conversion.
  // m0 is wave-uniform; readfirstlane keeps the loop bounds scalar.
  constexpr bool kWaveSkip = Cfg::Causal && RDNA_ATTN_CAUSAL_WAVE_SKIP;
  const int n_math = kWaveSkip ? min(n_blocks, mask.n_blocks(__builtin_amdgcn_readfirstlane(m0) + kM - 1, Cfg::Bc))
                               : n_blocks;

  // What an all -inf block does to the softmax state, bit for bit (OnlineSoftmax::skip_masked: O and l times alpha,
  // VALU only, no score tile; nothing with the lazy rescale).
  auto skip_block = [&](int) { sm.skip_masked(o); };

  kv_pipeline<kWaveSkip>(st, n_blocks, n_math, [&](int j, int stage_idx, auto&& mid) {
    const int n0 = j * Cfg::Bc;

    // S = Q·Kᵀ (with the natural Row LDS layout, Kᵀ is read Col-major: contiguous per lane).
    FragC s[kNt];
#pragma unroll
    for (int n = 0; n < kNt; ++n) {
      Mma::fill(s[n], 0.f);
#pragma unroll
      for (int d = 0; d < kQt; ++d)
        Mma::mma(s[n], qf[d], kv_operand<Mma, stage::Kv::K>(st, stage_idx, kN * n, kK * d));
    }
    mid();  // split-phase schedule: V(j) to LDS + barrier, K(j+1) loads issued (no-op otherwise)
    if (mask.needs_mask(n0, Cfg::Bc, m0)) mask.template apply<Mma>(s, m0, n0);

#if RDNA_ATTN_LAZY_STATS
    n_rescaled += sm.update(s, o) ? 1u : 0u;
#else
    sm.update(s, o);
#endif

    FragA pa[kNt];
#pragma unroll
    for (int n = 0; n < kNt; ++n)  // P order: natural, or matching a key-swapped V (stage_concept.hpp kPvKeySwap)
      pa[n] = sm.template convert_p<stage::pv_key_swap_v<Stager>>(s[n], wave_scratch);  // (+ rounded row sum)

    // O += P·V. EXTENSION POINT: with the natural Row LDS layout this B operand is
    // read Row-major, i.e. each lane gathers a column of V (16 strided 2-byte LDS reads per fragment
    // on gfx11). Alternatives plug in through the stager without touching this loop:
    //   * kLdsMajor<V> = Col (V transposed in LDS by the stager): contiguous per-lane reads;
    //   * Delivery::Fragments for V (LDS bypass, e.g. gfx12 global_load_tr straight to registers);
    //   * transposing LDS reads (gfx950/gfx1250 ds_read_tr) inside Mma::load_b<Row, Mem::Lds>.
#pragma unroll
    for (int d = 0; d < kOt; ++d)
#pragma unroll
      for (int n = 0; n < kNt; ++n)
        Mma::mma(o[d], pa[n], kv_operand<Mma, stage::Kv::V>(st, stage_idx, kK * n, kN * d));
  }, skip_block);

  const typename Mma::RowVec lse = sm.finalize(o);
  if (rows <= 0) return;
#if RDNA_ATTN_LAZY_STATS
  if (p.lazy_stats && lane_id() == 0) {
    atomicAdd(p.lazy_stats + 0, (unsigned long long)n_blocks);
    atomicAdd(p.lazy_stats + 1, (unsigned long long)n_rescaled);
    atomicAdd(p.lazy_stats + 2, 1ull);
  }
#endif
  InT* const out = p.o + b * p.o_batch + h * p.o_head + int64_t(m0) * p.o_row;
#pragma unroll
  for (int d = 0; d < kOt; ++d) {
    if (Cfg::EvenM || rows >= kM)
      Mma::store_c(out + kN * d, p.o_row, o[d]);
    else
      Mma::store_c(out + kN * d, p.o_row, o[d], Extent{rows, kN});
  }
  Mma::store_rows(p.lse + (int64_t(b) * p.h_q + h) * p.seqlen_q + m0, 1, lse, rows);
}

template <class Cfg, class Mma, class Stager>
void launch_fwd(const FwdParams<typename Cfg::InT>& p, int batch, hipStream_t stream) {
  const dim3 grid((p.seqlen_q + Cfg::Br - 1) / Cfg::Br, p.h_q, batch);
  fwd_kernel<Cfg, Mma, Stager><<<grid, Cfg::kThreads, 0, stream>>>(p);
}

}  // namespace rdna_attn
