// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Building blocks shared by the LDS stagers (transpose_lds.hpp, global_tr_fragments.hpp):
//
//   RowCopy<Cfg, LO>    the Row copy of one K/V block, global -> VGPR -> LDS ([Bc][ld] rows; key row r at
//                       LDS row staged_row<LO>(r), i.e. natural for LO = NaturalLines),
//                       16-byte vectors, coalesced along D, zero-filled tail rows. Same scheme as
//                       DirectLds (direct_lds.hpp), split into load_regs / store_regs so a stager can
//                       either do both at once (synchronous) or keep the registers in flight
//                       (register prefetch, LDS write deferred to wait<>).
//                       load_full (RDNA_ATTN_KV_FASTPATH): the same copy for a block whose Bc keys are all < seqlen_k,
//                       without predicate and zero-fill, addressed as a wave-uniform 64-bit base (SGPRs: K/V base +
//                       (blk * Bc + row step * j) * row bytes) plus a loop-invariant 32-bit per-thread byte offset
//                       (thread_offset, VGPR) -> saddr-form global_load_b128 with no per-block VALU.
//                       32-bit safety: the per-thread offset is < Bc * row_bytes; fast_ok() requires
//                       Bc * row_bytes <= 2^31 (else the caller keeps the checked path). Everything that can be large
//                       (batch, head, block * Bc * row_bytes) stays in the 64-bit uniform base.
//   PendingBlock<R>     one issued-but-not-yet-flushed block in registers + its stage and group.
//   select_stage(...)   pick a per-stage value without dynamic register-array indexing (which would
//                       spill to scratch): an unrolled chain of selects on a uniform stage index.
#pragma once

#include <cstdint>

#include "rdna_attn/config.hpp"
#include "rdna_attn/stage/stage_concept.hpp"

namespace rdna_attn::stage::detail {

using u32x4 = uint32_t __attribute__((ext_vector_type(4)));  // one 16-byte vector (8 x 16-bit)

// ---- Full-block loads (RDNA_ATTN_KV_FASTPATH): uniform block base + 32-bit offsets, no VALU address math ----
// The compiler never selects the global_load saddr form (SGPR base + 32-bit VGPR offset) for
// `uniform pointer + zext(offset)`: it computes the 64-bit address with v_add_co / v_add_co_ci per load
// (checked with a small probe kernel). Raw buffer loads express the split directly:
//   buffer_load_b128 vD, vOff, s[rsrc:rsrc+3], sOff offen
// with the descriptor built per block in SALU (base = the block's first row, num_records = the block's bytes),
// soffset = a uniform 32-bit row offset and voffset = the loop-invariant 32-bit per-thread offset.
// Descriptor word 3 as CK (include/ck/ck.hpp CK_BUFFER_RESOURCE_3RD_DWORD): 0x31004000 on gfx11 / gfx120x (raw
// buffer, OOB_SELECT 3, a valid 32-bit format). Every access of a full block is inside num_records, so the range
// check never triggers. Other targets (gfx1250, gfx10, SIMT-only builds): an ordinary global load of the same address.
#if defined(__GFX11__) || (defined(__GFX12__) && !defined(__gfx1250__))
#define RDNA_ATTN_KV_BUFFER_LOADS 1
struct BlockSrc {
  __amdgpu_buffer_rsrc_t rsrc;
};
__device__ __forceinline__ BlockSrc block_src(const char* block_base, uint32_t bytes) {
  return {__builtin_amdgcn_make_buffer_rsrc(const_cast<char*>(block_base), 0, int(bytes), 0x31004000)};
}
__device__ __forceinline__ u32x4 load16(const BlockSrc& s, uint32_t voff, uint32_t soff) {
  return __builtin_amdgcn_raw_buffer_load_b128(s.rsrc, voff, soff, 0);
}
#else
#define RDNA_ATTN_KV_BUFFER_LOADS 0
struct BlockSrc {
  const char* base;
};
__device__ __forceinline__ BlockSrc block_src(const char* block_base, uint32_t) { return {block_base}; }
__device__ __forceinline__ u32x4 load16(const BlockSrc& s, uint32_t voff, uint32_t soff) {
  return *reinterpret_cast<const u32x4*>(s.base + soff + voff);
}
#endif

template <class Cfg, class LO = NaturalLines>
struct RowCopy {
  using InT = typename Cfg::InT;
  static constexpr int kElemPerVec = 16 / int(sizeof(InT));            // 8
  static constexpr int kVecPerRow = Cfg::D / kElemPerVec;              // 16-byte vectors per key row
  static constexpr int kVecTotal = Cfg::Bc * kVecPerRow;
  static constexpr int kVecPerThread = (kVecTotal + Cfg::kThreads - 1) / Cfg::kThreads;
  static constexpr bool kEvenSplit = kVecTotal % Cfg::kThreads == 0;
  static_assert(Cfg::D % kElemPerVec == 0, "D rows must be whole 16-byte vectors");

  struct Regs {
    u32x4 r[kVecPerThread];
  };

  // ---- full-block fast path ----
  // Rows advance by kRowStep per j (thread i = tid + j * kThreads), so row(i) = tid / kVecPerRow + j * kRowStep.
  static constexpr bool kFastSplit = Cfg::kThreads % kVecPerRow == 0;
  static constexpr int kRowStep = Cfg::kThreads / kVecPerRow;
  static __device__ __forceinline__ bool fast_ok(int64_t row_bytes) {
    return kFastSplit && int64_t(Cfg::Bc) * row_bytes <= int64_t(1) << 31;
  }
  // Loop-invariant per-thread byte offset inside a block (row tid / kVecPerRow, 16-byte column tid % kVecPerRow).
  static __device__ __forceinline__ uint32_t thread_offset(int64_t row_bytes, int tid) {
    return uint32_t(tid / kVecPerRow) * uint32_t(row_bytes) + uint32_t(tid % kVecPerRow) * 16u;
  }
  // Requires: fast_ok(row_bytes), voff = thread_offset(row_bytes, tid), and either block `blk` full (rows = Bc) or
  // buffer loads (RDNA_ATTN_KV_BUFFER_LOADS) with rows = the block's valid keys: the descriptor's num_records is
  // rows * row_bytes, so the hardware range check returns 0 for every key row >= rows (tail zero-fill).
  // Vectors i >= kVecTotal (uneven split) are left unwritten: store() skips them too.
  static __device__ __forceinline__ void load_full(Regs& x, const InT* base, int64_t row_bytes, int blk,
                                                   uint32_t voff, int tid, int rows = Cfg::Bc) {
    const BlockSrc s = block_src(reinterpret_cast<const char*>(base) + int64_t(blk) * Cfg::Bc * row_bytes,
                                 uint32_t(rows * row_bytes));  // uniform, SALU
#pragma unroll
    for (int j = 0; j < kVecPerThread; ++j) {
      const int i = tid + j * Cfg::kThreads;
      if (kEvenSplit || i < kVecTotal)  // static unless the vectors do not split evenly over the threads
        x.r[j] = load16(s, voff, uint32_t(j * kRowStep * row_bytes));
    }
  }

  // Vector i = tid + j * kThreads: row i / kVecPerRow, 16-byte column i % kVecPerRow.
  static __device__ __forceinline__ void load(Regs& x, const InT* base, int64_t stride, int blk, int seqlen_k,
                                              int tid) {
#pragma unroll
    for (int j = 0; j < kVecPerThread; ++j) {
      const int i = tid + j * Cfg::kThreads;
      const int row = i / kVecPerRow, vc = i % kVecPerRow;
      const int key = blk * Cfg::Bc + row;
      u32x4 v = {0, 0, 0, 0};  // tail rows (key >= seqlen_k) stay zero
      if ((kEvenSplit || i < kVecTotal) && key < seqlen_k)
        v = *reinterpret_cast<const u32x4*>(base + int64_t(key) * stride + vc * kElemPerVec);
      x.r[j] = v;
    }
  }
  static __device__ __forceinline__ void store(InT* dst, int ld, const Regs& x, int tid) {
#pragma unroll
    for (int j = 0; j < kVecPerThread; ++j) {
      const int i = tid + j * Cfg::kThreads;
      const int row = staged_row<LO>(i / kVecPerRow), vc = i % kVecPerRow;  // per-thread constant
      if (kEvenSplit || i < kVecTotal) *reinterpret_cast<u32x4*>(dst + row * ld + vc * kElemPerVec) = x.r[j];
    }
  }
};

template <class Regs>
struct PendingBlock {
  Regs regs;
  bool valid = false;
  int stage = 0;
  int group = 0;
};
struct NoPending {};

template <int N, class T>
__device__ __forceinline__ T select_stage(const T (&v)[N], int stage) {
  T r = v[0];
#pragma unroll
  for (int s = 1; s < N; ++s) r = stage == s ? v[s] : r;
  return r;
}
template <int N, class T>
__device__ __forceinline__ void assign_stage(T (&v)[N], int stage, T x) {
#pragma unroll
  for (int s = 0; s < N; ++s)
    if (stage == s) v[s] = x;
}

}  // namespace rdna_attn::stage::detail
