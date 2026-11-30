// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// TransposeLds: the RDNA3 production stager. K is staged in its natural Row order (exactly like
// DirectLds), V is staged *transposed* (Col order, [D][Bc + 8]) so that the P·V B operand is read with
// contiguous 16-byte LDS loads instead of 16 strided 2-byte loads per lane.
//
// ---- Why transpose V ----------------------------------------------------------------------------
// The B operand of O += P·V is B(k, n) = V(key0 + k, d0 + n). Every backend's B fragment holds, per
// lane, a line along k for a fixed n (wmma_gfx11: b[k] = B(k, l % 16), 16 values). In the natural Row
// layout V(key, d) = ptr[key * ld + d], that line is a column of the tile: 16 ds_load_u16 at stride
// ld per fragment. In the Col layout V(key, d) = ptr[d * ld + key] the same line is 16 consecutive
// elements: Mma::load_b<Major::Col> (kernel: kv_operand with kLdsMajor<V> = Col) compiles to two
// ds_load_b128 (detail::load_line<16, Contig = true>). Per KV block and wave that is
// (Bc/16)·(D/16)·2 LDS instructions instead of ·16: 8x fewer for V, and V is read by every wave.
// The price is paid once per block by the copy: a transpose of a Bc x D tile.
//
// ---- Transpose scheme: 8x8 register transpose, then 16-byte LDS stores ---------------------------
// Unit of work ("group"): 8 consecutive keys x 8 consecutive d (8 x 16 bytes). A thread
//   1. loads its group with 8 global_load_b128 (row j = key 8g + j, columns 8c .. 8c + 7),
//   2. transposes the 8x8 block of 16-bit values in registers: output row i (= d 8c + i) packs the
//      pairs (key 2q, key 2q + 1) of column i into dword q, one v_perm_b32 each:
//          out[i].dword[q] = perm(in[2q + 1].dword[i / 2], in[2q].dword[i / 2],
//                                 i even ? 0x05040100 (low halves) : 0x07060302 (high halves))
//      i.e. 32 v_perm_b32 per group = 4 VALU ops per 16 bytes,
//   3. writes 8 ds_store_b128: out[i] -> V_lds[(8c + i) * ld + 8g .. + 7] (16-byte aligned: ld and 8g
//      are multiples of 8).
// So the transposed copy issues exactly as many global loads and LDS stores as the plain copy
// (one b128 each per 16 bytes) and adds 4 v_perm per 16 bytes.
// Alternatives considered:
//   * strided 2-byte LDS stores (ds_store_b16 / ds_store_b16_d16_hi, no VALU): 8 LDS store
//     instructions per 16 bytes instead of 1. LDS issue bandwidth is the scarce resource on this path
//     (every wave also reads K and V from LDS), so trading 8 LDS ops for 4 VALU ops is the better deal.
//   * pairs only (2 keys x 8 d, 8 v_perm -> 8 ds_store_b32): same VALU, 4x the LDS store instructions.
//   * cross-lane transposes (ds_bpermute / v_permlane): ds_bpermute goes through the LDS crossbar
//     anyway; a thread-private 8x8 block needs no lane exchange at all.
// Cost: one group (32 VGPRs) live per in-flight group; groups per thread = ceil(Bc·D/64 / threads)
// (D=128, Bc=64, 128 threads: 1). With fewer groups than threads (e.g. D=64, Bc=32, Br=128) some
// threads have no V group (they still copy K); the copy instruction count is unchanged.
//
// ---- Thread -> group mapping and LDS bank conflicts ---------------------------------------------
// Model: LDS = 64 banks x 4 bytes; a wave32 ds_*_b128 is served 16 lanes per cycle (16 x 16 B =
// 256 B, all banks once), so 16 lanes must hit 16 distinct 16-byte bank groups ("units", address /
// 16 mod 16). (The analysis also holds for a 32-bank, 8-lanes-per-cycle model.)
// Group index gi = tid + j·kThreads -> key group g = gi % (Bc/8) (fastest), d chunk c = gi / (Bc/8).
// The V tile row stride is ld = Bc + 8 elements, i.e. ldu = ld/8 = Bc/8 + 1 units; ldu is ODD for
// every Bc that is a multiple of 16 (Bc/8 even).
//   Reads  (load_b<Col>, lane n reads 16 B at row d0 + n, the same key offset): units n·ldu + const,
//          n = 0..15, distinct mod 16 because ldu is odd -> conflict-free (lanes 16..31 replicate
//          lanes 0..15: same addresses, broadcast). With pad 0 (ldu even) this would be 2..16-way.
//   Writes (store i of every thread, row 8c + i, units (8c + i)·ldu + g):
//     Bc = 64: a 16-lane phase = 8 key groups x 2 chunks: units 8c·ldu + 9i + g -> g spans 8
//              consecutive units and 8·ldu ≡ 8 (mod 16) separates the two chunks: conflict-free in the
//              natural line order (NaturalLines, gfx12). With the gfx11 order (PiLines) the two chunks
//              land on rows 2i and 2i + 1 instead (see "Line order" below): 2-way, as for Bc = 32.
//     Bc = 128: one 16-lane phase = 16 consecutive units of one row: conflict-free.
//     Bc = 32: 4 key groups x 4 chunks; 8c·ldu mod 16 only takes 2 values -> 2-way conflict on the
//              store (the reads stay conflict-free). Accepted: stores happen once per block, the
//              reads NumWaves times; fixing it needs a per-lane row rotation = lane-dependent
//              register selects (32 v_cndmask) in the transpose.
//   The obvious alternative mapping (d chunk fastest, which coalesces global loads perfectly) puts
//   16 lanes on 16 rows 8 apart: units 8c·ldu + ... take 2 values mod 16 for ANY pad -> 8-way store
//   conflicts. Hence key groups fastest. Cost on the global side: one global_load_b128 instruction
//   covers 8 keys x (16 lanes / (Bc/8)) x 16 B, e.g. 8 rows x 64 contiguous bytes for Bc = 64,
//   D = 128 (2 cache-line halves per row per wave); the 8 loads of a group touch the same lines,
//   which the L0 vector cache absorbs.
//   K uses the natural copy (row stride D + 8 elements, ldu = D/8 + 1 odd). Its reads are conflict-free; its
//   stores are conflict-free for D = 128 (one 16-lane phase = 16 consecutive units of one row) but 2-way for
//   D = 64 (a phase = 8 vectors of each of two rows, ldu = 9 apart: units 9r .. 9r + 7 and 9r + 9 .. 9r + 16
//   share 9r mod 16), in both line orders and in DirectLds alike.
//
// ---- Flavours (second template parameter, as DirectLds) ------------------------------------------
//   TransposeLds<Cfg>              synchronous: issue() = load, (transpose,) store; wait<> = barrier.
//   TransposeLdsSplit<Cfg>         split-phase (stage_concept.hpp kSplitPhase, kv_pipeline's split schedule):
//                                  issue<W>() only starts W's loads into registers, land<W>() transposes / stores
//                                  them; K of block j+1 is loaded during the softmax and P·V of block j, V of
//                                  block j during S = Q·Kᵀ of block j. One stage. Registers in flight per thread:
//                                  4·kVecPerThread (K, across P·V) and 32·kGroupsPerThread (V, across S).
//   TransposeLdsRegPrefetch<Cfg>   issue() only starts the global loads into registers
//                                  (kDeferredLdsWrite = true); wait<> transposes and stores, then
//                                  barriers. The transpose runs in wait<>, after the loads landed, so
//                                  issue() never stalls on vmcnt. Registers in flight per thread:
//                                  4·kVecPerThread (K) + 32·kGroupsPerThread (V) VGPRs.
// Stages = 1 or 2 (LDS ring), see stage_concept.hpp / fwd_kernel.hpp kv_pipeline.
//
// LDS layout: [ K stage 0 | ... | K stage S-1 | V stage 0 | ... | V stage S-1 ]
//   K tile: [Bc][D + SmemPad] (Row),  V tile: [D][Bc + 8] (Col).
// Line order (third template parameter LO, stage_concept.hpp): both operands are read as contiguous lines
// (K: key rows, V: d rows), so both are stored in LO (kLdsLines = Staged): key row r at row staged_row<LO>(r),
// d row 8c + i at staged_row<LO>(8c) + LO::kStride8 * i. Per-thread constant addresses; for the gfx11 order
// (PiLines) the 8 rows of a V group are every other row (stride 2), and a 16-lane store phase (8 key groups x 2
// chunks c, c + 1 of one 16-row group) writes rows 2i and 2i + 1, i.e. units 2i·ldu + 0..7 and 2i·ldu + ldu + 0..7:
// for Bc = 64 (ldu = 9) the two 8-unit windows share one unit mod 16, so the store is 2-way conflicted (twice the
// conflict-free cycles); the reads are unaffected (conflict-free). A conflict-free PiLines store would need a
// different thread -> group map.
// V is stored in P order (kPvKeySwap for non-identity LO): the key group g of chunk c goes to key columns
// 8 (g ^ (pv_key_xor(8c % 16) / 8)), i.e. the two 8-key halves of each 16 keys swap places for odd chunks
// (d % 16 >= 8 with PiLines). A permutation of the 16-byte units inside each row: it adds no store conflict.
// Requirements: as DirectLds (16-byte aligned base pointers and row strides, 1D block of
// Config::kThreads threads), 16-bit InT (fp16 / bf16).
//
// ---- Full-block fast path (RDNA_ATTN_KV_FASTPATH != 0) -------------------------------------------------
// issue<W, CopyMode> (stage_concept.hpp): blocks whose Bc keys are all < seqlen_k load without the per-element
// key < seqlen_k predicate and zero-fill, from a wave-uniform 64-bit base plus a loop-invariant 32-bit
// per-thread byte offset (K: RowCopy::load_full; V group t: base + (blk * Bc + j) * row bytes, offset
// 8g * row bytes + 16c bytes, j = 0..7). Same values in the same registers as the checked path, so the result
// is bit-identical. Used when Bc * row bytes <= 2^31 for K and V (fast_ok_), otherwise always checked.
// Threads without a V group (kGroups < kThreads, e.g. Br = 128) need no data (store() skips them), but with
// RegPrefetch the registers are the loop-carried pv_.regs: if those lanes were left unwritten, the new value would
// depend on the old one, and the compiler copies the registers at the full / checked join and waits for the
// prefetch right there (vmcnt(0) before the block's WMMAs: no overlap left).
// So with RegPrefetch every thread writes them: on buffer-load targets an out-of-range offset (the range check
// returns 0, no memory access, no exec mask), elsewhere an explicit zero-fill.
#pragma once

#include <cstdint>
#include <type_traits>

#include "rdna_attn/arch.hpp"
#include "rdna_attn/config.hpp"
#include "rdna_attn/stage/detail/copy.hpp"
#include "rdna_attn/stage/stage_concept.hpp"
#include "rdna_attn/types.hpp"

namespace rdna_attn::stage {

template <class Cfg, bool RegPrefetch = false, class LO = NaturalLines, bool Split = false>
class TransposeLdsImpl {
  static_assert(!(RegPrefetch && Split), "the split-phase flavour has its own register stages");
  static constexpr bool kHold = RegPrefetch || Split;  // loads land in registers first (issue never writes LDS)

 public:
  using Config = Cfg;
  using InT = typename Cfg::InT;
  using LineOrder = LO;
  template <Kv>
  static constexpr Lines kLdsLines = Lines::Staged;
  static constexpr bool kPvKeySwap = !LO::kIdentity;
  static_assert(sizeof(InT) == 2, "the 8x8 register transpose assumes 16-bit elements");
  static constexpr int kStages = Cfg::Stages;
  static constexpr bool kDeferredLdsWrite = RegPrefetch;
  static constexpr bool kSplitPhase = Split;
  static_assert(!Split || Cfg::Stages == 1, "the split-phase schedule uses one LDS stage");
  template <Kv>
  static constexpr Delivery kDelivery = Delivery::Lds;
  template <Kv W>
  static constexpr Major kLdsMajor = W == Kv::K ? Major::Row : Major::Col;

  static constexpr int kVPad = 8;  // keeps ld/8 odd: conflict-free b128 reads (see header)
  static constexpr int kKLd = Cfg::kSmemLd;
  static constexpr int kVLd = Cfg::Bc + kVPad;
  static constexpr int kKTile = Cfg::Bc * kKLd;
  static constexpr int kVTile = Cfg::D * kVLd;
  static constexpr int kLdsBytes = kStages * (kKTile + kVTile) * int(sizeof(InT));
  static_assert((kVLd / 8) % 2 == 1, "V row stride must be an odd number of 16-byte units");
  static_assert(kLdsBytes <= DeviceTraits::kLdsBytes, "K/V LDS buffers exceed the LDS budget");

  // V transpose groups: 8 keys x 8 d.
  static constexpr int kKeyGroups = Cfg::Bc / 8;
  static constexpr int kGroups = kKeyGroups * (Cfg::D / 8);
  static constexpr int kGroupsPerThread = (kGroups + Cfg::kThreads - 1) / Cfg::kThreads;
  static constexpr bool kEvenGroups = kGroups % Cfg::kThreads == 0;
  // Split-phase flavour: V in half-groups (4 keys x 8 d, one per thread): thread t -> half h = t & 1, key group
  // g = (t >> 1) % kKeyGroups, d chunk c = (t >> 1) / kKeyGroups. 4 global_load_b128 + 8 ds_store_b64 per thread.
  static constexpr int kHalfGroups = 2 * kGroups;
  static_assert(!Split || kHalfGroups == Cfg::kThreads, "split-phase V copy: exactly one half-group per thread");
#if RDNA_ATTN_KV_FASTPATH
  // Fast path with RegPrefetch on buffer-load targets: threads without a V group load too, from an out-of-range
  // offset (see the fast path section of the header).
  static constexpr bool kAllLanesLoadV = kHold && RDNA_ATTN_KV_BUFFER_LOADS;
#endif

#if RDNA_ATTN_KV_FASTPATH
  static constexpr bool kKvFastPath = true;
  __device__ TransposeLdsImpl(InT* lds, const KvSource<InT>& src) : lds_(lds), src_(src), tid_(threadIdx.x) {
    const int64_t kb = src.k_row_stride * int64_t(sizeof(InT)), vb = src.v_row_stride * int64_t(sizeof(InT));
    fast_ok_ = KCopy::fast_ok(kb) && int64_t(Cfg::Bc) * vb <= int64_t(1) << 31;
    voff_k_ = KCopy::thread_offset(kb, tid_);
#pragma unroll
    for (int t = 0; t < kGroupsPerThread; ++t) {
      const int gi = tid_ + t * Cfg::kThreads;
      const int g = gi % kKeyGroups, c = gi / kKeyGroups;
      voff_v_[t] = uint32_t(8 * g) * uint32_t(vb) + uint32_t(16 * c);
      // no V group: out of range (num_records <= Bc * vb <= 2^31 by fast_ok_; + soffset < 2^31: no 32-bit wrap)
      if (kAllLanesLoadV && !kEvenGroups && gi >= kGroups) voff_v_[t] = 0x80000000u;
    }
    if constexpr (Split) voff_v_[0] = uint32_t(8 * half_g() + 4 * half_h()) * uint32_t(vb) + uint32_t(16 * half_c());
  }
  // Number of leading blocks that may use CopyMode::Full: full (every key < seqlen_k) and 32-bit safe. With
  // RDNA_ATTN_KV_FASTPATH == 4 (range-checked buffer loads) every block, the partial last one included.
  __device__ int full_blocks() const {
#if RDNA_ATTN_KV_FASTPATH == 4 && RDNA_ATTN_KV_BUFFER_LOADS
    return fast_ok_ ? (src_.seqlen_k + Cfg::Bc - 1) / Cfg::Bc : 0;
#else
    return fast_ok_ ? src_.seqlen_k / Cfg::Bc : 0;
#endif
  }
#else
  __device__ TransposeLdsImpl(InT* lds, const KvSource<InT>& src) : lds_(lds), src_(src), tid_(threadIdx.x) {}
#endif

  template <Kv W, CopyMode M = CopyMode::Auto>
  __device__ void issue(int blk, int stage) {
    if constexpr (Split) {  // loads only; land<W>() writes them (stage is always 0)
      (void)stage;
      load<W, M>(blk, pend<W>().regs);
    } else if constexpr (!RegPrefetch) {
      Regs<W> r;
      load<W, M>(blk, r);
      store<W>(stage, r);
    } else {
      auto& p = pend<W>();
      if (p.valid) flush<W>();  // one outstanding issue per operand
      load<W, M>(blk, p.regs);  // no wait here
      p.valid = true;
      p.stage = stage;
      p.group = n_committed_;
    }
  }

  __device__ void commit() { ++n_committed_; }

  // Split-phase flavour: write the pending registers of W (issued by issue<W>()) to LDS, transposing V.
  template <Kv W>
  __device__ void land() {
    static_assert(Split, "land() belongs to the split-phase schedule");
    store<W>(0, pend<W>().regs);
  }

  template <int N>
  __device__ void wait() {
    if constexpr (RegPrefetch) {
      const int keep_from = n_committed_ - N;
      if (pk_.valid && pk_.group < keep_from) flush<Kv::K>();
      if (pv_.valid && pv_.group < keep_from) flush<Kv::V>();
    }
    __syncthreads();
  }

  template <Kv W>
  __device__ SmemTile<InT> tile(int stage) const {
    if constexpr (W == Kv::K) return {lds_ + stage * kKTile, kKLd};
    else return {lds_ + kStages * kKTile + stage * kVTile, kVLd};
  }

 private:
  using KCopy = detail::RowCopy<Cfg, LO>;
  using u32x4 = detail::u32x4;
  struct VRegs {
    u32x4 r[kGroupsPerThread][8];  // [group][key j]: 8 d values of key 8g + j
  };
  struct VHalfRegs {
    u32x4 r[4];  // [key j]: 8 d values of key 8g + 4h + j
  };
  template <Kv W>
  using Regs = std::conditional_t<W == Kv::K, typename KCopy::Regs, std::conditional_t<Split, VHalfRegs, VRegs>>;
  __device__ int half_h() const { return tid_ & 1; }
  __device__ int half_g() const { return (tid_ >> 1) % kKeyGroups; }
  __device__ int half_c() const { return (tid_ >> 1) / kKeyGroups; }
  template <Kv W>
  using Pending = std::conditional_t<kHold, detail::PendingBlock<Regs<W>>, detail::NoPending>;

  template <Kv W>
  __device__ auto& pend() {
    if constexpr (W == Kv::K) return pk_;
    else return pv_;
  }

  template <Kv W, CopyMode M>
  __device__ void load(int blk, Regs<W>& r) const {
#if RDNA_ATTN_KV_FASTPATH
    if constexpr (M != CopyMode::Checked) {
#if RDNA_ATTN_KV_FASTPATH == 4 && RDNA_ATTN_KV_BUFFER_LOADS
      // Full (block < full_blocks()) or Auto with fast_ok_: every block, the range check of the buffer loads
      // zero-fills the keys >= seqlen_k of the last block (num_records = the valid rows' bytes, SALU)
      if (M == CopyMode::Full || fast_ok_) {
        load_full<W>(blk, r, min(Cfg::Bc, src_.seqlen_k - blk * Cfg::Bc));
        return;
      }
#else
      // Full: the caller's guarantee (block < full_blocks()); Auto: one wave-uniform scalar check per block
      if (M == CopyMode::Full || (fast_ok_ && (blk + 1) * Cfg::Bc <= src_.seqlen_k)) {
        load_full<W>(blk, r);
        return;
      }
#endif
    }
#endif
    if constexpr (W == Kv::K) {
      KCopy::load(r, src_.k, src_.k_row_stride, blk, src_.seqlen_k, tid_);
    } else if constexpr (Split) {
      const InT* p = src_.v + 8 * half_c();
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int key = blk * Cfg::Bc + 8 * half_g() + 4 * half_h() + j;
        u32x4 v = {0, 0, 0, 0};
        if (key < src_.seqlen_k) v = *reinterpret_cast<const u32x4*>(p + int64_t(key) * src_.v_row_stride);
        r.r[j] = v;
      }
    } else {
#pragma unroll
      for (int t = 0; t < kGroupsPerThread; ++t) {
        const int gi = tid_ + t * Cfg::kThreads;
        const int g = gi % kKeyGroups, c = gi / kKeyGroups;
        const InT* p = src_.v + 8 * c;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int key = blk * Cfg::Bc + 8 * g + j;
          u32x4 v = {0, 0, 0, 0};  // tail keys -> zero columns after the transpose
          if ((kEvenGroups || gi < kGroups) && key < src_.seqlen_k)
            v = *reinterpret_cast<const u32x4*>(p + int64_t(key) * src_.v_row_stride);
          r.r[t][j] = v;
        }
      }
    }
  }

#if RDNA_ATTN_KV_FASTPATH
  // rows: valid keys of the block (Cfg::Bc for a full block; fewer only with buffer loads, see RowCopy::load_full).
  template <Kv W>
  __device__ void load_full(int blk, Regs<W>& r, int rows = Cfg::Bc) const {
    if constexpr (W == Kv::K) {
      KCopy::load_full(r, src_.k, src_.k_row_stride * int64_t(sizeof(InT)), blk, voff_k_, tid_, rows);
    } else {
      const int64_t vb = src_.v_row_stride * int64_t(sizeof(InT));
      const detail::BlockSrc s = detail::block_src(reinterpret_cast<const char*>(src_.v) + int64_t(blk) * Cfg::Bc * vb,
                                                   uint32_t(rows * vb));  // uniform, SALU
      if constexpr (Split) {
#pragma unroll
        for (int j = 0; j < 4; ++j) r.r[j] = detail::load16(s, voff_v_[0], uint32_t(j * vb));
      } else {
#pragma unroll
      for (int t = 0; t < kGroupsPerThread; ++t) {
        const int gi = tid_ + t * Cfg::kThreads;
        // Threads without a V group (gi >= kGroups): see the header (RegPrefetch must write their registers).
        if (kAllLanesLoadV || kEvenGroups || gi < kGroups) {
#pragma unroll
          for (int j = 0; j < 8; ++j)  // key 8g + j: row offset 8g * vb in voff, j * vb uniform
            r.r[t][j] = detail::load16(s, voff_v_[t], uint32_t(j * vb));
        } else if constexpr (kHold) {
#pragma unroll
          for (int j = 0; j < 8; ++j) r.r[t][j] = u32x4{0, 0, 0, 0};
        }
      }
      }
    }
  }
#endif

  template <Kv W>
  __device__ void store(int stage, const Regs<W>& r) const {
    const SmemTile<InT> dst = tile<W>(stage);
    if constexpr (W == Kv::K) {
      KCopy::store(dst.ptr, dst.ld, r, tid_);
    } else if constexpr (Split) {
      using u32x2 = uint32_t __attribute__((ext_vector_type(2)));
      const int c = half_c();
      const int gs = half_g() ^ (LO::pv_key_xor((8 * c) & 15) >> 3);  // P-order key group
      InT* q = dst.ptr + staged_row<LO>(8 * c) * kVLd + 8 * gs + 4 * half_h();
#pragma unroll
      for (int i = 0; i < 8; ++i) {  // d = 8c + i: keys 8g + 4h .. + 3 as 2 dwords (key pairs)
        const uint32_t sel = (i & 1) ? 0x07060302u : 0x05040100u;
        u32x2 o;
        o[0] = __builtin_amdgcn_perm(r.r[1][i / 2], r.r[0][i / 2], sel);
        o[1] = __builtin_amdgcn_perm(r.r[3][i / 2], r.r[2][i / 2], sel);
        *reinterpret_cast<u32x2*>(q + LO::kStride8 * i * kVLd) = o;
      }
    } else {
#pragma unroll
      for (int t = 0; t < kGroupsPerThread; ++t) {
        const int gi = tid_ + t * Cfg::kThreads;
        if (!kEvenGroups && gi >= kGroups) continue;
        const int g = gi % kKeyGroups, c = gi / kKeyGroups;
        const int gs = g ^ (LO::pv_key_xor((8 * c) & 15) >> 3);  // P-order key group
        InT* q = dst.ptr + staged_row<LO>(8 * c) * kVLd + 8 * gs;  // row of d = 8c + i: + kStride8 * i
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          // Column i of the 8x8 block (d = 8c + i) as 8 keys: dword q = (key 2q, key 2q + 1).
          const uint32_t sel = (i & 1) ? 0x07060302u : 0x05040100u;
          u32x4 o;
#pragma unroll
          for (int qd = 0; qd < 4; ++qd)
            o[qd] = __builtin_amdgcn_perm(r.r[t][2 * qd + 1][i / 2], r.r[t][2 * qd][i / 2], sel);
          *reinterpret_cast<u32x4*>(q + LO::kStride8 * i * kVLd) = o;
        }
      }
    }
  }

  template <Kv W>
  __device__ void flush() {
    auto& p = pend<W>();
    store<W>(p.stage, p.regs);
    p.valid = false;
  }

  InT* lds_;
  KvSource<InT> src_;
  int tid_;
  int n_committed_ = 0;
  [[no_unique_address]] Pending<Kv::K> pk_{};
  [[no_unique_address]] Pending<Kv::V> pv_{};
#if RDNA_ATTN_KV_FASTPATH
  bool fast_ok_ = false;                  // wave-uniform: 32-bit per-thread offsets cannot overflow
  uint32_t voff_k_ = 0;                   // loop-invariant per-thread byte offsets of the fast path
  uint32_t voff_v_[kGroupsPerThread] = {};
#endif
};

template <class Cfg, class LO = NaturalLines>
using TransposeLds = TransposeLdsImpl<Cfg, false, LO>;
template <class Cfg, class LO = NaturalLines>
using TransposeLdsRegPrefetch = TransposeLdsImpl<Cfg, true, LO>;
template <class Cfg, class LO = NaturalLines>
using TransposeLdsSplit = TransposeLdsImpl<Cfg, false, LO, true>;

namespace detail {
using TrChk1 = FwdConfig<64, 64, 128, _Float16, float, 1>;
using TrChk2 = FwdConfig<128, 32, 64, __bf16, float, 2>;
using TrChk3 = FwdConfig<128, 64, 128, _Float16, float, 1>;  // the split-phase tile
}  // namespace detail
static_assert(KvStager<TransposeLds<detail::TrChk1>> && KvStager<TransposeLdsRegPrefetch<detail::TrChk1>> &&
              KvStager<TransposeLdsSplit<detail::TrChk3>> && split_phase_v<TransposeLdsSplit<detail::TrChk3>>);
static_assert(KvStager<TransposeLds<detail::TrChk2>> && KvStager<TransposeLdsRegPrefetch<detail::TrChk2>>);

}  // namespace rdna_attn::stage
