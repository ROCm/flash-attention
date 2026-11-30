// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Small vocabulary types shared by the MMA policies, the stagers and the kernel.
#pragma once

// Compile-time feature flags of the online softmax (softmax.hpp), defaulted here so that host code (the
// bindings) and device code see the same values. The build sets them from environment variables
// (rdna_attn/__init__.py) for host and device passes alike.
#ifndef RDNA_ATTN_LAZY_RESCALE
#define RDNA_ATTN_LAZY_RESCALE 0  // 1: lazy O rescale (skip when no row's max moved by more than the threshold)
#endif
#ifndef RDNA_ATTN_LAZY_THRESHOLD
#define RDNA_ATTN_LAZY_THRESHOLD 8  // lazy rescale threshold T in log2 units (P <= 2^T), integer in [0, 15]
#endif
#ifndef RDNA_ATTN_LAZY_STATS
#define RDNA_ATTN_LAZY_STATS 0  // 1: lazy rescale debug counters (FwdParams::lazy_stats; measurement builds only)
#endif
#ifndef RDNA_ATTN_KV_FASTPATH
// K/V copy fast path for full blocks (stage/detail/copy.hpp): 0 off; 1 peel (static fast loop + one checked
// tail block); 2 one loop with a wave-uniform branch in the stager; 3 static fast loop + checked tail loop;
// 4 one loop, every block (also the partial last one) via buffer loads whose range check zero-fills the tail.
// Default: 3 for gfx11 and gfx12 builds (RDNA_ATTN_TARGET_FAMILY 11 or 12; measured +4-9% on the gfx1100 picks and
// +7-12% on the gfx1201 picks; bit-identical), 0 elsewhere
// (gfx1250 has family 0). This is the value of the WMMA backend; the SIMT translation units
// (fwd_inst_*_simt.hip, fwd_vpath_*_simt.hip) replace it by RDNA_ATTN_KV_FASTPATH_SIMT below. The JIT build always
// passes both values explicitly (rdna_attn/__init__.py).
#if defined(RDNA_ATTN_TARGET_FAMILY) && (RDNA_ATTN_TARGET_FAMILY == 11 || RDNA_ATTN_TARGET_FAMILY == 12)
#define RDNA_ATTN_KV_FASTPATH 3
#else
#define RDNA_ATTN_KV_FASTPATH 0
#endif
#endif
#ifndef RDNA_ATTN_KV_FASTPATH_SIMT
// K/V copy fast path of the SIMT backend (a fallback path, unmeasured register cost): 0 unless overridden.
#define RDNA_ATTN_KV_FASTPATH_SIMT 0
#endif
#ifndef RDNA_ATTN_CAUSAL_WAVE_SKIP
// Causal: a wave whose 16 query rows see no key of a KV block (the whole block lies above the wave's diagonal)
// skips that block's math (fwd_kernel.hpp); it still takes part in the block's LDS staging and barriers. Exact:
// O and LSE are bit-identical to 0 for finite inputs (a fully masked block leaves m, l and O unchanged).
// Default: 1 for gfx11 and gfx12 builds (measured on gfx1100 and gfx1201; gfx1201: +1-5% on the causal picks), 0 elsewhere
// (gfx1250 has family 0). This is the value of the WMMA backend; the SIMT translation units replace it by
// RDNA_ATTN_CAUSAL_WAVE_SKIP_SIMT below. The JIT build always
// passes both values explicitly (rdna_attn/__init__.py).
#if defined(RDNA_ATTN_TARGET_FAMILY) && (RDNA_ATTN_TARGET_FAMILY == 11 || RDNA_ATTN_TARGET_FAMILY == 12)
#define RDNA_ATTN_CAUSAL_WAVE_SKIP 1
#else
#define RDNA_ATTN_CAUSAL_WAVE_SKIP 0
#endif
#endif
#ifndef RDNA_ATTN_CAUSAL_WAVE_SKIP_SIMT
// Causal wave-level skip of the SIMT backend (a fallback path, unmeasured): 0 unless overridden.
#define RDNA_ATTN_CAUSAL_WAVE_SKIP_SIMT 0
#endif
#ifndef RDNA_ATTN_ROWSUM_ROUNDED
#define RDNA_ATTN_ROWSUM_ROUNDED 0  // 1: l sums P as rounded to InT (dot2 in the P conversion), see softmax.hpp
#endif
#ifndef RDNA_ATTN_BF16_CVT
// f32 -> bf16 conversion of P (mma/detail/row_per_lane_pair.hpp, pack_bf16x2): 1 (default) = RNE without the NaN path
// (v_bfe_u32 + v_add3_u32 per value, one v_perm_b32 per pair: 5 VALU per pair); 0 = the compiler's RNE (static_cast;
// gfx10-gfx12 have no convert instruction: 13 VALU per pair, with NaN quieting). Identical for every non-NaN input
// (P is always finite); NaN inputs may come out as another NaN, +-Inf or +-0 (see pack_bf16x2). gfx950 and gfx1250
// have a native conversion and keep the cast. The JIT build (rdna_attn/__init__.py) always passes the value
// explicitly, so a build never depends on this default.
#define RDNA_ATTN_BF16_CVT 1
#endif

namespace rdna_attn {

// FwdParams::wg_order / FwdArgs::wg_order value: pick the workgroup dispatch order automatically (default).
// 0 = legacy order, G > 0 = head groups of G query heads (fwd_kernel.hpp, decode_workgroup).
inline constexpr int kWgOrderAuto = -1;

// Storage order of a *logical* matrix tile in memory (global or LDS), with leading dimension `ld`
// in elements:
//   Major::Row : X(r, c) = p[r * ld + c]
//   Major::Col : X(r, c) = p[c * ld + r]
// Example (FA2 loop): Q is the A operand of S = Q·Kᵀ and is Row-major. Kᵀ is the B operand and is
// stored as K[key][d], i.e. Col-major. V is the B operand of O += P·V and is Row-major.
enum class Major { Row, Col };

// The order of Xᵀ when X is stored with order m (same memory, swapped roles of rows and columns).
constexpr Major transposed(Major m) { return m == Major::Row ? Major::Col : Major::Row; }

// What a load's pointer is known to point to. Any: generic (global or LDS); Global / Lds let a
// backend use address-space specific instructions (e.g. gfx12 global_load_tr, gfx950/gfx1250
// ds_read_tr / ds_load_tr). The result of a load never depends on Mem, only its speed.
enum class Mem { Any, Global, Lds };

// Line order of a B operand tile in memory (Mma::load_b third template argument). A B fragment holds one
// "line" of the 16x16 tile per lane: a column B(:, n) (along k). Each MMA backend decides which logical
// line a lane holds (Mma::LineOrder); on gfx11 it is a permutation (mma/wmma_gfx11.hpp).
//   Logical: the tile is stored in logical order (line n is at storage index n). Always valid; the backend
//            permutes in the load (free for strided gathers, costs LDS bank conflicts for contiguous
//            16-byte line reads, see mma/wmma_gfx11.hpp).
//   Staged:  within every group of 16 lines (counted from the tile origin, which is 16-line aligned), logical
//            line n is stored at index Mma::LineOrder::lds_row(n). The load then reads lane-linearly. Stagers
//            write K (and the transposed V) this way so that every LDS read keeps the legacy address pattern.
// "Storage index" is the row of a Major::Col tile (B(k, n) = p[n * ld + k]) or the column of a Major::Row tile.
enum class Lines { Logical, Staged };

// The identity line order (every backend except gfx11 with the permuted accumulator layout).
//   lds_row(n):    storage index (within a 16-line group) of logical line n.
//   kStride8:      lds_row(8c + i) == lds_row(8c) + kStride8 * i for i < 8 (so an 8-line block is an
//                  arithmetic progression: stagers fold the permutation into store addresses).
//   pv_key_xor(n): key-swap rule of a "P-order" V tile (stage_concept.hpp kPvKeySwap,
//                  Mma::accum_to_operand_a<true>): key k of logical V line n (a d column) is stored at key
//                  k ^ pv_key_xor(n % 16) within its 16-key group. 0 = P's k order is natural.
struct NaturalLines {
  static constexpr bool kIdentity = true;
  static constexpr int kStride8 = 1;
  static constexpr int lds_row(int n) { return n; }
  static constexpr int pv_key_xor(int) { return 0; }
};
// Storage row of logical line `line` of a block whose lines are grouped by 16 from 0.
template <class LO>
constexpr int staged_row(int line) {
  return (line & ~15) | LO::lds_row(line & 15);
}

// Valid region of a tile, counted from the tile origin. Loads zero-fill outside it, stores skip
// outside it. Values >= the tile size mean "fully valid"; values <= 0 mean "nothing valid".
struct Extent {
  int rows;
  int cols;
};

// Address of logical element (r, c) of a matrix stored with order M and leading dimension ld.
template <Major M, class T>
__host__ __device__ constexpr T* tile_ptr(T* p, int ld, int r, int c) {
  return M == Major::Row ? p + int64_t(r) * ld + c : p + int64_t(c) * ld + r;
}

// A K or V block resident in LDS: the logical Bc x D matrix X(key, d), stored in the order the
// stager declares for that operand (KvStager::kLdsMajor<Kv>):
//   Row: X(key, d) = ptr[key * ld + d]   ([Bc][ld], ld >= D)    the natural BSHD copy
//   Col: X(key, d) = ptr[d * ld + key]   ([D][ld], ld >= Bc)    transposed in LDS
// Every storage row starts 16-byte aligned (ld a multiple of 8 elements). Consumed by Mma::load_b.
template <class T>
struct SmemTile {
  T* ptr;
  int ld;
};

}  // namespace rdna_attn
