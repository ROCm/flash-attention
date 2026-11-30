// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Compile-time instantiation table of the forward kernel, for ONE target architecture per build.
//
// The build passes -DRDNA_ATTN_TARGET_FAMILY=<11|12|0> to both host and device compilation
// (rdna_attn/__init__.py), so both passes agree on the set of kernels:
//   11 (gfx11):  backends simt + wmma (= WmmaGfx11)
//   12 (gfx12):  backends simt + wmma (= WmmaGfx12, compile-only until tested on RDNA4)
//   0  (other):  simt only
// dispatch_fwd<T, Mma> is explicitly instantiated once per (dtype, backend) in its own translation
// unit (fwd_inst_*.hip) so the JIT build compiles them in parallel.
//
// Table per (dtype, backend):  kTiles x causal {0, 1} x stager {DirectLds, DirectLdsRegPrefetch,
// TransposeLds, TransposeLdsRegPrefetch, TransposeLdsSplit} filtered by enabled() below (TransposeLdsSplit: gfx11
// WMMA backend only, see dispatch_fwd).
// EvenM / EvenN are not instantiated (always predicated). Which entry is used by default is decided
// in rdna_attn/heuristics.py; some entries are compiled only for experiments (they spill registers,
// see the table there).
#pragma once

#include <type_traits>
#include <utility>

#include "fwd_api.hpp"
#include "rdna_attn/fwd_kernel.hpp"
#include "rdna_attn/mma/simt.hpp"
#include "rdna_attn/mma/wmma_gfx11.hpp"
#include "rdna_attn/mma/wmma_gfx12.hpp"
#include "rdna_attn/stage/direct_lds.hpp"
#include "rdna_attn/stage/transpose_lds.hpp"

namespace rdna_attn {

#if RDNA_ATTN_TARGET_FAMILY == 11
template <class T>
using WmmaPolicy = mma::WmmaGfx11<T>;
inline constexpr bool kHasWmma = true;
#elif RDNA_ATTN_TARGET_FAMILY == 12
template <class T>
using WmmaPolicy = mma::WmmaGfx12<T>;
inline constexpr bool kHasWmma = true;
#else
template <class T>
using WmmaPolicy = void;
inline constexpr bool kHasWmma = false;
#endif

// LDS budget used to filter the table (64 KB on every RDNA target).
inline constexpr int kTableLdsBudget = 64 * 1024;

struct TileCfg {
  int d, br, bc, stages;
};
// Configs whose K/V buffers (2 * stages * Bc * (D + 8) * 2 bytes) exceed kTableLdsBudget are
// dropped automatically: D = 128, Bc = 64, stages = 2.
// SLOW (VGPR spills, compiled for experiments only, never picked by heuristics.py::SPILLING):
//   {128, 64, 64, 1} + prefetch stager: gfx11 wmma, gfx11/gfx12 simt
//   {64, 64, 64, 2}  + prefetch stager: gfx11 wmma causal (bf16: 4 VGPRs; fp16: 1-4 VGPRs since decode_workgroup)
inline constexpr TileCfg kTiles[] = {
    {64, 64, 64, 1},  {64, 128, 64, 1},  {64, 64, 64, 2},  {64, 128, 64, 2},
    {64, 64, 32, 1},  {64, 128, 32, 1},  {64, 64, 32, 2},  {64, 128, 32, 2},
    {128, 64, 64, 1}, {128, 128, 64, 1}, {128, 64, 64, 2}, {128, 128, 64, 2},
    {128, 64, 32, 1}, {128, 128, 32, 1}, {128, 64, 32, 2}, {128, 128, 32, 2},
};
// LDS footprint of the K/V buffers: K [Bc][D + 8] per stage, V [Bc][D + 8] (Direct*) or [D][Bc + 8]
// (Transpose*) per stage. 16-bit elements.
constexpr int lds_bytes(int kind, TileCfg t) {
  const int k = t.bc * (t.d + 8) * 2;
  const int v = kind >= int(StagerId::Transpose) ? t.d * (t.bc + 8) * 2 : k;
  return t.stages * (k + v);
}
constexpr bool fits(TileCfg t) { return lds_bytes(0, t) <= kTableLdsBudget; }

// Which (stager, tile) pairs are instantiated. The Direct* stagers take every tile that fits. The
// transposed-V stagers are limited to keep the JIT build short: Transpose on one-stage tiles plus
// the two-stage D = 64, Br = 128 tiles; TransposePf (K/V of block j+1 staged in registers, 4 K + 32 V
// VGPRs in flight per thread) only on one-stage Br = 128 tiles.
constexpr bool enabled(int kind, TileCfg t) {
  if (lds_bytes(kind, t) > kTableLdsBudget) return false;
  if (kind == int(StagerId::Transpose)) return t.stages == 1 || (t.d == 64 && t.br == 128);
  if (kind == int(StagerId::TransposePf)) return t.stages == 1 && t.br == 128;
  // Split-phase (opt-in, measured on gfx1100 D = 128 only): one tile, gfx11 builds.
  if (kind == int(StagerId::TransposeSp))
    return RDNA_ATTN_TARGET_FAMILY == 11 && t.d == 128 && t.br == 128 && t.bc == 64 && t.stages == 1;
  return true;
}

template <int... V, class F>
void static_for(F&& f) {
  (f.template operator()<V>(), ...);
}

// Calls f.template operator()<D, Br, Bc, S, Causal, Stager>() (Stager = StagerId as int) for every
// table entry.
template <class F>
void for_each_table_entry(F&& f) {
  [&]<std::size_t... I>(std::index_sequence<I...>) {
    (
        [&] {
          constexpr TileCfg t = kTiles[I];
          static_for<0, 1>([&]<int Causal>() {
            static_for<0, 1, 2, 3, 4>([&]<int Kind>() {
              if constexpr (enabled(Kind, t))
                f.template operator()<t.d, t.br, t.bc, t.stages, bool(Causal), Kind>();
            });
          });
        }(),
        ...);
  }(std::make_index_sequence<std::size(kTiles)>{});
}

// The stager class of a table entry. TransposeLds keeps K Row and stores V transposed
// (kLdsMajor<V> = Col), which is what kv_operand in fwd_kernel.hpp reads with Mma::load_b<Col>.
// LO: the MMA policy's line order (Mma::LineOrder): the stagers store K (and the transposed V) in it.
template <int Kind, class Cfg, class LO>
using MainStager = std::conditional_t<
    Kind == 0, stage::DirectLds<Cfg, LO>,
    std::conditional_t<Kind == 1, stage::DirectLdsRegPrefetch<Cfg, LO>,
                       std::conditional_t<Kind == 2, stage::TransposeLds<Cfg, LO>,
                                          std::conditional_t<Kind == 3, stage::TransposeLdsRegPrefetch<Cfg, LO>,
                                                             stage::TransposeLdsSplit<Cfg, LO>>>>>;

template <class T>
FwdParams<T> make_params(const FwdArgs& a) {
  return {static_cast<const T*>(a.q), static_cast<const T*>(a.k), static_cast<const T*>(a.v),
          static_cast<T*>(a.o), a.lse, a.q_batch, a.q_head, a.k_batch, a.k_head, a.v_batch, a.v_head,
          a.o_batch, a.o_head, a.q_row, a.k_row, a.v_row, a.o_row, a.seqlen_q, a.seqlen_k, a.h_q, a.h_k,
          a.scale_log2, a.wg_order
#if RDNA_ATTN_LAZY_STATS
          , a.lazy_stats
#endif
  };
}

template <class T, class Mma>
bool dispatch_fwd(const FwdArgs& a, hipStream_t stream) {
  bool launched = false;
  for_each_table_entry([&]<int D, int Br, int Bc, int S, bool Causal, int Stager>() {
    if (launched || a.d != D || a.block_m != Br || a.block_n != Bc || a.stages != S || a.causal != Causal ||
        a.stager != Stager)
      return;
    if constexpr (Stager == int(StagerId::TransposeSp) && !std::is_same_v<Mma, WmmaPolicy<T>>) {
      return;  // the split-phase stager is instantiated for the WMMA backend only
    } else {
      using Cfg = FwdConfig<Br, Bc, D, T, float, S, Causal>;
      using St = MainStager<Stager, Cfg, typename Mma::LineOrder>;
      if (a.query) {  // resource query (host side only): the same kernel the launch below would use
        hipFuncAttributes fa{};
        if (hipFuncGetAttributes(&fa, reinterpret_cast<const void*>(&fwd_kernel<Cfg, Mma, St>)) == hipSuccess) {
          a.query->vgprs = fa.numRegs;
          a.query->scratch_bytes = int(fa.localSizeBytes);
          a.query->max_threads = fa.maxThreadsPerBlock;
        }
      } else {
        launch_fwd<Cfg, Mma, St>(make_params<T>(a), a.batch, stream);
      }
      launched = true;
    }
  });
  return launched;
}

#define RDNA_ATTN_FWD_EXTERN(T, MMA) extern template bool dispatch_fwd<T, MMA>(const FwdArgs&, hipStream_t);
#define RDNA_ATTN_FWD_INSTANTIATE(T, MMA) template bool dispatch_fwd<T, MMA>(const FwdArgs&, hipStream_t);

RDNA_ATTN_FWD_EXTERN(_Float16, mma::Simt<_Float16>)
RDNA_ATTN_FWD_EXTERN(__bf16, mma::Simt<__bf16>)
#if RDNA_ATTN_TARGET_FAMILY == 11 || RDNA_ATTN_TARGET_FAMILY == 12
RDNA_ATTN_FWD_EXTERN(_Float16, WmmaPolicy<_Float16>)
RDNA_ATTN_FWD_EXTERN(__bf16, WmmaPolicy<__bf16>)
#endif

}  // namespace rdna_attn
