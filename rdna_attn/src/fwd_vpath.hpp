// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// "V path" study table (tests/test_vpath.py, bench/bench_vpath.py): the same forward
// kernel with the three ways of getting V to the P·V MMA (plus K/V register-prefetch flavours):
//   0 direct        DirectLds              V Row in LDS (strided per-lane B reads)
//   1 direct_pf     DirectLdsRegPrefetch
//   2 transpose     TransposeLds           V Col (transposed) in LDS (contiguous B reads)
//   3 transpose_pf  TransposeLdsRegPrefetch
//   4 global_tr     GlobalTrFragments      V fragments straight from global (Mma::load_b<Row, Global>)
//   5 global_tr_pf  GlobalTrFragmentsRegPrefetch
// Table per (dtype, backend): stager x D {64, 128} x causal x Br {64, 128} x Stages {1, 2}, Bc = 64
// (simt: Br = 64, Stages = 1 only). Entries whose LDS footprint exceeds 64 KB are not instantiated.
// One translation unit per (dtype, backend): fwd_vpath_{f16,bf16}_{wmma,simt}.hip.
#pragma once

#include "fwd_dispatch.hpp"
#include "fwd_vpath_api.hpp"
#include "rdna_attn/stage/direct_lds.hpp"
#include "rdna_attn/stage/global_tr_fragments.hpp"
#include "rdna_attn/stage/transpose_lds.hpp"

namespace rdna_attn {

enum class VPath { Direct, DirectPf, Transpose, TransposePf, GlobalTr, GlobalTrPf };
inline constexpr int kNumVPath = 6;

template <int Kind, class Cfg, class LO>
using VPathStager = std::conditional_t<
    Kind == 0, stage::DirectLds<Cfg, LO>,
    std::conditional_t<
        Kind == 1, stage::DirectLdsRegPrefetch<Cfg, LO>,
        std::conditional_t<
            Kind == 2, stage::TransposeLds<Cfg, LO>,
            std::conditional_t<Kind == 3, stage::TransposeLdsRegPrefetch<Cfg, LO>,
                               std::conditional_t<Kind == 4, stage::GlobalTrFragments<Cfg, LO>,
                                                  stage::GlobalTrFragmentsRegPrefetch<Cfg, LO>>>>>>;

// LDS footprint without instantiating the stager (whose static_assert would fire in the device pass).
constexpr int vpath_lds_bytes(int kind, int d, int bc, int stages) {
  const int k = bc * (d + 8) * 2;
  if (kind <= 1) return 2 * stages * k;
  if (kind <= 3) return stages * (k + d * (bc + 8) * 2);
  return stages * k;
}

template <class T, class Mma, bool kSimt>
bool vpath_dispatch(const VPathArgs& v, const FwdArgs& a, hipStream_t stream) {
  constexpr int Bc = 64;
  bool launched = false;
  static_for<0, 1, 2, 3, 4, 5>([&]<int Kind>() {
    static_for<64, 128>([&]<int D>() {
      static_for<64, 128>([&]<int Br>() {
        static_for<1, 2>([&]<int S>() {
          static_for<0, 1>([&]<int Causal>() {
            if constexpr ((!kSimt || (Br == 64 && S == 1)) && vpath_lds_bytes(Kind, D, Bc, S) <= kTableLdsBudget) {
              if (launched || v.kind != Kind || v.d != D || v.block_m != Br || v.stages != S ||
                  v.causal != bool(Causal))
                return;
              using Cfg = FwdConfig<Br, Bc, D, T, float, S, bool(Causal)>;
              using St = VPathStager<Kind, Cfg, typename Mma::LineOrder>;
              static_assert(stage::KvStagerFor<St, Mma>);
              launch_fwd<Cfg, Mma, St>(make_params<T>(a), a.batch, stream);
              launched = true;
            }
          });
        });
      });
    });
  });
  return launched;
}

#define RDNA_ATTN_VPATH_DECL(T, MMA, SIMT) \
  extern template bool vpath_dispatch<T, MMA, SIMT>(const VPathArgs&, const FwdArgs&, hipStream_t);
#define RDNA_ATTN_VPATH_INST(T, MMA, SIMT) \
  template bool vpath_dispatch<T, MMA, SIMT>(const VPathArgs&, const FwdArgs&, hipStream_t);

RDNA_ATTN_VPATH_DECL(_Float16, mma::Simt<_Float16>, true)
RDNA_ATTN_VPATH_DECL(__bf16, mma::Simt<__bf16>, true)
#if RDNA_ATTN_TARGET_FAMILY == 11 || RDNA_ATTN_TARGET_FAMILY == 12
RDNA_ATTN_VPATH_DECL(_Float16, WmmaPolicy<_Float16>, false)
RDNA_ATTN_VPATH_DECL(__bf16, WmmaPolicy<__bf16>, false)
#endif

}  // namespace rdna_attn
