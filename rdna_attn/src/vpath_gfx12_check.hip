// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Device-compile check for RDNA4 (tests/test_stage.py::test_vpath_gfx12_device_compile): the forward
// kernel with WmmaGfx12 and the V-path stagers, built with --offload-arch=gfx120x --cuda-device-only -S.
// With -DRDNA_ATTN_GFX12_GLOBAL_TR=1 the V fragments of GlobalTrFragments must use global_load_tr_b128.
#include "rdna_attn/fwd_kernel.hpp"
#include "rdna_attn/mma/wmma_gfx12.hpp"
#include "rdna_attn/stage/global_tr_fragments.hpp"
#include "rdna_attn/stage/transpose_lds.hpp"

namespace rdna_attn {

template <class T, int Br, int D, int S, bool Causal>
using Cfg = FwdConfig<Br, 64, D, T, float, S, Causal>;

#define RDNA_ATTN_CHECK(T, BR, D, S, C, ST) \
  template __global__ void fwd_kernel<Cfg<T, BR, D, S, C>, mma::WmmaGfx12<T>, ST<Cfg<T, BR, D, S, C>>>( \
      const FwdParams<T>);

RDNA_ATTN_CHECK(_Float16, 128, 128, 1, false, stage::GlobalTrFragments)
RDNA_ATTN_CHECK(_Float16, 64, 64, 2, true, stage::GlobalTrFragmentsRegPrefetch)
RDNA_ATTN_CHECK(__bf16, 128, 128, 2, true, stage::GlobalTrFragments)
RDNA_ATTN_CHECK(_Float16, 128, 128, 1, false, stage::TransposeLds)
RDNA_ATTN_CHECK(__bf16, 64, 64, 2, false, stage::TransposeLdsRegPrefetch)

}  // namespace rdna_attn
