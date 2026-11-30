// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Type-erased entry of the V-path study table (fwd_vpath.hpp), shared by the instantiation units and the torch
// binding (fwd_vpath_binding.cpp), so both see one definition of VPathArgs.
#pragma once
#include <hip/hip_runtime.h>

#include "fwd_api.hpp"

namespace rdna_attn {

// kind: VPath (fwd_vpath.hpp) as int; d, block_m, stages, causal: the table entry.
struct VPathArgs {
  int kind, d, block_m, stages;
  bool causal;
};

// mma: 0 = simt, 1 = the build target's WMMA policy.
bool vpath_fwd(DType dtype, int mma, const VPathArgs& v, const FwdArgs& a, hipStream_t stream);
bool vpath_has_wmma();

}  // namespace rdna_attn
