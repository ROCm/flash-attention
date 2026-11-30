// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once
#include "fwd_api.hpp"

namespace rdna_attn {
// variant: 0 = ColVLds (V transposed in LDS), 1 = GlobalVFragments (V bypasses LDS).
bool fwd_variant_dispatch(DType dtype, int mma, int variant, const FwdArgs& a, hipStream_t stream);
}  // namespace rdna_attn
