// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "fwd_dispatch.hpp"
namespace rdna_attn {
#if RDNA_ATTN_TARGET_FAMILY == 11 || RDNA_ATTN_TARGET_FAMILY == 12
RDNA_ATTN_FWD_INSTANTIATE(_Float16, WmmaPolicy<_Float16>)  // WmmaGfx11 or WmmaGfx12, per build
#endif
}
