// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "fwd_vpath.hpp"
namespace rdna_attn {
#if RDNA_ATTN_TARGET_FAMILY == 11 || RDNA_ATTN_TARGET_FAMILY == 12
RDNA_ATTN_VPATH_INST(_Float16, WmmaPolicy<_Float16>, false)
#endif
}
