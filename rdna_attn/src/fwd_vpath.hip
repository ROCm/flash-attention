// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "fwd_vpath.hpp"

namespace rdna_attn {

bool vpath_has_wmma() { return kHasWmma; }

bool vpath_fwd(DType dtype, int mma, const VPathArgs& v, const FwdArgs& a, hipStream_t stream) {
  if (a.batch == 0 || a.seqlen_q == 0 || a.h_q == 0) return true;
  const bool bf = dtype == DType::BF16;
  if (mma == 0)
    return bf ? vpath_dispatch<__bf16, mma::Simt<__bf16>, true>(v, a, stream)
              : vpath_dispatch<_Float16, mma::Simt<_Float16>, true>(v, a, stream);
#if RDNA_ATTN_TARGET_FAMILY == 11 || RDNA_ATTN_TARGET_FAMILY == 12
  if (mma == 1)
    return bf ? vpath_dispatch<__bf16, WmmaPolicy<__bf16>, false>(v, a, stream)
              : vpath_dispatch<_Float16, WmmaPolicy<_Float16>, false>(v, a, stream);
#endif
  return false;
}

}  // namespace rdna_attn
