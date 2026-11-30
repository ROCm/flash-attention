// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "fwd_dispatch.hpp"

namespace rdna_attn {

bool fwd_dispatch(DType dtype, int mma, const FwdArgs& a, hipStream_t stream) {
  if (a.batch == 0 || a.seqlen_q == 0 || a.h_q == 0) return true;  // empty: nothing to launch
  const bool bf = dtype == DType::BF16;
  if (mma == 0)
    return bf ? dispatch_fwd<__bf16, mma::Simt<__bf16>>(a, stream)
              : dispatch_fwd<_Float16, mma::Simt<_Float16>>(a, stream);
#if RDNA_ATTN_TARGET_FAMILY == 11 || RDNA_ATTN_TARGET_FAMILY == 12
  if (mma == 1)
    return bf ? dispatch_fwd<__bf16, WmmaPolicy<__bf16>>(a, stream)
              : dispatch_fwd<_Float16, WmmaPolicy<_Float16>>(a, stream);
#endif
  return false;
}

std::vector<FwdConfigKey> fwd_configs() {
  std::vector<FwdConfigKey> out;
  for_each_table_entry([&]<int D, int Br, int Bc, int S, bool Causal, int Stager>() {
    out.push_back({D, Br, Bc, S, Causal, Stager});
  });
  return out;
}

}  // namespace rdna_attn
