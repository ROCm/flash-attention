// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// SIMT backend: the K/V copy fast path and the causal wave skip follow RDNA_ATTN_KV_FASTPATH_SIMT and
// RDNA_ATTN_CAUSAL_WAVE_SKIP_SIMT (default 0; types.hpp), not the WMMA values.
#include "rdna_attn/types.hpp"
#undef RDNA_ATTN_KV_FASTPATH
#define RDNA_ATTN_KV_FASTPATH RDNA_ATTN_KV_FASTPATH_SIMT
#undef RDNA_ATTN_CAUSAL_WAVE_SKIP
#define RDNA_ATTN_CAUSAL_WAVE_SKIP RDNA_ATTN_CAUSAL_WAVE_SKIP_SIMT
#include "fwd_dispatch.hpp"
namespace rdna_attn {
RDNA_ATTN_FWD_INSTANTIATE(_Float16, mma::Simt<_Float16>)
}
