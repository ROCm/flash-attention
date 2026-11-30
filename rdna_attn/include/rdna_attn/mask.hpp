// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Attention masks: key tail (seqlen_k not a multiple of Bc) and causal, bottom-right aligned as in
// flash_attn: query i may attend key j iff j <= i + (seqlen_k - seqlen_q). With seqlen_k < seqlen_q
// the first seqlen_q - seqlen_k query rows see no key at all (fully masked: O = 0, LSE = +inf).
// Masking works on logical (row, col) coordinates through Mma::for_each.
#pragma once

#include <hip/hip_runtime.h>

#include <cmath>

namespace rdna_attn {

template <bool Causal, bool EvenN>
struct Mask {
  int seqlen_q;
  int seqlen_k;

  __device__ int diag() const { return seqlen_k - seqlen_q; }

  // Number of KV blocks a workgroup whose last query row is m_last must visit (causal: early exit
  // once every key is to the right of the diagonal of m_last). May be 0.
  __device__ int n_blocks(int m_last, int Bc) const {
    int n = (seqlen_k + Bc - 1) / Bc;
    if constexpr (Causal) {
      const int max_key = m_last + diag();
      n = max_key < 0 ? 0 : min(n, max_key / Bc + 1);
    }
    return n;
  }

  // Whether the block starting at key n0 needs element masking for the 16 rows starting at m0.
  __device__ bool needs_mask(int n0, int Bc, int m0) const {
    bool need = false;
    if constexpr (!EvenN) need = n0 + Bc > seqlen_k;
    if constexpr (Causal) need = need || n0 + Bc - 1 > m0 + diag();
    return need;
  }

  // s[N] covers rows [m0, m0 + 16) and keys [n0, n0 + 16 N): masked scores become -inf.
  template <class Mma, int N>
  __device__ void apply(typename Mma::FragC (&s)[N], int m0, int n0) const {
    const int sk = seqlen_k, dg = diag();
    Mma::for_each(s, [=](int r, int c, float& x) {
      const int j = n0 + c;
      bool masked = j >= sk;
      if constexpr (Causal) masked = masked || j > m0 + r + dg;
      if (masked) x = -INFINITY;
    });
  }
};

}  // namespace rdna_attn
