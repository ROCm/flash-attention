// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Test-only stagers that exercise the non-default operand paths of the KvStager interface through
// the unchanged forward kernel (tests/test_fwd.py::test_fwd_stager_variants). Deliberately simple
// and slow (element-wise synchronous copies); they prove interface correctness, not performance.
//
//   ColVLds<Cfg>          K: Lds, Row ([Bc][kSmemLd]);  V: Lds, Col (V transposed: [D][Bc + 8])
//   GlobalVFragments<Cfg> K: Lds, Row;                  V: Fragments, loaded per wave straight from
//                                                       global with Mma::load_b<Row, Mem::Global>
//                                                       (LDS bypass; on gfx12 the opt-in
//                                                       global_load_tr path lives behind that call)
#pragma once

#include "rdna_attn/config.hpp"
#include "rdna_attn/stage/stage_concept.hpp"
#include "rdna_attn/types.hpp"

namespace rdna_attn::test {

using stage::Delivery;
using stage::Kv;
using stage::KvSource;

// Synchronous element-wise copy of block `blk` of one operand into LDS in order M (zero tail rows).
template <class Cfg, Major M>
__device__ void copy_block(typename Cfg::InT* dst, int ld, const typename Cfg::InT* src, int64_t stride,
                           int blk, int seqlen_k) {
  using T = typename Cfg::InT;
  for (int i = threadIdx.x; i < Cfg::Bc * Cfg::D; i += Cfg::kThreads) {
    const int r = i / Cfg::D, c = i % Cfg::D, key = blk * Cfg::Bc + r;
    *tile_ptr<M>(dst, ld, r, c) = key < seqlen_k ? src[int64_t(key) * stride + c] : T(0.f);
  }
}

template <class Cfg>
class ColVLds {
 public:
  using Config = Cfg;
  using InT = typename Cfg::InT;
  static constexpr int kStages = Cfg::Stages;
  static constexpr int kKLd = Cfg::kSmemLd, kVLd = Cfg::Bc + 8;
  static constexpr int kKTile = Cfg::Bc * kKLd, kVTile = Cfg::D * kVLd;
  static constexpr int kLdsBytes = kStages * (kKTile + kVTile) * int(sizeof(InT));
  template <Kv>
  static constexpr Delivery kDelivery = Delivery::Lds;
  template <Kv W>
  static constexpr Major kLdsMajor = W == Kv::K ? Major::Row : Major::Col;

  __device__ ColVLds(InT* lds, const KvSource<InT>& src) : lds_(lds), src_(src) {}

  template <Kv W>
  __device__ void issue(int blk, int stage) {
    const SmemTile<InT> t = tile<W>(stage);
    if constexpr (W == Kv::K)
      copy_block<Cfg, Major::Row>(t.ptr, t.ld, src_.k, src_.k_row_stride, blk, src_.seqlen_k);
    else
      copy_block<Cfg, Major::Col>(t.ptr, t.ld, src_.v, src_.v_row_stride, blk, src_.seqlen_k);
  }
  __device__ void commit() {}
  template <int N>
  __device__ void wait() {
    __syncthreads();
  }
  template <Kv W>
  __device__ SmemTile<InT> tile(int stage) const {
    if constexpr (W == Kv::K) return {lds_ + stage * kKTile, kKLd};
    else return {lds_ + kStages * kKTile + stage * kVTile, kVLd};
  }

 private:
  InT* lds_;
  KvSource<InT> src_;
};

template <class Cfg>
class GlobalVFragments {
 public:
  using Config = Cfg;
  using InT = typename Cfg::InT;
  static constexpr int kStages = Cfg::Stages;
  static constexpr int kLdsBytes = kStages * Cfg::Bc * Cfg::kSmemLd * int(sizeof(InT));  // K only
  template <Kv W>
  static constexpr Delivery kDelivery = W == Kv::K ? Delivery::Lds : Delivery::Fragments;
  template <Kv>
  static constexpr Major kLdsMajor = Major::Row;

  __device__ GlobalVFragments(InT* lds, const KvSource<InT>& src) : lds_(lds), src_(src) {}

  template <Kv W>
  __device__ void issue(int blk, int stage) {
    if constexpr (W == Kv::K)
      copy_block<Cfg, Major::Row>(lds_ + stage * Cfg::Bc * Cfg::kSmemLd, Cfg::kSmemLd, src_.k,
                                  src_.k_row_stride, blk, src_.seqlen_k);
    else
      v_blk_[stage] = blk;  // V is read on demand by fragment()
  }
  __device__ void commit() {}
  template <int N>
  __device__ void wait() {
    __syncthreads();
  }
  template <Kv W>
  __device__ SmemTile<InT> tile(int stage) const {
    static_assert(W == Kv::K, "V is delivered as fragments");
    return {lds_ + stage * Cfg::Bc * Cfg::kSmemLd, Cfg::kSmemLd};
  }
  // B(k, n) = V[block key key0 + k][d0 + n], keys >= seqlen_k read as 0.
  template <Kv W, class Mma>
  __device__ typename Mma::FragB fragment(int stage, int key0, int d0) const {
    static_assert(W == Kv::V, "K is delivered through LDS");
    const int key = v_blk_[stage] * Cfg::Bc + key0;
    const InT* p = src_.v + int64_t(key) * src_.v_row_stride + d0;
    const int ld = int(src_.v_row_stride), rows = src_.seqlen_k - key;
    return rows >= 16 ? Mma::template load_b<Major::Row, Mem::Global>(p, ld)
                      : Mma::template load_b<Major::Row, Mem::Global>(p, ld, Extent{rows, 16});
  }

 private:
  InT* lds_;
  KvSource<InT> src_;
  int v_blk_[kStages] = {};
};

}  // namespace rdna_attn::test
