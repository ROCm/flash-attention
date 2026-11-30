// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Tdm: K/V staging with the gfx1250 Tensor Data Mover (GFX12.5 in LLVM's naming).
// STUB - the hook a gfx1250 build fills.
//
// The TDM is a descriptor-driven global<->LDS DMA engine: one lane issues a single instruction that
// copies a whole 2D tile (hardware handles row strides and out-of-bounds zero-fill) without passing
// through VGPRs. Progress is tracked by a per-wave TENSORcnt counter.
//
// Verified (amdclang with gfx1250 support, development toolchain):
//   * Builtins exist: __builtin_amdgcn_tensor_load_to_lds(v4u32 g0, v8i32 g1, v4i32 g2, v4i32 g3,
//     v8i32 g4, imm i32 cpol)  [clang signature "vV4UiV8iV4iV4iV8iIi", feature gfx1250-insts] and
//     __builtin_amdgcn_s_wait_tensorcnt(imm u16). A test kernel calling both compiles with
//     --offload-arch=gfx1250 and is rejected on gfx1100 ("needs target feature gfx1250-insts").
// NOT verified: the bit layout of the descriptor groups (LDS/global addresses, data size, tensor and
//   tile dims, strides, padding, OOB handling), and no gfx1250 hardware was available. None of it is
//   encoded here; the descriptor setup below is the plan, not code.
//
// Planned mapping onto the KvStager contract (all arguments uniform):
//   issue<Kv>(blk, stage)  one elected lane builds the descriptor for tile [blk*Bc, +Bc) x [0, D):
//                          global base = k/v + blk*Bc*row_stride, dim0 = D (contiguous),
//                          dim1 = seqlen_k - blk*Bc (hardware OOB zero-fill gives the tail rows),
//                          stride1 = row_stride, LDS base = tile<Kv>(stage).ptr, LDS row pitch =
//                          Config::kSmemLd (descriptor padding fields), then calls
//                          __builtin_amdgcn_tensor_load_to_lds. Constant fields can be precomputed in
//                          the constructor.
//   commit()               no-op: every tensor_load increments TENSORcnt; a "group" is the issues
//                          since the previous commit. Issue K and V in every group so a group is a
//                          constant 2 transfers.
//   wait<N>()              __builtin_amdgcn_s_wait_tensorcnt(2 * N) (an immediate), then the
//                          workgroup barrier so waves that did not issue see the data (TENSORcnt only
//                          covers the issuing wave's transfers). Completion is in order, as the
//                          concept requires.
//   tile<Kv>(stage)        identical to DirectLds.
#pragma once

#include "rdna_attn/arch.hpp"
#include "rdna_attn/config.hpp"
#include "rdna_attn/stage/stage_concept.hpp"
#include "rdna_attn/types.hpp"

namespace rdna_attn::stage {

namespace detail {
template <class>
inline constexpr bool kTdmNotImplemented = false;  // dependent false for static_assert
}

template <class Cfg>
class Tdm {
 public:
  using Config = Cfg;
  using InT = typename Cfg::InT;
  static constexpr int kStages = Cfg::Stages;
  static constexpr int kLdsBytes = Cfg::kKvLdsBytes;
  template <Kv>
  static constexpr Delivery kDelivery = Delivery::Lds;
  template <Kv>
  static constexpr Major kLdsMajor = Major::Row;  // natural [Bc][kSmemLd] copy of both K and V

  // Using the stager (instantiating the constructor) is a compile error until a gfx1250
  // implementation exists. Merely naming the type, e.g. in the concept check below, is fine.
  __device__ Tdm(InT* lds, const KvSource<InT>&) : lds_(lds) {
    static_assert(detail::kTdmNotImplemented<Cfg>,
                  "Tdm stager is a stub: implement it for gfx1250 (see header comment) before use");
  }

  template <Kv which>
  __device__ void issue(int, int) {}
  __device__ void commit() {}
  template <int N>
  __device__ void wait() {}

  template <Kv which>
  __device__ SmemTile<InT> tile(int stage) const {
    return {lds_ + ((which == Kv::K ? 0 : kStages) + stage) * (Cfg::Bc * Cfg::kSmemLd), Cfg::kSmemLd};
  }

 private:
  InT* lds_;
};

static_assert(KvStager<Tdm<FwdConfig<64, 64, 128>>>);

}  // namespace rdna_attn::stage
