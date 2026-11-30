// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Compile-time configuration of the forward kernel.
//
// Every tile size, the precision and the pipeline depth are template parameters, so each instantiated
// kernel is fully specialised. New knobs are appended as defaulted parameters (or, if the list gets
// unwieldy, moved into a tag struct) so existing instantiations keep compiling.
#pragma once

#include <type_traits>

#include "rdna_attn/arch.hpp"

namespace rdna_attn {

// All MMA backends work on 16x16x16 wave-level tiles; the FA2 Q-split gives each wave 16 query rows.
inline constexpr int kWaveTileM = 16;
inline constexpr int kWaveTileN = 16;
inline constexpr int kWaveTileK = 16;

template <int Br_,                  // query rows per workgroup
          int Bc_,                  // keys per KV block
          int D_,                   // head dimension
          class InT_ = _Float16,    // Q/K/V/O element type: _Float16 or __bf16
          class AccT_ = float,      // accumulation / softmax type
          int Stages_ = 1,          // KV LDS buffers per operand (1 = no LDS double buffering)
          bool Causal_ = false,     // bottom-right aligned causal mask
          bool EvenM_ = false,      // promise: seqlen_q % Br == 0 (drops Q/O tail predicates)
          bool EvenN_ = false,      // promise: seqlen_k % Bc == 0 (drops KV tail predicates/masking)
          int SmemPad_ = 8>         // LDS row padding in elements (bank-conflict relief)
struct FwdConfig {
  using InT = InT_;
  using AccT = AccT_;

  static constexpr int Br = Br_;
  static constexpr int Bc = Bc_;
  static constexpr int D = D_;
  static constexpr int Stages = Stages_;
  static constexpr bool Causal = Causal_;
  static constexpr bool EvenM = EvenM_;
  static constexpr bool EvenN = EvenN_;
  static constexpr int SmemPad = SmemPad_;

  // One wave per kWaveTileM (16) query rows. Extension-point limitation: an MMA policy with
  // kM != 16 (fwd_kernel static_asserts Mma::kM == kWaveTileM) needs this to come from the policy.
  static constexpr int NumWaves = Br / kWaveTileM;
  static constexpr int kThreads = NumWaves * kWaveSize;

  // LDS footprint of the natural layout (one K and one V block each row-major [Bc][kSmemLd], Stages
  // buffers each), used by DirectLds. Other stagers may define their own layout (see SmemTile).
  static constexpr int kSmemLd = D + SmemPad;
  static constexpr int kKvTileBytes = Bc * kSmemLd * int(sizeof(InT));
  static constexpr int kKvLdsBytes = 2 * Stages * kKvTileBytes;  // K and V, Stages buffers each

  static_assert(std::is_same_v<InT, _Float16> || std::is_same_v<InT, __bf16>, "InT must be _Float16 or __bf16");
  static_assert(std::is_same_v<AccT, float>, "accumulation must be fp32");
  static_assert(Br >= kWaveTileM && Br % kWaveTileM == 0, "Br must be a multiple of 16 (one wave per 16 rows)");
  static_assert(Bc >= kWaveTileN && Bc % kWaveTileN == 0, "Bc must be a multiple of the MMA N (16)");
  static_assert(Bc % kWaveTileK == 0, "Bc is also the K dim of P·V: multiple of 16");
  static_assert(D >= kWaveTileK && D % kWaveTileK == 0, "D must be a multiple of 16");
  static_assert(kThreads <= 1024, "too many waves per workgroup");
  static_assert(Stages >= 1, "need at least one KV buffer");
  static_assert(SmemPad >= 0 && (SmemPad * sizeof(InT)) % 16 == 0,
                "LDS rows must stay 16-byte aligned (vectorised fragment loads)");
  // The LDS budget is asserted where the real footprint is known: by each stager for its kLdsBytes
  // (which may be smaller than kKvLdsBytes, e.g. when V bypasses LDS) and by the kernel for stager +
  // MMA scratch (device pass: real budget of the target; host pass permissive, ArchTraits<Host>).
};

}  // namespace rdna_attn
