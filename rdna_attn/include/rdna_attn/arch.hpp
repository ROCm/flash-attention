// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Architecture detection and per-architecture traits.
//
// Two worlds must be kept apart:
//  * Device pass: exactly one gfx target is being compiled, kDeviceArch names it. Use it only for
//    code *inside* device functions (choosing an intrinsic, a static_assert on LDS size, ...).
//  * Host pass: no target macro is defined and kDeviceArch == Arch::Host. Anything that becomes part
//    of a kernel's template arguments (Mma policy, stager, config) must therefore be chosen
//    explicitly (the build passes RDNA_ATTN_TARGET_FAMILY to both passes, src/fwd_dispatch.hpp), never from
//    kDeviceArch — otherwise host and device would instantiate different kernel symbols.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace rdna_attn {

enum class Arch {
  Host,     // host compilation pass (no device target)
  Generic,  // some other amdgcn target (e.g. RDNA2 gfx103x): SIMT only
  Gfx11,    // RDNA3 / RDNA3.5 (gfx110x, gfx115x): WMMA, A/B replicated across half-waves
  Gfx12,    // RDNA4 (gfx120x): WMMA, no replication
  Gfx1250,  // gfx1250 (GFX12.5 in LLVM's naming): WMMA + Tensor Data Mover, 320 KB LDS
};

#if defined(__gfx1250__)
inline constexpr Arch kDeviceArch = Arch::Gfx1250;  // note: also defines __GFX12__, test it first
#elif defined(__GFX12__)
inline constexpr Arch kDeviceArch = Arch::Gfx12;
#elif defined(__GFX11__)
inline constexpr Arch kDeviceArch = Arch::Gfx11;
#elif defined(__AMDGCN__)
inline constexpr Arch kDeviceArch = Arch::Generic;
#else
inline constexpr Arch kDeviceArch = Arch::Host;
#endif

template <Arch A>
struct ArchTraits;

template <>
struct ArchTraits<Arch::Generic> {
  static constexpr int kWaveSize = 32;  // we only support wave32 everywhere
  static constexpr int kLdsBytes = 64 * 1024;
};
template <>
struct ArchTraits<Arch::Gfx11> : ArchTraits<Arch::Generic> {};
template <>
struct ArchTraits<Arch::Gfx12> : ArchTraits<Arch::Generic> {};
template <>
struct ArchTraits<Arch::Gfx1250> : ArchTraits<Arch::Generic> {
  // LLVM: "GFX1250 supports up to 320 KB configurable LDS" (llvm-project PR #153645).
  static constexpr int kLdsBytes = 320 * 1024;
};
// Host pass: be permissive (largest LDS) so that compile-time budget checks only bite in the device
// pass, where the real limit of the target is known.
template <>
struct ArchTraits<Arch::Host> : ArchTraits<Arch::Generic> {
  static constexpr int kLdsBytes = ArchTraits<Arch::Gfx1250>::kLdsBytes;
};

using DeviceTraits = ArchTraits<kDeviceArch>;

// ---- wave32 ---------------------------------------------------------------------------------
// clang no longer exposes a wavefront-size macro, and __builtin_amdgcn_wavefrontsize() is folded
// by the backend, not the front end, so this cannot be a static_assert. The check costs nothing
// when the wave size is 32 (the branch folds away) and traps otherwise (e.g. -mwavefrontsize64).
__device__ __forceinline__ void assert_wave32() {
#if defined(__AMDGCN__)
  if (__builtin_amdgcn_wavefrontsize() != 32) __builtin_trap();
#endif
}
inline constexpr int kWaveSize = 32;

__device__ __forceinline__ int lane_id() { return __lane_id(); }

// ---- half-wave exchange ---------------------------------------------------------------------
// Returns the value held by lane (lane ^ 16), i.e. swaps the two 16-lane halves of the wave.
// gfx10+: v_permlanex16_b32 with identity selects (lane i of one row reads lane i of the other
// row), a single VALU op. Elsewhere: ds_bpermute via __shfl_xor.
__device__ __forceinline__ uint32_t swap_halves(uint32_t x) {
#if defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__)
  return __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false);
#else
  return static_cast<uint32_t>(__shfl_xor(static_cast<int>(x), 16, 32));
#endif
}
__device__ __forceinline__ float swap_halves(float x) {
  return __builtin_bit_cast(float, swap_halves(__builtin_bit_cast(uint32_t, x)));
}

// ---- wave vote ------------------------------------------------------------------------------
// True in every lane iff `pred` is true in at least one active lane of the wave. The result is
// wave-uniform (v_cmp into an SGPR mask, then s_cmp), so `if (wave_any(...))` is a scalar branch
// (s_cbranch_scc*) that skips its body for the whole wave.
__device__ __forceinline__ bool wave_any(bool pred) {
#if defined(__AMDGCN__)
  return __builtin_amdgcn_ballot_w32(pred) != 0u;
#else
  return pred;  // host pass: never executed
#endif
}

}  // namespace rdna_attn
