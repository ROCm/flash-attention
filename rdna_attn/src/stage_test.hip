// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Test harness for the K/V stagers: stages every KV block of one (batch, head) and copies the LDS
// tiles back to global memory (raw rows, in storage order) so the host can compare them with torch.
#include <hip/hip_runtime.h>

#include "rdna_attn/config.hpp"
#include "rdna_attn/mma/wmma_gfx11.hpp"  // mma::PiLines (the gfx11 K row order)
#include "rdna_attn/stage/direct_lds.hpp"

using namespace rdna_attn;
using namespace rdna_attn::stage;

template <class Stager, class T = typename Stager::InT>
__global__ void stage_kernel(const T* k, const T* v, int64_t ks, int64_t vs, int seqlen_k, T* out_k,
                             T* out_v) {
  using Cfg = typename Stager::Config;
  extern __shared__ __attribute__((aligned(16))) char smem_raw[];
  Stager st(reinterpret_cast<T*>(smem_raw), KvSource<T>{k, v, ks, vs, seqlen_k});
  const int nblk = (seqlen_k + Cfg::Bc - 1) / Cfg::Bc;

  auto consume = [&](int j) {
    auto tk = st.template tile<Kv::K>(j % Cfg::Stages);
    auto tv = st.template tile<Kv::V>(j % Cfg::Stages);
    for (int i = threadIdx.x; i < Cfg::Bc * Cfg::D; i += Cfg::kThreads) {
      const int r = i / Cfg::D, c = i % Cfg::D;
      out_k[int64_t(j * Cfg::Bc + r) * Cfg::D + c] = tk.ptr[r * tk.ld + c];
      out_v[int64_t(j * Cfg::Bc + r) * Cfg::D + c] = tv.ptr[r * tv.ld + c];
    }
    __syncthreads();  // all reads of the buffers done before they may be re-issued
  };

  if constexpr (Cfg::Stages == 1) {
    for (int j = 0; j < nblk; ++j) {
      st.template issue<Kv::K>(j, 0);
      st.template issue<Kv::V>(j, 0);
      st.commit();
      st.template wait<0>();
      consume(j);
    }
  } else {  // pipelined: block j+1 is in flight while block j is consumed
    st.template issue<Kv::K>(0, 0);
    st.template issue<Kv::V>(0, 0);
    st.commit();
    for (int j = 0; j < nblk; ++j) {
      if (j + 1 < nblk) {
        st.template issue<Kv::K>(j + 1, (j + 1) % Cfg::Stages);
        st.template issue<Kv::V>(j + 1, (j + 1) % Cfg::Stages);
        st.commit();
        st.template wait<1>();
      } else {
        st.template wait<0>();
      }
      consume(j);
    }
  }
}

// Global flag of the current launch: stage K in the gfx11 row order (mma::PiLines) instead of naturally.
static bool g_pi_lines = false;

template <class T, int Br, int Bc, int D, int S, bool Reg>
static void run_one(const void* k, const void* v, int64_t ks, int64_t vs, int sk, void* ok, void* ov,
                    hipStream_t stream) {
  using Cfg = FwdConfig<Br, Bc, D, T, float, S>;
  auto go = [&]<class St>() {
    hipLaunchKernelGGL(stage_kernel<St>, dim3(1), dim3(Cfg::kThreads), St::kLdsBytes, stream, static_cast<const T*>(k),
                       static_cast<const T*>(v), ks, vs, sk, static_cast<T*>(ok), static_cast<T*>(ov));
  };
  if (g_pi_lines) go.template operator()<DirectLdsImpl<Cfg, Reg, mma::PiLines>>();
  else go.template operator()<DirectLdsImpl<Cfg, Reg>>();
}

template <class T, int Br, int Bc, int D, bool Reg>
static bool dispatch_s(int S, const void* k, const void* v, int64_t ks, int64_t vs, int sk, void* ok,
                       void* ov, hipStream_t st) {
  if (S == 1) { run_one<T, Br, Bc, D, 1, Reg>(k, v, ks, vs, sk, ok, ov, st); return true; }
  // Skip configs that would exceed the 64 KB LDS budget (FwdConfig static_asserts it).
  if constexpr (2 * 2 * Bc * (D + 8) * 2 <= 64 * 1024)
  if (S == 2) { run_one<T, Br, Bc, D, 2, Reg>(k, v, ks, vs, sk, ok, ov, st); return true; }
  return false;
}
template <class T, int Br, int Bc, int D>
static bool dispatch_r(bool reg, int S, const void* k, const void* v, int64_t ks, int64_t vs, int sk,
                       void* ok, void* ov, hipStream_t st) {
  return reg ? dispatch_s<T, Br, Bc, D, true>(S, k, v, ks, vs, sk, ok, ov, st)
             : dispatch_s<T, Br, Bc, D, false>(S, k, v, ks, vs, sk, ok, ov, st);
}

template <class T>
static bool launch_t(int Br, int Bc, int D, int stages, bool reg, const void* k, const void* v, int64_t ks,
                     int64_t vs, int sk, void* ok, void* ov, hipStream_t st) {
#define CASE(BR, BC, DD)   if (Br == BR && Bc == BC && D == DD) return dispatch_r<T, BR, BC, DD>(reg, stages, k, v, ks, vs, sk, ok, ov, st);
  CASE(64, 32, 64) CASE(64, 64, 64) CASE(64, 32, 128) CASE(64, 64, 128)
  CASE(48, 32, 64)  // 96 threads: vector count not divisible by thread count (uneven split path)
#undef CASE
  return false;
}

bool launch_stage_test(bool bf16, int Br, int Bc, int D, int stages, bool reg, bool pi_lines, const void* k,
                       const void* v, int64_t ks, int64_t vs, int sk, void* ok, void* ov, hipStream_t st) {
  g_pi_lines = pi_lines;
  return bf16 ? launch_t<__bf16>(Br, Bc, D, stages, reg, k, v, ks, vs, sk, ok, ov, st)
              : launch_t<_Float16>(Br, Bc, D, stages, reg, k, v, ks, vs, sk, ok, ov, st);
}
