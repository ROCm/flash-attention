// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Stage-level tests of TransposeLds / GlobalTrFragments (tests/test_stage.py::test_vpath_stage):
// stages every KV block of one (batch, head) and writes back
//   out_k / out_v : the logical blocks X(key, d) as delivered to the kernel ([nblk * Bc, D]), read from
//                   LDS through tile() + kLdsMajor, or for Delivery::Fragments rebuilt from
//                   fragment<V, Mma>() as I · B with one MMA (exact) and stored with store_c,
//   raw_v         : the raw V LDS tiles ([nblk, D, ld_v]) of TransposeLds (layout check, storage row order), if
//                   non-null.
// The stagers are built with TestMma's line order (Lines::Staged operands are un-permuted by read_operand).
#include <hip/hip_runtime.h>

#include <type_traits>

#include "rdna_attn/config.hpp"
#include "rdna_attn/mma/simt.hpp"
#include "rdna_attn/mma/wmma_gfx11.hpp"
#include "rdna_attn/mma/wmma_gfx12.hpp"
#include "rdna_attn/stage/global_tr_fragments.hpp"
#include "rdna_attn/stage/transpose_lds.hpp"

using namespace rdna_attn;
using namespace rdna_attn::stage;

#if RDNA_ATTN_TARGET_FAMILY == 11
template <class T>
using TestMma = mma::WmmaGfx11<T>;
#elif RDNA_ATTN_TARGET_FAMILY == 12
template <class T>
using TestMma = mma::WmmaGfx12<T>;
#else
template <class T>
using TestMma = mma::Simt<T>;
#endif

template <class St, class Mma, class T, Kv W>
__device__ void read_operand(const St& st, int j, int stage, T* out, const T* eye) {
  using Cfg = typename St::Config;
  if constexpr (St::template kDelivery<W> == Delivery::Lds) {
    constexpr Major M = St::template kLdsMajor<W>;
    constexpr bool kStaged = lds_lines_v<St, W> == Lines::Staged;
    using LO = typename St::LineOrder;
    const SmemTile<T> t = st.template tile<W>(stage);
    for (int i = threadIdx.x; i < Cfg::Bc * Cfg::D; i += Cfg::kThreads) {
      const int r = i / Cfg::D, c = i % Cfg::D;
      // Staged lines are the storage rows: keys of a Row tile, d of a Col tile.
      // P-order V (kPvKeySwap): key r of V line (column) c stored at key r ^ pv_key_xor(c).
      const int rk = W == Kv::V && pv_key_swap_v<St> ? r ^ LO::pv_key_xor(c & 15) : r;
      const int rs = kStaged && M == Major::Row ? staged_row<LO>(rk) : rk;
      const int cs = kStaged && M == Major::Col ? staged_row<LO>(c) : c;
      out[int64_t(j * Cfg::Bc + r) * Cfg::D + c] = *tile_ptr<M>(t.ptr, t.ld, rs, cs);
    }
  } else {
    // Every wave rebuilds the whole block (as in the kernel); wave 0 stores it.
    const typename Mma::FragA a = Mma::template load_a<Major::Row>(eye, 16);
    for (int key0 = 0; key0 < Cfg::Bc; key0 += 16)
      for (int d0 = 0; d0 < Cfg::D; d0 += 16) {
        typename Mma::FragC c;
        Mma::fill(c, 0.f);
        Mma::mma(c, a, st.template fragment<W, Mma>(stage, key0, d0));
        if (threadIdx.x < kWaveSize) Mma::store_c(out + int64_t(j * Cfg::Bc + key0) * Cfg::D + d0, Cfg::D, c);
      }
  }
}

template <class St, class Mma, class T = typename St::InT>
__global__ void vpath_stage_kernel(const T* k, const T* v, int64_t ks, int64_t vs, int seqlen_k, T* out_k, T* out_v,
                                   T* raw_v, const T* eye) {
  using Cfg = typename St::Config;
  extern __shared__ __attribute__((aligned(16))) char smem_raw[];
  St st(reinterpret_cast<T*>(smem_raw), KvSource<T>{k, v, ks, vs, seqlen_k});
  const int nblk = (seqlen_k + Cfg::Bc - 1) / Cfg::Bc;

  auto consume = [&](int j) {
    const int s = j % Cfg::Stages;
    read_operand<St, Mma, T, Kv::K>(st, j, s, out_k, eye);
    read_operand<St, Mma, T, Kv::V>(st, j, s, out_v, eye);
    if constexpr (St::template kDelivery<Kv::V> == Delivery::Lds) {
      if (raw_v) {
        const SmemTile<T> t = st.template tile<Kv::V>(s);
        for (int i = threadIdx.x; i < Cfg::D * t.ld; i += Cfg::kThreads)
          raw_v[int64_t(j) * Cfg::D * t.ld + i] = t.ptr[i];
      }
    }
    __syncthreads();  // all reads done before the buffers may be re-issued
  };

  if constexpr (Cfg::Stages == 1) {
    for (int j = 0; j < nblk; ++j) {
      st.template issue<Kv::K>(j, 0);
      st.template issue<Kv::V>(j, 0);
      st.commit();
      st.template wait<0>();
      consume(j);
    }
  } else {  // block j+1 in flight while block j is consumed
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

template <int Kind, class Cfg, class LO = typename TestMma<typename Cfg::InT>::LineOrder>
using TestStager = std::conditional_t<
    Kind == 0, TransposeLds<Cfg, LO>,
    std::conditional_t<Kind == 1, TransposeLdsRegPrefetch<Cfg, LO>,
                       std::conditional_t<Kind == 2, GlobalTrFragments<Cfg, LO>, GlobalTrFragmentsRegPrefetch<Cfg, LO>>>>;

// Storage row of logical line n (0..15) in the stagers' line order, and its P-order key xor (raw V check).
int vpath_staged_row(int n) { return TestMma<_Float16>::LineOrder::lds_row(n); }
int vpath_pv_key_xor(int n) { return TestMma<_Float16>::LineOrder::pv_key_xor(n); }

constexpr int test_lds_bytes(int kind, int d, int bc, int s) {
  return kind <= 1 ? s * (bc * (d + 8) + d * (bc + 8)) * 2 : s * bc * (d + 8) * 2;
}

template <int... V, class F>
void each(F&& f) {
  (f.template operator()<V>(), ...);
}

struct Launch {
  int kind, br, bc, d, s;
  const void *k, *v;
  int64_t ks, vs;
  int sk;
  void *ok, *ov, *raw;
  const void* eye;
  int* ld_v;
  hipStream_t stream;
};

// Br = 48 -> 96 threads: uneven K-vector and V-group splits. Br = 64, Bc = 32, D = 64: fewer V groups
// (32) than threads (64).
template <class T>
static bool launch_t(const Launch& l) {
  bool done = false;
  each<0, 1, 2, 3>([&]<int K>() {
    each<48, 64>([&]<int BR>() {
      each<32, 64>([&]<int BC>() {
        each<64, 128>([&]<int D>() {
          each<1, 2>([&]<int S>() {
            if constexpr (test_lds_bytes(K, D, BC, S) <= 64 * 1024) {
              if (done || l.kind != K || l.br != BR || l.bc != BC || l.d != D || l.s != S) return;
              using Cfg = FwdConfig<BR, BC, D, T, float, S>;
              using St = TestStager<K, Cfg>;
              static_assert(KvStagerFor<St, TestMma<T>>);
              if constexpr (K <= 1) *l.ld_v = St::kVLd;
              else *l.ld_v = 0;
              hipLaunchKernelGGL((vpath_stage_kernel<St, TestMma<T>>), dim3(1), dim3(Cfg::kThreads), St::kLdsBytes,
                                 l.stream, static_cast<const T*>(l.k), static_cast<const T*>(l.v), l.ks, l.vs, l.sk,
                                 static_cast<T*>(l.ok), static_cast<T*>(l.ov), static_cast<T*>(l.raw),
                                 static_cast<const T*>(l.eye));
              done = true;
            }
          });
        });
      });
    });
  });
  return done;
}

bool launch_vpath_stage_test(bool bf16, int kind, int Br, int Bc, int D, int S, const void* k, const void* v,
                             int64_t ks, int64_t vs, int sk, void* ok, void* ov, void* raw, const void* eye, int* ld_v,
                             hipStream_t st) {
  const Launch l{kind, Br, Bc, D, S, k, v, ks, vs, sk, ok, ov, raw, eye, ld_v, st};
  return bf16 ? launch_t<__bf16>(l) : launch_t<_Float16>(l);
}
