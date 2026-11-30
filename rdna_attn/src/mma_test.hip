// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Debug kernels exercising the MMA policies (tests/test_mma.py). One wave (32 threads) per launch.
#include <hip/hip_runtime.h>

#include <type_traits>

#include "mma_test.hpp"
#include "rdna_attn/mma/simt.hpp"
#include "rdna_attn/mma/wmma_gfx11.hpp"
#include "rdna_attn/mma/wmma_gfx12.hpp"

using namespace rdna_attn;

namespace {

// C(16 x N) = A(16 x K) · B(K x N), K and N multiples of 16. Bounded: only A[:m, :k], B[:k, :n] are
// read and only C[:m, :n] is written.
template <class M, Major MA, Major MB, bool Bounded, Mem MemB>
__global__ void gemm_kernel(GemmArgs g) {
  using half_t = typename M::InT;
  assert_wave32();
  const auto* A = static_cast<const half_t*>(g.a);
  const auto* B = static_cast<const half_t*>(g.b);
  for (int nt = 0; nt < g.N / 16; ++nt) {
    typename M::FragC c;
    M::fill(c, 0.f);
    for (int kt = 0; kt < g.K / 16; ++kt) {
      const half_t* pa = tile_ptr<MA>(A, g.lda, 0, 16 * kt);
      const half_t* pb = tile_ptr<MB>(B, g.ldb, 16 * kt, 16 * nt);
      if constexpr (Bounded) {
        M::mma(c, M::template load_a<MA>(pa, g.lda, Extent{g.m_valid, g.k_valid - 16 * kt}),
               M::template load_b<MB, MemB>(pb, g.ldb, Extent{g.k_valid - 16 * kt, g.n_valid - 16 * nt}));
      } else {
        M::mma(c, M::template load_a<MA>(pa, g.lda), M::template load_b<MB, MemB>(pb, g.ldb));
      }
    }
    if constexpr (Bounded)
      M::store_c(g.c + 16 * nt, g.ldc, c, Extent{g.m_valid, g.n_valid - 16 * nt});
    else
      M::store_c(g.c + 16 * nt, g.ldc, c);
  }
}

// for_each coordinates: out[16][32] = row * 100 + col for a strip of 2 fragments, and a single
// fragment filled with 7 then tagged through the single-fragment overload into out2[16][16].
template <class M>
__global__ void coords_kernel(float* out, float* out2) {
  typename M::FragC cs[2];
  M::fill(cs[0], 0.f);
  M::fill(cs[1], 0.f);
  M::for_each(cs, [](int r, int c, float& x) { x = float(r * 100 + c); });
  M::store_c(out, 32, cs[0]);
  M::store_c(out + 16, 32, cs[1]);
  typename M::FragC c;
  M::fill(c, 7.f);
  M::for_each(c, [](int r, int col, float& x) { x += float(r * 100 + col); });
  M::store_c(out2, 16, c);
}

// Row ops on a 16 x 32 strip S (2 fragments) and a per-row vector v[16]:
//   rmax, rsum (strip), rmax1 (fragment 0 only), rmap = max(rmax, v) via row_map,
//   scaled = S * v[row], expd = exp2(S - rmax[row]) via apply_rows.
template <class M>
__global__ void rowops_kernel(const float* S, const float* v, float* rmax, float* rsum, float* rmax1,
                              float* rmap, float* scaled, float* expd) {
  typename M::FragC s[2];
  M::for_each(s, [&](int r, int c, float& x) { x = S[r * 32 + c]; });
  auto rv = M::row_fill(0.f);
  M::row_for_each(rv, [&](int r, float& x) { x = v[r]; });

  const auto mx = M::row_reduce_max(s);
  M::store_rows(rmax, 1, mx, 16);
  M::store_rows(rsum, 1, M::row_reduce_sum(s), 16);
  M::store_rows(rmax1, 1, M::row_reduce_max(s[0]), 16);
  M::store_rows(rmap, 1, M::row_map([](float a, float b) { return __builtin_fmaxf(a, b); }, mx, rv), 16);

  typename M::FragC t[2] = {s[0], s[1]};
  M::scale_rows(t[0], rv);
  M::scale_rows(t[1], rv);
  M::store_c(scaled, 32, t[0]);
  M::store_c(scaled + 16, 32, t[1]);

  M::apply_rows(s, mx, [](int, int, float& x, float m) { x = exp2f(x - m); });
  M::store_c(expd, 32, s[0]);
  M::store_c(expd + 16, 32, s[1]);
}

// row_any (wave vote): out[0] = row_any(a[r] > b[r]), out[1] = row_any(a[r] > b[r] + 0) evaluated with the RowVecs
// built via row_for_each; out[2] = 1 iff every lane agreed on out[0] (the vote is wave-uniform).
template <class M>
__global__ void rowany_kernel(const float* a, const float* b, int* out) {
  auto ra = M::row_fill(0.f), rb = M::row_fill(0.f);
  M::row_for_each(ra, [&](int r, float& x) { x = a[r]; });
  M::row_for_each(rb, [&](int r, float& x) { x = b[r]; });
  const bool any = M::row_any([](float x, float y) { return x > y; }, ra, rb);
  const bool any0 = M::row_any([](float x, float y) { return x > y + 0.f; }, ra, rb);
  const bool all_same = __builtin_amdgcn_ballot_w32(any) == 0u || __builtin_amdgcn_ballot_w32(any) == ~0u;
  if (threadIdx.x == 0) {
    out[0] = any;
    out[1] = any0;
    out[2] = all_same;
  }
}

// accum_to_operand_a_rowsum on a 16 x 32 strip P (2 fragments): rsum[r] = row_partial_total of: fill(init), add
// fragment 0, scale by alpha[r], add fragment 1 (= (init_total + sum0) * alpha + sum1; init_total is the total of
// fill(init), returned in rsum[32:48]); rsum[16:32] = both fragments with KeySwap, no scaling; and
// same[0] = 1 iff every lane's A fragments are bit-identical to accum_to_operand_a<KeySwap> (both KeySwap values).
template <class M>
__global__ void rowsum_kernel(const float* P, const float* alpha, float init, float* rsum, int* same) {
  typename M::FragC s[2];
  M::for_each(s, [&](int r, int c, float& x) { x = P[r * 32 + c]; });
  auto al = M::row_fill(0.f);
  M::row_for_each(al, [&](int r, float& x) { x = alpha[r]; });
  using A = typename M::FragA;
  bool eq = true;
  auto bytes_eq = [](const A& x, const A& y) {
    const auto* a = reinterpret_cast<const unsigned char*>(&x);
    const auto* b = reinterpret_cast<const unsigned char*>(&y);
    bool e = true;
    for (unsigned i = 0; i < sizeof(A); ++i) e = e && a[i] == b[i];
    return e;
  };
  typename M::RowPartial part = M::row_partial_fill(init);
  typename M::RowPartial part2 = M::row_partial_fill(0.f);
  M::store_rows(rsum + 32, 1, M::row_partial_total(part), 16);
  for (int i = 0; i < 2; ++i) {
    if (i == 1) M::row_partial_scale(part, al);
    const A a = M::template accum_to_operand_a<false>(s[i], nullptr);
    const A b = M::template accum_to_operand_a_rowsum<false>(s[i], nullptr, part);
    const A c = M::template accum_to_operand_a<true>(s[i], nullptr);
    const A d = M::template accum_to_operand_a_rowsum<true>(s[i], nullptr, part2);
    eq = eq && bytes_eq(a, b) && bytes_eq(c, d);
  }
  M::store_rows(rsum, 1, M::row_partial_total(part), 16);
  M::store_rows(rsum + 16, 1, M::row_partial_total(part2), 16);
  if (__builtin_amdgcn_ballot_w32(!eq) == 0u && threadIdx.x == 0) same[0] = 1;
}

// O(16 x 32) = fp16(P)(16 x 32) · V(32 x 32): P built as f32 C fragments, converted with
// accum_to_operand_a, V loaded as in the FA2 P·V step. V storage: Row (v[k * 32 + n]) or Col (v[n * 32 + k]),
// optionally copied to LDS first (row stride 40); with L = Lines::Staged the LDS copy stores V's lines (the
// columns n of a Row tile, the rows of a Col tile) in M::LineOrder and the loads are Lines::Staged. k_valid < 32:
// bounded loads (Extent{k_valid - 16 kt, 16}), keys >= k_valid are never read. KeySwap (with lds): the LDS copy
// stores V in P order (key k of line n at k ^ LineOrder::pv_key_xor(n)) and P is converted with
// accum_to_operand_a<true>. Also stores fp16(P) via store_c.
template <class M, Major MV, Lines L, bool KeySwap = false>
__global__ void p_to_a_kernel(const float* P, const typename M::InT* V, float* Out, typename M::InT* Ph, int k_valid,
                              bool lds) {
  using half_t = typename M::InT;
  __shared__ alignas(16) half_t scratch[M::kAccToAScratchBytes > 0 ? M::kAccToAScratchBytes / 2 : 1];
  __shared__ alignas(16) half_t sv[32 * 40];
  const half_t* pv = V;
  int ld = 32;
  if (lds) {
    for (int i = threadIdx.x; i < 32 * 32; i += 32) {
      int r = i / 32, c = i % 32;  // storage row / column of V; lines: columns (Row) or rows (Col)
      if constexpr (KeySwap) {     // key index ^= pv_key_xor(line)
        using LO = typename M::LineOrder;
        if (MV == Major::Row) r ^= LO::pv_key_xor(c & 15);
        else c ^= LO::pv_key_xor(r & 15);
      }
      if constexpr (L == Lines::Staged) {
        if (MV == Major::Row) c = staged_row<typename M::LineOrder>(c);
        else r = staged_row<typename M::LineOrder>(r);
      }
      sv[r * 40 + c] = V[i];
    }
    __syncthreads();
    pv = sv;
    ld = 40;
  }
  typename M::FragC p[2];
  M::for_each(p, [&](int r, int c, float& x) { x = P[r * 32 + c]; });
  M::store_c(Ph, 32, p[0]);
  M::store_c(Ph + 16, 32, p[1]);
  typename M::FragA pa[2] = {M::template accum_to_operand_a<KeySwap>(p[0], scratch),
                             M::template accum_to_operand_a<KeySwap>(p[1], scratch)};
  for (int nt = 0; nt < 2; ++nt) {
    typename M::FragC o;
    M::fill(o, 0.f);
    for (int kt = 0; kt < 2; ++kt) {
      const half_t* q = tile_ptr<MV>(pv, ld, 16 * kt, 16 * nt);
      if (k_valid >= 32) {
        if (lds) M::mma(o, pa[kt], M::template load_b<MV, Mem::Lds, L>(q, ld));
        else M::mma(o, pa[kt], M::template load_b<MV, Mem::Global, L>(q, ld));
      } else {
        M::mma(o, pa[kt], M::template load_b<MV, Mem::Any, L>(q, ld, Extent{k_valid - 16 * kt, 16}));
      }
    }
    M::store_c(Out + 16 * nt, 32, o);
  }
}

// Raw gfx11 builtin with the *documented* (non-swapped) operand layout and A(m,0)=m, A(m,1)=1,
// B(0,n)=16, B(1,n)=n, i.e. C(m,n) = 16m + n. out[lane * 8 + i] = raw accumulator element i.
__global__ void gfx11_raw_kernel(float* out) {
#if defined(__GFX11__)
  using half_t = _Float16;
  using v16h = mma::detail::vec<_Float16, 16>;
  using v8f = mma::detail::v8f;
  const int l = __lane_id(), m = l % 16, n = l % 16;
  v16h a = {}, b = {};
  a[0] = half_t(m);   // a[k] = A(l%16, k)
  a[1] = half_t(1);
  b[0] = half_t(16);  // b[k] = B(k, l%16)
  b[1] = half_t(n);
  v8f c = {};
  c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
  for (int i = 0; i < 8; ++i) out[l * 8 + i] = c[i];
#endif
}

// Raw A/B fragment registers as loaded by WmmaGfx11::load_a / load_b<.., LB>: out[lane][0..7] = FragA
// words, out[lane][8..15] = FragB words. A and B are 16 x 16 storage tiles (row stride lda / ldb). With
// MemS == Mem::Lds the tiles are first copied to LDS (row stride 24) and loaded from there; with
// LB == Lines::Staged the copy of B stores its lines in M::LineOrder (the registers must not change).
template <class M, Major MA, Major MB, Mem MemS, Lines LB>
__global__ void frag_dump_kernel(const typename M::InT* A, int lda, const typename M::InT* B, int ldb,
                                 unsigned* out) {
  using half_t = typename M::InT;
  __shared__ alignas(16) half_t sa[16 * 24];
  __shared__ alignas(16) half_t sb[16 * 24];
  const half_t* pa = A;
  const half_t* pb = B;
  int la = lda, lb = ldb;
  if constexpr (MemS == Mem::Lds) {
    for (int i = threadIdx.x; i < 256; i += 32) {
      sa[(i / 16) * 24 + i % 16] = A[(i / 16) * lda + i % 16];
      int r = i / 16, c = i % 16;  // B lines: columns of a Row tile, rows of a Col tile
      if constexpr (LB == Lines::Staged) {
        if (MB == Major::Row) c = staged_row<typename M::LineOrder>(c);
        else r = staged_row<typename M::LineOrder>(r);
      }
      sb[r * 24 + c] = B[(i / 16) * ldb + i % 16];
    }
    __syncthreads();
    pa = sa; pb = sb; la = lb = 24;
  }
  const auto fa = M::template load_a<MA, MemS>(pa, la);
  const auto fb = M::template load_b<MB, MemS, LB>(pb, lb);
  const int l = __lane_id();
  const auto wa = __builtin_bit_cast(mma::detail::vec<unsigned, 8>, fa.v);
  const auto wb = __builtin_bit_cast(mma::detail::vec<unsigned, 8>, fb.v);
  for (int i = 0; i < 8; ++i) {
    out[l * 16 + i] = wa[i];
    out[l * 16 + 8 + i] = wb[i];
  }
}

// C(16 x 16) = A·B through M::mma, but the upper half-wave (lanes 16..31) of both operand fragments is
// altered first: mode 0 = untouched (replicated, correct), 1 = zeroed, 2 = lane-swapped (lane l >= 16
// takes the fragment of lane (l + 1) % 16 instead of l - 16). Negative control for the replication rule.
template <class M, Major MA, Major MB>
__global__ void upper_half_kernel(const typename M::InT* A, int lda, const typename M::InT* B, int ldb,
                                  float* C, int mode) {
  using w8 = mma::detail::vec<unsigned, 8>;
  auto fa = M::template load_a<MA>(A, lda);
  auto fb = M::template load_b<MB>(B, ldb);
  const int l = __lane_id();
  auto wa = __builtin_bit_cast(w8, fa.v);
  auto wb = __builtin_bit_cast(w8, fb.v);
  if (mode != 0) {
    for (int i = 0; i < 8; ++i) {
      const unsigned sa = __shfl(wa[i], (l + 1) & 15, 32), sb = __shfl(wb[i], (l + 1) & 15, 32);
      if (l >= 16) {
        wa[i] = mode == 1 ? 0u : sa;
        wb[i] = mode == 1 ? 0u : sb;
      }
    }
  }
  fa.v = __builtin_bit_cast(decltype(fa.v), wa);
  fb.v = __builtin_bit_cast(decltype(fb.v), wb);
  typename M::FragC c;
  M::fill(c, 0.f);
  M::mma(c, fa, fb);
  M::store_c(C, 16, c);
}

// Half-wave probe for the gfx11 P-conversion scheme (raw builtin, documented, non-swapped layout):
// A, B: 16 x 16 row-major. Lane l, h = l / 16 holds a[k] = A(l % 16, sigma_h(k)), b[k] = B(sigma_h(k), l % 16)
// where sigma_h(k) = k ^ 8 for the upper half-wave (h = 1) of an operand whose `perm_*_upper` is set, and
// k otherwise. `nan_mask` replaces operand lanes by NaN: 1 = A lanes 0..15 holding odd rows, 2 = A lanes
// 16..31 holding even rows, 4 = all B lanes 0..15, 8 = all B lanes 16..31, 16 = all A lanes 0..15,
// 32 = all A lanes 16..31. C(16 x 16) row-major from the documented C layout c[i] = C(2i + h, l % 16).
template <class T>
__global__ void gfx11_halfwave_kernel(const T* A, const T* B, float* C, int perm_a_upper, int perm_b_upper,
                                      int nan_mask) {
#if defined(__GFX11__)
  using v16 = mma::detail::vec<T, 16>;
  const int l = __lane_id(), r = l % 16, h = l / 16;
  const int xa = (h && perm_a_upper) ? 8 : 0, xb = (h && perm_b_upper) ? 8 : 0;
  v16 a, b;
  for (int k = 0; k < 16; ++k) {
    a[k] = A[r * 16 + (k ^ xa)];
    b[k] = B[(k ^ xb) * 16 + r];
  }
  const T nan = __builtin_bit_cast(T, static_cast<unsigned short>(std::is_same_v<T, __bf16> ? 0x7fc0 : 0x7e00));
  const bool nan_a = (h == 0 && ((nan_mask & 1) && (r & 1))) || (h == 1 && ((nan_mask & 2) && !(r & 1))) ||
                     (h == 0 && (nan_mask & 16)) || (h == 1 && (nan_mask & 32));
  const bool nan_b = (h == 0 && (nan_mask & 4)) || (h == 1 && (nan_mask & 8));
  for (int k = 0; k < 16; ++k) {
    if (nan_a) a[k] = nan;
    if (nan_b) b[k] = nan;
  }
  mma::detail::v8f c = {};
  if constexpr (std::is_same_v<T, __bf16>)
    c = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(mma::detail::builtin_operand(a),
                                                     mma::detail::builtin_operand(b), c);
  else
    c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
  for (int i = 0; i < 8; ++i) C[(2 * i + h) * 16 + r] = c[i];
#endif
}

template <class M, Major MA, Major MB, Lines LB>
void launch_frag_dump_o(bool lds, const void* a, int lda, const void* b, int ldb, unsigned* out, hipStream_t s) {
  using T = typename M::InT;
  const auto* pa = static_cast<const T*>(a);
  const auto* pb = static_cast<const T*>(b);
  if (lds) {
    frag_dump_kernel<M, MA, MB, Mem::Lds, LB><<<1, 32, 0, s>>>(pa, lda, pb, ldb, out);
  } else {
    frag_dump_kernel<M, MA, MB, Mem::Global, Lines::Logical><<<1, 32, 0, s>>>(pa, lda, pb, ldb, out);
  }
}
template <class M, Major MA, Major MB>
void launch_frag_dump_m(bool lds, bool staged, const void* a, int lda, const void* b, int ldb, unsigned* out,
                        hipStream_t s) {
  if (staged) launch_frag_dump_o<M, MA, MB, Lines::Staged>(lds, a, lda, b, ldb, out, s);
  else launch_frag_dump_o<M, MA, MB, Lines::Logical>(lds, a, lda, b, ldb, out, s);
}

// gfx11 layout dump: P (16 x 16 fp32, row-major) is put into a FragC with for_each (logical
// coordinates), then out_c[lane][i] = raw c.v[i] and out_a[lane][k] = raw accum_to_operand_a(c).v[k]
// (as InT), so the host can check col_of and the k order of P's A operand register by register.
template <class M>
__global__ void gfx11_layout_kernel(const float* P, float* out_c, typename M::InT* out_a) {
  typename M::FragC c;
  M::for_each(c, [&](int r, int col, float& x) { x = P[r * 16 + col]; });
  const typename M::FragA a = M::accum_to_operand_a(c, nullptr);
  const int l = __lane_id();
  for (int i = 0; i < 8; ++i) out_c[l * 8 + i] = c.v[i];
  for (int k = 0; k < 16; ++k) out_a[l * 16 + k] = a.v[k];
}

template <class M, Major MA, Major MB>
void launch_upper_half_m(const void* a, int lda, const void* b, int ldb, float* c, int mode, hipStream_t s) {
  using T = typename M::InT;
  upper_half_kernel<M, MA, MB><<<1, 32, 0, s>>>(static_cast<const T*>(a), lda, static_cast<const T*>(b), ldb, c, mode);
}

template <class F>
void by_major(bool a_col, bool b_col, F&& f) {
  constexpr Major R = Major::Row, C = Major::Col;
  if (a_col && b_col) f(std::integral_constant<Major, C>{}, std::integral_constant<Major, C>{});
  else if (a_col) f(std::integral_constant<Major, C>{}, std::integral_constant<Major, R>{});
  else if (b_col) f(std::integral_constant<Major, R>{}, std::integral_constant<Major, C>{});
  else f(std::integral_constant<Major, R>{}, std::integral_constant<Major, R>{});
}

template <class M, Major MV, Lines L, bool KeySwap = false>
void launch_p_to_a_m(const float* P, const void* V, float* Out, void* Ph, int k_valid, bool lds, hipStream_t s) {
  using T = typename M::InT;
  p_to_a_kernel<M, MV, L, KeySwap><<<1, 32, 0, s>>>(P, static_cast<const T*>(V), Out, static_cast<T*>(Ph), k_valid, lds);
}

template <class M, Major MA, Major MB, Mem MemB>
void launch_gemm_m(const GemmArgs& g, hipStream_t s) {
  if (g.bounded)
    gemm_kernel<M, MA, MB, true, MemB><<<1, 32, 0, s>>>(g);
  else
    gemm_kernel<M, MA, MB, false, MemB><<<1, 32, 0, s>>>(g);
}
// b_global: B is loaded with the Mem::Global hint (same result; gfx12 may use global_load_tr).
template <class M, Major MA, Major MB>
void launch_gemm_t(const GemmArgs& g, hipStream_t s) {
  if (g.b_global)
    launch_gemm_m<M, MA, MB, Mem::Global>(g, s);
  else
    launch_gemm_m<M, MA, MB, Mem::Any>(g, s);
}

template <class T, class F>
void with_backend_t(int backend, F&& f) {
  switch (backend) {
    case kSimt: f(mma::Simt<T>{}); break;
    case kWmmaGfx11: f(mma::WmmaGfx11<T>{}); break;
    case kWmmaGfx12: f(mma::WmmaGfx12<T>{}); break;
  }
}
// backend id + 16 * dtype (0 = fp16, 1 = bf16)
template <class F>
void with_backend(int id, F&& f) {
  if (id >> 4) with_backend_t<__bf16>(id & 15, f);
  else with_backend_t<_Float16>(id & 15, f);
}

}  // namespace

void launch_gemm(int backend, const GemmArgs& g, hipStream_t s) {
  with_backend(backend, [&](auto m) {
    using M = decltype(m);
    if (g.a_col && g.b_col) launch_gemm_t<M, Major::Col, Major::Col>(g, s);
    else if (g.a_col) launch_gemm_t<M, Major::Col, Major::Row>(g, s);
    else if (g.b_col) launch_gemm_t<M, Major::Row, Major::Col>(g, s);
    else launch_gemm_t<M, Major::Row, Major::Row>(g, s);
  });
}

void launch_coords(int backend, float* out, float* out2, hipStream_t s) {
  with_backend(backend, [&](auto m) { coords_kernel<decltype(m)><<<1, 32, 0, s>>>(out, out2); });
}

void launch_rowops(int backend, const float* S, const float* v, float* rmax, float* rsum, float* rmax1,
                   float* rmap, float* scaled, float* expd, hipStream_t s) {
  with_backend(backend, [&](auto m) {
    rowops_kernel<decltype(m)><<<1, 32, 0, s>>>(S, v, rmax, rsum, rmax1, rmap, scaled, expd);
  });
}

void launch_rowsum(int backend, const float* P, const float* alpha, float init, float* rsum, int* same,
                   hipStream_t s) {
  with_backend(backend, [&](auto m) { rowsum_kernel<decltype(m)><<<1, 32, 0, s>>>(P, alpha, init, rsum, same); });
}

void launch_rowany(int backend, const float* a, const float* b, int* out, hipStream_t s) {
  with_backend(backend, [&](auto m) { rowany_kernel<decltype(m)><<<1, 32, 0, s>>>(a, b, out); });
}

void launch_p_to_a(int backend, const float* P, const void* V, float* O, void* Ph, bool v_col, int k_valid,
                   bool lds, int staged, hipStream_t s) {
  with_backend(backend, [&](auto m) {
    using M = decltype(m);
    if (v_col) {
      if (staged == 2) launch_p_to_a_m<M, Major::Col, Lines::Staged, true>(P, V, O, Ph, k_valid, true, s);
      else if (staged == 3) launch_p_to_a_m<M, Major::Col, Lines::Logical, true>(P, V, O, Ph, k_valid, true, s);
      else if (staged) launch_p_to_a_m<M, Major::Col, Lines::Staged>(P, V, O, Ph, k_valid, true, s);
      else launch_p_to_a_m<M, Major::Col, Lines::Logical>(P, V, O, Ph, k_valid, lds, s);
    } else {
      if (staged == 2) launch_p_to_a_m<M, Major::Row, Lines::Staged, true>(P, V, O, Ph, k_valid, true, s);
      else if (staged == 3) launch_p_to_a_m<M, Major::Row, Lines::Logical, true>(P, V, O, Ph, k_valid, true, s);
      else if (staged) launch_p_to_a_m<M, Major::Row, Lines::Staged>(P, V, O, Ph, k_valid, true, s);
      else launch_p_to_a_m<M, Major::Row, Lines::Logical>(P, V, O, Ph, k_valid, lds, s);
    }
  });
}

void launch_gfx11_raw(float* out, hipStream_t s) { gfx11_raw_kernel<<<1, 32, 0, s>>>(out); }

// gfx11 only: the probes use WmmaGfx11's fragment members directly. `bf16` selects the input type.
template <class F>
void with_gfx11(bool bf16, F&& f) {
  if (bf16) f(mma::WmmaGfx11<__bf16>{});
  else f(mma::WmmaGfx11<_Float16>{});
}

void launch_frag_dump(bool bf16, bool a_col, bool b_col, bool lds, bool staged, const void* a, int lda,
                      const void* b, int ldb, unsigned* out, hipStream_t s) {
  with_gfx11(bf16, [&](auto m) {
    using M = decltype(m);
    by_major(a_col, b_col, [&](auto ma, auto mb) {
      launch_frag_dump_m<M, decltype(ma)::value, decltype(mb)::value>(lds, staged, a, lda, b, ldb, out, s);
    });
  });
}

void launch_gfx11_layout(bool bf16, const float* P, float* out_c, void* out_a, hipStream_t s) {
  with_gfx11(bf16, [&](auto m) {
    using M = decltype(m);
    gfx11_layout_kernel<M><<<1, 32, 0, s>>>(P, out_c, static_cast<typename M::InT*>(out_a));
  });
}

bool pconv_legacy() { return mma::WmmaGfx11<_Float16>::kLegacyPconv; }

void launch_upper_half(bool bf16, bool a_col, bool b_col, const void* a, int lda, const void* b, int ldb,
                       float* c, int mode, hipStream_t s) {
  with_gfx11(bf16, [&](auto m) {
    using M = decltype(m);
    by_major(a_col, b_col, [&](auto ma, auto mb) {
      launch_upper_half_m<M, decltype(ma)::value, decltype(mb)::value>(a, lda, b, ldb, c, mode, s);
    });
  });
}

void launch_gfx11_halfwave(bool bf16, const void* a, const void* b, float* c, int perm_a_upper, int perm_b_upper,
                           int nan_mask, hipStream_t s) {
  if (bf16)
    gfx11_halfwave_kernel<__bf16><<<1, 32, 0, s>>>(static_cast<const __bf16*>(a), static_cast<const __bf16*>(b), c,
                                                   perm_a_upper, perm_b_upper, nan_mask);
  else
    gfx11_halfwave_kernel<_Float16><<<1, 32, 0, s>>>(static_cast<const _Float16*>(a),
                                                     static_cast<const _Float16*>(b), c, perm_a_upper,
                                                     perm_b_upper, nan_mask);
}
