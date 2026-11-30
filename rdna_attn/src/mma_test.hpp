// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once
#include <hip/hip_runtime.h>

// `backend` arguments below: backend id | (dtype << 4), dtype 0 = fp16, 1 = bf16.
enum MmaBackendId { kSimt = 0, kWmmaGfx11 = 1, kWmmaGfx12 = 2 };

struct GemmArgs {
  const void* a;  // fp16/bf16, logical A(16 x K): a_col ? a[k * lda + m] : a[m * lda + k]
  const void* b;  // fp16/bf16, logical B(K x N): b_col ? b[n * ldb + k] : b[k * ldb + n]
  float* c;       // fp32, C(16 x N) row-major
  int lda, ldb, ldc, K, N;
  bool a_col, b_col, bounded, b_global;
  int m_valid, k_valid, n_valid;  // used when bounded
};

void launch_gemm(int backend, const GemmArgs& g, hipStream_t s);
void launch_coords(int backend, float* out, float* out2, hipStream_t s);
void launch_rowops(int backend, const float* S, const float* v, float* rmax, float* rsum, float* rmax1,
                   float* rmap, float* scaled, float* expd, hipStream_t s);
// out[0] = row_any(a[r] > b[r]), out[1] = the same written as a > b + 0, out[2] = 1 iff the vote was wave-uniform.
void launch_rowany(int backend, const float* a, const float* b, int* out, hipStream_t s);
// accum_to_operand_a_rowsum on P (16 x 32 fp32): rsum[0:16] = (fill(init) + rounded sum of cols 0-15) * alpha +
// rounded sum of cols 16-31 (KeySwap false), rsum[16:32] = rounded row sums (KeySwap true), rsum[32:48] = total of
// fill(init); same[0] = 1 iff the A fragments equal accum_to_operand_a's.
void launch_rowsum(int backend, const float* P, const float* alpha, float init, float* rsum, int* same, hipStream_t s);
// v_col: V stored [n][k]; k_valid < 32: bounded V loads; lds: V copied to LDS first; staged: the LDS copy
// stores V's lines in the backend's LineOrder and the loads use Lines::Staged (implies lds); staged 2: also V in
// P order (key swap) with accum_to_operand_a<true>; 3: P order with Lines::Logical.
void launch_p_to_a(int backend, const float* P, const void* V, float* O, void* Ph, bool v_col, int k_valid,
                   bool lds, int staged, hipStream_t s);
void launch_gfx11_raw(float* out, hipStream_t s);
// gfx11 replication probes (WmmaGfx11 only): raw A/B fragment words per lane, and a GEMM with the upper
// half-wave of both operands altered (mode 0 none, 1 zeroed, 2 lane-swapped).
// staged (with lds): B copied to LDS in the backend's LineOrder and loaded with Lines::Staged.
void launch_frag_dump(bool bf16, bool a_col, bool b_col, bool lds, bool staged, const void* a, int lda,
                      const void* b, int ldb, unsigned* out, hipStream_t s);
// gfx11 raw layout of a FragC built from P (16 x 16) and of accum_to_operand_a's FragA (out_a: InT).
void launch_gfx11_layout(bool bf16, const float* P, float* out_c, void* out_a, hipStream_t s);
// Whether the build uses the legacy gfx11 P conversion (-DRDNA_ATTN_LEGACY_PCONV=1).
bool pconv_legacy();
void launch_upper_half(bool bf16, bool a_col, bool b_col, const void* a, int lda, const void* b, int ldb,
                       float* c, int mode, hipStream_t s);
// gfx11 half-wave probe (raw builtin, documented layout): upper half-wave k-permuted by k ^ 8 per operand,
// NaN-poisoned lane groups per nan_mask (see mma_test.hip). A, B: 16 x 16 row-major; C: 16 x 16 fp32.
void launch_gfx11_halfwave(bool bf16, const void* a, const void* b, float* c, int perm_a_upper, int perm_b_upper,
                           int nan_mask, hipStream_t s);
