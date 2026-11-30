// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Torch-side argument checking for the forward bindings (main extension and test variants).
#pragma once
// Device handling is the bindings' job (only the .cpp sources go through torch's hipify, so this header names no
// torch GPU API, not even in comments): each binding holds a device guard for q's device for the whole call (o and lse
// are allocated on q's device, prepare_fwd checks that k and v are there too) and launches on that device's current
// stream, not on the stream of whatever device happens to be current.
#include <torch/extension.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstring>
#include <optional>
#include <string>

#include "fwd_api.hpp"

namespace rdna_attn {

#if RDNA_ATTN_LAZY_STATS
// Device buffer of 3 uint64 counters (FwdParams::lazy_stats) passed to every launch of this module, or nullptr.
// Set by the bindings' set_lazy_stats; debug counter builds only.
inline unsigned long long* g_lazy_stats = nullptr;
#endif

// Largest row (sequence) stride in elements of q, k, v and o (check_qkv): INT32_MAX / 16 = 2^27 - 1.
inline constexpr int64_t kMaxRowStride = INT32_MAX / 16;

inline void check_qkv(const at::Tensor& t, const char* name, at::ScalarType dt) {
  TORCH_CHECK(t.is_cuda() && t.dim() == 4, name, " must be a 4-D (B, S, H, D) GPU tensor");
  TORCH_CHECK(t.scalar_type() == dt, name, " must have the dtype of q");
  TORCH_CHECK(t.stride(3) == 1, name, ": last dim must be contiguous");
  // The K/V copies and the Q / O fragment accesses are 16-byte vectors: every row of every head of every batch
  // must start 16-byte aligned, so all three outer strides (not only the sequence stride) are multiples of
  // 8 elements (a stride of 0, e.g. an expanded batch, is fine).
  TORCH_CHECK(t.stride(1) % 8 == 0 && reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, name,
              ": sequence stride must be a multiple of 8 elements and data 16-byte aligned");
  TORCH_CHECK(t.stride(0) % 8 == 0 && t.stride(2) % 8 == 0, name,
              ": batch and head strides must be multiples of 8 elements (16-byte aligned rows), got ", t.stride(0),
              " and ", t.stride(2));
  // The kernel holds the sequence (row) stride as int. The fragment loads and stores address row r < 16 of a 16-row
  // tile as int64_t(r) * stride (tile_ptr in types.hpp, load_line / store_c in mma/detail/row_per_lane_pair.hpp,
  // load_b_global_tr in mma/wmma_gfx12.hpp); tile, block, head and batch offsets are 64-bit too. The limit
  // stride < 2^31 / 16 also keeps 15 * stride < 2^31, so 32-bit row arithmetic of 16 rows cannot overflow either.
  TORCH_CHECK(t.stride(1) <= kMaxRowStride, name, ": sequence stride must be < 2^27 elements, got ", t.stride(1));
}

// The stager names of the main table for error messages: 'direct', 'prefetch', ... (kStagerNames).
inline std::string stager_names() {
  std::string s;
  for (int i = 0; i < kNumStagerIds; ++i) s += std::string(i ? ", '" : "'") + kStagerNames[i] + "'";
  return s;
}

// "simt" -> 0, "wmma" -> 1 (the WMMA policy of the build target; error if the build has none).
inline int mma_id(const std::string& backend) {
  if (backend == "simt") return 0;
  TORCH_CHECK(backend == "wmma", "backend must be 'wmma' or 'simt'");
  TORCH_CHECK(built_with_wmma(), "backend 'wmma' is not in this build's kernel table (built for target family ",
              built_target_family(), "; WMMA tables exist for gfx11 and gfx12 builds). Use backend='simt' or ",
              "rebuild with RDNA_ATTN_ARCH set to a gfx11/gfx12 target.");
  return 1;
}

inline DType dtype_of(const at::Tensor& q) {
  return q.scalar_type() == at::kBFloat16 ? DType::BF16 : DType::F16;
}

// Validates q/k/v, allocates o (B, Sq, Hq, D) and lse (B, Hq, Sq) fp32 and fills the shape/stride
// part of FwdArgs (the caller sets the compile-time knobs).
inline FwdArgs prepare_fwd(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, bool causal,
                           std::optional<double> softmax_scale, at::Tensor& o, at::Tensor& lse) {
  const auto dt = q.scalar_type();
  TORCH_CHECK(dt == at::kHalf || dt == at::kBFloat16, "q must be fp16 or bf16");
  check_qkv(q, "q", dt);
  check_qkv(k, "k", dt);
  check_qkv(v, "v", dt);
  TORCH_CHECK(k.device() == q.device() && v.device() == q.device(), "q, k and v must be on the same device (q: ",
              q.device(), ", k: ", k.device(), ", v: ", v.device(), ")");
  const int64_t B = q.size(0), Sq = q.size(1), Hq = q.size(2), D = q.size(3);
  const int64_t Sk = k.size(1), Hk = k.size(2);
  TORCH_CHECK(k.size(0) == B && v.size(0) == B && v.size(1) == Sk && v.size(2) == Hk, "k/v shape mismatch");
  TORCH_CHECK(k.size(3) == D && v.size(3) == D, "head dim mismatch");
  TORCH_CHECK(Hk > 0 && Hq % Hk == 0, "Hq must be a multiple of Hk");
  // 32-bit assumptions of the kernel (FwdArgs / FwdParams hold the sizes as int; decode_workgroup in fwd_kernel.hpp
  // computes Sk * D and the linear workgroup index x + nq * (y + Hq * z) in int; launch_fwd rounds Sq up to a multiple
  // of Br). nq is bounded with the smallest Br of every table (64), so the check holds for every block_m.
  constexpr int64_t kMinBr = 64, kIntMax = INT32_MAX;
  TORCH_CHECK(B <= kIntMax && Hq <= kIntMax && Sq <= kIntMax - 128 && Sk <= kIntMax, "sizes too large: B, H, S must ",
              "fit in 32 bits (B=", B, " Sq=", Sq, " Sk=", Sk, " Hq=", Hq, ")");
  TORCH_CHECK(Sk * D <= kIntMax, "seqlen_k * head_dim must be < 2^31, got ", Sk, " * ", D);
  const int64_t nq = (Sq + kMinBr - 1) / kMinBr;  // divisions, not a product: B, Hq and nq can each be ~2^31 (stride 0)
  TORCH_CHECK(B == 0 || Hq == 0 || nq <= kIntMax / Hq / B, "too many workgroups: ceil(Sq / 64) * Hq * B must be ",
              "< 2^31 (B=", B, " Sq=", Sq, " Hq=", Hq, ")");
  const double scale = softmax_scale.value_or(1.0 / std::sqrt(double(D)));
  // The online softmax assumes a positive scale (masked -inf logits must stay -inf after scaling and
  // the running max must be the max of the scaled logits), so scale <= 0 is rejected; so is a non-finite scale
  // (inf would turn every unmasked logit into +-inf or NaN, NaN is not > 0 either).
  TORCH_CHECK(std::isfinite(scale) && scale > 0, "softmax_scale must be positive and finite, got ", scale);
  // The kernel gets the scale as float softmax_scale * log2(e): a double scale outside the float range would become
  // 0 or +inf there.
  const float scale_log2 = float(scale * M_LOG2E);
  TORCH_CHECK(std::isfinite(scale_log2) && scale_log2 > 0.f, "softmax_scale * log2(e) must be a positive finite ",
              "float, got softmax_scale = ", scale);
  // o is allocated contiguous below, so its row stride is Hq * D (a stride-0 expanded q can have a large Hq). Checked
  // before the allocation, with the limit of check_qkv.
  TORCH_CHECK(Hq * D <= kMaxRowStride, "Hq * head_dim (the sequence stride of o) must be < 2^27, got ", Hq, " * ", D);

  o = at::empty({B, Sq, Hq, D}, q.options());
  lse = at::empty({B, Hq, Sq}, q.options().dtype(at::kFloat));
  FwdArgs a{};
  a.q = q.data_ptr(), a.k = k.data_ptr(), a.v = v.data_ptr(), a.o = o.data_ptr(), a.lse = lse.data_ptr<float>();
  a.q_batch = q.stride(0), a.q_head = q.stride(2), a.q_row = int(q.stride(1));
  a.k_batch = k.stride(0), a.k_head = k.stride(2), a.k_row = int(k.stride(1));
  a.v_batch = v.stride(0), a.v_head = v.stride(2), a.v_row = int(v.stride(1));
  a.o_batch = o.stride(0), a.o_head = o.stride(2), a.o_row = int(o.stride(1));
  a.batch = int(B), a.seqlen_q = int(Sq), a.seqlen_k = int(Sk), a.h_q = int(Hq), a.h_k = int(Hk), a.d = int(D);
  a.scale_log2 = scale_log2;
  a.causal = causal;
  a.wg_order = kWgOrderAuto;
#if RDNA_ATTN_LAZY_STATS
  a.lazy_stats = g_lazy_stats;
#endif
  return a;
}

}  // namespace rdna_attn
