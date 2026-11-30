// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <hip/hip_runtime.h>

bool launch_stage_test(bool bf16, int Br, int Bc, int D, int stages, bool reg, bool pi_lines, const void* k,
                       const void* v, int64_t ks, int64_t vs, int sk, void* ok, void* ov, hipStream_t st);

// k, v: 2D fp16/bf16 [seqlen_k, D] views (row stride arbitrary, last dim contiguous).
// Returns (K_lds, V_lds) as [nblk*Bc, D]: the LDS tiles of all blocks concatenated (storage row order;
// pi_lines: K staged in the gfx11 row order mma::PiLines).
static std::vector<at::Tensor> stage_copy(const at::Tensor& k, const at::Tensor& v, int64_t Br, int64_t Bc,
                                          int64_t stages, bool reg_prefetch, bool pi_lines) {
  TORCH_CHECK(k.is_cuda() && v.is_cuda() && k.dim() == 2 && v.dim() == 2, "k, v must be 2D GPU tensors");
  TORCH_CHECK(k.scalar_type() == v.scalar_type() &&
                  (k.scalar_type() == at::kHalf || k.scalar_type() == at::kBFloat16),
              "fp16 or bf16 only");
  TORCH_CHECK(k.stride(1) == 1 && v.stride(1) == 1, "last dim must be contiguous");
  TORCH_CHECK(v.device() == k.device(), "k and v must be on the same device");
  const c10::cuda::CUDAGuard device_guard(k.device());
  const int64_t sk = k.size(0), D = k.size(1);
  const int64_t nblk = (sk + Bc - 1) / Bc;
  auto ok = at::empty({nblk * Bc, D}, k.options());
  auto ov = at::empty({nblk * Bc, D}, k.options());
  bool launched = launch_stage_test(k.scalar_type() == at::kBFloat16, Br, Bc, D, stages, reg_prefetch, pi_lines, k.data_ptr(), v.data_ptr(), k.stride(0),
                                    v.stride(0), (int)sk, ok.data_ptr(), ov.data_ptr(),
                                    c10::cuda::getCurrentCUDAStream(k.get_device()).stream());
  TORCH_CHECK(launched, "unsupported (Br, Bc, D, stages) combination");
  return {ok, ov};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("stage_copy", &stage_copy); }
