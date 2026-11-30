// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <hip/hip_runtime.h>

bool launch_vpath_stage_test(bool bf16, int kind, int Br, int Bc, int D, int S, const void* k, const void* v,
                             int64_t ks, int64_t vs, int sk, void* ok, void* ov, void* raw, const void* eye, int* ld_v,
                             hipStream_t st);

// kind: 0 transpose, 1 transpose_pf, 2 global_tr, 3 global_tr_pf. k, v: 2D [seqlen_k, D] views (last dim
// contiguous). Returns (K_blocks, V_blocks, V_raw): the logical blocks [nblk*Bc, D] and, for the transpose
// kinds, the raw V LDS tiles [nblk, D, Bc + 8] in storage row order (else an empty tensor).
static std::vector<at::Tensor> vpath_stage(const at::Tensor& k, const at::Tensor& v, int64_t kind, int64_t Br,
                                           int64_t Bc, int64_t stages) {
  TORCH_CHECK(k.is_cuda() && v.is_cuda() && k.dim() == 2 && v.dim() == 2, "k, v must be 2D GPU tensors");
  TORCH_CHECK(k.scalar_type() == v.scalar_type() &&
                  (k.scalar_type() == at::kHalf || k.scalar_type() == at::kBFloat16),
              "fp16 or bf16 only");
  TORCH_CHECK(k.stride(1) == 1 && v.stride(1) == 1, "last dim must be contiguous");
  TORCH_CHECK(v.device() == k.device(), "k and v must be on the same device");
  const c10::cuda::CUDAGuard device_guard(k.device());
  const int64_t sk = k.size(0), D = k.size(1), nblk = (sk + Bc - 1) / Bc;
  auto ok = at::empty({nblk * Bc, D}, k.options());
  auto ov = at::empty({nblk * Bc, D}, k.options());
  auto raw = at::empty({nblk, D, Bc + 8}, k.options());
  auto eye = at::eye(16, k.options());
  int ld_v = -1;
  const bool launched = launch_vpath_stage_test(
      k.scalar_type() == at::kBFloat16, int(kind), int(Br), int(Bc), int(D), int(stages), k.data_ptr(), v.data_ptr(),
      k.stride(0), v.stride(0), int(sk), ok.data_ptr(), ov.data_ptr(), kind <= 1 ? raw.data_ptr() : nullptr,
      eye.data_ptr(), &ld_v, c10::cuda::getCurrentCUDAStream(k.get_device()).stream());
  TORCH_CHECK(launched, "unsupported (kind, Br, Bc, D, stages)");
  TORCH_CHECK(kind > 1 || ld_v == Bc + 8, "unexpected V LDS stride ", ld_v);
  return {ok, ov, kind <= 1 ? raw : at::Tensor()};
}

int vpath_staged_row(int n);
int vpath_pv_key_xor(int n);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("vpath_stage", &vpath_stage);
  m.def("staged_rows", [] {  // storage row of logical line n = 0..15 in the stagers' line order
    std::vector<int64_t> r;
    for (int n = 0; n < 16; ++n) r.push_back(vpath_staged_row(n));
    return r;
  });
  m.def("pv_key_xor", [] {  // P-order key xor of logical V line n = 0..15 (TransposeLds stores V that way)
    std::vector<int64_t> r;
    for (int n = 0; n < 16; ++n) r.push_back(vpath_pv_key_xor(n));
    return r;
  });
}
