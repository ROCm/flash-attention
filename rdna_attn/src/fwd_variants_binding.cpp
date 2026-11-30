// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Test-only binding: the forward kernel with the interface-exercising stagers.
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include "fwd_torch.hpp"
#include "fwd_variants.hpp"

namespace {

std::vector<at::Tensor> fwd_variant(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, bool causal,
                                    std::optional<double> softmax_scale, const std::string& backend,
                                    const std::string& variant) {
  const int mma = rdna_attn::mma_id(backend);
  TORCH_CHECK(variant == "col_v" || variant == "frag_v", "variant must be 'col_v' or 'frag_v'");
  TORCH_CHECK(q.is_cuda(), "q must be a 4-D (B, S, H, D) GPU tensor");
  const c10::cuda::CUDAGuard device_guard(q.device());
  at::Tensor o, lse;
  rdna_attn::FwdArgs a = rdna_attn::prepare_fwd(q, k, v, causal, softmax_scale, o, lse);
  a.stages = 1, a.block_m = 64, a.block_n = 64;
  const hipStream_t stream = c10::cuda::getCurrentCUDAStream(q.get_device()).stream();
  TORCH_CHECK(rdna_attn::fwd_variant_dispatch(rdna_attn::dtype_of(q), mma, variant == "col_v" ? 0 : 1, a, stream),
              "D must be 64 or 128");
  return {o, lse};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fwd_variant", &fwd_variant, py::arg("q"), py::arg("k"), py::arg("v"), py::arg("causal") = false,
        py::arg("softmax_scale") = py::none(), py::arg("backend") = "wmma", py::arg("variant") = "col_v");
}
