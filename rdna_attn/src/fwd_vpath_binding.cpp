// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Binding of the V-path study table (fwd_vpath.hpp): fwd_vpath(q, k, v, causal, scale, backend,
// stager, stages, block_m). Loaded by tests/test_vpath.py and bench/bench_vpath.py via
// rdna_attn.load_ext("fwd_vpath", VPATH_SOURCES).
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <array>

#include "fwd_torch.hpp"
#include "fwd_vpath_api.hpp"

namespace {

constexpr std::array<const char*, 6> kStagers = {"direct", "direct_pf", "transpose", "transpose_pf",
                                                 "global_tr", "global_tr_pf"};

std::vector<at::Tensor> fwd_vpath(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, bool causal,
                                  std::optional<double> softmax_scale, const std::string& backend,
                                  const std::string& stager, int64_t stages, int64_t block_m) {
  TORCH_CHECK(backend == "simt" || backend == "wmma", "backend must be 'wmma' or 'simt'");
  const int mma = backend == "wmma" ? 1 : 0;
  TORCH_CHECK(mma == 0 || rdna_attn::vpath_has_wmma(), "this build has no WMMA backend");
  int kind = -1;
  for (int i = 0; i < int(kStagers.size()); ++i)
    if (stager == kStagers[i]) kind = i;
  TORCH_CHECK(kind >= 0, "unknown stager ", stager);
  TORCH_CHECK(q.is_cuda(), "q must be a 4-D (B, S, H, D) GPU tensor");
  const c10::cuda::CUDAGuard device_guard(q.device());
  at::Tensor o, lse;
  rdna_attn::FwdArgs a = rdna_attn::prepare_fwd(q, k, v, causal, softmax_scale, o, lse);
  const rdna_attn::VPathArgs va{kind, a.d, int(block_m), int(stages), causal};
  const hipStream_t stream = c10::cuda::getCurrentCUDAStream(q.get_device()).stream();
  TORCH_CHECK(rdna_attn::vpath_fwd(rdna_attn::dtype_of(q), mma, va, a, stream),
              "not instantiated: D=", a.d, " block_m=", block_m, " stages=", stages, " stager=", stager,
              " backend=", backend, " (simt: block_m=64, stages=1 only; LDS > 64 KB dropped)");
  return {o, lse};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fwd_vpath", &fwd_vpath, py::arg("q"), py::arg("k"), py::arg("v"), py::arg("causal") = false,
        py::arg("softmax_scale") = py::none(), py::arg("backend") = "wmma", py::arg("stager") = "transpose",
        py::arg("stages") = 1, py::arg("block_m") = 64);
}
