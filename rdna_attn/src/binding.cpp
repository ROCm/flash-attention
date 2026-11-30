// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include "fwd_torch.hpp"

namespace {

// wg_order: -1 auto, 0 = legacy workgroup order, G > 0 = head groups of G query heads.
// Low-level entry: every knob explicit (rdna_attn.fwd() resolves defaults via heuristics.py).
// q: (B, Sq, Hq, D), k/v: (B, Sk, Hk, D), fp16 or bf16. Returns o (B, Sq, Hq, D) and lse (B, Hq, Sq)
// fp32 (natural log; +inf for rows without any unmasked key).
std::vector<at::Tensor> fwd(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, bool causal,
                            std::optional<double> softmax_scale, const std::string& backend,
                            const std::string& stager, int64_t stages, int64_t block_m, int64_t block_n,
                            int64_t wg_order) {
  const int mma = rdna_attn::mma_id(backend);
  TORCH_CHECK(wg_order >= -1, "wg_order must be -1 (auto), 0 (legacy order) or a head-group size, got ", wg_order);
  TORCH_CHECK(wg_order <= INT32_MAX, "wg_order too large");
  int stager_id = -1;
  for (int i = 0; i < rdna_attn::kNumStagerIds; ++i)
    if (stager == rdna_attn::kStagerNames[i]) stager_id = i;
  TORCH_CHECK(stager_id >= 0, "stager must be one of ", rdna_attn::stager_names(), ", got '", stager, "'");
  TORCH_CHECK(q.is_cuda(), "q must be a 4-D (B, S, H, D) GPU tensor");
  const c10::cuda::CUDAGuard device_guard(q.device());
  at::Tensor o, lse;
  rdna_attn::FwdArgs a = rdna_attn::prepare_fwd(q, k, v, causal, softmax_scale, o, lse);
  a.stager = stager_id, a.stages = int(stages), a.block_m = int(block_m), a.block_n = int(block_n);
  a.wg_order = int(wg_order);
  const hipStream_t stream = c10::cuda::getCurrentCUDAStream(q.get_device()).stream();
  const bool ok = rdna_attn::fwd_dispatch(rdna_attn::dtype_of(q), mma, a, stream);
  TORCH_CHECK(ok, "no kernel instantiated for D=", a.d, " block_m=", block_m, " block_n=", block_n,
              " stages=", stages, " causal=", causal, " stager=", stager, " (see rdna_attn.configs())");
  return {o, lse};
}

// Resources of one instantiated kernel (hipFuncGetAttributes, no launch): (vgprs, scratch bytes per lane, max threads),
// with -1 for values the runtime did not report, or None if the config is not instantiated for this dtype and backend.
py::object kernel_resources(const std::string& dtype, const std::string& backend, int64_t d, int64_t block_m,
                            int64_t block_n, int64_t stages, bool causal, const std::string& stager) {
  TORCH_CHECK(dtype == "fp16" || dtype == "bf16", "dtype must be 'fp16' or 'bf16'");
  int stager_id = -1;
  for (int i = 0; i < rdna_attn::kNumStagerIds; ++i)
    if (stager == rdna_attn::kStagerNames[i]) stager_id = i;
  TORCH_CHECK(stager_id >= 0, "unknown stager ", stager);
  rdna_attn::FwdArgs a{};
  a.batch = a.seqlen_q = a.seqlen_k = a.h_q = a.h_k = 1;  // non-empty, so fwd_dispatch does not return early
  a.d = int(d), a.causal = causal, a.stager = stager_id, a.stages = int(stages);
  a.block_m = int(block_m), a.block_n = int(block_n);
  rdna_attn::KernelResources r;
  a.query = &r;
  const auto dt = dtype == "bf16" ? rdna_attn::DType::BF16 : rdna_attn::DType::F16;
  if (!rdna_attn::fwd_dispatch(dt, rdna_attn::mma_id(backend), a, nullptr)) return py::none();
  return py::make_tuple(r.vgprs, r.scratch_bytes, r.max_threads);
}

// Instantiated configs as tuples (d, block_m, block_n, stages, causal, stager).
std::vector<py::tuple> configs() {
  std::vector<py::tuple> out;
  for (const auto& c : rdna_attn::fwd_configs())
    out.push_back(py::make_tuple(c.d, c.block_m, c.block_n, c.stages, c.causal, rdna_attn::kStagerNames[c.stager]));
  return out;
}

// Compile-time lazy rescale settings of this build: (lazy, threshold, stats) (softmax.hpp, types.hpp).
py::tuple lazy_config() {
  return py::make_tuple(bool(RDNA_ATTN_LAZY_RESCALE), int(RDNA_ATTN_LAZY_THRESHOLD), bool(RDNA_ATTN_LAZY_STATS));
}

#if RDNA_ATTN_LAZY_STATS
// Debug counter builds: every later fwd launch adds [blocks visited, blocks rescaled, waves] into `stats`
// (int64 GPU tensor with >= 3 elements, kept alive by the caller), or nothing after set_lazy_stats(None).
void set_lazy_stats(std::optional<at::Tensor> stats) {
  if (!stats) {
    rdna_attn::g_lazy_stats = nullptr;
    return;
  }
  TORCH_CHECK(stats->is_cuda() && stats->scalar_type() == at::kLong && stats->is_contiguous() && stats->numel() >= 3,
              "stats must be a contiguous int64 GPU tensor with at least 3 elements");
  rdna_attn::g_lazy_stats = reinterpret_cast<unsigned long long*>(stats->data_ptr<int64_t>());
}
#endif

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fwd", &fwd, "FlashAttention-2 forward (all knobs explicit)");
  m.def("kernel_resources", &kernel_resources,
        "(vgprs, scratch bytes, max threads) of one instantiated kernel, without launching it (or None)");
  m.def("configs", &configs, "instantiated (d, block_m, block_n, stages, causal, stager) tuples");
  m.def("target_family", &rdna_attn::built_target_family);
  m.def("has_wmma", &rdna_attn::built_with_wmma);
  m.def("lazy_config", &lazy_config, "(lazy rescale, threshold, debug counters) of this build");
  m.def("rowsum_rounded", [] { return int(RDNA_ATTN_ROWSUM_ROUNDED); }, "l sums the rounded P (this build: 0/1/2)");
  m.def("bf16_cvt", [] { return int(RDNA_ATTN_BF16_CVT); }, "bf16 P conversion: 0 compiler RNE, 1 RNE without NaN path");
  m.def("kv_fastpath", [] { return int(RDNA_ATTN_KV_FASTPATH); }, "K/V copy fast path variant, WMMA backend (0-4)");
  m.def("kv_fastpath_simt", [] { return int(RDNA_ATTN_KV_FASTPATH_SIMT); }, "K/V copy fast path variant, SIMT (0-4)");
  m.def("causal_wave_skip", [] { return int(RDNA_ATTN_CAUSAL_WAVE_SKIP); }, "causal wave-level skip, WMMA backend (0/1)");
  m.def("causal_wave_skip_simt", [] { return int(RDNA_ATTN_CAUSAL_WAVE_SKIP_SIMT); }, "causal wave-level skip, SIMT (0/1)");
#if RDNA_ATTN_LAZY_STATS
  m.def("set_lazy_stats", &set_lazy_stats, "debug counter buffer for later fwd launches (or None)");
#endif
}
