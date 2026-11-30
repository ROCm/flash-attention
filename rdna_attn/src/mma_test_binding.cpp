// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Torch bindings for the MMA debug kernels (tests/test_mma.py).
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

#include "mma_test.hpp"

namespace {

// The debug kernels run on the current device (outputs are allocated there): inputs must live on it too.
hipStream_t stream() { return c10::cuda::getCurrentCUDAStream().stream(); }
void check_device(const at::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.get_device() == c10::cuda::current_device(), name,
              ": expected a GPU tensor on the current device (", int(c10::cuda::current_device()), "), got ",
              t.device());
}

int with_dtype(int64_t backend, const at::Tensor& t) {
  TORCH_CHECK(t.scalar_type() == at::kHalf || t.scalar_type() == at::kBFloat16, "fp16/bf16 expected");
  return int(backend) | (t.scalar_type() == at::kBFloat16 ? 16 : 0);
}

void check(const at::Tensor& t, at::ScalarType st, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == st && t.dim() == 2 && t.stride(1) == 1, name,
              ": expected a 2-D GPU tensor with unit inner stride and dtype ", st);
  check_device(t, name);
}

// a: fp16 (16, K) if !a_col else (K, 16); b: fp16 (K, N) if !b_col else (N, K); c: fp32 (16, N).
// Leading dims are taken from stride(0), so padded views work. Bounded: m/k/n_valid >= 0.
void gemm(int64_t backend, const at::Tensor& a, bool a_col, const at::Tensor& b, bool b_col, at::Tensor& c,
          int64_t m_valid, int64_t k_valid, int64_t n_valid, bool bounded, bool b_global) {
  check(a, a.scalar_type(), "a");
  check(b, a.scalar_type(), "b");
  backend = with_dtype(backend, a);
  check(c, at::kFloat, "c");
  const int K = int(a_col ? a.size(0) : a.size(1));
  const int N = int(c.size(1));
  TORCH_CHECK(K % 16 == 0 && N % 16 == 0 && c.size(0) == 16, "bad shapes");
  GemmArgs g{a.data_ptr(), b.data_ptr(), c.data_ptr<float>(), int(a.stride(0)), int(b.stride(0)),
             int(c.stride(0)), K, N, a_col, b_col, bounded, b_global, int(m_valid), int(k_valid), int(n_valid)};
  launch_gemm(int(backend), g, stream());
}

std::vector<at::Tensor> coords(int64_t backend) {
  auto opt = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA);
  auto out = at::full({16, 32}, -1.f, opt), out2 = at::full({16, 16}, -1.f, opt);
  launch_coords(int(backend), out.data_ptr<float>(), out2.data_ptr<float>(), stream());
  return {out, out2};
}

// Returns rmax, rsum, rmax_frag0, rmap, scaled, expd.
std::vector<at::Tensor> rowops(int64_t backend, const at::Tensor& S, const at::Tensor& v) {
  check(S, at::kFloat, "S");
  TORCH_CHECK(S.size(0) == 16 && S.size(1) == 32 && S.is_contiguous() && v.numel() == 16 && v.is_contiguous());
  check_device(v, "v");
  auto opt = S.options();
  auto rmax = at::empty({16}, opt), rsum = at::empty({16}, opt), rmax1 = at::empty({16}, opt),
       rmap = at::empty({16}, opt), scaled = at::empty({16, 32}, opt), expd = at::empty({16, 32}, opt);
  launch_rowops(int(backend), S.data_ptr<float>(), v.data_ptr<float>(), rmax.data_ptr<float>(),
                rsum.data_ptr<float>(), rmax1.data_ptr<float>(), rmap.data_ptr<float>(),
                scaled.data_ptr<float>(), expd.data_ptr<float>(), stream());
  return {rmax, rsum, rmax1, rmap, scaled, expd};
}

// a, b: fp32 (16,). Returns int32 [row_any(a > b), row_any(a > b + 0), vote uniform].
at::Tensor rowany(int64_t backend, const at::Tensor& a, const at::Tensor& b) {
  for (const at::Tensor* t : {&a, &b})
    TORCH_CHECK(t->is_cuda() && t->scalar_type() == at::kFloat && t->numel() == 16 && t->is_contiguous(),
                "rowany: a and b must be contiguous fp32 GPU tensors with 16 elements");
  check_device(a, "a");
  check_device(b, "b");
  auto out = at::zeros({3}, a.options().dtype(at::kInt));
  launch_rowany(int(backend), a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<int>(), stream());
  return out;
}

// P: fp32 (16, 32), alpha: fp32 (16,); backend | dtype bits as elsewhere. Returns (rsum (48,), same (1,) int32).
std::vector<at::Tensor> rowsum(int64_t backend, const at::Tensor& P, const at::Tensor& alpha, double init) {
  check(P, at::kFloat, "P");
  TORCH_CHECK(P.is_contiguous() && P.size(0) == 16 && P.size(1) == 32 && alpha.is_cuda() &&
              alpha.scalar_type() == at::kFloat && alpha.numel() == 16 && alpha.is_contiguous());
  check_device(alpha, "alpha");
  auto rsum = at::empty({48}, P.options());
  auto same = at::zeros({1}, P.options().dtype(at::kInt));
  launch_rowsum(int(backend), P.data_ptr<float>(), alpha.data_ptr<float>(), float(init), rsum.data_ptr<float>(),
                same.data_ptr<int>(), stream());
  return {rsum, same};
}

// P: fp32 (16, 32), V: fp16 (32, 32) storage (logical V, or Vᵀ if v_col). Returns O = fp16(P) @ V (fp32)
// and fp16(P) via store_c. See launch_p_to_a for v_col / k_valid / lds / staged.
std::vector<at::Tensor> p_to_a(int64_t backend, const at::Tensor& P, const at::Tensor& V, bool v_col, int64_t k_valid,
                               bool lds, int64_t staged) {
  check(P, at::kFloat, "P");
  check(V, V.scalar_type(), "V");
  backend = with_dtype(backend, V);
  TORCH_CHECK(P.is_contiguous() && V.is_contiguous() && P.size(0) == 16 && P.size(1) == 32 &&
              V.size(0) == 32 && V.size(1) == 32);
  auto O = at::empty({16, 32}, P.options());
  auto Ph = at::empty({16, 32}, V.options());
  launch_p_to_a(int(backend), P.data_ptr<float>(), V.data_ptr(), O.data_ptr<float>(), Ph.data_ptr(), v_col,
                int(k_valid), lds, int(staged), stream());
  return {O, Ph};
}

at::Tensor gfx11_raw() {
  auto out = at::empty({32, 8}, at::TensorOptions().dtype(at::kFloat).device(at::kCUDA));
  launch_gfx11_raw(out.data_ptr<float>(), stream());
  return out;
}

// A, B: fp16/bf16 16 x 16 storage tiles (a_col / b_col as in gemm). Returns int32 (32, 16): per lane the
// 8 FragA words followed by the 8 FragB words of WmmaGfx11.
at::Tensor gfx11_frag_dump(const at::Tensor& a, bool a_col, const at::Tensor& b, bool b_col, bool lds, bool staged) {
  check(a, a.scalar_type(), "a");
  check(b, a.scalar_type(), "b");
  TORCH_CHECK(a.size(0) == 16 && a.size(1) == 16 && b.size(0) == 16 && b.size(1) == 16, "16x16 tiles expected");
  const bool bf16 = a.scalar_type() == at::kBFloat16;
  auto out = at::empty({32, 16}, at::TensorOptions().dtype(at::kInt).device(at::kCUDA));
  launch_frag_dump(bf16, a_col, b_col, lds, staged, a.data_ptr(), int(a.stride(0)), b.data_ptr(), int(b.stride(0)),
                   reinterpret_cast<unsigned*>(out.data_ptr<int>()), stream());
  return out;
}

// P: fp32 (16, 16) contiguous. Returns raw FragC words (32, 8) fp32 and accum_to_operand_a(FragC) (32, 16) in
// `dtype` (fp16/bf16) of WmmaGfx11.
std::vector<at::Tensor> gfx11_layout(const at::Tensor& P, bool bf16) {
  check(P, at::kFloat, "P");
  TORCH_CHECK(P.is_contiguous() && P.size(0) == 16 && P.size(1) == 16, "contiguous 16x16 P expected");
  auto out_c = at::empty({32, 8}, P.options());
  auto out_a = at::empty({32, 16}, P.options().dtype(bf16 ? at::kBFloat16 : at::kHalf));
  launch_gfx11_layout(bf16, P.data_ptr<float>(), out_c.data_ptr<float>(), out_a.data_ptr(), stream());
  return {out_c, out_a};
}

// C = A·B (16 x 16, fp32) with lanes 16..31 of both operand fragments altered per `mode`.
at::Tensor gfx11_upper_half(const at::Tensor& a, bool a_col, const at::Tensor& b, bool b_col, int64_t mode) {
  check(a, a.scalar_type(), "a");
  check(b, a.scalar_type(), "b");
  TORCH_CHECK(a.size(0) == 16 && a.size(1) == 16 && b.size(0) == 16 && b.size(1) == 16, "16x16 tiles expected");
  const bool bf16 = a.scalar_type() == at::kBFloat16;
  auto c = at::empty({16, 16}, at::TensorOptions().dtype(at::kFloat).device(at::kCUDA));
  launch_upper_half(bf16, a_col, b_col, a.data_ptr(), int(a.stride(0)), b.data_ptr(), int(b.stride(0)),
                    c.data_ptr<float>(), int(mode), stream());
  return c;
}

// Raw-layout half-wave probe: C = A·B (16 x 16 fp32) with the operand lanes permuted / poisoned as described
// in mma_test.hip (gfx11_halfwave_kernel). A, B: contiguous 16 x 16 fp16/bf16.
at::Tensor gfx11_halfwave(const at::Tensor& a, const at::Tensor& b, bool perm_a_upper, bool perm_b_upper,
                          int64_t nan_mask) {
  check(a, a.scalar_type(), "a");
  check(b, a.scalar_type(), "b");
  TORCH_CHECK(a.is_contiguous() && b.is_contiguous() && a.size(0) == 16 && a.size(1) == 16 && b.size(0) == 16 &&
                  b.size(1) == 16,
              "contiguous 16x16 tiles expected");
  auto c = at::full({16, 16}, -1.f, at::TensorOptions().dtype(at::kFloat).device(at::kCUDA));
  launch_gfx11_halfwave(a.scalar_type() == at::kBFloat16, a.data_ptr(), b.data_ptr(), c.data_ptr<float>(),
                        int(perm_a_upper), int(perm_b_upper), int(nan_mask), stream());
  return c;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gfx11_frag_dump", &gfx11_frag_dump);
  m.def("gfx11_upper_half", &gfx11_upper_half);
  m.def("gfx11_halfwave", &gfx11_halfwave);
  m.def("gfx11_layout", &gfx11_layout);
  m.def("pconv_legacy", &pconv_legacy);
  m.def("gemm", &gemm);
  m.def("coords", &coords);
  m.def("rowops", &rowops);
  m.def("rowany", &rowany);
  m.def("rowsum", &rowsum);
  m.def("p_to_a", &p_to_a);
  m.def("gfx11_raw", &gfx11_raw);
}
