// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Forward kernel instantiated with the test-only stagers (fwd_test_stagers.hpp).
// Table: dtype {fp16, bf16} x backend {simt, wmma of the build target} x D {64, 128} x causal x variant, Br = Bc = 64,
// Stages = 1.
#include "fwd_dispatch.hpp"
#include "fwd_test_stagers.hpp"
#include "fwd_variants.hpp"

namespace rdna_attn {
namespace {

template <class T, class Mma>
bool dispatch_variant(int variant, const FwdArgs& a, hipStream_t stream) {
  bool launched = false;
  static_for<64, 128>([&]<int D>() {
    static_for<0, 1>([&]<int Causal>() {
      static_for<0, 1>([&]<int Variant>() {
        if (launched || a.d != D || a.causal != bool(Causal) || variant != Variant) return;
        using Cfg = FwdConfig<64, 64, D, T, float, 1, bool(Causal)>;
        using St = std::conditional_t<Variant == 0, test::ColVLds<Cfg>, test::GlobalVFragments<Cfg>>;
        static_assert(stage::KvStagerFor<St, Mma>);
        launch_fwd<Cfg, Mma, St>(make_params<T>(a), a.batch, stream);
        launched = true;
      });
    });
  });
  return launched;
}

}  // namespace

bool fwd_variant_dispatch(DType dtype, int mma, int variant, const FwdArgs& a, hipStream_t stream) {
  if (a.batch == 0 || a.seqlen_q == 0 || a.h_q == 0) return true;
  const bool bf = dtype == DType::BF16;
  if (mma == 0)
    return bf ? dispatch_variant<__bf16, mma::Simt<__bf16>>(variant, a, stream)
              : dispatch_variant<_Float16, mma::Simt<_Float16>>(variant, a, stream);
#if RDNA_ATTN_TARGET_FAMILY == 11 || RDNA_ATTN_TARGET_FAMILY == 12
  if (mma == 1)
    return bf ? dispatch_variant<__bf16, WmmaPolicy<__bf16>>(variant, a, stream)
              : dispatch_variant<_Float16, WmmaPolicy<_Float16>>(variant, a, stream);
#endif
  return false;
}

}  // namespace rdna_attn
