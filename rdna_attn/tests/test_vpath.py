# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""V-path study table (src/fwd_vpath.hpp): DirectLds vs TransposeLds vs GlobalTrFragments through the
unchanged forward kernel, against the fp32 reference of test_fwd.py."""
import math

import pytest
import torch
from test_fwd import ATOL, BACKENDS, DTYPES, attention_ref, make_qkv

import rdna_attn

CONFIGS = [(64, 1), (128, 1), (64, 2), (128, 2)]  # (block_m, stages)

VPATH_SOURCES = ("fwd_vpath_binding.cpp", "fwd_vpath.hip", "fwd_vpath_f16_wmma.hip", "fwd_vpath_bf16_wmma.hip",
                 "fwd_vpath_f16_simt.hip", "fwd_vpath_bf16_simt.hip")
VPATH_STAGERS = ["direct", "direct_pf", "transpose", "transpose_pf", "global_tr", "global_tr_pf"]


def vpath_ext():
    return rdna_attn.load_ext("fwd_vpath", VPATH_SOURCES)


@pytest.mark.parametrize("stager", VPATH_STAGERS)
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dtype", list(DTYPES.values()), ids=list(DTYPES))
@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("block_m,stages", CONFIGS)
@pytest.mark.parametrize("sq,sk,hq,hk", [(65, 65, 4, 4), (127, 129, 4, 2), (128, 3, 2, 1), (200, 700, 4, 1)])
@pytest.mark.parametrize("d", [64, 128])
def test_fwd_vpath(d, sq, sk, hq, hk, block_m, stages, causal, dtype, backend, stager):
    """TransposeLds (V transposed in LDS) and GlobalTrFragments (V fragments from global; generic load on
    gfx11, global_load_tr on gfx12 with RDNA_ATTN_GFX12_GLOBAL_TR) through the unchanged kernel."""
    if backend == "simt" and (block_m, stages) != (64, 1):
        pytest.skip("simt: only block_m = 64, stages = 1 instantiated")
    if stages == 2 and d == 128 and not stager.startswith("global_tr"):
        pytest.skip("Stages = 2 with D = 128 exceeds the 64 KB LDS budget (V in LDS)")
    q, k, v = make_qkv(2, sq, sk, hq, hk, d, dtype, seed=3)
    scale = 1.0 / math.sqrt(d)
    o, lse = vpath_ext().fwd_vpath(q, k, v, causal, scale, backend, stager, stages, block_m)
    o_ref, lse_ref = attention_ref(q, k, v, causal, scale)
    o_pt, _ = attention_ref(q, k, v, causal, scale, upcast=False)
    err = (o.float() - o_ref).abs().max().item()
    err_pt = (o_pt.float() - o_ref).abs().max().item()
    assert not o.isnan().any()
    assert err <= 2 * err_pt + 1e-4, f"max err {err:.3e} > 2 x torch {dtype} err {err_pt:.3e}"
    assert err <= ATOL[dtype], f"max err {err:.3e}"
    torch.testing.assert_close(lse, lse_ref, atol=1e-3, rtol=1e-4)
