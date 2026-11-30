# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Register and scratch budget of the picked kernels.

rdna_attn.ext().kernel_resources() reads hipFuncGetAttributes for one instantiated kernel without launching it.
Pinned here, for the build's target:
  (a) every default pick (heuristics.pick, each backend, D, dtype, causal) has 0 bytes of scratch, unless the config
      is listed in heuristics.SPILLING / SPILLING_GFX or is an accepted pick in heuristics.ACCEPTED_SPILLS (the
      gfx1103 / gfx1151 causal D = 128 transpose_pf pick and the SIMT D = 128 fallback pick); an accepted pick that uses
      no scratch for either dtype fails, so that the entry gets removed (the table is per config: on gfx1151 only the
      bf16 build of the transpose_pf pick spills);
  (b) the D = 128 128x64 one-stage picks and the opt-in transpose_sp stay at <= 240 VGPRs on the targets of BUDGET_GFX:
      the tile's 35,840 B of LDS allow 3 workgroups = 6 waves per SIMD, and 1536 VGPRs / 6 waves -> 240 at the
      24-register allocation granule (gfx11 and gfx12 alike). 241+ VGPRs would silently cost a resident workgroup
      (6 -> 5 waves). Other targets (gfx1151 and gfx1103 pick the 255-256 VGPR transpose_pf on purpose): printed only
      (pytest -s), not asserted.
Occupancy itself is not asserted: hipFuncGetAttributes does not report it.
gfx11 and gfx12 targets: hipFuncGetAttributes reads numRegs / localSizeBytes from the code object metadata, which is
not architecture-specific. Run on gfx11 hardware; on gfx12 it was enabled from the compiler data (the gfx12 D = 128
picks have 0 B of scratch and 223-231 VGPRs with the build defaults) but not yet run there. If the runtime does not
report the values (-1), the tests skip. Other families (SIMT-only builds) are skipped: the spill tables do not cover
them.
"""
import pytest
import torch

import rdna_attn
from rdna_attn import heuristics

GFX = rdna_attn.arch()
BACKENDS = ["wmma", "simt"]
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}
VGPR_BUDGET = {(128, 128, 64, 1): 240}  # (d, block_m, block_n, stages) -> max VGPRs on the BUDGET_GFX targets
BUDGET_GFX = ("gfx1100", "gfx1101", "gfx1200", "gfx1201")

# gfx11 and gfx12 builds (the spill tables are measured for those families only).
pytestmark = pytest.mark.skipif(rdna_attn.target_family(GFX) not in (11, 12), reason="spill tables cover gfx11 / gfx12")


def resources(dtype, backend, d, cfg, causal):
    r = rdna_attn.ext().kernel_resources(dtype, backend, d, cfg.block_m, cfg.block_n, cfg.stages, causal, cfg.stager)
    if r is None:
        pytest.fail(f"{cfg} ({backend}, d={d}, causal={causal}, {dtype}) is the pick but is not instantiated")
    if r[0] < 0 or r[1] < 0:
        pytest.skip("hipFuncGetAttributes did not report numRegs / localSizeBytes on this target")
    return r


@pytest.mark.parametrize("dtype", list(DTYPES))
@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("backend", BACKENDS)
def test_default_pick_resources(backend, d, causal, dtype):
    cfg = heuristics.pick(GFX, backend, d, DTYPES[dtype], causal)
    vgprs, scratch, _ = resources(dtype, backend, d, cfg, causal)
    what = f"{GFX} {backend} d={d} causal={causal} {dtype} {tuple(cfg)}: {vgprs} VGPRs, {scratch} B scratch"
    print(what)
    if heuristics.is_accepted_spill(GFX, backend, d, causal, cfg):
        # The table is per config, not per dtype: the pick has to use scratch for at least one dtype.
        spills = max(resources(dt, backend, d, cfg, causal)[1] for dt in DTYPES)
        assert spills > 0, f"no longer uses scratch for either dtype, remove it from heuristics.ACCEPTED_SPILLS: {what}"
    elif not heuristics.is_spilling(rdna_attn.target_family(GFX), backend, d, cfg, GFX):
        assert scratch == 0, f"spills: {what}"
    budget = VGPR_BUDGET.get((d, cfg.block_m, cfg.block_n, cfg.stages))
    if backend == "wmma" and budget is not None and GFX in BUDGET_GFX:
        assert vgprs <= budget, f"over the {budget}-VGPR budget (6 -> 5 waves per SIMD): {what}"


@pytest.mark.parametrize("dtype", list(DTYPES))
@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
def test_transpose_sp_resources(causal, dtype):
    if (128, 128, 64, 1, causal, "transpose_sp") not in set(rdna_attn.configs()):
        pytest.skip("transpose_sp not instantiated in this build")
    cfg = heuristics.FwdCfg(block_m=128, block_n=64, stages=1, stager="transpose_sp")
    vgprs, scratch, _ = resources(dtype, "wmma", 128, cfg, causal)
    what = f"{GFX} transpose_sp causal={causal} {dtype}: {vgprs} VGPRs, {scratch} B scratch"
    print(what)
    assert scratch == 0, f"spills: {what}"
    if GFX in BUDGET_GFX:
        assert vgprs <= 240, f"over the 240-VGPR budget (6 -> 5 waves per SIMD): {what}"


@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
def test_long_sk_d64_pick_resources(causal):
    """The sequence-length-dependent pick (gfx1103 fp16 D = 64 with sk >= 4096: 128x64 transpose_pf) has no scratch.
    On gfx1103 this is the pick for long sequences (177 / 180 VGPRs there); on the other build targets it checks that
    the config is not a spilling one there either (pick() of the same call is the shared row)."""
    cfg = heuristics.pick("gfx1103", "wmma", 64, torch.float16, causal, sq=8192, sk=8192)
    assert tuple(cfg) == (128, 64, 1, "transpose_pf")
    vgprs, scratch, _ = resources("fp16", "wmma", 64, cfg, causal)
    what = f"{GFX} wmma d=64 causal={causal} fp16 {tuple(cfg)}: {vgprs} VGPRs, {scratch} B scratch"
    print(what)
    assert not heuristics.is_spilling(11, "wmma", 64, cfg, "gfx1103")
    assert scratch == 0, f"spills: {what}"


def test_kernel_resources_api():
    assert rdna_attn.ext().kernel_resources("fp16", "wmma", 96, 128, 64, 1, False, "transpose") is None  # no D = 96
    with pytest.raises(RuntimeError):
        rdna_attn.ext().kernel_resources("fp16", "wmma", 128, 128, 64, 1, False, "nope")
