# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pytest
import torch

from rdna_attn import load_ext


def ext():
    return load_ext("stage_test", ("stage_test_binding.cpp", "stage_test.hip"))


def staged(rows, order):
    """Rows of a [n*16, ...] logical tensor in storage order: storage row order[i % 16] + 16 (i // 16) holds
    logical row i."""
    out = torch.empty_like(rows)
    idx = torch.arange(rows.shape[0], device=rows.device)
    out[(idx & ~15) | torch.tensor(order, device=rows.device)[idx & 15]] = rows
    return out


PI_ROWS = [2 * (n % 8) + n // 8 for n in range(16)]  # mma::PiLines::lds_row (gfx11 K row order)


def pv_order(v, xor):
    """V block [n*16 keys, D] in P order: key k of column d stored at key k ^ xor[d % 16] (same 16-key group)."""
    out = torch.empty_like(v)
    keys = torch.arange(v.shape[0], device=v.device)
    for d in range(v.shape[1]):
        out[keys ^ xor[d % 16], d] = v[:, d]
    return out


def reference(x, Bc):
    sk, D = x.shape
    nblk = -(-sk // Bc)
    out = torch.zeros(nblk * Bc, D, dtype=x.dtype, device=x.device)
    out[:sk] = x
    return out


@pytest.mark.parametrize("reg", [False, True], ids=["direct", "regprefetch"])
@pytest.mark.parametrize("stages", [1, 2])
@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("Bc", [32, 64])
@pytest.mark.parametrize("sk", [64, 256, 1, 33, 100, 257])  # multiples and tails of Bc
@pytest.mark.parametrize("layout", ["contig", "bshd"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("pi", [False, True], ids=["natural", "pi"])
def test_stage_copy(dtype, layout, sk, Bc, D, stages, reg, pi):
    """DirectLds copy into LDS (raw rows). pi: K staged in the gfx11 row order (PiLines), V in P order
    (columns d % 16 >= 8 with their 8-key halves swapped)."""
    if stages == 2 and Bc == 64 and D == 128:
        pytest.skip("exceeds the 64 KB LDS budget")
    torch.manual_seed(0)
    dev = "cuda"
    if layout == "contig":
        k = torch.randn(sk, D, dtype=dtype, device=dev)
        v = torch.randn(sk, D, dtype=dtype, device=dev)
    else:  # (B, S, H, D): pick (b=1, h=2) -> row stride H*D
        H = 4
        K = torch.randn(2, sk, H, D, dtype=dtype, device=dev)
        V = torch.randn(2, sk, H, D, dtype=dtype, device=dev)
        k, v = K[1, :, 2, :], V[1, :, 2, :]
        assert k.stride(0) == H * D
    ok, ov = ext().stage_copy(k, v, 64, Bc, stages, reg, pi)
    torch.cuda.synchronize()
    ref_k = reference(k, Bc)
    assert torch.equal(ok, staged(ref_k, PI_ROWS) if pi else ref_k)
    ref_v = reference(v, Bc)
    assert torch.equal(ov, pv_order(ref_v, [n & 8 for n in range(16)]) if pi else ref_v)


@pytest.mark.parametrize("reg", [False, True], ids=["direct", "regprefetch"])
@pytest.mark.parametrize("stages", [1, 2])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_stage_uneven_threads(dtype, stages, reg):
    # Br=48 -> 96 threads, 256 vectors per tile: exercises the guarded (uneven) split.
    k = torch.randn(70, 64, dtype=dtype, device="cuda")
    v = torch.randn(70, 64, dtype=dtype, device="cuda")
    ok, ov = ext().stage_copy(k, v, 48, 32, stages, reg, False)
    assert torch.equal(ok, reference(k, 32)) and torch.equal(ov, reference(v, 32))


# ---- TransposeLds / GlobalTrFragments (stage/transpose_lds.hpp, stage/global_tr_fragments.hpp) ----
VPATH_KINDS = ["transpose", "transpose_pf", "global_tr", "global_tr_pf"]


def vpath_ext():
    return load_ext("stage_vpath_test", ("stage_vpath_test_binding.cpp", "stage_vpath_test.hip"))


@pytest.mark.parametrize("stages", [1, 2])
@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("Bc", [32, 64])
@pytest.mark.parametrize("Br", [64, 48])
@pytest.mark.parametrize("sk", [1, 33, 64, 100, 257])
@pytest.mark.parametrize("kind", VPATH_KINDS)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_vpath_stage(dtype, kind, sk, Br, Bc, D, stages):
    """Logical K/V blocks as the kernel sees them (tile() + kLdsMajor, or fragment() via I·B), and for
    TransposeLds the raw V LDS tile: V block j stored as [D][Bc + 8] with V_lds[d][key] = V[j*Bc + key][d]."""
    kidx = VPATH_KINDS.index(kind)
    if kidx <= 1 and stages == 2 and Bc == 64 and D == 128:
        pytest.skip("exceeds the 64 KB LDS budget")
    torch.manual_seed(0)
    H = 3  # (B, S, H, D) view: row stride H * D
    K = torch.randn(2, sk, H, D, dtype=dtype, device="cuda")
    V = torch.randn(2, sk, H, D, dtype=dtype, device="cuda")
    k, v = K[1, :, 2, :], V[1, :, 2, :]
    ok, ov, raw = vpath_ext().vpath_stage(k, v, kidx, Br, Bc, stages)
    order = vpath_ext().staged_rows()  # the build's MMA line order (identity unless gfx11 default)
    pv_xor = vpath_ext().pv_key_xor()  # and its P-order V key swap (TransposeLds stores V that way)
    torch.cuda.synchronize()
    ref_v = reference(v, Bc)
    assert torch.equal(ok, reference(k, Bc))
    assert torch.equal(ov, ref_v)
    if kidx <= 1:
        nblk = ref_v.shape[0] // Bc
        assert raw.shape == (nblk, D, Bc + 8)
        vt = pv_order(ref_v, pv_xor).view(nblk, Bc, D).transpose(1, 2)  # [nblk, D, Bc], d rows in line order
        assert torch.equal(raw[:, :, :Bc], torch.stack([staged(x, order) for x in vt]))
    else:
        assert raw is None


def _system_hipcc():
    """hipcc of the system ROCm install. In an activated torch venv, `hipcc` on PATH is the wheel's (_rocm_sdk_core), which
    has no device library ("cannot find ROCm device library"). So try $HIPCC, $ROCM_HOME, $ROCM_PATH, torch's ROCM_HOME
    (what the JIT build uses), /opt/rocm/core and /opt/rocm first, skipping anything inside the venv or a wheel; fall back
    to hipcc on PATH."""
    import os
    import shutil
    import sys
    from pathlib import Path

    import torch.utils.cpp_extension as cpp

    def in_wheel(exe):
        p = str(Path(exe).resolve())
        return "site-packages" in p or "_rocm_sdk" in p or (sys.prefix != sys.base_prefix and p.startswith(sys.prefix))

    homes = [os.environ.get("ROCM_HOME"), os.environ.get("ROCM_PATH"), cpp.ROCM_HOME, "/opt/rocm/core", "/opt/rocm"]
    for cand in [os.environ.get("HIPCC")] + [str(Path(h) / "bin" / "hipcc") for h in homes if h]:
        exe = cand and shutil.which(cand)
        if exe and not in_wheel(exe):
            return exe
    return shutil.which("hipcc") or "/opt/rocm/core/bin/hipcc"


def test_vpath_gfx12_device_compile(tmp_path):
    """GlobalTrFragments / TransposeLds with WmmaGfx12 compile for gfx1201 and, with
    -DRDNA_ATTN_GFX12_GLOBAL_TR=1, the V fragments become global_load_tr_b128 (no hardware here)."""
    import subprocess

    from rdna_attn import INCLUDE, SRC

    hipcc = _system_hipcc()
    for flag, expect_tr in [("-DRDNA_ATTN_GFX12_GLOBAL_TR=1", True), ("-DRDNA_ATTN_GFX12_GLOBAL_TR=0", False)]:
        for gfx in ["gfx1200", "gfx1201"]:
            out = tmp_path / f"{gfx}_{expect_tr}.s"
            cmd = [hipcc, "-std=c++20", "-O3", f"--offload-arch={gfx}", "--cuda-device-only", "-S", flag,
                   f"-I{INCLUDE}", "-o", str(out), str(SRC / "vpath_gfx12_check.hip")]
            r = subprocess.run(cmd, capture_output=True, text=True, check=False)  # returncode asserted below
            assert r.returncode == 0, r.stderr[-4000:]
            asm = out.read_text()
            assert ("global_load_tr_b128" in asm) == expect_tr
            assert "v_wmma_f32_16x16x16_f16" in asm
