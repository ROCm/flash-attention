# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""JIT build helpers for rdna_attn, a FlashAttention-2 forward kernel for RDNA3, RDNA3.5 and RDNA4."""
import os
import shutil
from functools import cache
from pathlib import Path

import torch.utils.cpp_extension as _cpp

ROOT = Path(__file__).resolve().parent.parent
INCLUDE = ROOT / "include"
SRC = ROOT / "src"
BUILD = ROOT / "build"

# torch's cpp_extension needs ninja on PATH (the venv lacks the python module).
if shutil.which("ninja") is None:
    os.environ["PATH"] += os.pathsep + "/usr/bin"


@cache
def _device_arch(index: int) -> str:
    import torch

    return torch.cuda.get_device_properties(index).gcnArchName.split(":")[0]


def device_arch(device=None) -> str:
    """gfx name of a GPU without feature suffixes, e.g. 'gfx1100' (from 'gfx1100:sramecc-:xnack-'). device: an index,
    a torch.device or None (device 0). Cached per device index: the properties of a device never change during a
    process (the device set is fixed when torch initialises the GPU runtime); functools.cache is thread-safe."""
    import torch

    if device is None:
        return _device_arch(0)
    index = device if isinstance(device, int) else torch.device(device).index
    return _device_arch(0 if index is None else index)


def arch() -> str:
    """Build target: $RDNA_ATTN_ARCH if set (read on every call, so a change takes effect at the next call), else
    device 0's GPU (cached). One architecture per build."""
    return os.environ.get("RDNA_ATTN_ARCH") or device_arch()


def target_family(gfx: str) -> int:
    """11 for gfx11xx (RDNA3/3.5), 12 for gfx120x (RDNA4), 0 otherwise (SIMT only)."""
    if gfx.startswith("gfx11"):
        return 11
    if gfx.startswith("gfx12") and not gfx.startswith("gfx125"):  # gfx1250 (GFX12.5): own backend TBD
        return 12
    return 0


def gfx12_global_tr() -> bool:
    """$RDNA_ATTN_GFX12_GLOBAL_TR=1: let WmmaGfx12 load B from global with global_load_tr_b128 (opt-in
    until verified on RDNA4 hardware; no effect on other targets)."""
    return os.environ.get("RDNA_ATTN_GFX12_GLOBAL_TR", "0") not in ("", "0")


def legacy_pconv() -> bool:
    """$RDNA_ATTN_LEGACY_PCONV=1: build the previous gfx11 P -> A conversion (no column permutation,
    even/odd columns per lane, select + permute after the exchange) to reproduce the baseline. No effect
    on other targets."""
    return os.environ.get("RDNA_ATTN_LEGACY_PCONV", "0") not in ("", "0")


def lazy_rescale():
    """$RDNA_ATTN_LAZY_RESCALE=1: lazy O rescale in the online softmax (softmax.hpp): the rescale is skipped
    for a wave when no row's max moved by more than $RDNA_ATTN_LAZY_THRESHOLD (log2 units, default 8).
    Returns None when off, else (threshold, debug counters ($RDNA_ATTN_LAZY_STATS=1))."""
    if os.environ.get("RDNA_ATTN_LAZY_RESCALE", "0") in ("", "0"):
        return None
    t = int(os.environ.get("RDNA_ATTN_LAZY_THRESHOLD") or 8)
    if not 0 <= t <= 15:
        raise ValueError(f"RDNA_ATTN_LAZY_THRESHOLD must be an integer in [0, 15] (fp16 P <= 2^T), got {t}")
    return t, os.environ.get("RDNA_ATTN_LAZY_STATS", "0") not in ("", "0")


def rowsum_rounded() -> int:
    """$RDNA_ATTN_ROWSUM_ROUNDED=1: the softmax row sum l adds P as rounded to fp16/bf16 (the values of the P.V
    operand), fused into the P conversion with v_dot2 (softmax.hpp). Composes with the lazy rescale. 2: the same
    with the dot2 placed after the gfx11 lane exchange (scheduling experiment). 3: 1 plus a separate fp32 sum of the
    unrounded P used only for the LSE (experiment). 0 (default): off."""
    v = os.environ.get("RDNA_ATTN_ROWSUM_ROUNDED", "0") or "0"
    if v not in ("0", "1", "2", "3"):
        raise ValueError(f"RDNA_ATTN_ROWSUM_ROUNDED must be 0, 1, 2 or 3, got {v!r}")
    return int(v)


def bf16_cvt() -> int:
    """$RDNA_ATTN_BF16_CVT: 1 (default; also when the variable is unset or empty) converts the bf16 P with
    round-to-nearest-even without the NaN path (v_bfe_u32 + v_add3_u32 per value, one v_perm_b32 per pair;
    mma/detail/row_per_lane_pair.hpp pack_bf16x2). 0 restores the compiler's conversion (13 VALU per pair on
    gfx10-gfx12), which is the plain build of before the option existed. Identical for every non-NaN value (P is
    always finite), so O and LSE are bit-identical; only NaN inputs may convert differently. No effect on fp16, and
    none on gfx950 and gfx1250 (native conversion)."""
    v = os.environ.get("RDNA_ATTN_BF16_CVT", "1") or "1"
    if v not in ("0", "1"):
        raise ValueError(f"RDNA_ATTN_BF16_CVT must be 0 or 1, got {v!r}")
    return int(v)


def kv_fastpath_default(gfx: str, backend: str = "wmma") -> int:
    """Default K/V copy fast path of a build target and backend: 3 for the WMMA backend on gfx11 (tuned and tested
    on gfx1100) and gfx12 (tuned on gfx1201), 0 for the SIMT backend (any target) and for every other target
    (gfx1250)."""
    return 3 if backend == "wmma" and target_family(gfx) in (11, 12) else 0


def _kv_fastpath_env():
    v = os.environ.get("RDNA_ATTN_KV_FASTPATH", "")
    if v not in ("", "0", "1", "2", "3", "4"):
        raise ValueError(f"RDNA_ATTN_KV_FASTPATH must be 0, 1, 2, 3 or 4, got {v!r}")
    return None if v == "" else int(v)


def kv_fastpath(gfx=None, backend="wmma") -> int:
    """K/V copy fast path for full blocks (stage/detail/copy.hpp) of `backend` in the build for `gfx` (default:
    arch()). Without $RDNA_ATTN_KV_FASTPATH: kv_fastpath_default (3 for WMMA on gfx11 and gfx12, else 0). An explicit value
    applies to both backends: 0 off; 1 peel the partial last block; 2 one loop, wave-uniform branch in the stager;
    3 fast loop + checked tail loop; 4 one loop, every block via range-checked buffer loads (the tail is zero-filled
    by the hardware). Pure addressing change: O and LSE are bit-identical for every value."""
    v = _kv_fastpath_env()
    return kv_fastpath_default(gfx or arch(), backend) if v is None else v


def causal_wave_skip_default(gfx: str, backend: str = "wmma") -> int:
    """Default causal wave skip of a build target and backend: 1 for the WMMA backend on gfx11 (measured on gfx1100)
    and gfx12 (measured on gfx1201), 0 for the SIMT backend (any target) and for every other target (gfx1250)."""
    return 1 if backend == "wmma" and target_family(gfx) in (11, 12) else 0


def _causal_wave_skip_env():
    v = os.environ.get("RDNA_ATTN_CAUSAL_WAVE_SKIP", "")
    if v not in ("", "0", "1"):
        raise ValueError(f"RDNA_ATTN_CAUSAL_WAVE_SKIP must be 0 or 1, got {v!r}")
    return None if v == "" else int(v)


def causal_wave_skip(gfx=None, backend="wmma") -> int:
    """Causal wave-level skip (fwd_kernel.hpp) of `backend` in the build for `gfx` (default: arch()): 1 = a wave
    skips the math of a KV block that lies entirely right of its diagonal (still staging it with the workgroup).
    Without $RDNA_ATTN_CAUSAL_WAVE_SKIP: causal_wave_skip_default (1 for WMMA on gfx11 and gfx12, else 0). An explicit value
    applies to both backends. O and LSE are bit-identical for both values (finite inputs)."""
    v = _causal_wave_skip_env()
    return causal_wave_skip_default(gfx or arch(), backend) if v is None else v


def _build_tag(gfx, global_tr, legacy_pc=False, lazy=None, rowsum=False, kvfast=None, waveskip=None, bf16cvt=0):
    """Build variant name: arch plus compile-time feature flags, so variants never share a build.

    kvfast: (WMMA, SIMT) K/V fast path pair (None: the target's defaults); tagged `_kv<N>` only when it differs
    from the defaults (an explicit $RDNA_ATTN_KV_FASTPATH=N sets both to N). waveskip: (WMMA, SIMT) causal wave skip
    pair, tagged `_ws<N>` the same way. bf16cvt: `_bc1` for 1 (the program's default, bf16_cvt(); pass it
    explicitly, _load_ext does); 0 (the compiler's conversion) keeps the plain tag, because every plain build made
    before the option existed is a 0 build, so reusing it is valid and a 1 build can never be mistaken for one."""
    tag = gfx + ("_gtr" if global_tr else "") + ("_lpc" if legacy_pc else "")
    if lazy is not None:
        tag += f"_lz{lazy[0]}" + ("s" if lazy[1] else "")
    tag += "_rs" if rowsum == 1 else f"_rs{rowsum}" if rowsum else ""
    tag += f"_bc{bf16cvt}" if bf16cvt else ""
    default = (kv_fastpath_default(gfx, "wmma"), kv_fastpath_default(gfx, "simt"))
    kv = default if kvfast is None else tuple(kvfast)
    tag += f"_kv{kv[0]}" + (f"s{kv[1]}" if kv[1] != kv[0] else "") if kv != default else ""
    default = (causal_wave_skip_default(gfx, "wmma"), causal_wave_skip_default(gfx, "simt"))
    ws = default if waveskip is None else tuple(waveskip)
    return tag + (f"_ws{ws[0]}" + (f"s{ws[1]}" if ws[1] != ws[0] else "") if ws != default else "")


@cache
def _load_ext(name, sources, gfx, global_tr, legacy_pc, lazy, rowsum, kvfast, waveskip, bf16cvt, verbose):
    tag = _build_tag(gfx, global_tr, legacy_pc, lazy, rowsum, kvfast, waveskip, bf16cvt)
    build_dir = BUILD / tag / name
    build_dir.mkdir(parents=True, exist_ok=True)
    # Same macros for host and device passes: both must agree on the instantiated kernel table.
    defs = [f"-DRDNA_ATTN_TARGET_FAMILY={target_family(gfx)}"]
    if global_tr:
        defs.append("-DRDNA_ATTN_GFX12_GLOBAL_TR=1")
    if legacy_pc:
        defs.append("-DRDNA_ATTN_LEGACY_PCONV=1")
    if lazy is not None:
        defs += ["-DRDNA_ATTN_LAZY_RESCALE=1", f"-DRDNA_ATTN_LAZY_THRESHOLD={lazy[0]}"]
        if lazy[1]:
            defs.append("-DRDNA_ATTN_LAZY_STATS=1")
    if rowsum:
        defs.append(f"-DRDNA_ATTN_ROWSUM_ROUNDED={rowsum}")
    # always explicit (the C++ default is 1): a plain-tag build must be the compiler's conversion, a `_bc1` build the new one
    defs.append(f"-DRDNA_ATTN_BF16_CVT={bf16cvt}")
    # always explicit (the C++ defaults depend on the family): WMMA value, SIMT value (fwd_inst_*_simt.hip)
    defs += [f"-DRDNA_ATTN_KV_FASTPATH={kvfast[0]}", f"-DRDNA_ATTN_KV_FASTPATH_SIMT={kvfast[1]}"]
    defs += [f"-DRDNA_ATTN_CAUSAL_WAVE_SKIP={waveskip[0]}", f"-DRDNA_ATTN_CAUSAL_WAVE_SKIP_SIMT={waveskip[1]}"]
    # torch otherwise adds --offload-arch for every visible GPU on top of ours. Set for the build only: the caller's
    # value (or its absence) is restored afterwards, also when the build fails.
    saved = os.environ.get("PYTORCH_ROCM_ARCH")
    os.environ["PYTORCH_ROCM_ARCH"] = gfx
    try:
        return _cpp.load(
            name=f"rdna_attn_{name}_{tag}",
            sources=[str(SRC / s) for s in sources],
            extra_include_paths=[str(INCLUDE), str(SRC)],
            extra_cflags=["-O3", "-std=c++20", *defs],
            extra_cuda_cflags=["-O3", f"--offload-arch={gfx}", "-std=c++20", *defs],
            build_directory=str(build_dir),
            verbose=verbose,
        )
    finally:
        if saved is None:
            os.environ.pop("PYTORCH_ROCM_ARCH", None)
        else:
            os.environ["PYTORCH_ROCM_ARCH"] = saved


def load_ext(name, sources, verbose=False):
    """JIT-build (once per arch and feature flags) and return an extension. `sources` are relative to
    src/."""
    gfx = arch()  # once per call (it was evaluated five times before)
    return _load_ext(name, tuple(sources), gfx, gfx12_global_tr(), legacy_pconv(), lazy_rescale(), rowsum_rounded(),
                     (kv_fastpath(gfx, "wmma"), kv_fastpath(gfx, "simt")),
                     (causal_wave_skip(gfx, "wmma"), causal_wave_skip(gfx, "simt")), bf16_cvt(),
                     verbose or bool(os.environ.get("RDNA_ATTN_VERBOSE")))


MAIN_SOURCES = (
    "binding.cpp",
    "fwd_api.hip",
    # one translation unit per (dtype, backend) so ninja compiles the kernel table in parallel
    "fwd_inst_f16_wmma.hip",
    "fwd_inst_f16_simt.hip",
    "fwd_inst_bf16_wmma.hip",
    "fwd_inst_bf16_simt.hip",
)


def ext():
    """The main extension module: fwd, configs, kernel_resources and the build's feature queries."""
    return load_ext("main", MAIN_SOURCES)


def configs():
    """Instantiated (d, block_m, block_n, stages, causal, stager) tuples of this build; stager is one of
    heuristics.STAGERS."""
    return ext().configs()


def fwd(q, k, v, causal=False, softmax_scale=None, backend="wmma", stager=None, stages=None, block_m=None,
        block_n=None, wg_order=None):
    """FlashAttention-2 forward. q: (B, Sq, Hq, D), k/v: (B, Sk, Hk, D), fp16 or bf16, last dim contiguous.

    Returns (o, lse): o (B, Sq, Hq, D) in the input dtype, lse (B, Hq, Sq) fp32 (natural log, +inf for
    rows that see no key). Causal masking is bottom-right aligned (flash_attn convention).
    softmax_scale defaults to 1/sqrt(D) and must be > 0.
    backend: "wmma" (the build target's matrix-core backend) or "simt". stager, stages, block_m,
    block_n: None = chosen by rdna_attn.heuristics for this arch and, where a row depends on it, the sequence
    lengths Sq / Sk; any of them can be overridden.
    stager: "direct" (baseline), "prefetch" (K/V of the next block staged in registers), "transpose"
    (V stored transposed in LDS, contiguous B-operand reads), "transpose_pf" (transpose + register
    prefetch) or "transpose_sp" (transpose, split-phase prefetch: K of the next block loaded during P·V, V during
    Q·Kᵀ; WMMA backend, D = 128, 128x64, one stage only, opt-in). Only the combinations listed by configs() exist; others raise.
    wg_order: order in which the hardware dispatches the (q block, head, batch) tiles; the output is
    bit-identical for every value. None or -1 (default) = automatic head-group order (heads of a group first,
    then q blocks, then the next group; group size from Sk * D; for causal the heaviest q block first);
    0 or "legacy" = the previous order (q blocks fastest, then heads, then batch; baseline for
    benchmarks); G >= 1 = explicit groups of G query heads (heaviest-first still applies when causal).
    """
    import torch

    from . import heuristics

    # Checked before anything reads q.device or q.shape (arch() and device_arch() would probe GPU 0 for a CPU tensor).
    for name, t in (("q", q), ("k", k), ("v", v)):
        if not isinstance(t, torch.Tensor) or not t.is_cuda or t.dim() != 4:
            what = f"a {t.dim()}-D {t.device.type} tensor" if isinstance(t, torch.Tensor) else type(t).__name__
            raise ValueError(f"{name} must be a 4-D (B, S, H, D) GPU tensor, got {what}")
    if stager is not None and stager not in heuristics.STAGERS:
        raise ValueError(f"stager must be one of {heuristics.STAGERS}, got {stager!r}")
    gfx = arch()
    dev = device_arch(q.device)
    if dev != gfx:
        raise RuntimeError(f"rdna_attn was built for {gfx} (RDNA_ATTN_ARCH) but q is on a {dev}")
    if k.device != q.device or v.device != q.device:
        raise ValueError(f"q, k and v must be on the same device (q: {q.device}, k: {k.device}, v: {v.device})")
    cfg = heuristics.pick(gfx, backend, q.shape[-1], q.dtype, causal, sq=q.shape[1], sk=k.shape[1])
    cfg = cfg._replace(**{k_: v_ for k_, v_ in {"block_m": block_m, "block_n": block_n, "stages": stages,
                                                 "stager": stager}.items() if v_ is not None})
    if wg_order is None:
        wg_order = -1
    elif isinstance(wg_order, str):
        if wg_order != "legacy":
            raise ValueError(f'wg_order must be None, "legacy" or an integer >= -1, got {wg_order!r}')
        wg_order = 0
    elif isinstance(wg_order, bool) or int(wg_order) != wg_order or int(wg_order) < -1:
        raise ValueError(f'wg_order must be None, "legacy" or an integer >= -1, got {wg_order!r}')
    return ext().fwd(q, k, v, causal, softmax_scale, backend, cfg.stager, cfg.stages, cfg.block_m, cfg.block_n,
                     int(wg_order))


def mma_test_ext():
    """Debug kernels for the MMA policies (tests/test_mma.py)."""
    return load_ext("mma_test", ("mma_test_binding.cpp", "mma_test.hip"))


def fwd_variants_ext():
    """Forward kernel with test-only stagers (V transposed in LDS / V as fragments from global)."""
    return load_ext("fwd_variants", ("fwd_variants_binding.cpp", "fwd_variants.hip"))
