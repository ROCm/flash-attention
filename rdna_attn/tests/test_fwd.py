# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""End-to-end tests of the FA2 forward kernel against an fp32 PyTorch reference.

Accuracy criterion (as in the flash-attention repo): the kernel's max error vs the fp32 reference
must be at most 2x the error that plain PyTorch attention computed in the input dtype makes vs the
same reference (plus a small absolute slack), and also within a dtype-scaled absolute tolerance.
"""
import math

import pytest
import torch

import rdna_attn
from rdna_attn import heuristics

DEV = "cuda"
GCN_ARCH = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
BACKENDS = ["wmma", "simt"] if rdna_attn.target_family(GCN_ARCH) in (11, 12) else ["simt"]
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}
ATOL = {torch.float16: 2e-2, torch.bfloat16: 8e-2}  # loose absolute sanity bound on O


def attention_ref(q, k, v, causal, scale, upcast=True):
    """Returns (o, lse); lse is +inf for rows without any unmasked key (kernel convention)."""
    dtype = q.dtype
    if upcast:
        q, k, v = q.float(), k.float(), v.float()
    hq, hk = q.shape[2], k.shape[2]
    k = k.repeat_interleave(hq // hk, dim=2)
    v = v.repeat_interleave(hq // hk, dim=2)
    sq, sk = q.shape[1], k.shape[1]
    s = torch.einsum("bqhd,bkhd->bhqk", q, k).float() * scale
    if causal:
        i = torch.arange(sq, device=q.device)[:, None]
        j = torch.arange(sk, device=q.device)[None, :]
        s = s.masked_fill(j > i + sk - sq, float("-inf"))
    lse = torch.logsumexp(s, dim=-1)
    p = torch.softmax(s, dim=-1).nan_to_num(0.0)  # fully masked rows -> 0
    if not upcast:
        p = p.to(dtype)
    o = torch.einsum("bhqk,bkhd->bqhd", p, v)
    lse = torch.where(torch.isneginf(lse), torch.full_like(lse, float("inf")), lse)
    return o.to(dtype if not upcast else torch.float32), lse


def make_qkv(b, sq, sk, hq, hk, d, dtype, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    q = torch.randn(b, sq, hq, d, device=DEV, dtype=dtype, generator=g)
    k = torch.randn(b, sk, hk, d, device=DEV, dtype=dtype, generator=g)
    v = torch.randn(b, sk, hk, d, device=DEV, dtype=dtype, generator=g)
    return q, k, v


def check(q, k, v, causal, scale=None, **kw):
    d = q.shape[-1]
    scale = scale if scale is not None else 1.0 / math.sqrt(d)
    o, lse = rdna_attn.fwd(q, k, v, causal=causal, softmax_scale=scale, **kw)
    o_ref, lse_ref = attention_ref(q, k, v, causal, scale)
    o_pt, _ = attention_ref(q, k, v, causal, scale, upcast=False)
    err = (o.float() - o_ref).abs().max().item()
    err_pt = (o_pt.float() - o_ref).abs().max().item()
    assert not o.isnan().any()
    assert err <= 2 * err_pt + 1e-4, f"max err {err:.3e} > 2 x torch {q.dtype} err {err_pt:.3e}"
    assert err <= ATOL[q.dtype], f"max err {err:.3e}"
    torch.testing.assert_close(lse, lse_ref, atol=1e-3, rtol=1e-4)
    return o, lse


SEQLENS = [(1, 64), (64, 1), (65, 65), (127, 129), (128, 3), (256, 512), (513, 257)]
HEADS = [(4, 4), (4, 2), (4, 1)]


STAGERS = list(heuristics.STAGERS)


@pytest.mark.parametrize("stager", STAGERS)
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dtype", list(DTYPES.values()), ids=list(DTYPES))
@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("hq,hk", HEADS)
@pytest.mark.parametrize("sq,sk", SEQLENS)
@pytest.mark.parametrize("d", [64, 128])
def test_fwd(d, sq, sk, hq, hk, causal, dtype, backend, stager):
    """Default tile of the heuristic with each stager (skipped if that tile has no such stager)."""
    if stager == "transpose_sp" and backend != "wmma":
        pytest.skip("transpose_sp is instantiated for the WMMA backend only")
    cfg = heuristics.pick(rdna_attn.arch(), backend, d, dtype, causal)
    if (d, cfg.block_m, cfg.block_n, cfg.stages, causal, stager) not in set(rdna_attn.configs()):
        pytest.skip("default tile not instantiated for this stager")
    q, k, v = make_qkv(2, sq, sk, hq, hk, d, dtype)
    check(q, k, v, causal, backend=backend, stager=stager)


# Explicit block size / pipeline depth overrides (heuristic bypassed).
BLOCK_CONFIGS = [(64, 64, 1), (128, 64, 1), (64, 64, 2), (128, 64, 2), (64, 32, 1), (128, 32, 2)]


@pytest.mark.parametrize("stager", STAGERS)
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dtype", list(DTYPES.values()), ids=list(DTYPES))
@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("block_m,block_n,stages", BLOCK_CONFIGS)
@pytest.mark.parametrize("sq,sk", [(127, 129), (128, 3), (513, 257), (200, 700)])
@pytest.mark.parametrize("d", [64, 128])
def test_fwd_configs(d, sq, sk, block_m, block_n, stages, causal, dtype, backend, stager):
    if stager == "transpose_sp" and backend != "wmma":
        pytest.skip("transpose_sp is instantiated for the WMMA backend only")
    if (d, block_m, block_n, stages, causal, stager) not in set(rdna_attn.configs()):
        pytest.skip("not instantiated (LDS budget or restricted stager table)")
    q, k, v = make_qkv(2, sq, sk, 4, 2, d, dtype, seed=1)
    check(q, k, v, causal, backend=backend, stager=stager, stages=stages, block_m=block_m, block_n=block_n)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dtype", list(DTYPES.values()), ids=list(DTYPES))
@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("d", [64, 128])
def test_heuristic_picks(d, causal, dtype, backend):
    """Every default config is instantiated, spill-free, and correct."""
    gfx = rdna_attn.arch()
    cfg = heuristics.pick(gfx, backend, d, dtype, causal)
    assert (d, cfg.block_m, cfg.block_n, cfg.stages, causal, cfg.stager) in set(rdna_attn.configs())
    assert not heuristics.is_spilling(rdna_attn.target_family(gfx), backend, d, cfg, gfx)
    q, k, v = make_qkv(2, 300, 333, 4, 2, d, dtype, seed=3)
    check(q, k, v, causal, backend=backend)  # no overrides: heuristic path


def test_configs_list_all_stagers():
    """configs() reports every stager name, with the documented transposed-V table shape."""
    cfgs = rdna_attn.configs()
    expect = set(heuristics.STAGERS)
    if rdna_attn.target_family(rdna_attn.arch()) != 11:
        expect.discard("transpose_sp")  # gfx11 builds only
    assert {c[5] for c in cfgs} == expect
    assert {c[:4] for c in cfgs if c[5] == "transpose_sp"} <= {(128, 128, 64, 1)}
    assert len(cfgs) == len(set(cfgs))
    for d, br, bc, s, causal, stager in cfgs:
        assert d in (64, 128) and br in (64, 128) and bc in (32, 64) and s in (1, 2)
        if stager.startswith("transpose"):
            # K (D + 8) and transposed V (Bc + 8) tiles per stage must fit the 64 KB budget
            assert s * (bc * (d + 8) + d * (bc + 8)) * 2 <= 64 * 1024
    # every transposed config also exists for both causal values
    for c in cfgs:
        assert (*c[:4], not c[4], c[5]) in set(cfgs)


def test_unknown_stager_is_an_error():
    q, k, v = make_qkv(1, 16, 16, 1, 1, 64, torch.float16)
    with pytest.raises(ValueError, match="stager"):
        rdna_attn.fwd(q, k, v, stager="transposed")
    with pytest.raises(RuntimeError, match="no kernel instantiated"):
        rdna_attn.fwd(q, k, v, stager="transpose", stages=2, block_m=64, block_n=64, backend="simt")


@pytest.mark.parametrize("gfx", ["gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1200", "gfx1201"])
@pytest.mark.parametrize("backend", ["wmma", "simt"])
@pytest.mark.parametrize("dtype", list(DTYPES.values()), ids=list(DTYPES))
@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("d", [64, 128])
def test_heuristic_picks_per_arch(gfx, d, causal, dtype, backend):
    """Pure table check (no GPU work): the pick for any target is not a known spilling config there."""
    cfg = heuristics.pick(gfx, backend, d, dtype, causal)
    assert not heuristics.is_spilling(rdna_attn.target_family(gfx), backend, d, cfg, gfx)
    if gfx == "gfx1102" and backend == "wmma" and d == 128 and causal:
        assert (cfg.block_m, cfg.block_n, cfg.stager) == (128, 32, "direct")  # the arch guard
    if gfx == "gfx1103" and backend == "wmma" and d == 128:
        assert tuple(cfg) == (128, 64, 1, "transpose_pf")  # chip-specific row (heuristics.py, gfx1103 D = 128 paragraph)
    if gfx == "gfx1151" and backend == "wmma" and d == 128:
        assert tuple(cfg) == (128, 64, 1, "transpose_pf")  # chip-specific row (heuristics.py, gfx1151 D = 128 paragraph)


@pytest.mark.parametrize("gfx", ["gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151"])
@pytest.mark.parametrize("dtype", list(DTYPES.values()), ids=list(DTYPES))
@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("d", [64, 128])
def test_heuristic_gfx11_wmma_defaults(gfx, d, causal, dtype):
    """Pinned gfx11 wmma defaults (re-check of the tile table on gfx1100): the transposed-V 128x64 tile for D = 64 and for
    D = 128 (causal and non-causal; no seqlen key). The gfx1102 arch guard keeps causal D = 128 on 128x32 direct;
    gfx1103 D = 128 has its own row (measured on a Radeon 780M): 128x64 transpose_pf, both causal values, and so
    has gfx1151 (measured on a Radeon 8060S); gfx1151 D = 64 and gfx1150
    (unmeasured) keep the shared rows."""
    cfg = heuristics.pick(gfx, "wmma", d, dtype, causal)
    if gfx == "gfx1102" and d == 128 and causal:
        assert tuple(cfg) == (128, 32, 1, "direct")
    elif gfx in ("gfx1103", "gfx1151") and d == 128:
        assert tuple(cfg) == (128, 64, 1, "transpose_pf")
    else:
        assert tuple(cfg) == (128, 64, 1, "transpose")
    # the pick is spill-free on its own target (non-causal D = 128 on gfx1102/3 uses the transposed 128x64 tile)
    assert not heuristics.is_spilling(11, "wmma", d, cfg, gfx)


@pytest.mark.parametrize("gfx", ["gfx1200", "gfx1201"])
@pytest.mark.parametrize("dtype", list(DTYPES.values()), ids=list(DTYPES))
@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("d", [64, 128])
def test_heuristic_gfx12_wmma_defaults(gfx, d, causal, dtype):
    """Pinned gfx12 wmma defaults (measured on one gfx1201, RX 9070 XT; heuristics.py, gfx12 paragraph): 128x64, one
    stage, transposed V: transpose_pf for D = 128 and for non-causal D = 64, plain transpose for causal D = 64. gfx1200
    shares the rows (same ISA family, unmeasured). The picks are spill-free (0 B of scratch in the compiled ISA), and
    gfx12 SIMT keeps the generic 128x64 prefetch tile."""
    cfg = heuristics.pick(gfx, "wmma", d, dtype, causal)
    assert tuple(cfg) == (128, 64, 1, "transpose" if d == 64 and causal else "transpose_pf")
    assert not heuristics.is_spilling(12, "wmma", d, cfg, gfx)
    assert tuple(heuristics.pick(gfx, "simt", d, dtype, causal)) == (128, 64, 1, "prefetch")


SEQ_ARCHS = ["gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1200", "gfx1201"]
SEQ_SK = [None, 1, 1024, 2048, 4095, 4096, 8192, 32768]
SEQ_SQ = [None, 1, 4096, 100000]


@pytest.mark.parametrize("gfx", SEQ_ARCHS)
@pytest.mark.parametrize("backend", ["wmma", "simt"])
@pytest.mark.parametrize("dtype", list(DTYPES.values()), ids=list(DTYPES))
@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("d", [64, 128])
def test_heuristic_sequence_lengths(gfx, d, causal, dtype, backend):
    """Pure table check. Unknown lengths (the pre-existing call form) give the shared default; the only sequence-length
    rule is gfx1103 wmma D = 64 fp16: 128x64 transpose_pf for sk >= 4096 (any sq), else the shared 128x64 transpose.
    Every other target, dtype, D and backend is unaffected by sq / sk."""
    base = heuristics.pick(gfx, backend, d, dtype, causal)
    assert heuristics.pick(gfx, backend, d, dtype, causal, sq=None, sk=None) == base
    for sk in SEQ_SK:
        for sq in SEQ_SQ:
            cfg = heuristics.pick(gfx, backend, d, dtype, causal, sq=sq, sk=sk)
            if (gfx, backend, d, dtype) == ("gfx1103", "wmma", 64, torch.float16) and sk is not None and sk >= 4096:
                assert tuple(cfg) == (128, 64, 1, "transpose_pf"), (sq, sk)
                assert tuple(base) == (128, 64, 1, "transpose")  # unknown or short key length: the shared default
                assert not heuristics.is_spilling(11, "wmma", d, cfg, gfx)
            else:
                assert cfg == base, (sq, sk)


def test_heuristic_gfx1103_d64_threshold():
    """Explicit boundary: fp16 D = 64 on gfx1103 switches at sk = 4096; bf16 and the gfx1100 / gfx1102 rows do not."""
    t, tpf = (128, 64, 1, "transpose"), (128, 64, 1, "transpose_pf")
    for causal in (False, True):
        assert tuple(heuristics.pick("gfx1103", "wmma", 64, torch.float16, causal)) == t
        assert tuple(heuristics.pick("gfx1103", "wmma", 64, torch.float16, causal, sq=8192, sk=2048)) == t
        assert tuple(heuristics.pick("gfx1103", "wmma", 64, torch.float16, causal, sq=4095, sk=4095)) == t
        assert tuple(heuristics.pick("gfx1103", "wmma", 64, torch.float16, causal, sq=4096, sk=4096)) == tpf
        assert tuple(heuristics.pick("gfx1103", "wmma", 64, torch.float16, causal, sk=16384)) == tpf  # sq unknown
        assert tuple(heuristics.pick("gfx1103", "wmma", 64, torch.bfloat16, causal, sq=8192, sk=8192)) == t
        for gfx in ("gfx1100", "gfx1101", "gfx1102", "gfx1150", "gfx1151"):
            assert tuple(heuristics.pick(gfx, "wmma", 64, torch.float16, causal, sq=8192, sk=8192)) == t


def test_seq_guard_semantics(monkeypatch):
    """The SeqGuard conditions (the sk_max / sq_le_sk ones are not used by any active row): a guarded row needs the
    lengths it constrains to be known, else matching falls through to the next row."""
    guarded = heuristics.FwdCfg(128, 64, 1, "transpose_sp")
    rows = [(("gfx1100", 11, "wmma", 128, None, True), guarded, heuristics.SeqGuard(sk_max=16384, sq_le_sk=True)),
            ((None, 11, "wmma", 128, None, None), heuristics._D128_T),
            ((None, None, "simt", None, None, None), heuristics._DEFAULT)]
    monkeypatch.setattr(heuristics, "_ROWS", rows)

    def get(**kw):
        return heuristics.pick("gfx1100", "wmma", 128, torch.float16, True, **kw).stager

    assert get(sq=2048, sk=2048) == "transpose_sp"
    assert get(sq=2048, sk=16384) == "transpose_sp"
    assert get(sq=2048, sk=16385) == "transpose"  # sk > sk_max
    assert get(sq=4096, sk=2048) == "transpose"  # sq > sk
    assert get() == "transpose" and get(sq=2048) == "transpose" and get(sk=2048) == "transpose"  # unknown
    assert heuristics.pick("gfx1100", "wmma", 128, torch.float16, False, sq=2048, sk=2048).stager == "transpose"
    rows[0] = (rows[0][0], guarded, heuristics.SeqGuard(sk_min=100, sk_max=200))
    assert get(sk=100) == get(sk=200) == "transpose_sp" and get(sk=99) == get(sk=201) == "transpose"
    assert get(sq=5000) == "transpose"  # a sk bound needs sk


def test_fwd_passes_sequence_lengths_to_pick(monkeypatch):
    """fwd() calls the heuristic with q.shape[1] / k.shape[1] (checked with a spy; no kernel runs)."""
    seen = {}

    class Stop(Exception):
        pass

    def spy(gfx, backend, d, dtype, causal, sq=None, sk=None):
        seen.update(d=d, causal=causal, sq=sq, sk=sk)
        raise Stop

    monkeypatch.setattr(heuristics, "pick", spy)
    q, k, v = make_qkv(1, 48, 80, 2, 2, 64, torch.float16)
    with pytest.raises(Stop):
        rdna_attn.fwd(q, k, v, causal=True)
    assert seen == {"d": 64, "causal": True, "sq": 48, "sk": 80}


def test_spilling_gfx_is_known_to_the_guard():
    cfg = heuristics.FwdCfg(128, 64, 1, "direct")
    assert heuristics.is_spilling(11, "wmma", 128, cfg, "gfx1102")
    assert not heuristics.is_spilling(11, "wmma", 128, cfg, "gfx1100")


def test_gfx12_spilling_entry_and_picks():
    """64x64 direct at D = 128 spills 8 B on gfx1201 with the build defaults (causal bf16, 2 VGPRs; not a pick); 64x64
    transpose (listed before, 0 B with the current compiler) and the gfx12 wmma picks (128x64 transpose, transpose_pf)
    do not."""
    assert heuristics.is_spilling(12, "wmma", 128, heuristics.FwdCfg(64, 64, 1, "direct"), "gfx1201")
    assert not heuristics.is_spilling(12, "wmma", 128, heuristics.FwdCfg(64, 64, 1, "transpose"), "gfx1201")
    assert not heuristics.is_spilling(11, "wmma", 128, heuristics.FwdCfg(64, 64, 1, "direct"), "gfx1100")
    for stager in ("transpose", "transpose_pf"):
        for d in (64, 128):
            assert not heuristics.is_spilling(12, "wmma", d, heuristics.FwdCfg(128, 64, 1, stager), "gfx1201")


def test_transpose_pf_spill_guard_excludes_gfx1103_and_gfx1151():
    """128x64 transpose_pf D = 128 spills 16 B (causal) on gfx1103 and is its measured-faster pick, and the measured-faster
    gfx1151 pick; it stays a spilling config on the other gfx11 targets (gfx1150 is unmeasured)."""
    cfg = heuristics.FwdCfg(128, 64, 1, "transpose_pf")
    assert not heuristics.is_spilling(11, "wmma", 128, cfg, "gfx1103")
    assert not heuristics.is_spilling(11, "wmma", 128, cfg, "gfx1151")
    for gfx in ("gfx1100", "gfx1101", "gfx1102", "gfx1150"):
        assert heuristics.is_spilling(11, "wmma", 128, cfg, gfx)


def test_accepted_spills_are_picks():
    """Pure table check: every ACCEPTED_SPILLS entry is the default pick on the targets it names (both causal values
    when it says None), and it is not in the SPILLING tables there (so test_heuristic_picks stays meaningful)."""
    targets = ["gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1200", "gfx1201"]
    for prefix, backend, d, causal, key in heuristics.ACCEPTED_SPILLS:
        gfxs = [g for g in targets if g.startswith(prefix)]
        assert gfxs, prefix
        for gfx in gfxs:
            for c in (False, True) if causal is None else (causal,):
                for dtype in DTYPES.values():
                    cfg = heuristics.pick(gfx, backend, d, dtype, c)
                    assert tuple(cfg) == key, (gfx, backend, d, c, dtype)
                    assert heuristics.is_accepted_spill(gfx, backend, d, c, cfg)
                    assert not heuristics.is_spilling(rdna_attn.target_family(gfx), backend, d, cfg, gfx)
    # only the named causal value is accepted for the WMMA entries (the non-causal kernels have no scratch)
    tpf = heuristics.FwdCfg(128, 64, 1, "transpose_pf")
    assert not heuristics.is_accepted_spill("gfx1151", "wmma", 128, False, tpf)
    assert not heuristics.is_accepted_spill("gfx1100", "wmma", 128, True, tpf)


@pytest.mark.parametrize("dtype", list(DTYPES.values()), ids=list(DTYPES))
@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
def test_heuristic_gfx1151_rows(dtype, causal):
    """gfx1151 (Radeon 8060S): D = 128 takes 128x64 transpose_pf for every length (no sequence-length key), D = 64
    keeps the shared 128x64 transpose (transpose_pf within -2..+3%, no consistent sign), the SIMT backend the
    generic prefill tile; gfx1150 and gfx1100 are unchanged. Pure table check."""
    tpf, t = (128, 64, 1, "transpose_pf"), (128, 64, 1, "transpose")
    for sq, sk in [(None, None), (1, 1024), (512, 512), (4096, 4096), (16384, 16384), (32768, 32768), (1, 16384)]:
        assert tuple(heuristics.pick("gfx1151", "wmma", 128, dtype, causal, sq=sq, sk=sk)) == tpf, (sq, sk)
        assert tuple(heuristics.pick("gfx1151", "wmma", 64, dtype, causal, sq=sq, sk=sk)) == t, (sq, sk)
        for gfx in ("gfx1100", "gfx1150"):
            assert tuple(heuristics.pick(gfx, "wmma", 128, dtype, causal, sq=sq, sk=sk)) == t, (gfx, sq, sk)
    for d in (64, 128):
        assert tuple(heuristics.pick("gfx1151", "simt", d, dtype, causal)) == (128, 64, 1, "prefetch")


def test_build_info():
    gfx = rdna_attn.arch()
    assert rdna_attn.ext().target_family() == rdna_attn.target_family(gfx)
    assert rdna_attn.ext().has_wmma() == (rdna_attn.target_family(gfx) in (11, 12))


def test_arch_mismatch_is_an_error(monkeypatch):
    q, k, v = make_qkv(1, 16, 16, 1, 1, 64, torch.float16)
    monkeypatch.setenv("RDNA_ATTN_ARCH", "gfx1200" if GCN_ARCH != "gfx1200" else "gfx1100")
    with pytest.raises(RuntimeError, match="built for"):
        rdna_attn.fwd(q, k, v)


def test_rejects_nonpositive_scale():
    q, k, v = make_qkv(1, 16, 16, 1, 1, 64, torch.float16)
    with pytest.raises(RuntimeError, match="positive"):
        rdna_attn.fwd(q, k, v, softmax_scale=-1.0, backend="simt")


def _qkv64(dtype=torch.float16, sq=16, sk=16, hq=2, hk=2, d=64, b=1):
    return make_qkv(b, sq, sk, hq, hk, d, dtype)


def _strided(shape, strides, dtype=torch.float16, offset=0):
    """A view with explicit strides (elements) into a fresh buffer; offset in elements from an aligned base."""
    n = offset + 1 + sum((s - 1) * st for s, st in zip(shape, strides, strict=True))
    return torch.randn(n, device=DEV, dtype=dtype).as_strided(shape, strides, offset)


def _bad_inputs():
    """(id, (q, k, v) builder, fwd kwargs, exception, message regex) for every input check of fwd / prepare_fwd."""
    def swap(i, t):
        def build():
            qkv = list(_qkv64())
            qkv[i] = t()
            return qkv
        return build
    contiguous = (16 * 2 * 64, 2 * 64, 64, 1)
    return [
        ("q_fp32", lambda: _qkv64(torch.float32), {}, RuntimeError, "q must be fp16 or bf16"),
        ("k_dtype", swap(1, lambda: _qkv64(torch.bfloat16)[1]), {}, RuntimeError, "k must have the dtype of q"),
        ("v_dtype", swap(2, lambda: _qkv64(torch.bfloat16)[2]), {}, RuntimeError, "v must have the dtype of q"),
        # fwd() checks the rank before it reads q.shape (the C++ check is in test_low_level_fwd_checks)
        ("q_3d", swap(0, lambda: _qkv64()[0][0]), {}, ValueError, "q must be a 4-D"),
        ("q_1d", swap(0, lambda: _qkv64()[0].flatten()), {}, ValueError, "q must be a 4-D"),
        ("v_5d", swap(2, lambda: _qkv64()[2][None]), {}, ValueError, "v must be a 4-D"),
        ("k_cpu", swap(1, lambda: _qkv64()[1].cpu()), {}, (RuntimeError, ValueError), "GPU tensor|same device"),
        ("q_last_dim", swap(0, lambda: _strided((1, 16, 2, 64), (16 * 2 * 128, 2 * 128, 128, 2))), {}, RuntimeError,
         "last dim must be contiguous"),
        # heads outermost, so that only the sequence stride (68) is not a multiple of 8
        ("k_seq_stride", swap(1, lambda: _strided((1, 16, 2, 64), (2 * 16 * 68, 68, 16 * 68, 1))), {}, RuntimeError,
         "sequence stride must be a multiple of 8"),
        ("v_base_misaligned", swap(2, lambda: _strided((1, 16, 2, 64), contiguous, offset=4)), {}, RuntimeError,
         "16-byte aligned"),
        ("q_head_stride", swap(0, lambda: _strided((1, 16, 2, 64), (16 * 136, 136, 68, 1))), {}, RuntimeError,
         "batch and head strides"),
        ("k_batch_stride", swap(1, lambda: _strided((2, 16, 2, 64), (16 * 2 * 64 + 4, 2 * 64, 64, 1))), {},
         RuntimeError, "batch and head strides"),
        ("gqa_ratio", lambda: _qkv64(hq=3, hk=2), {}, RuntimeError, "Hq must be a multiple of Hk"),
        ("kv_seqlen", swap(2, lambda: _qkv64(sk=17)[2]), {}, RuntimeError, "k/v shape mismatch"),
        ("kv_batch", swap(1, lambda: _qkv64(b=2)[1]), {}, RuntimeError, "k/v shape mismatch"),
        ("kv_heads", swap(2, lambda: _qkv64(hk=1)[2]), {}, RuntimeError, "k/v shape mismatch"),
        ("head_dim", swap(1, lambda: _qkv64(d=128)[1]), {}, RuntimeError, "head dim mismatch"),
        ("head_dim_96", lambda: _qkv64(d=96), {"backend": "simt"}, RuntimeError, "no kernel instantiated"),
        ("scale_zero", _qkv64, {"softmax_scale": 0.0}, RuntimeError, "positive"),
        ("scale_nan", _qkv64, {"softmax_scale": float("nan")}, RuntimeError, "positive and finite"),
        ("scale_inf", _qkv64, {"softmax_scale": float("inf")}, RuntimeError, "positive and finite"),
        # finite positive doubles whose softmax_scale * log2(e) is 0 or +inf as a float
        ("scale_underflow", _qkv64, {"softmax_scale": 1e-300}, RuntimeError, r"log2\(e\) must be a positive finite"),
        ("scale_overflow", _qkv64, {"softmax_scale": 1e300}, RuntimeError, r"log2\(e\) must be a positive finite"),
        ("backend", _qkv64, {"backend": "cuda"}, (RuntimeError, ValueError), "backend must be"),
        ("wg_order_float", _qkv64, {"wg_order": 2.5}, ValueError, "wg_order"),
        ("wg_order_bool", _qkv64, {"wg_order": True}, ValueError, "wg_order"),
        # 32-bit limits of the kernel, with stride-0 (expanded) views so that nothing large is allocated
        ("batch_2e31", lambda: [t.expand(2**31, -1, -1, -1) for t in _qkv64(b=1)], {}, RuntimeError,
         "fit in 32 bits"),
        ("sk_times_d", lambda: [t.expand(-1, 2**25, -1, -1) if i else t for i, t in enumerate(_qkv64(sk=1))], {},
         RuntimeError, r"seqlen_k \* head_dim"),
        ("workgroups", lambda: [t.expand(64, 2**30 if i == 0 else -1, -1, -1) for i, t in enumerate(_qkv64(sq=1))],
         {}, RuntimeError, "too many workgroups"),
        # sequence (row) stride >= 2^27 elements: one row per view, so the large stride allocates nothing
        ("q_row_stride_2e27", swap(0, lambda: _strided((1, 1, 2, 64), (2**27, 2**27, 64, 1))), {}, RuntimeError,
         r"q: sequence stride must be < 2\^27"),
        ("k_row_stride_2e27", lambda: [_qkv64()[0], *(_strided((1, 1, 2, 64), (128, 2**27 + 8, 64, 1))
                                                     for _ in range(2))], {}, RuntimeError,
         r"k: sequence stride must be < 2\^27"),
        # o is allocated (B, Sq, Hq, D) contiguous: Hq * D = 2^21 * 64 = 2^27 (q expanded over heads, stride 0)
        ("o_row_stride", lambda: [_qkv64(sq=1, hq=1)[0].expand(-1, -1, 2**21, -1), *_qkv64(hk=1)[1:]], {},
         RuntimeError, r"Hq \* head_dim \(the sequence stride of o\)"),
    ]


@pytest.mark.parametrize("case", _bad_inputs(), ids=lambda c: c[0])
def test_input_validation_errors(case):
    """Every input check raises with its message (and launches nothing). The low-level entry rdna_attn.ext().fwd
    (all knobs explicit, no Python-side checks) reports the same C++ messages."""
    _, build, kw, exc, msg = case
    q, k, v = build()
    with pytest.raises(exc, match=msg):
        rdna_attn.fwd(q, k, v, **kw)


def test_low_level_fwd_checks():
    """The C++ checks hold without the Python wrapper (rdna_attn.ext().fwd), incl. the new stride / scale checks."""
    q, k, v = _qkv64()
    ok = (q, k, v, False, None, "simt", "prefetch", 1, 128, 64, -1)
    rdna_attn.ext().fwd(*ok)
    bad_head = _strided((1, 16, 2, 64), (16 * 136, 136, 68, 1))
    with pytest.raises(RuntimeError, match="batch and head strides"):
        rdna_attn.ext().fwd(bad_head, k, v, *ok[3:])
    with pytest.raises(RuntimeError, match="positive and finite"):
        rdna_attn.ext().fwd(q, k, v, False, float("inf"), *ok[5:])
    with pytest.raises(RuntimeError, match=r"log2\(e\) must be a positive finite"):
        rdna_attn.ext().fwd(q, k, v, False, 1e-300, *ok[5:])
    with pytest.raises(RuntimeError, match="q must be a 4-D"):
        rdna_attn.ext().fwd(q[0], k, v, *ok[3:])
    with pytest.raises(RuntimeError, match=r"v: sequence stride must be < 2\^27"):
        rdna_attn.ext().fwd(q, _qkv64(sk=1)[1], _strided((1, 1, 2, 64), (128, 2**27, 64, 1)), *ok[3:])
    with pytest.raises(RuntimeError, match="stager must be one of 'direct', 'prefetch'"):
        rdna_attn.ext().fwd(q, k, v, False, None, "simt", "nope", 1, 128, 64, -1)


def test_zero_strides_and_zero_lengths():
    """Stride 0 (an expanded batch or head) passes the alignment check; empty batch / sequence / heads return empty
    outputs; Sk = 0 gives O = 0 and LSE = +inf (no key visible); Sq != Sk is covered by test_fwd."""
    q, k, v = _qkv64(hq=2, hk=1)
    kx, vx = k.expand(3, -1, -1, -1), v.expand(3, -1, -1, -1)  # batch stride 0
    qx = q.expand(3, -1, -1, -1)
    assert kx.stride(0) == 0
    check(qx, kx, vx, causal=False, backend="simt")
    for b, sq, hq in [(0, 16, 2), (1, 0, 2), (1, 16, 0)]:
        q0, k0, v0 = make_qkv(b, sq, 16, hq, max(hq, 1) if hq else 1, 64, torch.float16)
        o, lse = rdna_attn.fwd(q0, k0, v0, backend="simt")
        assert o.shape == q0.shape and lse.shape == (b, hq, sq)
    for backend in BACKENDS:
        q, k, v = make_qkv(2, 33, 0, 2, 2, 64, torch.float16)
        for causal in (False, True):
            o, lse = rdna_attn.fwd(q, k, v, causal=causal, backend=backend)
            assert torch.equal(o, torch.zeros_like(o)), (backend, causal)
            assert torch.isinf(lse).all() and (lse > 0).all(), (backend, causal)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_device_mismatch_is_an_error():
    q, k, v = _qkv64()
    k1 = k.to("cuda:1")
    with pytest.raises(ValueError, match="same device"):
        rdna_attn.fwd(q, k1, v)
    with pytest.raises(RuntimeError, match="same device"):
        rdna_attn.ext().fwd(q, k1, v, False, None, "simt", "prefetch", 1, 128, 64, -1)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_runs_on_the_device_of_q():
    """q, k, v on device 1 while device 0 is current: the kernel runs on device 1 (device guard + that device's
    stream) and matches the device-0 result bit for bit (same architecture only)."""
    if rdna_attn.device_arch(1) != rdna_attn.arch():
        pytest.skip("device 1 has a different architecture than the build")
    q, k, v = _qkv64(sq=200, sk=300)
    with torch.cuda.device(0):
        o0, lse0 = rdna_attn.fwd(q, k, v, causal=True)
        o1, lse1 = rdna_attn.fwd(q.to("cuda:1"), k.to("cuda:1"), v.to("cuda:1"), causal=True)
    assert o1.device == torch.device("cuda:1") and lse1.device == torch.device("cuda:1")
    torch.cuda.synchronize(1)
    assert torch.equal(o0, o1.to("cuda:0")) and torch.equal(lse0, lse1.to("cuda:0"))

WG_ORDERS = [0, -1, 1, 4, 16, 3]  # legacy, auto, explicit groups (3 does not divide Hq, 16 > Hq for small Hq)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dtype", list(DTYPES.values()), ids=list(DTYPES))
@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("hq,hk", [(4, 4), (4, 1), (32, 8)])
@pytest.mark.parametrize("sq,sk", [(127, 129), (128, 3), (513, 257), (300, 300)])
@pytest.mark.parametrize("wg_order", WG_ORDERS)
def test_wg_order(wg_order, sq, sk, hq, hk, causal, dtype, backend):
    """The workgroup dispatch order is a pure index remap: O and LSE are bit-identical to the legacy
    order (wg_order=0), and correct against the fp32 reference."""
    q, k, v = make_qkv(2, sq, sk, hq, hk, 64 if hq == 4 else 128, dtype, seed=4)
    o, lse = check(q, k, v, causal, backend=backend, wg_order=wg_order)
    o0, lse0 = rdna_attn.fwd(q, k, v, causal=causal, backend=backend, wg_order=0)
    assert torch.equal(o, o0) and torch.equal(lse, lse0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_wg_order_default_is_auto(backend):
    q, k, v = make_qkv(2, 300, 300, 8, 2, 64, torch.float16, seed=5)
    o, lse = rdna_attn.fwd(q, k, v, causal=True, backend=backend)
    for order in (None, -1):
        o1, lse1 = rdna_attn.fwd(q, k, v, causal=True, backend=backend, wg_order=order)
        assert torch.equal(o, o1) and torch.equal(lse, lse1)
    o0, lse0 = rdna_attn.fwd(q, k, v, causal=True, backend=backend, wg_order="legacy")
    assert torch.equal(o, o0) and torch.equal(lse, lse0)


@pytest.mark.parametrize("bad", [-2, -100, "auto", "Legacy"])
def test_invalid_wg_order(bad):
    q, k, v = make_qkv(1, 16, 16, 2, 2, 64, torch.float16)
    with pytest.raises(ValueError, match="wg_order"):
        rdna_attn.fwd(q, k, v, backend="simt", wg_order=bad)
    if isinstance(bad, int):  # the binding checks it too
        with pytest.raises(RuntimeError, match="wg_order"):
            rdna_attn.ext().fwd(q, k, v, False, None, "simt", "direct", 1, 64, 64, bad)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
def test_wg_order_long_sk(backend, causal):
    """Long Sk * D raises the automatic group size (non-causal Sk = 24576, causal Sk = 49152 at D = 128:
    G = 16 of 32 heads); still bit-identical to the legacy order."""
    sk = 49152 if causal else 24576
    q, k, v = make_qkv(1, 256, sk, 32, 32, 128, torch.float16, seed=6)
    o, lse = rdna_attn.fwd(q, k, v, causal=causal, backend=backend)
    o0, lse0 = rdna_attn.fwd(q, k, v, causal=causal, backend=backend, wg_order=0)
    assert torch.equal(o, o0) and torch.equal(lse, lse0)
    assert not o.isnan().any()


@pytest.mark.parametrize("backend", BACKENDS)
def test_fwd_strided_views(backend):
    """q/k/v as views into a packed (B, S, 3, H, D) tensor: non-contiguous batch/seq/head strides."""
    b, s, h, d = 2, 100, 4, 64
    qkv = torch.randn(b, s, 3, h, d, device=DEV, dtype=torch.float16)
    q, k, v = qkv.unbind(2)
    check(q, k, v, causal=True, backend=backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_fwd_fully_masked_rows(backend):
    """Causal with Sk < Sq: the first Sq - Sk rows see no key -> O = 0, LSE = +inf."""
    q, k, v = make_qkv(1, 70, 5, 2, 2, 64, torch.float16)
    o, lse = check(q, k, v, causal=True, backend=backend)
    assert (o[:, :65] == 0).all()
    assert torch.isposinf(lse[:, :, :65]).all() and torch.isfinite(lse[:, :, 65:]).all()


@pytest.mark.parametrize("backend", BACKENDS)
def test_fwd_scale_and_large_logits(backend):
    """Large scale: logits ~ +-100 exercise the max subtraction / rescaling."""
    q, k, v = make_qkv(1, 130, 300, 2, 1, 128, torch.bfloat16)
    check(q, k, v, causal=False, scale=1.0, backend=backend)


@pytest.mark.parametrize("variant", ["col_v", "frag_v"])
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dtype", list(DTYPES.values()), ids=list(DTYPES))
@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("sq,sk,hq,hk", [(65, 65, 4, 4), (127, 129, 4, 2), (128, 3, 2, 1), (200, 700, 4, 1)])
@pytest.mark.parametrize("d", [64, 128])
def test_fwd_stager_variants(d, sq, sk, hq, hk, causal, dtype, backend, variant):
    """Same kernel, non-default operand paths: col_v = V stored transposed in LDS (kLdsMajor<V> = Col),
    frag_v = V delivered as fragments straight from global (Delivery::Fragments, no LDS)."""
    ext = rdna_attn.fwd_variants_ext()
    q, k, v = make_qkv(2, sq, sk, hq, hk, d, dtype, seed=2)
    scale = 1.0 / math.sqrt(d)
    o, lse = ext.fwd_variant(q, k, v, causal, scale, backend, variant)
    o_ref, lse_ref = attention_ref(q, k, v, causal, scale)
    o_pt, _ = attention_ref(q, k, v, causal, scale, upcast=False)
    err = (o.float() - o_ref).abs().max().item()
    err_pt = (o_pt.float() - o_ref).abs().max().item()
    assert err <= 2 * err_pt + 1e-4, f"max err {err:.3e} > 2 x torch {dtype} err {err_pt:.3e}"
    torch.testing.assert_close(lse, lse_ref, atol=1e-3, rtol=1e-4)



# ---- Online softmax edge cases (written for the lazy rescale, RDNA_ATTN_LAZY_RESCALE=1; valid for every build) ----
# Logits are set exactly: q = e0 (unit vector), k[:, :, :, 0] = the wanted raw score per key, scale = 1, so
# S = k[..., 0] exactly. T_RAW = threshold in raw units (T * ln 2; T = this build's threshold, 8 without lazy).
def _lazy_threshold():
    lazy, t, _ = rdna_attn.ext().lazy_config()
    return t if lazy else 8


def _exact_logits(scores, dtype, hq=2, sq=48, d=64, seed=7):
    """q (1, sq, hq, d) = e0, k (1, Sk, 1, d) with k[..., 0] = scores, v random. Returns q, k, v."""
    sk = scores.numel()
    g = torch.Generator(device=DEV).manual_seed(seed)
    q = torch.zeros(1, sq, hq, d, device=DEV, dtype=dtype)
    q[..., 0] = 1
    k = torch.zeros(1, sk, 1, d, device=DEV, dtype=dtype)
    k[0, :, 0, 0] = scores.to(dtype)
    v = torch.randn(1, sk, 1, d, device=DEV, dtype=dtype, generator=g)
    return q, k, v


def _lazy_cases(sk, t_raw):
    j = torch.arange(sk, device=DEV, dtype=torch.float32)
    return {
        "constant": torch.full((sk,), 3.0, device=DEV),
        # every 16 keys the max grows by 2 T: a rescale in every block of every tile size (adversarial)
        "monotone": (j // 16) * 2 * t_raw,
        # attention sink: key 0 dominates (+10 natural-log units)
        "sink": torch.where(j < 1, torch.tensor(10.0, device=DEV), torch.zeros_like(j)),
        # the max exceeds the threshold only in the last key (last block)
        "last": torch.where(j == sk - 1, torch.tensor(1.5 * t_raw, device=DEV), torch.zeros_like(j)),
        # just below the threshold in the last key: P reaches about 2^T without a rescale
        "below": torch.where(j == sk - 1, torch.tensor(0.98 * t_raw, device=DEV), torch.zeros_like(j)),
        # the first key carries the max (first block initializes, later blocks never rescale)
        "first": torch.where(j == 0, torch.tensor(4 * t_raw, device=DEV), torch.zeros_like(j)),
        # slowly growing: + T / 3 per 16 keys (a rescale every few blocks)
        "ramp": (j // 16) * t_raw / 3,
        # huge logits: offsets around 1e4 raw units
        "huge": 1.0e4 + (j % 7),
    }


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dtype", list(DTYPES.values()), ids=list(DTYPES))
@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("case", ["constant", "monotone", "sink", "last", "below", "first", "ramp", "huge"])
@pytest.mark.parametrize("d", [64, 128])
def test_fwd_softmax_edge_cases(d, case, causal, dtype, backend):
    t_raw = _lazy_threshold() * math.log(2.0)
    scores = _lazy_cases(200, t_raw)[case]
    q, k, v = _exact_logits(scores, dtype, d=d)  # k rounds the scores to dtype; the reference uses the same k
    check(q, k, v, causal, scale=1.0, backend=backend)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dtype", list(DTYPES.values()), ids=list(DTYPES))
def test_fwd_masked_prefix_then_jump(dtype, backend):
    """Causal Sk < Sq (rows that see no key: O = 0, LSE = +inf) combined with a large jump of the max in the
    last visible block of the other rows (initialization after -inf rows, then a rescale)."""
    t_raw = _lazy_threshold() * math.log(2.0)
    sk = 70
    scores = torch.zeros(sk, device=DEV)
    scores[64:] = 3 * t_raw
    q, k, v = _exact_logits(scores, dtype, sq=100)
    o, lse = check(q, k, v, causal=True, scale=1.0, backend=backend)
    assert (o[:, :30] == 0).all() and torch.isposinf(lse[:, :, :30]).all()


@pytest.mark.parametrize("stride", [(1 << 24) - 8, (1 << 24) + 8], ids=["fast_2^31-1k", "fallback_2^31+1k"])
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
def test_fwd_huge_kv_row_stride(backend, causal, stride):
    """K/V row stride about 2^24 elements (32 MiB per row), D = 64, Bc = 64: 2^24 - 8 keeps Bc rows just under
    2^31 bytes (K/V copy fast path, RDNA_ATTN_KV_FASTPATH, with 32-bit per-thread offsets up to ~2^31), 2^24 + 8
    just over (the fast path must fall back to 64-bit addressing). O and LSE must be bit-identical to the same
    values stored contiguously (an addressing change never changes the arithmetic). Needs about 9 GB."""
    sk, d = 130, 64
    torch.cuda.empty_cache()  # the previous parametrization's 9 GB may still sit in the caching allocator
    need = 2 * (sk - 1) * stride * 2 + (1 << 30)
    if torch.cuda.mem_get_info()[0] < need:
        pytest.skip("not enough GPU memory for the strided K/V views")
    q, k, v = make_qkv(1, 96, sk, 2, 1, d, torch.float16, seed=8)
    big_k = torch.empty((sk - 1) * stride + d, device=DEV, dtype=torch.float16)
    big_k.as_strided((1, sk, 1, d), (0, stride, d, 1)).copy_(k)
    kk = big_k.as_strided((1, sk, 1, d), (sk * stride, stride, d, 1))
    del big_k
    big_v = torch.empty((sk - 1) * stride + d, device=DEV, dtype=torch.float16)
    big_v.as_strided((1, sk, 1, d), (0, stride, d, 1)).copy_(v)
    vv = big_v.as_strided((1, sk, 1, d), (sk * stride, stride, d, 1))
    o, lse = rdna_attn.fwd(q, kk, vv, causal=causal, backend=backend)
    o0, lse0 = rdna_attn.fwd(q, k, v, causal=causal, backend=backend)
    del kk, vv
    torch.cuda.empty_cache()
    assert torch.equal(o, o0) and torch.equal(lse, lse0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_fwd_largest_row_stride(backend):
    """The largest accepted sequence stride (2^27 - 8 elements, the multiple of 8 below the 2^27 limit of check_qkv)
    for q, k and v at once, two rows each: O and LSE are bit-identical to contiguous inputs. About 0.8 GB."""
    stride, d = (1 << 27) - 8, 64
    torch.cuda.empty_cache()
    if torch.cuda.mem_get_info()[0] < 3 * stride * 2 + (1 << 30):
        pytest.skip("not enough GPU memory for the strided views")
    q, k, v = make_qkv(1, 2, 2, 2, 2, d, torch.float16, seed=9)
    views = []
    for t in (q, k, v):
        big = torch.empty(stride + 2 * d, device=DEV, dtype=torch.float16)
        view = big.as_strided((1, 2, 2, d), (2 * stride, stride, d, 1))
        view.copy_(t)
        views.append(view)
    o, lse = rdna_attn.fwd(*views, backend=backend)
    o0, lse0 = rdna_attn.fwd(q, k, v, backend=backend)
    del views
    torch.cuda.empty_cache()
    assert torch.equal(o, o0) and torch.equal(lse, lse0)


@pytest.mark.parametrize("gfx,default", [("gfx1100", 3), ("gfx1101", 3), ("gfx1102", 3), ("gfx1103", 3),
                                         ("gfx1151", 3), ("gfx1200", 3), ("gfx1201", 3), ("gfx1250", 0),
                                         ("gfx1030", 0)])
def test_kv_fastpath_default_per_target(monkeypatch, gfx, default):
    """The K/V copy fast path defaults to variant 3 for the WMMA backend on gfx11 and gfx12 and is off for SIMT and on
    every other target (gfx1250); an explicit RDNA_ATTN_KV_FASTPATH applies to both backends, and only a non-default (WMMA, SIMT)
    pair gets its own build tag. Pure Python, no build."""
    monkeypatch.delenv("RDNA_ATTN_KV_FASTPATH", raising=False)
    assert rdna_attn.kv_fastpath(gfx) == rdna_attn.kv_fastpath(gfx, "wmma") == rdna_attn.kv_fastpath_default(gfx) == default
    assert rdna_attn.kv_fastpath(gfx, "simt") == rdna_attn.kv_fastpath_default(gfx, "simt") == 0
    assert rdna_attn._build_tag(gfx, False) == gfx  # default: no suffix
    assert rdna_attn._build_tag(gfx, False, kvfast=(default, 0)) == gfx
    for v in (0, 1, 2, 3, 4):
        monkeypatch.setenv("RDNA_ATTN_KV_FASTPATH", str(v))
        assert rdna_attn.kv_fastpath(gfx, "wmma") == rdna_attn.kv_fastpath(gfx, "simt") == v
        tag = rdna_attn._build_tag(gfx, False, kvfast=(v, v))
        assert tag == (gfx if (v, v) == (default, 0) else f"{gfx}_kv{v}")
    monkeypatch.setenv("RDNA_ATTN_KV_FASTPATH", "5")
    with pytest.raises(ValueError, match="RDNA_ATTN_KV_FASTPATH"):
        rdna_attn.kv_fastpath(gfx)


def test_kv_fastpath_matches_env():
    """The built extension reports the values the Python side asked for (WMMA and SIMT)."""
    assert rdna_attn.ext().kv_fastpath() == rdna_attn.kv_fastpath(backend="wmma")
    assert rdna_attn.ext().kv_fastpath_simt() == rdna_attn.kv_fastpath(backend="simt")


@pytest.mark.parametrize("gfx,default", [("gfx1100", 1), ("gfx1101", 1), ("gfx1102", 1), ("gfx1103", 1),
                                         ("gfx1151", 1), ("gfx1200", 1), ("gfx1201", 1), ("gfx1250", 0),
                                         ("gfx1030", 0)])
def test_causal_wave_skip_default_per_target(monkeypatch, gfx, default):
    """The causal wave skip defaults to 1 for the WMMA backend on gfx11 and gfx12 and to 0 for SIMT and on every other
    target (gfx1250);
    an explicit RDNA_ATTN_CAUSAL_WAVE_SKIP applies to both backends, and only a non-default (WMMA, SIMT) pair gets its
    own build tag. Pure Python, no build."""
    monkeypatch.delenv("RDNA_ATTN_CAUSAL_WAVE_SKIP", raising=False)
    assert rdna_attn.causal_wave_skip(gfx) == rdna_attn.causal_wave_skip_default(gfx) == default
    assert rdna_attn.causal_wave_skip(gfx, "simt") == rdna_attn.causal_wave_skip_default(gfx, "simt") == 0
    assert rdna_attn._build_tag(gfx, False, waveskip=(default, 0)) == gfx
    for v in (0, 1):
        monkeypatch.setenv("RDNA_ATTN_CAUSAL_WAVE_SKIP", str(v))
        assert rdna_attn.causal_wave_skip(gfx, "wmma") == rdna_attn.causal_wave_skip(gfx, "simt") == v
        tag = rdna_attn._build_tag(gfx, False, waveskip=(v, v))
        assert tag == (gfx if (v, v) == (default, 0) else f"{gfx}_ws{v}")
    assert rdna_attn._build_tag(gfx, False, kvfast=(1, 1), waveskip=(0, 0)) == f"{gfx}_kv1" + ("_ws0" if default else "")
    monkeypatch.setenv("RDNA_ATTN_CAUSAL_WAVE_SKIP", "2")
    with pytest.raises(ValueError, match="RDNA_ATTN_CAUSAL_WAVE_SKIP"):
        rdna_attn.causal_wave_skip(gfx)


def test_causal_wave_skip_matches_env():
    """The built extension reports the values the Python side asked for (WMMA and SIMT)."""
    assert rdna_attn.ext().causal_wave_skip() == rdna_attn.causal_wave_skip(backend="wmma")
    assert rdna_attn.ext().causal_wave_skip_simt() == rdna_attn.causal_wave_skip(backend="simt")


def _ext_other_wave_skip():
    """The main extension with the causal wave skip flipped for both backends (same other flags): one extra build."""
    a = rdna_attn.arch()
    ws = (1 - rdna_attn.causal_wave_skip(a, "wmma"), 1 - rdna_attn.causal_wave_skip(a, "simt"))
    return rdna_attn._load_ext("main", rdna_attn.MAIN_SOURCES, a, rdna_attn.gfx12_global_tr(), rdna_attn.legacy_pconv(),
                               rdna_attn.lazy_rescale(), rdna_attn.rowsum_rounded(),
                               (rdna_attn.kv_fastpath(a, "wmma"), rdna_attn.kv_fastpath(a, "simt")), ws,
                               rdna_attn.bf16_cvt(), False)


# (sq, sk, hq, hk): square, Sq != Sk both ways (Sq > Sk: masked prefix rows), odd lengths, GQA / MQA, tiny
WAVE_SKIP_SHAPES = [(1, 1, 2, 2), (5, 5, 2, 1), (17, 17, 4, 4), (64, 64, 2, 2), (127, 127, 4, 2), (129, 129, 4, 4),
                    (300, 300, 4, 1), (513, 513, 2, 2), (1024, 1024, 2, 2), (70, 5, 2, 2), (300, 100, 4, 2),
                    (200, 700, 4, 4), (129, 1000, 2, 1), (1000, 129, 2, 2)]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dtype", list(DTYPES.values()), ids=list(DTYPES))
@pytest.mark.parametrize("d", [64, 128])
def test_causal_wave_skip_bit_identical(d, dtype, backend):
    """Causal O and LSE are bit-identical with and without the wave skip, for every instantiated config of the
    backend (all stagers, block sizes and stage counts), on shapes with Sq != Sk, masked prefix rows, odd and tiny
    lengths and GQA."""
    other = _ext_other_wave_skip()
    assert other.causal_wave_skip() != rdna_attn.ext().causal_wave_skip()
    cfgs = sorted({(bm, bn, st, stg) for (dd, bm, bn, st, causal, stg) in rdna_attn.configs()
                   if dd == d and causal and not (stg == "transpose_sp" and backend != "wmma")})
    assert cfgs
    scale = 1.0 / math.sqrt(d)
    for i, (sq, sk, hq, hk) in enumerate(WAVE_SKIP_SHAPES):
        q, k, v = make_qkv(2 if sq <= 300 else 1, sq, sk, hq, hk, d, dtype, seed=i)
        for bm, bn, st, stg in cfgs:
            args = (q, k, v, True, scale, backend, stg, st, bm, bn, -1)
            o0, lse0 = rdna_attn.ext().fwd(*args)
            o1, lse1 = other.fwd(*args)
            assert torch.equal(o0, o1) and torch.equal(lse0, lse1), (sq, sk, hq, hk, bm, bn, st, stg)
    check(q, k, v, causal=True, backend=backend)  # and the default build is still correct


def test_bf16_cvt_env(monkeypatch):
    """RDNA_ATTN_BF16_CVT: unset (or empty) is 1 (the default, tag `_bc1`), 0 restores the compiler's conversion (the plain
    tag), anything else is an error; the tag composes with the other flags. Pure Python."""
    monkeypatch.delenv("RDNA_ATTN_BF16_CVT", raising=False)
    assert rdna_attn.bf16_cvt() == 1
    monkeypatch.setenv("RDNA_ATTN_BF16_CVT", "")
    assert rdna_attn.bf16_cvt() == 1
    monkeypatch.setenv("RDNA_ATTN_BF16_CVT", "0")
    assert rdna_attn.bf16_cvt() == 0
    monkeypatch.setenv("RDNA_ATTN_BF16_CVT", "1")
    assert rdna_attn.bf16_cvt() == 1
    monkeypatch.setenv("RDNA_ATTN_BF16_CVT", "2")
    with pytest.raises(ValueError, match="RDNA_ATTN_BF16_CVT"):
        rdna_attn.bf16_cvt()
    assert rdna_attn._build_tag("gfx1100", False, bf16cvt=0) == "gfx1100"  # the plain tag: the compiler's conversion
    assert rdna_attn._build_tag("gfx1100", False, bf16cvt=1) == "gfx1100_bc1"
    assert rdna_attn._build_tag("gfx1100", False, lazy=(8, False), rowsum=1, kvfast=(0, 0), bf16cvt=1) == "gfx1100_lz8_rs_bc1_kv0"
    assert rdna_attn._build_tag("gfx1100", True, legacy_pc=True, bf16cvt=1) == "gfx1100_gtr_lpc_bc1"


def test_bf16_cvt_matches_env():
    assert rdna_attn.ext().bf16_cvt() == rdna_attn.bf16_cvt()


def _ext_other_bf16_cvt():
    """The main extension with the bf16 P conversion flipped (same other flags): one extra build."""
    a = rdna_attn.arch()
    return rdna_attn._load_ext("main", rdna_attn.MAIN_SOURCES, a, rdna_attn.gfx12_global_tr(), rdna_attn.legacy_pconv(),
                               rdna_attn.lazy_rescale(), rdna_attn.rowsum_rounded(),
                               (rdna_attn.kv_fastpath(a, "wmma"), rdna_attn.kv_fastpath(a, "simt")),
                               (rdna_attn.causal_wave_skip(a, "wmma"), rdna_attn.causal_wave_skip(a, "simt")),
                               1 - rdna_attn.bf16_cvt(), False)


def _bf16_cvt_inputs(d):
    """(name, q, k, v, scale) for the bit-identity check: the test_fwd shapes (masked prefix rows with causal Sq > Sk,
    tails, GQA / MQA), large logits, and the exact-logit softmax edge cases (P up to about 2^T with the lazy rescale)."""
    out = []
    for i, (sq, sk) in enumerate(SEQLENS):
        for hq, hk in HEADS:
            q, k, v = make_qkv(2, sq, sk, hq, hk, d, torch.bfloat16, seed=i)
            out.append((f"s{sq}x{sk}h{hq}/{hk}", q, k, v, 1.0 / math.sqrt(d)))
    q, k, v = make_qkv(1, 130, 300, 2, 1, d, torch.bfloat16, seed=9)
    out.append(("large_logits", q, k, v, 1.0))
    q, k, v = make_qkv(1, 70, 5, 2, 2, d, torch.bfloat16, seed=10)
    out.append(("masked_prefix", q, k, v, 1.0 / math.sqrt(d)))
    t_raw = _lazy_threshold() * math.log(2.0)
    for case, scores in _lazy_cases(200, t_raw).items():
        q, k, v = _exact_logits(scores, torch.bfloat16, d=d)
        out.append((case, q, k, v, 1.0))
    return out


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("d", [64, 128])
def test_bf16_cvt_bit_identical(d, causal, backend):
    """bf16 O and LSE are bit-identical with RDNA_ATTN_BF16_CVT 0 (the compiler's conversion) and 1 (the default; the
    two P conversions agree on every non-NaN value and P is never NaN), for every instantiated config of the backend,
    over the test_fwd shapes and the softmax edge cases; this build's other flags (lazy rescale, rounded row sum, ...)
    apply to both. fp16 is unaffected (checked on one config)."""
    other = _ext_other_bf16_cvt()
    assert other.bf16_cvt() != rdna_attn.ext().bf16_cvt()
    cfgs = sorted({(bm, bn, st, stg) for (dd, bm, bn, st, c, stg) in rdna_attn.configs()
                   if dd == d and c == causal and not (stg == "transpose_sp" and backend != "wmma")})
    assert cfgs
    for name, q, k, v, scale in _bf16_cvt_inputs(d):
        for bm, bn, st, stg in cfgs:
            args = (q, k, v, causal, scale, backend, stg, st, bm, bn, -1)
            o0, lse0 = rdna_attn.ext().fwd(*args)
            o1, lse1 = other.fwd(*args)
            assert torch.equal(o0, o1) and torch.equal(lse0, lse1), (name, bm, bn, st, stg)
    bm, bn, st, stg = cfgs[0]
    q, k, v = make_qkv(2, 300, 333, 4, 2, d, torch.float16, seed=4)
    args = (q, k, v, causal, 1.0 / math.sqrt(d), backend, stg, st, bm, bn, -1)
    assert all(torch.equal(x, y) for x, y in zip(rdna_attn.ext().fwd(*args), other.fwd(*args)))  # fp16: no effect
    q, k, v = make_qkv(2, 300, 333, 4, 2, d, torch.bfloat16, seed=3)
    check(q, k, v, causal, backend=backend)  # and the build under test is still correct


def test_rowsum_rounded_matches_env():
    assert rdna_attn.ext().rowsum_rounded() == rdna_attn.rowsum_rounded()


def test_lazy_config_matches_env():
    lazy, t, stats = rdna_attn.ext().lazy_config()
    cfg = rdna_attn.lazy_rescale()
    assert lazy == (cfg is not None)
    if cfg is not None:
        assert (t, stats) == cfg


# Split-phase stager (transpose_sp, opt-in): the same LDS contents as transpose, only loaded at other points of the
# block, so O and LSE must be bit-identical to transpose on its one tile (D = 128, 128x64, one stage).
SP_SHAPES = [  # b, sq, sk, hq, hk
    (2, 1000, 1000, 8, 2), (1, 77, 77, 4, 4), (2, 513, 513, 8, 1), (1, 300, 1000, 8, 2), (1, 1000, 300, 4, 4),
    (1, 2048, 2048, 4, 4), (3, 129, 191, 6, 3), (1, 1, 65, 2, 1), (1, 64, 64, 2, 2), (1, 4096, 4096, 2, 2),
    (2, 192, 128, 4, 2), (1, 128, 4097, 2, 1),
]


@pytest.mark.parametrize("dtype", list(DTYPES.values()), ids=list(DTYPES))
@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("b,sq,sk,hq,hk", SP_SHAPES)
def test_transpose_sp_bit_identical(b, sq, sk, hq, hk, causal, dtype):
    if "wmma" not in BACKENDS or (128, 128, 64, 1, causal, "transpose_sp") not in set(rdna_attn.configs()):
        pytest.skip("transpose_sp not instantiated in this build")
    q, k, v = make_qkv(b, sq, sk, hq, hk, 128, dtype, seed=sq * 7 + sk)
    kw = {"causal": causal, "backend": "wmma", "stages": 1, "block_m": 128, "block_n": 64}
    o_t, lse_t = rdna_attn.fwd(q, k, v, stager="transpose", **kw)
    o_s, lse_s = rdna_attn.fwd(q, k, v, stager="transpose_sp", **kw)
    assert torch.equal(o_t, o_s)
    assert torch.equal(lse_t, lse_s)
    if sq >= 64 and not rdna_attn.rowsum_rounded():  # (the rounded row sum build has its own LSE tolerance)
        check(q, k, v, causal, stager="transpose_sp", **{k_: v_ for k_, v_ in kw.items() if k_ != "causal"})
