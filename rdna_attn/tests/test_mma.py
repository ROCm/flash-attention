# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Unit tests of the MMA policies (include/rdna_attn/mma/) through debug kernels (src/mma_test.hip).

Every test runs for each backend that can execute on the current GPU. All checks are in *logical*
coordinates, so they hold for any register layout a backend chooses.
"""
import pytest
import torch

import rdna_attn

DEV = "cuda"
GCN_ARCH = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
BACKEND_IDS = {"simt": 0, "wmma_gfx11": 1, "wmma_gfx12": 2}
RUNNABLE = {"simt": True, "wmma_gfx11": GCN_ARCH.startswith("gfx11"), "wmma_gfx12": GCN_ARCH.startswith("gfx12")}


@pytest.fixture(scope="module")
def ext():
    return rdna_attn.mma_test_ext()


@pytest.fixture(scope="module")
def legacy(ext):
    """True if the build uses the legacy gfx11 P conversion (RDNA_ATTN_LEGACY_PCONV=1)."""
    return ext.pconv_legacy()


def _b_line(legacy):
    """gfx11: logical B column held by lanes l and l + 16 (b_line = pi, wmma_gfx11.hpp), as a 16-element index."""
    r = torch.arange(16)
    return r if legacy else 8 * (r & 1) + (r >> 1)


def _col_of(legacy):
    """gfx11: logical column of FragC element i in lane l, as a (32, 8) index tensor."""
    lane = torch.arange(32)[:, None]
    i = torch.arange(8)[None, :]
    h = lane // 16
    return 2 * i + h if legacy else 8 * h + i


@pytest.fixture(params=[torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def dtype(request):
    return request.param


@pytest.fixture(params=list(BACKEND_IDS))
def backend(request):
    if not RUNNABLE[request.param]:
        pytest.skip(f"{request.param} cannot run on {GCN_ARCH}")
    return BACKEND_IDS[request.param]


def _operand_a(K, col, pad, dtype):
    """Logical A (16, K) and the tensor handed to the kernel (row/col-major, padded ld)."""
    if col:
        store = torch.randn(K, 16 + pad, device=DEV).to(dtype)[:, :16]
        return store.t(), store
    store = torch.randn(16, K + pad, device=DEV).to(dtype)[:, :K]
    return store, store


def _operand_b(K, N, col, pad, dtype):
    """Logical B (K, N) and its storage."""
    if col:
        store = torch.randn(N, K + pad, device=DEV).to(dtype)[:, :K]
        return store.t(), store
    store = torch.randn(K, N + pad, device=DEV).to(dtype)[:, :N]
    return store, store


@pytest.mark.parametrize("K,N", [(16, 16), (64, 16), (16, 48), (64, 48)])
@pytest.mark.parametrize("a_col", [False, True])
@pytest.mark.parametrize("b_col", [False, True])
@pytest.mark.parametrize("pad", [0, 8])
@pytest.mark.parametrize("b_global", [False, True], ids=["any", "global"])
def test_gemm(ext, backend, dtype, K, N, a_col, b_col, pad, b_global):
    A, a_store = _operand_a(K, a_col, pad, dtype)
    B, b_store = _operand_b(K, N, b_col, pad, dtype)
    C = torch.empty(16, N, device=DEV)
    ext.gemm(backend, a_store, a_col, b_store, b_col, C, 0, 0, 0, False, b_global)
    torch.testing.assert_close(C, A.float() @ B.float(), atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize(
    "m,k,n",
    [(16, 48, 32), (5, 37, 29), (1, 1, 1), (16, 16, 10), (9, 47, 17), (0, 48, 32), (16, 0, 32)],
)
@pytest.mark.parametrize("a_col", [False, True])
@pytest.mark.parametrize("b_col", [False, True])
@pytest.mark.parametrize("pad", [0, 1])  # pad 1: bounded accesses must not assume alignment
@pytest.mark.parametrize("b_global", [False, True], ids=["any", "global"])
def test_gemm_bounded(ext, backend, dtype, m, k, n, a_col, b_col, pad, b_global):
    K, N, sentinel = 48, 32, 1234.0
    A, a_store = _operand_a(K, a_col, pad, dtype)
    B, b_store = _operand_b(K, N, b_col, pad, dtype)
    # Everything outside the extents is NaN: reading any of it would poison the result.
    A[m:, :] = float("nan")
    A[:, k:] = float("nan")
    B[k:, :] = float("nan")
    B[:, n:] = float("nan")
    C = torch.full((16, N), sentinel, device=DEV)
    ext.gemm(backend, a_store, a_col, b_store, b_col, C, m, k, n, True, b_global)
    ref = torch.full((16, N), sentinel, device=DEV)
    ref[:m, :n] = A[:m, :k].float() @ B[:k, :n].float()
    torch.testing.assert_close(C, ref, atol=1e-3, rtol=1e-3)


def test_coords(ext, backend):
    out, out2 = ext.coords(backend)
    r = torch.arange(16, device=DEV)[:, None]
    torch.testing.assert_close(out, (r * 100 + torch.arange(32, device=DEV)).float(), atol=0, rtol=0)
    torch.testing.assert_close(out2, (r * 100 + torch.arange(16, device=DEV) + 7).float(), atol=0, rtol=0)


@pytest.mark.parametrize("masked", [False, True])
def test_rowops(ext, backend, masked):
    torch.manual_seed(0)
    S = torch.randn(16, 32, device=DEV) * 4
    if masked:  # partially masked rows (as after causal / tail masking), incl. one entire fragment
        S[3, 5:] = float("-inf")
        S[7, :16] = float("-inf")
        S[11, ::3] = float("-inf")
    v = torch.rand(16, device=DEV) + 0.5
    rmax, rsum, rmax1, rmap, scaled, expd = ext.rowops(backend, S.contiguous(), v)
    ref_max = S.amax(1)
    exact = {"atol": 0, "rtol": 0}
    torch.testing.assert_close(rmax, ref_max, **exact)
    torch.testing.assert_close(rmax1, S[:, :16].amax(1), **exact)
    torch.testing.assert_close(rmap, torch.maximum(ref_max, v), **exact)
    torch.testing.assert_close(scaled, S * v[:, None], **exact)
    torch.testing.assert_close(expd, torch.exp2(S - ref_max[:, None]), atol=1e-6, rtol=1e-5)
    if not masked:
        torch.testing.assert_close(rsum, S.sum(1), atol=1e-4, rtol=1e-5)


@pytest.mark.parametrize("case", ["probs", "lazy_range", "zeros_rows", "ties", "subnormal"])
def test_accum_to_operand_a_rowsum(ext, backend, dtype, case):
    """accum_to_operand_a_rowsum: same A fragment as accum_to_operand_a (both k orders), and the row partial
    sums total to init * alpha + the row sums of P *rounded to the input dtype* (RDNA_ATTN_ROWSUM_ROUNDED)."""
    torch.manual_seed(5)
    P = torch.rand(16, 32, device=DEV)
    if case == "lazy_range":  # P up to 2^8 (lazy rescale)
        P = P * 256
    elif case == "zeros_rows":  # masked: whole rows and the second fragment of some rows are exactly 0
        P[3] = 0
        P[7, 16:] = 0
    elif case == "subnormal":  # fp16 subnormal P (2^-24 .. 2^-14): v_dot2 must keep them, as the WMMA does
        P = P * 2.0**-15
    elif case == "ties":  # round-to-nearest-even ties of both types
        P[0, :4] = torch.tensor([1 + 2**-11, 1 + 3 * 2**-11, 1 + 2**-8, 1 + 3 * 2**-8])
    alpha = torch.rand(16, device=DEV) + 0.25
    init = 3.0
    rsum, same = ext.rowsum(backend | (16 if dtype == torch.bfloat16 else 0), P.contiguous(), alpha, init)
    assert same.item() == 1
    Pr = P.to(dtype).double()
    ref = Pr.sum(1)
    init_total = rsum[32:48].double()  # total of fill(init): how many shares a row has is the backend's business
    ref_scaled = (init_total + Pr[:, :16].sum(1)) * alpha.double() + Pr[:, 16:].sum(1)
    atol = 1e-6 * P.abs().max().item()  # scaled: the subnormal case sums values of ~1e-5
    torch.testing.assert_close(rsum[:16].double(), ref_scaled, rtol=4e-6, atol=atol)  # fp32 summation order
    torch.testing.assert_close(rsum[16:32].double(), ref, rtol=4e-6, atol=atol)
    assert (init_total > 0).all()
    # the rounded sum is what is tested: it differs from the fp32 sum for these inputs
    if case != "zeros_rows":
        assert not torch.equal(rsum[16:32].double(), P.double().sum(1))


@pytest.mark.parametrize("which", ["none", "row0", "row7", "row15", "all", "ninf", "ninf_vs_ninf", "ninf_vs_fin"])
def test_row_any(ext, backend, which):
    """row_any (the lazy rescale vote): true iff the predicate holds for some row, the same in every lane."""
    a = torch.zeros(16, device=DEV)
    b = torch.ones(16, device=DEV)
    expect = True
    if which == "none":
        expect = False
    elif which.startswith("row"):
        a[int(which[3:])] = 2.0
    elif which == "all":
        a[:] = 2.0
    elif which == "ninf":  # -inf rows never vote
        a[:] = float("-inf")
        expect = False
    elif which == "ninf_vs_ninf":  # -inf > -inf is false (a row that has seen only masked keys)
        a[:] = float("-inf")
        b[:] = float("-inf")
        expect = False
    elif which == "ninf_vs_fin":  # finite > -inf: first block initializes
        b[:] = float("-inf")
        a[5] = -1e30
        a[[i for i in range(16) if i != 5]] = float("-inf")
    out = ext.rowany(backend, a, b).tolist()
    assert out == [int(expect), int(expect), 1]


@pytest.mark.parametrize("v_col", [False, True], ids=["vrow", "vcol"])
@pytest.mark.parametrize("lds", ["global", "lds", "staged", "staged_pv", "pv"])
@pytest.mark.parametrize("k_valid", [32, 25, 9])  # < 32: bounded V loads, keys >= k_valid never read
def test_accum_to_operand_a(ext, backend, dtype, v_col, lds, k_valid):
    """P (f32 C layout) -> accum_to_operand_a -> O = P·V, V from Row or Col storage, global or LDS (staged: V's
    lines stored in the backend's line order, Lines::Staged loads; pv: V stored in P order (key swap of
    LineOrder::pv_key_xor) and P from accum_to_operand_a<true>), unbounded or bounded."""
    torch.manual_seed(1)
    P = torch.rand(16, 32, device=DEV)  # probabilities-like, rounding to fp16/bf16 matters
    # Exact rounding ties (RNE must round to even, not away): x.5 ulp values for both types.
    P[0, :4] = torch.tensor([1 + 2**-11, 1 + 3 * 2**-11, 1 + 2**-8, 1 + 3 * 2**-8])
    V = torch.randn(32, 32, device=DEV).to(dtype)
    V[k_valid:] = float("nan")  # must never be read by the bounded loads
    store = V.t().contiguous() if v_col else V
    if lds.endswith("pv") and k_valid < 32:
        pytest.skip("P-order V tiles are zero-filled in LDS and read unbounded (stage_concept.hpp kPvKeySwap)")
    mode = {"global": 0, "lds": 0, "staged": 1, "staged_pv": 2, "pv": 3}[lds]
    o_pv, Ph = ext.p_to_a(backend, P, store, v_col, k_valid, lds != "global", mode)
    torch.testing.assert_close(Ph, P.to(dtype), atol=0, rtol=0)  # RNE f32 -> f16/bf16
    ref = P[:, :k_valid].to(dtype).float() @ V[:k_valid].float()
    torch.testing.assert_close(o_pv, ref, atol=1e-3, rtol=1e-3)


@pytest.mark.skipif(not GCN_ARCH.startswith("gfx11"), reason="gfx11 builtin")
def test_gfx11_accum_layout(ext, dtype, legacy):
    """Pins WmmaGfx11's documented register layout: FragC c[i] = C(l % 16, col_of(h, i)) with
    col_of = 8h + i (legacy 2i + h), and accum_to_operand_a's FragA a[k] = P(l % 16, k) in both half-waves."""
    torch.manual_seed(7)
    P = torch.rand(16, 16, device=DEV)
    raw_c, raw_a = ext.gfx11_layout(P, dtype == torch.bfloat16)
    raw_c, raw_a, P = raw_c.cpu(), raw_a.cpu(), P.cpu()
    lane = torch.arange(32)[:, None]
    torch.testing.assert_close(raw_c, P[lane % 16, _col_of(legacy)], atol=0, rtol=0)
    torch.testing.assert_close(raw_a, P.to(dtype)[torch.arange(32) % 16], atol=0, rtol=0)


@pytest.mark.skipif(not GCN_ARCH.startswith("gfx11"), reason="gfx11 builtin")
def test_gfx11_raw_layout(ext):
    """Pins the documented gfx11 WMMA C layout (raw builtin, no operand swap, no pi): lane l, element i
    holds C(2i + l//16, l%16)."""
    raw = ext.gfx11_raw().cpu()
    lane = torch.arange(32)[:, None]
    i = torch.arange(8)[None, :]
    row, col = 2 * i + lane // 16, lane % 16
    torch.testing.assert_close(raw, (16 * row + col).float(), atol=0, rtol=0)


# ---- gfx11 operand replication (RDNA3 ISA 7.9: A/B fragments of lanes 0..15 must also be in 16..31) ----


@pytest.mark.skipif(not GCN_ARCH.startswith("gfx11"), reason="gfx11 builtin")
@pytest.mark.parametrize("lds", [False, True], ids=["global", "lds"])
@pytest.mark.parametrize("a_col", [False, True])
@pytest.mark.parametrize("b_col", [False, True])
@pytest.mark.parametrize("pad", [0, 8])
@pytest.mark.parametrize("staged", [False, True], ids=["logical", "staged"])
def test_gfx11_operand_replication(ext, dtype, a_col, b_col, lds, pad, staged, legacy):
    """Fragments from WmmaGfx11::load_a / load_b: lane l holds A(l % 16, :) and B(:, b_line(l % 16)) in both
    half-waves (replication), b_line = pi (identity in the legacy build). Lines::Staged (B stored in the line order
    in LDS) gives the same registers."""
    if staged and not lds:
        pytest.skip("Lines::Staged is exercised through LDS")
    A, a_store = _operand_a(16, a_col, pad, dtype)
    B, b_store = _operand_b(16, 16, b_col, pad, dtype)
    raw = ext.gfx11_frag_dump(a_store, a_col, b_store, b_col, lds, staged).cpu()

    def as_words(x):
        return x.contiguous().view(torch.int16).view(torch.int32).cpu()

    a_ref = as_words(A)
    b_ref = as_words(B.t()[_b_line(legacy).to(B.device)])  # (16 lanes, 16 k)
    torch.testing.assert_close(raw[16:], raw[:16], atol=0, rtol=0)
    torch.testing.assert_close(raw[:16, :8], a_ref, atol=0, rtol=0)
    torch.testing.assert_close(raw[:16, 8:], b_ref, atol=0, rtol=0)


@pytest.mark.skipif(not GCN_ARCH.startswith("gfx11"), reason="gfx11 builtin")
@pytest.mark.parametrize("mode", [1, 2], ids=["zeroed", "swapped"])
def test_gfx11_missing_replication_changes_result(ext, dtype, mode):
    """Negative control: with lanes 16..31 not replicating lanes 0..15 the WMMA result is wrong, so
    the replication checked in test_gfx11_operand_replication is a real hardware requirement."""
    torch.manual_seed(2)
    A, a_store = _operand_a(16, False, 0, dtype)
    B, b_store = _operand_b(16, 16, True, 0, dtype)
    ref = A.float() @ B.float()
    good = ext.gfx11_upper_half(a_store, False, b_store, True, 0)
    torch.testing.assert_close(good, ref, atol=1e-3, rtol=1e-3)  # mode 0 is the correct GEMM
    bad = ext.gfx11_upper_half(a_store, False, b_store, True, mode)
    assert not torch.allclose(bad, ref, atol=1e-3, rtol=1e-3), "hardware tolerated a non-replicated upper half"


# ---- gfx11 half-wave independence (precondition of the P-conversion scheme, wmma_gfx11.hpp accum_to_operand_a) ----
# In the documented (non-swapped) layout the upper half-wave (lanes 16..31) holds C rows 2i + 1, the lower
# half rows 2i. The P-conversion scheme needs: rows r with r % 2 == h are computed ONLY from lanes
# 16h..16h+15 of A and B. Then permuting k identically in the upper half of both operands (k ^ 8 within the
# 16 k) leaves the product unchanged, and poisoning the lanes a half does not use changes nothing.

ROWS = {0: slice(0, 16, 2), 1: slice(1, 16, 2)}  # C rows computed by half-wave h (documented layout)


def _halfwave_operands(dtype, seed):
    torch.manual_seed(seed)
    A = torch.randn(16, 16, device=DEV).to(dtype)
    B = torch.randn(16, 16, device=DEV).to(dtype)
    return A, B, A.float() @ B.float()


@pytest.mark.skipif(not GCN_ARCH.startswith("gfx11"), reason="gfx11 builtin")
@pytest.mark.parametrize("seed", [3, 4, 5])
def test_gfx11_halfwave_kperm(ext, dtype, seed):
    """Upper half-wave of BOTH operands k-permuted by k ^ 8 (lower half natural): the exact GEMM."""
    A, B, ref = _halfwave_operands(dtype, seed)
    natural = ext.gfx11_halfwave(A, B, False, False, 0)
    torch.testing.assert_close(natural, ref, atol=1e-3, rtol=1e-3)
    both = ext.gfx11_halfwave(A, B, True, True, 0)
    torch.testing.assert_close(both, ref, atol=1e-3, rtol=1e-3)
    # Negative controls: one operand permuted -> the upper half's rows (odd) are wrong, the even rows not.
    for pa, pb in ((True, False), (False, True)):
        one = ext.gfx11_halfwave(A, B, pa, pb, 0)
        torch.testing.assert_close(one[ROWS[0]], ref[ROWS[0]], atol=1e-3, rtol=1e-3)
        assert not torch.allclose(one[ROWS[1]], ref[ROWS[1]], atol=1e-3, rtol=1e-3), (pa, pb)


@pytest.mark.skipif(not GCN_ARCH.startswith("gfx11"), reason="gfx11 builtin")
@pytest.mark.parametrize(
    "nan_mask,clean_half",
    [
        (1 | 2, None),  # A: lower lanes of odd rows + upper lanes of even rows poisoned -> all rows clean
        (4, 1), (8, 0),  # B: one half's lanes poisoned -> only the other half's rows clean
        (16, 1), (32, 0),  # A: one half's lanes poisoned -> only the other half's rows clean
    ],
)
@pytest.mark.parametrize("perm", [False, True], ids=["natural", "kperm"])
def test_gfx11_halfwave_unused_copies(ext, dtype, nan_mask, clean_half, perm):
    """NaN in the copies a half-wave is not supposed to read: its rows stay exact (rows of the half that
    owns the poisoned lanes become NaN, which shows the poison reaches the instruction)."""
    A, B, ref = _halfwave_operands(dtype, 6)
    out = ext.gfx11_halfwave(A, B, perm, perm, nan_mask)
    if clean_half is None:
        torch.testing.assert_close(out, ref, atol=1e-3, rtol=1e-3)
    else:
        torch.testing.assert_close(out[ROWS[clean_half]], ref[ROWS[clean_half]], atol=1e-3, rtol=1e-3)
        assert out[ROWS[1 - clean_half]].isnan().all()
