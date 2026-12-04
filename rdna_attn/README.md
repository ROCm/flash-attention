# rdna_attn: FlashAttention-2 forward kernel for AMD RDNA3, RDNA3.5 and RDNA4

`rdna_attn` is a small HIP implementation of the FlashAttention-2 forward pass for AMD RDNA3, RDNA3.5
and RDNA4 GPUs (wave32, fp16 or bf16 inputs, fp32 accumulation). It has one loop: the FA2 loop is written
once, and everything that differs between architectures or data-movement strategies is a template
parameter behind two small interfaces, the **MMA policy** (matrix-core policy) and the **K/V stager**.
It's built as a torch JIT extension.

## Scope and status

- **In scope:** forward pass only. Standard attention with causal (bottom-right aligned) masking,
  GQA/MQA, `(B, S, H, D)` layout with `D` contiguous, `D` in {64, 128}, fp16 and bf16. Returns the
  output and the natural-log LSE.
- **Out of scope:** backward pass, SplitKV, paged KV, varlen, score/mask modifiers, dropout, softcap.
- **Forward only, on every architecture.** There's no backward pass, including on RDNA3, where the
  ROCm/flash-attention backward pass is also unsupported.
- **Inputs:** fp16 and bf16 only, with fp32 accumulation. There are no FP8, int8 or int4 matrix
  paths, and RDNA3 has no FP8 matrix path. Kernels require wave32.

| Architecture | Backend | Status |
|---|---|---|
| gfx1100 (RDNA3, RX 7000 series) | `wmma` (`WmmaGfx11`), `simt` | Tested on hardware (Radeon Pro W7800). |
| gfx1101, gfx1102 (RDNA3) | `wmma` (`WmmaGfx11`), `simt` | Compile-checked. Not run on hardware. |
| gfx1103 (RDNA3, Radeon 780M iGPU) | `wmma` (`WmmaGfx11`), `simt` | Run on one Radeon 780M iGPU under Windows: `test_mma`, `test_stage` and `test_fwd` passed there (`test_vpath` not run), and its D = 64 and D = 128 default rows were measured there. Not part of the regular hardware validation. |
| gfx1151 (RDNA3.5, AMD Ryzen AI Max+ with Radeon 8060S) | `wmma` (`WmmaGfx11`), `simt` | Validated on hardware for the forward tests on two AMD Ryzen AI Max+ systems (Radeon 8060S). On a system at about 100 W: `test_mma` (915 cases), `test_stage` (1281), `test_fwd` (3659) and `test_vpath` (832) with 0 failures. On a power-limited system (about 54 W sustained): 915, 1281, 3703 and 832 with 0 failures. Because of the different power budgets, absolute TFLOP/s differ (about 0.75x geomean on the 54 W system over 56 prefill cells, mostly the clock). The D = 128 default pick was tuned on the 100 W system; the 54 W system points the same way with smaller gains (see "Default config"). |
| gfx1150 (RDNA3.5) | `wmma` (`WmmaGfx11`), `simt` | Shares the gfx11 backend and family 11 with RDNA3. Untested and unmeasured. |
| gfx12 (RDNA4) | `wmma` (`WmmaGfx12`), `simt` | Validated on hardware for the forward tests on gfx1201 (RX 9070 XT): `test_mma`, `test_stage`, `test_fwd` and `test_vpath` pass with the `wmma` backend, with and without `RDNA_ATTN_GFX12_GLOBAL_TR`, the K/V fast path (`RDNA_ATTN_KV_FASTPATH=3`) and the causal wave skip, and with the default configuration (no `RDNA_ATTN_*` variables). The default picks are tuned on one gfx1201 (RX 9070 XT, power-capped at 304 W; see "Default config"). Not yet validated: gfx1200 (compile-checked, same ISA family and same picks, unmeasured) and the items in "Known limitations". |
| gfx1250 | `simt` only | `stage/tdm.hpp` is a stub. No matrix-core backend yet. |
| RDNA2 and others | `simt` | The scalar-FMA backend runs everywhere wave32 is available. |

Software versions: the measurements, the tuning of the default picks and the register and scratch numbers in this
README and in `heuristics.py` were taken with ROCm 10.1.0 (HIP 7.16). The release was also checked with ROCm 10.2.0
(HIP 7.17) and PyTorch 2.15.0 on the Radeon Pro W7800 (gfx1100): `test_smoke.py` and `test_mma.py` give 916 passed and
481 skipped, and `test_resources.py` 23 passed. Compiled with ROCm 10.2.0 for gfx1100, gfx1151 and gfx1201, the default
picks keep their scratch, LDS and occupancy, and their VGPR counts stay the same or drop by one.

## Quick start

Python (the first call JIT-builds the extension for one architecture; the build is cached under
`build/<gfx>/`):

```python
import torch, rdna_attn

q = torch.randn(2, 1024, 8, 128, device="cuda", dtype=torch.float16)
k = torch.randn(2, 1024, 2, 128, device="cuda", dtype=torch.float16)  # GQA: 8 Q heads, 2 KV heads
v = torch.randn_like(k)
o, lse = rdna_attn.fwd(q, k, v, causal=True)   # o like q; lse (B, Hq, Sq) fp32
```

`fwd(q, k, v, causal=False, softmax_scale=None, backend="wmma", stager=None, stages=None,
block_m=None, block_n=None, wg_order=None)`. `softmax_scale` defaults to `1/sqrt(D)` and must be greater
than 0. `stager`, `stages`, `block_m` and `block_n` default to the pick in `heuristics.py`. `wg_order`
selects the workgroup dispatch order (see "Workgroup dispatch order"); `None` is automatic and the output
doesn't depend on it. Rows that see no key (causal with `Sk < Sq`) return `O = 0` and `LSE = +inf`.
`q`, `k` and `v` must be 4-D GPU tensors on the same device with 16-byte aligned rows. The kernel holds the sequence
strides as 32-bit integers: the sequence stride of `q`, `k` and `v` and `Hq * D` (the sequence stride of the output)
must be below 2^27 elements, so that the 16 rows of a tile span less than 2^31 elements. `fwd` rejects larger values,
a `softmax_scale` whose product with log2(e) is not a positive finite float, and the other sizes the kernel can't
index (see "Workgroup dispatch order").

Environment variables:

| Variable | Effect |
|---|---|
| `RDNA_ATTN_ARCH` | Build target (for example `gfx1100`). Defaults to the current GPU. One architecture per process; `fwd` raises if the tensor's device differs. |
| `RDNA_ATTN_VERBOSE` | Set to any value to show the compiler output of the JIT build. |
| `RDNA_ATTN_GFX12_GLOBAL_TR` | Set to `1` to compile the gfx12 `global_load_tr_b128` B-operand loads (opt-in; the `test_mma`, `test_stage`, `test_fwd` and `test_vpath` tests pass with it on gfx1201; the `global_tr` V paths run 20-25% slower than `transpose` at S = 4096 there). Builds go to `build/<arch>_gtr/`, separate from the default build. |
| `RDNA_ATTN_LEGACY_PCONV` | Set to `1` to compile the previous gfx11 P → A conversion (see "RDNA3 variant") to reproduce the baseline. Builds go to `build/<arch>_lpc/`, separate from the default build. No effect on other targets. |
| `RDNA_ATTN_LAZY_RESCALE` | Set to `1` to compile the lazy output rescale (see "Lazy output rescale"). Off by default (experimental). Builds go to `build/<arch>_lz<T>/`, separate from the default build. |
| `RDNA_ATTN_LAZY_THRESHOLD` | Threshold `T` of the lazy rescale in log2 units, an integer from 0 to 15 (default 8). Only with `RDNA_ATTN_LAZY_RESCALE=1`. |
| `RDNA_ATTN_LAZY_STATS` | Set to `1` (with `RDNA_ATTN_LAZY_RESCALE=1`) to compile debug counters of the rescale decision for measurements (`ext().set_lazy_stats`). Builds go to `build/<arch>_lz<T>s/`. Not for timing. |
| `RDNA_ATTN_ROWSUM_ROUNDED` | Set to `1` to compile the softmax row sum from the rounded P (see "Row sum of the rounded P"). Off by default (experimental). Combines with `RDNA_ATTN_LAZY_RESCALE`. Builds go to `build/<arch>[_lz<T>]_rs/`. |
| `RDNA_ATTN_BF16_CVT` | On (`1`) by default for bf16: the f32 to bf16 conversion of P is a round-to-nearest-even sequence without the NaN path, 5 VALU per pair instead of 13 (see "bf16 conversion"). Set to `0` to restore the compiler's conversion (software on gfx11 and gfx12, which have no convert instruction). O and LSE are bit-identical for every non-NaN input; a NaN input can come out as another NaN, as +-Inf or, for a few payloads (2^16 per sign), as +-0. No effect on fp16, and none on gfx950 and gfx1250 (native conversion). Any other value is an error. Builds go to `build/<arch>[...]_bc1/` for the default and to the plain `build/<arch>[...]/` for `0`. |
| `RDNA_ATTN_KV_FASTPATH` | K/V copy fast path for full blocks (see "K/V copy fast path"). Default: `3` for the `wmma` backend on gfx11 and gfx12, `0` (off) for the `simt` backend and on every other target (gfx1250). An explicit value applies to both backends: `0` turns it off, `1`, `2`, `4` select the other control-flow variants. O and LSE are bit-identical for every value. A non-default setting builds into `build/<arch>[...]_kv<N>/`. |
| `RDNA_ATTN_CAUSAL_WAVE_SKIP` | Causal: a wave skips the math of a KV block that lies entirely right of its diagonal (see "Causal wave skip"). Default: `1` for the `wmma` backend on gfx11 and gfx12, `0` (off) for the `simt` backend and on every other target (gfx1250). An explicit value applies to both backends. O and LSE are bit-identical for both values. A non-default setting builds into `build/<arch>[...]_ws<N>/`. |
| `PYTORCH_ROCM_ARCH` | Set by `rdna_attn` to the build target for the duration of the JIT build; the previous value (or its absence) is restored afterwards, also when the build fails. |

## Architecture

For background on the WMMA and LDS techniques used here, see "Related reading".

### Source layout

| Path | Content |
|---|---|
| `include/rdna_attn/fwd_kernel.hpp` | The FA2 loop (`fwd_kernel`), the KV pipeline (`kv_pipeline`) and the workgroup-to-tile mapping (`decode_workgroup`). |
| `include/rdna_attn/{softmax,mask,config,arch,types}.hpp` | Online softmax, masks, `FwdConfig`, device traits, shared types. |
| `include/rdna_attn/mma/` | MMA policies: `mma_concept.hpp`, `wmma_gfx11.hpp`, `wmma_gfx12.hpp`, `simt.hpp`, `detail/`. |
| `include/rdna_attn/stage/` | Stagers: `stage_concept.hpp`, `direct_lds.hpp`, `transpose_lds.hpp`, `global_tr_fragments.hpp` (experimental V-path stager), `tdm.hpp` (stub), `detail/copy.hpp` (row copy and full-block fast path shared by the LDS stagers). |
| `src/` | Dispatch table (`fwd_dispatch.hpp`), one instantiation file per dtype and backend (`fwd_inst_*.hip`), torch binding (`binding.cpp`, argument checks in `fwd_torch.hpp`), test-only extensions. |
| `rdna_attn/` | `__init__.py` (JIT build, `fwd`) and `heuristics.py` (default configs). |
| `bench/` | `compare_backends.py`: throughput and accuracy against torch SDPA and, optionally, CK and Triton (see "Benchmarking"). `matmul_rate.py`: the sustained fp16 matmul rate of the GPU. `bench_vpath.py`: timing of the experimental V-path stagers (see "Experimental V-path stagers"). |

### The loop

Grid is `(ceil(Sq / Br), Hq, B)`; `decode_workgroup` maps a workgroup to its (query block, head, batch)
tile (see "Workgroup dispatch order"). A workgroup has `Br / 16` waves, and each wave owns 16 query rows
(FA2 Q-split, so there is no cross-wave reduction). All waves of a workgroup share the staged K/V
blocks.

```text
Q (16 x D) -> registers, once
kv_pipeline over blocks j = 0 .. n_blocks-1 (n_blocks shrinks for causal):
    stager makes block j visible in LDS (or as fragments)
    (causal: a wave only stages, without the steps below, blocks entirely right of its diagonal)
    S = Q·Kᵀ            (16 x Bc, fp32)        Mma::mma over D/16 steps per 16 keys
    mask S              (key tail, causal)      only if the block needs it
    online softmax      (softmax.hpp)           m, l per row; O *= alpha
    P = accum_to_operand_a(S)                   fp32 C layout -> InT A operand
    O += P·V                                    Mma::mma over Bc/16 steps per 16 columns of D
O /= l; store O (InT) and LSE (fp32, natural log)
```

`kv_pipeline` always issues K and V of a block in the same commit group. With lookahead `L` (blocks
issued ahead of the one consumed) and `S` LDS buffers per operand:

```text
L = 1 for deferred-write stagers, else S - 1
prologue: issue blocks 0 .. L-1, one commit each
iteration j:
    [L == 0] issue(j); commit
    wait<max(L-1, 0)>           block j is in LDS and visible (includes a workgroup barrier)
    [L >= 1] issue(j+L) into buffer (j+L) % S; commit
    compute on buffer j % S
    [S == 1] __syncthreads()    every wave is done reading the single buffer
```

### Lazy output rescale

With `RDNA_ATTN_LAZY_RESCALE=1` the online softmax (`softmax.hpp`) keeps a per-row reference maximum `m_ref`
instead of the running maximum and rescales `O` and `l` only when it must:

```text
mb = rowmax(S)                                              per row, as before
if any row of the wave has mb > m_ref + T / scale_log2:     wave vote, scalar branch
    m_ref = max(m_ref, mb) for all 16 rows; alpha = exp2((m_ref_old - m_ref) * scale_log2)
    O *= alpha; l *= alpha
P = exp2((S - m_ref) * scale_log2); l += rowsum(P)
```

When no row of a wave moved its maximum by more than `T` (log2 units, `RDNA_ATTN_LAZY_THRESHOLD`, default 8),
the wave skips `alpha`, the 64 (D = 128) or 32 (D = 64) `v_mul` of the `O` rescale and the `l` rescale for that
block. The vote is one `v_cmp` into VCC and an `s_cbranch_vccz`. P is then at most `2^T` instead of 1, which fp16
(max 65504) and bf16 hold for `T <= 15`; `O` and `l` stay in fp32. The LSE uses `m_ref`. Masked rows, the first
block and `exp2(-inf) = 0` behave as before. The result isn't bit-identical to the default build (rounding
differences only). CK uses the same scheme with `T = 8`. The default is off until it's measured;
`RDNA_ATTN_LAZY_RESCALE=0` compiles exactly the default kernel.

### Row sum of the rounded P

With `RDNA_ATTN_ROWSUM_ROUNDED=1` the softmax row sum `l` adds P as rounded to fp16 or bf16, the values that
enter the P·V WMMA, instead of the fp32 P. Numerator and denominator of `O = (P·V) / l` then use the same weights.
This matters with the lazy rescale, where the row's largest P is no longer exactly 1. The sum is fused into the
P conversion (`accum_to_operand_a_rowsum`): one `v_dot2_f32_f16` or `v_dot2_f32_bf16` with a ones operand per
packed pair. Each lane keeps the sum of its own elements. The partial sums are scaled by `alpha` like `O`, and the
two lanes of a row are added once, in the epilogue, so the per-block row-sum `v_add` chain and its `v_permlanex16`
go away. Masked entries are 0 and add nothing. `RDNA_ATTN_ROWSUM_ROUNDED=0` compiles exactly the default kernel.

With bf16 the rounded row sum moves the LSE by more than the test tolerance in some cases: the whole `test_fwd.py` with
`RDNA_ATTN_ROWSUM_ROUNDED=1` has 144 bf16 failures out of 1344 tests on gfx1201, all in the LSE check, with a largest
absolute difference of 1.74e-3 against 1e-3 (fp16: none). O is not affected beyond the usual tolerance. This is one reason
the option stays off by default.

### bf16 conversion

gfx11 and gfx12 have no instruction that converts f32 to bf16, so the compiler's `static_cast<__bf16>` is a software
sequence of 13 VALU instructions per pair of values: two `v_bfe_u32`, two `v_or`, two `v_cmp_u_f32`, two `v_add3_u32`,
two `v_cndmask`, two `v_lshrrev` and one `v_mov_b16`, most of it the NaN test and the quiet-NaN select. P is the output
of `exp2`, so it is always finite and the NaN path never runs. By default the bf16 P is therefore converted by
`detail::pack_bf16x2` (`mma/detail/row_per_lane_pair.hpp`): per value `r = u + 0x7fff + ((u >> 16) & 1)` on the f32 bits
`u` (`v_bfe_u32` and `v_add3_u32`), and one `v_perm_b32` per pair that takes the upper halves of both results, 5 VALU
per pair. `WmmaGfx11` and `Simt` convert through `pack2`, `WmmaGfx12` through the same function, with and without
`RDNA_ATTN_LEGACY_PCONV`. The O store keeps the compiler's conversion: it runs once per tile and O may hold NaN or Inf.

- **Exactness.** An exhaustive check on gfx1100 over all 2^32 f32 patterns, in both halves of a pair,
  gives the same bits as `static_cast` for every non-NaN input (8,556,380,164 of
  8,556,380,164 conversions): normal and denormal values, zeros, +-Inf, and every value that rounds up to Inf. For a
  NaN input the payload is rounded instead of truncated and the quiet bit is not forced, so the result can be another NaN,
  +-Inf, or, for the 2^16 payloads per sign at or above `0x7fff8000`, +-0. `v_exp_f32` quiets a NaN and keeps its payload,
  so this only matters for NaN in Q or K. With the default row sum (`RDNA_ATTN_ROWSUM_ROUNDED=0`) the NaN still reaches
  the fp32 row sum `l`, and the affected row comes out with LSE = +inf and O = NaN, or O = +-0 when the NaN P became +-0
  (with `RDNA_ATTN_BF16_CVT=0`: O = NaN, LSE = +inf). In the tests O and LSE are bit-identical for every instantiated bf16
  config of both backends (`test_bf16_cvt_bit_identical`).
- **NaN with the rounded row sum.** `RDNA_ATTN_BF16_CVT=1` (the default) together with `RDNA_ATTN_ROWSUM_ROUNDED=1`
  (or `2`) can hide a NaN: `l` then sums the converted P, so a NaN P that the conversion turned into +-0 (bits at or
  above `0x7fff8000` or `0xffff8000`) drops out of both `P·V` and `l`. That key is silently ignored, and O and LSE of
  the row are finite, as if the key were masked. With `RDNA_ATTN_ROWSUM_ROUNDED=3` O is finite and LSE is +inf. Other
  NaN payloads stay NaN and propagate as in the default build. Whether a NaN score can carry such a payload depends on
  how the hardware propagates NaN through the WMMA; a bf16 NaN input that reaches P with its payload unchanged has the
  low 16 bits clear and stays NaN.
- **Speed.** The hot loop has 121 to 137 VALU instructions fewer per 64 keys and wave with unchanged spills and occupancy.
  Measured with an interleaved A/B in one process (3 passes): gfx1100 bf16 +6.4% geomean over 12
  cells (+3.2 to +9.7%; D = 64 +6.9 to +9.7%, D = 128 +3.2 to +7.3%), gfx1201 bf16 +9.0% (+6.1 to +13.0%). The fp16 control
  cells read 1.0001, because fp16 does not use the conversion and its ISA is byte-identical to the build with `0`.
- **Build.** The default build goes to `build/<arch>[...]_bc1/`. `RDNA_ATTN_BF16_CVT=0` builds into the plain directory, so a
  build of the compiler's conversion and a build of the new conversion never share a directory. The JIT build always passes
  `-DRDNA_ATTN_BF16_CVT=0` or `=1` itself; the default of the macro in `types.hpp` (1) only matters for a standalone compile.

### K/V copy fast path

For the `wmma` backend on gfx11 and gfx12 (default `RDNA_ATTN_KV_FASTPATH=3`; off for `simt` and on other targets unless set explicitly) the `direct` and `transpose` stagers (and their prefetch flavours) copy a
*full* block, one whose `Bc` keys are all below `seqlen_k`, without the per-element `key < seqlen_k` predicate and
the zero-fill. The address is a wave-uniform 64-bit base (K/V base plus the block and row-step offsets, in SGPRs)
plus a loop-invariant 32-bit per-thread offset, so `global_load_b128` uses the `saddr` form and the copy needs no
per-block VALU address arithmetic. Only the block that contains key `seqlen_k - 1` can be partial; it keeps the
checked copy. The fast path is used only when `Bc` rows of K and V span at most 2^31 bytes, so the per-thread
offset can't overflow. Batch, head and block offsets stay 64-bit. The value selects the control flow:

| Value | Loop shape |
|---|---|
| `1` | Peel: a loop over the full blocks with the fast copy, then at most one checked iteration. |
| `2` | One loop: the stager branches on "block is full" (wave-uniform) before each copy. |
| `3` | A loop over the full blocks, then a checked loop over the rest. |
| `4` | One loop without any checked copy: every block uses the buffer loads, and for the partial last block the descriptor's range (`num_records` = the valid bytes) makes the hardware return 0 for the keys past `seqlen_k`. gfx11 and gfx120x; other targets keep the checked copy for that block. |

Values 1 and 3 duplicate the loop body; pipelines with register prefetch or two stages always use 2.

### Causal wave skip

A causal workgroup visits every KV block up to the diagonal of its last query row, so with `Br = 128` and `Bc = 64`
the upper waves (rows `m0 .. m0 + 15`) also get blocks whose keys all lie right of their diagonal
(`n0 > m0 + 15 + Sk - Sq`): waves 0-3 see the workgroup's last block completely masked. For the `wmma` backend on
gfx11 and gfx12 (default `RDNA_ATTN_CAUSAL_WAVE_SKIP=1`; off for `simt` and on other targets unless set explicitly) a wave
consumes only the blocks up to the diagonal of its own last row (`n_math`, a prefix of the workgroup's `n_blocks`).
`kv_pipeline` splits its main loop (the full-block loop of the K/V fast path) at `n_math` into the usual loop and a
staging-only loop with the same issues, commits, waits and barriers but no MMAs, softmax or P conversion, so the waves
stay in lockstep, the staging, the K/V fast path and the prefetch pipelines are unchanged, and the hot loop gets no
extra branch. The cold checked loop (the partial last block) always consumes, as without the skip. Both choices keep
the register allocation of the default kernels unchanged: a branch inside the loop, or a split of the checked loop
too, made the compiler allocate up to 60 more VGPRs. A fully masked block has `P = 0`, leaves `m`
unchanged and adds `0·V` to `O`, but without the lazy rescale the softmax update still rescales `O` and `l` by
`alpha = exp2(m·scale - off)`, which the contracted FMA makes `1 ± 1 ulp` rather than exactly 1. To stay bit-identical
the staging-only iterations replay that rescale (`OnlineSoftmax::skip_masked`: `O` and `l` times the same `alpha`,
a few VALU ops per row, no score tile); with the lazy rescale an all `-inf` block changes nothing and the replay is
compiled out. O and LSE are bit-identical with and
without the skip for finite inputs (with a non-finite V in a skipped block the unskipped kernel would produce
`0·inf = NaN`). Skipped share of the work: 10 / 5.6 / 2.9 / 1.5 / 0.8% of
the wave-blocks at `S` = 512 / 1k / 2k / 4k / 8k. Measured on a gfx1100 W7800, the causal run time drops by 0.2-4.4%
(fp16 and bf16, D = 64 and 128, S = 512-16384; the gain shrinks with S); on a gfx1201 (RX 9070 XT, power-capped) the gain
is +1-5% on the causal picks.

### FwdConfig

`FwdConfig<Br, Bc, D, InT, AccT, Stages, Causal, EvenM, EvenN, SmemPad>`:

| Parameter | Meaning |
|---|---|
| `Br` | Query rows per workgroup (multiple of 16). |
| `Bc` | Keys per KV block (multiple of 16). |
| `D` | Head dimension (multiple of 16). |
| `InT`, `AccT` | `_Float16` or `__bf16`; `float`. |
| `Stages` | LDS buffers per operand (1 = no LDS double buffering). |
| `Causal` | Bottom-right aligned causal mask. |
| `EvenM`, `EvenN` | Promise that `Sq % Br == 0` or `Sk % Bc == 0`. Not instantiated yet (see open items). |
| `SmemPad` | LDS row padding in elements (bank-conflict relief). |

### MMA policy

A stateless struct of wave-level static functions. Fragments are opaque: nothing outside `mma/`
may index a fragment or know which lane holds which element. All tiles are 16×16×16 and every
function works in logical matrix coordinates. The concept is `mma::MmaPolicy`.

| Operation | Purpose |
|---|---|
| `load_a`, `load_b<Major, Mem>` (plus bounded forms taking an `Extent`) | Load operands from global memory or LDS; tails load as 0. `Mem` is an address-space hint that lets a backend pick special instructions. |
| `mma(c, a, b)`, `fill` | `c += a * b`; set an accumulator. |
| `for_each`, `apply_rows`, `scale_rows` | Element-wise operations with logical `(row, col)` coordinates (masking, `exp2`, rescaling by `alpha`). |
| `row_reduce_max/sum` | Row reductions over one fragment or a strip of fragments; results are replicated in a `RowVec`. |
| `row_fill`, `row_map`, `row_for_each` | `RowVec` algebra (softmax state, LSE). |
| `row_any` | Wave-uniform vote: true in every lane if a predicate holds for any row (the lazy rescale's skip test). |
| `accum_to_operand_a_rowsum`, `RowPartial`, `row_partial_fill/scale/total` | The same conversion, plus each row's sum of the values as rounded to the input type, kept as per-lane shares and reduced across lanes once at the end. |
| `accum_to_operand_a`, `kAccToAScratchBytes` | Convert P from accumulator layout to an A operand; the backend may request per-wave LDS scratch. `accum_to_operand_a<true>` may return a lane-dependent k order that only contracts against a V tile stored with the key swap `LineOrder::pv_key_xor` (stagers with `kPvKeySwap`). |
| `LineOrder`, `load_b<Major, Mem, Lines>` | Which B column (line) each lane holds is the backend's business; `Lines::Staged` tells `load_b` that a tile's lines are stored in `LineOrder` (stagers do this for K and the transposed V), so the load reads lane-linearly. |
| `store_c`, `store_rows` | Write O and LSE. |

Each backend picks the layout that makes these cheap (the WMMA backends compute Cᵀ so a query row
lives in one lane pair). The layout is documented in the backend header only.

### RDNA3 variant

On gfx11 (RDNA3 and RDNA3.5), `WmmaGfx11` in `mma/wmma_gfx11.hpp` issues
`v_wmma_f32_16x16x16_f16` or `v_wmma_f32_16x16x16_bf16`: a 16×16×16 tile with fp16 or bf16 inputs
and fp32 accumulation. The kernel runs in wave32 only; `assert_wave32()` in `arch.hpp` traps
otherwise.

- **Lane replication.** The hardware expects the A and B fragments of lanes 0-15 to be replicated
  in lanes 16-31 (RDNA3 ISA section 7.9). `WmmaGfx11::load_a` and
  `load_b` load one 16-element line per lane from
  `lane % 16` (or line `pi(lane % 16)`, see below), so both half-waves hold the same data. RDNA4 (gfx12)
  removed this requirement.
- **Transposed accumulator.** In the hardware C layout, one row of C is spread over 16 lanes, which
  makes row reductions and per-row rescaling expensive. The A and B operand layouts mirror each
  other, so `mma` swaps the operands and computes Cᵀ. No data moves. Query row `r` then lives in
  lanes `r` and `r + 16`, so a row reduction takes 7 in-lane operations and one `v_permlanex16`, and
  the softmax state is one float per lane.
- **Column permutation and P conversion (store side).** Lane `l` holds B column `pi(l % 16)`, with
  `pi(r) = 8 (r & 1) + (r >> 1)`, so lane `r` holds columns 0-7 and lane `r + 16` columns 8-15 of row `r`
  (`col_of(h, i) = 8h + i`; the O store becomes 16-byte vectors). The permutation is applied where it is
  free: the stagers store K rows (and the d rows of the transposed V) in that order (`mma::PiLines`, a
  per-thread constant row index), so every LDS read keeps the legacy lane-linear address pattern; only the
  strided V gather of `direct` permutes in the read (free for 2-byte loads). Permuting in the read instead
  costs a 2-way LDS bank conflict on every `ds_load_b128` (LDS serves 8 lanes x 16 B per cycle; lines
  `r` and `r + 8` collide for any padding).
  `accum_to_operand_a` packs a lane's 8 values and fetches the partner lane's 4 dwords with 4
  `v_permlanex16`. With a V tile stored in "P order" (the `direct` and `transpose` stagers store the keys
  of V's columns 8-15 of every 16 with their 8-key halves swapped, `kPvKeySwap`) no select is needed: the
  upper half-wave's P is in order `k ^ 8`, which is valid because each half-wave computes its rows only from
  its own 16 lanes of both operands (measured on gfx1100, `tests/test_mma.py::test_gfx11_halfwave_*`).
  Other V paths (fragment delivery) use the natural P order with one select per dword. About 110-120 VALU
  per 64-key block fewer than before. The previous scheme (even/odd columns per lane, a lane-dependent
  select and byte permute after the exchange) is kept behind `RDNA_ATTN_LEGACY_PCONV=1`.
- **LDS budget.** 64 KB per workgroup (`DeviceTraits::kLdsBytes`). The dispatch table drops tile
  configs that don't fit.
- **Default config.** `heuristics.py` picks, on gfx11 `wmma`: 128×64, one stage, the `transpose` stager for
  D = 64 and for D = 128 (causal and non-causal). Tuned with per-shape sweeps on a gfx1100 Radeon Pro W7800 (fp16,
  with a bf16 check). The transposed-V stager beats the best `direct`/`prefetch` config by 3-6% at D = 64
  and by 3-8% for causal D = 128. Non-causal D = 128 was on
  128×32 `direct` until a re-check of the tile table: with the head-group dispatch
  order and the store-side P conversion in, 128×64 `transpose` is 6-9% faster at every measured S = 1024-32768
  (fp16, both passes; bf16 +6%), so no sequence-length key is needed. Pass `stager="direct"` (or
  `"prefetch"`) to reproduce the baseline. On gfx1102, where 128×64 `direct` spilled VGPRs with the legacy
  P conversion, causal D = 128 keeps a guard row with 128×32 `direct` (the transposed 128×64 kernel doesn't spill
  there, but no gfx1102 dGPU was measured); non-causal D = 128 uses the transposed 128×64 tile there too
  (spill-free, unmeasured). gfx1103 has no guard row: on a Radeon 780M iGPU (Windows, 28 paired cells, fp16 and
  bf16, MHA and GQA) forced 128×64 `transpose` beat 128×32 `direct` for causal D = 128 in every cell, by 1.52x
  geomean, so it took the 128×64 `transpose` family row. With the K/V copy fast path, gfx1103 D = 128 (causal and
  non-causal) has its own row: 128×64 one stage `transpose_pf` beats the shared 128×64 `transpose` by 1.53x
  (non-causal) and 1.42x (causal; 3 VGPRs / 16 B spilled, still faster). It is chip-specific: gfx1100 prefers plain
  `transpose` by 2-5%, gfx1102 is unmeasured. D = 64 on gfx1103 depends on the sequence length: for fp16 with
  `Sk >= 4096` the pick is 128×64 `transpose_pf` (+8-46% over `transpose` in every measured cell, S = 4096-8192; the
  threshold is the smallest power of two from which it wins every cell, below it the two are within about ±5%); shorter
  or unknown `Sk` and bf16 keep the shared 128×64 `transpose`. bf16, GQA, `Sq != Sk` and `S > 8192` were not measured
  at D = 64.
  gfx1151 (AMD Ryzen AI Max+ with Radeon 8060S, 20 WGPs, unified memory, 32 MiB last-level cache) has a D = 128 row too (fp16 and
  bf16, causal and non-causal, every `Sk`): 128×64 one stage `transpose_pf` is 6-12% faster than the shared 128×64
  `transpose` at S = 4096-8192 and 11-25% faster in the causal S = 16384-32768 cells. It is flat (within the
  pass-to-pass spread of up to 5-8%) at causal S <= 2048 and for GQA prefill. The non-causal S >= 16384 cells are
  limited by the dispatch order, not by the stager (see "Dispatch-order constants"). D = 64 on gfx1151 stays on
  `transpose`: `transpose_pf` is within -2..+3% there, with a changing sign. The numbers above are from an AMD Ryzen AI
  Max+ system at about 100 W. A power-limited AMD Ryzen AI Max+ system (about 54 W sustained) points the same way with smaller
  gains. In a stager screening (four cells, S = 1024 and 4096) `transpose_pf` is 2.3% to 8.2% faster than `transpose` at D = 128.
  In a sweep of the stager and the head-group size, at the automatic group size (ten cells, fp16, S = 4096-32768, causal and
  non-causal, MHA and GQA 32/8): -4.3% to +7.5%, faster in 8 of 10. The two slower cells are non-causal S = 4096 (-4.3%; the same
  configuration repeats within 13% there) and non-causal S = 16384 (-1.6%). Causal S = 16384 and 32768 gain 4.0% and 4.1%, not
  11-25%. D = 64 on the 54 W system stays within -2.4% to +4.2% (sweep, eight cells) and +1.6% to +4.3% (screening, four cells)
  and stays on `transpose`. These are ranges over cells, with two passes per configuration. gfx1150 is unmeasured and keeps the shared RDNA3 rows. On gfx1151 the
  128×64 `transpose_pf` D = 128 kernel uses 255 VGPRs, no spill and 35840 bytes of LDS (non-causal), or 256 VGPRs for causal, with no scratch in FP16 and 12 bytes of scratch per lane (2 VGPRs spilled) in BF16
  (read from the extension that torch builds on a gfx1151 machine, ROCm 10.1.0 (HIP 7.16); a compile-only build gives 254 VGPRs and 12 bytes for both dtypes; the shared `transpose` kernel uses 209-212 VGPRs and spills nothing). The measured gain is net of that spill.
  On gfx12 `wmma` (tuned on one gfx1201, an RX 9070 XT power-capped at 304 W; fp16, `Sq = Sk`, S = 1024-4096 with
  S = 8192, bf16 and GQA 32/8 checks) the picks are 128×64, one stage, `transpose_pf` for D = 128 and for non-causal D = 64,
  and `transpose` for causal D = 64. They were measured with the K/V fast path 3 and, for causal, the wave skip (both now the gfx12 `wmma` build
  defaults): 72.3 / 69.2 / 71.0 / 67.0 TFLOP/s of the old generic 128×64 `prefetch` default (D = 128 non-causal /
  causal, D = 64 non-causal / causal, S = 4096) become 101.8 / 95.8 / 92.7 / 88.0 (1.31-1.41x), 4.6-19% faster than
  torch SDPA at S = 4096-8192. With both flags off (`RDNA_ATTN_KV_FASTPATH=0`, `RDNA_ATTN_CAUSAL_WAVE_SKIP=0`) the
  picks reach 1.17-1.29x of the old default. The `global_load_tr` stagers are 20-25% slower and stay opt-in. gfx1200 shares
  the rows (same ISA family, unmeasured). None of the picks spills (`heuristics.py`, gfx12 paragraph).

### K/V stager

One object per workgroup handles K and V. Constructor: `S(InT* lds, const KvSource<InT>&)`. The
concept is `stage::KvStager` (and `KvStagerFor<S, Mma>` for operand access).

| Member | Contract |
|---|---|
| `issue<Kv>(blk, stage)` | Start copying block `blk` into buffer `stage`. Called by all threads with uniform arguments. The kernel guarantees a workgroup barrier after the last read of that buffer. |
| `commit()` | Close the current group of issues (can be empty). |
| `wait<N>()` | Block until at most `N` recent groups are in flight, then make the data visible to the whole workgroup. Includes the workgroup barrier. |
| `kDelivery<Kv>` | `Lds`: read with `tile<Kv>(stage)` and `Mma::load_b`. `Fragments`: `fragment<Kv, Mma>(stage, key0, d0)` returns the `FragB` directly (LDS bypass). |
| `kLdsMajor<Kv>` | Storage order in LDS (`Row` = `[Bc][ld]`, `Col` = transposed `[D][ld]`). The kernel derives the load order itself. |
| `kDeferredLdsWrite` (optional) | `issue()` only loads into registers; the LDS write happens in the completing `wait<>`. This allows prefetch with `Stages == 1`. |
| `kStages`, `kLdsBytes` | Buffer count and LDS footprint. |
| `LineOrder`, `kLdsLines<Kv>`, `kPvKeySwap` (optional) | The stagers take the MMA's `LineOrder` as a template argument (the dispatch passes `Mma::LineOrder`). `kLdsLines<Kv> = Lines::Staged`: the operand's lines (K keys, transposed-V d rows) are stored in that order. `kPvKeySwap`: V is stored in P order (see "RDNA3 variant"). `KvStagerFor` checks that the orders match. |

Tail rows (keys at or beyond `seqlen_k`) are zero-filled, so masked scores stay finite and `V` rows
contribute exactly 0. Completion is in commit order, so a TDM stager can map `wait<N>` to
`s_wait_tensorcnt(2N)`.

Provided stagers, selected with the `stager` argument of `fwd` (`heuristics.STAGERS`):

| `stager` | Class | Notes |
|---|---|---|
| `direct` | `DirectLds` | Synchronous global→register→LDS copy. V is stored `[Bc][D + 8]` and read with strided 2-byte LDS loads. The reference baseline. |
| `prefetch` | `DirectLdsRegPrefetch` | Issues block `j+1` into registers during block `j`. |
| `transpose` | `TransposeLds` | V is stored transposed (`[D][Bc + 8]`, `kLdsMajor<V> = Col`) through an 8×8 register transpose, so the P·V B operand is read with `ds_load_b128`. The default for D = 64 and D = 128 on gfx11 `wmma` and for causal D = 64 on gfx12 `wmma`. |
| `transpose_pf` | `TransposeLdsRegPrefetch` | `transpose` with register prefetch (4 K + 32 V VGPRs per thread in flight). The D = 128 default on gfx1103 and gfx12, and the non-causal D = 64 default on gfx12. |
| `transpose_sp` | `TransposeLdsSplit` | `transpose` with the split-phase schedule (`kv_pipeline`, `kSplitPhase`): K of block j+1 is loaded during the softmax and P·V of block j and stored at the next top barrier, V of block j is loaded during S = Q·Kᵀ and stored at a mid-block barrier (two barriers per block, one LDS stage). V is copied in half-groups (4 keys × 8 d per thread, every thread) so that 16 VGPRs of V are in flight; `__builtin_amdgcn_sched_barrier` keeps the load issue points (the scheduler otherwise sinks them to the end of S). gfx11 WMMA, D = 128, 128×64, one stage only; opt-in, never a default. Bit-identical to `transpose`. |

The transposed-V stagers are instantiated for a subset of tiles to keep the JIT build short:
`transpose` on every one-stage tile plus D = 64, Br = 128 with two stages; `transpose_pf` on one-stage
Br = 128 tiles; `transpose_sp` on D = 128, 128×64, one stage, gfx11 builds, WMMA backend only. `rdna_attn.configs()` lists exactly what exists. The separate `fwd_vpath` extension
(see below) is unchanged and still covers the other V-path stagers.

### Heuristics

`rdna_attn/heuristics.py` holds the default `(block_m, block_n, stages, stager)` per
`(gfx prefix, family, backend, D, dtype, causal)`. Rows match top to bottom; `None` matches anything, and the
gfx prefix (for example `gfx1102`) lets a row apply to specific targets only. The
instantiated set is the table in `src/fwd_dispatch.hpp` (`rdna_attn.configs()`). `SPILLING` and `SPILLING_GFX` (per
target) list instantiated configs that use scratch (spill VGPRs) and are never picked by default; `ACCEPTED_SPILLS` lists
the few default picks that use scratch anyway.
`pick(gfx, backend, d, dtype, causal, sq=None, sk=None)` also takes the query and key lengths (`fwd` passes
`q.shape[1]` and `k.shape[1]`). A row may carry a `SeqGuard(sk_min, sk_max, sq_le_sk)` and is then used only when the
lengths it constrains are known and satisfy it; otherwise matching falls through to the unguarded rows, so unknown
lengths (and every call that does not pass them) keep the shared default. One guarded row is active (the gfx1103 D = 64
fp16 row above). Understood but not active, kept as comments in `heuristics.py`: `transpose_sp` for gfx1100 / gfx1101
D = 128 causal with `Sq <= Sk` and `Sk <= 16384` (+4.65% on average, -4.5% worst case; it stays opt-in) and, for
non-causal D = 128, only for `Sk <= 12288`. The module docstring lists
measured VGPR counts. `rdna_attn.ext().kernel_resources(dtype, backend, d, block_m, block_n, stages, causal, stager)`
returns `(vgprs, scratch bytes, max threads)` of any instantiated kernel without launching it (`FwdArgs::query`), and
`tests/test_resources.py` pins the picks to no scratch and the D = 128 128×64 picks to at most 240 VGPRs on
gfx1100, gfx1101, gfx1200 and gfx1201: at 241 the tile loses its third resident workgroup.

### Workgroup dispatch order

The grid shape stays `(ceil(Sq / Br), Hq, B)`, but the hardware dispatches workgroups with `x` fastest,
and `decode_workgroup` (in `fwd_kernel.hpp`, a few integer divisions per workgroup) remaps that linear
position to a tile. The `wg_order` argument of `fwd` selects the mapping:

| `wg_order` | Order |
|---|---|
| `None` or `-1` (default) | Automatic head-group order, rule below. |
| `0` or `"legacy"` | The previous order: query blocks fastest, then heads, then batch. |
| `G >= 1` | Head groups of `G` query heads (clamped to `Hq`; the last group can be smaller). |

In a head-group order the `G` heads of a group are dispatched fastest, then the query blocks, then the next
group, then the batch. The automatic rule is:

- `G` counts KV heads (`G * Hq / Hk` query heads, clamped to `Hq`), with
  `G = max(8, next power of two of Sk * D / 2^18)` for non-causal and `Sk * D / 2^19` for causal.
- gfx1151 only: non-causal `Sk >= 16384` starts from `G = 16` instead of 8 (measured on a Radeon 8060S with
  16 heads. On an AMD Ryzen AI Max+ system at about 100 W, in a sweep of the stager and the head-group size: D = 64 at
  S = 16384 and 32768 runs 11% and 51% faster, D = 128 at S = 16384 17% faster. On a power-limited AMD Ryzen AI Max+ system
  (about 54 W sustained), in a paired, interleaved comparison (3 interleaved repetitions of 3 passes, shipped default against
  explicit `G = 8`): D = 64 at S = 16384 3.0%, D = 64 at S = 32768 13.3%, D = 128 at S = 16384 16.6% faster. For D = 64 at
  S = 16384 the gain is smaller there than on the 100 W system (1.030 against 1.11). No cell was measurably slower with the rule (the six control cells are within 0.999-1.004 of their explicit
  twin), and the output of every explicit order is bit-identical to the default order (36 of 36 comparisons).)
- Causal: the heaviest (last) query block of a group is dispatched first.

The reason is the L2 hit rate. With the legacy order every workgroup that's resident at the same time works
on the same head, so they read K/V rows at the same addresses of one head. At long `Sk` and row strides
that are multiples of 2-4 KiB (`H * D * 2` bytes, for example H = 16 with D = 128 or D = 64)
the hit rate collapses: on a W7800 (gfx1100), non-causal D = 128, H = 16, S = 16384 runs at about 19 TFLOPs
with the legacy order and about 49 with the automatic one (D = 128 S = 32768: 9 vs 47; causal 26 vs 51).
For `Sk * D` below 2^18 and short sequences the gain is a few percent, and D = 64 non-causal at
S = 2048-8192 loses 0.4-2%. The constants are empirical and measured on gfx1100 only; `wg_order` is the
override for parts that need another group size.

The order is a pure index remap: O and LSE are bit-identical for every `wg_order`, and `wg_order=0`
reproduces the previous behavior (use it as the baseline in benchmarks). Code that assumes `blockIdx.x` is
the query block (tile schedulers, a split-KV combine) must go through `decode_workgroup`. The decode assumes
`nq * Hq * B < 2^31` and `Sk * D < 2^31`; `prepare_fwd` (`src/fwd_torch.hpp`) rejects larger inputs.

### Experimental V-path stagers

`stage/global_tr_fragments.hpp` (V delivered as fragments straight from global memory) and the
variant kernels and benchmark of the V-path study are experimental. They're built as separate
extensions and aren't used by `rdna_attn.fwd`. Their tests live in `tests/test_vpath.py`.
`stage/transpose_lds.hpp` is also wired into `rdna_attn.fwd` as the `transpose` and `transpose_pf`
stagers (see "K/V stager").

## Extension guides

### Add an MMA backend for a new architecture

1. Add `include/rdna_attn/mma/<name>.hpp` with a policy struct that satisfies `mma::MmaPolicy`
   (copy the structure of `wmma_gfx12.hpp`). Keep all lane and register-layout knowledge in this
   file or `mma/detail/`. End the file with `static_assert(MmaPolicy<...>)` for each dtype.
2. Register it: include the header and add the `WmmaPolicy` alias plus `RDNA_ATTN_FWD_EXTERN` lines in
   `src/fwd_dispatch.hpp`.
3. Add the target family: `target_family()` in `rdna_attn/__init__.py`, `built_target_family()` in `src/fwd_api.hpp` and
   the `Arch` / `kDeviceArch` / `ArchTraits` bits in `arch.hpp`.
4. Add instantiation files `src/fwd_inst_<dtype>_<backend>.hip`, and list them in `MAIN_SOURCES`.
5. Add rows to `heuristics.py` and check spills (VGPR counts from the ISA metadata).
6. Extend tests: `BACKEND_IDS` in `tests/test_mma.py`, `BACKENDS` in `tests/test_fwd.py`.

### Add a stager (including TDM for gfx1250 and fragment-delivery stagers)

1. Add `include/rdna_attn/stage/<name>.hpp` implementing the `KvStager` members above. End with a
   `static_assert(KvStager<...>)` on a few representative configs.
2. **TDM (gfx1250):** fill in `stage/tdm.hpp` following the mapping in its header comment: one
   elected lane builds the descriptor in `issue`, `commit` is a no-op, `wait<N>` is
   `s_wait_tensorcnt(2N)` plus a workgroup barrier, and `tile<Kv>` matches `DirectLds`. The
   descriptor bit layout is not verified and needs gfx1250 hardware. A gfx1250 matrix-core backend
   is also needed, because `target_family()` currently maps gfx1250 to SIMT only.
3. **Fragment delivery:** set `kDelivery<Kv> = Delivery::Fragments` and implement
   `fragment<Kv, Mma>`. It may call Mma loads (for example `load_b<Row, Mem::Global>`) but the
   kernel must stay unchanged. `issue`, `commit` and `wait` can be no-ops or prefetch into registers.
4. Wire it into the dispatch: add a `StagerId` value and name in `src/fwd_api.hpp` (`kStagerNames`
   is what `binding.cpp` and `configs()` use), a branch in `MainStager` and a rule in `enabled()` in
   `src/fwd_dispatch.hpp` (which tiles are instantiated), and the name in `heuristics.STAGERS`.
5. Extend tests: `tests/test_stage.py` (copy and tails against a reference) and the `stager`
   parameter in `tests/test_fwd.py`.

### Add a kernel variant or config

1. Add a `TileCfg {d, br, bc, stages}` row to `kTiles` in `src/fwd_dispatch.hpp`. Configs that
   exceed the LDS budget are dropped automatically (per stager: the transposed-V stagers need a
   `[D][Bc + 8]` V tile instead of `[Bc][D + 8]`); `enabled()` restricts the transposed-V stagers.
2. Build and read the VGPR and spill counts. If it spills, add it to `SPILLING` in `heuristics.py`.
3. Add or change a row in `heuristics.py` to make it a default.
4. Add it to `BLOCK_CONFIGS` in `tests/test_fwd.py`. `test_heuristic_picks` checks that every default
   is instantiated, spill-free and correct.

### Add a dtype

1. Add the type to `FwdConfig`'s `static_assert` and the backends' `static_assert(MmaPolicy<...>)`
   lines.
2. Add `fwd_inst_<dtype>_<backend>.hip` for each backend, `RDNA_ATTN_FWD_EXTERN` lines, the `DType` enum
   (`src/fwd_api.hpp`), `fwd_dispatch` (`src/fwd_api.hip`), `dtype_of` and the dtype checks in
   `src/fwd_torch.hpp`, and the files in `MAIN_SOURCES`.
3. Extend the converts in each backend (`accum_to_operand_a`, `store_c`) and `DTYPES` / `ATOL` in
   `tests/test_fwd.py`.

## Testing

Run everything with `pytest tests` on a machine with a supported GPU (`tests/test_api.py` and all but one test of
`tests/test_bench.py` also run without a GPU). The two-pass fake-tensor workflow of the main repository doesn't apply: these
kernels are built with the torch JIT and tests need a real GPU.

| File | Covers |
|---|---|
| `tests/test_mma.py` | Each MMA backend in isolation: GEMM (all major/padding/`Mem` combinations, bounded tails), logical coordinates, row operations and the `row_any` vote, `accum_to_operand_a` (natural and P-order V, `Lines::Staged` loads), gfx11 raw and register layouts, and the gfx11 half-wave independence the P conversion relies on. |
| `tests/test_stage.py` | Stagers: K/V copy into LDS across `Bc`, `D`, `Stages`, tails and thread counts, natural and in the gfx11 line / P order. |
| `tests/test_fwd.py` | End-to-end forward against an fp32 reference: sequence lengths and tails, GQA/MQA, causal, block configs, heuristic picks, strided views, fully masked rows, large logits, softmax edge cases for the lazy rescale (exact logits: constant, monotone, sink, threshold boundaries, huge offsets), error handling (every input check of `prepare_fwd` and `fwd`, zero-length inputs, device placement with two GPUs), and `wg_order` (every order bit-identical to the legacy order, long `Sk`, invalid values). |
| `tests/test_vpath.py` | The experimental V-path stagers (see above). |
| `tests/test_resources.py` | Register and scratch budget of the default picks and of `transpose_sp` (gfx11 and gfx12 targets): no scratch unless the config is in the spill tables or in `ACCEPTED_SPILLS`, and at most 240 VGPRs for the D = 128 128×64 one-stage kernels on gfx1100, gfx1101, gfx1200 and gfx1201 (6 waves per SIMD). Uses `rdna_attn.ext().kernel_resources()`, a `hipFuncGetAttributes` query that launches nothing. Run on gfx11 hardware; not yet run on gfx12. |
| `tests/test_smoke.py` | The main extension builds, loads and reports its kernel table. |
| `tests/test_bench.py` | `bench/compare_backends.py`: the cell sets (the 59 cells), the FLOP count, the CSV writer and `--append` merge, the argument checks (no GPU needed), and one small cell through the whole driver (skipped without a GPU). |

`test_fwd.py` and `test_vpath.py` run the `wmma` backend on gfx11 and gfx12 targets and `simt` everywhere.

Accuracy criterion (as in the main flash-attention repository): the maximum error of the kernel
against an fp32 reference must be at most 2× the error of plain PyTorch attention computed in the
input dtype (plus a small absolute slack), and within a dtype-scaled absolute tolerance. LSE is
compared with `atol=1e-3`.

## Benchmarking

`bench/compare_backends.py` measures the throughput and the accuracy of `rdna_attn.fwd` with its default picks
("ours") against torch SDPA and, if you enable them, CK and Triton through flash-attn. Run it from the `rdna_attn`
directory. `HIP_VISIBLE_DEVICES` selects the GPU.

```bash
python bench/compare_backends.py                               # ours and SDPA, the 10 standard cells, 2 passes
python bench/compare_backends.py --set std bf16 --csv out.csv  # two sets; a CSV row per cell, implementation, pass
python bench/compare_backends.py --set all --list              # print the 59 cells without running them
```

Options: `--set` (`std`, `bf16`, `batch`, `long`, `infer`, `all`), `--cell TAG ...` (only these cells; the tags are
printed by `--list`), `--impl` (default `ours sdpa`), `--passes` (default 2), `--warmup`, `--iters`, `--seconds`
(timing per process), `--csv`, `--append`, and `--telemetry`.

| Set | Cells |
|---|---|
| `std` | fp16, D = 64 and 128, S = 1024 and 4096, full and causal, plus bf16 D = 128 S = 4096 full and causal; B = 16384 / S, 16 heads (10 cells). |
| `bf16` | bf16, D = 64 and 128, S = 1024, 4096 and 16384, full and causal, B = 16384 / S (12 cells; the 2 that are also in `std` run once). |
| `batch` | fp16, S = 4096, D = 64 and 128, full and causal, B = 1, 2, 8 and 16 (16 cells). |
| `long` | fp16, B = 1, S = 8192, 16384 and 32768 with 16 heads and S = 16384 with GQA 32/8, D = 64 and 128, full and causal (16 cells). |
| `infer` | fp16, B = 1, GQA 32/8, D = 128: causal prefill at S = 512 to 4096 and decode (Sq = 1) at Sk = 1024, 4096 and 16384 (7 cells). |

Together the sets have 59 distinct cells. What the script does:

- Every implementation runs in its own process, one process per cell, implementation, and pass. Per cell, a
  separate process computes an fp32 reference of batch 0 (all query heads if Sq · Sk ≤ 4096², else the first two).
- The inputs are `torch.randn` in float32 from a CPU generator seeded with 0, cast to the dtype on the CPU and
  copied to the GPU, so all processes and GPUs see the same inputs.
- Pass 1 visits the cells in order, pass 2 in reverse order. Within a cell, SDPA runs first and last (a drift
  anchor: both readings should agree), and the other implementations run in between, in reverse order in pass 2.
- Timing: first one second of 1 GiB device-to-device copies, so that the power management raises the memory
  clock from its idle level (without it, SDPA ran 2 to 6 times slower in some processes on a Radeon PRO W7800 because
  the memory clock stayed at idle). Then warmup calls, and calls timed one by one with `torch.cuda` events and a
  `torch.cuda.synchronize()` after every 10 calls, for at least 40 calls and 1.5 seconds (10 calls for cells with
  B · Hq · Sq · Sk above 2³⁰). The result is the median call time. TFLOPs = 4 · B · Hq · Sq · Sk · D / time,
  halved for causal.
- Accuracy (first pass): the maximum absolute error of O and of the natural-log LSE against the reference. SDPA
  returns no LSE.
- The table at the end gives, per cell and implementation, the median over the passes (for SDPA, over both readings
  of every pass), the maximum errors, and the ratio of ours to each other implementation.
- `--telemetry` reads the shader clock and the board power of the GPU from sysfs (amdgpu hwmon `freq1_input` and
  `power1_average`, or the active `pp_dpm_sclk` level) every 0.1 s and fills the `sclk_MHz`, `power_W`, `TF_per_GHz`
  and `TF_per_W` columns of the CSV with the means over each timed region. Columns the machine doesn't expose stay
  empty.

What it doesn't do: it doesn't check that the GPU is idle before a run, doesn't detect other processes on the GPU,
doesn't wait between passes, and doesn't control clocks or power. Expect a few percent of variation between runs, more
on power-limited GPUs. The numbers can differ slightly from the published comparison, which came from a larger internal
harness with the same protocol plus the checks listed above.
It measures the kernel as configured: it prints a warning if an `RDNA_ATTN_*` variable is set, because then `ours` is not the
shipped default.

**CK and Triton.** The CK and Triton code paths are in the file but commented out, between the `# >>>` and `# <<<`
lines, so that the default run needs no flash-attn. CK and Triton come from two different flash-attn builds, so each
needs its own Python environment (venv) with PyTorch for ROCm and flash-attn built with that backend; ours and SDPA
run in the main venv. Uncomment the block, then run the script once in each venv and collect the rows in one CSV:

```bash
python bench/compare_backends.py --set std --csv out.csv                         # main venv: ours and SDPA
python bench/compare_backends.py --set std --csv out.csv --append --impl ck      # CK venv
python bench/compare_backends.py --set std --csv out.csv --append --impl triton  # Triton venv
```

The script sets `FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE` for the Triton workers and removes it for the CK workers
(flash-attn reads it at import time to choose its backend); no other variable is needed. A worker fails if flash-attn
loaded the other backend. With `--append`, the table covers all rows of the CSV, so it shows the ratios of ours to CK
and Triton once all three runs are in.

`bench/matmul_rate.py` runs a fp16 8192 × 8192 × 8192 `torch.mm` for 150 seconds (`--seconds`) in 10-second
windows (`--window`) and prints the burst rate (the first window), the sustained rate (the median of the windows of
the last 60 seconds), and, if sysfs shows them, the median shader clock and board power of those windows. The
sustained rate, not the nominal peak, is the reference for a power-limited GPU (see "Known limitations and open
items"). It is not a hardware limit: other GEMM implementations and higher power limits reach more. Start it on an idle GPU.

## Known limitations and open items

- **No `EvenM` / `EvenN` fast paths.** The flags exist in `FwdConfig` but aren't instantiated, so
  Q/O and KV tails are always predicated.
- **Spilling configs.** `SPILLING` (per family) and `SPILLING_GFX` (per target) in `heuristics.py` list every compiled
  config that uses scratch with the build defaults and is never picked by default (for example D = 128, 64×64 tiles,
  one stage, `prefetch`); they are measured from the compiler's resource remarks (ROCm 10.1.0, HIP 7.16) on gfx1100, gfx1101,
  gfx1102, gfx1103, gfx1150, gfx1151, gfx1200 and gfx1201. Three default picks use scratch and are listed in `ACCEPTED_SPILLS`
  instead: 128×64 `transpose_pf` at D = 128 causal on gfx1103 and gfx1151 (2 VGPRs, 12 B; on gfx1151 only for BF16; measured faster than the
  spill-free alternative), and the `simt` fallback pick at D = 128 (128×64 `prefetch`, 288 B of scratch with no VGPR
  spilled, every gfx11 and gfx12 target). `wmma` D = 128 128×64 `direct` on gfx1102 and gfx1103 spilled 41-74 VGPRs
  with the legacy P conversion (`RDNA_ATTN_LEGACY_PCONV=1`; 0 with the default build) and stays in `SPILLING_GFX` as a
  guard for that build. The gfx1102 causal D = 128 guard row remains (only gfx1103 hardware was measured).
  `tests/test_resources.py` checks the picks' scratch on the build target.
- **Unexplained VGPR difference.** On gfx1201, `wmma` 128×64 one-stage `direct` at D = 128 (not a pick) compiles to
  244 VGPRs non-causal against 167 causal (fp16 and bf16, build defaults, ROCm 10.1.0 (HIP 7.16) compiler). The cause isn't
  understood.
- **gfx12 is validated for correctness on one chip, not for performance.** `WmmaGfx12` (written from the
  GPUOpen documentation) was run on one gfx1201 (RX 9070 XT):
  - Default configuration (no `RDNA_ATTN_*` variables), 0 failures: `test_mma` 834 passed, 562 skipped; `test_stage`
    1281 passed, 136 skipped; `test_fwd.py` 3501 passed, 1344 skipped; `test_vpath.py` 832 passed, 704 skipped. The
    skip reasons are gfx11-only cases, configs that are not instantiated and configs over the 64 KB LDS budget.
  - Build variants: the whole `test_fwd.py` (3353 passed, 576 skipped, 0 failed; it covers `wg_order`, the `col_v` /
    `frag_v` stagers, huge K/V strides, the softmax edge cases and `test_causal_wave_skip_bit_identical`) and
    `test_stage` (1281 passed, 136 skipped) in five builds: `RDNA_ATTN_GFX12_GLOBAL_TR` 0 with `RDNA_ATTN_KV_FASTPATH` /
    `RDNA_ATTN_CAUSAL_WAVE_SKIP` 0/0, 3/0, 0/1 and 3/1, and GLOBAL_TR 1 with 3/1; `test_vpath.py` (832 passed, 704
    skipped; all V-path stagers, including `global_tr`) and `test_mma` (834 passed, 562 skipped) in the GLOBAL_TR 0
    build with 0/0 and the GLOBAL_TR 1 build with 3/1. The skip reasons of these runs were not recorded. The
    `test_fwd.py` and `test_stage` builds include the `wmma` default flags on gfx12 (K/V fast path 3, wave skip on);
    the wave skip gains +1-5% there (`heuristics.py`, gfx12 paragraph).
  - Not yet run on gfx12 hardware: K/V fast path variants 1, 2 and 4, the `transpose_sp` stager, gfx1200, and
    `test_resources.py` with its gfx12 checks (enabled for gfx11 and gfx12 targets).

  Timing runs on the same card: CU mode (`workgroup_processor_mode` 0) reaches 0.78-0.89 of the default
  WGP mode at D = 128 and 0.93-0.99 at D = 64, so the default stays WGP mode. For S from 8192 to 32768 (fp16, D = 64
  and 128, MHA and GQA 32/8) the shipped pick is within 0.1% of the better of `transpose` and `transpose_pf`, with no
  cache cliff. Lazy rescale (T = 8) gains +1.0..+1.6% and the rounded row sum +0.4..+2.5% at S = 1024 and 4096 (both
  together +0.8..+3.0%), so both stay off by default.
  The edge-test selections passed on gfx1201: the lazy rescale at T = 2, 4, 8 and 12 (133 tests each;
  lazy, softmax edge and masked-prefix cases) and the rounded row sum (139 tests; row sum, softmax edge, masked-prefix,
  strided-view, fully masked and large-logit cases). The whole `test_fwd.py` with `RDNA_ATTN_ROWSUM_ROUNDED=1` has 1200
  passes, 144 failures and 336 skips. All failures are bf16 cases (`wmma` and `simt`) of the LSE tolerance check (`atol` 1e-3), with
  a largest absolute difference of 1.74e-3 against the 1e-3 tolerance; fp16 has none.
- **gfx12 defaults are tuned on one chip.** The `wmma` picks (`transpose_pf`, or `transpose` for causal D = 64,
  128x64, one stage) were measured on one gfx1201 (RX 9070 XT, power-capped at 304 W) with fp16 and `Sq = Sk`;
  bf16 and GQA 32/8 were spot-checked. gfx1200 shares them unmeasured. The picks were measured with the K/V
  fast path 3 and the causal wave skip on (+7-12% and +1-5%), which are the `wmma` defaults on gfx12 too; the gfx12
  `simt` backend keeps both off and the generic 128x64 `prefetch` tile. Not measured: S above 8192, `Sq != Sk`, decode shapes.
- **`global_load_tr` is opt-in.** `load_b<Row, Mem::Global>` on gfx12 uses `global_load_tr_b128`
  only when built with `RDNA_ATTN_GFX12_GLOBAL_TR=1` (which defines `-DRDNA_ATTN_GFX12_GLOBAL_TR=1`
  and builds into `build/<arch>_gtr/`). The semantics were measured by a third party. On gfx1201 the
  `test_mma` GEMM tests with B from global memory, `test_stage`, `test_fwd` and `test_vpath.py` (the V-fragment
  stagers `global_tr` and `global_tr_pf`, 832 passed in the `RDNA_ATTN_GFX12_GLOBAL_TR=1` build) pass with it on. The `global_tr` V paths
  measured 20-25% slower than `transpose` at S = 4096 (`bench/bench_vpath.py` on gfx1201), so it stays opt-in.
- **gfx1250.** TDM stager is a stub and there is no matrix-core backend.
- **`softmax_scale` must be greater than 0.** The softmax works in the `exp2` domain with the
  scale folded into the exponent.
- **`exp2` flushes denormals.** The softmax uses `__builtin_amdgcn_exp2f` (one `v_exp_f32`), so
  results below about 2^-126 become zero instead of denormals. P is rounded to fp16/bf16 anyway,
  and `exp2(-inf) = 0` keeps the masked-row handling intact.
- **Retuning.** Only gfx1100 was tuned with the sweeps described above (fp16, a small bf16 check, `Sq = Sk`), plus
  gfx1103 D = 128, gfx1151 D = 128 and gfx1201 (see the gfx12 bullet); nothing is measured on gfx1101, gfx1102, gfx1150 or
  gfx1200. The transposed-V stager (`transpose`) is the
  default for D = 64 and D = 128. The tile table was re-checked after the head-group dispatch order and
  the store-side P conversion landed: 128×64 `transpose` is the best
  or within 1.4% of the best config at every measured shape, so there is no Sq-dependent split. Decode and
  `Sq != Sk` shapes are untested.
- **Dispatch-order constants.** The group size rule (`8`, `2^18`) of `wg_order=None` was measured on
  gfx1100 (fp16 and a bf16 check at D = 128, H = 16; MHA and GQA 32/8 at D = 128 causal). Not measured:
  gfx1101-gfx1103, gfx1150, gfx12, `Sq != Sk`, non-causal GQA, `Sk` above 32768. On gfx1151 (32 MiB last-level cache against
  64 MiB on the gfx1100 used for the rule) non-causal D = 128 fell to 19-28 TFLOP/s at S = 8192-16384 against 33 for
  Composable Kernel on the AMD Ryzen AI Max+ system at about 100 W, whatever the stager; the `G = 16` start for
  `Sk >= 16384` (see above) was added for that. On the power-limited system (about 54 W sustained), a sweep of both stagers
  and G = 0-16 does not ask for a smaller group: at D = 128 non-causal S = 8192, G = 8 and 16 are within 3% of each other,
  and at S = 16384 a group of 4 or fewer reaches at most 60% of the best configuration. Ours is still 9% and 12% below CK
  at D = 128 non-causal S = 8192 and 16384 on that system (23.0 against 25.2 and 21.2 against 24.1 TFLOP/s). The automatic
  rule reaches at least 97% of the best (stager, G) in 13 of the 18 cells of that sweep; the five misses are 3-8% below
  the best. It is not retuned beyond the `G = 16` start. Non-causal D = 128 at
  `Sk >= 24576` varies by about ±15% between processes whatever the order. The legacy order stays
  available as `wg_order=0`. The kernels that go through `fwd_vpath` and `fwd_variant` use the default
  order too.
- **Absolute TFLOP/s depend on the power state of the GPU.** A power-limited APU runs at a lower clock in a long run than after idle.
  On the power-limited AMD Ryzen AI Max+ system (gfx1151, about 54 W) a fp16 8192 x 8192 x 8192 matmul gives 23.2 TFLOP/s in the
  first 10 s window and 22.3 TFLOP/s sustained (median clock 1.71 against 1.63 GHz), and the system with a power budget of about
  100 W reaches a higher absolute rate for the same kernel. Absolute TFLOP/s therefore transfer between systems only roughly; ratios
  between implementations measured on one system and per-clock numbers (TFLOP/s divided by the shader clock) transfer better. The
  reference rate of a system is its sustained fp16 matmul rate (PyTorch's `torch.mm`), not the nominal peak and not a limit.

## Related reading

Two posts on the ROCm blog build a GEMM kernel for the same GPUs one optimization at a time. Several techniques
this kernel uses are explained there on a smaller loop: the WMMA fragment and accumulator layouts of RDNA3 and
RDNA4 (see "MMA policy"), LDS padding against bank conflicts (`SmemPad`), prefetches interleaved with the matrix
instructions and one LDS buffer against two (see "K/V stager"), and block ordering for cache reuse (see
"Workgroup dispatch order").

- [FP16 GEMM Optimization on AMD RDNA 3 and RDNA 4 Architectures](https://rocm.blogs.amd.com/software-tools-optimization/rdna-fp16-gemm/README.html):
  an fp16 GEMM on gfx1100, gfx1151 and gfx1201, measured against hipBLASLt.
- [FP8 GEMM Optimization on AMD RDNA 4 Architecture](https://rocm.blogs.amd.com/software-tools-optimization/rdna-fp8-gemm/README.html):
  the same kernel ported to FP8 on gfx1201. `rdna_attn` has no FP8 path (see "Scope and status").

## License

`rdna_attn` is licensed under the MIT license (see `LICENSE`). Copyright (c) Advanced Micro Devices, Inc., or its
affiliates. The rest of this repository is under the BSD 3-Clause license of the upstream project.
