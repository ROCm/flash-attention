# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Default kernel configuration for rdna_attn.fwd(): the single place to (re)tune.

A config is (block_m = Br, block_n = Bc, stages, stager). The instantiated set is the table in
src/fwd_dispatch.hpp (rdna_attn.configs()). Rows below are matched top to bottom; the first row whose
(family, backend, D, dtype, causal) fields match wins, None matches anything.

Sequence lengths. pick() takes optional sq / sk (query / key length; fwd() passes q.shape[1] / k.shape[1]). None means
unknown and gives exactly the choice made before the arguments existed: a row with a sequence-length guard (SeqGuard,
below) is used only when the lengths it constrains are known and satisfy it, otherwise matching falls through to the
unguarded rows. So callers that do not know the lengths (and every existing call) keep the shared default. Active
sequence-length rule (one): gfx1103 D = 64 fp16 uses 128x64 transpose_pf for sk >= 4096, see the gfx1103 paragraph.
Rules that are understood but NOT active (written as comments next to the rows, never activated):
 - transpose_sp (opt-in, split-phase K/V stager) for gfx1100 / gfx1101 D = 128 causal with sq <= sk and sk <= 16384:
   avg +4.65% over the shared 128x64 transpose, worst case -4.5% (bf16 MHA S = 2048, B = 1). Kept opt-in.
 - transpose_sp for non-causal D = 128 on those chips only for sk <= 12288.

Tuning status. gfx11 wmma D = 128 is tuned from a per-shape sweep
of every instantiated config on a gfx1100 Radeon Pro W7800 (fp16, S = 1024-8192, H = 16, MHA and GQA),
plus a small bf16 check (D = 128, S = 2048 and 4096), which picks the same winners within noise. The
old default (128x64, one stage, prefetch) loses 5-13% at S <= 4096 and much more at S = 8192:
 - D = 128 non-causal: 128x32, one stage, direct stager (wins or ties at every S). Superseded, see "Re-check".
 - D = 128 causal: 128x64, one stage, direct stager (128x32 direct is within about 1-4% of it at
   S <= 4096 and 4% faster at S = 8192; no Sq-dependent split, the data is too thin). Superseded, see below.
 - gfx1102 (arch guard): with the legacy P conversion the compiler allocated differently there, and 128x64
   direct spilled 41-74 VGPRs (0 on gfx1100 and gfx1101). Causal D = 128 uses 128x32 direct instead (180-182
   VGPRs, no spills). Kept because only gfx1103 hardware was measured (see below); not measured on a gfx1102 dGPU.
 - gfx1103: no guard row (removed). Guard-row verification on a Radeon 780M
   iGPU (Windows, fp16 and bf16, MHA 16/16 and GQA 32/8, 28 paired cells): forced 128x64 transpose
   beats 128x32 direct for causal D = 128 in every cell, geomean 1.52x (cell range 1.23-1.75x). The ISA is
   identical to gfx1100/gfx1102 and both 128x64 direct and transpose have 0 spills on gfx1102/1103 with the default build, so the
   41-74 VGPR spills belong to the legacy P conversion. gfx1103 has no causal guard row (see the D = 128 row below).
 - D = 64 wmma gfx11: 128x64 transpose (see below). Everything else (SIMT, other families): unchanged; gfx12 wmma
   has its own rows, see the gfx12 paragraph.
   The old default 128x64 prefetch was within the noise of the best direct config. Reasoned from register usage
   (Br = 128 shares each staged K/V block between 8 waves, Stages = 1 with the register-prefetch
   stager overlaps loads without a second LDS buffer); that reasoning is gfx11 only.
Transposed V (gfx1100, fp16 over 19 shapes, 2 passes, fresh process per
shape, memory/fabric clocks at the top state, plus a bf16 check): stager "transpose" with 128x64, one stage beats
the best direct/prefetch config by 3-6% at D = 64 (all 8 shapes) and by 3-8% for causal D = 128 (S >= 1024; it ties
the best direct config at S = 8192 causal) and is spill-free on gfx1100/1102/1103 (VGPRs 138-141 for D = 64,
204-207 for D = 128). bf16 shows the same sign with smaller gains (2-5%). gfx1102 keeps the 128x32 direct
guard row for causal D = 128 (transpose is spill-free there but unmeasured on a gfx1102 dGPU); gfx1103 does not.
Re-check of the D = 128 non-causal default (gfx1100, fp16, H = 16, every
instantiated config at S = 1024-32768, fresh process per cell, 2 passes, memory/fabric clocks at the top state, bf16
spot check): after the transposed V path, the head-group workgroup order and the store-side P conversion, 128x64
transpose (one stage) beats the old pick 128x32 direct by 6.1-8.9% in both passes at every S (S = 1024, 2048, 3072,
4096, 6144, 8192, 12288, 16384, 32768); the earlier -1.4% at S = 1024 and the collapse at S = 8192 came from the legacy
workgroup order. D = 128 therefore uses 128x64 transpose for both values of causal (no S key). The second best
config (128x64 transpose_pf, or 128x64 direct at S >= 16384) is 2-5% behind. D = 64 and causal D = 128 are unchanged:
the default is the best or within 1.4% of the best (128x64 transpose_pf) at every measured shape.
ISA of the new default (hipcc -S, current tree incl. the store-side P conversion): D = 128 128x64 transpose, one
stage, 205 VGPRs non-causal / 207 causal (fp16 and bf16), 0 spills, 35840 B LDS, on gfx1100, gfx1102 and gfx1103.
Sweep results are for gfx1100 only; gfx1101 has identical ISA; gfx1151 has its own D = 128 row (paragraph below); gfx1150
(family 11) is unmeasured.

gfx1103 D = 128 (chip-specific row): 128x64, one stage, stager "transpose_pf" (register prefetch). Evidence:
measurements with the K/V fast path on a Radeon 780M iGPU (Windows),
interleaved A/B in one process, K/V fast path on (the shipped default), fp16 and bf16, MHA and GQA. 128x64
transpose_pf beats the shared default 128x64 transpose by 1.53x for non-causal D = 128 (254 VGPRs, 0 scratch) and by
1.42x for causal D = 128 (256 VGPRs, 3 VGPRs / 16 B of scratch spilled; accepted because it is measured faster, so
the config is not in the generic SPILLING set but in SPILLING_GFX for the targets where it is not picked). The win
depends on the K/V fast path for the register-prefetch transpose stager; without it the
fast path does not apply to transpose_pf and this row would not be a win. D = 64 on gfx1103 depends on
the sequence length and has a guarded row, see the next paragraph. Not generalized: on gfx1100 plain transpose wins by 2-5% (so gfx1100 and, with identical ISA,
gfx1101 keep the shared row); gfx1102 is unmeasured and keeps its existing causal guard row (non-causal D = 128 on
gfx1102 takes the shared row). gfx1151 has its own row (next paragraphs); gfx1150 and everything else are unchanged.

gfx1103 D = 64, fp16 only, sk >= 4096 (guarded row): 128x64, one stage, transpose_pf; shorter or unknown sk keeps the
shared 128x64 transpose. Evidence: measurements on a Radeon 780M iGPU (a screen and a re-screen with the K/V fast
path 3, then a paired, interleaved A/B; fp16, MHA 16/16, Sq = Sk, K/V fast path on).
Speedup of 128x64 transpose_pf over 128x64 transpose (non-causal / causal), paired interleaved A/B and, for comparison, the
same ratio of the unpaired medians of the re-screen:
    S      paired            re-screen
    512    1.06 / 1.01       0.97 / 0.92
    1024   1.05 / 0.95       0.85 / 0.94
    2048   1.11 / 0.99       1.14 / 1.14
    4096   1.24 / 1.14       1.11 / 1.08
    8192   1.46 / 1.35       1.23 / 1.25
Below 4096 it is within -5..+6% paired (down to 0.85 unpaired) and S = 2048 is mixed (causal 0.99 paired); from S = 4096 on
every cell is +8..+46%. Hence the threshold 4096: the smallest power of two from which transpose_pf wins every measured
cell. Not measured, so not covered by the evidence: bf16 (the row is fp16 only), GQA, Sq != Sk and S > 8192; the row looks
at sk only, so a problem with sq << sk also takes it (unmeasured). Resources on gfx1103 (K/V fast path 3): 177 VGPRs
non-causal / 180 causal, 0 scratch, occupancy 5 (transpose: 143 / 146 VGPRs, occupancy 7 / 6), so it is not a spilling
config. gfx1100 / gfx1101 (plain transpose wins by 2-3%) and gfx1102 (unmeasured) keep the shared row.

gfx1151 D = 128 (chip-specific row, fp16 and bf16, both causal values): 128x64, one stage, stager "transpose_pf".
Evidence: a stager screening and a run of the default pick against the best stager in the same process, with the
K/V fast path 3, wave skip 1 and the cheaper bf16 conversion as shipped. One AMD Ryzen AI Max+ system (about 100 W):
Radeon 8060S (gfx1151), 20 WGPs, unified memory (120 GiB), 32 MiB last-level cache, ROCm 10.1.0 (HIP 7.16), perf
level auto; two passes per cell, the second in reverse order, and the passes differ by up to 5-8% (power / clock state), so only
gains of this size or more count. The screening (fp16, MHA, B = 16384 / S, H = 16) of the default pick (128x64 transpose)
against 128x64 transpose_pf: D = 128 S = 4096 non-causal +9.7%, S = 4096 causal +9.8%, S = 1024 non-causal +10.2%, S = 1024
causal +2.0%. Same-process run, ours (the default pick) against the screened stager (transpose_pf), D = 128 fp16:
S = 4096 +6.1% / +8.3% (non-causal / causal), S = 1024 +9.0% / +0.9%; the batch sweep (S = 4096, B = 1, 2, 8, 16) +6.4..+9.7% in all
8 cells; long sequences S = 8192 +12.3% / +9.4%, S = 16384 causal +11.4% and S = 32768 causal +24.6%; GQA 32/8 S = 16384
+5.4% / +1.3%; bf16 S = 4096 +7.7% / +7.4%, S = 1024 non-causal +8.0%, S = 16384 causal +12.2%. Flat or slightly negative
(-3.3..+1.0%, within the pass-to-pass spread): GQA prefill at S = 512-4096 (4 cells), bf16 S = 1024 causal (-2.5%). The two cells
with the long-sequence collapse (non-causal S = 16384 fp16 and bf16, -2.3% / -2.7%) are dominated by the dispatch order (README,
"Workgroup dispatch order"), not by the stager. The same screening data show D = 64 within the noise: transpose_pf over
plain transpose is -1.3..-0.5% non-causal (S = 1024, 4096) and +1.4..+2.9% causal; the same-process rows add -2.1..+3.1% (fp16 causal:
S = 1024, 4096 and the batch sweep) and -1.5..+2.4% (bf16 causal), with the sign changing between B = 1, 2, 8 and 16. That is not a gain
that justifies a row, so D = 64 keeps the shared 128x64 transpose on gfx1151. No sequence-length key is needed for D = 128
(no cell loses more than the spread). Chip dependence: gfx1100 prefers plain transpose by 2-5%, gfx1103 and gfx1151 prefer
transpose_pf, as gfx12 does. gfx1150 has the same ISA family but is unmeasured and keeps the shared rows.
Resources of the gfx1151 pick, read with hipFuncGetAttributes from the extension that torch builds on a gfx1151 machine (ROCm 10.1.0 (HIP 7.16), K/V fast path 3, wave skip 1): 35840 B LDS, 5 waves/SIMD;
non-causal 255 VGPRs, no spill; causal 256 VGPRs, no scratch for fp16 and 12 B of scratch per lane (2 VGPRs spilled) for bf16 (the shared 128x64 transpose: 209-210 VGPRs, 6 waves/SIMD; transpose: 212 VGPRs, no spill,
6 waves/SIMD). The earlier compile-only builds (hipcc --offload-arch=gfx1151 --cuda-device-only) gave 254 VGPRs and 12 B for both dtypes: the torch build compiles host and device code together and differs slightly.
The bf16 causal spill is the known one of this pick (gfx1103: 16 B); the measured gain is net of it (tests/test_resources.py lists it as accepted).

gfx12 wmma (gfx1200 and gfx1201), D = 64 and D = 128: 128x64, one stage, transposed V. Measured on one gfx1201
(RX 9070 XT, power-capped at 304 W, so the TFLOP/s are below the uncapped chip), fp16, B*S = 16384, H = 16, MHA, ROCm
10.1.0 (HIP 7.16). Evidence: two measurement runs on that card (a sweep of the tile and stager configs; then the
proposed defaults in fresh-process confirmation passes, plus S = 8192, bf16 and GQA extras) and the compiled ISA of
the picks. The old gfx12 default (generic 128x64, one stage, prefetch,
K/V fast path and causal wave skip off) reaches 72.3 / 69.2 / 71.0 / 67.0 TFLOP/s at S = 4096 (D = 128 non-causal /
causal, D = 64 non-causal / causal); the best config of each cell reaches 101.8 / 95.8 / 92.7 / 88.0 (1.31-1.41x) and
beats torch SDPA by 4.6-19% at S = 4096-8192 (8-31% at S = 1024; fp16 and bf16, MHA and GQA 32/8). Picks, the best
geomean over S = 1024 and 4096 of the candidates measured at both (screen, then two fresh-process confirmation passes;
S = 8192, bf16 D = 128 and GQA 32/8 agree):
 - D = 128, both causal values: 128x64 transpose_pf, with the K/V fast path 3 (causal: plus the wave skip). Geomean
   97.6 (non-causal) and 88.1 TFLOP/s (causal); the next best, 128x32 transpose_pf, is 0.8-1.2% behind.
 - D = 64 non-causal: 128x64 transpose_pf, K/V fast path 3 (geomean 90.4; plain transpose is 0.9-1.3% behind).
 - D = 64 causal: 128x64 transpose, K/V fast path 3 plus the wave skip (geomean 82.0; transpose_pf, measured without
   the wave skip, is 0.3-2.6% behind).
The K/V fast path is worth +7-12% on these picks and the causal wave skip another +1-5%; both are the build defaults
for the wmma backend on gfx12 (RDNA_ATTN_KV_FASTPATH=3, RDNA_ATTN_CAUSAL_WAVE_SKIP=1), as on gfx11, so the picks run as
measured. With both off (=0) they reach 93.1 / 89.0 / 83.8 / 78.6 TFLOP/s at S = 4096 (1.17-1.29x the old default,
which was measured with them off). The global_load_tr
stagers (global_tr, global_tr_pf; RDNA_ATTN_GFX12_GLOBAL_TR=1) are 20-25% slower than transpose (73-77 vs 93-96
TFLOP/s at S = 4096) and stay opt-in. Chip dependence: on gfx1100 plain transpose wins, on gfx1201 and gfx1103
transpose_pf wins (as on gfx1151). gfx1200 has the same ISA family, the same WmmaGfx12 backend and identical compiled resources
(checked by compiling the picks for it) but is unmeasured; it takes the same rows. gfx12 SIMT is unchanged.
No pick spills on gfx12 (VGPR table below): 0 bytes of scratch for every 128x64 one-stage transpose and transpose_pf
kernel, fp16 and bf16, with the flags off and with kv3 + wave skip, on gfx1200 and gfx1201.

VGPRs per lane of the picks, from the compiled ISA metadata (fp16 / bf16 over causal; spills = 0):

    arch      backend  D    config                  VGPRs
    gfx1100   wmma     128  128x32 direct           180-182
    gfx1100   wmma     128  128x64 direct           208-218
    gfx1102/3 wmma     128  128x32 direct           180-182
    gfx1103   wmma     128  128x64 transpose_pf     254 non-causal, 0 scratch (pick, kv3)
    gfx1103   wmma     128  128x64 transpose_pf     256 causal, 3 VGPRs / 16 B scratch spilled (pick, kv3, accepted)
    gfx1102/3 wmma     128  128x64 direct           256, spills 41-74 (legacy P conversion only; 0 spills by default)
    gfx11     wmma     64   128x64 transpose        138-141 (was 128x64 prefetch, 156-159)
    gfx1100   wmma     128  128x64 transpose        204-207 (pick, both causal values; spill-free on gfx1102/3 too)
    gfx11     wmma     64   128x64 prefetch         156-159
    gfx11     wmma     128  128x64 prefetch         241-252 (old default; spill-free on all)
    gfx11     simt     64   128x64 prefetch         156-170
    gfx11     simt     128  128x64 prefetch         189-239
    gfx12     wmma     64   128x64 transpose        122-124 (pick, causal; kv3 + wave skip 123-125, occupancy 10)
    gfx12     wmma     64   128x64 transpose_pf     149-158 (pick, non-causal; kv3 + wave skip 150-164, occupancy 9)
    gfx12     wmma     64   128x64 prefetch         127-134 (old default)
    gfx12     wmma     128  128x64 transpose        174-176 (kv3 + wave skip 174-177, occupancy 6, LDS bound)
    gfx12     wmma     128  128x64 transpose_pf     219-224 (pick, both causal values; kv3 + ws 223-231, occupancy 6)
    gfx12     wmma     128  128x64 prefetch         199-202 (old default; 206-213 with ROCm 10.1.0 and the build defaults)
    gfx12     simt     64   128x64 prefetch         165-169
    gfx12     simt     128  128x64 prefetch         231-238

The gfx11 store-side P conversion (wmma_gfx11.hpp) changes the picks by -3 to +11
VGPRs (fp16 D = 128 128x32 direct 180 -> 190, gfx1102/3 causal 182 -> 193; no spill in any pick); the numbers above
are from before it (reproducible with RDNA_ATTN_LEGACY_PCONV=1).

K/V copy fast path (RDNA_ATTN_KV_FASTPATH, default 3 for the wmma backend on gfx11 and gfx12, 0 for simt and other
targets; measured: +4-9% on the gfx11 picks, bit-identical; gfx12: +7-12%). Compiled ISA of
every pick, kv0 -> kv3, VGPRs and occupancy (fp16 / bf16, non-causal / causal), 0 spills on gfx1100, gfx1102, gfx1103,
gfx1200 and gfx1201 (the gfx12 rows are kv0 -> kv3 plus the causal wave skip, both gfx12 defaults; gfx1200 and gfx1201
compile to identical resources):

    arch       backend  D    config                    kv0 -> kv3 VGPRs        occupancy
    gfx1100    wmma     64   128x64 transpose          137-140 -> 143-146      10 -> 10 (non-causal), 9 (causal)
    gfx1100    wmma     128  128x64 transpose          205-207 -> 209-212      6 -> 6
    gfx1102/3  wmma     64   128x64 transpose          137-140 -> 143-146      7 -> 7 (non-causal), 6 (causal)
    gfx1102/3  wmma     128  128x64 transpose          205-207 -> 206-212      4 -> 4
    gfx1102    wmma     128  128x32 direct (guard)     182-193 -> 186-193      4-5 -> unchanged
    gfx1103    wmma     128  128x64 transpose_pf         see the gfx1103 paragraph (254 / 256 VGPRs, kv3 only)
    gfx1200/1  wmma     64   128x64 transpose          122-124 -> 123-125      10 -> 10
    gfx1200/1  wmma     64   128x64 transpose_pf       149-158 -> 150-164       9 -> 9
    gfx1200/1  wmma     128  128x64 transpose          174-176 -> 174-177       6 -> 6
    gfx1200/1  wmma     128  128x64 transpose_pf       219-224 -> 223-231       6 -> 6
    gfx11      simt     *    128x64 prefetch           unchanged (simt keeps kv0; byte-identical ISA)

The D = 64 causal occupancy step (10 -> 9 on gfx1100) is included in the measured gain there (+7-9%); gfx1102/3 are
unmeasured. Note (independent of the fast path): the gfx11 simt D = 128 pick (128x64 prefetch) spills 288 bytes of
scratch on gfx1100/1102/1103 with the current tree (kv0 and kv3 alike); the table above it predates that.

The workgroup decode (wg_order, fwd_kernel.hpp) adds no VGPRs to any pick above (1008 kernels compared on
gfx1100/1102/1103: 993 unchanged, 12 SIMT D = 64 non-causal prefetch +1, 3 fp16 wmma D = 64 64x64 two-stage prefetch
causal 180 -> 256 with 1-4 spilled; that config was already in SPILLING for bf16).

Open retuning questions: the gfx1151 long-sequence dispatch order (non-causal D = 128 at S >= 8192 reaches 19-28 TFLOP/s
against 33 for CK; README, "Workgroup dispatch order"; the group size rule was measured on gfx1100's 64 MiB cache), D = 64 on
gfx1151 (within the noise), bf16, GQA and Sq != Sk for the gfx1103 D = 64 row, Br = 64 for short Sq (fewer idle waves; decode), Sq >= 8192 causal D = 128
(128x32 direct, +4%), Stages = 2 for D = 64, Sq != Sk.
"""
from collections import namedtuple

import torch

FwdCfg = namedtuple("FwdCfg", "block_m block_n stages stager")

# Stager names accepted by fwd() and listed by configs(). "direct" and "prefetch" are the reference
# baselines. "transpose" (V stored [D][Bc + 8] in LDS) is the default for gfx11 wmma D = 64 and D = 128 and for gfx12
# wmma D = 64 causal (rows below); "transpose_pf" is picked by the gfx1103 and gfx1151 D = 128 rows and by the gfx12 wmma
# D = 128 and D = 64 non-causal rows. The gfx12 global_load_tr V paths (fwd_vpath, RDNA_ATTN_GFX12_GLOBAL_TR) are not stagers.
# "transpose_sp" (split-phase K/V prefetch, opt-in): gfx11 WMMA, D = 128, 128x64, one stage only; never a default.
STAGERS = ("direct", "prefetch", "transpose", "transpose_pf", "transpose_sp")

# Optional sequence-length condition of a row (third element of a _ROWS entry). A condition left at None / False is not
# checked; a checked condition needs the corresponding lengths to be known (sq / sk passed to pick), else the row is
# skipped and matching continues with the next row. Conditions: sk_min <= sk, sk <= sk_max, sq <= sk (sq_le_sk).
SeqGuard = namedtuple("SeqGuard", "sk_min sk_max sq_le_sk", defaults=(None, None, False))

_DEFAULT = FwdCfg(block_m=128, block_n=64, stages=1, stager="prefetch")

_D128_FULL = FwdCfg(block_m=128, block_n=32, stages=1, stager="direct")  # previous non-causal pick; gfx1102 guard
_D128_CAUSAL = FwdCfg(block_m=128, block_n=64, stages=1, stager="direct")  # previous pick, still a valid override
# Transposed V in LDS (see the "Transposed V" paragraph of the docstring): 128x64, one stage.
_D64_T = FwdCfg(block_m=128, block_n=64, stages=1, stager="transpose")
_D128_TPF = FwdCfg(block_m=128, block_n=64, stages=1, stager="transpose_pf")  # gfx1103, gfx1151 and gfx12 D = 128
_D64_TPF = FwdCfg(block_m=128, block_n=64, stages=1, stager="transpose_pf")  # gfx12 D = 64 non-causal
_D128_T = FwdCfg(block_m=128, block_n=64, stages=1, stager="transpose")
_GFX1103_D64_SK = 4096  # gfx1103 D = 64 fp16: transpose_pf from this key length on (docstring, gfx1103 D = 64 paragraph)

# (gfx prefix, family, backend, D, dtype, causal) -> config, optionally followed by a SeqGuard. gfx: prefix of the gfx
# name ("gfx1102"), the arch guard; None matches any. family: 11 = gfx11, 12 = gfx12, 0 = other (SIMT only). None
# matches anything in the other fields. The first matching row wins, so arch-specific rows go before the family rows.
# A row with a SeqGuard matches only when the sequence lengths are known and satisfy it (pick(..., sq=, sk=)).
_ROWS = [
    # gfx1102: 128x64 direct spilled there with the legacy P conversion (see SPILLING_GFX), so causal D = 128 takes
    # 128x32. Kept because only gfx1103 hardware was measured; gfx1103 has no row and takes the family row below
    # (128x64 transpose, 1.52x faster on a 780M iGPU).
    (("gfx1102", 11, "wmma", 128, None, True), _D128_FULL),
    # gfx1103 (Radeon 780M iGPU) D = 128, both causal values: 128x64 transpose_pf is 1.53x (non-causal) / 1.42x (causal)
    # faster than 128x64 transpose with the K/V fast path (measured on a Radeon 780M). Chip-specific: gfx1100
    # prefers plain transpose, gfx1102 is unmeasured. Placed after the gfx1102 guard row, before the family rows.
    (("gfx1103", 11, "wmma", 128, None, None), _D128_TPF),
    # gfx1103 D = 64, fp16 only (bf16 / GQA unmeasured): transpose_pf wins every measured cell from S = 4096 (+8..+46%)
    # but is within -5..+6% (down to 0.85 unpaired) below it, so the row is guarded by the key length; below it or with
    # unknown lengths the family row (128x64 transpose) applies. See the gfx1103 D = 64 docstring paragraph.
    (("gfx1103", 11, "wmma", 64, "fp16", None), _D64_TPF, SeqGuard(sk_min=_GFX1103_D64_SK)),
    # gfx1151 (Radeon 8060S iGPU) D = 128, both causal values and dtypes: 128x64 transpose_pf is 6-12% faster than the
    # shared 128x64 transpose at S = 4096-8192 (non-causal also at S = 1024) and 11-25% faster in the causal S = 16384-32768 cells;
    # flat (-3..+1%) in the causal S <= 2048 and GQA prefill cells; the non-causal S >= 16384 cells (-2.3..+2.8%) are dominated
    # by the dispatch order (gfx1151 docstring paragraph). Chip-specific: gfx1100 prefers plain
    # transpose, gfx1150 is unmeasured. D = 64 on gfx1151 keeps the family row (transpose_pf within -2..+3%, no consistent sign).
    # Placed before the family rows; the SPILLING_GFX entry below covers gfx1150 only, so this pick is not marked as spilling.
    (("gfx1151", 11, "wmma", 128, None, None), _D128_TPF),
    # NOT ACTIVE (understood; transpose_sp stays opt-in): gfx1100 / gfx1101 D = 128 causal with sq <= sk and
    # sk <= 16384 would use FwdCfg(128, 64, 1, "transpose_sp") through SeqGuard(sk_max=16384, sq_le_sk=True): avg +4.65%
    # over 128x64 transpose, worst case -4.5% (bf16 MHA S = 2048, B = 1). Non-causal D = 128: transpose_sp only for
    # sk <= 12288.
    # RDNA3 (family 11) and gfx1150 (unmeasured): tuned on gfx1100; gfx1151 D = 64 takes these rows too. D = 64 and D = 128 (both
    # causal values) use the transposed-V stager; 128x64 transpose wins D = 128 non-causal at every S = 1024-32768 (+6-9%).
    ((None, 11, "wmma", 64, None, None), _D64_T),
    ((None, 11, "wmma", 128, None, None), _D128_T),
    ((None, 11, "simt", None, None, None), _DEFAULT),
    # gfx12 (gfx1200 and gfx1201; measured on one gfx1201, power-capped; see the gfx12 paragraph of the docstring):
    # transposed V, 128x64, one stage. transpose_pf wins D = 128 and non-causal D = 64 (1.31-1.41x the old default
    # with the K/V fast path); plain transpose wins causal D = 64. Before the generic family-12 row.
    ((None, 12, "wmma", 128, None, None), _D128_TPF),
    ((None, 12, "wmma", 64, None, False), _D64_TPF),
    ((None, 12, "wmma", 64, None, True), _D64_T),
    ((None, 12, "wmma", None, None, None), _DEFAULT),
    ((None, 12, "simt", None, None, None), _DEFAULT),
    ((None, None, "simt", None, None, None), _DEFAULT),
]

# Scratch use per config, measured from the compiler's resource remarks (-Rpass-analysis=kernel-resource-usage,
# ROCm 10.1.0 (HIP 7.16) clang, -O3, the build defaults: K/V fast path 3 + causal wave skip for wmma, bf16 conversion
# 1; fp16 and bf16; both causal values) for gfx1100, gfx1101, gfx1102, gfx1103, gfx1150, gfx1151 (wmma; simt fp16 +
# bf16 on gfx1100 and gfx1151, fp16 on gfx1102 / gfx1103), gfx1201 (wmma and simt, fp16 + bf16) and gfx1200 (wmma;
# resources identical to gfx1201). "Scratch" is the private
# segment per lane: VGPR spills, or private memory without any spilled VGPR (the SIMT D = 128 kernels with 288 B and
# 0 VGPRs spilled; cause not analysed). Every compiled kernel with scratch > 0 is in one of the three tables below.
#
# SPILLING: compiled but never chosen by default. (family, backend, D, block_m, block_n, stages, stager)
SPILLING = {
    (11, "wmma", 128, 64, 64, 1, "prefetch"),  # 100-139 VGPRs spilled, 156-252 B, both causal values, all gfx11
    (11, "wmma", 128, 64, 32, 2, "direct"),  # non-causal: 2 VGPRs, 12 B, every gfx11 target
    (11, "wmma", 128, 128, 64, 1, "prefetch"),  # causal: 8 VGPRs, 36 B, every gfx11 target
    (12, "wmma", 128, 64, 64, 1, "direct"),  # causal bf16: 2 VGPRs, 8 B (gfx1200, gfx1201)
    # SIMT D = 128 (identical on gfx11 and gfx12). The SIMT pick, 128x64 prefetch, is in ACCEPTED_SPILLS instead.
    (11, "simt", 128, 64, 64, 1, "direct"),  # 288 B, 0 VGPRs spilled
    (12, "simt", 128, 64, 64, 1, "direct"),
    (11, "simt", 128, 64, 64, 1, "prefetch"),  # 17-202 VGPRs, 352-512 B
    (12, "simt", 128, 64, 64, 1, "prefetch"),
    (11, "simt", 128, 128, 64, 1, "direct"),  # 288 B, 0 VGPRs spilled
    (12, "simt", 128, 128, 64, 1, "direct"),
    (11, "simt", 128, 128, 64, 1, "transpose_pf"),  # 8-77 VGPRs, 36-120 B
    (12, "simt", 128, 128, 64, 1, "transpose_pf"),
}

# Extra spilling configs on specific targets (gfx name prefix -> {(backend, D, block_m, block_n, stages, stager)}).
SPILLING_GFX = {
    # 128x64 two-stage prefetch at D = 64, causal: 2-6 VGPRs, 12-28 B on gfx1100, gfx1101 and gfx1151 (0 B on gfx1102,
    # gfx1103 and gfx1150).
    # 128x64 transpose_pf at D = 128, causal: 2 VGPRs, 12 B on every gfx11 target. It is the measured-faster pick on
    # gfx1103 and gfx1151 (ACCEPTED_SPILLS), so it is listed per target for the others instead of in SPILLING.
    "gfx1100": {("wmma", 64, 128, 64, 2, "prefetch"), ("wmma", 128, 128, 64, 1, "transpose_pf")},
    "gfx1101": {("wmma", 64, 128, 64, 2, "prefetch"), ("wmma", 128, 128, 64, 1, "transpose_pf")},
    "gfx1151": {("wmma", 64, 128, 64, 2, "prefetch")},
    "gfx1150": {("wmma", 128, 128, 64, 1, "transpose_pf")},
    # gfx1102 / gfx1103: 128x64 direct at D = 128 spilled 41-74 VGPRs with RDNA_ATTN_LEGACY_PCONV=1 (the default build
    # has 0 B there); kept as a guard for the legacy build, which was not recompiled for this table.
    "gfx1102": {("wmma", 128, 128, 64, 1, "direct"), ("wmma", 128, 128, 64, 1, "transpose_pf")},
    "gfx1103": {("wmma", 128, 128, 64, 1, "direct")},
}

# Default picks that use scratch and are picked anyway: (gfx name prefix, backend, D, causal (None: both),
# (block_m, block_n, stages, stager)). Not in SPILLING / SPILLING_GFX, so is_spilling() stays False for the picks;
# tests/test_resources.py accepts their scratch.
ACCEPTED_SPILLS = {
    # 128x64 transpose_pf at D = 128 causal: 2 VGPRs, 12 B outside the hot loop; still the measured winner on the
    # Radeon 780M (gfx1103) and on the Radeon 8060S (gfx1151, docstring). The entry is per config, not per dtype: on
    # gfx1151 only bf16 uses scratch (fp16: 0 B), so tests/test_resources.py needs scratch for at least one dtype.
    ("gfx1103", "wmma", 128, True, (128, 64, 1, "transpose_pf")),
    ("gfx1151", "wmma", 128, True, (128, 64, 1, "transpose_pf")),
    # The SIMT fallback pick at D = 128 (128x64 prefetch): 288 B of scratch with 0 VGPRs spilled (191-239 VGPRs), both
    # causal values, fp16 and bf16, on every compiled gfx11 and gfx12 target. SIMT is the fallback backend (no tuning
    # target); recorded rather than fixed.
    ("gfx11", "simt", 128, None, (128, 64, 1, "prefetch")),
    ("gfx12", "simt", 128, None, (128, 64, 1, "prefetch")),
}


def _dtype_name(dtype):
    return {torch.float16: "fp16", torch.bfloat16: "bf16"}.get(dtype, str(dtype))


def _seq_ok(guard, sq, sk):
    """True if the lengths (None = unknown) satisfy `guard`; a checked condition needs its lengths known."""
    if guard.sk_min is not None and (sk is None or sk < guard.sk_min):
        return False
    if guard.sk_max is not None and (sk is None or sk > guard.sk_max):
        return False
    return not guard.sq_le_sk or (sq is not None and sk is not None and sq <= sk)


def pick(gfx, backend, d, dtype, causal, sq=None, sk=None):
    """Default config for a problem on architecture `gfx` (e.g. 'gfx1100').

    sq, sk: query / key sequence length, optional. None (unknown) gives the shared default of the table, exactly the
    choice made before these arguments existed: only a row with a SeqGuard looks at the lengths (module docstring),
    and it is skipped when a length it needs is unknown.
    """
    from . import target_family

    key = (target_family(gfx), backend, d, _dtype_name(dtype), bool(causal))
    for (gfx_prefix, *pattern), cfg, *guard in _ROWS:
        if (gfx_prefix is None or gfx.startswith(gfx_prefix)) and all(
                p is None or p == k for p, k in zip(pattern, key)) and (not guard or _seq_ok(guard[0], sq, sk)):
            return cfg
    return _DEFAULT


def is_spilling(family, backend, d, cfg, gfx=""):
    """True if `cfg` spills VGPRs: on any gfx of `family`, or on the given `gfx` (name) specifically."""
    cfg_key = (cfg.block_m, cfg.block_n, cfg.stages, cfg.stager)
    if (family, backend, d, *cfg_key) in SPILLING:
        return True
    return any(gfx.startswith(g) and (backend, d, *cfg_key) in s for g, s in SPILLING_GFX.items())


def is_accepted_spill(gfx, backend, d, causal, cfg):
    """True if `cfg` is a default pick on `gfx` whose scratch use is accepted (ACCEPTED_SPILLS)."""
    key = (cfg.block_m, cfg.block_n, cfg.stages, cfg.stager)
    return any(gfx.startswith(g) and (b, dd, k) == (backend, d, key) and (c is None or c == bool(causal))
               for g, b, dd, c, k in ACCEPTED_SPILLS)
