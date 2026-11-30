# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Micro-benchmark of the V paths of the FA2 forward kernel (src/fwd_vpath.hpp) on the current GPU:

  direct      DirectLds              V Row in LDS, P·V B fragments gathered with strided 2-byte LDS reads
  transpose   TransposeLds           V transposed in LDS ([D][Bc+8]), contiguous 16-byte LDS reads
  global_tr   GlobalTrFragments      V fragments straight from global (Mma::load_b<Row, Global>):
                                     generic strided loads on gfx11, global_load_tr_b128 on gfx12
                                     built with -DRDNA_ATTN_GFX12_GLOBAL_TR=1
each also with register prefetch (_pf). For every stager the best (block_m, stages) of the table is
reported (Bc = 64). TFLOPs = 4·B·H·Sq·Sk·D / t, halved for causal. Timing: torch.cuda events,
`--warmup` launches, then the median of `--iters` individually timed launches.

Usage: python bench/bench_vpath.py [--d 64 128] [--seqlen 1024 2048 4096 8192] [--csv out.csv]
"""
import argparse
import functools
import math
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import rdna_attn

VPATH_SOURCES = ("fwd_vpath_binding.cpp", "fwd_vpath.hip", "fwd_vpath_f16_wmma.hip", "fwd_vpath_bf16_wmma.hip",
                 "fwd_vpath_f16_simt.hip", "fwd_vpath_bf16_simt.hip")
STAGERS = ["direct", "direct_pf", "transpose", "transpose_pf", "global_tr", "global_tr_pf"]
CONFIGS = [(64, 1), (128, 1), (64, 2), (128, 2)]  # (block_m, stages)


def lds_fits(stager, d, stages, bc=64):
    k = bc * (d + 8) * 2
    if stager.startswith("direct"):
        return 2 * stages * k <= 65536
    if stager.startswith("transpose"):
        return stages * (k + d * (bc + 8) * 2) <= 65536
    return stages * k <= 65536


def time_ms(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(iters):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b))
    return statistics.median(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, nargs="+", default=[64, 128])
    ap.add_argument("--seqlen", type=int, nargs="+", default=[1024, 2048, 4096, 8192])
    ap.add_argument("--causal", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--tokens", type=int, default=16384, help="batch = max(1, tokens // seqlen)")
    ap.add_argument("--stagers", nargs="+", default=STAGERS)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--csv", type=str, default=None)
    args = ap.parse_args()

    ext = rdna_attn.load_ext("fwd_vpath", VPATH_SOURCES)
    print(f"# {torch.cuda.get_device_name()} ({rdna_attn.device_arch()}), fp16, H={args.heads}, Bc=64, "
          f"median of {args.iters}")
    rows = []
    for d in args.d:
        for s in args.seqlen:
            b = max(1, args.tokens // s)
            g = torch.Generator(device="cuda").manual_seed(0)
            q, k, v = (torch.randn(b, s, args.heads, d, device="cuda", dtype=torch.float16, generator=g)
                       for _ in range(3))
            scale = 1.0 / math.sqrt(d)
            for causal in args.causal:
                flops = 4 * b * args.heads * s * s * d / (2 if causal else 1)
                for st in args.stagers:
                    best = None
                    for bm, stages in CONFIGS:
                        if not lds_fits(st, d, stages):
                            continue
                        # bound now (not a closure over the loop variables): fn is the call of this iteration
                        fn = functools.partial(ext.fwd_vpath, q, k, v, bool(causal), scale, "wmma", st, stages, bm)
                        ms = time_ms(fn, args.warmup, args.iters)
                        tf = flops / ms / 1e9
                        rows.append((d, s, causal, st, bm, stages, b, ms, tf))
                        if best is None or tf > best[0]:
                            best = (tf, bm, stages, ms)
                    print(f"D={d:4d} S={s:5d} causal={causal} {st:13s} {best[0]:7.2f} TFLOPs "
                          f"(block_m={best[1]}, stages={best[2]}, {best[3]:.3f} ms)", flush=True)
    if args.csv:
        with open(args.csv, "w") as f:
            f.write("d,seqlen,causal,stager,block_m,stages,batch,ms,tflops\n")
            f.writelines(",".join(f"{x:.4f}" if isinstance(x, float) else str(x) for x in r) + "\n" for r in rows)


if __name__ == "__main__":
    main()
