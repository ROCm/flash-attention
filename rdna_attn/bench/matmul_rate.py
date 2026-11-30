#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Sustained fp16 matmul rate of the GPU: a reference rate to compare attention TFLOPs with. It is what PyTorch's
matrix multiplication sustains on this machine in its power state, not a hardware limit: better-tuned GEMM libraries
or a higher power limit reach more.

Usage (from the rdna_attn directory; HIP_VISIBLE_DEVICES selects the GPU):

    python bench/matmul_rate.py [--seconds 150] [--window 10] [--n 8192]

Runs torch.mm on N x N fp16 matrices (inputs from a CPU generator seeded with 0, no allocation in the loop) for
--seconds, with a torch.cuda.synchronize() about every 0.25 s, and cuts the run into windows of --window seconds; each
window gives 2 * N^3 * matmuls / elapsed seconds. Prints every window, the burst rate (the first window: start the
script on an idle GPU, so this is the boost state) and the sustained rate (the median of the windows of the last 60 s,
or of all windows in a shorter run). If sysfs shows them (amdgpu hwmon), the median shader clock and board power of
the same windows are printed too. Clocks and power are not controlled: a power-limited GPU runs slower in a long run
than right after idle, which is why the sustained rate, not the nominal peak, is the reference.
"""
import argparse
import statistics
import time

from compare_backends import Telemetry, pci_address


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seconds", type=float, default=150.0)
    ap.add_argument("--window", type=float, default=10.0)
    ap.add_argument("--n", type=int, default=8192)
    args = ap.parse_args(argv)
    import torch

    n = args.n
    props = torch.cuda.get_device_properties(0)
    g = torch.Generator().manual_seed(0)
    a, b = (torch.randn(n, n, generator=g).to(torch.float16).cuda() for _ in range(2))
    c = torch.empty(n, n, dtype=torch.float16, device="cuda")
    for _ in range(3):  # library selection and code-object load, outside the windows
        torch.mm(a, b, out=c)
    torch.cuda.synchronize()
    tel = Telemetry(pci_address(props))
    print(f"{props.name} ({props.gcnArchName.split(':')[0]}), torch {torch.__version__}: fp16 {n} x {n} x {n} matmul, "
          f"{args.seconds:g} s in windows of {args.window:g} s")
    print(f"{'window':>6s} {'t (s)':>6s} {'TFLOPs':>8s} {'MHz':>6s} {'W':>6s}")
    wins, chunk, start = [], 2, time.time()
    while time.time() - start < args.seconds:
        t0, p0, it = time.time(), time.perf_counter(), 0
        while True:
            for _ in range(chunk):
                torch.mm(a, b, out=c)
            torch.cuda.synchronize()
            it += chunk
            el = time.perf_counter() - p0
            if el >= args.window or time.time() - start >= args.seconds:
                break
            chunk = max(1, int(0.25 / (el / it)))  # chunks of about 0.25 s
        if wins and el < 0.5 * args.window:  # a short rest at the end of the run is not a window
            break
        sclk, pw = tel.window(t0, time.time())
        wins.append({"t": t0 - start, "tf": 2.0 * n ** 3 * it / el / 1e12, "t0": t0, "t1": time.time()})
        w = wins[-1]
        print(f"{len(wins):6d} {w['t']:6.0f} {w['tf']:8.2f} {med(sclk, '6.0f')} {med(pw, '6.1f')}", flush=True)
    last = [w for w in wins if w["t"] >= wins[-1]["t"] + args.window - 60.0 - 1e-6] or wins
    sclk, pw = tel.window(last[0]["t0"], last[-1]["t1"])
    print(f"\nburst (first window): {wins[0]['tf']:.2f} TFLOPs")
    print(f"sustained (median of the last {len(last)} windows, {len(last) * args.window:g} s): "
          f"{statistics.median(w['tf'] for w in last):.2f} TFLOPs, shader clock {med(sclk, '.0f')} MHz, "
          f"board power {med(pw, '.1f')} W (medians; n/a = not shown by this machine)")


def med(v, spec):
    return format(statistics.median(v), spec) if v else "n/a"


if __name__ == "__main__":
    main()
