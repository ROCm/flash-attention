#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Throughput and accuracy of the rdna_attn forward pass against other attention implementations.

Usage (from the rdna_attn directory; HIP_VISIBLE_DEVICES selects the GPU):

    python bench/compare_backends.py                              # ours and torch SDPA, the 10 standard cells
    python bench/compare_backends.py --set std bf16 --csv out.csv
    python bench/compare_backends.py --set all --list             # print the cells, run nothing

Cell sets (--set, several allowed; a cell that two sets share runs once):
  std    fp16 and bf16, D 64 / 128, S 1024 / 4096, full / causal, B = 16384 / S, 16 heads (10 cells)
  bf16   bf16, D 64 / 128, S 1024 / 4096 / 16384, full / causal, B = 16384 / S (12 cells, 2 of them also in std)
  batch  fp16, S 4096, D 64 / 128, full / causal, B 1 / 2 / 8 / 16 (16 cells)
  long   fp16, B 1, S 8192 / 16384 / 32768 with 16 heads and S 16384 with GQA 32/8, D 64 / 128, full / causal (16)
  infer  fp16, B 1, GQA 32/8, D 128: causal prefill S 512 to 4096 and decode Sq = 1 with Sk 1K / 4K / 16K (7)
  all    the 59 cells of the five sets

Protocol:
- Every implementation runs in its own process (this script with the hidden --worker option), one process per cell,
  implementation and pass. Per cell, one more process computes an fp32 reference first.
- Inputs: q, k, v = torch.randn(B, S, H, D) in this order from a CPU generator seeded with 0, in float32, cast to the
  dtype on the CPU and then copied to the GPU, so every process and every GPU sees the same inputs.
- Passes (--passes, default 2): pass 1 visits the cells in order, pass 2 in reverse order. Within a cell, SDPA runs
  first and last (a drift anchor: the two readings should agree) and the other implementations in between, in reverse
  order in pass 2.
- Timing: one second of 1 GiB device-to-device copies (so that the memory clock leaves its idle level), --warmup
  calls, then calls timed one by one with torch.cuda events and a torch.cuda.synchronize() after every 10 calls, until
  at least --iters calls and --seconds seconds; the result is the median call time. Defaults: 10 warmup calls and 40
  timed calls; 3 and 10 for the large cells (B * Hq * Sq * Sk above 2^30).
  TFLOPs = 4 * B * Hq * Sq * Sk * D / time, halved for causal.
- Accuracy (first pass): max |O - O_ref| and max |LSE - LSE_ref| against the fp32 reference of batch 0 (all query heads
  if Sq * Sk <= 4096^2, else the first two). SDPA returns no LSE.
- Table: per cell and implementation the median over the passes (SDPA: over both readings of every pass), the maximum
  errors, and ours divided by each other implementation.
- --telemetry samples the shader clock and the board power of the GPU from sysfs (amdgpu hwmon) in this process every
  0.1 s and fills the sclk_MHz, power_W, TF_per_GHz and TF_per_W columns of the CSV with the means over each timed
  region. Values the machine does not show stay empty.

Not done: no check that the GPU is idle before a run, no detection of other processes on the GPU, no idle time between
passes, and clocks and power are not controlled. Expect a few percent of variation between runs.

CK and Triton (flash-attn): the code is below, COMMENTED OUT, between the '# >>>' and '# <<<' lines. CK and Triton come
from two different flash-attn builds, so each needs its own Python environment (venv) with torch for ROCm and flash-attn
installed with that backend. Uncomment the block in the copy of this file that the venv uses, then run the script once
per venv and merge the results in one CSV with --append:

    python bench/compare_backends.py --set std --csv out.csv              # main venv: ours and SDPA
    python bench/compare_backends.py --set std --csv out.csv --append --impl ck      # CK venv
    python bench/compare_backends.py --set std --csv out.csv --append --impl triton  # Triton venv

The script sets FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE for the triton workers and removes it for the ck workers
(flash-attn reads it at import time to choose between its Triton and its CK backend); no other variable is needed. A
worker fails if flash-attn loaded the other backend. With --append the table covers every row of the CSV, so the ratios
of ours to CK and Triton appear once all runs are in.
"""
import argparse
import csv
import glob
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # the rdna_attn directory (for `import rdna_attn`)
MARK = "RESULT "  # prefix of the worker's result line on stdout
TIMEOUT = 1800  # seconds per worker process (the first `ours` worker may JIT-build the extension)


# ---------------------------------------------------------------------------------------------------------- cells
def cell(cset, D, S, causal, dtype="fp16", B=None, Hq=16, Hk=16, Sq=None):
    Sq = S if Sq is None else Sq
    B = max(1, 16384 // S) if B is None else B
    tag = f"D{D}_" + (f"S{S}" if Sq == S else f"Q{Sq}K{S}") + f"_{'causal' if causal else 'full'}_{dtype}"
    tag += f"_H{Hq}-{Hk}" if (Hq, Hk) != (16, 16) else ""
    tag += f"_B{B}" if B != max(1, 16384 // S) else ""
    return {"set": cset, "tag": tag, "dtype": dtype, "D": D, "Sq": Sq, "Sk": S, "B": B, "Hq": Hq, "Hk": Hk,
            "causal": bool(causal)}


FC = (False, True)  # full, causal
SETS = {
    "std": [cell("std", D, S, c) for S in (4096, 1024) for D in (128, 64) for c in FC]
    + [cell("std", 128, 4096, c, "bf16") for c in FC],
    "bf16": [cell("bf16", D, S, c, "bf16") for S in (1024, 4096, 16384) for D in (128, 64) for c in FC],
    "batch": [cell("batch", D, 4096, c, B=b) for D in (128, 64) for c in FC for b in (1, 2, 8, 16)],
    "long": [cell("long", D, S, c, B=1) for S in (8192, 16384, 32768) for D in (128, 64) for c in FC]
    + [cell("long", D, 16384, c, B=1, Hq=32, Hk=8) for D in (128, 64) for c in FC],
    "infer": [cell("infer", 128, S, True, B=1, Hq=32, Hk=8) for S in (512, 1024, 2048, 4096)]
    + [cell("infer", 128, S, False, B=1, Hq=32, Hk=8, Sq=1) for S in (1024, 4096, 16384)],
}


def select(sets, tags=None):
    """The cells of the given sets in the order std, bf16, batch, long, infer; a cell two sets share comes once."""
    names = list(SETS) if "all" in sets else [n for n in SETS if n in sets]
    cells, seen = [], set()
    for c in (c for n in names for c in SETS[n]):
        if c["tag"] not in seen and (not tags or c["tag"] in tags):
            seen.add(c["tag"])
            cells.append(c)
    return cells


def flops(c):
    return 4.0 * c["B"] * c["Hq"] * c["Sq"] * c["Sk"] * c["D"] / (2 if c["causal"] else 1)


def label(c):
    s = f"D{c['D']} " + (f"S{c['Sk']}" if c["Sq"] == c["Sk"] else f"Sq{c['Sq']} Sk{c['Sk']}")
    s += f" {'causal' if c['causal'] else 'full'} {c['dtype']}"
    s += f" H{c['Hq']}/{c['Hk']}" if (c["Hq"], c["Hk"]) != (16, 16) else ""
    return s + (f" B{c['B']}" if c["B"] != max(1, 16384 // c["Sk"]) else "")


# ---------------------------------------------------------------------------------------------- implementations
# build(name, q, k, v, causal) -> (run, check, note): run() is the timed call; check() returns (O (B, Sq, Hq, D),
# LSE (B, Hq, Sq) or None) for the accuracy columns; note goes to the CSV.
def build_ours(name, q, k, v, causal):
    sys.path.insert(0, str(ROOT))
    import rdna_attn
    from rdna_attn import heuristics

    p = heuristics.pick(rdna_attn.arch(), "wmma", q.shape[-1], q.dtype, causal, sq=q.shape[1], sk=k.shape[1])
    def run():
        return rdna_attn.fwd(q, k, v, causal=causal)
    return run, run, f"rdna_attn default pick: {p.stager} {p.block_m}x{p.block_n}, {p.stages} stage(s)"


def build_sdpa(name, q, k, v, causal):
    import torch
    import torch.nn.functional as F

    qt, kt, vt = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    gqa = q.shape[2] != k.shape[2]

    def run():
        return F.scaled_dot_product_attention(qt, kt, vt, is_causal=causal, enable_gqa=gqa).transpose(1, 2)
    return run, lambda: (run(), None), f"torch {torch.__version__}"


# name -> (build function, environment changes of the worker process; None removes a variable)
IMPLS = {"ours": (build_ours, {}), "sdpa": (build_sdpa, {})}

# >>> CK and Triton backends (flash-attn). Uncomment in the CK venv and in the Triton venv (see the module docstring).
# def build_flash_attn(name, q, k, v, causal):
#     import flash_attn
#     import flash_attn.flash_attn_interface as fai
#     from flash_attn import flash_attn_func
#
#     module = getattr(getattr(fai, "flash_attn_gpu", None), "__name__", "?")
#     if (name == "triton") != ("triton" in module):  # flash-attn picked its other backend
#         raise RuntimeError(f"--impl {name}, but flash-attn loaded {module}")
#
#     def run():
#         return flash_attn_func(q, k, v, causal=causal)
#
#     def check():  # -> (O, LSE)
#         return flash_attn_func(q, k, v, causal=causal, return_attn_probs=True)[:2]
#     return run, check, f"flash_attn {flash_attn.__version__} ({module})"
#
#
# IMPLS["ck"] = (build_flash_attn, {"FLASH_ATTENTION_TRITON_AMD_ENABLE": None})
# IMPLS["triton"] = (build_flash_attn, {"FLASH_ATTENTION_TRITON_AMD_ENABLE": "TRUE"})
# <<< end of the CK and Triton backends


# ------------------------------------------------------------------------------------------------------- worker
def reference(q, k, v, causal):
    """fp32 attention of batch 0, chunked over the queries: O, natural-log LSE and the query heads they cover."""
    import torch

    _, sq, hq, d = q.shape
    sk, rep = k.shape[1], hq // k.shape[2]
    heads = list(range(hq if sq * sk <= 4096 * 4096 else min(hq, 2)))
    o = torch.empty(sq, len(heads), d, device=q.device)
    lse_all = torch.empty(len(heads), sq, device=q.device)
    chunk, key = max(16, min(sq, (1 << 25) // sk)), torch.arange(sk, device=q.device)[None, :]
    for h in heads:
        kh, vh = k[0, :, h // rep].float(), v[0, :, h // rep].float()
        for i in range(0, sq, chunk):
            s = (q[0, i:i + chunk, h].float() @ kh.T) * (1.0 / math.sqrt(d))
            if causal:  # bottom-right aligned
                s.masked_fill_(key > torch.arange(i, i + s.shape[0], device=q.device)[:, None] + sk - sq, -math.inf)
            lse = torch.logsumexp(s, -1)
            o[i:i + s.shape[0], h] = torch.exp(s - lse[:, None]) @ vh
            lse_all[h, i:i + s.shape[0]] = lse
    return {"O": o.cpu(), "L": lse_all.cpu(), "heads": heads}


def worker(impl, c, ref, warmup, iters, seconds):
    """One process: inputs, then the reference (impl 'ref') or accuracy (if `ref` exists) and timing of one impl."""
    import torch

    p = torch.cuda.get_device_properties(0)
    out = {"device": p.gcnArchName.split(":")[0], "pci": pci_address(p)}
    dt = {"fp16": torch.float16, "bf16": torch.bfloat16}[c["dtype"]]
    g = torch.Generator().manual_seed(0)
    shapes = ((c["Sq"], c["Hq"]), (c["Sk"], c["Hk"]), (c["Sk"], c["Hk"]))
    q, k, v = [torch.randn(c["B"], s, h, c["D"], generator=g).to(dt).cuda() for s, h in shapes]
    if impl == "ref":
        torch.save(reference(q, k, v, c["causal"]), ref)
        return out
    run, check, out["note"] = IMPLS[impl][0](impl, q, k, v, c["causal"])
    if ref and os.path.exists(ref):
        r = torch.load(ref, weights_only=True)
        o, lse = check()
        out["err_o"] = (o[0][:, r["heads"]].float() - r["O"].cuda()).abs().max().item()
        if lse is not None:
            ok = torch.isfinite(r["L"]).cuda()
            out["err_lse"] = (lse[0][r["heads"]].float() - r["L"].cuda()).abs()[ok].max().item()
        del o, lse
    # 1 s of 1 GiB device-to-device copies: the power management raises the memory clock from its idle level, which it
    # can otherwise keep for a kernel with little memory traffic (SDPA ran 2 to 6 times slower that way on a W7800)
    a = torch.empty(1 << 28, device="cuda")
    b, t = torch.empty_like(a), time.perf_counter()
    while time.perf_counter() - t < 1.0:
        b.copy_(a)
        torch.cuda.synchronize()
    del a, b
    torch.cuda.empty_cache()
    for _ in range(warmup):
        run()
    torch.cuda.synchronize()
    ev, t0, w0 = [], time.time(), time.perf_counter()
    while len(ev) < iters or time.perf_counter() - w0 < seconds:
        for _ in range(10):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            run()
            b.record()
            ev.append((a, b))
        torch.cuda.synchronize()
    out.update(t0=t0, t1=time.time(), n=len(ev), ms=statistics.median(a.elapsed_time(b) for a, b in ev))
    return out


def worker_main(args):
    try:
        res = worker(args.worker, json.loads(args.cell_json), args.ref, args.warmup, args.iters, args.seconds)
    except Exception as e:  # noqa: BLE001 - every failure becomes a result line
        res = {"error": "out of memory" if "out of memory" in str(e).lower() else f"{type(e).__name__}: {e}"[:300]}
    print(MARK + json.dumps(res), flush=True)


def run_worker(impl, c, ref, args):
    """Run one worker process with the environment of `impl`; -> its result dict ('error' on failure)."""
    env = dict(os.environ)
    for k, v in IMPLS.get(impl, (None, {}))[1].items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = v
    big = c["B"] * c["Hq"] * c["Sq"] * c["Sk"] > 2 ** 30
    warmup = args.warmup if args.warmup is not None else (3 if big else 10)
    iters = args.iters if args.iters is not None else (10 if big else 40)
    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", impl, "--cell-json", json.dumps(c),
           "--ref", ref or "", "--warmup", str(warmup), "--iters", str(iters), "--seconds", str(args.seconds)]
    try:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=TIMEOUT, check=False)
    except subprocess.TimeoutExpired:
        return {"error": f"timeout after {TIMEOUT} s"}
    for line in reversed(p.stdout.splitlines()):
        if line.startswith(MARK):
            return json.loads(line[len(MARK):])
    tail = (p.stderr.strip().splitlines() or ["no output"])[-1]
    return {"error": f"worker exited with code {p.returncode}: {tail}"[:300]}


# ---------------------------------------------------------------------------------------------------- telemetry
def pci_address(props):
    try:
        return f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
    except AttributeError:
        return None


class Telemetry:
    """Shader clock (MHz) and board power (W) of one AMD GPU, read from sysfs every 0.1 s in a background thread."""

    def __init__(self, pci=None):
        dev = f"/sys/bus/pci/devices/{pci}" if pci else ""
        if not os.path.isdir(dev):  # no PCI address from torch: the only AMD GPU of the machine, if there is one
            amd = {os.path.realpath(d) for d in glob.glob("/sys/class/drm/card*/device")
                   if self._read(d + "/vendor", 1, str) == "0x1002"}
            dev = amd.pop() if len(amd) == 1 else ""
        hw = sorted(glob.glob(dev + "/hwmon/hwmon*")) if dev else []
        self.dev, self.hw = dev, hw[0] if hw else ""
        self.samples = []
        threading.Thread(target=self._loop, daemon=True).start()

    @staticmethod
    def _read(path, scale, kind=float):
        try:
            with open(path) as f:
                s = f.read().strip()
            return s if kind is str else int(s) / scale
        except (OSError, ValueError):
            return None

    def read(self):
        sclk = self._read(self.hw + "/freq1_input", 1e6)
        if sclk is None:  # no hwmon clock: the active DPM level
            dpm = self._read(self.dev + "/pp_dpm_sclk", 1, str) or ""
            sclk = next((float(s.split()[1].lower().rstrip("mhz")) for s in dpm.splitlines() if "*" in s), None)
        pw = [w for w in (self._read(self.hw + f"/power1_{n}", 1e6) for n in ("average", "input")) if w is not None]
        return sclk, max(pw) if pw else None

    def _loop(self):
        while True:
            self.samples.append((time.time(), *self.read()))
            time.sleep(0.1)

    def window(self, t0, t1):
        """-> ([sclk MHz], [power W]) of the samples in [t0, t1]"""
        s = [x for x in self.samples if t0 <= x[0] <= t1]
        return [x[1] for x in s if x[1] is not None], [x[2] for x in s if x[2] is not None]


# -------------------------------------------------------------------------------------------------- CSV and table
COLUMNS = ["set", "tag", "dtype", "D", "Sq", "Sk", "B", "Hq", "Hk", "causal", "impl", "slot", "pass", "TFLOPs", "ms",
           "max_err_O", "max_err_LSE", "sclk_MHz", "power_W", "TF_per_GHz", "TF_per_W", "device", "note"]


def fmt(x, spec):
    return "" if x is None else format(x, spec)


def make_row(c, impl, slot, p, r, tel=None):
    tf = flops(c) / (r["ms"] * 1e-3) / 1e12 if "ms" in r else None
    sclk, pw = tel.window(r["t0"], r["t1"]) if tel and "t0" in r else ([], [])
    sclk, pw = (statistics.mean(v) if v and tf else None for v in (sclk, pw))
    row = dict({k: c[k] for k in COLUMNS[:10]}, impl=impl, slot=slot, **{"pass": p + 1}, TFLOPs=fmt(tf, ".3f"),
               ms=fmt(r.get("ms"), ".4f"), max_err_O=fmt(r.get("err_o"), ".3g"),
               max_err_LSE=fmt(r.get("err_lse"), ".3g"), sclk_MHz=fmt(sclk, ".0f"), power_W=fmt(pw, ".1f"),
               TF_per_GHz=fmt(tf / sclk * 1e3 if sclk else None, ".3f"), TF_per_W=fmt(tf / pw if pw else None, ".4f"),
               device=r.get("device", ""), note=r.get("error", r.get("note", "")))
    return {k: str(v) for k, v in row.items()}  # as read back from the CSV


def open_csv(path, append):
    """Open the CSV for writing rows; with `append` an existing file keeps its rows (the header must match)."""
    old = append and os.path.exists(path) and os.path.getsize(path) > 0
    if old:
        with open(path, newline="") as f:
            if next(csv.reader(f)) != COLUMNS:
                raise SystemExit(f"{path}: the columns differ from this script's; use another file or drop --append")
    f = open(path, "a" if old else "w", newline="")  # noqa: SIM115 - closed by the caller
    w = csv.DictWriter(f, COLUMNS, lineterminator="\n")
    if not old:
        w.writeheader()
    return f, w


def table(rows):
    """Text table: per cell and implementation the median over all rows (passes, runs, both SDPA readings)."""
    def values(rs, key):
        return [float(r[key]) for r in rs if r.get(key)]

    def med(rs, key, spec):
        v = values(rs, key)
        return fmt(statistics.median(v) if v else None, spec)

    def worst(rs, key):
        v = values(rs, key)
        return fmt(max(v) if v else None, ".1e")

    groups = {}  # tag -> impl -> rows, in the order of first appearance
    for r in rows:
        groups.setdefault(r["tag"], {}).setdefault(r["impl"], []).append(r)
    order = ["ours", "sdpa", "ck", "triton"]
    out = [(f"{'cell':32s} {'impl':7s} {'TFLOPs':>7s} {'per pass':>20s} {'ms':>9s} {'err O':>8s} {'err LSE':>8s} "
            f"{'ours/x':>6s} {'MHz':>5s} {'W':>5s}  note")]
    for g in groups.values():
        r0 = next(iter(g.values()))[0]
        c = dict(r0, **{k: int(r0[k]) for k in ("D", "Sq", "Sk", "B", "Hq", "Hk")}, causal=r0["causal"] == "True")
        tf = {i: statistics.median(values(rs, "TFLOPs")) if values(rs, "TFLOPs") else None for i, rs in g.items()}
        for n, i in enumerate(sorted(g, key=lambda i: (order.index(i) if i in order else len(order), i))):
            rs, name = g[i], "" if n else label(c)
            if tf[i] is None:
                out.append(f"{name:32s} {i:7s} {'-':>7s}  FAILED: {rs[-1]['note']}")
                continue
            ratio = tf["ours"] / tf[i] if tf.get("ours") and i != "ours" else None
            per = "/".join(f"{x:.1f}" for x in values(rs, "TFLOPs"))
            out.append(f"{name:32s} {i:7s} {tf[i]:7.2f} {per[:20]:>20s} {med(rs, 'ms', '.3f'):>9s} "
                       f"{worst(rs, 'max_err_O'):>8s} {worst(rs, 'max_err_LSE'):>8s} {fmt(ratio, '.3f'):>6s} "
                       f"{med(rs, 'sclk_MHz', '.0f'):>5s} {med(rs, 'power_W', '.0f'):>5s}  {rs[0]['note']}")
    if len({r["device"] for r in rows if r["device"]}) > 1:
        out.append("WARNING: the rows come from more than one GPU architecture")
    return "\n".join(out)


# ---------------------------------------------------------------------------------------------------------- main
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", nargs="+", action="extend", choices=[*SETS, "all"], help="cell sets (default: std)")
    ap.add_argument("--cell", nargs="+", action="extend", metavar="TAG", help="only these cells (tags as in --list)")
    ap.add_argument("--impl", nargs="+", default=["ours", "sdpa"], help="implementations (default: ours sdpa)")
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--warmup", type=int, help="untimed calls per process (default 10, 3 for the large cells)")
    ap.add_argument("--iters", type=int, help="minimum timed calls per process (default 40, 10 for the large cells)")
    ap.add_argument("--seconds", type=float, default=1.5, help="minimum seconds of timed calls per process")
    ap.add_argument("--csv", help="write one row per cell, implementation and pass")
    ap.add_argument("--append", action="store_true", help="append to --csv and print the table of all its rows")
    ap.add_argument("--telemetry", action="store_true", help="fill the clock and power columns from sysfs")
    ap.add_argument("--list", action="store_true", help="print the selected cells and exit")
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    ap.add_argument("--cell-json", help=argparse.SUPPRESS)
    ap.add_argument("--ref", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    a.set = a.set or ["std"]
    if a.worker:
        return a
    for i in a.impl:
        if i not in IMPLS:
            ap.error(f"--impl {i}: not available here (choose from {', '.join(IMPLS)}; ck and triton are commented "
                     "out: see the module docstring)")
    if a.append and not a.csv:
        ap.error("--append needs --csv")
    unknown = set(a.cell or ()) - {c["tag"] for c in select(a.set)}
    if unknown:
        ap.error(f"--cell: not in the selected sets: {', '.join(sorted(unknown))}")
    return a


def main(argv=None):
    args = parse_args(argv)
    if args.worker:
        return worker_main(args)
    cells = select(args.set, args.cell)
    if args.list:
        for c in cells:
            print(f"{c['set']:6s} {c['tag']:32s} {label(c):32s} {flops(c) / 1e9:10.1f} GFLOP")
        print(f"{len(cells)} cells")
        return
    changed = sorted(k for k in os.environ if k.startswith("RDNA_ATTN_"))
    if changed:  # the driver measures the kernel as configured; the shipped defaults need these unset
        print(f"warning: {', '.join(changed)} set: 'ours' is not the shipped default", file=sys.stderr)
    f, w = open_csv(args.csv, args.append) if args.csv else (None, None)
    others = [i for i in args.impl if i != "sdpa"]
    anchor = "sdpa" in args.impl
    rows, tel = [], None
    with tempfile.TemporaryDirectory() as tmp:
        for p in range(args.passes):
            for c in cells if p % 2 == 0 else cells[::-1]:
                ref = os.path.join(tmp, c["tag"] + ".pt") if p == 0 else None
                if ref:
                    r = run_worker("ref", c, ref, args)
                    if "error" in r:
                        print(f"{c['tag']}: no reference ({r['error']}); the accuracy columns stay empty", flush=True)
                    elif args.telemetry and tel is None:
                        tel = Telemetry(r.get("pci"))  # the reference process reports the GPU's PCI address
                seq = [("sdpa", "first")] * anchor + [(i, "") for i in (others if p % 2 == 0 else others[::-1])] \
                    + [("sdpa", "last")] * anchor
                for impl, slot in seq:
                    r = run_worker(impl, c, ref, args)
                    if args.telemetry and tel is None and "error" not in r:
                        tel = Telemetry(r.get("pci"))
                    rows.append(make_row(c, impl, slot, p, r, tel))
                    print(f"pass {p + 1} {label(c):32s} {impl:7s} {rows[-1]['TFLOPs'] or r.get('error')}", flush=True)
                    if w:
                        w.writerow(rows[-1])
                        f.flush()
                if ref and os.path.exists(ref):
                    os.remove(ref)  # the accuracy columns come from the first pass only
    if f:
        f.close()
        with open(args.csv, newline="") as f:
            rows = list(csv.DictReader(f))
    print()
    print(table(rows))


if __name__ == "__main__":
    main()
