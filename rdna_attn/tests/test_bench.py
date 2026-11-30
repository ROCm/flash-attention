# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Checks of bench/compare_backends.py. All but the last test need no GPU: the cell tables, the FLOP count, the CSV
writer and its merge, and the argument checks. test_gpu_smoke runs one small cell of ours through the whole driver
(reference process, worker process, CSV, table) and is skipped without a GPU."""
import csv
import subprocess
import sys
from pathlib import Path

import pytest
import torch

BENCH = Path(__file__).resolve().parent.parent / "bench"
sys.path.insert(0, str(BENCH))
import compare_backends as cb

# The 59 cells of the published comparison, written out independently of the driver's tables:
# set: "dtype D S B Hq/Hk mask" (Sq = S, or "Sq:Sk" for decode).
POST_CELLS = {
    "std": [f"{dt} {d} {s} {16384 // s} 16/16 {m}" for dt, d, s in
            [("fp16", 128, 4096), ("fp16", 64, 4096), ("fp16", 128, 1024), ("fp16", 64, 1024), ("bf16", 128, 4096)]
            for m in ("full", "causal")],
    "bf16": [f"bf16 {d} {s} {16384 // s} 16/16 {m}" for d, s in
             [(128, 1024), (64, 1024), (64, 4096), (128, 16384), (64, 16384)] for m in ("full", "causal")],
    "batch": [f"fp16 {d} 4096 {b} 16/16 {m}" for d in (128, 64) for b in (1, 2, 8, 16) for m in ("full", "causal")],
    "long": [f"fp16 {d} {s} 1 {h} {m}" for d in (128, 64) for m in ("full", "causal")
             for s, h in [(8192, "16/16"), (16384, "16/16"), (32768, "16/16"), (16384, "32/8")]],
    "infer": [f"fp16 128 {s} 1 32/8 causal" for s in (512, 1024, 2048, 4096)]
    + [f"fp16 128 1:{k} 1 32/8 full" for k in (1024, 4096, 16384)],
}


def key(c):
    s = c["Sk"] if c["Sq"] == c["Sk"] else f"{c['Sq']}:{c['Sk']}"
    return f"{c['dtype']} {c['D']} {s} {c['B']} {c['Hq']}/{c['Hk']} {'causal' if c['causal'] else 'full'}"


def test_set_sizes():
    assert {n: len(v) for n, v in cb.SETS.items()} == {"std": 10, "bf16": 12, "batch": 16, "long": 16, "infer": 7}
    for v in cb.SETS.values():
        assert len({c["tag"] for c in v}) == len(v)


def test_all_sets_are_the_59_cells_of_the_post():
    """The union of the sets, deduplicated (the two bf16 D128 S4096 cells are in std and bf16), is exactly the 59
    cells, and each cell is attributed to the same set as in the post."""
    cells = cb.select(["all"])
    assert len(cells) == 59
    assert {(c["set"], key(c)) for c in cells} == {(n, k) for n, ks in POST_CELLS.items() for k in ks}
    assert len(cb.select(["std", "bf16"])) == 20
    assert [c["set"] for c in cb.select(["bf16", "std"])][:10] == ["std"] * 10  # the set order is fixed


def test_cell_filter():
    tags = ["D64_S1024_causal_fp16", "D128_Q1K4096_full_fp16_H32-8_B1"]
    assert [c["tag"] for c in cb.select(["all"], tags)] == tags


def test_flops():
    c = cb.select(["std"])[0]  # D128 S4096 full fp16, B 4, 16 heads
    assert cb.flops(c) == 4 * 4 * 16 * 4096 * 4096 * 128
    assert cb.flops({**c, "causal": True}) == cb.flops(c) / 2
    decode = next(c for c in cb.SETS["infer"] if c["Sq"] == 1 and c["Sk"] == 4096)
    assert cb.flops(decode) == 4 * 1 * 32 * 1 * 4096 * 128


def _rows(impl, ms, slot="", passes=2):
    c = cb.select(["std"])[0]
    result = {"ms": ms, "err_o": 7e-5, "device": "gfx1100", "note": impl}
    return [cb.make_row(c, impl, slot, p, result) for p in range(passes)]


def test_csv_append_merges_runs(tmp_path):
    path = str(tmp_path / "out.csv")
    for rows, append in [(_rows("ours", 9.5) + _rows("sdpa", 66.0, "first"), False), (_rows("ck", 10.2), True)]:
        f, w = cb.open_csv(path, append)
        w.writerows(rows)
        f.close()
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6 and list(rows[0]) == cb.COLUMNS
    assert float(rows[0]["TFLOPs"]) == pytest.approx(cb.flops(cb.select(["std"])[0]) / 9.5e-3 / 1e12, rel=1e-4)
    text = cb.table(rows)
    ck = next(line for line in text.splitlines() if " ck " in line)
    assert f"{10.2 / 9.5:.3f}" in ck  # ours / ck from the two runs
    f, w = cb.open_csv(path, False)  # without --append the file starts over
    f.close()
    assert Path(path).read_text().splitlines() == [",".join(cb.COLUMNS)]


def test_csv_append_rejects_other_columns(tmp_path):
    path = tmp_path / "other.csv"
    path.write_text("a,b\n1,2\n")
    with pytest.raises(SystemExit):
        cb.open_csv(str(path), True)


def test_failed_worker_row():
    row = cb.make_row(cb.select(["std"])[0], "ours", "", 0, {"error": "out of memory"})
    assert row["TFLOPs"] == "" and row["note"] == "out of memory"
    assert "FAILED: out of memory" in cb.table([row])


def test_parse_args():
    a = cb.parse_args([])
    assert (a.set, a.impl, a.passes, a.csv, a.append, a.telemetry) == (["std"], ["ours", "sdpa"], 2, None, False, False)
    a = cb.parse_args(["--set", "std", "bf16", "--set", "long", "--impl", "ours", "--passes", "1", "--csv", "x.csv"])
    assert a.set == ["std", "bf16", "long"] and a.impl == ["ours"] and a.passes == 1
    for bad in (["--impl", "ck"], ["--set", "nope"], ["--append"], ["--set", "std", "--cell", "D64_S16384_full_bf16"]):
        with pytest.raises(SystemExit):
            cb.parse_args(bad)


def test_ck_and_triton_are_commented_out():
    """The default file runs without flash-attn: the CK and Triton code is present but commented out."""
    assert set(cb.IMPLS) == {"ours", "sdpa"}
    text = (BENCH / "compare_backends.py").read_text()
    block = text.split("\n# >>> ")[1].split("\n# <<< ")[0].splitlines()[1:]
    assert all(line.startswith("#") for line in block)
    assert any('IMPLS["ck"]' in line for line in block) and any('IMPLS["triton"]' in line for line in block)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_gpu_smoke(tmp_path):
    out = tmp_path / "smoke.csv"
    r = subprocess.run([sys.executable, str(BENCH / "compare_backends.py"), "--cell", "D64_S1024_causal_fp16",
                        "--impl", "ours", "--passes", "1", "--warmup", "1", "--iters", "10", "--seconds", "0",
                        "--csv", str(out)], capture_output=True, text=True, timeout=3600, check=False)
    assert r.returncode == 0, r.stderr[-2000:]
    with open(out, newline="") as f:
        (row,) = list(csv.DictReader(f))
    assert row["impl"] == "ours" and float(row["TFLOPs"]) > 0, row
    assert float(row["max_err_O"]) < 1e-2 and float(row["max_err_LSE"]) < 1e-3, row
