"""Test of pp_cells.py (Lab 2026-12-08; Coder). CPU, standard library only, made-up RUNS folders in TMPDIR. No result value is opened: in every made-up row
plan.json and plan.npz hold bytes that are not json or npz and have mode 000, so a read would fail.
  1 the passed files are unchanged (SHA256SUMS_pp_eval, _pp_train, _pp_eval_v2, _pp_eval_v3); SHA256SUMS_pp_cells holds pp_cells.py, this test and the README
  2 every row of A, B and C present on RTX 3060 (rows from different hosts) -> CELL_A_DONE, CELL_B_DONE, CELL_C_DONE written, exit 0, cells.json lists the hosts
  3 a missing row (A_deq1) -> no CELL_A_DONE, the reason names A_deq1, exit 1; B and C still written
  4 a missing or empty plan.json, plan.npz or host.json -> no marker for that cell, the reason names the file
  5 host.json on another card (RTX 3090), host.json that does not load, host.json without "gpu" -> no marker; --card changes the card kind
  6 C_SKIPPED and no C rows -> no CELL_C_DONE, exit 0; no C rows and no C_SKIPPED -> exit 1 with the reason
  7 PTC_DIVERGED: A needs deq and deq1 only -> CELL_A_DONE; B and C not run, no marker, exit 0
  8 no STAGE1_DONE / PTC_DIVERGED, or no RUNS -> exit 2, nothing written
  9 an existing marker is not rewritten; with a row missing it is kept and the check failure is printed (exit 1)
 10 --dry writes nothing (no marker, no cells.json)
usage: CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- python3 -I results/pusht_planning_ptc/tests/test_pp_cells.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PP = HERE.parent
SCRIPT = PP / "pp_cells.py"
TD = Path(tempfile.mkdtemp(prefix="ppcells_"))
FAILS, N = [], [0]
ROWS = {"A": ("deq", "ptc", "deq1"), "B": ("deq", "ptc"), "C": ("deq", "ptc")}


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({info})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def make_runs(name, cells="ABC", stage1="STAGE1_DONE", skip=(), gpu="NVIDIA GeForce RTX 3060"):
    R = TD / name
    (R / "stage1").mkdir(parents=True)
    if stage1:
        (R / "stage1" / stage1).write_text("x\n")
    hosts = ["host0", "host1", "host2"]
    for cell in cells:
        for i, row in enumerate(ROWS[cell]):
            if f"{cell}_{row}" in skip:
                continue
            d = R / "plan" / f"{cell}_{row}"
            d.mkdir(parents=True)
            for f in ("plan.json", "plan.npz"):
                (d / f).write_bytes(b"\x00not a value file\x00")
                os.chmod(d / f, 0)
            (d / "host.json").write_text(json.dumps({"host": hosts[i % 3], "gpu": gpu, "torch": "2.3.0+cu121"}))
    return R


def run(R, *extra):
    p = subprocess.run([sys.executable, "-I", str(SCRIPT), str(R), *extra], capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def markers(R):
    return sorted(p.name for p in Path(R).glob("CELL_*_DONE"))


def unlock(R):
    for p in Path(R).rglob("plan.*"):
        os.chmod(p, 0o644)


def t1():
    for s in ("SHA256SUMS_pp_eval", "SHA256SUMS_pp_train", "SHA256SUMS_pp_eval_v2", "SHA256SUMS_pp_eval_v3", "SHA256SUMS_pp_cells"):
        p = subprocess.run(["sha256sum", "-c", s], cwd=PP, capture_output=True, text=True)
        check(f"1 {s} -c", p.returncode == 0, p.stdout[-300:] + p.stderr[-300:])
    names = {l.split()[1] for l in (PP / "SHA256SUMS_pp_cells").read_text().split("\n") if l.strip()}
    check("1 SHA256SUMS_pp_cells files", names == {"pp_cells.py", "tests/test_pp_cells.py", "README_pp_cells.md"}, str(names))


def t2():
    R = make_runs("all")
    rc, out = run(R)
    check("2 exit 0", rc == 0, out)
    check("2 three markers", markers(R) == ["CELL_A_DONE", "CELL_B_DONE", "CELL_C_DONE"], str(markers(R)))
    t = (R / "CELL_A_DONE").read_text().strip()
    check("2 marker holds a UTC time", len(t) == 20 and t.endswith("Z") and t[10] == "T", t)
    j = json.loads((R / "cells.json").read_text())
    check("2 cells.json hosts", [j["cells"]["A"]["rows"][r]["host"] for r in ROWS["A"]] == ["host0", "host1", "host2"], str(j["cells"]["A"]))
    check("2 no tmp left", not list(R.glob("*.tmp")), str(list(R.glob("*.tmp"))))
    unlock(R)


def t3():
    R = make_runs("noA", skip=("A_deq1",))
    rc, out = run(R)
    check("3 exit 1", rc == 1, out)
    check("3 no CELL_A_DONE, B and C written", markers(R) == ["CELL_B_DONE", "CELL_C_DONE"], str(markers(R)))
    check("3 reason names A_deq1", "A_deq1: no row folder" in out, out)
    unlock(R)


def t4():
    for f in ("plan.json", "plan.npz", "host.json"):
        for kind in ("missing", "empty"):
            R = make_runs(f"f_{f}_{kind}")
            p = R / "plan" / "B_ptc" / f
            os.chmod(p, 0o644)
            if kind == "missing":
                p.unlink()
            else:
                p.write_bytes(b"")
            rc, out = run(R)
            want = f"B_ptc: no {f}" if kind == "missing" else f"B_ptc: {f} is empty"
            check(f"4 {f} {kind}: no CELL_B_DONE", rc == 1 and "CELL_B_DONE" not in markers(R) and "CELL_A_DONE" in markers(R), out)
            check(f"4 {f} {kind}: reason", want in out, out)
            unlock(R)


def t5():
    R = make_runs("c3090", gpu="NVIDIA GeForce RTX 3090")
    rc, out = run(R)
    check("5 RTX 3090: no markers, exit 1", rc == 1 and markers(R) == [], out)
    check("5 RTX 3090: reason", "card 'NVIDIA GeForce RTX 3090' is not RTX 3060" in out, out)
    rc, out = run(R, "--card", "RTX 3090")
    check("5 --card RTX 3090: markers", rc == 0 and len(markers(R)) == 3, out)
    unlock(R)
    R = make_runs("cbad")
    (R / "plan" / "A_ptc" / "host.json").write_text("{not json")
    (R / "plan" / "B_deq" / "host.json").write_text(json.dumps({"host": "host1"}))
    rc, out = run(R)
    check("5 bad host.json: only C", rc == 1 and markers(R) == ["CELL_C_DONE"], out)
    check("5 bad host.json: reasons", "A_ptc: host.json does not load" in out and "B_deq: card None is not RTX 3060" in out, out)
    unlock(R)


def t6():
    R = make_runs("cskip", cells="AB")
    (R / "C_SKIPPED").write_text("x\n")
    rc, out = run(R)
    check("6 C_SKIPPED: exit 0, A B written", rc == 0 and markers(R) == ["CELL_A_DONE", "CELL_B_DONE"], out)
    check("6 C_SKIPPED: said", "cell C: not run, RUNS/C_SKIPPED" in out, out)
    unlock(R)
    R = make_runs("cmiss", cells="AB")
    rc, out = run(R)
    check("6 no C rows, no C_SKIPPED: exit 1", rc == 1 and markers(R) == ["CELL_A_DONE", "CELL_B_DONE"], out)
    check("6 no C rows: reason", "C_deq: no row folder" in out and "C_ptc: no row folder" in out, out)
    unlock(R)


def t7():
    R = make_runs("div", cells="A", stage1="PTC_DIVERGED", skip=("A_ptc",))
    rc, out = run(R)
    check("7 diverged: exit 0, CELL_A_DONE only", rc == 0 and markers(R) == ["CELL_A_DONE"], out)
    j = json.loads((R / "cells.json").read_text())
    check("7 diverged: A rows deq, deq1", list(j["cells"]["A"]["rows"]) == ["deq", "deq1"], str(j["cells"]["A"]))
    check("7 diverged: B and C said", "cell B: not run, PT-C diverged" in out and "cell C: not run, PT-C diverged" in out, out)
    unlock(R)


def t8():
    R = make_runs("nostage1", stage1=None)
    rc, out = run(R)
    check("8 no stage1 marker: exit 2, nothing written", rc == 2 and markers(R) == [] and not (R / "cells.json").exists(), out)
    unlock(R)
    rc, out = run(TD / "absent")
    check("8 no RUNS: exit 2", rc == 2 and not (TD / "absent").exists(), out)


def t9():
    R = make_runs("keep")
    (R / "CELL_A_DONE").write_text("2026-01-01T00:00:00Z\n")
    rc, out = run(R)
    check("9 existing marker not rewritten", rc == 0 and (R / "CELL_A_DONE").read_text() == "2026-01-01T00:00:00Z\n", out)
    check("9 existing marker said", "cell A: CELL_A_DONE exists" in out, out)
    unlock(R)
    shutil.rmtree(R / "plan" / "A_deq")
    rc, out = run(R)
    check("9 existing marker with a missing row: kept, exit 1", rc == 1 and (R / "CELL_A_DONE").read_text() == "2026-01-01T00:00:00Z\n", out)
    check("9 check failure printed", "CELL_A_DONE exists but the check fails" in out and "A_deq: no row folder" in out, out)


def t10():
    R = make_runs("dry")
    rc, out = run(R, "--dry")
    check("10 --dry: exit 0, nothing written", rc == 0 and markers(R) == [] and not (R / "cells.json").exists(), out)
    check("10 --dry: said", out.count("would be written (--dry)") == 3, out)
    unlock(R)


try:
    for t in (t1, t2, t3, t4, t5, t6, t7, t8, t9, t10):
        t()
finally:
    for p in TD.rglob("plan.*"):
        try:
            os.chmod(p, 0o644)
        except OSError:
            pass
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
