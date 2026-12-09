"""Test of the long-rollout report version 2 (lr_eval_v2.py; Coder0 2026-12-08). CPU, made-up files in a temporary folder; no value of a real run is printed.
  1 SHA256SUMS_lr_eval_v2 holds the three files; SHA256SUMS_lr_eval (version 1) still checks
  2 equal episode numbers (a160 6, a420 6): version 2's d_k, u and marks equal version 1's
  3 a420 with 4 episodes, a160 with 6 (Real px 600 and 300): version 2's d_k is ln 2 at every k (the mean rule); version 1's is |ln(4 x 600 / (6 x 300))|;
    version 2 writes report_v2/values.json with "version" lr_eval_v2 and leaves report/ (version 1) as it was; a second version-2 report stops
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/long_rollout/tests/test_lr_eval_v2.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
LR = HERE.parent
ROOT = LR.parents[1]
PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="lr_eval_v2_", dir=base))
FAILS, N = [], [0]


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-600:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


MAKE = r'''
import json, math, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
n420 = int(sys.argv[2])
import lr_eval as E
store, runs = E.LR_STORE, E.LR_RUNS
store.mkdir(parents=True); (runs / "eval").mkdir(parents=True)
real = {"ind": 200.0, "a160": 300.0, "a420": 600.0}
for s, v in real.items():
    n = n420 if s == "a420" else 6
    px = np.full((n, 56), v)
    np.savez(store / f"prep_{s}.npz", names=np.array([f"e{i}" for i in range(n)]), numbers=np.arange(n), px_real=px, px_encdec=px.copy(), raw_act=np.zeros((n, 276, 6), np.float32))
U = {"C": 0.5, "B": 0.8, "M": 0.6}
for row, seeds in E.SEEDS.items():
    for k in seeds:
        arr = {}
        for s, v in real.items():
            n = n420 if s == "a420" else 6
            px = np.full((n, 56), np.nan); px[:, 4:54] = v
            if s == "a420":
                px[:, 4:54] = 600.0 * np.exp(-U[row] * math.log(2.0))
            arr[f"px/roll/{s}"] = px
        np.savez(runs / "eval" / f"{row}_s{k}.npz", meta=np.array(json.dumps({"V-repro": {"passed": True}})), **arr)
assert E.main(["report"]) == 0
v1 = json.load(open(runs / "report" / "values.json"))
v1_sha = E._sha(runs / "report" / "values.json")
import lr_eval_v2 as E2
assert E2.main(["report"]) == 0
v2 = json.load(open(runs / "report_v2" / "values.json"))
try:
    E2.main(["report"]); again = False
except SystemExit:
    again = True
a1, a2 = v1["sizes"]["a420"], v2["sizes"]["a420"]
print("RESULT " + json.dumps({"d1": a1["d_k"][:3], "d2": a2["d_k"][:3], "u1": a1["rows"]["C_s0"]["u"]["W1"]["value"], "u2": a2["rows"]["C_s0"]["u"]["W1"]["value"],
                              "m1": v1["marks"]["a420"], "m2": v2["marks"]["a420"], "ver": v2.get("version"), "v1_same": E._sha(runs / "report" / "values.json") == v1_sha,
                              "again": again, "sha_v2": "lr_eval_v2.py" in v2["code_sha256"]}))
'''


def run(n420, tag):
    d = TD / tag
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), OMP_NUM_THREADS="2", LR_STORE=str(d / "store"), LR_RUNS=str(d / "runs"),
               LR_DATA=str(d / "data"), LR_M4F_VALUES=str(d / "none.json"))
    d.mkdir()
    p = subprocess.run([str(PY), "-c", MAKE, str(LR), str(n420)], capture_output=True, text=True, env=env, cwd=str(d))
    line = [l for l in p.stdout.split("\n") if l.startswith("RESULT ")]
    return json.loads(line[-1][7:]) if line else {"stderr": p.stderr[-800:]}


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_lr_eval_v2"], cwd=LR, capture_output=True, text=True)
    check("1 SHA256SUMS_lr_eval_v2", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(LR / "SHA256SUMS_lr_eval_v2") if l.strip()}
    check("1 SHA256SUMS_lr_eval_v2 files", names == {"lr_eval_v2.py", "tests/test_lr_eval_v2.py", "README_lr_eval_v2.md"}, names)
    check("1 version 1 unchanged", subprocess.run(["sha256sum", "-c", "SHA256SUMS_lr_eval"], cwd=LR, capture_output=True).returncode == 0)


def t2():
    r = run(6, "equal")
    ok = r.get("d1") and all(abs(a - b) < 1e-12 for a, b in zip(r["d1"], r["d2"])) and abs(r["u1"] - r["u2"]) < 1e-12 and r["m1"] == r["m2"]
    check("2 equal n: version 2 = version 1 (d, u, marks)", bool(ok), r)


def t3():
    import math
    r = run(4, "unequal")
    check("3 n 4 vs 6: version 2 d = ln 2", bool(r.get("d2")) and all(abs(x - math.log(2)) < 1e-12 for x in r["d2"]), r)
    check("3 n 4 vs 6: version 1 d = |ln(4 x 600 / (6 x 300))|", bool(r.get("d1")) and all(abs(x - abs(math.log(2400 / 1800))) < 1e-12 for x in r["d1"]), r)
    check("3 version 2 u = 0.5 (the made-up C), marks present", r.get("u2") is not None and abs(r["u2"] - 0.5) < 1e-12 and bool(r.get("m2")), r)
    check("3 report_v2 has version and its sha; report/ unchanged; a second v2 report stops",
          r.get("ver") == "lr_eval_v2" and r.get("sha_v2") is True and r.get("v1_same") is True and r.get("again") is True, r)


try:
    for t in (t1, t2, t3):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
