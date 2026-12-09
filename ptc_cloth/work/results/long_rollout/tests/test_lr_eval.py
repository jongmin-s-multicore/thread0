"""Test of the long-rollout evaluation (lr_eval.py; design results/lab/design/20261208_long_rollout/design.md 3-7, 12, 14; Coder 2026-12-08). CPU, made-up
prep and eval files in a temporary folder (no model, no generation). No result value of a real run is printed.
  1 SHA256SUMS_lr_eval holds the files; bash -n of the runner
  2 constants: RAW = raw 0, 5, ..., 275 (56 frames); windows W1 1-9, W2 10-25, W3 26-50; clip steps W1 15-59, W2 60-139, W3 140-264; edges a060 / a160
  3 clip_windows: a made-up episode with clipped steps 20, 100, 200 gives the shares 1/45, 1/80, 1/125 and the recount equals the json
  4 vgen_actions: the same actions pass with differences 0; actions twice as large fail
  5 report on made-up files (sizes a060, ind, a160, a420; Real px 100, 200, 300, 600; Enc-Dec = Real; rows C, B, M with g = u x ln 2 at a420, u = 0.5, 0.8, 0.6):
    u(W) of every row-seed equals its u; D_B-C = 0.3 with a zero-width interval; the a420 marks "C 가 덜 옮긴다" in W1 and W2; W3 "읽지 않음 (끝 크기)" because
    a160's Real px in W3 is under 6 (V-real); C seed 2 fails G-long in W2 (its ind rollout px doubled there) and is left out of W2 (seeds 0, 1 read);
    V-cont against a made-up m4f_values.json (C 0.5, B 0.65: B differs by 0.15 -> the note); the copy row is present; values.json and tables.md are written and a second report stops
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/long_rollout/tests/test_lr_eval.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LR = HERE.parent
ROOT = LR.parents[1]
PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="lr_eval_", dir=base))
FAILS, N = [], [0]
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), OMP_NUM_THREADS="2", LR_STORE=str(TD / "store"), LR_RUNS=str(TD / "runs"), LR_DATA=str(TD / "data"),
           LR_M4F_VALUES=str(TD / "m4f_values.json"))


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-600:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def run(code, args=()):
    return subprocess.run([str(PY), "-c", code] + [str(x) for x in args], capture_output=True, text=True, env=ENV, cwd=str(TD))


def res(p):
    line = [l for l in p.stdout.split("\n") if l.startswith("RESULT ")]
    return json.loads(line[-1][7:]) if line else {"stderr": p.stderr[-800:]}


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_lr_eval"], cwd=LR, capture_output=True, text=True)
    check("1 SHA256SUMS_lr_eval", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(LR / "SHA256SUMS_lr_eval") if l.strip()}
    check("1 SHA256SUMS_lr_eval files", names == {"lr_eval.py", "run_lr_eval.sh", "tests/test_lr_eval.py", "README_lr_eval.md"}, names)
    check("1 bash -n", subprocess.run(["bash", "-n", str(LR / "run_lr_eval.sh")]).returncode == 0)


def t2():
    code = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
import lr_eval as E
print("RESULT " + json.dumps({"raw": E.RAW == list(range(0, 276, 5)) and len(E.RAW) == 56, "win": E.WINDOWS, "clip": E.CLIP_STEPS, "edge": E.EDGE}))
'''
    r = res(run(code, [LR]))
    check("2 RAW 56 frames", r.get("raw") is True, r)
    check("2 windows", r.get("win") == {"W1": [1, 9], "W2": [10, 25], "W3": [26, 50]}, r)
    check("2 clip steps", r.get("clip") == {"W1": [15, 59], "W2": [60, 139], "W3": [140, 264]}, r)
    check("2 edges", r.get("edge") == {"a010": "a060", "a026": "a060", "a040": "a060", "a200": "a160", "a248": "a160", "a420": "a160"}, r)


def t3():
    code = r'''
import json, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import lr_eval as E
a = np.zeros((275, 8), np.float32); a[:, [3, 7]] = 1.0; a[:, 0] = 1e-3
c = a.copy()
for t in (20, 100, 200):
    c[t, 5] += 1e-3
r = E.clip_windows([{"actions": a.tolist(), "commanded_actions": c.tolist(), "clipped_steps": 3}])
r2 = E.clip_windows([{"actions": a.tolist(), "commanded_actions": c.tolist(), "clipped_steps": 4}])
print("RESULT " + json.dumps({"m": r["median_share"], "eq": r["recount_equals_json"], "eq2": r2["recount_equals_json"]}))
'''
    r = res(run(code, [LR]))
    m = r.get("m", {})
    ok = m and abs(m["W1"] - 1 / 45) < 1e-12 and abs(m["W2"] - 1 / 80) < 1e-12 and abs(m["W3"] - 1 / 125) < 1e-12
    check("3 clip shares per window", bool(ok), r)
    check("3 recount equals the json (and not when it differs)", r.get("eq") is True and r.get("eq2") is False, r)


def t4():
    code = r'''
import json, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import lr_eval as E
x = np.random.default_rng(0).normal(size=(40, 65, 6)).astype(np.float32)
a, b = E.vgen_actions(x, x), E.vgen_actions(2 * x, x)
print("RESULT " + json.dumps({"same": a["passed"] and a["mean_rel_step_avg"] == 0, "double": b["passed"]}))
'''
    r = res(run(code, [LR]))
    check("4 vgen_actions: same passes, doubled fails", r.get("same") is True and r.get("double") is False, r)


MAKE = r'''
import json, os, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import lr_eval as E
store, runs = E.LR_STORE, E.LR_RUNS
store.mkdir(parents=True); (runs / "eval").mkdir(parents=True)
n = 6
real = {"a060": 100.0, "ind": 200.0, "a160": 300.0, "a420": 600.0}
for s, v in real.items():
    px = np.full((n, 56), v)
    if s == "a160":
        px[:, 3 + 26: 3 + 51] = 3.0
    np.savez(store / f"prep_{s}.npz", names=np.array([f"episode_{i:05d}.mp4" for i in range(n)]), numbers=np.arange(n), px_real=px, px_encdec=px.copy(),
             raw_act=np.zeros((n, 276, 6), np.float32))
U = {"C": 0.5, "B": 0.8, "M": 0.6}
for row, seeds in E.SEEDS.items():
    for k in seeds:
        arr = {}
        for s, v in real.items():
            px = np.full((n, 56), np.nan)
            px[:, 4:54] = v
            if s == "a420":
                d = np.log(600.0 / 300.0)
                px[:, 4:54] = 600.0 * np.exp(-U[row] * d)
            if s == "ind" and row == "C" and k == 2:
                px[:, 3 + 10: 3 + 26] = 400.0
            arr[f"px/roll/{s}"] = px
        meta = {"V-repro": {"passed": True}}
        np.savez(runs / "eval" / f"{row}_s{k}.npz", meta=np.array(json.dumps(meta)), **arr)
seeds = {str(k): {"C_u_roll": {"value": 0.5}} for k in range(3)}
json.dump({"sizes": {"pr420/a420": {"seeds": seeds, "base_u_roll": {"DINO-WM mid4": {"value": 0.65}}}}}, open(E.M4F_VALUES, "w"))
assert E.main(["report"]) == 0
V = json.load(open(runs / "report" / "values.json"))
r = V["sizes"]["a420"]
u_ok = all(abs(r["rows"][f"{row}_s{k}"]["u"][w]["value"] - U[row]) < 1e-9 for row in E.SEEDS for k in E.SEEDS[row] for w in ("W1", "W2"))
D = r["D_B_minus_C"]
rc = subprocess_rc = None
try:
    E.main(["report"]); again = False
except SystemExit:
    again = True
print("RESULT " + json.dumps({"u_ok": u_ok, "D_W1": [D["W1"]["D"]["value"], D["W1"]["D"]["lo"], D["W1"]["D"]["hi"]], "marks": V["marks"]["a420"],
                              "c_w2_seeds": r["row_values"]["C"]["W2"]["seeds"], "c_w1_seeds": r["row_values"]["C"]["W1"]["seeds"],
                              "glong_c2_w2": V["checks"]["G-long"]["C_s2"]["W2"]["passed"], "copy": "copy" in r, "tables": (runs / "report" / "tables.md").exists(),
                              "again_stops": again, "vreal_a160_w3": V["checks"]["sets"]["a160"]["W3"]["V-real_passed"],
                              "vcont": V["checks"]["V-cont"]["sizes"].get("a420")}))
'''


def t5():
    r = res(run(MAKE, [LR]))
    check("5 u(W) of every row-seed equals its made-up u (W1, W2)", r.get("u_ok") is True, r)
    d = r.get("D_W1", [None] * 3)
    check("5 D_B-C = 0.3 with a zero-width interval", d[0] is not None and all(abs(x - 0.3) < 1e-9 for x in d), r)
    check("5 a420 marks: W1, W2 'C 가 덜 옮긴다', W3 unread (edge size)",
          r.get("marks") == {"W1": "C 가 덜 옮긴다", "W2": "C 가 덜 옮긴다", "W3": "읽지 않음 (끝 크기)"}, r)
    check("5 V-real fails for a160 W3", r.get("vreal_a160_w3") is False, r)
    check("5 C seed 2 fails G-long in W2 and is left out there only", r.get("glong_c2_w2") is False and r.get("c_w2_seeds") == [0, 1] and r.get("c_w1_seeds") == [0, 1, 2], r)
    vc = r.get("vcont") or {}
    check("5 V-cont: C difference 0, B difference 0.15 gives the note", vc.get("new_minus_current", {}).get("C") is not None
          and abs(vc["new_minus_current"]["C"]) < 1e-9 and abs(vc["new_minus_current"]["B"] - 0.15) < 1e-9 and vc.get("note") == "새 data 의 W1 이 지금 data 와 다르다", r)
    check("5 copy row, tables.md, a second report stops", r.get("copy") is True and r.get("tables") is True and r.get("again_stops") is True, r)


try:
    for t in (t1, t2, t3, t4, t5):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
