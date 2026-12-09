"""Test of lr_vgen_note.py (design long rollout 15; Coder0 2026-12-08). CPU, made-up files; no value of a real run is printed.
  1 SHA256SUMS_lr_vgen_note holds the three files
  2 note(): new px 108 everywhere vs current episodes 50 and 150 (mean 100): ratio 1.08 passes, cv 0.5, cv / sqrt(4) = 0.25; new 120 fails
  3 main(): made-up counts.npz, prep_a420.npz and prep.json -> vgen_note.json with the size, current set pr420/a420, ratio equal to prep.json's; a second run stops
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/long_rollout/tests/test_lr_vgen_note.py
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
TD = Path(tempfile.mkdtemp(prefix="lr_vgen_", dir=base))
FAILS, N = [], [0]
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), LR_STORE=str(TD / "store"), LR_RUNS=str(TD / "runs"), LR_COUNTS=str(TD / "counts.npz"))


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-500:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def res(p):
    line = [l for l in p.stdout.split("\n") if l.startswith("RESULT ")]
    return json.loads(line[-1][7:]) if line else {"stderr": p.stderr[-600:]}


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_lr_vgen_note"], cwd=LR, capture_output=True, text=True)
    check("1 SHA256SUMS_lr_vgen_note", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(LR / "SHA256SUMS_lr_vgen_note") if l.strip()}
    check("1 files", names == {"lr_vgen_note.py", "tests/test_lr_vgen_note.py", "README_lr_vgen_note.md"}, names)


CODE = r'''
import json, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import lr_vgen_note as V
cur = np.array([[50.0] * 13, [150.0] * 13])
a = V.note(np.full((4, 56), 108.0), cur)
b = V.note(np.full((4, 56), 120.0), cur)
E = V.E
E.LR_STORE.mkdir(parents=True); E.LR_RUNS.mkdir(parents=True)
np.savez(V.COUNTS, **{"px/pr420/a420": cur})
np.savez(E.LR_STORE / "prep_a420.npz", px_real=np.full((4, 56), 110.0))
json.dump({"sizes": {"a420": {"V-gen_px": {"ratio_new_over_current": 1.1}}}}, open(E.LR_RUNS / "prep.json", "w"))
assert V.main() == 0
j = json.load(open(E.LR_RUNS / "vgen_note.json"))
try:
    V.main(); again = False
except SystemExit:
    again = True
print("RESULT " + json.dumps({"a": a, "b": b, "j": j["sizes"], "again": again}))
'''


def t23():
    r = res(subprocess.run([str(PY), "-c", CODE, str(LR)], capture_output=True, text=True, env=ENV, cwd=str(TD)))
    a, b = r.get("a", {}), r.get("b", {})
    check("2 ratio 1.08 passes, cv 0.5, cv / sqrt(4) 0.25", abs(a.get("ratio", 0) - 1.08) < 1e-12 and a.get("passed") is True
          and abs(a.get("cv_current", 0) - 0.5) < 1e-12 and abs(a.get("cv_over_sqrtN", 0) - 0.25) < 1e-12 and a.get("N") == 4, r)
    check("2 ratio 1.2 fails", b.get("passed") is False, r)
    j = r.get("j", {}).get("a420", {})
    check("3 vgen_note.json: a420, pr420/a420, ratio equals prep.json", j.get("current_set") == "pr420/a420" and j.get("ratio_equals_prep_json") is True, r)
    check("3 a second run stops", r.get("again") is True, r)


try:
    for t in (t1, t23):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
