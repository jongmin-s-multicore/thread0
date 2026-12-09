"""Test of lr_clip_v2.py (Engineer record 12; Coder0 2026-12-08). CPU, made-up files; no value of a real run is printed.
  1 SHA256SUMS_lr_clip_v2 holds the three files
  2 a float32 step differing by 1e-7 (below lr_eval's 1e-6) is counted here; an equal step is not; the six dims only (pick columns 3, 7 ignored)
  3 main() on a made-up size: keys, shapes, windows (steps 20, 100, 200 -> shares 1/45, 1/80, 1/125), recount_equals_json true and exit 0; a json with a wrong
    clipped_steps gives exit 1 with the file written; a second run stops
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/long_rollout/tests/test_lr_clip_v2.py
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
TD = Path(tempfile.mkdtemp(prefix="lr_clip_", dir=base))
FAILS, N = [], [0]


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-500:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_lr_clip_v2"], cwd=LR, capture_output=True, text=True)
    check("1 SHA256SUMS_lr_clip_v2", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(LR / "SHA256SUMS_lr_clip_v2") if l.strip()}
    check("1 files", names == {"lr_clip_v2.py", "tests/test_lr_clip_v2.py", "README_lr_clip_v2.md"}, names)


CODE = r'''
import json, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
bad = int(sys.argv[2])
import lr_clip_v2 as V
E = V.E
c = np.zeros((275, 8), np.float32); c[:, [3, 7]] = 1; c[:, 0] = 0.001
a = c.copy()
for t in (20, 100, 200):
    a[t, 5] = c[t, 5] + np.float32(1e-7)
a[30, 3] = 0.5
d = (a[20].astype(np.float64) - c[20].astype(np.float64))[5]
metas = {"video_path": "episode_00000.mp4", "number": 0, "actions": a.tolist(), "commanded_actions": c.tolist(), "clipped_steps": 3 if not bad else 4}
E.LR_STORE.mkdir(parents=True); E.LR_RUNS.mkdir(parents=True)
(E.LR_DATA / "a420_long" / ".meta").mkdir(parents=True)
json.dump(metas, open(E.LR_DATA / "a420_long" / ".meta" / "episode_00000.json", "w"))
np.savez(E.LR_STORE / "prep_a420.npz", names=np.array(["episode_00000.mp4"]))
cl = V.clipped(metas)
rc = V.main()
j = json.load(open(E.LR_RUNS / "prep_clip_v2.json"))
try:
    V.main(); again = False
except SystemExit:
    again = True
s = j["sizes"]["a420"]
print("RESULT " + json.dumps({"diff_small": bool(0 < abs(d) < 1e-6), "count": int(cl.sum()), "t30": bool(cl[30]), "rc": rc, "again": again,
                              "shape": [len(s["clipped"]), len(s["clipped"][0])], "all": s["recount_equals_json"], "med": s["median_share"],
                              "keys": sorted(s), "raw": j["raw_steps"], "sha": sorted(j["code_sha256"])}))
'''


def run(tag, bad):
    d = TD / tag
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), LR_STORE=str(d / "store"), LR_RUNS=str(d / "runs"), LR_DATA=str(d / "data"))
    d.mkdir()
    p = subprocess.run([str(PY), "-c", CODE, str(LR), str(bad)], capture_output=True, text=True, env=env, cwd=str(d))
    line = [l for l in p.stdout.split("\n") if l.startswith("RESULT ")]
    return json.loads(line[-1][7:]) if line else {"stderr": p.stderr[-600:]}


def t23():
    r = run("good", 0)
    check("2 a 1e-7 step is counted; pick column ignored", r.get("diff_small") is True and r.get("count") == 3 and r.get("t30") is False, r)
    m = r.get("med", {})
    check("3 windows: 1/45, 1/80, 1/125", bool(m) and abs(m["W1"] - 1 / 45) < 1e-12 and abs(m["W2"] - 1 / 80) < 1e-12 and abs(m["W3"] - 1 / 125) < 1e-12, r)
    check("3 keys, shapes, recount true, exit 0, second run stops", r.get("shape") == [1, 275] and r.get("all") is True and r.get("rc") == 0 and r.get("again") is True
          and {"episodes", "names", "numbers", "clipped", "recount_equals_json", "recount_per_episode", "raw_steps", "tol", "dtype", "window_share", "median_share"} <= set(r.get("keys", []))
          and r.get("raw") == {"W1": [15, 59], "W2": [60, 139], "W3": [140, 264]}, r)
    r2 = run("bad", 1)
    check("3 a wrong json count: exit 1, file written", r2.get("rc") == 1 and r2.get("all") is False, r2)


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
