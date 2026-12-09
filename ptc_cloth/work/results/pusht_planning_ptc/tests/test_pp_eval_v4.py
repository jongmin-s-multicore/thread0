"""Test of pp_videos_v2.py and run_pp_eval_v4.sh (PushT planning videos with the goal files by sha256; Coder 2026-12-08). CPU. No result value is printed.
  1 SHA256SUMS_pp_eval_v4 holds the new files; the passed sets unchanged; bash -n
  2 mapping on the real plan folder of runs/pusht_planning_ptc_3060: every written goal path that is not on this machine maps to the same name in RUNS/targets
    whose sha256 equals the plan.json's
  3 a copy of the targets folder with one file changed: mapping stops
  4 a small video run (cell A, one episode; cwd thread0-pusht-lh, env sourced) into a temporary folder: videos.json and videos_v2.json with the mapping
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/pusht_planning_ptc/tests/test_pp_eval_v4.py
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
ROOT = PP.parents[1]
PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
REPO = ROOT / "thread0-pusht-lh"
RUNS = ROOT / "runs" / "pusht_planning_ptc_3060"
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="pp_eval_v4_", dir=base))
FAILS, N = [], [0]


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-500:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def env():
    p = subprocess.run(["bash", "-c", "source repro/env.sh >/dev/null 2>&1; env -0"], cwd=REPO, capture_output=True)
    e = dict(kv.split("=", 1) for kv in p.stdout.decode().split("\0") if "=" in kv)
    e.update(CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), OMP_NUM_THREADS="4", PP_RUNS=str(RUNS))
    return e


ENV = env()


def run(args, code=None):
    cmd = [str(PY)] + (["-c", code] if code else []) + [str(x) for x in args]
    return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, env=ENV)


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_pp_eval_v4", "SHA256SUMS_pp_eval_v3", "SHA256SUMS_pp_eval_v2", "SHA256SUMS_pp_eval"], cwd=PP, capture_output=True, text=True)
    check("1 sha256 of v4 and the passed sets", p.returncode == 0, p.stdout[-300:] + p.stderr)
    names = {l.split()[1] for l in open(PP / "SHA256SUMS_pp_eval_v4") if l.strip()}
    check("1 SHA256SUMS_pp_eval_v4 files", names == {"pp_videos_v2.py", "run_pp_eval_v4.sh", "tests/test_pp_eval_v4.py", "README_pp_eval_v4.md"}, names)
    check("1 bash -n", subprocess.run(["bash", "-n", str(PP / "run_pp_eval_v4.sh")]).returncode == 0)


MAP = r'''
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import pp_videos_v2 as V
try:
    m = V.mapping(sys.argv[2], sys.argv[3])
    print("RESULT " + json.dumps({"n": len(m), "local_ok": all(Path(l).exists() and (Path(w).exists() or Path(l).parent == Path(sys.argv[3])) for w, (l, s) in m.items()),
          "moved": sum(1 for w, (l, s) in m.items() if w != l)}))
except SystemExit as e:
    print("RESULT " + json.dumps({"stopped": str(e)[:80]}))
'''


def res(p):
    line = [l for l in p.stdout.split("\n") if l.startswith("RESULT ")]
    return json.loads(line[-1][7:]) if line else {}


def t2_3():
    r = res(run([PP, RUNS / "plan", RUNS / "targets"], MAP))
    check("2 mapping on the real plan folder: goal files found by sha256", r.get("n", 0) >= 1 and r.get("local_ok") is True and r.get("moved", 0) >= 1, r)
    bad = TD / "targets"
    shutil.copytree(RUNS / "targets", bad, symlinks=False)
    f = bad / "targets_A.pkl"
    f.write_bytes(f.read_bytes() + b"x")
    r = res(run([PP, RUNS / "plan", bad], MAP))
    check("3 a changed goal file stops the mapping", "stopped" in r, r)


def t4():
    out = TD / "videos"
    p = run([PP / "pp_videos_v2.py", "--out", out, "--plan", RUNS / "plan", "--targets_dir", RUNS / "targets", "--first", json.dumps({"A": 1})])
    j = json.load(open(out / "videos_v2.json")) if (out / "videos_v2.json").exists() else {}
    check("4 small video run: videos.json and videos_v2.json with the mapping", p.returncode == 0 and (out / "videos.json").exists() and len(j.get("mapping", {})) >= 1,
          p.stderr[-500:])


try:
    for t in (t1, t2_3, t4):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
