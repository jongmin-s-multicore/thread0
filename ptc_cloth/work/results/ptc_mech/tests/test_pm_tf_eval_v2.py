"""Test of pm_tf_eval_v2.py and run_pm_tf_eval_v2.sh (the outside E5's slim; Engineer and Lab 2026-12-08; Coder). CPU, no model built. No value is printed.
  1 SHA256SUMS_pm_tf_eval (passed) unchanged; SHA256SUMS_pm_tf_eval_v2 holds the new files; bash -n; the runner differs from version 1 only in the comment
    lines, the sha line and the file name pm_tf_eval_v2.py
  2 spec_of("E5", "out", <states>) gives runs/ptc_mech/e5_train/cloth_sim_slim_h4.pt and passes the sha256 check; the other row-versions equal version 1's
  3 a missing slim stops (PM_TF_E5_OUT_SLIM to a missing path); a slim with another sha256 stops
  4 version 1's commands pass through (build --help, eval --help, collect --help, choice --help)
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -p MemoryMax=8G python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python \
         results/ptc_mech/tests/test_pm_tf_eval_v2.py
"""
import difflib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PM = HERE.parent
ROOT = PM.parents[1]
PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
REPO = ROOT / "thread0-clothsize"
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="pm_tf_eval_v2_", dir=base))
FAILS, N = [], [0]


def sourced_env():
    p = subprocess.run(["bash", "-c", "source repro/env.sh >/dev/null 2>&1; env -0"], cwd=REPO, capture_output=True)
    env = dict(kv.split("=", 1) for kv in p.stdout.decode().split("\0") if "=" in kv)
    env.update(CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), OMP_NUM_THREADS="4")
    return env


ENV = sourced_env()


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-500:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def run(args, env=None):
    p = subprocess.run([str(PY)] + [str(x) for x in args], cwd=REPO, capture_output=True, text=True, env=env or ENV)
    return p.returncode, p.stdout + p.stderr


SPEC = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
import pm_tf_eval_v2 as V2
V1 = V2.V1
v = V2.spec_of("E5", "out", sys.argv[2])
others = {f"{r}/{ver}": V1.spec_of(r, ver, "") == V2.spec_of(r, ver, "") for r, ver in (("E5", "mm"), ("E4", "local"))}
print("RESULT " + json.dumps({"slim": v["slim"], "states": v["states"], "others_equal": others}))
'''


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_pm_tf_eval", "SHA256SUMS_pm_tf_eval_v2"], cwd=PM, capture_output=True, text=True)
    check("1 SHA256SUMS_pm_tf_eval, _v2", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(PM / "SHA256SUMS_pm_tf_eval_v2") if l.strip()}
    check("1 SHA256SUMS_pm_tf_eval_v2 files", names == {"pm_tf_eval_v2.py", "run_pm_tf_eval_v2.sh", "tests/test_pm_tf_eval_v2.py", "README_pm_tf_eval_v2.md"}, names)
    check("1 bash -n", subprocess.run(["bash", "-n", str(PM / "run_pm_tf_eval_v2.sh")]).returncode == 0)
    a = [l for l in open(PM / "run_pm_tf_eval.sh").read().split("\n") if not l.startswith("#")]
    b = [l for l in open(PM / "run_pm_tf_eval_v2.sh").read().split("\n") if not l.startswith("#")]
    d = [l for l in difflib.ndiff(a, b) if l.startswith(("- ", "+ "))]
    rm = [l[2:] for l in d if l.startswith("- ")]
    ad = [l[2:] for l in d if l.startswith("+ ")]
    ok = len(rm) == len(ad) and all(x.replace("SHA256SUMS_pm_tf_eval_v2 ", "").replace("pm_tf_eval_v2.py", "pm_tf_eval.py") == y for x, y in zip(ad, rm))
    check("1 the runner differs only in the sha line and the file name", ok, (rm, ad))


def t2_3():
    (TD / "spec.py").write_text(SPEC)
    rc, out = run([TD / "spec.py", PM, TD / "states"])
    line = [l for l in out.split("\n") if l.startswith("RESULT ")]
    r = json.loads(line[-1][7:]) if line else {}
    check("2 E5 out slim is e5_train's and passes the sha check", rc == 0 and r.get("slim") == str(ROOT / "runs/ptc_mech/e5_train/cloth_sim_slim_h4.pt")
          and r.get("states") == str(TD / "states"), out[-300:])
    check("2 the other row-versions equal version 1's", r.get("others_equal") == {"E5/mm": True, "E4/local": True}, r)
    rc, out = run([TD / "spec.py", PM, TD / "states"], env=dict(ENV, PM_TF_E5_OUT_SLIM=str(TD / "missing.pt")))
    check("3 a missing slim stops", rc != 0 and "is not there" in out, out[-200:])
    (TD / "other.pt").write_bytes(b"not the slim")
    rc, out = run([TD / "spec.py", PM, TD / "states"], env=dict(ENV, PM_TF_E5_OUT_SLIM=str(TD / "other.pt")))
    check("3 a slim with another sha256 stops", rc != 0 and "has sha256" in out, out[-200:])


def t4():
    for c in ("build", "eval", "collect", "choice"):
        rc, out = run([PM / "pm_tf_eval_v2.py", c, "--help"])
        check(f"4 {c} --help passes through", rc == 0 and "usage" in out, out[-200:])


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
