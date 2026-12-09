"""Test of H-pview v3 (pm_pview_v3.py, run_pm_pview_v3.sh; design 14; Coder 2026-12-08). CPU, small. No result value is printed (flags, keys).
  1 SHA256SUMS_pm_pview_v3 holds the new files; v2 and v1 sets unchanged; bash -n
  2 subspace3 on made-up data (3,000 x 600, spectrum 0.995^i) with the limits made small for the test: (2, 40) -> the first run does not stop, extended
    true, converged true, the cosine to the exact top 64 >= 0.999; (2, 3) -> extended true, converged false; explained_ratio equals the exact (sum of the
    top 64 eigenvalues / trace) within relative 1e-4 when converged (the stop rule's accuracy: cos 0.999)
  3 the small pipeline (prep of v1, fit of v3): probe.json pca.{q,p} has explained_ratio, extended, pass_limits and v2's names; probe.json and q4.json have
    pm_pview_v3.py in code_sha256
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_pview_v3.py
"""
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
TD = Path(tempfile.mkdtemp(prefix="pm_pview_v3_", dir=base))
OUTD, STORE = TD / "out", TD / "store"
FAILS, N = [], [0]


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-500:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def sourced_env():
    p = subprocess.run(["bash", "-c", "source repro/env.sh >/dev/null 2>&1; env -0"], cwd=REPO, capture_output=True)
    env = dict(kv.split("=", 1) for kv in p.stdout.decode().split("\0") if "=" in kv)
    env.update(CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), OMP_NUM_THREADS="4", PM_PVIEW_OUT=str(OUTD), PM_PVIEW_STORE=str(STORE))
    return env


ENV = sourced_env()


def run(args, code=None):
    cmd = [str(PY)] + (["-c", code] if code else []) + [str(x) for x in args]
    return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, env=ENV)


def res(p):
    line = [l for l in p.stdout.split("\n") if l.startswith("RESULT ")]
    return json.loads(line[-1][7:]) if line else {}


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_pm_pview_v3", "SHA256SUMS_pm_pview_v2", "SHA256SUMS_pm_pview"], cwd=PM, capture_output=True, text=True)
    check("1 sha256 of v3, v2, v1", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(PM / "SHA256SUMS_pm_pview_v3") if l.strip()}
    check("1 SHA256SUMS_pm_pview_v3 files", names == {"pm_pview_v3.py", "run_pm_pview_v3.sh", "tests/test_pm_pview_v3.py", "README_pm_pview_v3.md"}, names)
    check("1 bash -n", subprocess.run(["bash", "-n", str(PM / "run_pm_pview_v3.sh")]).returncode == 0)


SYN = r'''
import json, sys, numpy as np
sys.path.insert(0, sys.argv[1])
import pm_pview_v3 as V3
rng = np.random.default_rng(1)
N, D = 3000, 600
U = np.linalg.qr(rng.normal(size=(D, D)))[0]
X = (rng.normal(size=(N, D)) * (50.0 * 0.995 ** np.arange(D))) @ U.T + rng.normal(size=D)
def blocks():
    for s in range(0, N, 500):
        yield X[s:s + 500]
Xc = X - X.mean(0)
val, vec = np.linalg.eigh(Xc.T @ Xc)
o = np.argsort(val)[::-1][:64]
top, exact = vec[:, o], float(val[o].sum() / np.trace(Xc.T @ Xc))
orig = V3.V2.subspace2
V3.LIMITS = (2, 40)
_, ax, r1 = V3.subspace3(orig, blocks, D)
cos1 = float(np.linalg.svd(top.T @ ax, compute_uv=False).min())
V3.LIMITS = (2, 3)
_, _, r2 = V3.subspace3(orig, blocks, D)
print("RESULT " + json.dumps({"r1": {k: r1[k] for k in ("extended", "converged")}, "first_conv": r1["first_run"]["converged"], "cos1": cos1,
      "rel": abs(r1["explained_ratio"] - exact) / exact, "r2": {k: r2[k] for k in ("extended", "converged")}, "keys": sorted(r1)}))
'''


def t2():
    r = res(run([PM], SYN))
    ok = (r.get("r1") == {"extended": True, "converged": True} and r.get("first_conv") is False and r.get("cos1", 0) >= 0.999
          and r.get("rel", 1) < 1e-4 and r.get("r2") == {"extended": True, "converged": False}
          and {"passes", "min_cos", "max_ritz_change", "converged", "extended", "pass_limits", "explained_ratio"} <= set(r.get("keys", [])))
    check("2 subspace3: extension, converged flags, exact explained ratio, v2's names", ok, {k: v for k, v in r.items() if k in ("r1", "r2", "first_conv", "keys")})


def t3():
    p = run([PM / "pm_pview_v3.py", "prep", "--threads", 4, "--max_fit", 1, "--max_eps", 2])
    check("3 prep through v3", p.returncode == 0, p.stderr[-300:])
    p = run([PM / "pm_pview_v3.py", "fit", "--threads", 4, "--max_fit", 1, "--max_eps", 2])
    f, q = OUTD / "probe.json", OUTD / "q4.json"
    if not (p.returncode == 0 and f.exists() and q.exists()):
        check("3 fit v3", False, p.stderr[-500:])
        return
    j, qj = json.load(open(f)), json.load(open(q))
    ok = (all({"explained_ratio", "extended", "pass_limits", "passes", "min_cos", "max_ritz_change", "converged"} <= set(j["pca"][k]) for k in ("q", "p"))
          and "pm_pview_v3.py" in j["code_sha256"] and "pm_pview_v3.py" in qj["code_sha256"])
    check("3 fit v3: pca record and code sha in both json", ok, sorted(j["pca"]["q"]))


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
