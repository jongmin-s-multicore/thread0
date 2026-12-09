"""Test of H-pview v2 (pm_pview_v2.py, run_pm_pview_v2.sh; Engineer's record 20261208_ptc_pview.md 5; Coder 2026-12-08). CPU, small. No result value printed.
  1 SHA256SUMS_pm_pview_v2 holds the new files; SHA256SUMS_pm_pview unchanged; bash -n
  2 subspace2 against the exact PCA on made-up data (3,000 rows x 600 columns, a slowly decaying spectrum 0.995^i): the smallest cosine of the principal angles between its
    64 axes and the exact top 64 >= 0.999, converged true with passes, min_cos, max_ritz_change recorded; v1's subspace on the same data stays below 0.9
    (the check can fail)
  3 the whole small pipeline (prep of v1, fit of v2; one fit episode per size, two per read set): the four outputs; probe.json pca.{q,p} has converged,
    passes, min_cos, max_ritz_change, rows; "excluded" has fit_rows, fit_rows_excluded_px, tau_frames_excluded_px; q4.json tau_frames_excluded_px; the row
    files rows_q.npy and rows_p.npy have fit_rows - fit_rows_excluded_px rows; code_sha256 has both files
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_pview_v2.py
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
PM = HERE.parent
ROOT = PM.parents[1]
PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
REPO = ROOT / "thread0-clothsize"
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="pm_pview_v2_", dir=base))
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


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_pm_pview_v2", "SHA256SUMS_pm_pview"], cwd=PM, capture_output=True, text=True)
    check("1 sha256 of v2 and v1", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(PM / "SHA256SUMS_pm_pview_v2") if l.strip()}
    check("1 SHA256SUMS_pm_pview_v2 files", names == {"pm_pview_v2.py", "run_pm_pview_v2.sh", "tests/test_pm_pview_v2.py", "README_pm_pview_v2.md"}, names)
    check("1 bash -n", subprocess.run(["bash", "-n", str(PM / "run_pm_pview_v2.sh")]).returncode == 0)


PCA = r'''
import json, sys, numpy as np
sys.path.insert(0, sys.argv[1])
import pm_pview_v2 as V2
rng = np.random.default_rng(1)
N, D = 3000, 600
U = np.linalg.qr(rng.normal(size=(D, D)))[0]
sv = 50.0 * 0.995 ** np.arange(D)
X = (rng.normal(size=(N, D)) * sv) @ U.T + rng.normal(size=D)
def blocks():
    for s in range(0, N, 500):
        yield X[s:s + 500]
mean, axes, rec = V2.subspace2(blocks, D)
Xc = X - X.mean(0)
val, vec = np.linalg.eigh(Xc.T @ Xc)
top = vec[:, np.argsort(val)[::-1][:64]]
cos2 = float(np.linalg.svd(top.T @ axes, compute_uv=False).min())
_, axes1, _ = V2.V1.subspace(blocks, D)
cos1 = float(np.linalg.svd(top.T @ axes1, compute_uv=False).min())
print("RESULT " + json.dumps({"cos2": cos2, "cos1": cos1, "rec": sorted(rec), "converged": rec["converged"]}))
'''


def res(p):
    line = [l for l in p.stdout.split("\n") if l.startswith("RESULT ")]
    return json.loads(line[-1][7:]) if line else {}


def t2():
    p = run([PM], PCA)
    r = res(p)
    check("2 subspace2 = the exact top-64 PCA (min cos >= 0.999), converged, record", r.get("cos2", 0) >= 0.999 and r.get("converged") is True
          and {"passes", "min_cos", "max_ritz_change", "converged", "rows", "vectors", "rule"} <= set(r.get("rec", [])), (r, p.stderr[-300:]))
    check("2 v1's subspace on the same data is not the PCA (min cos < 0.9): the check can fail", r.get("cos1", 1) < 0.9, r)


def t3():
    p = run([PM / "pm_pview_v2.py", "prep", "--threads", 4, "--max_fit", 1, "--max_eps", 2])
    check("3 prep through v2 (v1's command)", p.returncode == 0, p.stderr[-300:])
    p = run([PM / "pm_pview_v2.py", "fit", "--threads", 4, "--max_fit", 1, "--max_eps", 2])
    have = all((OUTD / f).exists() for f in ("probe.npz", "probe.json", "q4.npz", "q4.json"))
    check("3 fit v2: the four outputs", p.returncode == 0 and have, p.stderr[-500:])
    if not have:
        return
    j, qj = json.load(open(OUTD / "probe.json")), json.load(open(OUTD / "q4.json"))
    ex = j.get("excluded", {})
    rq = np.load(STORE / "rows_q.npy", mmap_mode="r")
    rp = np.load(STORE / "rows_p.npy", mmap_mode="r")
    ok = (all({"converged", "passes", "min_cos", "max_ritz_change", "rows"} <= set(j["pca"][k]) for k in ("q", "p"))
          and {"fit_rows", "fit_rows_excluded_px", "tau_frames_excluded_px"} <= set(ex) and "tau_frames_excluded_px" in qj
          and rq.shape[0] == rp.shape[0] == ex["fit_rows"] - ex["fit_rows_excluded_px"] == j["pca"]["q"]["rows"]
          and {"pm_pview.py", "pm_pview_v2.py"} <= set(j["code_sha256"]) and j["v_p"]["passed"] is True and j["v_leak"]["passed"] is True)
    check("3 probe.json pca record, excluded counts, row files, code sha", ok, (j.get("pca"), ex))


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
