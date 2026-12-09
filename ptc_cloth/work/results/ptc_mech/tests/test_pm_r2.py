"""Test of R2 (pm_r2.py, run_pm_r2.sh; design 27.4, 27.5, 28; recipe split 16.2, 16.3; Coder 2026-12-08). CPU. No result value is printed.
  1 SHA256SUMS_pm_r2 holds the new files; the recipe split, colab_seeds and LC6-patch sets unchanged; bash -n
  2 vckpt on the real Colab fetch copy: passed, twelve files listed and equal, ten weights loaded and finite
  3 venv routes the label: an A100 file against itself passes with zero differences; the json has venv_compare's keys
  4 run_pm_r2.sh in a made-up work root (results, thread0-clothsize, runs/lab, runs/lc6_patch and
    runs/lehami_cloth linked read only) with a fake python for rs_eval.py / rs_train.py:
    s0 -> ten evaluations from the fetch copy's runs into eval_s0_here, seven V-env records (real, on copies of the A100 files), R2_S0_DONE;
    a V-env record that did not pass -> STOP_venv; s3 -> TF and TFQ trained with seed 3 and five evaluations each, R2_S3_DONE; a non-finite loss twice
    -> DIVERGED_PTTF_s3 and TFQ goes on
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_r2.py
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
A100 = ROOT / "runs/lab/hardware/colab/ss/out_ptc_s0_20261203T204218Z/tree$DINO_WORK/runs/ptc_split/eval"
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="pm_r2_", dir=base))
FAILS, N = [], [0]
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", DINO_WORK=str(ROOT))


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-500:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def run(args, env=None):
    p = subprocess.run([str(PY)] + [str(x) for x in args], capture_output=True, text=True, env=env or ENV, cwd=ROOT)
    return p.returncode, p.stdout + p.stderr


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_pm_r2"], cwd=PM, capture_output=True, text=True)
    check("1 SHA256SUMS_pm_r2", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(PM / "SHA256SUMS_pm_r2") if l.strip()}
    check("1 SHA256SUMS_pm_r2 files", names == {"pm_r2.py", "run_pm_r2.sh", "tests/test_pm_r2.py", "README_pm_r2.md"}, names)
    for d, sums in (("ptc_split", ["SHA256SUMS", "SHA256SUMS_v2", "SHA256SUMS_v3", "SHA256SUMS_v4"]), ("colab_seeds", ["SHA256SUMS"]),
                    ("lc6_patch", ["SHA256SUMS_stage0", "SHA256SUMS_stage1", "SHA256SUMS_stage3_v3"])):
        p = subprocess.run(["sha256sum", "-c", "--quiet"] + sums, cwd=ROOT / "results" / d, capture_output=True, text=True)
        check(f"1 {d} unchanged", p.returncode == 0, p.stdout[-200:])
    check("1 bash -n", subprocess.run(["bash", "-n", str(PM / "run_pm_r2.sh")]).returncode == 0)


def t2_3():
    rc, out = run([PM / "pm_r2.py", "vckpt", "--out", TD / "v_ckpt.json"])
    j = json.load(open(TD / "v_ckpt.json")) if (TD / "v_ckpt.json").exists() else {}
    check("2 vckpt on the fetch copy", rc == 0 and j.get("passed") is True and len(j.get("files", {})) == 12 and all(v["equal"] for v in j["files"].values())
          and len(j.get("load", {})) == 10 and all(v["finite"] for v in j["load"].values()), out[-300:])
    f = A100 / "PTTF_s0_e26.npz"
    rc, out = run([PM / "pm_r2.py", "venv", "--arm", "PTTF", "--seed", 0, "--k", 26, "--vm", f, "--stored", f, "--out", TD / "venv_self.json"])
    j = json.load(open(TD / "venv_self.json")) if (TD / "venv_self.json").exists() else {}
    zero = j and all(v == 0 for v in j["abs_diff"]["e"].values()) and all(v == 0 for v in j["abs_diff"]["E1"].values()) and j["abs_diff"]["u_edge_a010"] == 0
    check("3 venv: a file against itself passes with zero differences", rc == 0 and j.get("passed") is True and bool(zero), out[-300:])


FAKE = r'''#!/bin/bash
if [ "${1##*/}" = rs_eval.py ]; then
  shift; declare -A A; while [ $# -gt 0 ]; do case "$1" in --*) A[${1#--}]=$2; shift 2 ;; *) shift ;; esac; done
  echo "eval ${A[run]##*/} ${A[step]}" >> "$FAKE_LOG"
  k=$(( (${A[step]} - 53014) / 2039 + 26 )); src="__A100__/$(basename "${A[run]}")_e$k.npz"
  if [ -e "$src" ]; then cp "$src" "${A[out]}"; else echo x > "${A[out]}"; fi; exit 0
fi
if [ "${1##*/}" = rs_train.py ]; then
  shift 2; declare -A A; while [ $# -gt 0 ]; do case "$1" in --resume) shift ;; --*) A[${1#--}]=$2; shift 2 ;; *) shift ;; esac; done
  echo "train ${A[arm]} ${A[seed]}" >> "$FAKE_LOG"; mkdir -p "${A[out]}"; echo '{}' > "${A[out]}/config.json"
  if [ -n "${FAKE_NONFINITE:-}" ] && [ "${A[arm]}" = TF ]; then echo "step 5" > "${A[out]}/NONFINITE"; exit 1; fi
  date > "${A[out]}/TRAIN_DONE"; exit 0
fi
exec __PY__ "$@"
'''


def root(name):
    w = TD / name
    (w / "runs").mkdir(parents=True)
    os.symlink(ROOT / "results", w / "results")
    os.symlink(ROOT / "thread0-clothsize", w / "thread0-clothsize")
    for r in ("lab", "lc6_patch", "lehami_cloth"):                      # read only: the fetch copy, vread.npz, counts.npz
        os.symlink(ROOT / "runs" / r, w / "runs" / r)
    fake = w / "fakepy"
    fake.write_text(FAKE.replace("__PY__", str(PY)).replace("__A100__", str(A100)))
    fake.chmod(0o755)
    return w, dict(ENV, DINO_WORK=str(w), PM_PY=str(fake), FAKE_LOG=str(w / "log"), LP_ROOT=str(w))


def go(env, part, **extra):
    p = subprocess.run(["bash", str(PM / "run_pm_r2.sh"), part], capture_output=True, text=True, env=dict(env, **extra))
    return p.returncode, p.stdout + p.stderr


def lines(w):
    f = w / "log"
    return f.read_text().split("\n")[:-1] if f.exists() else []


def t4():
    w, env = root("s0")
    rc, out = go(env, "s0")
    o = w / "runs/ptc_mech/r2"
    ev = sorted(Path(w / "runs/ptc_split/eval_s0_here").glob("*.npz"))
    venv = sorted(o.glob("venv_*.json"))
    ok = rc == 0 and (o / "R2_S0_DONE").exists() and len(ev) == 10 and len(venv) == 7 and all(json.load(open(f))["passed"] for f in venv)
    check("4 s0: ten evaluations, seven V-env passed, R2_S0_DONE", ok, (rc, len(ev), len(venv), out[-400:]))
    w, env = root("s0_stop")
    o = w / "runs/ptc_mech/r2"
    o.mkdir(parents=True)
    (o / "venv_PTTF_s0_e27.json").write_text(json.dumps({"passed": False}))
    rc, out = go(env, "s0")
    check("4 s0: a V-env that did not pass -> STOP_venv", rc == 3 and (o / "STOP_venv").exists() and not (o / "R2_S0_DONE").exists(), out[-300:])
    w, env = root("s3")
    rc, out = go(env, "s3")
    o = w / "runs/ptc_mech/r2"
    L = lines(w)
    ok = (rc == 0 and (o / "R2_S3_DONE").exists() and "train TF 3" in L and "train TFQ 3" in L and sum(1 for l in L if l.startswith("eval PTTF_s3")) == 5
          and sum(1 for l in L if l.startswith("eval PTTFQ_s3")) == 5)
    check("4 s3: TF and TFQ seed 3 trained and evaluated five times each", ok, (rc, L, out[-300:]))
    w, env = root("s3_div")
    rc, out = go(env, "s3", FAKE_NONFINITE="1")
    o = w / "runs/ptc_mech/r2"
    L = lines(w)
    ok = (rc == 0 and (o / "DIVERGED_PTTF_s3").exists() and (w / "train_runs/ptc_split/PTTF_s3_try1").exists() and not any(l.startswith("eval PTTF_s3") for l in L)
          and sum(1 for l in L if l.startswith("eval PTTFQ_s3")) == 5)
    check("4 s3: TF non-finite twice -> DIVERGED_PTTF_s3, TFQ goes on", ok, (rc, L, out[-300:]))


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
