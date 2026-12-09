"""Test of the Push Sand rollout token error (po_sand_zroll.py, run_po_sand_zroll.sh; Lab 2026-12-08; Coder2). CPU, two episodes per group, made-up sand
statistics (zeros and ones) and a made-up PT-C run (initial weights of seed 0), temporary folder. No result value is printed.
  1 SHA256SUMS_po_sand_zroll holds the new files; the passed po_sand sets unchanged; bash -n
  2 eval DINOWM and PTC after the stored evaluation (po_sand_eval.py eval, --eps 2): the check passes (z1 and copy1 equal the stored ones); keys, shapes and
    NaN layout; zroll at step 4 equals z1 at step 4 (the first rollout step is the one step, both rows); copy3 at step 4 equals copy1 at step 4
  3 a stored npz whose z1 is changed in one cell: exit 3 and nothing written; a stored npz with another checkpoint sha256: stops
  4 report on six made-up zroll files: per-row means, zroll / copy3, the per-step means and PT-C - DINO-WM with its bootstrap equal an own computation
  5 run_po_sand_zroll.sh with a fake python: all six rows and report then ZROLL_DONE; a failing row -> STOP_zroll_check; a missing stored npz -> STOP_zroll_eval
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/ptc_other/tests/test_po_sand_zroll.py
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PO = HERE.parent
ROOT = PO.parents[1]
PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
REPO = ROOT / "thread0-clothsize"
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="po_sand_zroll_", dir=base))
STORE, RUNS = TD / "store", TD / "runs"
FAILS, N = [], [0]
CPU = ["--device", "cpu", "--bs", "2", "--threads", "4"]


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-500:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def sourced_env():
    p = subprocess.run(["bash", "-c", "source repro/env.sh >/dev/null 2>&1; env -0"], cwd=REPO, capture_output=True)
    env = dict(kv.split("=", 1) for kv in p.stdout.decode().split("\0") if "=" in kv)
    env.update(CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), PO_ROOT=str(ROOT), OMP_NUM_THREADS="4", PO_SAND_STORE=str(STORE), PO_RUNS=str(RUNS))
    return env


ENV = sourced_env()


def run(args, code=None, env=None):
    cmd = [str(PY)] + (["-c", code] if code else []) + [str(x) for x in args]
    return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, env=env or ENV)


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_po_sand_zroll", "SHA256SUMS_po_sand_eval", "SHA256SUMS_po_sand", "SHA256SUMS_po_sand_v2"],
                       cwd=PO, capture_output=True, text=True)
    check("1 sha256 of the zroll set and the passed po_sand sets", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(PO / "SHA256SUMS_po_sand_zroll") if l.strip()}
    check("1 SHA256SUMS_po_sand_zroll files", names == {"po_sand_zroll.py", "run_po_sand_zroll.sh", "tests/test_po_sand_zroll.py", "README_po_sand_zroll.md"}, names)
    check("1 bash -n", subprocess.run(["bash", "-n", str(PO / "run_po_sand_zroll.sh")]).returncode == 0)


MAKE = r'''
import json, sys, torch
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import po_sand_train as PT
PT.swap()
import lc6p_train as TR
run = Path(sys.argv[2]); run.mkdir(parents=True)
m = TR.M.build("PT", "C", 0)
torch.save(m.state_dict(), run / "weights_step61170.pt")
(run / "config.json").write_text(json.dumps({"kind": "PT", "arm": "C", "seed": 0}))
print("RESULT ok")
'''


def layout_ok(f):
    z = np.load(f)
    ok = True
    for g in ("ind", "ood"):
        for k in ("zroll", "z1", "copy3"):
            x = z[f"{k}/{g}"]
            ok &= x.shape == (2, 13) and np.isnan(x[:, :4]).all() and np.isfinite(x[:, 4:]).all()
        c = z[f"copy1/{g}"]
        ok &= c.shape == (2, 13) and np.isnan(c[:, 0]).all() and np.isfinite(c[:, 1:]).all() and len(z[f"episodes/{g}"]) == 2
    m = json.loads(str(z["meta"]))
    return bool(ok and m["check"]["passed"] is True)


def first_step_equal(f):
    z = np.load(f)
    return all(np.allclose(z[f"zroll/{g}"][:, 4], z[f"z1/{g}"][:, 4], rtol=1e-6, atol=0) and np.allclose(z[f"copy3/{g}"][:, 4], z[f"copy1/{g}"][:, 4], rtol=1e-6, atol=0)
               for g in ("ind", "ood"))


def t2_3():
    STORE.mkdir(parents=True)
    np.savez(STORE / "token_stats.npz", token_mean=np.zeros(384), token_std=np.ones(384), mean_mean=np.zeros(384), mean_std=np.ones(384))
    run_dir = TD / "ptc_run"
    p = run([PO, run_dir], MAKE)
    check("2 made-up PT-C run", p.returncode == 0, p.stderr[-300:])
    for row, label, extra in (("DINOWM", "DINOWM_sand", []), ("PTC", "PTC_sand_s0_e30", ["--run", run_dir, "--step", 61170])):
        p = run([PO / "po_sand_eval.py", "eval", "--row", row] + extra + ["--eps", 2] + CPU)
        check(f"2 stored evaluation {row}", p.returncode == 0, p.stderr[-300:])
        p = run([PO / "po_sand_zroll.py", "eval", "--row", row] + extra + CPU)
        f = RUNS / "sand" / "zroll" / f"{label}.npz"
        ok = p.returncode == 0 and f.exists()
        check(f"2 zroll {row}: written, the check passed", ok, (p.returncode, p.stdout[-200:], p.stderr[-300:]))
        if ok:
            check(f"2 zroll {row}: keys, shapes, NaN layout", layout_ok(f))
            check(f"2 zroll {row}: step 4 zroll = z1 and copy3 = copy1", first_step_equal(f))
    # a changed stored z1 and another checkpoint sha256
    ev = RUNS / "sand" / "eval" / "DINOWM_sand.npz"
    keep = TD / "keep.npz"
    shutil.copy(ev, keep)
    z = dict(np.load(ev))
    z["z1/ood"] = z["z1/ood"].copy()
    z["z1/ood"][0, 7] *= 1.001
    np.savez(ev, **z)
    p = run([PO / "po_sand_zroll.py", "eval", "--row", "DINOWM", "--out", TD / "bad.npz"] + CPU)
    check("3 a changed stored z1: exit 3, nothing written", p.returncode == 3 and not (TD / "bad.npz").exists(), (p.returncode, p.stderr[-300:]))
    z = dict(np.load(keep))
    m = json.loads(str(z["meta"]))
    m["checkpoint"]["sha256"] = "0" * 64
    z["meta"] = np.array(json.dumps(m))
    np.savez(ev, **z)
    p = run([PO / "po_sand_zroll.py", "eval", "--row", "DINOWM", "--out", TD / "bad2.npz"] + CPU)
    check("3 another checkpoint sha256 in the stored npz: stops", p.returncode not in (0,) and not (TD / "bad2.npz").exists(), (p.returncode, p.stderr[-300:]))
    shutil.copy(keep, ev)


def t4():
    d = TD / "rep" / "sand" / "zroll"
    d.mkdir(parents=True)
    rng = np.random.default_rng(5)
    labels = ["DINOWM_sand"] + [f"PTC_sand_s0_e{k}" for k in (26, 27, 28, 29, 30)]
    data = {}
    for lab in labels:
        arr = {}
        for g in ("ind", "ood"):
            arr[f"episodes/{g}"] = np.array([f"e{i}.mp4" for i in range(6)])
            for k in ("zroll", "z1", "copy3"):
                x = rng.uniform(0.1, 1.0, (6, 13))
                x[:, :4] = np.nan
                arr[f"{k}/{g}"] = x
        data[lab] = arr
        np.savez(d / f"{lab}.npz", **arr)
    p = run([PO / "po_sand_zroll.py", "report"], env=dict(ENV, PO_RUNS=str(TD / "rep")))
    f = d / "values.json"
    ok = p.returncode == 0 and f.exists()
    check("4 report written", ok, p.stderr[-300:])
    if not ok:
        return
    V = json.load(open(f))
    own_rng = np.random.default_rng(0)
    good = True
    for g in ("ind", "ood"):
        P = np.mean([data[l][f"zroll/{g}"][:, 4:] for l in labels[1:]], 0)
        D = data["DINOWM_sand"][f"zroll/{g}"][:, 4:]
        C3 = data["DINOWM_sand"][f"copy3/{g}"][:, 4:]
        W = own_rng.multinomial(6, np.full(6, 1 / 6), size=10_000)
        diff = P.mean(1) - D.mean(1)
        draws = W @ diff / 6
        G = V["groups"][g]
        good &= abs(G["PTC"]["zroll"] - P.mean()) < 1e-12 and abs(G["DINOWM"]["zroll"] - D.mean()) < 1e-12
        good &= abs(G["DINOWM"]["zroll_over_copy3"] - D.mean() / C3.mean()) < 1e-12 and np.allclose(G["PTC"]["zroll_by_step"], P.mean(0), rtol=0, atol=1e-12)
        good &= abs(G["PTC_minus_DINOWM_zroll"]["value"] - diff.mean()) < 1e-12
        good &= np.allclose([G["PTC_minus_DINOWM_zroll"]["lo"], G["PTC_minus_DINOWM_zroll"]["hi"]], np.percentile(draws, [2.5, 97.5]), rtol=0, atol=1e-12)
    check("4 report equals the own computation (means, ratio, per step, difference and bootstrap)", bool(good))


FAKE = r'''#!/bin/bash
if [ "${1##*/}" = po_sand_zroll.py ]; then
  cmd=$2; shift 2; declare -A A; while [ $# -gt 0 ]; do case "$1" in --*) A[${1#--}]=$2; shift 2 ;; *) shift ;; esac; done
  echo "$cmd ${A[row]:-}${A[step]:-}" >> "$FAKE_LOG"
  if [ "${A[step]:-}" = "${FAKE_FAIL:-none}" ]; then exit 3; fi
  echo x > "${A[out]}"; exit 0
fi
exec __PY__ "$@"
'''


def t5():
    fake = TD / "fakepy"
    fake.write_text(FAKE.replace("__PY__", str(PY)))
    fake.chmod(0o755)
    labels = ["DINOWM_sand"] + [f"PTC_sand_s0_e{k}" for k in (26, 27, 28, 29, 30)]
    full = ["eval DINOWM"] + [f"eval PTC{s}" for s in (53014, 55053, 57092, 59131, 61170)] + ["report "]
    for name, extra, drop in (("ok", {}, None), ("fail", {"FAKE_FAIL": "57092"}, None), ("noeval", {}, "PTC_sand_s0_e28")):
        runs = TD / f"r_{name}"
        (runs / "sand" / "eval").mkdir(parents=True)
        for l in labels:
            if l != drop:
                (runs / "sand" / "eval" / f"{l}.npz").write_text("x")
        log = TD / f"log_{name}"
        env = dict(ENV, PO_PY=str(fake), PO_RUNS=str(runs), PO_TRAIN_RUNS=str(TD / "tr"), FAKE_LOG=str(log), **extra)
        p = subprocess.run(["bash", str(PO / "run_po_sand_zroll.sh"), "0"], capture_output=True, text=True, env=env)
        L = log.read_text().split("\n")[:-1] if log.exists() else []
        o = runs / "sand"
        if name == "ok":
            ok = p.returncode == 0 and (o / "ZROLL_DONE").exists() and L == full
        elif name == "fail":
            ok = p.returncode == 3 and (o / "STOP_zroll_check").exists() and not (o / "ZROLL_DONE").exists() and L == full[:4]
        else:
            ok = p.returncode == 3 and (o / "STOP_zroll_eval").exists() and L == []
        check(f"5 runner: {name}", ok, (p.returncode, L, p.stdout[-200:], p.stderr[-200:]))


try:
    for t in (t1, t2_3, t4, t5):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
