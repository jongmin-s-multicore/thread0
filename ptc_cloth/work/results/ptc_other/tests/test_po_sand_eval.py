"""Test of the Push Sand evaluation (po_sand_eval.py, run_po_sand_eval.sh; design 4.1, 6, 12; Coder 2026-12-08). CPU, two episodes per group. Outputs in a
temporary folder (made-up sand statistics of zeros and ones; a made-up PT-C run with the initial weights of seed 0). No result value is printed.
  1 SHA256SUMS_po_sand_eval holds the new files; the passed po_sand sets unchanged; bash -n
  2 eval DINOWM: episodes/<g>, px/{real,encdec,roll,one}/<g> (2, 13) with roll and one NaN at steps 0-3 and finite at 4-12, z1/<g> and z1/copy/<g>, meta with the
    checkpoint and the baseline's sha256; groups ind and ood
  3 eval PTC on the made-up run: the same keys and shapes; label PTC_sand_s0_e30
  4 vrepro (two episodes): vrepro.json with r_here, r_stored (12 each), abs_diff, passed
  5 run_po_sand_eval.sh with a fake python for po_sand_eval.py: V-repro passed -> DINOWM and the five PT-C checkpoints, SAND_EVAL_DONE; V-repro not passed ->
    STOP_vrepro, nothing evaluated; no TRAIN_DONE -> STOP_train after DINOWM
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/ptc_other/tests/test_po_sand_eval.py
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
PO = HERE.parent
ROOT = PO.parents[1]
PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
REPO = ROOT / "thread0-clothsize"
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="po_sand_eval_", dir=base))
STORE, RUNS = TD / "store", TD / "runs"
FAILS, N = [], [0]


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
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_po_sand_eval", "SHA256SUMS_po_sand", "SHA256SUMS_po_sand_v2"], cwd=PO, capture_output=True, text=True)
    check("1 sha256 of the eval set and the passed po_sand sets", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(PO / "SHA256SUMS_po_sand_eval") if l.strip()}
    check("1 SHA256SUMS_po_sand_eval files", names == {"po_sand_eval.py", "run_po_sand_eval.sh", "tests/test_po_sand_eval.py", "README_po_sand_eval.md"}, names)
    check("1 bash -n", subprocess.run(["bash", "-n", str(PO / "run_po_sand_eval.sh")]).returncode == 0)


def keys_ok(f):
    z = np.load(f)
    ok = all(z[f"px/{k}/{g}"].shape == (2, 13) for k in ("real", "encdec", "roll", "one") for g in ("ind", "ood"))
    ok &= all(np.isnan(z[f"px/{k}/{g}"][:, :4]).all() and np.isfinite(z[f"px/{k}/{g}"][:, 4:]).all() for k in ("roll", "one") for g in ("ind", "ood"))
    ok &= all(np.isfinite(z[f"px/{k}/{g}"]).all() for k in ("real", "encdec") for g in ("ind", "ood"))
    ok &= all(z[f"z1/{g}"].shape == (2, 13) and z[f"z1/copy/{g}"].shape == (2, 13) and len(z[f"episodes/{g}"]) == 2 for g in ("ind", "ood"))
    m = json.loads(str(z["meta"]))
    return bool(ok and "checkpoint" in m and "baseline" in m), m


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


def t2_4():
    STORE.mkdir(parents=True)
    np.savez(STORE / "token_stats.npz", token_mean=np.zeros(384), token_std=np.ones(384), mean_mean=np.zeros(384), mean_std=np.ones(384))
    f = RUNS / "sand" / "eval" / "DINOWM_sand.npz"
    p = run([PO / "po_sand_eval.py", "eval", "--row", "DINOWM", "--device", "cpu", "--eps", 2, "--bs", 2, "--threads", 4])
    ok, m = keys_ok(f) if f.exists() else (False, {})
    check("2 eval DINOWM: keys, shapes, NaN layout, meta", p.returncode == 0 and ok, p.stderr[-500:])
    run_dir = TD / "ptc_run"
    p = run([PO, run_dir], MAKE)
    check("3 made-up PT-C run", p.returncode == 0, p.stderr[-300:])
    p = run([PO / "po_sand_eval.py", "eval", "--row", "PTC", "--run", run_dir, "--step", 61170, "--device", "cpu", "--eps", 2, "--bs", 2, "--threads", 4])
    f = RUNS / "sand" / "eval" / "PTC_sand_s0_e30.npz"
    ok, m = keys_ok(f) if f.exists() else (False, {})
    check("3 eval PTC: keys, shapes, label", p.returncode == 0 and ok and m.get("label") == "PTC_sand_s0_e30", p.stderr[-500:])
    p = run([PO / "po_sand_eval.py", "vrepro", "--device", "cpu", "--eps", 2, "--bs", 2, "--threads", 4])
    f = RUNS / "sand" / "vrepro.json"
    j = json.load(open(f)) if f.exists() else {}
    check("4 vrepro: the record", p.returncode in (0, 3) and len(j.get("r_here", [])) == 12 and len(j.get("r_stored", [])) == 12 and "passed" in j, p.stderr[-300:])


FAKE = r'''#!/bin/bash
if [ "${1##*/}" = po_sand_eval.py ]; then
  cmd=$2; shift 2; declare -A A; while [ $# -gt 0 ]; do case "$1" in --*) A[${1#--}]=$2; shift 2 ;; *) shift ;; esac; done
  echo "$cmd ${A[row]:-}${A[step]:-}" >> "$FAKE_LOG"
  case "$cmd" in
    vrepro) echo "{\"passed\": ${FAKE_VREPRO:-true}}" > "${A[out]}"; exit 0 ;;
    eval) echo x > "${A[out]}"; exit 0 ;;
  esac
fi
exec __PY__ "$@"
'''


def t5():
    fake = TD / "fakepy"
    fake.write_text(FAKE.replace("__PY__", str(PY)))
    fake.chmod(0o755)
    for name, extra, done in (("ok", {}, True), ("vrepro", {"FAKE_VREPRO": "false"}, False), ("train", {}, False)):
        runs, trs = TD / f"r_{name}", TD / f"t_{name}"
        if name != "train":
            (trs / "PTC_sand_s0").mkdir(parents=True)
            (trs / "PTC_sand_s0" / "TRAIN_DONE").write_text("x")
        env = dict(ENV, PO_PY=str(fake), PO_RUNS=str(runs), PO_TRAIN_RUNS=str(trs), FAKE_LOG=str(TD / f"log_{name}"), **extra)
        p = subprocess.run(["bash", str(PO / "run_po_sand_eval.sh"), "0"], capture_output=True, text=True, env=env)
        L = (TD / f"log_{name}").read_text().split("\n")[:-1] if (TD / f"log_{name}").exists() else []
        if name == "ok":
            ok = p.returncode == 0 and (runs / "sand" / "SAND_EVAL_DONE").exists() and L == ["vrepro ", "eval DINOWM"] + [f"eval PTC{s}" for s in (53014, 55053, 57092, 59131, 61170)]
        elif name == "vrepro":
            ok = p.returncode == 3 and (runs / "sand" / "STOP_vrepro").exists() and L == ["vrepro "]
        else:
            ok = p.returncode == 3 and (runs / "sand" / "STOP_train").exists() and L == ["vrepro ", "eval DINOWM"]
        check(f"5 runner: {name}", ok, (p.returncode, L, p.stdout[-200:], p.stderr[-200:]))


try:
    for t in (t1, t2_4, t5):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
