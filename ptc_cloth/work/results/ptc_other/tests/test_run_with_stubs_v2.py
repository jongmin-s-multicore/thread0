"""Test of run_with_stubs.py on the PT-C rows (v2 of the test set; SHA256SUMS_run_with_stubs ccf7b635 is not changed; Lab and Engineer 2026-12-08; Coder2).
tests/test_run_with_stubs.py compared the DINOWM rows only. The PT-C rows import more (po_*_train.swap, lc6p_train, lc_eval, which imports eval_phyworld
from LH_ROOT/le-wm-phyworld/phyworld through lh_common), so they are compared here too. CPU, lab machine, temporary folder. Only pass / fail and key names are printed.
  1 SHA256SUMS_run_with_stubs_v2 holds the three new files; the wrapper set, the passed Push Sand and Pour Water evaluation sets unchanged
  2 check_stub_chain.py (the host check) through the shim: the PT-C and DINOWM import chains load eval_phyworld from LH_ROOT/le-wm-phyworld/phyworld and lehami
    from LH_ROOT/lehami, every module under gym, wandb, submitit, skimage, env is a stub, no stub is used; with an LH_ROOT lacking both it fails
  3 bit for bit (one made-up PT-C run with the initial weights of seed 0, --eps 2, CPU): po_sand_eval.py and po_pour_eval.py eval --row PTC --step 61170 run
    by the env's python and by the shim: every npz array has the same sha256 and the meta is equal except "seconds"; the stub runs used no stub
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/ptc_other/tests/test_run_with_stubs_v2.py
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
SHIM = PO / "py_with_stubs.sh"
WRAP = PO / "run_with_stubs.py"
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="run_with_stubs_v2_", dir=base))
FAILS, N = [], [0]
TIME_KEYS = {"seconds", "utc", "made_utc", "time"}


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-600:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def sourced_env():
    p = subprocess.run(["bash", "-c", "source repro/env.sh >/dev/null 2>&1; env -0"], cwd=REPO, capture_output=True)
    env = dict(kv.split("=", 1) for kv in p.stdout.decode().split("\0") if "=" in kv)
    env.update(CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), PO_ROOT=str(ROOT), OMP_NUM_THREADS="4", PO_STUB_REAL_PY=str(PY), PO_POUR_STARTS="240")
    return env


ENV = sourced_env()
LH_ROOT = Path(ENV.get("LH_ROOT", "$DINO_WORK"))


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_run_with_stubs_v2", "SHA256SUMS_run_with_stubs", "SHA256SUMS_po_sand_eval", "SHA256SUMS_po_pour_eval"],
                       cwd=PO, capture_output=True, text=True)
    check("1 sha256 of the v2 set, the wrapper set and the two evaluation sets", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(PO / "SHA256SUMS_run_with_stubs_v2") if l.strip()}
    check("1 SHA256SUMS_run_with_stubs_v2 files", names == {"check_stub_chain.py", "tests/test_run_with_stubs_v2.py", "README_run_with_stubs_v2.md"}, names)


def t2():
    log = TD / "log_chain.json"
    p = subprocess.run([str(SHIM), str(PO / "check_stub_chain.py")], cwd=REPO, capture_output=True, text=True, env=dict(ENV, PO_STUB_LOG=str(log)))
    lg = json.load(open(log)) if log.exists() else {}
    check("2 check_stub_chain.py through the shim: passed (eval_phyworld from LH_ROOT/le-wm-phyworld/phyworld, lehami from LH_ROOT/lehami, all stubs), no use",
          p.returncode == 0 and "check_stub_chain passed" in p.stdout and lg.get("used") == [], (p.returncode, p.stdout[-300:], p.stderr[-400:], lg.get("used")))
    bad = TD / "no_lh"
    bad.mkdir()
    p = subprocess.run([str(SHIM), str(PO / "check_stub_chain.py")], cwd=REPO, capture_output=True, text=True, env=dict(ENV, LH_ROOT=str(bad)))
    check("2 check_stub_chain.py with an LH_ROOT that lacks le-wm-phyworld and lehami: exit not 0", p.returncode != 0, (p.returncode, p.stdout[-300:]))


MAKE = r'''
import json, sys, torch
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import importlib
PT = importlib.import_module(sys.argv[3])
PT.swap()
import lc6p_train as TR
run = Path(sys.argv[2]); run.mkdir(parents=True)
m = TR.M.build("PT", "C", 0)
torch.save(m.state_dict(), run / "weights_step61170.pt")
(run / "config.json").write_text(json.dumps({"kind": "PT", "arm": "C", "seed": 0}))
print("RESULT ok")
'''


def strip(x):
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if k not in TIME_KEYS}
    if isinstance(x, list):
        return [strip(v) for v in x]
    return x


def npz_diff(a, b):
    za, zb = np.load(a, allow_pickle=False), np.load(b, allow_pickle=False)
    if set(za.files) != set(zb.files):
        return ["<key sets differ>"]
    bad = []
    for k in za.files:
        if k == "meta":
            ma, mb = strip(json.loads(str(za[k]))), strip(json.loads(str(zb[k])))
            bad += [f"meta:{x}" for x in sorted(set(ma) | set(mb)) if ma.get(x) != mb.get(x)]
            continue
        x, y = za[k], zb[k]
        if x.dtype != y.dtype or x.shape != y.shape or hashlib.sha256(np.ascontiguousarray(x).tobytes()).digest() != hashlib.sha256(np.ascontiguousarray(y).tobytes()).digest():
            bad.append(k)
    return bad


def t3():
    stats = dict(token_mean=np.zeros(384), token_std=np.ones(384), mean_mean=np.zeros(384), mean_std=np.ones(384))
    EV = ["--device", "cpu", "--eps", "2", "--bs", "2", "--threads", "4"]
    for ds, script, train in (("sand", "po_sand_eval.py", "po_sand_train"), ("pour", "po_pour_eval.py", "po_pour_train")):
        store, run = TD / f"{ds}_store", TD / f"{ds}_ptc_run"
        store.mkdir(parents=True)
        np.savez(store / "token_stats.npz", **stats)
        env0 = dict(ENV, **{f"PO_{ds.upper()}_STORE": str(store)})
        p = subprocess.run([str(PY), "-c", MAKE, str(PO), str(run), train], cwd=REPO, capture_output=True, text=True, env=env0)
        check(f"3 {ds} made-up PT-C run", p.returncode == 0, p.stderr[-300:])
        outs = {}
        for how in ("plain", "stubs"):
            runs = TD / f"{ds}_{how}_runs"
            py = [str(PY)] if how == "plain" else [str(SHIM)]
            pe = subprocess.run(py + [str(PO / script), "eval", "--row", "PTC", "--run", str(run), "--step", "61170"] + EV, cwd=REPO, capture_output=True,
                                text=True, env=dict(env0, PO_RUNS=str(runs)))
            outs[how] = (pe, runs / ds / "eval" / f"PTC_{ds}_s0_e30.npz")
        (pe0, f0), (pe1, f1) = outs["plain"], outs["stubs"]
        ran = pe0.returncode == 0 and pe1.returncode == 0 and f0.exists() and f1.exists()
        check(f"3 {ds} eval PTC ran both ways", ran, (pe0.returncode, pe1.returncode, pe0.stderr[-300:], pe1.stderr[-300:]))
        if ran:
            bad = npz_diff(f0, f1)
            check(f"3 {ds} eval PTC: every array bit for bit, meta equal but seconds", bad == [], bad)
        check(f"3 {ds} the stub run used no stub", "uses during the evaluation 0" in pe1.stderr, pe1.stderr[-300:])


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
