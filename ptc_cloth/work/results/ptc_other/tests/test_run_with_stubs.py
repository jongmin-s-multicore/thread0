"""Test of run_with_stubs.py and py_with_stubs.sh (the fallback for remote hosts without gym, wandb, submitit, skimage; Lab 2026-12-08; Coder2). CPU, lab
machine (where the four packages are installed, so the runs with and without the stubs can be compared). Outputs in a temporary folder. Only pass / fail
and key names are printed, never a value.
  1 SHA256SUMS_run_with_stubs holds the new files; the passed Push Sand sets unchanged; bash -n of the shim
  2 stub rules on made-up scripts: a use at import (register(...) called by a helper function the imported module calls, a class on gym.Env, `in`) is
    allowed and recorded in PO_STUB_LOG; a call in the evaluation raises StubUsed (exit 1); the same call caught by `except Exception` still ends with exit
    97; isinstance in the evaluation -> 97; the script's own exit code passes through; a stub module never loads the real package
  3 imports of plan (load_model) and eval_pour_water under the stubs: every module under gym, wandb, submitit, skimage, env is a stub, d4rl and
    pybullet_envs are not imported, no use of a stub at import or after
  4 the shim: "-c" goes to the real python (no stubs), a script goes through run_with_stubs.py
  5 bit for bit (one small input each, --eps 2, CPU): po_sand_eval.py eval --row DINOWM and vrepro, po_pour_eval.py eval --row DINOWM and vrepro, run by the
    env's python and by the shim: every npz array has the same sha256 and the npz meta / the vrepro json are equal except "seconds" and time keys (both runs read one statistics
    file, whose path is in the meta)
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/ptc_other/tests/test_run_with_stubs.py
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
TD = Path(tempfile.mkdtemp(prefix="run_with_stubs_", dir=base))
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
    env.update(CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), PO_ROOT=str(ROOT), OMP_NUM_THREADS="4", PO_STUB_REAL_PY=str(PY))
    return env


ENV = sourced_env()


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_run_with_stubs", "SHA256SUMS_po_sand_eval", "SHA256SUMS_po_sand_eval_v2"], cwd=PO, capture_output=True, text=True)
    check("1 sha256 of the stub set and the passed Push Sand evaluation sets", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(PO / "SHA256SUMS_run_with_stubs") if l.strip()}
    check("1 SHA256SUMS_run_with_stubs files", names == {"run_with_stubs.py", "py_with_stubs.sh", "tests/test_run_with_stubs.py", "README_run_with_stubs.md"}, names)
    check("1 bash -n py_with_stubs.sh", subprocess.run(["bash", "-n", str(SHIM)]).returncode == 0)


HELPER = '''
import gym
from gym.envs import registration
def reg(i):
    if i in registration.registry.env_specs:
        return
    registration.register(id=i, entry_point="x:y")
reg("made_up-v0")
class MadeUpEnv(gym.Env):
    pass
'''
SCRIPTS = {
    "clean": "import sys; sys.path.insert(0, sys.argv[1]); import helper_mod\nimport gym\nprint('RESULT', type(gym).__name__, gym.__spec__.origin)\n",
    "call": "import sys; sys.path.insert(0, sys.argv[1]); import helper_mod, gym\ndef run():\n    gym.make('made_up-v0')\nrun()\n",
    "caught": "import sys; sys.path.insert(0, sys.argv[1]); import helper_mod, gym\ndef run():\n    try:\n        helper_mod.MadeUpEnv()\n    except Exception:\n        pass\nrun()\nprint('RESULT went on')\n",
    "isinstance": "import sys; sys.path.insert(0, sys.argv[1]); import helper_mod, gym\ndef run():\n    return isinstance(1, gym.Env)\nrun()\n",
    "exit3": "import sys; sys.path.insert(0, sys.argv[1]); import helper_mod\nsys.exit(3)\n",
}


def t2():
    (TD / "helper_mod.py").write_text(HELPER)
    out = {}
    for name, code in SCRIPTS.items():
        f = TD / f"s_{name}.py"
        f.write_text(code)
        log = TD / f"log_{name}.json"
        p = subprocess.run([str(PY), str(WRAP), str(f), str(TD)], capture_output=True, text=True, env=dict(ENV, PO_STUB_LOG=str(log)))
        out[name] = (p.returncode, p.stdout, p.stderr, json.load(open(log)) if log.exists() else {})
    rc, so, se, lg = out["clean"]
    uses = {tuple(x) for x in lg.get("import_time", [])}
    check("2 clean: exit 0, the stub module without a real origin, import-time uses recorded",
          rc == 0 and "RESULT StubModule None" in so and {("gym.envs.registration.registry.env_specs", "in"), ("gym.envs.registration.register", "call")} <= uses
          and lg.get("used") == [], (rc, so[-200:], se[-300:], lg))
    rc, so, se, lg = out["call"]
    check("2 a call in the evaluation raises StubUsed", rc == 1 and "StubUsed" in se and lg.get("used") == [["gym.make", "call"]], (rc, se[-300:], lg))
    rc, so, se, lg = out["caught"]
    check("2 a caught call still ends with exit 97", rc == 97 and "RESULT went on" in so and lg.get("used") == [["gym.Env", "call"]], (rc, so[-200:], se[-300:], lg))
    rc, so, se, lg = out["isinstance"]
    check("2 isinstance in the evaluation raises", rc == 1 and lg.get("used") == [["gym.Env", "isinstance"]], (rc, se[-300:], lg))
    rc, so, se, lg = out["exit3"]
    check("2 the script's exit code passes through", rc == 3, (rc, se[-300:]))


IMPORTS = '''
import sys
sys.path.insert(0, "repro/eval"); sys.path.insert(0, ".")
from plan import load_model
import eval_pour_water
roots = ("gym", "wandb", "submitit", "skimage", "env")
mods = [m for m in sys.modules if m.split(".")[0] in roots]
print("RESULT", all(type(sys.modules[m]).__name__ == "StubModule" for m in mods), "d4rl" in sys.modules or "pybullet_envs" in sys.modules,
      sorted(set(m.split(".")[0] for m in mods)) == sorted(roots))
'''


def t3():
    f = TD / "imports.py"
    f.write_text(IMPORTS)
    log = TD / "log_imports.json"
    p = subprocess.run([str(PY), str(WRAP), str(f)], cwd=REPO, capture_output=True, text=True, env=dict(ENV, PO_STUB_LOG=str(log)))
    lg = json.load(open(log)) if log.exists() else {}
    check("3 plan and eval_pour_water import under the stubs: all stubs, no d4rl or pybullet_envs, no use",
          p.returncode == 0 and "RESULT True False True" in p.stdout and lg.get("import_time") == [] and lg.get("used") == [], (p.returncode, p.stdout[-200:], p.stderr[-400:], lg))


def t4():
    p = subprocess.run([str(SHIM), "-c", "import gym; print('RESULT', type(gym).__name__)"], capture_output=True, text=True, env=ENV)
    check("4 shim: -c runs the real python without stubs", p.returncode == 0 and "RESULT module" in p.stdout, (p.returncode, p.stdout[-200:], p.stderr[-300:]))
    f = TD / "shim_probe.py"
    f.write_text("import gym; print('RESULT', type(gym).__name__)\n")
    p = subprocess.run([str(SHIM), str(f)], capture_output=True, text=True, env=ENV)
    check("4 shim: a script runs through run_with_stubs.py", p.returncode == 0 and "RESULT StubModule" in p.stdout, (p.returncode, p.stdout[-200:], p.stderr[-300:]))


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


def t5():
    stats = dict(token_mean=np.zeros(384), token_std=np.ones(384), mean_mean=np.zeros(384), mean_std=np.ones(384))
    EV = ["--device", "cpu", "--eps", "2", "--bs", "2", "--threads", "4"]
    for ds, script, extra in (("sand", "po_sand_eval.py", {}), ("pour", "po_pour_eval.py", {"PO_POUR_STARTS": "240"})):
        outs = {}
        store = TD / f"{ds}_store"          # one statistics file for both runs (its path is in the meta)
        store.mkdir(parents=True)
        np.savez(store / "token_stats.npz", **stats)
        for how in ("plain", "stubs"):
            runs = TD / f"{ds}_{how}_runs"
            env = dict(ENV, PO_RUNS=str(runs), **{f"PO_{ds.upper()}_STORE": str(store)}, **extra)
            py = [str(PY)] if how == "plain" else [str(SHIM)]
            pe = subprocess.run(py + [str(PO / script), "eval", "--row", "DINOWM"] + EV, cwd=REPO, capture_output=True, text=True, env=env)
            pv = subprocess.run(py + [str(PO / script), "vrepro"] + EV, cwd=REPO, capture_output=True, text=True, env=env)
            outs[how] = (pe, pv, runs / ds / "eval" / f"DINOWM_{ds}.npz", runs / ds / "vrepro.json")
        (pe0, pv0, f0, j0), (pe1, pv1, f1, j1) = outs["plain"], outs["stubs"]
        ran = pe0.returncode == 0 and pe1.returncode == 0 and f0.exists() and f1.exists()
        check(f"5 {ds} eval DINOWM ran both ways", ran, (pe0.returncode, pe1.returncode, pe0.stderr[-300:], pe1.stderr[-300:]))
        if ran:
            bad = npz_diff(f0, f1)
            check(f"5 {ds} eval DINOWM: every array bit for bit, meta equal but seconds", bad == [], bad)
        ok = pv0.returncode == pv1.returncode and pv0.returncode in (0, 3) and j0.exists() and j1.exists()
        check(f"5 {ds} vrepro ran both ways with the same exit code", ok, (pv0.returncode, pv1.returncode, pv0.stderr[-300:], pv1.stderr[-300:]))
        if ok:
            check(f"5 {ds} vrepro json equal but time keys", strip(json.load(open(j0))) == strip(json.load(open(j1))))
        check(f"5 {ds} the stub runs used no stub", all("uses during the evaluation 0" in p.stderr for p in (pe1, pv1)), (pe1.stderr[-300:], pv1.stderr[-300:]))


try:
    for t in (t1, t2, t3, t4, t5):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
