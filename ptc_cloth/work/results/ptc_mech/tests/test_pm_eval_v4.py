"""Test of evaluation v4 (pm_eval_v4.py, run_pm_eval_v4.sh; design 4.3, 13.1, 36, 37, 54; Coder 2026-12-08). CPU, small. No result value is printed.
  1 SHA256SUMS_pm_eval_v4 holds the new files; the passed eval sets, pm_lg and pm_f2c unchanged; bash -n
  2 the rows: LG and F2c in pm_eval's ROWS; F2c's preparation sets PM_F2C_DEVICES from the config and PM_F2C_C_FILE to this machine's c.json when the
    sha256 matches, and stops when it does not
  3 E2 on C mid4 seed 0 at 61,170 (two episodes, batch 2, CPU): "none" runs (its redone rollout equals lc6p_eval's, bit for bit, else it stops); swap and
    shuffle write lc6p_eval's layout for nine/a200, nine/a248, pr420/a420 only and the .e2.json, and the npz meta has pair_sha256 (64 hex) and
    e2_variant; their rollouts differ from none's; the permutations'
    sha256 are written for shuffle
  4 lnp: the .lnp.json has the three sets (changed, C) and C at nine/ind, all finite
  5 unorm on a made-up LG run folder (config r 4, the initial weights, 4 frames): median_U_fro and median_abs_U_entry, entries 4 x 196 x 384 x 4; r 0 ->
    "U 없음"
  6 run_pm_eval_v4.sh e2 0 and unorm 0 with a fake python for pm_eval_v4.py e2 / lnp / unorm and the card: the files and the markers E2_C_s0_DONE,
    UNORM_LG_s0_DONE; a card that is not an RTX 3090 Ti stops
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_eval_v4.py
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
PM = HERE.parent
ROOT = PM.parents[1]
PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
REPO = ROOT / "thread0-clothsize"
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="pm_eval_v4_", dir=base))
FAILS, N = [], [0]
C_REF = ROOT / "runs" / "ptc_mech" / "f2c_s0" / "c.json"


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-500:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def sourced_env():
    p = subprocess.run(["bash", "-c", "source repro/env.sh >/dev/null 2>&1; env -0"], cwd=REPO, capture_output=True)
    env = dict(kv.split("=", 1) for kv in p.stdout.decode().split("\0") if "=" in kv)
    env.update(CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), OMP_NUM_THREADS="4")
    return env


ENV = sourced_env()


def run(args, code=None):
    cmd = [str(PY)] + (["-c", code] if code else []) + [str(x) for x in args]
    return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, env=ENV)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_pm_eval_v4", "SHA256SUMS_pm_eval_v3", "SHA256SUMS_pm_eval_v2", "SHA256SUMS_pm_eval", "SHA256SUMS_pm_lg",
                        "SHA256SUMS_pm_f2c"], cwd=PM, capture_output=True, text=True)
    check("1 sha256 of v4 and the passed sets", p.returncode == 0, p.stdout[-300:] + p.stderr)
    names = {l.split()[1] for l in open(PM / "SHA256SUMS_pm_eval_v4") if l.strip()}
    check("1 SHA256SUMS_pm_eval_v4 files", names == {"pm_eval_v4.py", "run_pm_eval_v4.sh", "tests/test_pm_eval_v4.py", "README_pm_eval_v4.md"}, names)
    check("1 bash -n", subprocess.run(["bash", "-n", str(PM / "run_pm_eval_v4.sh")]).returncode == 0)


PREP = r'''
import json, os, sys
sys.path.insert(0, sys.argv[1])
import pm_eval_v4 as V
ok_rows = {"LG", "F2c"} <= set(V.V1.ROWS)
try:
    V.prep_f2c(sys.argv[2])
    r = {"rows": ok_rows, "dev": os.environ.get("PM_F2C_DEVICES"), "c": os.environ.get("PM_F2C_C_FILE") == str(V.C_REF), "stopped": False}
except SystemExit:
    r = {"rows": ok_rows, "stopped": True}
print("RESULT " + json.dumps(r))
'''


def res(p):
    line = [l for l in p.stdout.split("\n") if l.startswith("RESULT ")]
    return json.loads(line[-1][7:]) if line else {}


def t2():
    good, bad = TD / "f2c_good", TD / "f2c_bad"
    for d, h in ((good, sha(C_REF)), (bad, "0" * 64)):
        d.mkdir()
        (d / "config.json").write_text(json.dumps({"devices": [1, 2], "c_file": {"path": "x", "sha256": h}}))
    r = res(run([PM, good], PREP))
    check("2 rows LG, F2c; F2c env from the config when c.json matches", r.get("rows") and r.get("dev") == "1,2" and r.get("c") and not r.get("stopped"), r)
    r = res(run([PM, bad], PREP))
    check("2 F2c stops when c.json's sha256 differs", r.get("stopped") is True, r)


def t3_4():
    outs = {}
    for v in ("none", "swap", "shuffle"):
        o = TD / "e2" / f"C_s0_{v}_e30.npz"
        p = run([PM / "pm_eval_v4.py", "e2", "--variant", v, "--seed", 0, "--step", 61170, "--out", o, "--device", "cpu", "--bs", 2, "--max_eps", 2])
        outs[v] = o
        z = np.load(o) if o.exists() else {}
        side = json.load(open(str(o).replace(".npz", ".e2.json"))) if Path(str(o).replace(".npz", ".e2.json")).exists() else {}
        keys = set(z.keys()) if hasattr(z, "keys") else set()
        sets_ok = all(f"px/roll/{k}" in keys for k in ("nine/a200", "nine/a248", "pr420/a420")) and not any(k.endswith("nine/ind") for k in keys if k.startswith("px/"))
        meta = json.loads(str(z["meta"])) if "meta" in keys else {}
        ok = bool(p.returncode == 0 and sets_ok and side.get("variant") == v and side.get("pair_sha256") and meta.get("pair_sha256") == side.get("pair_sha256")
                  and len(meta.get("pair_sha256") or "") == 64 and meta.get("e2_variant") == v)
        if v == "shuffle":
            ok &= bool(side.get("permutations_sha256")) and len(side["permutations_sha256"]) == 3
        check(f"3 e2 {v}: rc 0, three sets, side json", ok, (p.returncode, sorted(keys)[:5], p.stderr[-400:]))
    if all(o.exists() for o in outs.values()):
        zn, zs, zh = (np.load(outs[v]) for v in ("none", "swap", "shuffle"))
        k = "roll_mean/pr420/a420"
        check("3 swap and shuffle rollouts differ from none's", not np.array_equal(zn[k], zs[k]) and not np.array_equal(zn[k], zh[k]))
        p = run([PM / "pm_eval_v4.py", "lnp", "--e2", outs["swap"]])
        f = Path(str(outs["swap"]).replace(".npz", ".lnp.json"))
        j = json.load(open(f)) if f.exists() else {}
        ok = p.returncode == 0 and set(j.get("sets", {})) == {"nine/a200", "nine/a248", "pr420/a420"} and np.isfinite(j.get("ln_sum_px_C_ind", np.nan)) \
            and all(np.isfinite(v["ln_sum_px_changed"]) and np.isfinite(v["ln_sum_px_C"]) for v in j["sets"].values())
        check("4 lnp: three sets and C at nine/ind, finite", ok, p.stderr[-300:])


def t5():
    for r, want in ((4, "values"), (0, "none")):
        d = TD / f"lg_r{r}"
        d.mkdir()
        (d / "config.json").write_text(json.dumps({"r": r}))
        o = TD / f"unorm_r{r}.json"
        p = run([PM / "pm_eval_v4.py", "unorm", "--init", "--run", d, "--frames", 4, "--bs", 2, "--device", "cpu", "--out", o])
        j = json.load(open(o)) if o.exists() else {}
        if want == "values":
            ok = p.returncode == 0 and {"median_U_fro", "median_abs_U_entry"} <= set(j) and j.get("entries") == 4 * 196 * 384 * 4
        else:
            ok = p.returncode == 0 and j.get("U") == "U 없음"
        check(f"5 unorm r {r}", ok, (sorted(j), p.stderr[-300:]))


FAKE = r'''#!/bin/bash
if [ "$1" = "-c" ]; then case "$2" in *get_device_name*) echo "${FAKE_CARD:-NVIDIA GeForce RTX 3090 Ti}"; exit 0 ;; esac; fi
if [ "$1" = "-I" ] && [ "${2##*/}" = pm_eval_v4.py ]; then
  cmd=$3; shift 3; declare -A A; while [ $# -gt 0 ]; do case "$1" in --init) A[init]=1; shift ;; --*) A[${1#--}]=$2; shift 2 ;; *) shift ;; esac; done
  echo "$cmd ${A[variant]:-}${A[step]:-}${A[init]:-}" >> "$FAKE_LOG"
  case "$cmd" in
    e2) echo x > "${A[out]}"; exit 0 ;;
    lnp) echo '{}' > "${A[e2]%.npz}.lnp.json"; exit 0 ;;
    unorm) echo '{}' > "${A[out]}"; exit 0 ;;
  esac
fi
exec __PY__ "$@"
'''


def root(name):
    w = TD / name
    (w / "runs").mkdir(parents=True)
    os.symlink(ROOT / "results", w / "results")
    os.symlink(REPO, w / "thread0-clothsize")
    (w / "train_runs/ptc_mech/LG_s0").mkdir(parents=True)
    (w / "train_runs/ptc_mech/LG_s0/TRAIN_DONE").write_text("x")
    fake = w / "fakepy"
    fake.write_text(FAKE.replace("__PY__", str(PY)))
    fake.chmod(0o755)
    return w, dict(ENV, DINO_WORK=str(w), PM_PY=str(fake), FAKE_LOG=str(w / "log"))


def t6():
    w, env = root("r")
    p = subprocess.run(["bash", str(PM / "run_pm_eval_v4.sh"), "e2", "0"], capture_output=True, text=True, env=env)
    R = w / "runs/ptc_mech"
    n = len(list((R / "e2").glob("*.npz"))) if (R / "e2").exists() else 0
    m = len(list((R / "e2").glob("*.lnp.json"))) if (R / "e2").exists() else 0
    check("6 runner e2: ten files, ten lnp, E2_C_s0_DONE", p.returncode == 0 and n == 10 and m == 10 and (R / "E2_C_s0_DONE").exists(), p.stdout[-300:] + p.stderr[-300:])
    p = subprocess.run(["bash", str(PM / "run_pm_eval_v4.sh"), "unorm", "0"], capture_output=True, text=True, env=env)
    f = sorted(x.name for x in (R / "lg_s0").glob("u_norm_*.json")) if (R / "lg_s0").exists() else []
    check("6 runner unorm: init and five, UNORM_LG_s0_DONE", p.returncode == 0 and len(f) == 6 and "u_norm_init.json" in f and (R / "UNORM_LG_s0_DONE").exists(),
          p.stdout[-300:] + p.stderr[-300:])
    w, env = root("card")
    p = subprocess.run(["bash", str(PM / "run_pm_eval_v4.sh"), "e2", "0"], capture_output=True, text=True, env=dict(env, FAKE_CARD="NVIDIA GeForce RTX 3090"))
    check("6 another card stops", p.returncode == 1 and (w / "runs/ptc_mech/EVAL_FAILED").exists(), p.stdout[-200:])


try:
    for t in (t1, t2, t3_4, t5, t6):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
