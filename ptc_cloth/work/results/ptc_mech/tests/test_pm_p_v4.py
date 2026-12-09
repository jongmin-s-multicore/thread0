"""Test of candidate P v4 (pm_p_v4.py, run_pm_p_v4.sh; recipe split 16.1; Coder 2026-12-08). CPU. No result value is printed (keys, flags).
  1 SHA256SUMS_pm_p_v4 holds the new files; the passed P sets unchanged; bash -n
  2 every one of the 17 rows has its stored evaluation file through v4's stored_file, and every set's px/roll key opens; RTF_s2 points at
    runs/ptc_split/eval_s2_rtx3090/PTTF_s2_e30.npz; the other 16 rows are v2's places
  3 real, small: roll RTF_s2 (two episodes), then vrerun2 through v4 in a temporary folder: RTF_s2 has the three sets with v2's keys, stored_file is the
    rtx3090 file, json has stored_override and pm_p_v4.py's sha256
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_p_v4.py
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
TD = Path(tempfile.mkdtemp(prefix="pm_p_v4_", dir=base))
OUTD = TD / "p"
FAILS, N = [], [0]


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-500:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def sourced_env():
    p = subprocess.run(["bash", "-c", "source repro/env.sh >/dev/null 2>&1; env -0"], cwd=REPO, capture_output=True)
    env = dict(kv.split("=", 1) for kv in p.stdout.decode().split("\0") if "=" in kv)
    env.update(CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), OMP_NUM_THREADS="4", PM_P_OUT=str(OUTD))
    return env


ENV = sourced_env()


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_pm_p_v4", "SHA256SUMS_pm_p_v2", "SHA256SUMS_pm_p"], cwd=PM, capture_output=True, text=True)
    check("1 sha256 of SHA256SUMS_pm_p_v4 and the passed P sets", p.returncode == 0, p.stdout[-300:] + p.stderr)
    names = {l.split()[1] for l in open(PM / "SHA256SUMS_pm_p_v4") if l.strip()}
    check("1 SHA256SUMS_pm_p_v4 files", names == {"pm_p_v4.py", "run_pm_p_v4.sh", "tests/test_pm_p_v4.py", "README_pm_p_v4.md"}, names)
    check("1 bash -n", subprocess.run(["bash", "-n", str(PM / "run_pm_p_v4.sh")]).returncode == 0)


def t2():
    sys.path.insert(0, str(PM))
    import pm_p_v4 as V4
    V, PR = V4.V, V4.PR
    bad, moved = [], []
    for cond, rows in PR.ROWS.items():
        for row in rows:
            f, tmpl = V4.stored_file(row)
            if not Path(f).exists():
                bad.append(row)
                continue
            z = np.load(f)
            if not all(tmpl.format(k=PR.seed_of(row), key=key) in z.files for key in PR.SETS[cond].values()):
                bad.append(row)
            if row != "RTF_s2" and (f, tmpl) != V4._stored_v2(row):
                moved.append(row)
    f2, _ = V4.stored_file("RTF_s2")
    check("2 the 17 stored files and their keys open", not bad, bad)
    check("2 RTF_s2 -> eval_s2_rtx3090; the other rows are v2's places", str(f2).endswith("runs/ptc_split/eval_s2_rtx3090/PTTF_s2_e30.npz") and not moved, moved)


def t3():
    run = lambda args: subprocess.run([str(PY)] + [str(x) for x in args], cwd=REPO, capture_output=True, text=True, env=ENV)
    p = run([PM / "pm_p_roll.py", "roll", "--cond", "nine", "--row", "RTF_s2", "--max_eps", 2, "--threads", 4, "--workers", 2, "--out", OUTD])
    check("3 roll RTF_s2", p.returncode == 0, p.stderr[-300:])
    code = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
import pm_p_v4 as V4
V4.PR.ROWS = {"mid4": [], "nine": ["RTF_s2"]}
V4.cmd_vrerun2()
j = json.load(open(V4.V.OUT / "v_rerun_v2.json"))
r = j["rows"]["RTF_s2"]
print("RESULT " + json.dumps({"sets": sorted(r), "keys": sorted(r["a420"]), "file": j["row_summary"]["RTF_s2"]["stored_file"], "override": sorted(j.get("stored_override", {})),
      "sha": "pm_p_v4.py" in j["code_sha256"]}))
'''
    p = run(["-c", code, PM])
    line = [l for l in p.stdout.split("\n") if l.startswith("RESULT ")]
    r = json.loads(line[-1][7:]) if line else {}
    ok = (r.get("sets") == ["a010", "a420", "ind"] and "passed2" in r.get("keys", []) and r.get("file", "").endswith("eval_s2_rtx3090/PTTF_s2_e30.npz")
          and r.get("override") == ["RTF_s2"] and r.get("sha"))
    check("3 vrerun2 through v4: RTF_s2 read from the rtx3090 file, records", ok, (r, p.stderr[-300:]))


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
