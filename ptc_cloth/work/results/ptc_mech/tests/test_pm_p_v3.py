"""Test of candidate P v3 (pm_p_v3.py, run_pm_p_v3.sh; design 53; Coder 2026-12-08). CPU, small. No result value is printed (keys, flags).
  1 SHA256SUMS_pm_p_v3 holds the new files; SHA256SUMS_pm_p and _v2 (passed) unchanged; bash -n
  2 real, small: roll C_s0 and M_s0 (two episodes), probes of 4 rows, a v_rerun_v2.json that reads C_s0 and M_s0 with design seeds C [0, 1] and M [0];
    m1, m2: rows["C"] unreadable (one readable seed < 2), per_seed has C_s0, "seeds" C [0], "seeds_in_value" C []; rows["M"] has a value (one seed is
    enough for M), "seeds_in_value" M [0]; family_min_seeds; m3 (oracles of C_s0 and M_s0, one episode): rows["C"] unreadable, rows["M"] with du_w, "seeds" =
    "seeds_in_value"
  3 oracles through v3 prints the readable mid4 rows
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_p_v3.py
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
TD = Path(tempfile.mkdtemp(prefix="pm_p_v3_", dir=base))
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


def run(args):
    return subprocess.run([str(PY)] + [str(x) for x in args], cwd=REPO, capture_output=True, text=True, env=ENV)


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_pm_p_v3", "SHA256SUMS_pm_p_v2", "SHA256SUMS_pm_p"], cwd=PM, capture_output=True, text=True)
    check("1 sha256 of SHA256SUMS_pm_p_v3 and the passed P sets", p.returncode == 0, p.stdout[-300:] + p.stderr)
    names = {l.split()[1] for l in open(PM / "SHA256SUMS_pm_p_v3") if l.strip()}
    check("1 SHA256SUMS_pm_p_v3 files", names == {"pm_p_v3.py", "run_pm_p_v3.sh", "tests/test_pm_p_v3.py", "README_pm_p_v3.md"}, names)
    check("1 bash -n", subprocess.run(["bash", "-n", str(PM / "run_pm_p_v3.sh")]).returncode == 0)


def t2_3():
    for row in ("C_s0", "M_s0"):
        p = run([PM / "pm_p_roll.py", "roll", "--cond", "mid4", "--row", row, "--max_eps", 2, "--threads", 4, "--workers", 2, "--out", OUTD])
        check(f"2 roll {row}", p.returncode == 0, p.stderr[-300:])
    for cond in ("mid4", "nine"):
        p = run([PM / "pm_p.py", "probe", "--cond", cond, "--max_rows", 4])
        check(f"2 probe {cond}", p.returncode == 0, p.stderr[-300:])
    (OUTD / "v_rerun_v2.json").write_text(json.dumps({"readable_rows": ["C_s0", "M_s0"], "unreadable_rows": ["C_s1"], "passed": False}))
    for row in ("C_s0", "M_s0"):
        p = run([PM / "pm_p_roll.py", "oracle", "--row", row, "--w", OUTD / "probe_mid4_w.npy", "--max_eps", 1, "--threads", 4, "--workers", 2, "--out", OUTD])
        check(f"2 oracle {row}", p.returncode == 0, p.stderr[-300:])
    code = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
import pm_p_v3 as V3
V = V3.V
def reset():
    V.PR.ROWS = {"mid4": ["C_s0", "C_s1", "M_s0"], "nine": []}
    V.P.SEEDS = {"C": [0, 1], "M": [0]}
o = {}
for m in ("m1", "m2", "m3"):
    reset()
    assert V3.cmd_m(m) == 0
    j = json.load(open(V.OUT / f"{m}.json"))
    o[m] = {"rows": {k: sorted(v) for k, v in j["rows"].items()}, "per_seed": sorted(j["per_seed"]), "seeds": j["seeds"], "in_value": j["seeds_in_value"],
            "min": j["family_min_seeds"], "unread": j["unreadable"]}
print("RESULT " + json.dumps(o))
'''
    p = run(["-c", code, PM])
    line = [l for l in p.stdout.split("\n") if l.startswith("RESULT ")]
    r = json.loads(line[-1][7:]) if line else {}
    m1, m2, m3 = r.get("m1", {}), r.get("m2", {}), r.get("m3", {})
    ok1 = (m1.get("rows", {}).get("C") == ["unreadable"] and "C_s0" in m1.get("per_seed", []) and m1.get("seeds", {}).get("C") == [0]
           and m1.get("in_value", {}).get("C") == [] and "a420" in m1.get("rows", {}).get("M", []) and m1.get("in_value", {}).get("M") == [0]
           and m1.get("min") == {"B": 2, "C": 2, "other": 1} and m1.get("unread") == {"C_s1": "읽지 못함 (check: V-rerun)"})
    check("2 m1: C unreadable with one seed, M valued, seeds and seeds_in_value", ok1, (m1, p.stderr[-300:]))
    ok2 = m2.get("rows", {}).get("C") == ["unreadable"] and "a420" in m2.get("rows", {}).get("M", []) and m2.get("in_value", {}).get("M") == [0]
    check("2 m2: the same rule", ok2, m2)
    ok3 = (m3.get("rows", {}).get("C") == ["unreadable"] and "du_w" in m3.get("rows", {}).get("M", []) and m3.get("seeds") == m3.get("in_value")
           and m3.get("in_value", {}).get("C") == [])
    check("2 m3: C unreadable, M valued, seeds = seeds_in_value", ok3, m3)
    p = run([PM / "pm_p_v3.py", "oracles"])
    check("3 oracles through v3", p.returncode == 0 and sorted(p.stdout.split()) == ["C_s0", "M_s0"], p.stdout[-200:] + p.stderr[-200:])


try:
    for t in (t1, t2_3):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
