"""Test of candidate P v2 (pm_p_v2.py, run_pm_p_v2.sh; design 52; Coder 2026-12-08). CPU. No result value is printed (keys, flags).
  1 SHA256SUMS_pm_p_v2 holds the new files; SHA256SUMS_pm_p (passed) unchanged; bash -n
  2 vrerun2's three conditions at their edges, on a made-up stored evaluation of one row (C_s0, four sets) and made-up rollout files:
    a identical -> readable, passed1 true (8 episodes, so one pixel cell moves a g(k) mean by less than 0.01)
    b one pixel cell at relative 4.9e-2 -> passed2 true; at 5.1e-2 -> passed2 false, the row unreadable
    c token cells at relative 0.99e-2 -> passed1 true; at 1.01e-2 -> passed1 false and the row still readable (52: 1 alone is written)
    d every pixel of a420 scaled so that the g(k) mean moves by 0.0099 -> passed3 true; by 0.0101 -> passed3 false, unreadable
    e no stored token cell -> token_skipped, passed1 null, readable
    f the recorded counts: px_over_1e3 and its ratio, px_cells, card_stored from the stored meta
  3 real, small: roll C_s0 (mid4) and RTF_s0 (nine) with two episodes and probes of 4 rows; vrerun2 writes both rows with every key; then with a
    v_rerun_v2.json that reads C_s0 and not RTF_s0: m1 and m2 keep C and write RTF as unreadable ("seeds", "seeds_design", "unreadable", rows["RTF"]);
    oracles prints C_s0; the oracle of C_s0 (one episode) and m3 write C with the same fields
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_p_v2.py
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
TD = Path(tempfile.mkdtemp(prefix="pm_p_v2_", dir=base))
FAILS, N = [], [0]


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-500:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_pm_p_v2", "SHA256SUMS_pm_p"], cwd=PM, capture_output=True, text=True)
    check("1 sha256 of SHA256SUMS_pm_p_v2 and the passed pm_p set", p.returncode == 0, p.stdout[-300:] + p.stderr)
    names = {l.split()[1] for l in open(PM / "SHA256SUMS_pm_p_v2") if l.strip()}
    check("1 SHA256SUMS_pm_p_v2 files", names == {"pm_p_v2.py", "run_pm_p_v2.sh", "tests/test_pm_p_v2.py", "README_pm_p_v2.md"}, names)
    check("1 bash -n", subprocess.run(["bash", "-n", str(PM / "run_pm_p_v2.sh")]).returncode == 0)


EDGE = r'''
import json, sys, numpy as np
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import pm_p_v2 as V
P, PR = V.P, V.PR
out = Path(sys.argv[2])
case = sys.argv[3]
SETS = PR.SETS["mid4"]
rng = np.random.default_rng(0)
n = 8
tok = rng.normal(size=(n, 13, 196, 384)).astype(np.float32)
px = 1000.0 + rng.integers(0, 500, size=(n, 13)).astype(np.float64)
px[:, :4] = np.nan
for lab in SETS:
    (out / "tokens" / "C_s0").mkdir(parents=True, exist_ok=True)
    (out / "px" / "C_s0").mkdir(parents=True, exist_ok=True)
    np.save(out / "tokens" / "C_s0" / f"{lab}.npy", tok)
    np.save(out / "px" / "C_s0" / f"{lab}.npy", px)
(out / "roll_C_s0.json").write_text("{}")
stored = {}
for lab, key in SETS.items():
    old = px.copy()
    rm = tok[:, :, :, :].astype(np.float64).mean(2)
    vt = tok[0].astype(np.float64)
    if case == "b_in" and lab == "a248": old[0, 6] = px[0, 6] / (1 + 4.9e-2)
    if case == "b_out" and lab == "a248": old[0, 6] = px[0, 6] / (1 + 5.1e-2)
    if case == "c_in" and lab == "ind": rm = rm.copy(); rm[0, 5, 0] += 0.99e-2 * np.abs(rm[:, 4:]).max() * 1.0
    if case == "c_out" and lab == "ind": rm = rm.copy(); rm[0, 5, 0] += 1.01e-2 * np.abs(rm[:, 4:]).max() * 1.0
    if case == "d_in" and lab == "a420": old[:, 4:] = px[:, 4:] / np.exp(0.0099)
    if case == "d_out" and lab == "a420": old[:, 4:] = px[:, 4:] / np.exp(0.0101)
    stored[f"px/roll/{key}"] = old
    if case != "e":
        stored[f"roll_mean/{key}"] = rm
        stored[f"video_tokens/{key}/0"] = vt
stored["meta"] = np.array(json.dumps({"device": {"gpu": "made-up card"}}))
np.savez(out / "stored_C_s0.npz", **stored)
vread = {f"px_pair/{key}": np.full((n, 13), 1000.0) for key in SETS.values()}
np.savez(out / "vread.npz", **vread)
P.OUT = V.OUT = out
P.VREAD = out / "vread.npz"
P.d_of = lambda key: 1.0
V.stats = lambda cond: (np.zeros(384), np.ones(384))
PR.ROWS = {"mid4": ["C_s0"], "nine": []}
PR.STORED = dict(PR.STORED, C=(out / "stored_C_s0.npz", "px/roll/{key}"))
V.cmd_vrerun2(None)
j = json.load(open(out / "v_rerun_v2.json"))
s = j["row_summary"]["C_s0"]
r = j["rows"]["C_s0"]
print("RESULT " + json.dumps({"readable": s["readable"], "passed1": s["passed1"], "passed2": s["passed2"], "passed3": s["passed3"],
      "skipped": [r[l]["token_skipped"] for l in SETS], "keys": sorted(r["a420"]), "skeys": sorted(s), "card": "made-up card" in s["card_stored"],
      "cells": s["px_cells"], "ratio_ok": all(abs(r[l]["px_over_1e3_ratio"] - r[l]["px_over_1e3"] / r[l]["px_cells"]) < 1e-15 for l in SETS)}))
'''


def edge(case):
    d = TD / f"edge_{case}"
    d.mkdir()
    (TD / "edge.py").write_text(EDGE)
    p = subprocess.run([str(PY), str(TD / "edge.py"), str(PM), str(d), case], capture_output=True, text=True,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT)))
    line = [l for l in p.stdout.split("\n") if l.startswith("RESULT ")]
    return (json.loads(line[-1][7:]) if line else {}), p.stdout[-300:] + p.stderr[-300:]


def t2():
    r, o = edge("a")
    check("2a identical: readable, passed1 true", r.get("readable") is True and r.get("passed1") is True, o)
    r, o = edge("b_in")
    check("2b pixel cell at 4.9e-2: passed2 true", r.get("passed2") is True and r.get("readable") is True, o)
    r, o = edge("b_out")
    check("2b pixel cell at 5.1e-2: passed2 false, unreadable", r.get("passed2") is False and r.get("readable") is False, o)
    r, o = edge("c_in")
    check("2c token at 0.99e-2: passed1 true", r.get("passed1") is True and r.get("readable") is True, o)
    r, o = edge("c_out")
    check("2c token at 1.01e-2: passed1 false, still readable", r.get("passed1") is False and r.get("readable") is True, o)
    r, o = edge("d_in")
    check("2d g(k) and u moved by 0.0099: passed3 true", r.get("passed3") is True and r.get("readable") is True, o)
    r, o = edge("d_out")
    check("2d g(k) and u moved by 0.0101: passed3 false, unreadable", r.get("passed3") is False and r.get("readable") is False, o)
    r, o = edge("e")
    check("2e no stored token: skipped, passed1 null, readable", r.get("skipped") == [True] * 4 and r.get("passed1") is None and r.get("readable") is True, o)
    want = {"token_rel_max", "token_source", "token_skipped", "passed1", "px_rel_max", "px_over_1e3", "px_over_1e3_ratio", "px_over_5e2", "px_cells",
            "g_mean_absdiff_max", "passed2", "u_absdiff", "passed3"}
    check("2f recorded fields, ratio, card", set(r.get("keys", [])) == want and r.get("card") and r.get("cells") == 288 and r.get("ratio_ok")
          and {"readable", "passed1", "passed2", "passed3", "token_rel_max", "px_over_1e3", "px_cells", "card_stored", "stored_file", "stored_sha256"} <= set(r.get("skeys", [])), r)


def sourced_env(out):
    p = subprocess.run(["bash", "-c", "source repro/env.sh >/dev/null 2>&1; env -0"], cwd=REPO, capture_output=True)
    env = dict(kv.split("=", 1) for kv in p.stdout.decode().split("\0") if "=" in kv)
    env.update(CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), OMP_NUM_THREADS="4", PM_P_OUT=str(out))
    return env


def t3():
    out = TD / "p"
    env = sourced_env(out)
    run = lambda args: subprocess.run([str(PY)] + [str(x) for x in args], cwd=REPO, capture_output=True, text=True, env=env)
    for cond, row in (("mid4", "C_s0"), ("nine", "RTF_s0")):
        p = run([PM / "pm_p_roll.py", "roll", "--cond", cond, "--row", row, "--max_eps", 2, "--threads", 4, "--workers", 2, "--out", out])
        check(f"3 roll {row}", p.returncode == 0, p.stdout[-200:] + p.stderr[-300:])
    for cond in ("mid4", "nine"):
        p = run([PM / "pm_p.py", "probe", "--cond", cond, "--max_rows", 4])
        check(f"3 probe {cond}", p.returncode == 0, p.stderr[-300:])
    code = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
import pm_p_v2 as V
V.PR.ROWS = {"mid4": ["C_s0"], "nine": ["RTF_s0"]}
V.cmd_vrerun2(None)
j = json.load(open(V.OUT / "v_rerun_v2.json"))
print("RESULT " + json.dumps({"rows": sorted(j["rows"]), "sets": {r: sorted(v) for r, v in j["rows"].items()}, "top": sorted(j)}))
'''
    p = run(["-c", code, PM])
    line = [l for l in p.stdout.split("\n") if l.startswith("RESULT ")]
    r = json.loads(line[-1][7:]) if line else {}
    check("3 vrerun2 on the two real rows: keys", r.get("rows") == ["C_s0", "RTF_s0"] and r.get("sets", {}).get("C_s0") == ["a200", "a248", "a420", "ind"]
          and r.get("sets", {}).get("RTF_s0") == ["a010", "a420", "ind"] and {"readable_rows", "unreadable_rows", "passed", "row_summary"} <= set(r.get("top", [])),
          (r, p.stderr[-300:]))
    j = json.load(open(out / "v_rerun_v2.json"))
    j["readable_rows"], j["unreadable_rows"] = ["C_s0"], ["RTF_s0"]
    (out / "v_rerun_v2.json").write_text(json.dumps(j))
    p = run([PM / "pm_p_roll.py", "oracle", "--row", "C_s0", "--w", out / "probe_mid4_w.npy", "--max_eps", 1, "--threads", 4, "--workers", 2, "--out", out])
    check("3 oracle C_s0", p.returncode == 0, p.stderr[-300:])
    code = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
import pm_p_v2 as V
V.PR.ROWS = {"mid4": ["C_s0"], "nine": ["RTF_s0"]}
V.P.SEEDS = {"C": [0], "RTF": [0]}
assert V.cmd_m("m1") == 0
V.PR.ROWS = {"mid4": ["C_s0"], "nine": ["RTF_s0"]}
V.P.SEEDS = {"C": [0], "RTF": [0]}
assert V.cmd_m("m2") == 0
V.PR.ROWS = {"mid4": ["C_s0"], "nine": ["RTF_s0"]}
V.P.SEEDS = {"C": [0]}
assert V.cmd_m("m3") == 0
o = {}
for f in ("m1", "m2", "m3"):
    j = json.load(open(V.OUT / f"{f}.json"))
    o[f] = {"seeds": j["seeds"], "design": j["seeds_design"], "unread": j["unreadable"], "rows": {k: sorted(v) for k, v in j["rows"].items()}}
print("RESULT " + json.dumps(o))
'''
    p = run(["-c", code, PM])
    line = [l for l in p.stdout.split("\n") if l.startswith("RESULT ")]
    r = json.loads(line[-1][7:]) if line else {}
    m1, m2, m3 = r.get("m1", {}), r.get("m2", {}), r.get("m3", {})
    ok = (m1.get("seeds") == {"C": [0], "RTF": []} and m1.get("design") == {"C": [0], "RTF": [0]} and m1.get("unread") == {"RTF_s0": "읽지 못함 (check: V-rerun)"}
          and m1.get("rows", {}).get("RTF") == ["unreadable"] and "a420" in m1.get("rows", {}).get("C", [])
          and m2.get("rows", {}).get("RTF") == ["unreadable"] and m2.get("seeds", {}).get("C") == [0]
          and m3.get("seeds") == {"B": [], "M": [], "C": [0]} and m3.get("rows", {}).get("B") == ["unreadable"] and "du_w" in m3.get("rows", {}).get("C", []))
    check("3 m1, m2, m3 v2: readable rows kept, unreadable written", ok, (r, p.stderr[-400:]))
    p = run([PM / "pm_p_v2.py", "oracles"])
    check("3 oracles prints the readable mid4 rows", p.returncode == 0 and p.stdout.split() == ["C_s0"], p.stdout[-200:] + p.stderr[-200:])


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
