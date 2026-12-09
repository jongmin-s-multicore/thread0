"""Test of H-pview (pm_pview.py, run_pm_pview.sh; design results/lab/design/20261208_ptc_pview/design.md 2-4, 6, 12; Coder 2026-12-08). CPU, small:
one fit episode per size (4), two episodes per read set, the V-pos frames of two a010 episodes. Outputs in temporary folders. No result value is printed.
  1 SHA256SUMS_pm_pview holds the new files; bash -n
  2 the shift is lc_common.shift's (rows then columns, edge lines repeated) and moves a marked pixel as asked; p_of on a quadratic sequence gives its slope
    at t = 3..12 (relative 1e-5, float32)
  3 prep: fit_shift (4, 4, 13, 196, 384) float16, fit_px (4, 5, 13), vpos (2, 3, 13, 196, 384), vpos_px (2, 3, 13), prep.json with v_token
    {rel_max, passed, frames}
  4 fit: the four outputs together; probe.json has v_read and v_pos per input, v_leak.passed (no overlap, fit splits *_train), v_p.passed with bit_equal,
    v_token.passed, values (P_X, R2_in, d, g, u) and D (qp, qd) for the six out-of-range sets; probe.npz px/<s>, keep/<s>, pxhat/<X>/<s> (2, 10) for the
    eleven sets and five inputs, vpos/px/<0|8|16>, vpos/dropped/<8|16>, vpos/pxhat/<X>/<0|8|16>; q4.npz E_in/<s>, E_out/<s>, nframes_in/<s>,
    nframes_out/<s>, n_tau/<s> (2, 10); q4.json tau and sets
  5 roll: with a made-up P folder (v_rerun_v2.json reading C_s0 only; tokens and pmom of zeros, (20, 13, 196, 384)): C_s1, C_s2 "읽지 못함 (check:
    V-rerun)"; rollout.npz roll/pxhat/<a2|b>/C_s0/<set> and real/pxhat/<a2|b>/<set> (20, 9), real/px/<set>
  6 video: twelve PNGs (four sets x frames 6, 9, 12) and frames.json with their sha256
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_pview.py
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
TD = Path(tempfile.mkdtemp(prefix="pm_pview_", dir=base))
OUTD, STORE = TD / "out", TD / "store"
FAILS, N = [], [0]
SETS = ("a060", "a080", "ind", "a125", "a160", "a040", "a026", "a010", "a200", "a248", "a420")
INPUTS = ("a", "a2", "b", "c", "d")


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


def res(p):
    line = [l for l in p.stdout.split("\n") if l.startswith("RESULT ")]
    return json.loads(line[-1][7:]) if line else {}


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_pm_pview"], cwd=PM, capture_output=True, text=True)
    check("1 SHA256SUMS_pm_pview", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(PM / "SHA256SUMS_pm_pview") if l.strip()}
    check("1 SHA256SUMS_pm_pview files", names == {"pm_pview.py", "run_pm_pview.sh", "tests/test_pm_pview.py", "README_pm_pview.md"}, names)
    check("1 bash -n", subprocess.run(["bash", "-n", str(PM / "run_pm_pview.sh")]).returncode == 0)


UNIT = r'''
import json, sys, numpy as np, torch
sys.path.insert(0, sys.argv[1])
import pm_pview as V
S = V.setup()
x = torch.zeros(1, 3, 224, 224); x[0, :, 100, 50] = 1.0
y = S["L"].shift(x, 16, -16)
moved = bool(y[0, 0, 84, 66] == 1.0 and y[0, 0, 100, 50] == 0.0)
t = np.arange(13, dtype=np.float64)
c0, c1, c2 = np.random.default_rng(0).normal(size=(3, 196, 384))
seq = (c0 + c1 * t[:, None, None] + c2 * t[:, None, None] ** 2).astype(np.float32)
p = V.p_of(seq[None])[0]
want = c1 + 2 * c2 * t[3:13, None, None]
rel = float(np.abs(p - want).max() / np.abs(want).max())
print("RESULT " + json.dumps({"moved": moved, "rel": rel}))
'''


def t2():
    r = res(run([PM], UNIT))
    check("2 shift moves a marked pixel 16 right and 16 up", r.get("moved") is True, r)
    check("2 p_of on a quadratic gives the slope at t = 3..12 (1e-5)", r.get("rel", 1) < 1e-5, r)


def t3_4():
    p = run([PM / "pm_pview.py", "prep", "--threads", 4, "--max_fit", 1, "--max_eps", 2])
    ok = p.returncode == 0 and (STORE / "prep.json").exists()
    if ok:
        sh, fpx = np.load(STORE / "fit_shift.npy", mmap_mode="r"), np.load(STORE / "fit_px.npy")
        vp, vpx = np.load(STORE / "vpos.npy", mmap_mode="r"), np.load(STORE / "vpos_px.npy")
        j = json.load(open(STORE / "prep.json"))
        ok = (sh.shape == (4, 4, 13, 196, 384) and sh.dtype == np.float16 and fpx.shape == (4, 5, 13) and vp.shape == (2, 3, 13, 196, 384) and vpx.shape == (2, 3, 13)
              and {"rel_max", "passed", "frames"} <= set(j["v_token"]) and j["v_token"]["frames"] == 52)                    # 13 frames x the first 5 fit episodes (4 here)
    check("3 prep: shapes and v_token record", ok, p.stdout[-200:] + p.stderr[-400:])
    p = run([PM / "pm_pview.py", "fit", "--threads", 4, "--max_fit", 1, "--max_eps", 2])
    have = all((OUTD / f).exists() for f in ("probe.npz", "probe.json", "q4.npz", "q4.json"))
    check("4 fit: the four outputs", p.returncode == 0 and have, p.stdout[-200:] + p.stderr[-500:])
    if not have:
        return
    j, z, q, qj = json.load(open(OUTD / "probe.json")), np.load(OUTD / "probe.npz"), np.load(OUTD / "q4.npz"), json.load(open(OUTD / "q4.json"))
    ok = (all(k in j["v_read"] and "passed" in j["v_read"][k] and k in j["v_pos"] and "passed" in j["v_pos"][k] for k in INPUTS)
          and j["v_leak"]["passed"] is True and j["v_leak"]["overlap"] == [] and all(s.endswith("_train") for s in j["v_leak"]["fit_splits"])
          and j["v_p"]["passed"] is True and j["v_p"]["bit_equal"] is True and "passed" in j["v_token"]
          and all({"P_X", "R2_in", "d", "g", "u"} <= set(j["values"][k]) for k in INPUTS)
          and set(j["D"]["qp"]) == {"a040", "a026", "a010", "a200", "a248", "a420"} and set(j["D"]["qd"]) == set(j["D"]["qp"]))
    check("4 probe.json: checks, values, D", ok, (sorted(j), sorted(j.get("v_leak", {})), j.get("v_p")))
    ok = (all(z[f"pxhat/{k}/{s}"].shape == (2, 10) for k in INPUTS for s in SETS) and all(z[f"px/{s}"].shape == (2, 10) and z[f"keep/{s}"].dtype == bool for s in SETS)
          and all(f"vpos/px/{d}" in z for d in ("0", "8", "16")) and all(f"vpos/dropped/{d}" in z for d in ("8", "16"))
          and all(f"vpos/pxhat/{k}/{d}" in z for k in INPUTS for d in ("0", "8", "16")))
    check("4 probe.npz keys and shapes", ok, sorted(z.keys())[:8])
    ok = (all(q[f"{k}/{s}"].shape == ((2,) if k != "n_tau" else (2, 10)) for k in ("E_in", "E_out", "nframes_in", "nframes_out", "n_tau") for s in SETS)
          and "tau" in qj and set(qj["sets"]) == set(SETS))
    check("4 q4.npz and q4.json", ok, sorted(q.keys())[:6])


def t5():
    fake = TD / "fake_p"
    (fake / "tokens/C_s0").mkdir(parents=True)
    (fake / "pmom/C_s0").mkdir(parents=True)
    for lab in ("ind", "a200", "a248", "a420"):
        for d in ("tokens", "pmom"):
            m = np.lib.format.open_memmap(str(fake / d / "C_s0" / f"{lab}.npy"), mode="w+", dtype=np.float32, shape=(20, 13, 196, 384))
            m.flush()
            del m
    (fake / "v_rerun_v2.json").write_text(json.dumps({"readable_rows": ["C_s0"], "unreadable_rows": ["C_s1", "C_s2"]}))
    code = r'''
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import pm_pview as V
V.P_RUNS = Path(sys.argv[2])
import argparse
assert V.cmd_roll(argparse.Namespace(threads=4, max_fit=1, max_eps=2)) == 0
import numpy as np
z = np.load(V.OUT / "rollout.npz")
j = json.load(open(V.OUT / "rollout.json"))
ok = all(z[f"roll/pxhat/{k}/C_s0/{s}"].shape == (20, 9) and z[f"real/pxhat/{k}/{s}"].shape == (20, 9) for k in ("a2", "b") for s in ("ind", "a200", "a248", "a420"))
ok = ok and all(z[f"real/px/{s}"].shape == (20, 9) for s in ("ind", "a200", "a248", "a420"))
print("RESULT " + json.dumps({"ok": bool(ok), "unread": [r for r, v in j["rows"].items() if v == "읽지 못함 (check: V-rerun)"]}))
'''
    r = res(run([PM, fake], code))
    check("5 roll: C_s0 read, C_s1 and C_s2 unreadable, keys and shapes", r.get("ok") is True and r.get("unread") == ["C_s1", "C_s2"], r)


def t6():
    p = run([PM / "pm_pview.py", "video", "--threads", 4])
    f = OUTD / "video" / "frames.json"
    j = json.load(open(f)) if f.exists() else {}
    check("6 video: twelve PNGs and their sha256", p.returncode == 0 and len(j.get("frames", {})) == 12 and len(list((OUTD / "video").glob("*.png"))) == 12, p.stderr[-300:])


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
