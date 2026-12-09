"""Analyst: synthetic tests of pm_r1seeds_v1.py (no real values). Usage: python -I pm_r1seeds_v1_test.py SCRATCH_DIR
Builds fake COUNTS, vread, stored C/M/B files, R1 seed files, eye files and long-rollout files under SCRATCH_DIR, points the module's path constants
there, and runs six cases. Prints case -> (passing seeds, seed states, 4.2 R1 vs C mark, sentence, record problems)."""
import datetime as dt
import importlib.util
import json
import os
import sys
import types
from pathlib import Path

import numpy as np

W = Path(sys.argv[1]); W.mkdir(parents=True, exist_ok=True)
H = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("pmr", H / "pm_r1seeds_v1.py")
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
rng = np.random.default_rng(3)
n = 20
SETS = M.IN + list(M.OOR)
size = {"nine/a060": .6, "nine/a080": .8, "nine/ind": 1., "nine/a125": 1.25, "nine/a160": 1.6, "nine/a200": 2., "nine/a248": 2.48, "pr420/a420": 4.2}
real = {s: 2000 * size[s] * (1 + 0.05 * rng.standard_normal((n, 13))) for s in SETS}
(W / "lc").mkdir(exist_ok=True); (W / "lc" / "stage0").mkdir(exist_ok=True)
np.savez(W / "lc" / "counts.npz", **{f"px/{s}": real[s] for s in SETS})
np.savez(W / "lc" / "stage0" / "vread.npz", **{f"px_pair/{s}": real[s] * 1.0 for s in SETS})


def pred(s, keep):
    # keep = fraction of the size difference from 1.60 kept above the edge
    a = size[s]
    t = a if a <= 1.6 else 1.6 * (a / 1.6) ** keep
    return real[s] * t / a


def ck(keep, bias=1.0):
    d = {}
    for s in SETS:
        d[f"px/roll/{s}"] = pred(s, keep) * (bias if s in M.IN else 1.0)
        d[f"z1/{s}"] = np.full((n, 13), 0.5); d[f"z1/copy/{s}"] = np.ones((n, 13))
    return d


E4M = W / "e4m"; E4M.mkdir(exist_ok=True)
for s_ in (0, 1, 2):
    for k in M.KS:
        np.savez(E4M / f"PTC_s{s_}_e{k}.npz", **ck(0.5 + 0.02 * s_))
        np.savez(E4M / f"M_s{s_}_e{k}.npz", **ck(0.55))
dd = {}
for v in M.B_SEEDS.values():
    for lab in v:
        c = ck(0.3)
        for s in SETS:
            dd[f"px/roll_shared/{lab}/{s}"] = c[f"px/roll/{s}"]; dd[f"z1_std/{lab}/{s}"] = c[f"z1/{s}"]; dd[f"z1_std/copy/{s}"] = c[f"z1/copy/{s}"]
np.savez(E4M / "dino_mid4.npz", **dd)
M.P = types.SimpleNamespace(COUNTS=W / "lc" / "counts.npz", RUNS=W / "lc")
M.E4M = E4M


def case(name, seeds_keep, now, eye_bad=None, late=None, div=None):
    RUNS = W / f"runs_{name}"; (RUNS / "eval").mkdir(parents=True, exist_ok=True)
    eye, e2d = {}, W / f"eye2_{name}"; e2d.mkdir(exist_ok=True)
    for sd, keep in seeds_keep.items():
        for k in M.KS:
            f = RUNS / "eval" / f"R1_s{sd}_e{k}.npz"
            np.savez(f, **ck(keep, bias=1.03))
            t = (late or {}).get(sd, "2026-12-09T02:00:00Z")
            os.utime(f, (dt.datetime.fromisoformat(t.replace("Z", "+00:00")).timestamp(),) * 2)
        row = "R1" if sd == 0 else f"R1s{sd}"
        cks = {f"R1_s{sd}_e{k}": {"pass": not (eye_bad == sd and k in (26, 27))} for k in M.KS}
        eye[row] = {"utc": "2026-12-09T02:10:00Z", "checkpoints": cks}
        (e2d / f"vframe_eye2_R1_s{sd}.json").write_text(json.dumps({"locked_utc": "2026-12-09T02:05:00Z", "checkpoints": cks}))
    if div is not None:
        (RUNS / f"r1_s{div}").mkdir(exist_ok=True); (RUNS / f"r1_s{div}" / "R1_DIVERGED").write_text("")
    (W / f"eye_{name}.json").write_text(json.dumps(eye))
    LR = W / f"long_{name}"; (LR / "eval").mkdir(parents=True, exist_ok=True); LS = W / f"store_{name}"; LS.mkdir(exist_ok=True)
    enc = 2000 * (1 + 0.05 * rng.standard_normal((n, 56)))
    np.savez(LS / "prep_ind.npz", px_encdec=enc, px_real=enc)
    np.savez(LR / "eval" / "R1_s0.npz", **{"px/roll/ind": enc * 1.03})
    out = W / f"o_{name}.json"
    sys.argv = ["x", str(RUNS), str(out), "--eye", str(W / f"eye_{name}.json"), "--eye2-dir", str(e2d), "--now", now,
                "--long-runs", str(LR), "--long-store", str(LS), "--draws", "300"]
    M.PROB.clear()
    try:
        M.main()
    except SystemExit:
        pass
    R = json.load(open(out))
    print(name, R["R1_passing_seeds"], {k: v["state"] for k, v in R["R1_seeds"].items()}, R["rows_60.2"]["4.2"]["R1 vs C"]["mark"],
          "|", R["sentence_60.2"], "| b R1 s0 ind", round(R["b_60.4"]["R1"]["seeds"]["0"]["b"]["nine/ind"], 4), "| long", R["b_long_1.00 (60.4)"].get("R1_s0"), R["record_problems"])


case("three", {0: 0.2, 1: 0.2, 2: 0.2}, "2026-12-09T03:00:00Z")
case("two_late", {0: 0.2, 1: 0.2}, "2026-12-09T04:30:00Z")
case("eye_gate", {0: 0.2, 1: 0.2, 2: 0.2}, "2026-12-09T04:30:00Z", eye_bad=1)
case("one", {0: 0.2, 2: 0.2}, "2026-12-09T04:30:00Z", late={2: "2026-12-09T04:10:00Z"}, div=1)
case("pending", {0: 0.2}, "2026-12-09T02:30:00Z")
case("less", {0: 0.8, 1: 0.8, 2: 0.8}, "2026-12-09T03:00:00Z")
