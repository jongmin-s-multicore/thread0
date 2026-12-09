"""The R-TF row (R1: PT-C form trained with teacher forcing, seed 0; design 20261208_ptc_mechanism) for the mid4 figures v2 (Paper 2026-12-08; Coder2).
Values come from the evaluation files runs/ptc_mech/eval/R1_s0_e26..e30.npz that the Engineer checked (record 106; Hardware's list
runs/lab/hardware/pm/lists/R1_s0_eval.sha256), computed with the passed mid4 report code imported unchanged: m4_report.oor_draws (g_roll draws, design 14.2),
m4_report.in_range (P_roll, P_EncDec) and m4_report.step_g (g by step), the same functions and the same rule as the C rows (a seed = the mean of its five
checkpoints). The R1 files must have the sha256 of the list; the same computation of PT-C seed 0 must equal the stored values (else the script stops)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figcommon as F  # noqa: E402
import fig_size_readout as FS  # noqa: E402
import fig_u_k as FK  # noqa: E402

LABEL = "R-TF (PT-C form, teacher forcing; seed 0)"
STYLE = {"color": "#7b3f61", "ls": (0, (3, 1.6)), "marker": "D", "mfc": "white"}
EVAL = F.ROOT / "runs" / "ptc_mech" / "eval"
SHALIST = F.ROOT / "runs" / "lab" / "hardware" / "pm" / "lists" / "R1_s0_eval.sha256"
KS = (26, 27, 28, 29, 30)
TOL = 1e-9


def labs():
    return [f"R1_s0_e{j}" for j in KS]


def checked_files():
    """the five R1 files, each with the sha256 Hardware listed (the list the Engineer checked)"""
    want = {l.split()[1]: l.split()[0] for l in open(SHALIST) if l.strip()}
    out = {}
    for j in KS:
        p = EVAL / f"R1_s0_e{j}.npz"
        h = F.sha256(p)
        if want.get(f"eval/{p.name}") != h:
            raise SystemExit(f"{p}: sha256 differs from {SHALIST}")
        out[str(p)] = h
    return out


def load_data():
    """m4_report_f.load (the mid4 rows) with the R1 run-checkpoints added"""
    sys.path.insert(0, str(FK.MID4))
    import m4_report as R
    import m4_report_f as RF
    D = RF.load(str(FK.EVAL), np.load(FK.VREAD, allow_pickle=False), np.load(FK.COUNTS, allow_pickle=False))
    for j, lab in zip(KS, labs()):
        z = np.load(EVAL / f"{lab}.npz", allow_pickle=False)
        m = json.loads(str(z["meta"]))
        assert (m["kind"], m["arm"], m["seed"]) == ("PT", "TF", 0), f"{lab}: not the R1 run"
        assert all(m["names_equal"][s] for s in D.real), f"{lab}: episode names differ"
        D.rows[lab] = {s: {"roll": z[f"px/roll/{s}"], "one": z[f"px/one/{s}"], "z1": z[f"z1/{s}"], "copy": z[f"z1/copy/{s}"]} for s in D.real}
    return D, R, RF


def size_points(D, R, RF, stored):
    """figure 1: {size: {value, lo, hi, g}}; the check of PT-C seed 0 against m4f_values' C_g_roll"""
    c0 = [RF.lab_c("0", j) for j in R.KS]
    pts, diff = {}, []
    for name, rec in stored["sizes"].items():
        dr = R.oor_draws(D, name, labs() + c0)
        b = R.band(np.mean([dr[l]["g_roll"] for l in labs()], 0))
        pts[float(rec["size"])] = FS.seed_point(b, rec["side"])
        mine = R.band(np.mean([dr[l]["g_roll"] for l in c0], 0))
        theirs = rec["seeds"]["0"]["C_g_roll"]
        diff += [abs(mine[q] - theirs[q]) for q in ("value", "lo", "hi")]
    ld = {l: R.in_range(D, l) for l in labs() + c0}
    for name, x in FS.IN_SIZES.items():
        lv = [np.log(ld[l]["sets"][name]["P_roll"] / ld[l]["sets"][name]["P_EncDec"]) for l in labs()]
        pts[x] = {"value": float(np.exp(np.mean(lv))), "lo": None, "hi": None}
        for l in c0:
            g = stored["gate"][l]["sets"][name]
            diff += [abs(ld[l]["sets"][name][q] - g[q]) for q in ("P_roll", "P_EncDec")]
    check = {"what": "PT-C seed 0 computed the same way vs m4f_values (C_g_roll value, lo, hi; gate P_roll, P_EncDec)", "max_abs_diff": float(max(diff)), "tol": TOL,
             "passed": bool(max(diff) <= TOL)}
    if not check["passed"]:
        raise SystemExit("PT-C seed 0 recomputed differs from m4f_values.json")
    return pts, check


def step_u(D, R, stored):
    """figure 3: {panel: u(k) of R1, k = 1..9}"""
    out = {}
    for s, short, _ in FK.PANELS:
        g = np.mean([R.step_g(D, s, l)["roll"] for l in labs()], 0)
        out[short] = [float(x) for x in g / stored["sizes"][s]["d"]["value"]]
    return out
