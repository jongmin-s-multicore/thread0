"""Independent re-computation of the values of the lr-schedule test (design 20261119_cloth_mid4_lr_schedule, 11 "To Engineer", criterion "독립 다시 계산"; Coder 2026-11-19). Standard library and numpy only.
It does not import analyze_lr.py, analyze_longer_g.py, ms_lib, analyze_b, analyze_ms or ms_design (independence_checks() reads this file's own imports and fails when one of them is there). From the evaluation parts (npz) of the two arms it
recomputes, with its own code, for every run-checkpoint and the nine sizes P_roll and P_1 (the point values by plain loops with exactly rounded sums, the bootstrap draws with numpy from the draw rule of the design: one generator per size,
numpy.random.default_rng([0, index of the size, 2000]), multinomial resampling of the 100 episodes; row 0 of the weights is the point value), and from them for both arms D, dP, D_W1, D_W2, F_W1, F_W2 (overall, per seed and per run-checkpoint), r_D and r_F of
the arms, q_F and q_D (the draws of the two arms are paired through the same resampled episodes) with their per-seed ratios and directions, the signed error s(seed, epoch) and s_W2(seed), the in-range counts, the one-step versions, the classes of the sizes 0.26, 0.40,
2.00 and 2.48 at the epochs 29 and 30 of the lowered run (rollout and one step, with the epoch-30 intervals) and the conditions of design 9.2 and 9.3. It then compares every number, boolean and string with values/lr.json leaf by leaf: the numbers must be
equal within 1e-9 (the intervals come from the same draw rule, so they are equal too), and counts the leaves that are only in one of the two.
Inputs read besides the parts: values/lr.json (to compare), the VS1 records train/check/lr_mid4_s<seed>.json (which seeds' first half equals the constant run's: epochs 10-15 of the lowered arm are then the constant run's, else its own),
results/lab/cloth_mid4_seeds03/values/b.json "reference" (the law constants Q_law of the sizes 0.26, 0.40, 2.00, 2.48: inputs of the design, checked here against values/longer.json: u_law of the constant arm), values/longer.json (the constant arm's stored values).
Output: values/lr_recompute.json (counts, largest difference, the first mismatches, headline values, independence and config checks) and a printed summary line. Exit code 0 when every leaf matches, 1 when not, 2 for an input error.
usage: python recompute_lr_independent.py [--lr_json values/lr.json] [--parts_dir runs/lab/cloth_mid4_lr/leval/eval] [--constant_parts_dir runs/lab/cloth_mid4_longer/leval/eval] [--train_dir runs/lab/cloth_mid4_lr/train] [--out values/lr_recompute.json] [--selftest]
"""
import argparse
import ast
import glob
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback

import numpy as np

ROOT = os.environ["DINO_WORK"]
LR_JSON = f"{ROOT}/results/lab/cloth_mid4_lr/values/lr.json"
OUT_JSON = f"{ROOT}/results/lab/cloth_mid4_lr/values/lr_recompute.json"
LONGER_JSON = f"{ROOT}/results/lab/cloth_mid4_longer/values/longer.json"
B_JSON = f"{ROOT}/results/lab/cloth_mid4_seeds03/values/b.json"
TOL = 1e-9
SIZES = ["a026", "a040", "a060", "a080", "ind", "a125", "a160", "a200", "a248"]
MID4 = ["a060", "a080", "a125", "a160"]
U_SIZES = ["a026", "a040", "a200", "a248"]
SEEDS = [0, 1, 2, 3]
ROLL_STEPS, ONE_STEPS = (1, 12), (2, 12)          # P_roll: steps 1..12; P_1: steps 2..12 (both ends included)
B_RATIO, BOOT_SEED = 2000, 0
W = {"W1": [11, 12, 13, 14, 15], "W2": [26, 27, 28, 29, 30]}
FIRST_HALF = [10, 11, 12, 13, 14, 15]
LOWERED_EPOCHS = [20, 25, 26, 27, 28, 29, 30]
BOUNDS = (0.90, 1.10)
Q_TRUE, Q_FALSE, D_TRUE_MIN, D_FALSE_MAX, S_MIN, N_SEEDS = 0.5, 0.8, 0.025, 0.020, 0.010, 3
THIRD, TWO_THIRDS = 1.0 / 3.0, 2.0 / 3.0
RUN_S, RUN_L = (lambda s: f"mid4S_s{s}"), (lambda s: f"mid4L_s{s}")
LABEL_RE = re.compile(r"^(mid4S|mid4L)_s(\d+)_e(\d+)$")


class InputError(Exception):
    """a file is missing or unreadable, or an array the recompute needs is not there (exit code 2)"""


# ------------------------------------------------------------------ small helpers ------------------------------------------------------------------
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def fsum(xs):
    try:
        return math.fsum(xs)
    except (ValueError, OverflowError):
        return math.nan


def now_utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def norm(x):
    """json-safe copy: numpy scalars to python, a non-finite float to None (as the values json does), keys to strings"""
    if x is None or isinstance(x, (bool, str)):
        return x
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, dict):
        return {str(k): norm(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [norm(v) for v in x]
    if isinstance(x, np.ndarray):
        return norm(x.tolist())
    raise TypeError(f"cannot record {type(x).__name__}")


# ------------------------------------------------------------------ reading a part and the draws ------------------------------------------------------------------
class Part:
    """one evaluation part (npz of cloth_size_eval2.py): meta (json text) and arrays <size>/<kind>/<label> of (episodes, 13 model steps)"""

    def __init__(self, path):
        if not os.path.exists(path):
            raise InputError(f"part not found: {path}")
        self.path = os.path.abspath(path)
        self.sha256 = sha256_file(self.path)
        try:
            self.z = np.load(self.path)
            self.keys = set(self.z.files)
            self.meta = json.loads(str(self.z["meta"]))
        except Exception as e:
            raise InputError(f"part {path} cannot be read: {e!r}")
        self.labels = list(self.meta["models"])
        self.sizes = [s for s in SIZES if f"{s}/kf" in self.keys]
        self.gpu = self.meta.get("gpu_name")

    def array(self, size, key):
        name = f"{size}/{key}"
        if name not in self.keys:
            raise InputError(f"{self.path}: the array {name} is not there")
        a = self.z[name]
        if a.ndim != 2 or a.shape[1] < 13:
            raise InputError(f"{self.path}: the array {name} is not (episodes, 13 steps)")
        return a


def total(rows, k0, k1):
    """sum over all episodes and the steps k0..k1 (both included) of a (episodes, steps) array, exactly rounded"""
    acc = []
    for row in rows.tolist():
        for k in range(k0, k1 + 1):
            acc.append(row[k])
    return fsum(acc)


def point_ratio(num, den, steps):
    a, b = total(num, *steps), total(den, *steps)
    try:
        return a / b
    except ZeroDivisionError:
        return math.nan


_W_CACHE = {}


def weights(n, size):
    """(draws + 1, n): row 0 ones, then the multinomial counts of a resample with replacement; one fixed generator per size (the draw rule of the design)"""
    if (n, size) not in _W_CACHE:
        rng = np.random.default_rng([BOOT_SEED, SIZES.index(size), B_RATIO])
        out = np.ones((B_RATIO + 1, n))
        out[1:] = rng.multinomial(n, np.full(n, 1.0 / n), size=B_RATIO)
        _W_CACHE[(n, size)] = out
    return _W_CACHE[(n, size)]


def draws_of(num, den, steps, Wt):
    k0, k1 = steps
    return (Wt @ num[:, k0:k1 + 1].astype(np.float64)).sum(axis=1) / (Wt @ den[:, k0:k1 + 1].astype(np.float64)).sum(axis=1)


def band(v):
    """value, lo, hi (the 2.5 and 97.5 percentiles of the draws, row 0 left out) and the number of draws that are not finite"""
    v = np.asarray(v, float)
    d = v[1:][np.isfinite(v[1:])]
    lo, hi = (np.percentile(d, [2.5, 97.5]) if len(d) else (math.nan, math.nan))
    return {"value": float(v[0]), "lo": float(lo), "hi": float(hi), "nan_draws": int(len(v) - 1 - len(d))}


def read_parts(paths):
    """P[run][epoch][size] -> {"roll": draws, "one": draws}, plus the point values by plain loops: pt[run][epoch][size] = (roll, one)"""
    P, pt, info = {}, {}, {}
    for path in paths:
        part = Part(path)
        for label in part.labels:
            m = LABEL_RE.match(label)
            if not m:
                continue
            tag, seed, epoch = m.group(1), int(m.group(2)), int(m.group(3))
            run = f"{tag}_s{seed}"
            info[label] = {"run": run, "arm": tag, "seed": seed, "epoch": epoch, "gpu_name": part.gpu}
            for size in part.sizes:
                px, real, ah = part.array(size, f"px/{label}"), part.array(size, "px/real"), part.array(size, f"ahead1/{label}")
                n = px.shape[0]
                Wt = weights(n, size)
                P.setdefault(run, {}).setdefault(epoch, {})[size] = {"roll": draws_of(px, real, ROLL_STEPS, Wt), "one": draws_of(ah, real, ONE_STEPS, Wt)}
                pt.setdefault(run, {}).setdefault(epoch, {})[size] = (point_ratio(px, real, ROLL_STEPS), point_ratio(ah, real, ONE_STEPS))
    return P, pt, info


# ------------------------------------------------------------------ the arithmetic (own code) ------------------------------------------------------------------
def mean_arrays(xs):
    acc = xs[0].copy()
    for a in xs[1:]:
        acc = acc + a
    return acc / len(xs)


def ratio(num, den):
    if num is None or den is None:
        return None, False
    with np.errstate(all="ignore"):
        r = np.asarray(num, float) / np.asarray(den, float)
    return r, bool(np.isfinite(r[0]))


def series(Pm, run, e, sizes, kind):
    """D (kind D) or dP (kind F) of one run-checkpoint as draws, None when an epoch or size is missing"""
    p = Pm.get(run, {})
    if kind == "D":
        if e not in p or any(s not in p[e] for s in sizes):
            return None
        return mean_arrays([np.abs(p[e][s] - 1.0) for s in sizes])
    if e not in p or e - 1 not in p or any(s not in p[e] or s not in p[e - 1] for s in sizes):
        return None
    return mean_arrays([np.abs(p[e][s] - p[e - 1][s]) for s in sizes])


def window(Pm, runs, epochs, sizes, kind):
    per, missing = {}, []
    for r in runs:
        per[r] = {}
        for e in epochs:
            v = series(Pm, r, e, sizes, kind)
            if v is None:
                missing.append([r, e])
            else:
                per[r][e] = v
    allv = [v for r in runs for v in per[r].values()]
    return {"per": per, "by_run": {r: (mean_arrays(list(per[r].values())) if per[r] else None) for r in runs}, "overall": (mean_arrays(allv) if allv else None), "n": len(allv), "missing": missing, "complete": not missing}


def pack(wd):
    return {"overall": None if wd["overall"] is None else band(wd["overall"]), "by_run": {r: (None if v is None else band(v)) for r, v in wd["by_run"].items()}, "n_values": wd["n"], "complete": wd["complete"], "missing": wd["missing"],
            "per_run_epoch": {r: {str(e): band(v) for e, v in d.items()} for r, d in wd["per"].items()}}


def in_range(pt_roll, runs, epochs, sizes):
    ok, av = 0, 0
    for r in runs:
        for e in epochs:
            if e in pt_roll.get(r, {}) and all(s in pt_roll[r][e] for s in sizes):
                av += 1
                ok += int(all(BOUNDS[0] <= pt_roll[r][e][s] <= BOUNDS[1] for s in sizes))
    return {"count": ok, "available": av, "planned": len(runs) * len(epochs)}


def arm_block(Pm, ptm, runs, sizes):
    ws = {f"{k}_{w}": window(Pm, runs, eps, sizes, k) for k in ("D", "F") for w, eps in W.items()}
    out = {"runs": runs, "sizes": sizes, "windows": {k: pack(v) for k, v in ws.items()}, "in_range": {w: in_range(ptm, runs, eps, sizes) for w, eps in W.items()}}
    for kind in ("D", "F"):
        r, ok = ratio(ws[f"{kind}_W2"]["overall"], ws[f"{kind}_W1"]["overall"])
        per = {}
        for run in runs:
            rr, rok = ratio(ws[f"{kind}_W2"]["by_run"].get(run), ws[f"{kind}_W1"]["by_run"].get(run))
            per[run] = None if rr is None or not rok else float(rr[0])
        out[f"r_{kind}"] = {"band": (band(r) if r is not None and ok else None), "defined": ok, "per_run": per}
    return out, ws


def lowered_for_windows(P_S, P_C, vs1):
    """the lowered arm as the windows read it: epochs 10-15 of a seed whose VS1 passed come from the constant run (equal weights), else from the lowered run; epochs 20 and 25-30 from the lowered run"""
    out = {}
    for s in SEEDS:
        out[RUN_S(s)] = {}
        for e in FIRST_HALF:
            if vs1.get(s) is True and e in P_C.get(RUN_L(s), {}):
                out[RUN_S(s)][e] = P_C[RUN_L(s)][e]
            elif e in P_S.get(RUN_S(s), {}):
                out[RUN_S(s)][e] = P_S[RUN_S(s)][e]
        for e in LOWERED_EPOCHS:
            if e in P_S.get(RUN_S(s), {}):
                out[RUN_S(s)][e] = P_S[RUN_S(s)][e]
    return out


def signed(Pm, run, e, sizes):
    p = Pm.get(run, {})
    if e not in p or any(s not in p[e] for s in sizes):
        return None
    return mean_arrays([p[e][s] - 1.0 for s in sizes])


def signed_w2(Pm, run, sizes):
    v = [signed(Pm, run, e, sizes) for e in W["W2"]]
    return None if any(x is None for x in v) else mean_arrays(v)


def q_block(wS, wC):
    out = {}
    for kind, name in (("F", "q_F"), ("D", "q_D")):
        r, ok = ratio(wS[f"{kind}_W2"]["overall"], wC[f"{kind}_W2"]["overall"])
        per, n_below = {}, 0
        for s in SEEDS:
            a, b = wS[f"{kind}_W2"]["by_run"].get(RUN_S(s)), wC[f"{kind}_W2"]["by_run"].get(RUN_L(s))
            rr, rok = ratio(a, b)
            below = None if a is None or b is None else bool(a[0] < b[0])
            n_below += int(below is True)
            per[str(s)] = {"lowered": None if a is None else band(a), "constant": None if b is None else band(b), "ratio": (None if rr is None or not rok else float(rr[0])),
                           "ratio_band": (band(rr) if rr is not None and rok else None), "lowered_below_constant": below}
        out[name] = {"band": (band(r) if r is not None and ok else None), "defined": ok, "lowered_overall": None if wS[f"{kind}_W2"]["overall"] is None else band(wS[f"{kind}_W2"]["overall"]),
                     "constant_overall": None if wC[f"{kind}_W2"]["overall"] is None else band(wC[f"{kind}_W2"]["overall"]), "per_seed": per, "n_seeds_lowered_below_constant": n_below}
    return out


def conditions(q, sw2_pts, d_s, n_d_below, complete):
    """design 9.2: H-S1, H-S2, H-S0 as true / false / neither ('or less' and 'or more' include the threshold)"""
    qf = q["q_F"]
    h1 = {"q_F": None if qf["band"] is None else qf["band"]["value"], "defined": qf["defined"], "n_seeds_lowered_F_below_constant": qf["n_seeds_lowered_below_constant"], "need_seeds": N_SEEDS,
          "thresholds": {"true_at_most": Q_TRUE, "false_at_least": Q_FALSE}, "complete": complete}
    if not complete:
        h1.update({"condition_true": None, "condition_false": None, "reason": "a window lacks run-checkpoints"})
    elif not qf["defined"]:
        h1.update({"condition_true": False, "condition_false": False, "undefined": True, "reason": "q_F is not defined (a window is zero)"})
    else:
        h1.update({"condition_true": bool(h1["q_F"] <= Q_TRUE and h1["n_seeds_lowered_F_below_constant"] >= N_SEEDS), "condition_false": bool(h1["q_F"] >= Q_FALSE), "undefined": False})
    n_pos = sum(1 for v in sw2_pts if v is not None and v >= S_MIN)
    n_neg = sum(1 for v in sw2_pts if v is not None and v <= -S_MIN)
    sign_ok = bool(max(n_pos, n_neg) >= N_SEEDS)
    h2 = {"D_W2_lowered": d_s, "s_W2_by_seed": {str(s): v for s, v in zip(SEEDS, sw2_pts)}, "n_seeds_s_W2_at_least_plus_0.010": n_pos, "n_seeds_s_W2_at_most_minus_0.010": n_neg, "sign_condition": sign_ok, "need_seeds": N_SEEDS,
          "requires_H_S1_condition_true": h1["condition_true"], "thresholds": {"true_at_least": D_TRUE_MIN, "false_at_most": D_FALSE_MAX, "abs_s_W2_at_least": S_MIN}, "complete": complete}
    h0 = {"D_W2_lowered": d_s, "n_seeds_lowered_D_below_constant": n_d_below, "need_seeds": N_SEEDS, "thresholds": {"true_at_most": D_FALSE_MAX, "false_at_least": D_TRUE_MIN}, "complete": complete}
    if not complete or d_s is None:
        h2.update({"condition_true": None, "condition_false": None})
        h0.update({"condition_true": None, "condition_false": None})
    else:
        h2.update({"condition_true": (None if h1["condition_true"] is None else bool(h1["condition_true"] and d_s >= D_TRUE_MIN and sign_ok)), "condition_false": bool(d_s <= D_FALSE_MAX)})
        h0.update({"condition_true": bool(d_s <= D_FALSE_MAX and n_d_below >= N_SEEDS), "condition_false": bool(d_s >= D_TRUE_MIN)})
    return {"H_S1": h1, "H_S2": h2, "H_S0": h0}


def classify(values, bands30, names):
    """the 30-epoch design 9.3 rule: the low class when every point value and every epoch-30 interval is at most 1/3, the middle class when all are strictly between 1/3 and 2/3 (intervals inside), the high class when all are at
    least 2/3 (intervals above), else indeterminate"""
    low, mid, high = names
    if not values:
        return {"class": "indeterminate", "reason": "no used run-checkpoint"}
    a = {"all_le_third": all(v <= THIRD for v in values), "all_between": all(THIRD < v < TWO_THIRDS for v in values), "all_ge_two_thirds": all(v >= TWO_THIRDS for v in values),
         "ep15_upper_le_third": all(b["hi"] <= THIRD for b in bands30), "ep15_between": all(THIRD < b["lo"] and b["hi"] < TWO_THIRDS for b in bands30), "ep15_lower_ge_two_thirds": all(b["lo"] >= TWO_THIRDS for b in bands30),
         "n_values": len(values), "n_ep15_intervals": len(bands30)}
    cls = low if a["all_le_third"] and a["ep15_upper_le_third"] else mid if a["all_between"] and a["ep15_between"] else high if a["all_ge_two_thirds"] and a["ep15_lower_ge_two_thirds"] else "indeterminate"
    return {"class": cls, "arithmetic": a}


def classes(P_S, qlaw):
    """the sizes 0.26, 0.40, 2.00, 2.48 at the epochs 29 and 30 of the lowered run (seeds 0-3): u_law = ln P / ln Q_law of the rollout (P_roll) and of the one step (P_1)"""
    labs = sorted((f"mid4S_s{s}_e{e}", s, e) for s in SEEDS for e in (29, 30) if e in P_S.get(RUN_S(s), {}))
    out = {"run_checkpoints": [l for l, _, _ in labs], "complete": len(labs) == 8, "size_classes": {}}
    for size in U_SIZES:
        out["size_classes"][size] = {}
        for meas, key, qkey in (("P_roll", "roll", "Q_law_roll"), ("P_1", "one", "Q_law_one")):
            ub = {l: band(np.log(P_S[RUN_S(s)][e][size][key]) / math.log(qlaw[size][qkey])) for l, s, e in labs}
            vals = [ub[l]["value"] for l, _, _ in labs]
            b30 = [ub[l] for l, _, e in labs if e == 30]
            c = classify(vals, b30, ("kept", "partial", "clamped"))
            out["size_classes"][size][meas] = {**c, "values": {l: ub[l]["value"] for l, _, _ in labs}, "epoch30_intervals": {l: [ub[l]["lo"], ub[l]["hi"]] for l, _, e in labs if e == 30}}
    if labs:
        rc, oc = out["size_classes"]["a248"]["P_roll"]["class"], out["size_classes"]["a248"]["P_1"]["class"]
        out["H_S3"] = {"2.48_P_roll_class": rc, "2.48_P_1_class": oc, "complete": out["complete"], "condition_true": bool(out["complete"] and rc == "partial" and oc == "kept") if out["complete"] else None,
                       "condition_false": bool(out["complete"] and (rc in ("kept", "clamped") or oc in ("partial", "clamped"))) if out["complete"] else None}
    else:
        out["H_S3"] = {"complete": False, "condition_true": None, "condition_false": None, "reason": "no run-checkpoint at the epochs 29 and 30"}
    return out


# ------------------------------------------------------------------ the whole re-computation ------------------------------------------------------------------
def vs1_of(train_dir):
    out = {}
    for s in SEEDS:
        p = os.path.join(train_dir, "check", f"lr_mid4_s{s}.json")
        out[s] = (json.load(open(p))["vs1"]["pass"] if os.path.exists(p) else None)
    return out


def recompute(parts_low, parts_con, train_dir, qlaw, vs1=None):
    P_S, pt_S, info_S = read_parts(parts_low)
    P_C, pt_C, info_C = read_parts(parts_con)
    info = {**info_S, **info_C}
    vs1 = vs1 if vs1 is not None else vs1_of(train_dir)
    runs_s, runs_c = [RUN_S(s) for s in SEEDS], [RUN_L(s) for s in SEEDS]
    pick = lambda src, f: {r: {e: {z: f(v) for z, v in d.items()} for e, d in ed.items()} for r, ed in src.items()}
    roll, one = (lambda v: v["roll"]), (lambda v: v["one"])
    PS_roll, PS_one = lowered_for_windows(pick(P_S, roll), pick(P_C, roll), vs1), lowered_for_windows(pick(P_S, one), pick(P_C, one), vs1)
    PC_roll, PC_one = pick(P_C, roll), pick(P_C, one)
    pt_low_roll = lowered_for_windows(pick(pt_S, lambda v: v[0]), pick(pt_C, lambda v: v[0]), vs1)
    pt_low_one = lowered_for_windows(pick(pt_S, lambda v: v[1]), pick(pt_C, lambda v: v[1]), vs1)
    pt_con_roll, pt_con_one = pick(pt_C, lambda v: v[0]), pick(pt_C, lambda v: v[1])
    arms = {}
    arms["lowered"], wS = arm_block(PS_roll, pt_low_roll, runs_s, MID4)
    arms["constant"], wC = arm_block(PC_roll, pt_con_roll, runs_c, MID4)
    q = q_block(wS, wC)
    one_step = {}
    one_step["lowered"], wS1 = arm_block(PS_one, pt_low_one, runs_s, MID4)
    one_step["constant"], wC1 = arm_block(PC_one, pt_con_one, runs_c, MID4)
    qq = q_block(wS1, wC1)
    one_step["q"] = {"q_F_1": qq["q_F"]["band"], "q_D_1": qq["q_D"]["band"]}
    sb = {"per_run_epoch": {}, "W2": {}}
    for s in SEEDS:
        run = RUN_S(s)
        sb["per_run_epoch"][run] = {str(e): band(signed(PS_roll, run, e, MID4)) for e in sorted(PS_roll.get(run, {})) if signed(PS_roll, run, e, MID4) is not None}
        v = signed_w2(PS_roll, run, MID4)
        sb["W2"][str(s)] = None if v is None else band(v)
    sc = {"W2": {str(s): (None if signed_w2(PC_roll, RUN_L(s), MID4) is None else band(signed_w2(PC_roll, RUN_L(s), MID4))) for s in SEEDS}}
    complete = bool(all(wS[k]["complete"] and wC[k]["complete"] for k in ("D_W2", "F_W2")))
    d_s = None if wS["D_W2"]["overall"] is None else float(wS["D_W2"]["overall"][0])
    sw2_pts = [None if sb["W2"][str(s)] is None else sb["W2"][str(s)]["value"] for s in SEEDS]
    hyp = conditions(q, sw2_pts, d_s, q["q_D"]["n_seeds_lowered_below_constant"], complete)
    cl = classes({RUN_S(s): P_S.get(RUN_S(s), {}) for s in SEEDS}, qlaw)
    cols = {}
    for src in (P_S, P_C):
        for run, ed in src.items():
            for e, d in ed.items():
                cols[f"{run}_e{e}"] = {z: {"P_roll": band(v["roll"]), "P_1": band(v["one"])} for z, v in d.items()}
    V = {"columns": cols, "arms": arms, "q": q, "signed_error": {"lowered": sb, "constant": sc}, "hypotheses": hyp,
         "H_S3_and_classes": {"size_classes": cl["size_classes"], "H_S3": cl["H_S3"], "run_checkpoints": cl["run_checkpoints"], "complete": cl["complete"]}, "one_step": one_step}
    allpt = {**pt_S, **pt_C}
    points = {"P_roll": pick(allpt, lambda v: v[0]), "P_1": pick(allpt, lambda v: v[1])}
    return norm(V), info, points


# ------------------------------------------------------------------ the comparison ------------------------------------------------------------------
SCOPE = [("columns", "*", "*", "P_roll"), ("columns", "*", "*", "P_1"), ("arms",), ("q",), ("signed_error",), ("hypotheses",), ("one_step",), ("H_S3_and_classes", "size_classes"), ("H_S3_and_classes", "H_S3"),
         ("H_S3_and_classes", "run_checkpoints"), ("H_S3_and_classes", "complete")]


def in_scope(path):
    for sc in SCOPE:
        if len(path) >= len(sc) and all(a == "*" or a == b for a, b in zip(sc, path)):
            return True
    return False


def leaves(obj, prefix=()):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from leaves(v, prefix + (str(k),))
    elif isinstance(obj, list) and any(isinstance(x, (dict, list)) for x in obj):
        for i, v in enumerate(obj):
            yield from leaves(v, prefix + (str(i),))
    else:
        yield prefix, obj


def same(a, b, tol):
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b, None
    if a is None or b is None:
        return (a is None and b is None), None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        d = abs(float(a) - float(b))
        return d <= tol, d
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return False, None
        ds = []
        for x, y in zip(a, b):
            ok, d = same(x, y, tol)
            if not ok:
                return False, d
            ds.append(d or 0.0)
        return True, (max(ds) if ds else 0.0)
    return a == b, None


def compare(V, stored, tol=TOL):
    mine = {p: v for p, v in leaves(V) if in_scope(p)}
    theirs = {p: v for p, v in leaves(stored) if in_scope(p)}
    matched, over, worst = 0, [], (0.0, None)
    by_group = {}
    for p, v in mine.items():
        g = p[0] if p[0] != "columns" else f"columns.{p[3]}"
        by_group.setdefault(g, {"recomputed": 0, "matched": 0})["recomputed"] += 1
        if p not in theirs:
            continue
        ok, d = same(v, theirs[p], tol)
        if ok:
            matched += 1
            by_group[g]["matched"] += 1
        else:
            over.append({"path": ".".join(p), "recomputed": v, "stored": theirs[p]})
        if d is not None and d > worst[0]:
            worst = (d, ".".join(p))
    missing_in_json = [".".join(p) for p in mine if p not in theirs]
    missing_in_recompute = [".".join(p) for p in theirs if p not in mine]
    return {"counts": {"recomputed": len(mine), "stored_in_scope": len(theirs), "matched": matched, "over_tolerance": len(over), "missing_in_json": len(missing_in_json), "missing_in_recompute": len(missing_in_recompute)},
            "largest_abs_diff": {"value": worst[0], "path": worst[1]}, "mismatches": over[:25], "missing_in_json": missing_in_json[:25], "missing_in_recompute": missing_in_recompute[:25], "by_group": by_group, "tolerance": tol}


def config_checks(stored):
    cfg = stored["config"]
    items = [("windows", cfg["windows"], {"W1": W["W1"], "W2": W["W2"]}), ("first half epochs", cfg["first_half_epochs"], FIRST_HALF), ("lowered epochs", cfg["lowered_epochs"], LOWERED_EPOCHS), ("bounds", cfg["bounds"], list(BOUNDS)),
             ("trained sizes", cfg["trained_sizes"], MID4), ("u sizes", cfg["u_sizes"], U_SIZES), ("seeds", cfg["seeds"], SEEDS), ("q thresholds", cfg["q_thresholds"], {"true_at_most": Q_TRUE, "false_at_least": Q_FALSE}),
             ("D thresholds", cfg["d_thresholds"], {"true_at_least": D_TRUE_MIN, "false_at_most": D_FALSE_MAX}), ("signed error minimum", cfg["signed_error_min"], S_MIN), ("seeds needed", cfg["seeds_needed"], N_SEEDS),
             ("lr schedule", cfg["lr_schedule"], {"drop_epoch": 16, "factor": 0.1}), ("bootstrap draws of the ratios", cfg["b_ratio"], B_RATIO), ("bootstrap seed", cfg["boot_seed"], BOOT_SEED),
             ("class thresholds", [cfg["thresholds_classes"]["third"], cfg["thresholds_classes"]["two_thirds"]], [THIRD, TWO_THIRDS])]
    out = []
    for name, got, want in items:
        ok, _ = same(norm(got), norm(want), 1e-12) if not isinstance(got, dict) else (all(same(norm(got[k]), norm(want[k]), 1e-12)[0] for k in want) and set(got) == set(want), None)
        out.append({"item": name, "lr_json": got, "independent": want, "pass": bool(ok)})
    return out


def constant_vs_longer(points, qlaw, longer):
    """the constant arm: my P_roll, P_1 (point values, plain loops) and u_law (from P and the law constants) against the stored columns of values/longer.json"""
    worst, n = 0.0, 0
    for lab, by_size in longer["columns"].items():
        m = LABEL_RE.match(lab)
        if not m or m.group(1) != "mid4L":
            continue
        run, e = f"mid4L_s{m.group(2)}", int(m.group(3))
        for size, cc in by_size.items():
            if e not in points["P_roll"].get(run, {}):
                continue
            for key, meas in (("P_roll", "P_roll"), ("P_1", "P_1")):
                worst, n = max(worst, abs(points[meas][run][e][size] - cc[key]["value"])), n + 1
            if size in qlaw:
                for key, meas, qk in (("u_law_roll", "P_roll", "Q_law_roll"), ("u_law_one", "P_1", "Q_law_one")):
                    u = math.log(points[meas][run][e][size]) / math.log(qlaw[size][qk])
                    worst, n = max(worst, abs(u - cc[key]["value"])), n + 1
    return {"n_values": n, "largest_abs_diff": worst, "pass": bool(n > 1000 and worst <= TOL)}


# ------------------------------------------------------------------ independence ------------------------------------------------------------------
ALLOWED_IMPORTS = {"argparse", "ast", "glob", "hashlib", "json", "math", "os", "re", "subprocess", "sys", "tempfile", "time", "traceback", "numpy"}
FORBIDDEN_MODULES = ("analyze_lr", "analyze_longer", "analyze_longer_g", "ms_lib", "analyze_b", "analyze_ms", "ms_design")


def imported_names(source):
    names = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            names.add((node.module or "").split(".")[0])
    return names


def independence_checks(source=None):
    src = source if source is not None else open(os.path.abspath(__file__)).read()
    names = imported_names(src)
    return {"imports": sorted(names), "forbidden_found": sorted(n for n in names if n in FORBIDDEN_MODULES), "not_allowed": sorted(n for n in names if n not in ALLOWED_IMPORTS), "pass": bool(not any(n in FORBIDDEN_MODULES for n in names) and names <= ALLOWED_IMPORTS)}


# ------------------------------------------------------------------ run ------------------------------------------------------------------
def run_compare(lr_json, parts_low, parts_con, train_dir, tol=TOL, vs1=None):
    if not os.path.exists(lr_json):
        raise InputError(f"values json not found: {lr_json}")
    stored = json.load(open(lr_json))
    b = json.load(open(B_JSON))
    qlaw = b["reference"]["size_table_9_2"]
    longer = json.load(open(LONGER_JSON))
    V, info, points = recompute(parts_low, parts_con, train_dir, qlaw, vs1=vs1)
    rep = compare(V, stored, tol)
    rep["config_checks"] = config_checks(stored)
    rep["constant_arm_against_longer_json"] = constant_vs_longer(points, qlaw, longer)
    rep["independence"] = independence_checks()
    h = V["hypotheses"]
    rep["headline"] = {"q_F": V["q"]["q_F"]["band"], "q_D": V["q"]["q_D"]["band"], "D_W2_lowered": V["arms"]["lowered"]["windows"]["D_W2"]["overall"], "D_W2_constant": V["arms"]["constant"]["windows"]["D_W2"]["overall"],
                       "F_W2_lowered": V["arms"]["lowered"]["windows"]["F_W2"]["overall"], "F_W2_constant": V["arms"]["constant"]["windows"]["F_W2"]["overall"], "s_W2_by_seed": {s: (v or {}).get("value") for s, v in V["signed_error"]["lowered"]["W2"].items()},
                       "classes_248": {m: V["H_S3_and_classes"]["size_classes"]["a248"][m]["class"] for m in ("P_roll", "P_1")},
                       "conditions": {k: [h[k]["condition_true"], h[k]["condition_false"]] for k in ("H_S1", "H_S2", "H_S0")} | {"H_S3": [V["H_S3_and_classes"]["H_S3"].get("condition_true"), V["H_S3_and_classes"]["H_S3"].get("condition_false")]}}
    c = rep["counts"]
    rep["pass"] = bool(c["over_tolerance"] == 0 and c["missing_in_json"] == 0 and c["missing_in_recompute"] == 0 and c["recomputed"] > 0 and all(x["pass"] for x in rep["config_checks"]) and rep["independence"]["pass"]
                       and rep["constant_arm_against_longer_json"]["pass"])
    return rep, V


# ------------------------------------------------------------------ self test ------------------------------------------------------------------
def make_standin(dst, mode, src_dir=f"{ROOT}/runs/lab/cloth_mid4_longer/leval/eval", epochs=LOWERED_EPOCHS, delta=None):
    """parts of the lowered arm made from the constant parts (own code): mode same (equal to the constant arm), half (px(e) = px(25) + 0.5 (px(e) - px(25))), shift (px = (1 + delta[seed]) x real)"""
    os.makedirs(dst, exist_ok=True)
    out = []
    for s in SEEDS:
        z = np.load(f"{src_dir}/part_mid4_s{s}.npz")
        meta = json.loads(str(z["meta"]))
        new = {}
        for k in z.files:
            if k == "meta":
                continue
            head, _, label = k.rpartition("/")
            if label in meta["models"]:
                e = int(label.rsplit("_e", 1)[1])
                if e not in epochs:
                    continue
                size, kind = head.split("/")
                a = z[k]
                if kind == "px" and mode == "half":
                    a = z[f"{head}/mid4L_s{s}_e25"] + 0.5 * (a - z[f"{head}/mid4L_s{s}_e25"])
                if kind == "px" and mode == "shift":
                    a = z[f"{size}/px/real"] * (1 + delta[s])
                new[f"{head}/mid4S_s{s}_e{e}"] = a
            else:
                new[k] = z[k]
        meta2 = dict(meta, models={f"mid4S_s{s}_e{e}": [f"train_cloth_sim_h1f5_mid4S_s{s}", e] for e in epochs}, checkpoints={f"mid4S_s{s}_e{e}": {"path": "stand-in", "bytes": 0, "sha256": "0" * 64} for e in epochs})
        new["meta"] = np.array(json.dumps(meta2))
        path = os.path.join(dst, f"part_mid4S_s{s}.npz")
        np.savez(path, **new)
        out.append(path)
    return out


def selftest():
    tmp_root = os.environ.get("TMPDIR") or os.path.join(ROOT, "runs/lab/cloth_mid4_lr/tmp")
    os.makedirs(tmp_root, exist_ok=True)
    constant = sorted(glob.glob(f"{ROOT}/runs/lab/cloth_mid4_longer/leval/eval/part_mid4_s[0-3].npz"))
    assert len(constant) == 4, "the four constant parts of the 30-epoch test are needed"
    n_ok, n_all = 0, 0

    def check(name, cond):
        nonlocal n_ok, n_all
        n_all += 1
        n_ok += int(bool(cond))
        print(f"{'ok  ' if cond else 'FAIL'} {name}")
    me = open(os.path.abspath(__file__)).read()
    check("independence: this file imports only the allowed modules and none of analyze_lr, analyze_longer(_g), ms_lib, analyze_b, analyze_ms, ms_design", independence_checks()["pass"])
    check("independence: a copy with `import ms_lib` is refused", not independence_checks(me + "\nimport ms_lib\n")["pass"])
    check("independence: a copy with `from analyze_lr import tables` is refused", not independence_checks(me + "\nfrom analyze_lr import tables\n")["pass"])
    check("independence: a copy with an import that is not on the list (`import scipy`) is refused", not independence_checks(me + "\nimport scipy\n")["pass"])
    with tempfile.TemporaryDirectory(dir=tmp_root) as tmp:
        script_dir = os.path.dirname(os.path.abspath(__file__))

        def case(name, mode, delta=None):
            d = os.path.join(tmp, name)
            parts = make_standin(os.path.join(d, "parts"), mode, delta=delta)
            os.makedirs(os.path.join(d, "train", "check"))
            for s in SEEDS:
                json.dump({"vs1": {"pass": True, "per_epoch": {}}, "vs2": {"pass": True, "steps_total_last_epoch": 123750, "n_epochs_ok": 30, "per_epoch": {}}}, open(os.path.join(d, "train", "check", f"lr_mid4_s{s}.json"), "w"))
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="")
            r = subprocess.run([sys.executable, "-I", "-B", os.path.join(script_dir, "analyze_lr.py"), "--parts_dir", os.path.join(d, "parts"), "--train_dir", os.path.join(d, "train"), "--out_dir", os.path.join(d, "out"), "--no_figures"],
                               capture_output=True, text=True, env=env)
            if r.returncode != 0:
                print(r.stdout[-400:], r.stderr[-800:])
                raise SystemExit(f"analyze_lr.py failed for the stand-in {name}")
            lr = os.path.join(d, "out", "values", "lr.json")
            rep, V = run_compare(lr, parts, constant, os.path.join(d, "train"))
            return rep, V, lr
        rep, V, lr_same = case("same", "same")
        c = rep["counts"]
        check(f"same: {c['recomputed']} numbers, booleans and strings recomputed, all {c['matched']} equal those of lr.json (largest difference {rep['largest_abs_diff']['value']:.1e}), none missing on either side", c["over_tolerance"] == 0 and c["missing_in_json"] == 0 and c["missing_in_recompute"] == 0 and c["recomputed"] > 5000 and c["matched"] == c["recomputed"])
        check("same: the config of lr.json equals the constants of this script, the constant arm equals values/longer.json, independence", all(x["pass"] for x in rep["config_checks"]) and rep["constant_arm_against_longer_json"]["pass"] and rep["independence"]["pass"] and rep["pass"])
        check("same: q_F = q_D = 1 (independently)", all(abs(rep["headline"][k][f] - 1) < 1e-12 for k in ("q_F", "q_D") for f in ("value", "lo", "hi")))
        # mutations of lr.json: each must be found
        stored = json.load(open(lr_same))

        def mutated(fn):
            s = json.loads(json.dumps(stored))
            fn(s)
            return compare(V, s)["counts"]
        muts = {
            "q_F value + 1e-6": lambda s: s["q"]["q_F"]["band"].__setitem__("value", s["q"]["q_F"]["band"]["value"] + 1e-6),
            "q_D interval hi + 1e-6": lambda s: s["q"]["q_D"]["band"].__setitem__("hi", s["q"]["q_D"]["band"]["hi"] + 1e-6),
            "a lowered P_roll lo + 1e-6": lambda s: s["columns"]["mid4S_s2_e27"]["a125"]["P_roll"].__setitem__("lo", s["columns"]["mid4S_s2_e27"]["a125"]["P_roll"]["lo"] + 1e-6),
            "a per-seed direction flipped": lambda s: s["q"]["q_F"]["per_seed"]["1"].__setitem__("lowered_below_constant", not s["q"]["q_F"]["per_seed"]["1"]["lowered_below_constant"]),
            "an in-range count + 1": lambda s: s["arms"]["lowered"]["in_range"]["W2"].__setitem__("count", s["arms"]["lowered"]["in_range"]["W2"]["count"] + 1),
            "a class string": lambda s: s["H_S3_and_classes"]["size_classes"]["a248"]["P_roll"].__setitem__("class", "kept"),
            "a hypothesis condition flipped": lambda s: s["hypotheses"]["H_S1"].__setitem__("condition_true", not s["hypotheses"]["H_S1"]["condition_true"]),
            "s_W2 of a seed + 1e-6": lambda s: s["signed_error"]["lowered"]["W2"]["3"].__setitem__("value", s["signed_error"]["lowered"]["W2"]["3"]["value"] + 1e-6),
            "a window's n_values": lambda s: s["arms"]["constant"]["windows"]["D_W2"].__setitem__("n_values", 19),
            "a key deleted": lambda s: s["q"]["q_D"].pop("per_seed"),
            "a key added in scope": lambda s: s["q"].__setitem__("extra", {"a": 1.0}),
            "one-step q_D_1 + 1e-6": lambda s: s["one_step"]["q"]["q_D_1"].__setitem__("value", s["one_step"]["q"]["q_D_1"]["value"] + 1e-6)}
        found = {k: (lambda c_: c_["over_tolerance"] + c_["missing_in_json"] + c_["missing_in_recompute"] > 0)(mutated(fn)) for k, fn in muts.items()}
        for k, v in found.items():
            check(f"mutation of lr.json found: {k}", v)
        check("a change of 1e-10 is inside the tolerance (not a mismatch)", mutated(lambda s: s["q"]["q_F"]["band"].__setitem__("value", s["q"]["q_F"]["band"]["value"] + 1e-10))["over_tolerance"] == 0)
        cfg_bad = json.loads(json.dumps(stored))
        cfg_bad["config"]["q_thresholds"]["true_at_most"] = 0.55
        check("a changed threshold in the config of lr.json is found", not all(x["pass"] for x in config_checks(cfg_bad)))
        # the hand inputs, derived by this script
        rep_h, V_h, lr_h = case("half", "half")
        check("half: independent q_F = 0.5 (value, lo, hi), every seed's ratio 0.5 and lower, and lr.json agrees", all(abs(V_h["q"]["q_F"]["band"][f] - 0.5) < 1e-12 for f in ("value", "lo", "hi")) and all(abs(V_h["q"]["q_F"]["per_seed"][str(s)]["ratio"] - 0.5) < 1e-12 and V_h["q"]["q_F"]["per_seed"][str(s)]["lowered_below_constant"] is True for s in SEEDS) and rep_h["pass"])
        rep_s, V_s, lr_s = case("shift", "shift", delta={0: 0.03, 1: 0.03, 2: 0.03, 3: -0.02})
        sw = [V_s["signed_error"]["lowered"]["W2"][str(s)]["value"] for s in SEEDS]
        check("shift: independent s_W2 = +0.03, +0.03, +0.03, -0.02, D_W2 = 0.0275, sign condition true, H-S1 and H-S2 true, and lr.json agrees", all(abs(a - b) < 1e-9 for a, b in zip(sw, [0.03, 0.03, 0.03, -0.02])) and abs(V_s["hypotheses"]["H_S2"]["D_W2_lowered"] - 0.0275) < 1e-9
              and V_s["hypotheses"]["H_S2"]["sign_condition"] is True and V_s["hypotheses"]["H_S1"]["condition_true"] is True and V_s["hypotheses"]["H_S2"]["condition_true"] is True and rep_s["pass"])
    print(f"selftest: {n_ok} of {n_all} checks pass")
    return 0 if n_ok == n_all else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--lr_json", default=LR_JSON)
    ap.add_argument("--parts_dir", default=f"{ROOT}/runs/lab/cloth_mid4_lr/leval/eval")
    ap.add_argument("--constant_parts_dir", default=f"{ROOT}/runs/lab/cloth_mid4_longer/leval/eval")
    ap.add_argument("--train_dir", default=f"{ROOT}/runs/lab/cloth_mid4_lr/train")
    ap.add_argument("--out", default=OUT_JSON)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    low = sorted(glob.glob(os.path.join(a.parts_dir, "part_mid4S_s[0-3].npz")))
    con = sorted(glob.glob(os.path.join(a.constant_parts_dir, "part_mid4_s[0-3].npz")))
    if not low or len(con) != 4:
        raise InputError(f"parts: {len(low)} lowered in {a.parts_dir}, {len(con)} constant in {a.constant_parts_dir}")
    t0 = time.time()
    rep, V = run_compare(a.lr_json, low, con, a.train_dir)
    rep.update({"made_utc": now_utc(), "script": os.path.abspath(__file__), "script_sha256": sha256_file(os.path.abspath(__file__)), "lr_json": {"path": a.lr_json, "sha256": sha256_file(a.lr_json)},
                "inputs": {"lowered_parts": [{"path": p, "sha256": sha256_file(p)} for p in low], "constant_parts": [{"path": p, "sha256": sha256_file(p)} for p in con]}, "elapsed_s": round(time.time() - t0, 1)})
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(norm(rep), open(a.out + ".tmp", "w"), indent=1)
    os.replace(a.out + ".tmp", a.out)
    c = rep["counts"]
    print(f"recompute_lr_independent: {c['recomputed']} numbers recomputed, {c['matched']} equal those of lr.json, {c['over_tolerance']} over {TOL:g}, {c['missing_in_json']} only here, {c['missing_in_recompute']} only in lr.json; largest difference "
          f"{rep['largest_abs_diff']['value']:.2e}; constant arm against longer.json {rep['constant_arm_against_longer_json']['largest_abs_diff']:.2e}; independence {rep['independence']['pass']}; pass {rep['pass']}; written {a.out}")
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except InputError as e:
        print(f"input error: {e}", file=sys.stderr)
        sys.exit(2)
    except Exception:
        traceback.print_exc()
        sys.exit(2)
