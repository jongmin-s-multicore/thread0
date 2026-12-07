"""n3_stats.py: the measure kernel of the second round's analysis (design results/lab/design/20261124_size_law_next/design.md 7, 9, 11 request N4; Coder 2026-11-24). numpy and the standard library.
The measures are the first round's (results/lab/size_law/ANALYSIS_SPEC.md v2.7, sections 2 and 3: P, g, u, d, E1, the bootstrap), written again here because analyze_law.py is closed on the arms of the first round (it reads only all9, mid4L, ind, ends2 parts).
analyze_n3.py and a0_all9.py import this file; the independent recompute (recompute_n3_independent.py) does not. The first round's values are the test of this file: for the all9 parts of the first round the point values of g_roll and u_roll
must equal law.json (a0_all9.py compares them, 1e-12).

Definitions (part arrays: <size>/px/real, <size>/px/recon, <size>/px/<label> (rollout), <size>/ahead1/<label>, <size>/z1/<label>, <size>/z1/copy, shape (n, 13), model steps 0..12; all read as float64):
  Bootstrap   W (2001, n): row 0 ones, rows 1..2000 the multinomial counts of default_rng([0, SIZE_ORDER.index(size), 2000]). One W per size, n the number of episodes; every label, condition and arm of a size uses it.
              SIZE_ORDER is the first round's list of 17 sizes; the three new large sizes a265, a280, a320 are appended at the indices 17, 18, 19 (CHOICE: the design does not number them; the old indices do not move).
  band(v)     value = v[0]; lo, hi = the 2.5 and 97.5 percentiles of the finite draws v[1:] (linear); nan_draws.
  Sw(x, ks)   sum over the steps ks of W @ x[:, k] (a vector of 2001); NaN in every draw when a used column has a NaN.
  P_roll      Sw(roll, 1..12) / Sw(real, 1..12);  PE_roll = Sw(recon, 1..12) / Sw(real, 1..12);  g_roll = sgn ln(P_roll / PE_roll)   (sgn +1 on the small side, -1 on the large side; an in-range size has the sign of its nearer end)
  P_1         Sw(one, 2..12) / Sw(real, 2..12), PE_1 likewise, g_one = sgn ln(P_1 / PE_1);  E1 = (W @ e1ep) / W.sum(1), e1ep_i = nanmean(z1[i, 1:13]) / nanmean(copy[i, 1:13])
  start 4     P_roll4 = Sw(roll, 5..12) / Sw(real, 5..12), PE_roll4 with recon, g_roll4 = sgn ln(P_roll4 / PE_roll4)
  d           |ln(R(size) / R(edge))|, R = (1/n) sum over episodes and the steps 1..12 of px/real (a point value; start 4: the steps 5..12); u = g / d (NaN where d is 0 or not finite)
  g_rel       g(size) - g(end size), the draws of the two sets (each its own W) b by b; u_rel = g_rel / d
  seed value  the mean of the draws of the epochs 26..30 (the same episode draws for every epoch); arm value: the mean of the seeds' draws
"""
import json

import numpy as np

BOOT_SEED, DRAWS = 0, 2000
SIZE_ORDER = ["a010", "a012", "a015", "a020", "a026", "a040", "a060", "a080", "ind", "a125", "a160", "a200", "a248", "a300", "a350", "a420", "a500", "a265", "a280", "a320"]
ROLL = list(range(1, 13))
ONE = list(range(2, 13))
S4 = list(range(5, 13))
_W = {}


def area(size):
    return 1.0 if size == "ind" else int(size[1:]) / 100.0


def weights(n, size):
    """(2001, n): row 0 ones, rows 1.. multinomial counts of a resample with replacement"""
    key = (int(n), size)
    if key not in _W:
        rng = np.random.default_rng([BOOT_SEED, SIZE_ORDER.index(size), DRAWS])
        W = np.ones((DRAWS + 1, int(n)))
        W[1:] = rng.multinomial(int(n), np.full(int(n), 1.0 / int(n)), size=DRAWS)
        _W[key] = W
    return _W[key]


def fl(x):
    if x is None:
        return None
    x = float(x)
    return None if not np.isfinite(x) else (0.0 if x == 0 else x)


def band(v):
    v = np.asarray(v, np.float64)
    d = v[1:][np.isfinite(v[1:])]
    lo, hi = np.percentile(d, [2.5, 97.5]) if len(d) else (np.nan, np.nan)
    return {"value": fl(v[0]), "lo": fl(lo), "hi": fl(hi), "nan_draws": int(len(v) - 1 - len(d))}


def const_band(c):
    return {"value": float(c), "lo": float(c), "hi": float(c), "nan_draws": 0}


def nan_draws():
    return np.full(DRAWS + 1, np.nan)


def ln(x):
    x = np.asarray(x, np.float64)
    with np.errstate(all="ignore"):
        return np.where(np.isfinite(x) & (x > 0), np.log(np.where(x > 0, x, 1.0)), np.nan)


def div(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    with np.errstate(all="ignore"):
        return np.where(np.isfinite(a) & np.isfinite(b) & (b != 0), a / np.where(b != 0, b, 1.0), np.nan)


def sw(W, x, ks):
    x = np.asarray(x, np.float64)[:, ks]
    if not np.isfinite(x).all():
        return nan_draws()
    return (W @ x).sum(1)


def load_part(path):
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    return {k: (z[k].astype(np.float64) if z[k].dtype.kind == "f" else z[k]) for k in z.files if k != "meta"}, meta


def R_of(part, size, steps=ROLL):
    """the Real cloth pixels summed over the steps and averaged over the episodes (a point value)"""
    return float(np.asarray(part["%s/px/real" % size])[:, steps].sum(1).mean())


def distance(R_s, R_edge):
    with np.errstate(all="ignore"):
        return float(abs(np.log(R_s / R_edge))) if np.isfinite(R_s) and np.isfinite(R_edge) and R_s > 0 and R_edge > 0 else float("nan")


def label_draws(part, size, label, sgn, start=0):
    """the draws of one label on one size (start 0: P_roll, PE_roll, g_roll, P_1, PE_1, g_one, E1; start 4: P_roll, PE_roll, g_roll over the steps 5..12)"""
    real, recon = part["%s/px/real" % size], part["%s/px/recon" % size]
    roll = part["%s/px/%s" % (size, label)]
    n = real.shape[0]
    W = weights(n, size)
    steps = ROLL if start == 0 else S4
    P = div(sw(W, roll, steps), sw(W, real, steps))
    PE = div(sw(W, recon, steps), sw(W, real, steps))
    out = {"P_roll": P, "PE_roll": PE, "g_roll": sgn * ln(div(P, PE)), "n": n}
    if start == 0:
        one = part["%s/ahead1/%s" % (size, label)]
        P1, PE1 = div(sw(W, one, ONE), sw(W, real, ONE)), div(sw(W, recon, ONE), sw(W, real, ONE))
        out.update(P_1=P1, PE_1=PE1, g_one=sgn * ln(div(P1, PE1)))
        z1, cp = part["%s/z1/%s" % (size, label)][:, 1:13], part["%s/z1/copy" % size][:, 1:13]
        with np.errstate(all="ignore"):
            e1 = np.nanmean(z1, 1) / np.nanmean(cp, 1)
        out["E1"] = (W @ e1) / W.sum(1) if np.isfinite(e1).all() else nan_draws()
    return out


def mean_draws(vs):
    """the draw-by-draw mean of draw vectors (NaN spreads)"""
    return np.mean(np.stack(vs), 0)
