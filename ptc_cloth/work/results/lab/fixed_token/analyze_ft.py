"""FT6: the values of the fixed context token design (design 9, 10, 11, 12; Engineer's criteria FT6; Coder 2026-11-27). CPU, numpy.

Numbers and marks only (true / false / undetermined / not_judged, kept / partial / clamped / undetermined, stop / go); the verdict sentences and stage0.md are
the Designer's. Inputs are only read; an existing output is never overwritten.

cloth (parts part_<arm>_s<seed>_<cond>.npz of eval_cloth.py, labels <arm>_s<seed>_e<epoch>; --cloth_dirs d1,d2: the first file of a name wins)
  conds  nine (the nine <size>_test sets, --swap a060,a160, --train_tokens), ln1 (cloth_sim_ladder a020, a015, a010 _test_n1, --oor a010=a026), bn1 (a026, ind, a248
         _test_n1), pr350 (cloth_sim_pairs sets/p350: a350, a248), pr420 (cloth_sim_pairs_42 sets/p420: a420, a248)
  measures (the size test's, imported unchanged): results/lab/size_law/n3_stats.py label_draws (P_roll, PE_roll, g_roll, P_1, g_one, E1; the bootstrap W =
         weights(n, size): the same draws for every arm), n4_core.py classify_u (kept, clamped, partial, undetermined), large_42/analyze_large42.py pair_label (g_rel of a pair
         with one draw for both sets, sgn -1). Small side: u_edge = g_roll(size) / d, d = |ln(R(size) / R(a026))| (R: Real pixels, steps 1-12, episode mean), u_rel = (g(size) - g(a026 of
         bn1, same label)) / d. Large side: u_rel = g_rel / d, d = |ln(R(size) / R(a248))| of the pair. Seed value: the draw mean over the epochs; arm value: over the seeds.
  swap (9.1, point values per run-checkpoint): S_x = sum over episodes and steps 1..12 of px_x; rho(A->B) = ln(S_swap / S_own) / ln(R_B / R_A) with R the Real sums of the
         same steps; rho = the mean of A->B and B->A; nu = the mean over the two sets of |ln(S_same / S_own)| / |ln(R_B / R_A)|; rho_1 the same with ahead1 and the steps
         2..12; rho(k) per step (narrative). Out of range: ln(S_oor / S_own) / ln(R_a026 / R_a010) on the a010 set (narrative).
  rules (11.2, 11.3, 11.5): see stage_c(), hyp_cloth(), d_rule() below; thresholds compared with <, <=, >=, > exactly.
PhyWorld (eval_<tag>.npz of eval_phyworld.py in <phy_root>/<arm>_s<seed>/eval_step<N>/ or given by --phy name=path)
  measurement: results/phyworld/make_report.py analyse() (calibration from the real frames, velocity and radius per frame); the swap kinds are measured with the same
         expressions (measure_kind, checked against analyse in the tests). one step: per video the mean over the frames 3..12 of the one-step value; rollout k: frame k + 2.
  u = (m_recon - m_pred) / (m_recon - edge), m = the group mean over the videos (NaN-aware), recon = Enc->Dec of the same frames; edges fast 3.970, slow 1.015,
         large 1.393, small 0.710; groups: velocity on radius-ID videos, radius on velocity-ID videos. Bootstrap per group: W (2001, n) row 0 ones, multinomial counts
         of default_rng([0, group index, 2000]); m = (W @ x0) / (W @ finite), the same draws for every arm and kind. Seed value: the draw mean over the three steps.
  rho_v = mean over ID-cell videos of (v_swap - v_own) / (v_partner - v_own) (true velocities), rho_r = mean of (ln r_swap - ln r_own) / (ln r_partner - ln r_own);
         one step and rollout k = 10. V-in: ID-cell one-step velocity slope >= 0.9 and MAE <= 0.15 in all six run-checkpoints of P1 (P2). V-floor: P0 slope < 0.5 (all six).
Outputs (--out_dir): ft_values.json, ft_tables.md, ft_run.json.
usage: python analyze_ft.py --cloth_dirs D[,D2] --phy_root R --out_dir O [--ref_parts all9lr=<dir>,<dir>]   (--ref_parts: the all9-lr reference rows and test (a))
"""
import argparse
import glob
import hashlib
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("FT_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
SIZE_LAW = os.path.join(ROOT, "results", "lab", "size_law")
sys.path.insert(0, SIZE_LAW)
sys.path.insert(0, os.path.join(SIZE_LAW, "large_42"))
sys.path.insert(0, os.path.join(ROOT, "results", "phyworld"))
import n3_stats as S  # noqa: E402
import n4_core as K  # noqa: E402
import analyze_large42 as L42  # noqa: E402
import make_report as MR  # noqa: E402

THIRD, TWO_THIRDS = K.THIRD, K.TWO_THIRDS
CLOTH_ARMS, PHY_ARMS = ("C0", "C1", "C2", "C3"), ("P0", "P1", "P2", "P3")
SMALL, END_SMALL, LARGE, PARTNER = ("a020", "a015", "a010"), "a026", ("a350", "a420"), "a248"
NINE = ("a026", "a040", "a060", "a080", "ind", "a125", "a160", "a200", "a248")
SWAP = ("a060", "a160")
PART_RE = re.compile(r"^part_([A-Za-z0-9]+)_s(\d+)_([A-Za-z0-9_]+)\.npz$")
EDGE = {"fast": 3.970, "slow": 1.015, "large": 1.393, "small": 0.710}
PHY_GROUPS = ("fast", "slow", "large", "small")
PHY_STEPS = (32000, 36000, 40000)
ONE_FRAMES = list(range(3, 13))
fl = S.fl


def bnd(v):
    return S.band(v)


def epoch_of(label):
    return int(re.search(r"_e(\d+)$", label).group(1))


# =============================================================================================== pure rules (tested with hand inputs)
def classify(values, bands):
    """n4_core.classify_u: the class of u from the run-checkpoint values and the two seeds' (lo, hi)"""
    return K.classify_u([fl(v) for v in values], [tuple(b) for b in bands])


def rho_rules(rho_c2, nu_seed_c2):
    """Stage 0-C (11.2, 11.5 correction 3): the noise rule first, then the stop. rho_c2: the ten run-checkpoint values of C2; nu_seed_c2: {seed: nu seed value}"""
    noise = any(fl(v) is not None and v > 0.1 for v in nu_seed_c2.values())
    note = any(fl(v) is not None and v > 0.05 for v in nu_seed_c2.values())
    fin = len(rho_c2) > 0 and all(fl(v) is not None for v in rho_c2)
    all_below = fin and all(v < 0.1 for v in rho_c2)
    all_above = fin and all(v >= 0.3 for v in rho_c2)
    stop = (not noise) and all_below
    return {"noise_rule_applies": noise, "nu_above_0.05_note": note, "rho_all_below_0.1": all_below, "rho_all_at_least_0.3": all_above,
            "stop_cloth": stop, "condition_b_for_stage1": all_above, "order": "noise rule first, then the stop"}


def hyp_use(rho_c1, rho_c2, usable_c1, usable_c2):
    """H-use and H-redundant (11.3). usable_x: False when that arm's nu seed value is above 0.1 in a seed (its rho is undetermined)"""
    f = lambda xs: len(xs) > 0 and all(fl(v) is not None for v in xs)
    c2_above = usable_c2 and f(rho_c2) and all(v >= 0.3 for v in rho_c2)
    c2_below = usable_c2 and f(rho_c2) and all(v < 0.1 for v in rho_c2)
    c1_below = usable_c1 and f(rho_c1) and all(v < 0.1 for v in rho_c1)
    use = K.mark(c2_above, c2_below)
    red = K.mark(c1_below and c2_below, c2_above)
    return {"H-use": use, "H-redundant": red}


def d_rule(d_by_seed, n_noise, bands_by_seed=None, need_interval=False):
    """one signed arm difference D (11.3, 11.5): true when D >= max(0.15, 2N) in both seeds (and, with need_interval, both paired intervals exclude 0 from below);
    false when D < 0.05 in both seeds (negatives included); else undetermined. opposite: false and D <= -max(0.15, 2N) in both seeds"""
    thr = max(0.15, 2.0 * n_noise) if fl(n_noise) is not None else None
    ds = [d_by_seed[s] for s in sorted(d_by_seed)]
    fin = len(ds) == 2 and all(fl(v) is not None for v in ds) and thr is not None
    t = fin and all(v >= thr for v in ds)
    if t and need_interval:
        t = bands_by_seed is not None and all(fl(bands_by_seed[s][0]) is not None and bands_by_seed[s][0] > 0 for s in sorted(d_by_seed))
    f = fin and all(v < 0.05 for v in ds)
    opp = f and all(v <= -thr for v in ds)
    return {"mark": K.mark(t, f), "threshold": thr, "N": fl(n_noise), "D": {str(s): fl(v) for s, v in sorted(d_by_seed.items())}, "opposite_direction": bool(opp)}


def noise_n(sv_a, sv_b):
    """N (10): the larger of |seed 1 - seed 2| of the seed values of the two arms compared"""
    out = []
    for sv in (sv_a, sv_b):
        v = [sv[s] for s in sorted(sv)]
        if len(v) != 2 or any(fl(x) is None for x in v):
            return None
        out.append(abs(v[0] - v[1]))
    return max(out)


def hyp_carry(cls):
    return {"kept": "true", "partial": "false", "clamped": "false"}.get(cls, "undetermined")


def hyp_clamp(cls, slopes):
    t = cls == "clamped" and len(slopes) > 0 and all(fl(s) is not None and s < 0.3 for s in slopes)
    return K.mark(t, cls == "kept")


def hyp_fix(dus):
    fin = len(dus) > 0 and all(fl(v) is not None for v in dus)
    t = fin and all(abs(v) <= 0.10 for v in dus)
    f = fin and all(abs(v) >= 0.20 for v in dus)
    direction = None
    if f:
        direction = "grows in rollout" if all(v >= 0.20 for v in dus) else ("shrinks in rollout" if all(v <= -0.20 for v in dus) else "direction differs between run-checkpoints")
    return {"mark": K.mark(t, f), "direction": direction}


def stage_p(rho_v_one_p1):
    """Stage 0-P: all six one-step rho_v of P1 below 0.3 -> stop PhyWorld and tell Lab"""
    fin = len(rho_v_one_p1) > 0 and all(fl(v) is not None for v in rho_v_one_p1)
    return {"stop_phyworld": bool(fin and all(v < 0.3 for v in rho_v_one_p1)), "rho_v_one_step": [fl(v) for v in rho_v_one_p1]}


def condition_a(sides):
    """11.2 (a): on a side (fast or slow) the H-carry class is kept, partial or undetermined and that side's delta-u seed values are above 0.10 in both seeds.
    sides: {side: {"class": c, "du_seed": {seed: value}}}"""
    out = {}
    for side, v in sides.items():
        du = [v["du_seed"][s] for s in sorted(v["du_seed"])]
        out[side] = bool(v["class"] in ("kept", "partial", "undetermined") and len(du) == 2 and all(fl(x) is not None and x > 0.10 for x in du))
    return {"by_side": out, "met": any(out.values())}


# =============================================================================================== cloth
class Parts:
    def __init__(self, dirs):
        self.index, self.cache = {}, {}
        for d in dirs:
            for f in sorted(glob.glob(os.path.join(d, "part_*.npz"))):
                m = PART_RE.match(os.path.basename(f))
                if m:
                    self.index.setdefault((m.group(1), int(m.group(2)), m.group(3)), f)

    def seeds(self, arm, cond):
        return sorted(s for (a, s, c) in self.index if a == arm and c == cond)

    def get(self, arm, seed, cond):
        key = (arm, seed, cond)
        if key not in self.index:
            return None
        if key not in self.cache:
            z, meta = S.load_part(self.index[key])
            pre = f"{arm}_s{seed}_e"   # only the labels of this arm and seed count (a part of the plan has no others)
            meta = dict(meta, models={l: v for l, v in meta["models"].items() if l.startswith(pre)})
            self.cache[key] = (z, meta)
        return self.cache[key]


def labels_of(z, meta, size):
    return sorted([l for l in meta["models"] if f"{size}/px/{l}" in z], key=epoch_of)


def tree(per_seed_epoch):
    """{seed: {epoch: draws}} -> run-checkpoint bands, seed bands, arm band and the seed draws"""
    seed = {sd: S.mean_draws([v for _, v in sorted(e.items())]) for sd, e in per_seed_epoch.items() if e}
    return {"labels": {f"s{sd}_e{ep}": bnd(v) for sd in sorted(per_seed_epoch) for ep, v in sorted(per_seed_epoch[sd].items())},
            "seeds": {str(sd): bnd(x) for sd, x in sorted(seed.items())}, "arm": bnd(S.mean_draws(list(seed.values()))) if seed else bnd(S.nan_draws())}, seed


def points(per_seed_epoch):
    return [float(v[0]) for sd in sorted(per_seed_epoch) for _, v in sorted(per_seed_epoch[sd].items())]


def class_block(per_seed_epoch):
    t, seed = tree(per_seed_epoch)
    bands = [(t["seeds"][str(sd)]["lo"], t["seeds"][str(sd)]["hi"]) for sd in sorted(seed)]
    return t, seed, classify(points(per_seed_epoch), bands)


def small_side(P, arm):
    """u_edge and u_rel of the small sizes (start 0) for one arm: {size: {...}}"""
    out = {}
    for size in SMALL:
        g, gend, d = {}, {}, None
        one = {}
        for sd in P.seeds(arm, "ln1"):
            got, end = P.get(arm, sd, "ln1"), P.get(arm, sd, "bn1")
            if got is None or end is None or f"{size}/px/real" not in got[0]:
                continue
            z, meta = got
            ze, me = end
            if d is None:
                d = S.distance(S.R_of(z, size), S.R_of(ze, END_SMALL))
            end_by_ep = {epoch_of(l): S.label_draws(ze, END_SMALL, l, +1.0) for l in labels_of(ze, me, END_SMALL)}
            for l in labels_of(z, meta, size):
                ep = epoch_of(l)
                v = S.label_draws(z, size, l, +1.0)
                g.setdefault(sd, {})[ep] = v["g_roll"]
                one.setdefault(sd, {})[ep] = v["g_one"]
                if ep in end_by_ep:
                    gend.setdefault(sd, {})[ep] = v["g_roll"] - end_by_ep[ep]["g_roll"]
        if not g:
            continue
        u = {sd: {ep: S.div(x, d) for ep, x in e.items()} for sd, e in g.items()}
        ur = {sd: {ep: S.div(x, d) for ep, x in e.items()} for sd, e in gend.items()}
        u1 = {sd: {ep: S.div(x, d) for ep, x in e.items()} for sd, e in one.items()}
        tu, su, cu = class_block(u)
        tr, sr, cr = class_block(ur) if ur else ({}, {}, "undetermined")
        out[size] = {"d": fl(d), "g_roll": tree(g)[0], "u_edge": tu, "u_rel": tr, "u_edge_one_step": tree(u1)[0], "class_u_edge": cu, "class_u_rel": cr,
                     "class_used": cu if cu != "undetermined" else cr, "class_used_note": None if cu != "undetermined" else "u_rel class (the pull of the end size taken out)",
                     "_u_seed": su, "_ur_seed": sr, "_u_points": points(u)}
    return out


def large_side(P, arm):
    out = {}
    for size in LARGE:
        cond = "pr" + size[1:]
        gr, ur, ur1, d = {}, {}, {}, None
        for sd in P.seeds(arm, cond):
            got = P.get(arm, sd, cond)
            if got is None or f"{size}/px/real" not in got[0]:
                continue
            z, meta = got
            if d is None:
                d = S.distance(S.R_of(z, size), S.R_of(z, PARTNER))
            for l in labels_of(z, meta, size):
                pl = L42.pair_label(z, size, l, PARTNER)
                gr.setdefault(sd, {})[epoch_of(l)] = pl["g_rel"]
                ur.setdefault(sd, {})[epoch_of(l)] = S.div(pl["g_rel"], d)
                ur1.setdefault(sd, {})[epoch_of(l)] = S.div(pl["g_rel_one"], d)
        if not ur:
            continue
        t, seed, c = class_block(ur)
        out[size] = {"d": fl(d), "g_rel": tree(gr)[0], "u_rel": t, "u_rel_one_step": tree(ur1)[0], "class_u_rel": c, "_u_seed": seed, "_u_points": points(ur)}
    return out


def in_range(P, arm):
    out = {}
    for sd in P.seeds(arm, "nine"):
        z, meta = P.get(arm, sd, "nine")
        for size in NINE:
            if f"{size}/px/real" not in z:
                continue
            for l in labels_of(z, meta, size):
                v = S.label_draws(z, size, l, +1.0)
                for k in ("P_roll", "P_1", "E1"):
                    out.setdefault(size, {}).setdefault(k, {}).setdefault(sd, {})[epoch_of(l)] = v[k]
    return {size: {k: tree(v)[0] for k, v in ks.items()} for size, ks in out.items()}


def ref_rows(P, arm_any):
    """Real, Enc->Dec and copy rows of every set (the arrays are the same in every part; the first part that has the set)"""
    rows = {}
    for (arm, sd, cond) in sorted(P.index):
        z, _ = P.get(arm, sd, cond)
        for size in set(NINE) | set(SMALL) | set(LARGE) | {END_SMALL, PARTNER}:
            key = f"{size}@{cond}"
            if f"{size}/px/real" not in z or key in rows:
                continue
            real, recon = z[f"{size}/px/real"], z[f"{size}/px/recon"]
            W = S.weights(real.shape[0], size)
            cp = np.repeat(real[:, :1], real.shape[1], 1)
            rows[key] = {"real": {"P_roll": 1.0, "u": 0.0}, "enc_dec": {"P_roll": bnd(S.div(S.sw(W, recon, S.ROLL), S.sw(W, real, S.ROLL))),
                                                                          "P_1": bnd(S.div(S.sw(W, recon, S.ONE), S.sw(W, real, S.ONE))), "u": 0.0},
                         "copy": {"P_roll": bnd(S.div(S.sw(W, cp, S.ROLL), S.sw(W, real, S.ROLL))), "E1": 1.0}}
    return rows


def swap_values(z, label, a=SWAP[0], b=SWAP[1]):
    """rho, rho_1, nu, rho(k) of one run-checkpoint (point values)"""
    if f"{a}/px_swap/{label}" not in z:
        return None

    def s(size, key, steps):
        return float(np.asarray(z[f"{size}/{key}"], np.float64)[:, steps].sum())

    out = {}
    for tag, key_own, steps in (("rho", "px/" + label, S.ROLL), ("rho_1", "ahead1/" + label, S.ONE)):
        alt = "px_swap/" if tag == "rho" else "ahead1_swap/"
        same = "px_same/" if tag == "rho" else "ahead1_same/"
        Ra, Rb = s(a, "px/real", steps), s(b, "px/real", steps)
        ab = np.log(s(a, alt + label, steps) / s(a, key_own, steps)) / np.log(Rb / Ra)
        ba = np.log(s(b, alt + label, steps) / s(b, key_own, steps)) / np.log(Ra / Rb)
        out[tag] = fl(0.5 * (ab + ba))
        out[tag + "_dirs"] = {f"{a}->{b}": fl(ab), f"{b}->{a}": fl(ba)}
        nu = 0.5 * (abs(np.log(s(a, same + label, steps) / s(a, key_own, steps))) + abs(np.log(s(b, same + label, steps) / s(b, key_own, steps)))) / abs(np.log(Rb / Ra))
        out["nu" if tag == "rho" else "nu_1"] = fl(nu)
    rk = []
    for k in S.ROLL:
        Ra, Rb = s(a, "px/real", [k]), s(b, "px/real", [k])
        ab = np.log(s(a, "px_swap/" + label, [k]) / s(a, "px/" + label, [k])) / np.log(Rb / Ra)
        ba = np.log(s(b, "px_swap/" + label, [k]) / s(b, "px/" + label, [k])) / np.log(Ra / Rb)
        rk.append(fl(0.5 * (ab + ba)))
    out["rho_k"] = rk
    return out


def oor_value(z, label, size="a010", ctx="a026"):
    if f"{size}/px_oor/{label}" not in z:
        return None
    s = lambda key: float(np.asarray(z[f"{size}/{key}"], np.float64)[:, S.ROLL].sum())
    return fl(np.log(s(f"px_oor/{label}") / s(f"px/{label}")) / np.log(float(np.asarray(z[f"{ctx}/px/real"], np.float64)[:, S.ROLL].sum()) / s("px/real")) if f"{ctx}/px/real" in z else None)


def swap_arm(P, arm):
    per, nu_seed, oor = {}, {}, {}
    for sd in P.seeds(arm, "nine"):
        z, meta = P.get(arm, sd, "nine")
        for l in labels_of(z, meta, SWAP[0]):
            v = swap_values(z, l)
            if v is not None:
                per.setdefault(sd, {})[epoch_of(l)] = v
        if sd in per:
            nu_seed[sd] = float(np.mean([v["nu"] for v in per[sd].values()]))
    for sd in P.seeds(arm, "ln1"):
        z, meta = P.get(arm, sd, "ln1")
        for l in labels_of(z, meta, "a010"):
            o = oor_value(z, l)
            if o is not None:
                oor[f"s{sd}_e{epoch_of(l)}"] = o
    rho = [per[sd][ep]["rho"] for sd in sorted(per) for ep in sorted(per[sd])]
    return {"labels": {f"s{sd}_e{ep}": v for sd in sorted(per) for ep, v in sorted(per[sd].items())}, "rho_points": rho,
            "nu_seed": {str(k): fl(v) for k, v in nu_seed.items()}, "usable": not any(v > 0.1 for v in nu_seed.values()), "oor_ratio": oor}, nu_seed


def pg_cloth(P, arm):
    out = {}
    for cond in ("nine", "ln1", "pr350", "pr420"):
        for sd in P.seeds(arm, cond):
            z, meta = P.get(arm, sd, cond)
            for key in z:
                if "/pg/" in key:
                    size = key.split("/")[0]
                    out.setdefault(size, []).append(np.asarray(z[key], np.float64))
    return {size: {"median_A_K": {str(sc): [fl(x) for x in np.nanmedian(np.concatenate(v)[:, si], axis=(0, 1))] for si, sc in enumerate((0.02, 0.10))}}
            for size, v in out.items()}


def ridge_readout(Xtr, ytr, Xte, alpha=1.0):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    A = (Xtr - mu) / sd
    w = np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T @ (ytr - ytr.mean()))
    return ((Xte - mu) / sd) @ w + ytr.mean()


def readout_cloth(P, arm):
    """token read-out (narrative): a linear ridge from the token to ln area on the training contexts; R2 on the nine test sets, and for the out-of-range sets
    (read - ln edge) / (ln true - ln edge) of the set mean"""
    out = {}
    for sd in P.seeds(arm, "nine"):
        z, meta = P.get(arm, sd, "nine")
        for l in sorted(meta["models"], key=epoch_of):
            if f"train_tok/{l}" not in z:
                continue
            Xtr, ytr = np.asarray(z[f"train_tok/{l}"], np.float64), np.log(np.asarray(z["train_size"], np.float64))
            te_x, te_y = [], []
            for size in NINE:
                if f"{size}/tok/{l}" in z:
                    te_x.append(np.asarray(z[f"{size}/tok/{l}"], np.float64)); te_y.append(np.full(len(te_x[-1]), np.log(S.area(size))))
            X, y = np.concatenate(te_x), np.concatenate(te_y)
            pred = ridge_readout(Xtr, ytr, X)
            r2 = 1 - ((pred - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()
            rec = {"R2_in_range": fl(r2)}
            for cond, sizes, edge in (("ln1", SMALL, "a026"), ("pr350", ("a350",), "a248"), ("pr420", ("a420",), "a248")):
                got = P.get(arm, sd, cond)
                if got is None:
                    continue
                zo, mo = got
                lo = [x for x in mo["models"] if epoch_of(x) == epoch_of(l)]
                for size in sizes:
                    if lo and f"{size}/tok/{lo[0]}" in zo:
                        rd = ridge_readout(Xtr, ytr, np.asarray(zo[f"{size}/tok/{lo[0]}"], np.float64)).mean()
                        e, t = np.log(S.area(edge)), np.log(S.area(size))
                        rec[f"fraction_{size}"] = fl((rd - e) / (t - e))
            out[l] = rec
    return out


def cloth_arm(P, arm):
    if not any(a == arm for (a, _, _) in P.index):
        return None
    sw, nu_seed = swap_arm(P, arm)
    return {"small": small_side(P, arm), "large": large_side(P, arm), "in_range": in_range(P, arm), "swap": sw, "perturbation_gain": pg_cloth(P, arm),
            "token_readout": readout_cloth(P, arm), "seeds": sorted({s for (a, s, _) in P.index if a == arm})}


def seed_points(block, key="_u_seed"):
    return {sd: float(v[0]) for sd, v in block[key].items()}


def d_between(blk_x, blk_y, need_interval=False):
    """D = u(x) - u(y) per seed (seed values; paired draws: the same W in both arms), N of the two arms, the rule"""
    if blk_x is None or blk_y is None:
        return {"mark": "not_judged", "reason": "an arm is missing"}
    sx, sy = blk_x["_u_seed"], blk_y["_u_seed"]
    common = sorted(set(sx) & set(sy))
    dd = {sd: sx[sd] - sy[sd] for sd in common}
    bands = {sd: (bnd(dd[sd])["lo"], bnd(dd[sd])["hi"]) for sd in common}
    r = d_rule({sd: float(dd[sd][0]) for sd in common}, noise_n(seed_points(blk_x), seed_points(blk_y)), bands, need_interval)
    r["paired_intervals"] = {str(sd): list(b) for sd, b in bands.items()}
    return r


def hyp_cloth(arms):
    """the cloth marks of 11.2 and 11.3 from the arm blocks (None where an arm is missing)"""
    get = lambda a, *ks: _dig(arms.get(a), *ks)
    rho = {a: (get(a, "swap", "rho_points") or []) for a in ("C1", "C2")}
    nu = {a: {int(k): v for k, v in (get(a, "swap", "nu_seed") or {}).items()} for a in ("C1", "C2")}
    stage = rho_rules(rho["C2"], nu["C2"])
    hu = hyp_use(rho["C1"], rho["C2"], bool(get("C1", "swap", "usable")), bool(get("C2", "swap", "usable")))
    if stage["noise_rule_applies"]:
        hu = {"H-use": "undetermined", "H-redundant": "undetermined"}
    small = lambda a: get(a, "small", "a010")
    large = lambda a: get(a, "large", "a420")
    c3 = "C3" if arms.get("C3") else ("C2" if stage["stop_cloth"] else None)
    out = {"stage_0C": stage, **hu, "D_roll_uses": c3}
    judge_kh = hu["H-use"] != "false"
    out["H-keep"] = {"D_keep": d_between(small("C3"), small("C2"), True), "D_keep0": d_between(small("C0"), small("C2"), True)} if judge_kh else {"mark": "not_judged", "reason": "H-use is false"}
    if judge_kh:
        a_, b_ = out["H-keep"]["D_keep"], out["H-keep"]["D_keep0"]
        if a_["mark"] == "not_judged" or b_["mark"] == "not_judged":
            out["H-keep"]["mark"] = "not_judged"
        else:
            out["H-keep"]["mark"] = K.mark(a_["mark"] == "true" and b_["mark"] == "true", a_["mark"] == "false")
    out["H-harm"] = d_between(large("C2"), large("C3")) if judge_kh else {"mark": "not_judged", "reason": "H-use is false"}
    out["H-roll"] = d_between(small("C0"), small(c3)) if c3 else {"mark": "not_judged", "reason": "no C3"}
    if c3 == "C2":
        out["H-roll"]["note"] = "the token arm C2 read as a rollout-loss-only model (Stage 0-C stopped)"
    out["V-base"] = {"C0_u_edge_0.10": _dig(small("C0"), "u_edge", "arm"), "C0_u_rel_4.2": _dig(large("C0"), "u_rel", "arm"), "all9lr_reference": {"u_edge_0.10": 0.522, "u_rel_4.2": 0.054}}
    vr = {}
    for a in ("C1", "C2", "C3"):
        for size in NINE:
            e_a, e_0 = _dig(arms.get(a), "in_range", size, "E1", "arm", "value"), _dig(arms.get("C0"), "in_range", size, "E1", "arm", "value")
            if e_a is not None and e_0 is not None and e_a - e_0 > 0.03:
                vr.setdefault(a, []).append({"size": size, "E1": e_a, "E1_C0": e_0})
    out["V-range-in"] = vr
    return out


def _dig(x, *ks):
    for k in ks:
        if x is None:
            return None
        x = x.get(k) if isinstance(x, dict) else None
    return x


# =============================================================================================== PhyWorld
def measure_kind(A, stats, kind):
    """velocity and radius per (video, frame) of a stats array (N, T, 8) with make_report.analyse's expressions; kind rollout or onestep
    (the previous frame: rollout = its own previous predicted frame, frame 2 = Enc->Dec; onestep = Enc->Dec of the real frame t-1)"""
    S_ = stats.astype(np.float64)
    c = A["cal"]
    real = A["_real"]
    ins = (real[..., 0] > 0) & (real[..., 3] == 0)
    present = S_[..., 0] > 0
    ok = ins & present & (S_[..., 3] == 0)
    rad = np.where(ok, np.sqrt(S_[..., 0] / np.pi) / c["k_r"], np.nan)
    cx = S_[..., 1]
    cxr, okr = A["_recon"][..., 1], A["ok"]["recon"]
    if kind == "rollout":
        px, pok = np.roll(cx, 1, 1), np.roll(ok, 1, 1)
        px[:, MR.H], pok[:, MR.H] = cxr[:, MR.H - 1], okr[:, MR.H - 1]
    else:
        px, pok = np.roll(cxr, 1, 1), np.roll(okr, 1, 1)
    both = ok & pok
    both[:, 0] = False
    vx = np.where(both, (cx - px) / c["a_x"] * 10, np.nan)
    return vx, rad


def phy_load(path):
    A = MR.analyse(path)
    z = np.load(path)
    A["_real"] = z["stats_real"].astype(np.float64)
    A["_recon"] = z["stats_recon"].astype(np.float64)
    A["_z"] = z
    return A


def group_masks(A):
    rc, vc = A["rc"], A["vc"]
    return {"fast": (rc == "id") & (vc == "fast"), "slow": (rc == "id") & (vc == "slow"), "large": (vc == "id") & (rc == "large"), "small": (vc == "id") & (rc == "small"),
            "id": (rc == "id") & (vc == "id")}


def phy_W(n, gi):
    rng = np.random.default_rng([0, gi, S.DRAWS])
    W = np.ones((S.DRAWS + 1, n))
    W[1:] = rng.multinomial(n, np.full(n, 1.0 / n), size=S.DRAWS)
    return W


def wmean(W, x):
    ok = np.isfinite(x)
    with np.errstate(all="ignore"):
        return (W @ np.where(ok, x, 0.0)) / (W @ ok.astype(float))


def per_video_vals(A, q, kind, k=None):
    """per video: one step = the mean over frames 3..12; rollout k = frame k + 2; the recon of the same frames"""
    if kind == "onestep":
        return MR.per_video(q[kind], ONE_FRAMES), MR.per_video(q["recon"], ONE_FRAMES)
    t = k + MR.H - 1
    return q[kind][:, t], q["recon"][:, t]


def phy_ckpt(A):
    """the values of one checkpoint: per group u (draws) of one step and rollout k = 1, 5, 10 and 1-10, slopes, in-range performance, rho_v, rho_r, pg"""
    G = group_masks(A)
    P = A["params"]
    q = {"vx": A["vx"], "rad": A["rad"]}
    out = {"u": {}, "m": {}, "slope": {}}
    for gi, g in enumerate(PHY_GROUPS):
        m = G[g]
        var = "vx" if g in ("fast", "slow") else "rad"
        W = phy_W(int(m.sum()), gi)
        for name, kind, k in (("one", "onestep", None), ("k1", "rollout", 1), ("k5", "rollout", 5), ("k10", "rollout", 10)):
            pred, rec = per_video_vals(A, q[var], kind, k)
            mp, mr = wmean(W, pred[m]), wmean(W, rec[m])
            out["u"].setdefault(g, {})[name] = S.div(mr - mp, mr - EDGE[g])
            out["m"].setdefault(g, {})[name] = {"pred": fl(mp[0]), "recon": fl(mr[0])}
        rollmean = [per_video_vals(A, q[var], "rollout", k)[0][m] for k in range(1, 11)]
        recmean = [per_video_vals(A, q[var], "rollout", k)[1][m] for k in range(1, 11)]
        mp = np.mean([wmean(W, x) for x in rollmean], 0)
        mr = np.mean([wmean(W, x) for x in recmean], 0)
        out["u"][g]["k1_10"] = S.div(mr - mp, mr - EDGE[g])
        true = P[m, 1 if var == "vx" else 0]
        out["slope"][g] = {"one": fl(MR.slope(true, per_video_vals(A, q[var], "onestep")[0][m])), "k10": fl(MR.slope(true, per_video_vals(A, q[var], "rollout", 10)[0][m]))}
    idm = G["id"]
    v1 = per_video_vals(A, q["vx"], "onestep")[0]
    r1 = per_video_vals(A, q["rad"], "onestep")[0]
    v10 = per_video_vals(A, q["vx"], "rollout", 10)[0]
    with np.errstate(all="ignore"):
        out["in_range"] = {"slope_v_one": fl(MR.slope(P[idm, 1], v1[idm])), "mae_v_one": fl(np.nanmean(np.abs(v1[idm] - P[idm, 1]))),
                           "mae_r_one": fl(np.nanmean(np.abs(r1[idm] - P[idm, 0]))), "mae_v_k10": fl(np.nanmean(np.abs(v10[idm] - P[idm, 1])))}
    # swaps
    z = A["_z"]
    ids, sv, sr = z["id_idx"], z["swapv_idx"], z["swapr_idx"]
    rho = {}
    for sw, part, col in (("swapv", sv, 1), ("swapr", sr, 0)):
        for name, kind, k in (("one", "onestep", None), ("k10", "rollout", 10)):
            key = f"stats_{kind}_{sw}"
            full = np.full(A["_real"].shape, np.nan)
            full[ids] = z[key]
            vx, rad = measure_kind(A, full, kind)
            qq = {"vx": {kind: vx, "recon": A["vx"]["recon"]}, "rad": {kind: rad, "recon": A["rad"]["recon"]}}
            var = "vx" if col == 1 else "rad"
            own = per_video_vals(A, q[var], kind, k)[0][ids]
            swp = per_video_vals(A, qq[var], kind, k)[0][ids]
            with np.errstate(all="ignore"):
                if col == 1:
                    r = (swp - own) / (P[part, 1] - P[ids, 1])
                else:
                    r = (np.log(swp) - np.log(own)) / (np.log(P[part, 0]) - np.log(P[ids, 0]))
            rho[f"rho_{'v' if col == 1 else 'r'}_{name}"] = fl(np.nanmean(r))
    out["rho"] = rho
    # out-of-range swap (narrative): the fast videos with the token of a velocity-4.0 video
    fi, oi = z["fast_idx"], z["oorv_idx"]
    full = np.full(A["_real"].shape, np.nan)
    full[fi] = z["stats_onestep_oorv"]
    vx_o, _ = measure_kind(A, full, "onestep")
    own = per_video_vals(A, q["vx"], "onestep")[0][fi]
    sw_ = MR.per_video(vx_o, ONE_FRAMES)[fi]
    out["oor_swap_one"] = {"mean_v_own": fl(np.nanmean(own)), "mean_v_with_4.0_token": fl(np.nanmean(sw_))}
    pg = np.asarray(z["pg"], np.float64)
    out["pg_median"] = {grp: {str(sc): [fl(x) for x in np.nanmedian(pg[G[grp]][:, si], axis=(0, 1))] for si, sc in enumerate(z["pg_scales"])} for grp in ("id",) + PHY_GROUPS}
    # retention r(k) (make_report)
    out["retention"] = {g: {str(k): fl(v[0]) for k, v in zip((1, 5, 10), MR.retention(A, A["vx"] if g in ("fast", "slow") else A["rad"], "rollout", G[g], (1, 5, 10)))} for g in PHY_GROUPS}
    # token read-out
    if z["tok_train"].shape[0] > 2:
        Xtr, Ptr = np.asarray(z["tok_train"], np.float64), np.asarray(z["params_train"], np.float64)
        Xte = np.asarray(z["tok_eval"], np.float64)
        rd = {}
        for col, nm, tf in ((1, "velocity", lambda x: x), (0, "ln_radius", np.log)):
            pred = ridge_readout(Xtr, tf(Ptr[:, col]), Xte)
            y = tf(P[:, col])
            r2 = 1 - ((pred[idm] - y[idm]) ** 2).sum() / ((y[idm] - y[idm].mean()) ** 2).sum()
            rd[nm] = {"R2_id": fl(r2)}
            for g in (("fast", "slow") if col == 1 else ("large", "small")):
                e = tf(np.array(EDGE[g]))
                rd[nm][f"fraction_{g}"] = fl((pred[G[g]].mean() - e) / (y[G[g]].mean() - e))
        out["token_readout"] = rd
    return out


def phy_arm(paths):
    """paths {seed: {step: npz}} -> the arm's values: per group the run-checkpoint bands, seed bands, classes, delta-u, slopes, rho, V-in, V-floor"""
    ck = {sd: {st: phy_ckpt(phy_load(p)) for st, p in sorted(e.items())} for sd, e in paths.items()}
    out = {"run_checkpoints": {f"s{sd}_step{st}": {k: v for k, v in c.items() if k not in ("u",)} for sd, e in ck.items() for st, c in e.items()}, "groups": {}}
    for g in PHY_GROUPS:
        res = {}
        for name in ("one", "k1", "k5", "k10", "k1_10"):
            pse = {sd: {st: c["u"][g][name] for st, c in e.items()} for sd, e in ck.items()}
            t, seed, cls = class_block(pse)
            res[name] = {"u": t, "class": cls}
        du = {sd: {st: c["u"][g]["k10"] - c["u"][g]["one"] for st, c in e.items()} for sd, e in ck.items()}
        tdu, sdu = tree(du)
        res["delta_u"] = {"tree": tdu, "points": points(du), "seed_points": {str(sd): fl(v[0]) for sd, v in sdu.items()}}
        res["slope_in_group_one"] = [c["slope"][g]["one"] for sd in sorted(ck) for _, c in sorted(ck[sd].items())]
        out["groups"][g] = res
    rc = lambda key: [c["rho"][key] for sd in sorted(ck) for _, c in sorted(ck[sd].items())]
    out["rho_v_one"], out["rho_v_k10"], out["rho_r_one"], out["rho_r_k10"] = rc("rho_v_one"), rc("rho_v_k10"), rc("rho_r_one"), rc("rho_r_k10")
    ir = [c["in_range"] for sd in sorted(ck) for _, c in sorted(ck[sd].items())]
    out["in_range_points"] = ir
    out["V-in"] = bool(ir and all(fl(x["slope_v_one"]) is not None and x["slope_v_one"] >= 0.9 and fl(x["mae_v_one"]) is not None and x["mae_v_one"] <= 0.15 for x in ir))
    out["V-floor_all_below_0.5"] = bool(ir and all(fl(x["slope_v_one"]) is not None and x["slope_v_one"] < 0.5 for x in ir))
    out["n_run_checkpoints"] = len(ir)
    return out


def hyp_phy(arms):
    p1 = arms.get("P1")
    if p1 is None:
        return {"stage_0P": {"stop_phyworld": None, "reason": "no P1"}}
    out = {"stage_0P": stage_p(p1["rho_v_one"]), "V-in_P1": p1["V-in"], "V-floor_P0": _dig(arms.get("P0"), "V-floor_all_below_0.5")}
    if out["stage_0P"]["stop_phyworld"]:
        return out
    for side in ("fast", "slow"):
        cls = p1["groups"][side]["one"]["class"]
        out[f"H-carry_{side}"] = hyp_carry(cls) if p1["V-in"] else "undetermined"
        out[f"H-fix_{side}"] = hyp_fix(p1["groups"][side]["delta_u"]["points"]) if p1["V-in"] else {"mark": "undetermined", "direction": None, "reason": "V-in failed"}
    out["H-clamp_fast"] = hyp_clamp(p1["groups"]["fast"]["one"]["class"], p1["groups"]["fast"]["slope_in_group_one"])
    out["condition_a"] = condition_a({s: {"class": p1["groups"][s]["one"]["class"], "du_seed": {int(k): v for k, v in p1["groups"][s]["delta_u"]["seed_points"].items()}} for s in ("fast", "slow")})
    return out


# =============================================================================================== output
def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items() if not str(k).startswith("_")}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return [clean(v) for v in x.tolist()]
    if isinstance(x, (np.floating, float)):
        return fl(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


def f3(x):
    return "-" if x is None else f"{x:.3f}"


def band_txt(b):
    return "-" if not b or b.get("value") is None else f"{b['value']:.3f} [{f3(b['lo'])}, {f3(b['hi'])}]"


def tables(V):
    L = ["# Fixed context token: values (FT6, no verdict sentences)", ""]
    c = V.get("cloth", {})
    if c.get("arms"):
        L += ["## cloth: out of range", "", "| Arm | 0.10x u_edge (arm) | class | 0.15x u_edge | 0.20x u_edge | 3.5x u_rel | 4.2x u_rel | class 4.2x |", "|---|---|---|---|---|---|---|---|"]
        L.append("| Real | 0 | | 0 | 0 | 0 | 0 | |")
        L.append("| Enc→Dec | 0 | | 0 | 0 | 0 | 0 | |")
        for a, blk in c["arms"].items():
            if not blk:
                continue
            s, l_ = blk["small"], blk["large"]
            L.append(f"| {a} | {band_txt(_dig(s, 'a010', 'u_edge', 'arm'))} | {_dig(s, 'a010', 'class_used')} | {band_txt(_dig(s, 'a015', 'u_edge', 'arm'))} | "
                     f"{band_txt(_dig(s, 'a020', 'u_edge', 'arm'))} | {band_txt(_dig(l_, 'a350', 'u_rel', 'arm'))} | {band_txt(_dig(l_, 'a420', 'u_rel', 'arm'))} | {_dig(l_, 'a420', 'class_u_rel')} |")
        L += ["", "## cloth: swap test", "", "| Arm | rho (ten run-checkpoints) | nu seed values | rho_1 |", "|---|---|---|---|"]
        for a, blk in c["arms"].items():
            if blk:
                sw = blk["swap"]
                L.append(f"| {a} | {', '.join(f3(x) for x in sw['rho_points'])} | {sw['nu_seed']} | {', '.join(f3(v['rho_1']) for v in sw['labels'].values())} |")
        L += ["", "## cloth: in range (arm values)", "", "| Arm | size | P_roll | P_1 | E1 |", "|---|---|---|---|---|"]
        for a, blk in c["arms"].items():
            if blk:
                for size, v in blk["in_range"].items():
                    L.append(f"| {a} | {size} | {band_txt(v['P_roll']['arm'])} | {band_txt(v['P_1']['arm'])} | {band_txt(v['E1']['arm'])} |")
        L += ["", "Real P_roll = 1, Enc→Dec and copy rows: `reference_rows` in ft_values.json.", "", "## cloth: marks", "", "```", json.dumps(c.get("marks"), indent=1), "```", ""]
    p = V.get("phyworld", {})
    if p.get("arms"):
        L += ["## PhyWorld: u (arm value, class)", "", "| Arm | group | one step | k = 1 | k = 5 | k = 10 | k = 1-10 | delta u (six) |", "|---|---|---|---|---|---|---|---|"]
        for a, blk in p["arms"].items():
            if blk:
                for g, r in blk["groups"].items():
                    L.append(f"| {a} | {g} | {band_txt(r['one']['u']['arm'])} {r['one']['class']} | {band_txt(r['k1']['u']['arm'])} | {band_txt(r['k5']['u']['arm'])} | "
                             f"{band_txt(r['k10']['u']['arm'])} | {band_txt(r['k1_10']['u']['arm'])} | {', '.join(f3(x) for x in r['delta_u']['points'])} |")
        L += ["", "| Arm | rho_v one step | rho_v k=10 | rho_r one step | rho_r k=10 | V-in | ID slope (one step) |", "|---|---|---|---|---|---|---|"]
        for a, blk in p["arms"].items():
            if blk:
                L.append(f"| {a} | {', '.join(f3(x) for x in blk['rho_v_one'])} | {', '.join(f3(x) for x in blk['rho_v_k10'])} | {', '.join(f3(x) for x in blk['rho_r_one'])} | "
                         f"{', '.join(f3(x) for x in blk['rho_r_k10'])} | {blk['V-in']} | {', '.join(f3(x['slope_v_one']) for x in blk['in_range_points'])} |")
        L += ["", "Real u = 0; Enc→Dec u = 0 (u is measured against Enc→Dec).", "", "## PhyWorld: marks", "", "```", json.dumps(p.get("marks"), indent=1), "```", ""]
    return "\n".join(L) + "\n"


def write_new(path, text):
    if os.path.exists(path):
        raise SystemExit(f"{path} exists: the analysis never overwrites an output")
    with open(path + ".tmp", "w") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


def phy_paths(root, extra):
    """{arm: {seed: {step: npz}}} from <root>/<arm>_s<seed>/eval_step<N>/eval_step<N>.npz and --phy arm_s<seed>_step<N>=path"""
    out = {}
    if root:
        for f in sorted(glob.glob(os.path.join(root, "P[0-3]_s*", "eval_step*", "eval_step*.npz"))):
            m = re.search(r"(P[0-3])_s(\d+)/eval_step(\d+)/eval_step\d+\.npz$", f)
            if m:
                out.setdefault(m.group(1), {}).setdefault(int(m.group(2)), {})[int(m.group(3))] = f
    for item in [x for x in (extra or "").split(",") if x]:
        k, p = item.split("=")
        m = re.match(r"(P[0-3])_s(\d+)_step(\d+)$", k)
        out.setdefault(m.group(1), {}).setdefault(int(m.group(2)), {})[int(m.group(3))] = p
    return out


def compute(cloth_dirs, phy, ref_dirs=None):
    V = {}
    if cloth_dirs:
        P = Parts(cloth_dirs)
        arms = {a: cloth_arm(P, a) for a in CLOTH_ARMS}
        V["cloth"] = {"arms": arms, "marks": hyp_cloth(arms), "reference_rows": ref_rows(P, None), "parts": {f"{a}_s{s}_{c}": p for (a, s, c), p in sorted(P.index.items())}}
    if ref_dirs:
        R = Parts(ref_dirs)
        V["all9lr_reference"] = {"small": small_side(R, "all9lr"), "large": large_side(R, "all9lr")}
    if phy:
        arms = {a: phy_arm(phy[a]) for a in PHY_ARMS if a in phy}
        V["phyworld"] = {"arms": arms, "marks": hyp_phy(arms), "files": phy}
    return V


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cloth_dirs", default="")
    ap.add_argument("--phy_root", default="")
    ap.add_argument("--phy", default="", help="extra PhyWorld files: P1_s1_step40000=path,...")
    ap.add_argument("--ref_parts", default="", help="dirs with the all9-lr parts (ln1, bn1, pr350, pr420) for the reference rows")
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args(argv)
    t0 = time.time()
    V = compute([d for d in a.cloth_dirs.split(",") if d], phy_paths(a.phy_root, a.phy), [d for d in a.ref_parts.split(",") if d])
    os.makedirs(a.out_dir, exist_ok=True)
    write_new(os.path.join(a.out_dir, "ft_values.json"), json.dumps(clean(V), indent=1))
    write_new(os.path.join(a.out_dir, "ft_tables.md"), tables(clean(V)))
    sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    run = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seconds": round(time.time() - t0, 1), "numpy": np.__version__, "python": sys.version.split()[0],
           "code_sha256": {"analyze_ft.py": sha(os.path.abspath(__file__)), "n3_stats.py": sha(S.__file__), "n4_core.py": sha(K.__file__), "analyze_large42.py": sha(L42.__file__),
                           "make_report.py": sha(MR.__file__)}, "args": vars(a)}
    write_new(os.path.join(a.out_dir, "ft_run.json"), json.dumps(run, indent=1))
    print("wrote", a.out_dir, flush=True)


if __name__ == "__main__":
    main()
