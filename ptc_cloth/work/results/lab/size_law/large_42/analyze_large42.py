#!/usr/bin/env python3
"""analyze_large42.py: the values of the 4.2x run (design results/lab/design/20261126_size_law_large_42/design.md 5 R1-R11, 9.4, 9.9, 9.10; Engineer's criteria results/lab/shared/engineer/20261126_size_law_large_42.md 2, 5, 6; Coder 2026-11-26).
It is analyze_large.py of 2026-11-25 (sha256 47bde78b...) with the additions below and nothing else changed (analyze_large42.py.diff): the same measures (n3_stats.py, n4_core.py, not changed), the same pair draw (weights(n, size): a420 has the
index 15 of SIZE_ORDER, R1), the same rules. Inputs: the parts of the remote host (--eval_dir: E and E-pc, RTX 3060), the C1 parts of the old 3.5x pair (--c1_dir: all9-lr), the old values_large_2/large_values.json (--old_values: read only, d of the sizes
2.65-3.2 and the 2026-11-25 verdict beside), the V-gpu record (--vgpu) and the C2/C3 numbers (--c2c3). Nothing of 2026-11-25 is written. Additions (compute42 = compute + extend):
  c1_3p5            the 3.5x pair evaluated on a remote host (C1 part): d, g_rel and u_rel of all9-lr with their seed intervals, B2 of that pair, beside the 2026-11-25 d
  U_prime           the sizes whose d counts (R2): 2.65, 2.8, 3.2 (d of 2026-11-25), 3.5 (C1) and 4.2 (this run, when it passed Stage 0 and has its parts); the farthest size = the largest d (R10: the new size only when its d is GREATER
                    than that of 3.5x); class sizes: d >= 0.30 and V-neg passed (only 4.2x has V-neg in this run). When the farthest size is not 4.2x the marks of H-large-toward, H-law-large and V-pc read not_judged and the
                    2026-11-25 verdict stands (verdict_2026_11_25 beside)
  r4                the V-gpu record of C1 (design 9.9 Q2: on a remote host C1 is the comparison of R4)
  r7                u_rel(all9-lr) - u_rel(PC-true) of the arm values at 4.2x; the sentence flag when the class is kept and the difference is over 1/3 (strict)
  r8                per seed the 95 % interval of u_rel at 4.2x against that at 3.5x (C1): larger when both seeds' lower ends are above the 3.5x upper end, smaller when both upper ends are below the 3.5x lower end (strict), else cannot_tell;
                    the machines (3.5x episodes made on this machine, 4.2x on a remote host) and the C2 numbers are beside (G4)
  r11               the run-checkpoints with u_rel below -1/3 (strict) and the sentence flag
Output (--out_dir, default results/lab/size_law/large_42/values_42): large42_values.json, tables_large42.md, figures_large/*.png (--no_figures: none), large42_run.json. No verdict sentence.
usage: python analyze_large42.py [--eval_dir D] [--c1_dir D] [--selection S] [--final_pairs F] [--vpair V] [--second_dirs d1,d2,d3] [--old_values J] [--vgpu J] [--c2c3 J] [--out_dir D] [--no_figures]    The selftest is test_ls42_analysis.py.

The text below is that of analyze_large.py.
analyze_large.py: the values of the large side with in-frame pairs (design results/lab/design/20261125_size_law_large_side/design.md 4-6, 9 L1-L6, 10; Engineer's criteria 5; Coder 2026-11-25). CPU, numpy.
A new file on the measure kernel n3_stats.py (the first round's definitions) and the decision rules n4_core.py (pure functions), both of the second round and not changed. Nothing is written but the outputs below (an existing
output is never overwritten). Numbers and marks (true / false / undetermined / not_judged, kept / partial / clamped, pass); the sentences of the verdict are the Designer's: there is none here.

Inputs: evaluation parts runs/lab/size_law/eval_large/part_<arm>_s<seed>_<cond>.npz (run_eval_ls.sh): arm all9lr, all9 (seeds 1, 2, epochs 26-30), ind (seeds 0-2, epochs 10, 15); cond pr<size number> = the two sets of a pair (the sizes
<s> and a248, split names <s>_pair_n1 and a248_pair_n1: the same file names in the same order, the i-th episode of one is the pair of the i-th of the other), pr000 = the ninth set (a248); PC-true parts part_pctrue_s<seed>_pr<size number>.npz
(seeds 0, 1; labels pctrue_s<seed>_e16000, _e20000), the sigma-hat table parts part_pcread_s<seed>_pr<size number>_sigma.npz; selection.json (ls_select.py: K_s, the counts) and final_pairs.json (ls_stage0.py: the used sizes U);
the second round's parts (--second_dirs: eval, eval_n, pc/eval) for R of the 1.00x set (V-neg) and the value of a248_test_n1 beside B2.
Definitions (design 5, 9). g = -ln(P_roll / PE_roll) for BOTH sets of a pair (the large side: drawing the cloth smaller than the Enc->Dec of the real frames gives a positive g; sgn -1); P_roll = Sw(roll, 1..12) / Sw(real, 1..12),
PE_roll the same with recon; one step: P_1 = Sw(ahead1, 2..12) / Sw(real, 2..12); E1 as the kernel's. g_rel (pair) = g(large set) - g(its 2.48x set) of the same run-checkpoint; the bootstrap draw is ONE multinomial resample of the 100 numbers
used for BOTH sets (W = n3_stats.weights(n, <the large size>): [0, SIZE_ORDER.index(large), 2000], a265 17, a280 18, a320 19, a350 14; L1) so the i-th episodes of the two sets are chosen together. d = |ln(R_s / R_2.48)| with R the Real
cloth pixels of the steps 1-12 summed and averaged over the 100 episodes of the K_s set (a point value; the first part of the pair by file order, all parts have the same Real arrays). u_rel = g_rel / d. Seed value = the mean of the draws of the
epochs (the same draw for every epoch); arm value = the mean of the seeds' draws; the interval of a band is the 2.5 and 97.5 percentiles of the 2,000 draws.
Rules (design 6, n4_core.py): U = the used sizes of final_pairs.json that have all their parts. V-neg: the ind-only rollout u_edge on the large set of the size (end 1.00x: d_ind = |ln(R_s / R_1.00)|, R_1.00 of the second round's ind n1 set;
sgn -1), the mean of the three seeds' seed values, > 1/3. A class size: in U, d >= 0.30 (point), V-neg passed. The farthest size: the one of U with the largest d (L2). H-large-toward at the farthest size of U (all9-lr, 10 run-checkpoints):
true when all ten g_rel > 0 and both seeds' lower ends > 0, false when both seeds' upper ends <= 0, else undetermined; U empty: not_judged. H-law-large at the farthest CLASS size: the class of u_rel (kept <= 1/3, partial, clamped >= 2/3) of
the ten run-checkpoints and the two seeds' intervals: kept -> true, partial or clamped -> false, undetermined -> undetermined; no class size: not_judged. V-pc: PC-true at that size, u_rel of the same pair and draws, the seed value the mean of
the two renderer steps, kept when all four |u_rel| <= 1/3 and both seed intervals lie in [-1/3, 1/3]; when PC-true is not kept a false of H-law-large reads as undetermined (n4_core.positive_control). B2 (all9-lr): for every size of U and every
seed the difference of the 2.48x set's g_roll in the pair (the 2.48x episodes of K_s) and in the ninth set (the first 100 stable 2.48x episodes), the seed value of the point values, signed; flagged when both seeds differ by more than 0.05.
Output (--out_dir, default results/lab/size_law/large_side/values_large): large_values.json, tables_large.md, figures_large/*.png (--no_figures: none), large_run.json.
usage: python analyze_large.py [--eval_dir D] [--selection S] [--final_pairs F] [--vpair V] [--second_dirs d1,d2,d3] [--out_dir D] [--no_figures]    The selftest is test_ls_analysis.py.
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
sys.path.insert(0, HERE)
import ls_common as C  # noqa: E402

sys.path.insert(0, C.RES)
import analyze_n3 as A  # noqa: E402
import n3_stats as S  # noqa: E402
import n4_core as K  # noqa: E402

EVAL_DIR = os.path.join(C.ROOT, "runs/lab/size_law/large_42/eval_42")
C1_DIR = os.path.join(C.ROOT, "runs/lab/size_law/large_42/eval_c1")
VALUES = os.path.join(HERE, "values")
OUT_DIR = os.path.join(HERE, "values_42")
OLD_VALUES = os.path.join(C.RES, "large_side/values_large_2/large_values.json")      # 2026-11-25, read only
VGPU = os.path.join(HERE, "values_c1", "vgpu_rtx3060.json")
C2C3 = os.path.join(HERE, "values_c2c3", "c2_c3.json")
SECOND_DIRS = [os.path.join(C.ROOT, "runs/lab/size_law/eval"), os.path.join(C.ROOT, "runs/lab/size_law/eval_n"), os.path.join(C.ROOT, "runs/lab/size_law/pc/eval")]
PART_RE = re.compile(r"^part_(all9lr|all9|ind|pctrue|pcread)_s(\d+)_(pr\d{3}(?:_sigma)?)\.npz$")
ARMS = ("all9lr", "all9", "ind")
SGN = -1.0                       # the large side: a cloth drawn smaller than the Enc->Dec gives a positive g (both sets of a pair)
B2_LIMIT = 0.05
fl, bnd, pair = S.fl, S.band, A.pair


# ------------------------------------------------------------------ the parts
class LargeParts:
    def __init__(self, eval_dir):
        self.index, self.cache, self.dups = {}, {}, []
        for f in sorted(glob.glob(os.path.join(eval_dir, "part_*.npz"))):
            m = PART_RE.match(os.path.basename(f))
            if not m:
                continue
            key = (m.group(1), int(m.group(2)), m.group(3))
            if key in self.index:
                self.dups.append((key, f))
                continue
            self.index[key] = f

    def seeds(self, arm, cond):
        return sorted(s for (a, s, c) in self.index if a == arm and c == cond)

    def get(self, arm, seed, cond):
        key = (arm, seed, cond)
        if key not in self.index:
            return None
        if key not in self.cache:
            try:
                self.cache[key] = S.load_part(self.index[key])
            except Exception:
                self.cache[key] = None
        return self.cache[key]

    def first(self, cond):
        """the first part (by arm, seed) of a cond that has the file: (z, meta) or None"""
        for key in sorted(self.index):
            if key[2] == cond and key[0] in ARMS:
                got = self.get(*key)
                if got:
                    return got
        return None


# ------------------------------------------------------------------ the measures with an explicit bootstrap
def label_draws_w(z, size, label, sgn, W):
    """n3_stats.label_draws with the draws W given (the same expressions): P_roll, PE_roll, g_roll, P_1, PE_1, g_one, E1 of one label on one set"""
    real, recon, roll = z["%s/px/real" % size], z["%s/px/recon" % size], z["%s/px/%s" % (size, label)]
    P = S.div(S.sw(W, roll, S.ROLL), S.sw(W, real, S.ROLL))
    PE = S.div(S.sw(W, recon, S.ROLL), S.sw(W, real, S.ROLL))
    one = z["%s/ahead1/%s" % (size, label)]
    P1, PE1 = S.div(S.sw(W, one, S.ONE), S.sw(W, real, S.ONE)), S.div(S.sw(W, recon, S.ONE), S.sw(W, real, S.ONE))
    z1, cp = z["%s/z1/%s" % (size, label)][:, 1:13], z["%s/z1/copy" % size][:, 1:13]
    with np.errstate(all="ignore"):
        e1 = np.nanmean(z1, 1) / np.nanmean(cp, 1)
    E1 = (W @ e1) / W.sum(1) if np.isfinite(e1).all() else S.nan_draws()
    return {"P_roll": P, "PE_roll": PE, "g_roll": sgn * S.ln(S.div(P, PE)), "P_1": P1, "PE_1": PE1, "g_one": sgn * S.ln(S.div(P1, PE1)), "E1": E1}


def pair_label(z, large, label, partner=C.PARTNER):
    """one label of a pair part: the two sets with the SAME draws, g_rel and the one-step g_rel (large set minus its 2.48x set)"""
    n = z["%s/px/real" % large].shape[0]
    assert z["%s/px/real" % partner].shape[0] == n, "the two sets of a pair have the same number of episodes"
    W = S.weights(n, large)                       # [0, SIZE_ORDER.index(large), 2000]: the draw of the PAIR (design 9 L1)
    L, R = label_draws_w(z, large, label, SGN, W), label_draws_w(z, partner, label, SGN, W)
    return {"L": L, "R": R, "g_rel": L["g_roll"] - R["g_roll"], "g_rel_one": L["g_one"] - R["g_one"], "n": n}


def distance_of(z, large, partner=C.PARTNER):
    Rs, Re = S.R_of(z, large, S.ROLL), S.R_of(z, partner, S.ROLL)
    return S.distance(Rs, Re), Rs, Re


def block(parts, arm, cond, large):
    """{seed: {epoch: pair_label(...)}} of an arm, condition and large size"""
    out = {}
    for sd in parts.seeds(arm, cond):
        got = parts.get(arm, sd, cond)
        if got is None or ("%s/px/real" % large) not in got[0]:
            continue
        z, meta = got
        out[sd] = {A.epoch_of(label): pair_label(z, large, label) for label in sorted(meta["models"], key=A.epoch_of) if ("%s/px/%s" % (large, label)) in z}
    return out


def tree(blk, f):
    """label, seed and arm bands of f(label draws): the seed value is the draw mean over the epochs, the arm value the draw mean over the seeds"""
    seed = {sd: S.mean_draws([f(v) for _, v in sorted(e.items())]) for sd, e in blk.items() if e}
    return {"labels": {"s%d_e%d" % (sd, ep): bnd(f(v)) for sd in sorted(blk) for ep, v in sorted(blk[sd].items())}, "seeds": {str(sd): bnd(x) for sd, x in sorted(seed.items())},
            "arm": bnd(S.mean_draws(list(seed.values()))) if seed else bnd(S.nan_draws())}, seed


def points_of(blk, f):
    return [float(f(v)[0]) for sd in sorted(blk) for _, v in sorted(blk[sd].items())]


def seed_bands_of(seed):
    return [pair(bnd(seed[sd])) for sd in sorted(seed)]


# ------------------------------------------------------------------ one arm and one pair
def arm_pair(parts, arm, large, d):
    """every value of one arm on the pair of a large size: the sets, g_rel, u_rel, the class (all arms; only all9-lr is used by the rules), and the draws for the rules"""
    blk = block(parts, arm, "pr" + large[1:], large)
    if not blk:
        return None, None
    res = {"seeds_present": sorted(blk), "epochs": sorted({ep for e in blk.values() for ep in e}), "d": fl(d), "sets": {}}
    keep = {}
    for which, size in (("large", large), ("partner", C.PARTNER)):
        key = "L" if which == "large" else "R"
        s_ = {}
        for name in ("P_roll", "PE_roll", "g_roll", "P_1", "PE_1", "g_one", "E1"):
            t, seed = tree(blk, lambda v, key=key, name=name: v[key][name])
            s_[name] = t
        res["sets"][which] = {"size": size, **s_}
    t_gr, seed_gr = tree(blk, lambda v: v["g_rel"])
    t_gro, _ = tree(blk, lambda v: v["g_rel_one"])
    t_u, seed_u = tree(blk, lambda v: S.div(v["g_rel"], d))
    res["g_rel"], res["g_rel_one"], res["u_rel"] = t_gr, t_gro, t_u
    vals_u, bands_u = points_of(blk, lambda v: S.div(v["g_rel"], d)), seed_bands_of(seed_u)
    res["class_u_rel"] = K.classify_u([fl(x) for x in vals_u], bands_u)
    res["class_input"] = {"u_rel_points": [fl(x) for x in vals_u], "seed_bands": [list(b) for b in bands_u]}
    keep.update(g_rel_points=[fl(x) for x in points_of(blk, lambda v: v["g_rel"])], g_rel_seed_bands=seed_bands_of(seed_gr), u_rel_points=vals_u, u_rel_seed_bands=bands_u, blk=blk)
    return res, keep


def real_rows(parts, large, d):
    """the Real, Enc->Dec and copy rows of the two sets of a pair (the first part by file order: the arrays are the same in every part); the draws are the pair's"""
    got = parts.first("pr" + large[1:])
    if got is None:
        return None
    z, _ = got
    n = z["%s/px/real" % large].shape[0]
    W = S.weights(n, large)
    out = {}
    for which, size in (("large", large), ("partner", C.PARTNER)):
        real, recon = z["%s/px/real" % size], z["%s/px/recon" % size]
        PE = S.div(S.sw(W, recon, S.ROLL), S.sw(W, real, S.ROLL))
        PE1 = S.div(S.sw(W, recon, S.ONE), S.sw(W, real, S.ONE))
        out[which] = {"real": {"P_roll": S.const_band(1.0), "P_1": S.const_band(1.0), "E1": S.const_band(0.0), "g_roll": S.const_band(0.0), "g_one": S.const_band(0.0)},
                      "enc_dec": {"P_roll": bnd(PE), "P_1": bnd(PE1), "g_roll": S.const_band(0.0), "g_one": S.const_band(0.0)},
                      "copy": {"E1": S.const_band(1.0), "P_k": {str(k): bnd(S.div(W @ real[:, 0], W @ real[:, k])) for k in S.ROLL}}}
    out["real"] = {"g_rel": S.const_band(0.0), "u_rel": S.const_band(0.0)}
    out["enc_dec"] = {"g_rel": S.const_band(0.0), "u_rel": S.const_band(0.0)}
    return out


# ------------------------------------------------------------------ V-neg, PC, B2
def vneg_of(parts, large, d_ind):
    """ind-only: the rollout u_edge against its own end 1.00x on the large set (not paired): the mean over the seeds of the seed value of g / d_ind, > 1/3 (n4_core.vneg_pass)"""
    seeds = parts.seeds("ind", "pr" + large[1:])
    per = {}
    for sd in seeds:
        got = parts.get("ind", sd, "pr" + large[1:])
        if got is None or ("%s/px/real" % large) not in got[0]:
            continue
        z, meta = got
        W = S.weights(z["%s/px/real" % large].shape[0], large)
        gs = [label_draws_w(z, large, label, SGN, W)["g_roll"] for label in sorted(meta["models"], key=A.epoch_of)]
        per[sd] = S.mean_draws(gs)
    if not per or not np.isfinite(d_ind) or d_ind == 0:
        return {"u_ind": None, "d_ind": fl(d_ind), "seeds": sorted(per), "pass": None}
    u = S.mean_draws([S.div(g, d_ind) for g in per.values()])
    v = fl(u[0])
    return {"u_ind": bnd(u), "d_ind": fl(d_ind), "seeds": sorted(per), "pass": K.vneg_pass(v)}


def pc_true(parts, large, d):
    """PC-true on the pair: g_rel and u_rel of the same pair and draws; the seed value the mean of the two renderer steps; class kept or not_kept (n4_core.classify_pc on the four u_rel and the two seed intervals)"""
    cond = "pr" + large[1:]
    seed_u, vals, labels = {}, [], {}
    for sd in parts.seeds("pctrue", cond):
        got = parts.get("pctrue", sd, cond)
        if got is None or ("%s/px/real" % large) not in got[0]:
            continue
        z, meta = got
        us = []
        for label in sorted(meta["models"], key=A.epoch_of):
            pl = pair_label(z, large, label)
            u = S.div(pl["g_rel"], d)
            us.append(u)
            vals.append(float(u[0]))
            labels["s%d_e%d" % (sd, A.epoch_of(label))] = {"g_rel": bnd(pl["g_rel"]), "u_rel": bnd(u)}
        seed_u[sd] = S.mean_draws(us)
    if not seed_u:
        return None
    bands = [pair(bnd(seed_u[sd])) for sd in sorted(seed_u)]
    cls = K.classify_pc([fl(x) for x in vals], bands)
    return {"labels": labels, "seeds": {str(sd): bnd(x) for sd, x in sorted(seed_u.items())}, "arm": bnd(S.mean_draws(list(seed_u.values()))), "class": cls, "class_input": {"u_rel_points": [fl(x) for x in vals], "seed_bands": [list(b) for b in bands]}}


def first_column(a):
    """the first column (frame 0) of an (episodes, frames) array; an (episodes,) array as it is"""
    a = np.asarray(a, dtype=float)
    return a[:, 0] if a.ndim == 2 else a


def sigma_table(parts, large):
    """sigma-hat / sigma of the first decoded frame of the two sets (PC-read, the fixed readout): the mean over the 100 episodes per seed. In the PC parts sigma_hat and sigma_true are both (episodes, 13): sigma_true is the same
    number in every column of an episode (pc_eval.py: np.full(kf, sigma); its header says (episodes,)). The first column of each is used (fix 1 after the L0 pass, 2026-11-25: the first version divided the first column of
    sigma_hat by the whole sigma_true array and stopped with a broadcast error on the real parts)"""
    out = {}
    for sd in parts.seeds("pcread", "pr" + large[1:] + "_sigma"):
        got = parts.get("pcread", sd, "pr" + large[1:] + "_sigma")
        if got is None:
            continue
        z, _ = got
        out[str(sd)] = {}
        for size in (large, C.PARTNER):
            if f"{size}/sigma_hat" not in z:
                continue
            ratio = first_column(z[f"{size}/sigma_hat"]) / first_column(z[f"{size}/sigma_true"])
            out[str(sd)][size] = {"mean_ratio": fl(np.mean(ratio)), "sd_over_episodes": fl(np.std(ratio, ddof=1))}
    return out


def b2_flag(abs_differences):
    """B2: flagged when both seeds differ by MORE than 0.05 (strict)"""
    return bool(len(abs_differences) == 2 and all(x > B2_LIMIT for x in abs_differences))


def b2_of(parts, large, second_ref):
    """B2 (all9-lr): per seed the seed value (the mean over the epochs of the point values) of g_roll of the 2.48x set in the pair and in the ninth set, the signed difference (pair minus ninth), and the flag (both seeds > 0.05)"""
    cond = "pr" + large[1:]
    per = {}
    for sd in parts.seeds("all9lr", cond):
        a, b = parts.get("all9lr", sd, cond), parts.get("all9lr", sd, "pr000")
        if a is None or b is None:
            continue
        (za, ma), (zb, mb) = a, b
        ga = [float(label_draws_w(za, C.PARTNER, lab, SGN, S.weights(za[f"{C.PARTNER}/px/real"].shape[0], large))["g_roll"][0]) for lab in sorted(ma["models"], key=A.epoch_of)]
        gb = [float(label_draws_w(zb, C.PARTNER, lab, SGN, S.weights(zb[f"{C.PARTNER}/px/real"].shape[0], C.PARTNER))["g_roll"][0]) for lab in sorted(mb["models"], key=A.epoch_of)]
        per[str(sd)] = {"g_2p48_in_the_pair_set": fl(np.mean(ga)), "g_2p48_in_the_ninth_set": fl(np.mean(gb)), "difference_pair_minus_ninth": fl(np.mean(ga) - np.mean(gb)), "abs_difference": fl(abs(np.mean(ga) - np.mean(gb)))}
    flag = b2_flag([v["abs_difference"] for v in per.values()]) if per else None
    return {"limit": B2_LIMIT, "per_seed": per, "both_seeds_exceed": flag, "a248_test_n1_second_round_seed_values": second_ref}


def second_round_refs(dirs):
    """R of the 1.00x set (n1, V-neg) and the g_roll seed values of a248_test_n1 for all9-lr (beside B2): from the second round's parts"""
    P2 = A.Parts(dirs)
    R_ind = P2.R("ind", "n1", 0)
    seeds = {}
    for sd in P2.seeds("all9lr", "bn1"):
        got = P2.get("all9lr", sd, "bn1")
        if got is None or "a248/px/real" not in got[0]:
            continue
        z, meta = got
        seeds[str(sd)] = fl(np.mean([float(S.label_draws(z, "a248", lab, SGN, 0)["g_roll"][0]) for lab in sorted(meta["models"], key=A.epoch_of)]))
    return R_ind, seeds


# ------------------------------------------------------------------ everything
def compute(parts, selection, final, second_dirs=None, extra_u=None, vpair=None):
    V = {"made_by": "analyze_large.py", "script_sha256": hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest(), "stats_sha256": hashlib.sha256(open(os.path.join(C.RES, "n3_stats.py"), "rb").read()).hexdigest(),
         "core_sha256": hashlib.sha256(open(os.path.join(C.RES, "n4_core.py"), "rb").read()).hexdigest(), "bootstrap": {"seed": S.BOOT_SEED, "draws": S.DRAWS, "size_order": S.SIZE_ORDER, "pair_draw": "weights(n, the large size): [0, index, 2000]"},
         "inputs": {"parts": {"%s_s%d_%s" % k: hashlib.sha256(open(f, "rb").read()).hexdigest()[:16] for k, f in sorted(parts.index.items())}, "duplicates_ignored": ["%s_s%d_%s" % k for k, _ in parts.dups]}}
    sizes = [s for s in C.LARGE if s in final.get("final_sizes", [])] if extra_u is None else list(extra_u)
    R_ind, a248_ref = second_round_refs(second_dirs) if second_dirs else (None, {})
    V["counts"] = {s: {k: selection["sizes"][s].get(k) for k in ("asked", "made", "unstable", "missing", "in_frame_large_episode", "in_frame_share_of_made", "numbers_both_stable", "numbers_both_in_frame", "pairs_in_frame_share_of_both_stable",
                                                                  "K_s_count", "used")} for s in C.LARGE if s in selection["sizes"]}
    V["counts"]["a248"] = {k: selection["sizes"][C.PARTNER].get(k) for k in ("asked", "made", "unstable", "missing", "in_frame", "in_frame_share_of_made")}
    if vpair is not None:        # the V-pair numbers of ls_select.py (design 11, the Designer's request): the pairs of K_s whose executed actions differ, and the share of steps (the commanded actions are the same in every pair)
        keys = ("pairs", "same_seed", "same_x0", "commanded_equal", "executed_differs_in_some_step", "steps_with_a_different_executed_action", "steps_total", "mean_share_of_steps_with_a_different_executed_action")
        V["v_pair"] = {"pass": vpair.get("pass"), "sizes": {s: {"all_pairs": {k: vpair["sizes"][s].get(k) for k in keys},
                                                               "in_K_s": {**{k: vpair["sizes"][s]["in_K_s"].get(k) for k in keys}, "numbers_with_a_different_executed_action": vpair["sizes"][s]["in_K_s"].get("numbers_with_a_different_executed_action")}}
                                                           for s in C.LARGE if s in vpair.get("sizes", {}) and "in_K_s" in vpair["sizes"][s]}}
    V["K_s_overlap_between_sizes"] = selection.get("K_s_overlap_between_sizes")      # the 2.48x partner episodes of two sizes are the same files for these numbers: the g_rel of the sizes are not independent (design 10 P1)
    V["final_sizes"], V["dropped"] = final.get("final_sizes", []), final.get("dropped", {})
    U, per_size, keeps = [], {}, {}
    for s in sizes:
        got = parts.first("pr" + s[1:])
        if got is None:
            V.setdefault("missing_parts", []).append("pr" + s[1:])
            continue
        d, Rs, Re = distance_of(got[0], s)
        entry = {"d": fl(d), "R_s": fl(Rs), "R_2p48": fl(Re), "arms": {}}
        for arm in ARMS:
            res, keep = arm_pair(parts, arm, s, d)
            if res is not None:
                entry["arms"][arm] = res
                keeps[(arm, s)] = keep
        entry["real_rows"] = real_rows(parts, s, d)
        entry["vneg"] = vneg_of(parts, s, S.distance(Rs, R_ind) if R_ind else float("nan"))
        entry["pc_true"] = pc_true(parts, s, d)
        entry["sigma_hat_table"] = sigma_table(parts, s)
        entry["b2"] = b2_of(parts, s, a248_ref)
        per_size[s] = entry
        if "all9lr" in entry["arms"]:
            U.append(s)
    V["sizes"] = per_size
    V["U"] = U
    # the rules (design 6)
    class_sizes = [s for s in U if K.large_usable(per_size[s]["d"], per_size[s]["vneg"]["pass"])]
    V["class_sizes"] = class_sizes
    far = max(U, key=lambda s: per_size[s]["d"]) if U else None
    far_c = max(class_sizes, key=lambda s: per_size[s]["d"]) if class_sizes else None
    V["farthest_size_of_U"], V["farthest_class_size"] = far, far_c
    if far is None:
        V["H-large-toward"] = {"true_condition": False, "false_condition": False, "mark": "not_judged", "size": None}
    else:
        k = keeps[("all9lr", far)]
        V["H-large-toward"] = {**K.h_large_toward(k["g_rel_points"], k["g_rel_seed_bands"]), "size": far, "g_rel_points": k["g_rel_points"], "seed_bands": [list(b) for b in k["g_rel_seed_bands"]]}
    if far_c is None:
        V["H-law-large"] = {"mark": "not_judged", "size": None, "class": None, "reads_as": None}
        V["V-pc"] = {"size": None, "pc_true_class": None, "kept": None}
    else:
        cls = per_size[far_c]["arms"]["all9lr"]["class_u_rel"]
        pcc = (per_size[far_c]["pc_true"] or {}).get("class")
        pcr = K.positive_control(pcc)
        mk = "true" if cls == "kept" else ("false" if cls in ("partial", "clamped") else "undetermined")
        V["H-law-large"] = {"mark": mk, "size": far_c, "class": cls, "true_condition": cls == "kept", "false_condition": cls in ("partial", "clamped"),
                            "reads_as": ("undetermined" if (mk == "false" and not pcr["pc_true_kept_at_the_farthest_size"]) else mk)}
        V["V-pc"] = {"size": far_c, "pc_true_class": pcc, "kept": pcc == "kept", **pcr}
    V["checks"] = {"all_parts_of_the_used_sizes_exist": not V.get("missing_parts"), "no_duplicate_parts": not parts.dups,
                   "the_two_sets_of_every_pair_have_the_same_episode_names": all(_names_equal(parts, s) for s in U)}
    return A.clean(V)


def _names_equal(parts, s):
    for key in sorted(parts.index):
        if key[2] == "pr" + s[1:] and key[0] in ARMS:
            got = parts.get(*key)
            if got is None or [str(x) for x in got[0][f"{s}/names"]] != [str(x) for x in got[0][f"{C.PARTNER}/names"]]:
                return False
    return True


def tables(V):
    from_b = lambda b: "–" if not isinstance(b, dict) or b.get("value") is None else ("%.3f [%.3f, %.3f]" % (b["value"], b["lo"], b["hi"]) if b.get("lo") is not None else "%.3f" % b["value"])
    L = ["# The large side with in-frame pairs: numbers and marks (no verdict sentence)", "", "Made by analyze_large.py %s. Every band is value [2.5 %%, 97.5 %%] of 2,000 draws; the two sets of a pair use the same draw." % V["script_sha256"][:16], ""]
    rows = [[s, c.get("asked"), c.get("made"), c.get("unstable"), "%.3f" % c["in_frame_share_of_made"] if c.get("in_frame_share_of_made") is not None else "–", c.get("numbers_both_stable", "–"), c.get("numbers_both_in_frame", "–"),
             "%.3f" % c["pairs_in_frame_share_of_both_stable"] if c.get("pairs_in_frame_share_of_both_stable") is not None else "–", c.get("K_s_count", "–"), c.get("used", "–")] for s, c in V["counts"].items() if s != "a248"]
    c = V["counts"]["a248"]
    rows.append(["a248 (2.48x)", c.get("asked"), c.get("made"), c.get("unstable"), "%.3f" % c["in_frame_share_of_made"] if c.get("in_frame_share_of_made") is not None else "–", "–", "–", "–", "–", "–"])
    L += ["## Numbers made, in the frame, K_s", "", _md(["size", "asked", "made", "unstable", "in-frame share of the made", "both stable", "both in the frame", "share (both in the frame / both stable)", "K_s", "used"], rows), ""]
    if V.get("v_pair"):
        rows = []
        for s, d in V["v_pair"]["sizes"].items():
            k, al = d["in_K_s"], d["all_pairs"]
            rows.append([s, k["pairs"], k["commanded_equal"], k["executed_differs_in_some_step"], "%d of %d" % (k["steps_with_a_different_executed_action"], k["steps_total"]), "%.4f" % k["mean_share_of_steps_with_a_different_executed_action"],
                         al["pairs"], al["commanded_equal"], al["executed_differs_in_some_step"], "%.4f" % al["mean_share_of_steps_with_a_different_executed_action"]])
        L += ["## V-pair: the commanded actions of a pair are the same; the executed actions differ in some pairs (they stay in K_s: a limit of the result)", "",
              _md(["size", "pairs in K_s", "commanded equal", "pairs in K_s with a different executed action", "steps (K_s)", "share of steps (K_s)", "pairs made", "commanded equal", "pairs with a different executed action", "share of steps (all pairs)"], rows), ""]
    for arm in ARMS:
        rows = []
        for s in V["U"]:
            a = V["sizes"][s]["arms"].get(arm)
            if not a:
                continue
            rows.append([s, "%.3f" % V["sizes"][s]["d"], from_b(a["g_rel"]["arm"]), from_b(a["u_rel"]["arm"]), a["class_u_rel"], from_b(a["g_rel_one"]["arm"]), from_b(a["sets"]["large"]["g_roll"]["arm"]), from_b(a["sets"]["partner"]["g_roll"]["arm"]),
                         from_b(a["sets"]["large"]["P_roll"]["arm"]), from_b(a["sets"]["partner"]["P_roll"]["arm"]), from_b(a["sets"]["large"]["E1"]["arm"]), from_b(a["sets"]["partner"]["E1"]["arm"])])
        L += ["## %s (arm values; Real: g_rel 0, u_rel 0, P 1, E1 0; Enc->Dec: g 0)" % arm, "", _md(["size", "d", "g_rel", "u_rel", "class of u_rel", "one-step g_rel", "g large", "g 2.48x", "P_roll large", "P_roll 2.48x", "E1 large", "E1 2.48x"], rows), ""]
    rows = [[s, from_b((V["sizes"][s]["vneg"] or {}).get("u_ind")), "%.3f" % V["sizes"][s]["vneg"]["d_ind"] if V["sizes"][s]["vneg"]["d_ind"] is not None else "–", V["sizes"][s]["vneg"]["pass"], (V["sizes"][s]["pc_true"] or {}).get("class", "–"),
             from_b(((V["sizes"][s]["pc_true"] or {}).get("arm")))] for s in V["U"]]
    L += ["## V-neg (ind only), PC-true (u_rel, the mean of the seeds' renderer steps)", "", _md(["size", "u_ind", "d_ind", "V-neg pass", "PC-true class", "PC-true u_rel"], rows), ""]
    rows = [[s, sd, "%.4f" % v["g_2p48_in_the_pair_set"], "%.4f" % v["g_2p48_in_the_ninth_set"], "%+.4f" % v["difference_pair_minus_ninth"]] for s in V["U"] for sd, v in V["sizes"][s]["b2"]["per_seed"].items()]
    L += ["## B2 (all9-lr): g of the 2.48x set in the pair and in the ninth set (point values, seed values); limit %.2f, flagged when both seeds exceed it" % B2_LIMIT, "", _md(["size of the pair", "seed", "g pair set", "g ninth set", "pair minus ninth"], rows), ""]
    L += ["## Marks", "", _md(["name", "mark", "size", "detail"], [["H-large-toward", V["H-large-toward"]["mark"], V["H-large-toward"]["size"], ""], ["H-law-large", V["H-law-large"]["mark"], V["H-law-large"]["size"], "class %s, reads as %s" % (V["H-law-large"]["class"], V["H-law-large"]["reads_as"])],
                                                    ["V-pc", "kept" if V["V-pc"]["kept"] else str(V["V-pc"]["kept"]), V["V-pc"]["size"], "PC-true class %s" % V["V-pc"]["pc_true_class"]], ["U", ",".join(V["U"]) or "none", "", "class sizes %s" % (",".join(V["class_sizes"]) or "none")]]), ""]
    return "\n".join(L) + "\n"


def _md(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def figures(V, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(out_dir, exist_ok=True)
    colors = {"all9lr": "#3b6ea5", "all9": "#b5523b", "ind": "#6b6b6b"}
    for key, ylab, fname, lines in (("g_rel", "g_rel (pair)", "fig_large_g_rel.png", [0.0]), ("u_rel", "u_rel (pair)", "fig_large_u_rel.png", [0.0, 1 / 3, 2 / 3])):
        fig, ax = plt.subplots(figsize=(5.2, 3.6))
        for i, arm in enumerate(ARMS):
            xs, ys, lo, hi = [], [], [], []
            for s in V["U"]:
                a = V["sizes"][s]["arms"].get(arm)
                if a and a[key]["arm"]["value"] is not None:
                    xs.append(S.area(s) + 0.01 * (i - 1))
                    ys.append(a[key]["arm"]["value"])
                    lo.append(a[key]["arm"]["value"] - a[key]["arm"]["lo"])
                    hi.append(a[key]["arm"]["hi"] - a[key]["arm"]["value"])
            if xs:
                ax.errorbar(xs, ys, yerr=[lo, hi], fmt="o", color=colors[arm], label=arm, capsize=2)
        for v in lines:
            ax.axhline(v, color="#999999", lw=0.8, ls="--" if v else "-")
        ax.set_xlabel("cloth size (x the ind cloth)")
        ax.set_ylabel(ylab)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, fname), dpi=140)
        plt.close(fig)


def write_new(path, text):
    if os.path.exists(path):
        sys.exit("%s exists: an output is never overwritten" % path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


# ------------------------------------------------------------------ the 4.2x additions (design 5 R2, R4, R7, R8, R10, R11; 9.4; 9.10 G4)
THIRD = 1.0 / 3.0
NEW_SIZE = "a420"
OLD_D_SIZES = ("a265", "a280", "a320")           # only their d is in the new values (the d of 2026-11-25, Real pixels of the old episodes)


def far_of(d_by_size):
    """the farthest size of U': the largest d (point values). A tie goes to the old size: 4.2x is the farthest only when its d is GREATER (R10: when the d of 4.2x is not greater than that of 3.5x, 3.5x stays the farthest size and the
    2026-11-25 verdict stands)"""
    if not d_by_size:
        return None
    return max(d_by_size, key=lambda s: (d_by_size[s], 0 if s == NEW_SIZE else 1))


def r7_of(u_all9lr, u_pc, cls):
    """R7: u_rel(all9-lr) - u_rel(PC-true) of the two arm values (the mean over the seeds of the seed values); the sentence flag when the class of all9-lr is kept and the difference is over 1/3 (strict)"""
    diff = None if u_all9lr is None or u_pc is None else u_all9lr - u_pc
    return {"u_rel_all9lr": u_all9lr, "u_rel_pc_true": u_pc, "difference": diff, "limit": THIRD, "class_all9lr": cls, "flag": bool(cls == "kept" and diff is not None and diff > THIRD)}


def _finite(x):
    return x is not None and bool(np.isfinite(float(x)))


def r8_of(new_bands, old_bands):
    """R8: per seed the 95 % interval (lo, hi) of u_rel at the new size against that at the old size (3.5x). larger: in EVERY seed the lower end of the new size is above the upper end of the old one; smaller: in every seed the upper end
    of the new size is below the lower end of the old one (both strict); else cannot_tell. A seed on one side only or an end that is not finite: not_judged"""
    seeds = sorted(set(new_bands) | set(old_bands))
    if not seeds or set(new_bands) != set(old_bands) or not all(_finite(x) for s in seeds for x in (*new_bands[s], *old_bands[s])):
        return {"mark": "not_judged", "seeds": seeds}
    larger = all(new_bands[s][0] > old_bands[s][1] for s in seeds)
    smaller = all(new_bands[s][1] < old_bands[s][0] for s in seeds)
    return {"mark": "larger" if larger else ("smaller" if smaller else "cannot_tell"), "seeds": seeds, "new_intervals": {str(s): list(new_bands[s]) for s in seeds}, "old_intervals": {str(s): list(old_bands[s]) for s in seeds}}


def r11_of(labels, u_points):
    """R11: the run-checkpoints whose u_rel is below -1/3 (strict) and the sentence flag (one is enough)"""
    below = [lab for lab, u in zip(labels, u_points) if u is not None and np.isfinite(u) and u < -THIRD]
    return {"limit": -THIRD, "run_checkpoints_below": below, "flag": bool(below), "u_rel_points": {lab: u for lab, u in zip(labels, u_points)}}


def seed_bands(a):
    """{seed: (lo, hi)} of the u_rel of one arm result (arm_pair's res)"""
    return {int(sd): pair(b) for sd, b in a["u_rel"]["seeds"].items()}


def extend(V, c1_parts, old, second_dirs, c2c3=None, vgpu=None):
    """the 4.2x additions on the result of compute() (V is already cleaned); returns V"""
    new = V["sizes"].get(NEW_SIZE)
    V["verdict_2026_11_25"] = {k: old.get(k) for k in ("U", "farthest_size_of_U", "farthest_class_size", "H-large-toward", "H-law-large", "V-pc")} if old else None
    d_old = {s: old["sizes"][s]["d"] for s in OLD_D_SIZES + ("a350",) if old and s in old.get("sizes", {})}
    V["d_of_the_old_sizes_2026_11_25"] = d_old
    c1 = None
    got = c1_parts.first("pr350") if c1_parts is not None else None
    if got is not None:
        d350, Rs, Re = distance_of(got[0], "a350")
        res, _ = arm_pair(c1_parts, "all9lr", "a350", d350)
        _, a248_ref = second_round_refs(second_dirs) if second_dirs else (None, {})
        c1 = A.clean({"d": d350, "R_s": Rs, "R_2p48": Re, "all9lr": res, "b2": b2_of(c1_parts, "a350", a248_ref), "d_2026_11_25": d_old.get("a350"), "d_difference_c1_minus_2026_11_25": (d350 - d_old["a350"]) if "a350" in d_old else None,
                      "parts": sorted("%s_s%d_%s" % k for k in c1_parts.index)})
    V["c1_3p5"] = c1
    if vgpu is not None:
        V["r4"] = {"source": "C1 (vgpu_compare.py record, design 9.9 Q2)", "pass": vgpu.get("pass"), "conditions": {k: {"largest_difference": v.get("largest_difference"), "largest_cell": v.get("largest_cell"), "limit": v.get("limit"), "pass": v.get("pass")} for k, v in vgpu.get("conditions", {}).items()},
                   "inputs_checks": vgpu.get("inputs", {}).get("checks")}
    else:
        V["r4"] = None
    ok = bool(new is not None and c1 is not None and new["d"] is not None and c1["d"] is not None)
    d_by_size = {**{s: d for s, d in d_old.items() if s in OLD_D_SIZES}, "a350": c1["d"], NEW_SIZE: new["d"]} if ok else {}
    far = far_of(d_by_size)
    V["U_prime"] = sorted(d_by_size, key=S.area)
    V["d_of_U_prime"] = d_by_size
    V["farthest_size_of_U_prime"] = far
    V["class_sizes_prime"] = [NEW_SIZE] if (ok and NEW_SIZE in V["class_sizes"]) else []
    if ok and far != NEW_SIZE:
        reason = "the farthest size of U' is %s (d %.4f), not 4.2x (d %.4f): R10, the 2026-11-25 verdict stands" % (far, d_by_size[far], new["d"])
        V["H-large-toward"] = {"true_condition": False, "false_condition": False, "mark": "not_judged", "size": far, "reason": reason}
        V["H-law-large"] = {"mark": "not_judged", "size": None, "class": None, "reads_as": None, "reason": reason}
        V["V-pc"] = {"size": None, "pc_true_class": None, "kept": None}
    elif not ok and new is not None:
        reason = "the C1 part of the 3.5x pair is missing: U' cannot be formed"
        V["H-large-toward"] = {"true_condition": False, "false_condition": False, "mark": "not_judged", "size": None, "reason": reason}
        V["H-law-large"] = {"mark": "not_judged", "size": None, "class": None, "reads_as": None, "reason": reason}
        V["V-pc"] = {"size": None, "pc_true_class": None, "kept": None}
    if ok:
        a9 = new["arms"].get("all9lr")
        pc = new.get("pc_true") or {}
        V["r7"] = r7_of(a9["u_rel"]["arm"]["value"] if a9 else None, (pc.get("arm") or {}).get("value"), a9["class_u_rel"] if a9 else None)
        newb, oldb = (seed_bands(a9) if a9 else {}), seed_bands(c1["all9lr"]) if c1.get("all9lr") else {}
        V["r8"] = {**r8_of(newb, oldb), "episodes": {"a350": "the 2026-11-25 episodes of this machine, evaluated on a remote host (C1)", "a420": "made and evaluated on a remote host"},
                   "c2_numbers": {k: c2c3["c2"][k] for k in ("a_old_vs_first", "b_first_vs_second")} if c2c3 else None,
                   "old_2026_11_25_intervals_of_3p5": {sd: [b["lo"], b["hi"]] for sd, b in old["sizes"]["a350"]["arms"]["all9lr"]["u_rel"]["seeds"].items()} if old and "a350" in old.get("sizes", {}) else None}
        labs = sorted(a9["u_rel"]["labels"], key=lambda t: (int(t.split("_")[0][1:]), int(t.split("_e")[1]))) if a9 else []
        V["r11"] = r11_of(labs, [a9["u_rel"]["labels"][t]["value"] for t in labs]) if a9 else None
    else:
        V["r7"] = V["r8"] = V["r11"] = None
    return V


def compute42(parts, selection, final, second_dirs=None, c1_parts=None, old=None, vpair=None, c2c3=None, vgpu=None):
    V = compute(parts, selection, final, second_dirs, vpair=vpair)
    return extend(V, c1_parts, old, second_dirs, c2c3, vgpu)


def tables42(V):
    """the 4.2x section of the tables: U', the farthest size, d, the 3.5x pair of C1, R4, R7, R8, R11 (numbers and marks)"""
    from_b = lambda b: "–" if not isinstance(b, dict) or b.get("value") is None else ("%.3f [%.3f, %.3f]" % (b["value"], b["lo"], b["hi"]) if b.get("lo") is not None else "%.3f" % b["value"])
    fmt = lambda x: "–" if x is None else "%.4f" % x
    L = ["", "## The 4.2x additions (design 5 R2, R4, R7, R8, R10, R11; no verdict sentence)", "", _md(["name", "value"], [["U'", ",".join(V["U_prime"]) or "none"], ["d of U'", json.dumps({k: round(v, 4) for k, v in V["d_of_U_prime"].items()})],
                                                                                                           ["farthest size of U'", V["farthest_size_of_U_prime"]], ["class sizes (d >= 0.30 and V-neg passed)", ",".join(V["class_sizes_prime"]) or "none"]]), ""]
    c1 = V.get("c1_3p5")
    if c1:
        a = c1["all9lr"]
        L += ["### The 3.5x pair of C1 (the 2026-11-25 episodes evaluated on a remote host, all9-lr)", "", _md(["d (C1)", "d (2026-11-25)", "difference", "g_rel", "u_rel", "class of u_rel"],
                                                                                                             [[fmt(c1["d"]), fmt(c1["d_2026_11_25"]), fmt(c1["d_difference_c1_minus_2026_11_25"]), from_b(a["g_rel"]["arm"]), from_b(a["u_rel"]["arm"]), a["class_u_rel"]]]), ""]
    if V.get("r4"):
        L += ["### R4 / C1: the V-gpu record", "", _md(["condition", "largest difference", "cell", "limit", "pass"], [[k, v["largest_difference"], v["largest_cell"], v["limit"], v["pass"]] for k, v in V["r4"]["conditions"].items()]), "", "record pass: %s" % V["r4"]["pass"], ""]
    if V.get("r7"):
        r = V["r7"]
        L += ["### R7, R8, R11", "", _md(["name", "value"], [["R7 u_rel all9-lr / PC-true / difference", "%s / %s / %s" % (fmt(r["u_rel_all9lr"]), fmt(r["u_rel_pc_true"]), fmt(r["difference"]))], ["R7 flag (class kept and difference > 1/3)", r["flag"]],
                                                           ["R8 mark (4.2x against 3.5x, per seed, strict)", V["r8"]["mark"]], ["R8 intervals 4.2x", json.dumps(V["r8"].get("new_intervals"))], ["R8 intervals 3.5x (C1)", json.dumps(V["r8"].get("old_intervals"))],
                                                           ["R11 run-checkpoints with u_rel < -1/3", ",".join(V["r11"]["run_checkpoints_below"]) or "none"], ["R11 flag", V["r11"]["flag"]]]), ""]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--eval_dir", default=EVAL_DIR)
    ap.add_argument("--c1_dir", default=C1_DIR, help="the C1 parts of the old 3.5x pair (all9-lr) on a remote host")
    ap.add_argument("--selection", default=os.path.join(VALUES, "selection.json"))
    ap.add_argument("--final_pairs", default=os.path.join(VALUES, "final_pairs.json"))
    ap.add_argument("--vpair", default=os.path.join(VALUES, "vpair.json"), help="vpair.json of ls_select.py (the V-pair numbers of K_s go into the values and the tables); '' leaves them out")
    ap.add_argument("--second_dirs", default=",".join(SECOND_DIRS))
    ap.add_argument("--old_values", default=OLD_VALUES, help="values_large_2/large_values.json of 2026-11-25 (read only)")
    ap.add_argument("--vgpu", default=VGPU, help="the V-gpu record of vgpu_compare.py ('' leaves R4 out)")
    ap.add_argument("--c2c3", default=C2C3, help="c2_c3.json of compare_machines.py ('' leaves the C2 numbers out)")
    ap.add_argument("--out_dir", default=OUT_DIR)
    ap.add_argument("--no_figures", action="store_true")
    ap.add_argument("--name", default="large42_values")
    a = ap.parse_args()
    t0 = time.time()
    final = json.load(open(a.final_pairs))
    parts = LargeParts(a.eval_dir)
    if not parts.index and final.get("final_sizes"):
        sys.exit("no part_<arm>_s<seed>_pr<size number>.npz in %s" % a.eval_dir)
    c1_parts = LargeParts(a.c1_dir) if os.path.isdir(a.c1_dir) else None
    vp = json.load(open(a.vpair)) if a.vpair and os.path.exists(a.vpair) else None
    old = json.load(open(a.old_values)) if os.path.exists(a.old_values) else None
    vg = json.load(open(a.vgpu)) if a.vgpu and os.path.exists(a.vgpu) else None
    cc = json.load(open(a.c2c3)) if a.c2c3 and os.path.exists(a.c2c3) else None
    V = compute42(parts, json.load(open(a.selection)), final, [d for d in a.second_dirs.split(",") if d], c1_parts=c1_parts, old=old, vpair=vp, c2c3=cc, vgpu=vg)
    V["made_by"] = "analyze_large42.py"
    V["script_sha256"] = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
    V["inputs"]["selection_sha256"], V["inputs"]["final_pairs_sha256"] = (hashlib.sha256(open(p, "rb").read()).hexdigest() for p in (a.selection, a.final_pairs))
    V["inputs"]["c1_parts"] = {"%s_s%d_%s" % k: hashlib.sha256(open(f, "rb").read()).hexdigest()[:16] for k, f in sorted(c1_parts.index.items())} if c1_parts else None
    for key, path in (("old_values_sha256", a.old_values), ("vgpu_record_sha256", a.vgpu), ("c2c3_sha256", a.c2c3), ("vpair_sha256", a.vpair)):
        V["inputs"][key] = hashlib.sha256(open(path, "rb").read()).hexdigest() if path and os.path.exists(path) else None
    write_new(os.path.join(a.out_dir, a.name + ".json"), json.dumps(V, indent=1, sort_keys=True, allow_nan=False))
    write_new(os.path.join(a.out_dir, "tables_large42.md"), tables(V) + tables42(V))
    if not a.no_figures and parts.index:
        figures(V, os.path.join(a.out_dir, "figures_large"))
    write_new(os.path.join(a.out_dir, "large42_run.json"), json.dumps({"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seconds": round(time.time() - t0, 1), "python": sys.version.split()[0], "numpy": np.__version__, "device": "cpu"}, indent=1))
    print("wrote", os.path.join(a.out_dir, a.name + ".json"), "(%d parts, %d C1 parts, %.0f s); checks:" % (len(parts.index), len(c1_parts.index) if c1_parts else 0, time.time() - t0), json.dumps(V["checks"]), "U", V["U"], "U'", V["U_prime"], "far", V["farthest_size_of_U_prime"])


if __name__ == "__main__":
    main()
