"""analyze_n3.py: the values of the second round of the size conservation law test (design results/lab/design/20261124_size_law_next/design.md 5-9, request N4; Coder 2026-11-24). CPU, numpy.
A new, self-contained file: the first round's analyze_law.py is closed on the arms of the first round (its part-name table). The measure kernel is n3_stats.py (the first round's definitions, checked against law.json by a0_all9.py),
the decision rules are n4_core.py (pure functions, hand-tested). Nothing is written but the three outputs below (an existing output is never overwritten); the inputs are only read.
Numbers and marks (true / false / undetermined, kept / partial / clamped, filled / partial / not_filled); the sentences of the verdict are the Designer's.

Inputs (evaluation parts `part_<arm>_s<seed>_<cond>.npz`, searched in the folders given by --eval_dirs in this order, the first file of a name wins):
  the first round  runs/lab/size_law/eval/        all9 ln1 ln3 ln1s4 bn1 bn1s4 bn3 (seeds 1, 2; epochs 26-30), ind ln1 (seeds 0-2; 10, 15), ends2 ln1 nine (seeds 1, 2; 15, 26-30)
  the second round runs/lab/size_law/eval_n/      all9lr ln1 ln3 ln1s4 bn1 bn1s4 bn3 lg1 lg1s4 nine, all9 lg1, ind lg1, ends2k400 ends2lr ends2k100 nine
  the explicit-state model runs/lab/size_law/pc/eval/   pctrue pcread (seeds 0, 1; labels e16000, e20000) ln1 bn1 lg1, pcread nine_sigma
Output (--out_dir, default results/lab/size_law/values_n): n_values.json (every number with its band: value, lo, hi, nan_draws), tables_n.md, figures_n/*.png (--no_figures: none), n_run.json (time, versions).
usage: python analyze_n3.py [--eval_dirs d1,d2,d3] [--out_dir D] [--final_large values/final_large.json] [--no_figures] [--only A,C,D]
The selftest is test_n4.py (hand inputs through the same functions).
"""
import argparse
import glob
import hashlib
import json
import math
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import n3_stats as S  # noqa: E402
import n4_core as C  # noqa: E402

ROOT = os.environ.get("DINO_WORK", "<ROOT>")
SIZE_LAW = os.path.join(ROOT, "runs/lab/size_law")
DEFAULT_DIRS = [os.path.join(SIZE_LAW, "eval"), os.path.join(SIZE_LAW, "eval_n"), os.path.join(SIZE_LAW, "pc/eval")]
PART_RE = re.compile(r"^part_([A-Za-z0-9]+)_s(\d+)_([A-Za-z0-9_]+)\.npz$")
SMALL = ["a020", "a015", "a010"]                       # near to far
BASE = ["a026", "ind", "a248"]
MIDDLE = ["a040", "a060", "a080", "ind", "a125", "a160", "a200"]
FILL_SIZES = ["a060", "a080", "ind"]                   # the sizes of the H-fill verdicts
NEAR_END = {"a040": "a026", "a060": "ind", "a080": "ind", "a125": "ind", "a160": "a248", "a200": "a248"}     # design 7: the nearest training size by the name's area
END_COND = {"ln1": "bn1", "lg1": "bn1", "ln3": "bn3", "ln1s4": "bn1s4", "lg1s4": "bn1s4"}
KIND = {"ln1": "n1", "lg1": "n1", "bn1": "n1", "ln1s4": "n1", "lg1s4": "n1", "bn1s4": "n1", "ln3": "n3", "bn3": "n3", "nine": "old", "nine_sigma": "old"}
EXPECT = {"all9lr": ((1, 2), tuple(range(26, 31))), "all9": ((1, 2), tuple(range(26, 31))), "ends2k400": ((1, 2), tuple(range(26, 31))), "ends2lr": ((1, 2), tuple(range(26, 31))), "ends2k100": ((1, 2), tuple(range(26, 31)))}
fl = S.fl


def area(size):
    return S.area(size)


def epoch_of(label):
    return int(re.search(r"_e(\d+)$", label).group(1))


def bnd(v):
    return S.band(v)


def pair(b):
    """(lo, hi) of a band dict; None where missing"""
    return (b["lo"], b["hi"])


# ---------------------------------------------------------------------------------------------------------------------------- the parts
class Parts:
    def __init__(self, dirs):
        self.index, self.dups, self.cache, self._R = {}, [], {}, {}
        for d in dirs:
            for f in sorted(glob.glob(os.path.join(d, "part_*.npz"))):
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

    def has(self, arm, cond):
        return len(self.seeds(arm, cond)) > 0

    def sizes_of(self, arm, cond):
        for sd in self.seeds(arm, cond):
            got = self.get(arm, sd, cond)
            if got:
                return list(got[1].get("sizes", []))
        return []

    def R(self, size, kind, start=0):
        """the Real cloth pixels summed over the steps (1..12; start 4: 5..12) and averaged over the episodes, a point value; read from the first part that has the size in this kind"""
        key = (size, kind, start)
        if key not in self._R:
            conds = {"n1": ("ln1", "bn1", "lg1"), "n3": ("ln3", "bn3"), "old": ("nine",)}[kind]
            val = None
            for cond in conds:
                for k in sorted(self.index):
                    if k[2] != cond:
                        continue
                    got = self.get(*k)
                    if got and ("%s/px/real" % size) in got[0]:
                        val = S.R_of(got[0], size, S.ROLL if start == 0 else S.S4)
                        break
                if val is not None:
                    break
            self._R[key] = val
        return self._R[key]

    def dist(self, size, edge, kind, start=0):
        a, b = self.R(size, kind, start), self.R(edge, kind, start)
        return S.distance(a, b) if a is not None and b is not None else float("nan")


def side_of(size):
    a = area(size)
    return ("small", +1.0, "a026") if a < 0.26 else (("large", -1.0, "a248") if a > 2.48 else ("inside", None, None))


def block(P, arm, cond, size, sgn, start):
    """{seed: {epoch: the draws of label_draws}} of one arm, condition and size"""
    out = {}
    for sd in P.seeds(arm, cond):
        got = P.get(arm, sd, cond)
        if got is None or ("%s/px/real" % size) not in got[0]:
            continue
        z, meta = got
        out[sd] = {}
        for label in sorted(meta["models"], key=epoch_of):
            if ("%s/px/%s" % (size, label)) in z:
                out[sd][epoch_of(label)] = S.label_draws(z, size, label, sgn, start)
    return out


def seed_mean(blk, f):
    """{seed: the draw-by-draw mean over the epochs of f(label draws)}"""
    return {sd: S.mean_draws([f(v) for _, v in sorted(ep.items())]) for sd, ep in blk.items() if ep}


def points(blk, f):
    """{seed: [f(label draws)[0] for the epochs in order]}"""
    return {sd: [float(f(v)[0]) for _, v in sorted(ep.items())] for sd, ep in blk.items()}


def class_of_u(u_by_seed_epoch, seed_u):
    """u_by_seed_epoch {seed: {epoch: draws}}, seed_u {seed: draws} -> class (u of the run-checkpoints, the seeds' bands)"""
    vals = [float(d[0]) for sd in sorted(u_by_seed_epoch) for _, d in sorted(u_by_seed_epoch[sd].items())]
    bands = [pair(bnd(seed_u[sd])) for sd in sorted(seed_u)]
    return C.classify_u([fl(v) for v in vals], bands)


# ---------------------------------------------------------------------------------------------------------------------------- A and B
def measure_block(P, arm, cond, size, sgn, edge_size):
    """one (arm, condition, size) of the ladder: the draws, d, and the end-size block for g_rel. cond in ln1, ln3, ln1s4, lg1, lg1s4"""
    start = 4 if cond.endswith("s4") else 0
    kind = KIND[cond]
    d = P.dist(size, edge_size, kind, start)
    blk = block(P, arm, cond, size, sgn, start)
    end = block(P, arm, END_COND[cond], edge_size, sgn, start)
    return {"cond": cond, "size": size, "sgn": sgn, "edge": edge_size, "start": start, "d": d, "blk": blk, "end": end}


def ab_row(m):
    """the numbers of one measure_block as bands (json) and the draws needed later"""
    blk, end, d = m["blk"], m["end"], m["d"]
    u = {sd: {ep: S.div(v["g_roll"], d) for ep, v in e.items()} for sd, e in blk.items()}
    rel = {sd: {ep: v["g_roll"] - end[sd][ep]["g_roll"] for ep, v in e.items() if sd in end and ep in end[sd]} for sd, e in blk.items()}
    urel = {sd: {ep: S.div(r, d) for ep, r in e.items()} for sd, e in rel.items()}
    seed = {"g_roll": seed_mean(blk, lambda v: v["g_roll"])}
    seed["u_edge"] = {sd: S.div(g, d) for sd, g in seed["g_roll"].items()}
    seed["g_rel"] = {sd: S.mean_draws([x for _, x in sorted(e.items())]) for sd, e in rel.items() if e}
    seed["u_rel"] = {sd: S.div(g, d) for sd, g in seed["g_rel"].items()}
    if m["start"] == 0:
        seed["g_one"] = seed_mean(blk, lambda v: v["g_one"])
        seed["E1"] = seed_mean(blk, lambda v: v["E1"])
    return {"u": u, "rel": rel, "urel": urel, "seed": seed}


def row_json(m, r):
    out = {"size": m["size"], "sgn": m["sgn"], "edge": m["edge"], "d": fl(m["d"]), "start_step": m["start"], "labels": {}, "seeds": {}, "arm": {}}
    for sd in sorted(m["blk"]):
        for ep, v in sorted(m["blk"][sd].items()):
            lab = "s%d_e%d" % (sd, ep)
            e = {"g_roll": bnd(v["g_roll"]), "u_edge": bnd(r["u"][sd][ep]), "P_roll": bnd(v["P_roll"]), "PE_roll": bnd(v["PE_roll"])}
            if ep in r["rel"].get(sd, {}):
                e["g_rel"], e["u_rel"] = bnd(r["rel"][sd][ep]), bnd(r["urel"][sd][ep])
            if "g_one" in v:
                e.update({"g_one": bnd(v["g_one"]), "P_1": bnd(v["P_1"]), "E1": bnd(v["E1"])})
            out["labels"][lab] = e
    for sd in sorted(r["seed"]["g_roll"]):
        out["seeds"][str(sd)] = {k: bnd(r["seed"][k][sd]) for k in r["seed"] if sd in r["seed"][k]}
    for k in r["seed"]:
        if r["seed"][k]:
            out["arm"][k] = bnd(S.mean_draws(list(r["seed"][k].values())))
    return out


def classes_of(m, r):
    """class by u_edge and by u_rel of one measure_block"""
    ce = class_of_u(r["u"], r["seed"]["u_edge"]) if r["u"] else "undetermined"
    cr = class_of_u(r["urel"], r["seed"]["u_rel"]) if r["urel"] and r["seed"]["u_rel"] else "undetermined"
    return {"u_edge": ce, "u_rel": cr}


def ab_arm(P, arm, conds_small=("ln1", "ln3", "ln1s4"), conds_large=("lg1", "lg1s4")):
    """every out-of-range size of an arm: rows, classes, point values for F_out"""
    res = {"rows": {}, "classes": {}, "points": {}, "_draws": {}}
    for cond in conds_small + conds_large:
        side_sizes = SMALL if cond in conds_small else [s for s in P.sizes_of(arm, cond)]
        for size in side_sizes:
            if not P.has(arm, cond) or size not in P.sizes_of(arm, cond):
                continue
            side, sgn, edge = side_of(size)
            if side == "inside":
                continue
            m = measure_block(P, arm, cond, size, sgn, edge)
            r = ab_row(m)
            res["rows"].setdefault(cond, {})[size] = row_json(m, r)
            res["classes"].setdefault(cond, {})[size] = classes_of(m, r)
            res["points"].setdefault(cond, {})[size] = {"g_roll": points(m["blk"], lambda v: v["g_roll"]), "g_rel": {sd: [float(x[0]) for _, x in sorted(e.items())] for sd, e in r["rel"].items()}}
            res["_draws"].setdefault(cond, {})[size] = (m, r)
    return res


def vneg(P, sizes_by_cond):
    """V-neg: the ind-only rollout u_edge of a size, mean of the seeds (end = ind). sizes_by_cond {cond: [sizes]} with cond ln1 (small) or lg1 (large)"""
    out = {}
    for cond, sizes in sizes_by_cond.items():
        for size in sizes:
            side, sgn, _ = side_of(size)
            if not P.has("ind", cond) or size not in P.sizes_of("ind", cond):
                out[size] = {"u_ind": None, "pass": None}
                continue
            d = P.dist(size, "ind", "n1", 0)
            blk = block(P, "ind", cond, size, sgn, 0)
            sd_vals = seed_mean(blk, lambda v: v["g_roll"])
            u = S.mean_draws([S.div(g, d) for g in sd_vals.values()]) if sd_vals else None
            val = None if u is None else fl(u[0])
            out[size] = {"u_ind": None if u is None else bnd(u), "d_ind": fl(d), "seeds": sorted(sd_vals), "pass": C.vneg_pass(val)}
    return out


def f_out_table(res_new, res_old):
    """F_out of every out-of-range size (n1, start 0) for the two models and the two measures (g, g_rel), q_out = F_out(new) / F_out(old), and the standard deviation of u_edge over the epochs inside a seed (mean of the seeds, n - 1 in the divisor)"""
    table = {}
    for cond in ("ln1", "lg1"):
        for size in res_new["points"].get(cond, {}):
            t = {}
            for meas in ("g_roll", "g_rel"):
                fn, pn = C.f_out(res_new["points"][cond][size][meas])
                have_old = size in res_old["points"].get(cond, {})
                fo, po = C.f_out(res_old["points"][cond][size][meas]) if have_old else (None, {})
                q = C.q_out(fn, fo)
                t[meas] = {"F_out_new": fl(fn) if fn is not None else None, "F_out_old": fl(fo) if fo is not None else None, "per_seed_new": {k: fl(v) for k, v in pn.items()},
                           "per_seed_old": {k: fl(v) for k, v in po.items()}, "q_out": fl(q) if q is not None else None}
            for tag, res in (("new", res_new), ("old", res_old)):
                if size in res["_draws"].get(cond, {}):
                    m, r = res["_draws"][cond][size]
                    per = {str(sd): float(np.std([float(x[0]) for _, x in sorted(e.items())], ddof=1)) for sd, e in sorted(r["u"].items()) if len(e) > 1}
                    t["u_edge_sd_per_seed_" + tag] = {k: fl(v) for k, v in per.items()}
                    t["u_edge_sd_within_seed_" + tag] = fl(float(np.mean(list(per.values())))) if per else None
            table[size] = t
    return table


# ---------------------------------------------------------------------------------------------------------------------------- A and B: the hypotheses
def chosen(cls, cond, size):
    return cls.get(cond, {}).get(size, {"u_edge": "undetermined", "u_rel": "undetermined"})


def hypotheses_ab(P, new, old, vn, large_sizes):
    """H-law, H-range, H-motion (design 9.2, 9.4 R2), H-swing, H-large-toward from the all9-lr rows"""
    out = {"sides": {}}
    sides = {"small": {"main": "ln1", "s4": "ln1s4", "n3": "ln3", "sizes": [s for s in SMALL if s in new["rows"].get("ln1", {})]},
             "large": {"main": "lg1", "s4": "lg1s4", "n3": None, "sizes": [s for s in large_sizes if s in new["rows"].get("lg1", {})]}}
    law, rng_in, motion_all, motion_vneg = {}, {}, {}, {}
    for side, cfg in sides.items():
        main_rows = new["rows"].get(cfg["main"], {})
        used = []
        for s in cfg["sizes"]:
            ok = vn.get(s, {}).get("pass") is True
            if side == "large":
                ok = C.large_usable(main_rows[s]["d"], vn.get(s, {}).get("pass"))
            if ok:
                used.append(s)
        d_of = {s: main_rows[s]["d"] for s in cfg["sizes"]}
        info = {"sizes": cfg["sizes"], "vneg_pass": {s: vn.get(s, {}).get("pass") for s in cfg["sizes"]}, "used": used, "d": d_of}
        if used:
            far = max(used, key=lambda s: d_of[s] if d_of[s] is not None else -1)
            near = min(used, key=lambda s: d_of[s] if d_of[s] is not None else 1e9)
            info.update({"farthest": far, "nearest": near})
            has_n3 = bool(cfg["n3"]) and far in new["rows"].get(cfg["n3"], {})
            conds = {"ln1": cfg["main"], "ln1s4": cfg["s4"]}
            if has_n3:
                conds["ln3"] = cfg["n3"]
            by_edge = {k: chosen(new["classes"], c, far)["u_edge"] for k, c in conds.items()}
            by_rel = {k: chosen(new["classes"], c, far)["u_rel"] for k, c in conds.items()}
            used_cls, stage = C.side_classes(by_edge["ln1"], by_edge, by_rel)
            info.update({"classes_u_edge": by_edge, "classes_u_rel": by_rel, "stage": stage, "classes_used": used_cls, "has_n3": has_n3})
            law[side] = {"classes": {"ln1": used_cls["ln1"], "ln3": used_cls.get("ln3"), "ln1s4": used_cls["ln1s4"]}, "has_n3": has_n3, "stage": stage}
            if len(used) >= 2:
                rng_in[side] = {"g_far": {str(sd): fl(new["_draws"][cfg["main"]][far][1]["seed"]["g_roll"][sd][0]) for sd in new["_draws"][cfg["main"]][far][1]["seed"]["g_roll"]},
                                "g_near": {str(sd): fl(new["_draws"][cfg["main"]][near][1]["seed"]["g_roll"][sd][0]) for sd in new["_draws"][cfg["main"]][near][1]["seed"]["g_roll"]}, "far_class": used_cls["ln1"]}
        out["sides"][side] = info
        for s in cfg["sizes"]:
            e1 = {str(sd): fl(new["_draws"][cfg["main"]][s][1]["seed"]["E1"][sd][0]) for sd in new["_draws"][cfg["main"]][s][1]["seed"].get("E1", {})}
            motion_all[s] = e1
            if s in used:
                motion_vneg[s] = e1
    out["H-law"] = C.h_law(law)
    out["H-range"] = C.h_range(rng_in, out["H-law"]["true_condition"])
    out["H-motion"] = C.h_motion(motion_all)
    out["H-motion"]["variant_vneg_pass_sizes_only"] = C.h_motion(motion_vneg)
    out["verdict_stage"] = {side: law[side]["stage"] for side in law}
    return out


def h_large_toward_block(new, old, ind_large):
    """H-large-toward at the farthest chosen large size; the same g_rel of all9 (constant learning rate) and the ind-only g are written next to it"""
    rows = new["rows"].get("lg1", {})
    if not rows:
        return {"mark": "not_judged", "note": "no large side"}
    far = max(rows, key=lambda s: rows[s]["d"] if rows[s]["d"] is not None else -1)
    m, r = new["_draws"]["lg1"][far]
    vals = [float(x[0]) for sd in sorted(r["rel"]) for _, x in sorted(r["rel"][sd].items())]
    bands = [pair(bnd(r["seed"]["g_rel"][sd])) for sd in sorted(r["seed"]["g_rel"])]
    res = C.h_large_toward([fl(v) for v in vals], bands)
    res.update({"size": far, "d": rows[far]["d"], "g_rel_values": [fl(v) for v in vals], "g_rel_seed_bands": bands})
    if far in old["_draws"].get("lg1", {}):
        mo, ro = old["_draws"]["lg1"][far]
        res["all9_g_rel_seed_values"] = {str(sd): bnd(ro["seed"]["g_rel"][sd]) for sd in ro["seed"]["g_rel"]}
    if ind_large:
        res["ind_only_g"] = ind_large.get(far)
    return res


# ---------------------------------------------------------------------------------------------------------------------------- V-trained
def measure_row(blk):
    """P_roll, P_1, E1 of every label and seed (bands) of one block (the sign does not matter for these)"""
    out = {"labels": {}, "seeds": {}}
    for sd in sorted(blk):
        for ep, v in sorted(blk[sd].items()):
            out["labels"]["s%d_e%d" % (sd, ep)] = {k: bnd(v[k]) for k in ("P_roll", "P_1", "E1") if k in v}
        out["seeds"][str(sd)] = {k: bnd(S.mean_draws([v[k] for _, v in sorted(blk[sd].items()) if 26 <= _ <= 30] or [np.full(S.DRAWS + 1, np.nan)])) for k in ("P_roll", "P_1", "E1") if blk[sd] and k in next(iter(blk[sd].values()))}
    return out


def vtrained(P):
    out = {"bn1": {}, "nine": {}}
    for arm in ("all9lr", "all9"):
        for size in BASE:
            if P.has(arm, "bn1") and size in P.sizes_of(arm, "bn1"):
                out["bn1"].setdefault(arm, {})[size] = measure_row(block(P, arm, "bn1", size, +1.0, 0))
    for arm in ("ends2k400", "ends2lr", "ends2k100", "ends2", "all9lr"):
        for size in ("a026", "a248"):
            if P.has(arm, "nine") and size in P.sizes_of(arm, "nine"):
                out["nine"].setdefault(arm, {})[size] = measure_row(block(P, arm, "nine", size, +1.0, 0))
    return out


# ---------------------------------------------------------------------------------------------------------------------------- C
EP30 = tuple(range(26, 31))


def e_blocks(P, arm, size):
    """{seed: {epoch: draws}} of the label values of one nine-size test set: L_roll = ln(P_roll / PE_roll) (sgn +1), L_one, E1, e = |L_roll|; only the epochs 26-30"""
    blk = block(P, arm, "nine", size, +1.0, 0)
    out = {}
    for sd, e in blk.items():
        out[sd] = {ep: {"L_roll": v["g_roll"], "L_one": v["g_one"], "e": np.abs(v["g_roll"]), "E1": v["E1"], "P_roll": v["P_roll"], "PE_roll": v["PE_roll"]} for ep, v in e.items() if ep in EP30}
    return {sd: e for sd, e in out.items() if e}


def c_arm(P, arm):
    """e, class, signed L, u_end, one step, E1 of the seven middle sizes of one arm (nine part)"""
    res = {}
    for size in MIDDLE:
        if not P.has(arm, "nine") or size not in P.sizes_of(arm, "nine"):
            continue
        eb = e_blocks(P, arm, size)
        if not eb:
            continue
        seed = {k: {sd: S.mean_draws([v[k] for _, v in sorted(e.items())]) for sd, e in eb.items()} for k in ("e", "L_roll", "L_one", "E1")}
        vals = [float(v["e"][0]) for sd in sorted(eb) for _, v in sorted(eb[sd].items())]
        bands = [pair(bnd(seed["e"][sd])) for sd in sorted(seed["e"])]
        row = {"labels": {"s%d_e%d" % (sd, ep): {"e": bnd(v["e"]), "L_roll": bnd(v["L_roll"]), "L_one": bnd(v["L_one"]), "E1": bnd(v["E1"])} for sd in sorted(eb) for ep, v in sorted(eb[sd].items())},
               "seeds": {str(sd): {k: bnd(seed[k][sd]) for k in seed} for sd in sorted(seed["e"])}, "class": C.classify_e([fl(v) for v in vals], bands), "e_points": [fl(v) for v in vals]}
        end = NEAR_END.get(size)
        if end:
            d_end = P.dist(size, end, "old", 0)
            toward = +1.0 if area(end) > area(size) else -1.0              # toward a larger end = drawn larger than Enc->Dec (L > 0)
            row["end"], row["d_end"] = end, fl(d_end)
            row["u_end"] = {str(sd): bnd(S.div(toward * seed["L_roll"][sd], d_end)) for sd in sorted(seed["L_roll"])}
            row["u_end_one"] = {str(sd): bnd(S.div(toward * seed["L_one"][sd], d_end)) for sd in sorted(seed["L_one"])}
        row["_seed_e"] = seed["e"]
        res[size] = row
    return res


def c_analysis(P):
    arms = {a: c_arm(P, a) for a in ("ends2lr", "ends2k100", "ends2k400", "all9lr", "ends2")}
    out = {"arms": {a: {s: {k: v for k, v in r.items() if k != "_seed_e"} for s, r in rows.items()} for a, rows in arms.items()}, "delta_e": {}, "c": {}, "increase_over_dose0": {}, "ends2_vs_ends2lr": {},
           "notes": {"u_end_ends2lr": "1.00 배를 학습하지 않은 arm 이라 가까운 학습 크기 쪽이라는 뜻이 없고 dose 사이의 견줌으로만 읽는다 (설계 9.5 의 선택 6)."}}
    zero = arms["ends2lr"]
    for arm in ("ends2k100", "ends2k400", "all9lr"):
        for size, r in arms[arm].items():
            if size not in zero:
                continue
            de = {str(sd): bnd(zero[size]["_seed_e"][sd] - r["_seed_e"][sd]) for sd in r["_seed_e"] if sd in zero[size]["_seed_e"]}
            out["delta_e"].setdefault(arm, {})[size] = de
            e0 = {sd: float(zero[size]["_seed_e"][sd][0]) for sd in zero[size]["_seed_e"]}
            if e0 and all(v >= C.E_NOT_FILLED for v in e0.values()):
                out["c"].setdefault(arm, {})[size] = {str(sd): bnd(1.0 - r["_seed_e"][sd] / zero[size]["_seed_e"][sd]) for sd in r["_seed_e"] if sd in e0}
            else:
                out["c"].setdefault(arm, {})[size] = None
            if size in ("a125", "a160", "a200"):
                inc = {str(sd): fl(float(r["_seed_e"][sd][0]) - float(zero[size]["_seed_e"][sd][0])) for sd in r["_seed_e"] if sd in zero[size]["_seed_e"]}
                out["increase_over_dose0"].setdefault(arm, {})[size] = {"per_seed": inc, "both_seeds_above_0.05": bool(inc and all(v is not None and v > 0.05 for v in inc.values()))}
    for size, r in arms["ends2"].items():
        if size in zero:
            out["ends2_vs_ends2lr"][size] = {str(sd): bnd(zero[size]["_seed_e"][sd] - r["_seed_e"][sd]) for sd in r["_seed_e"] if sd in zero[size]["_seed_e"]}
    # V-fill-ref, V-zero, H-fill
    fill_ref = {s: C.v_fill_ref(arms["all9lr"][s]["class"]) if s in arms["all9lr"] else None for s in FILL_SIZES}
    out["V-fill-ref"] = fill_ref
    out["V-zero"], out["H-fill"] = {}, {}
    for arm, name in (("ends2k400", "H-fill-400"), ("ends2k100", "H-fill-100")):
        used = {}
        out["V-zero"][arm] = {}
        for s in FILL_SIZES:
            if s not in arms[arm] or s not in zero:
                out["V-zero"][arm][s] = None
                continue
            bands = [pair(out["delta_e"][arm][s][sd]) for sd in sorted(out["delta_e"][arm][s])] if s in out["delta_e"].get(arm, {}) else []
            vz = C.v_zero(zero[s]["class"], bands)
            out["V-zero"][arm][s] = vz
            if fill_ref.get(s) is True and vz["pass"]:
                used[s] = arms[arm][s]["class"]
        out["H-fill"][name] = C.h_fill(used)
    return out


# ---------------------------------------------------------------------------------------------------------------------------- D
def sigma_ratio(P, cond, sizes, seeds=(0, 1)):
    """sigma-hat / sigma of the first frame (the fixed readout) of PC-read: per size and seed the mean over the episodes (a band with the size's draws), the standard deviation over the episodes"""
    out = {}
    for size in sizes:
        for sd in seeds:
            got = P.get("pcread", sd, cond)
            if got is None or ("%s/sigma_hat" % size) not in got[0]:
                continue
            sh = np.asarray(got[0]["%s/sigma_hat" % size])[:, 0]
            st = np.asarray(got[0]["%s/sigma_true" % size])
            st = st[:, 0] if st.ndim == 2 else st
            ratio = sh / st
            W = S.weights(len(ratio), size)
            # sigma-hat is read from the decoded real frame 0 by the fixed readout, so it must be the same in the two renderer steps of a seed (design 9.5, choice 9): the sigma every label of the part used at frame 0, against sigma_hat
            given = []
            for k in sorted(got[0]):
                if k.startswith("%s/sigma_given/" % size):
                    g = np.asarray(got[0][k])
                    given.append(g[:, 0] if g.ndim == 2 else g)
            same = {"labels": len(given), "max_abs_diff_given_vs_hat": fl(max(float(np.max(np.abs(g - sh))) for g in given)) if given else None,
                    "max_abs_diff_between_labels": fl(max(float(np.max(np.abs(g1 - g2))) for g1 in given for g2 in given)) if len(given) > 1 else (0.0 if given else None)}
            out.setdefault(size, {})[str(sd)] = {"mean": bnd((W @ ratio) / W.sum(1)), "std_over_episodes": fl(float(np.std(ratio, ddof=1))) if len(ratio) > 1 else None, "n": int(len(ratio)), "sigma_hat_same_in_the_renderer_steps": same}
    return out


def d_analysis(P, hyp):
    out = {"classes": {}, "v_pc_in": {}, "sigma": {}, "points": {}}
    used = {side: hyp["sides"][side]["used"] for side in hyp["sides"]}
    sizes = {"ln1": [s for s in SMALL], "lg1": P.sizes_of("pctrue", "lg1")}
    for variant in ("pctrue", "pcread"):
        for cond, side in (("ln1", "small"), ("lg1", "large")):
            for size in sizes[cond]:
                if not P.has(variant, cond) or size not in P.sizes_of(variant, cond):
                    continue
                sd_, sgn, edge = side_of(size)
                m = measure_block(P, variant, cond, size, sgn, edge)
                u = {sd: {ep: S.div(v["g_roll"], m["d"]) for ep, v in e.items()} for sd, e in m["blk"].items()}
                seed_u = {sd: S.mean_draws(list(e.values())) for sd, e in u.items() if e}        # the two renderer steps, the same draws
                vals = [float(x[0]) for sd in sorted(u) for _, x in sorted(u[sd].items())]
                bands = [pair(bnd(seed_u[sd])) for sd in sorted(seed_u)]
                out["classes"].setdefault(variant, {})[size] = {"class": C.classify_pc([fl(v) for v in vals], bands), "u_edge_points": [fl(v) for v in vals], "seed_bands": bands, "d": fl(m["d"]),
                                                                "u_edge_seed": {str(sd): bnd(seed_u[sd]) for sd in sorted(seed_u)}, "used_by_AB": size in used.get(sd_, [])}
        for size in BASE:
            if not P.has(variant, "bn1") or size not in P.sizes_of(variant, "bn1"):
                continue
            blk = block(P, variant, "bn1", size, +1.0, 0)
            labs = {"s%d_e%d" % (sd, ep): {"abs_g_roll": fl(abs(float(v["g_roll"][0]))), "E1": fl(float(v["E1"][0]))} for sd in sorted(blk) for ep, v in sorted(blk[sd].items())}
            out["v_pc_in"].setdefault(variant, {})[size] = {"labels": labs, "abs_g_roll_above_0.10": any(x["abs_g_roll"] is not None and x["abs_g_roll"] > 0.10 for x in labs.values())}
    out["sigma"] = {"ln1": sigma_ratio(P, "ln1", SMALL), "lg1": sigma_ratio(P, "lg1", sizes["lg1"]), "bn1": sigma_ratio(P, "bn1", BASE), "nine_sigma": sigma_ratio(P, "nine_sigma", ["a026", "a040", "a060", "a080", "ind", "a125", "a160", "a200", "a248"])}
    # H-pc over the sizes the verdict of A and B uses; the positive control reading at the farthest size of each side
    kept = {}
    for side, us in used.items():
        for s in us:
            c = out["classes"].get("pctrue", {}).get(s)
            kept[s] = c["class"] if c else "undetermined"
    out["H-pc"] = C.h_pc(kept) if kept else {"mark": "not_judged"}
    out["positive_control"] = {side: C.positive_control(out["classes"].get("pctrue", {}).get(hyp["sides"][side].get("farthest"), {}).get("class")) for side in hyp["sides"] if hyp["sides"][side].get("farthest")}
    ratios = {}
    for cond, ss in (("ln1", SMALL), ("lg1", sizes["lg1"])):
        for s in ss:
            d = out["sigma"][cond].get(s)
            if d:
                ratios[s] = {k: v["mean"]["value"] for k, v in d.items()}
    out["H-read"] = C.h_read(ratios)
    return out


# ---------------------------------------------------------------------------------------------------------------------------- checks, assembly, main
def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items() if not str(k).startswith("_")}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return fl(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def real_equal_check(P):
    """every part that has the same size and the same kind has bit-identical px/real (the Real episodes are the same); the number of episodes of every size"""
    seen, bad, counts = {}, [], {}
    for key in sorted(P.index):
        if key[0].startswith("pc") and key[2] == "nine_sigma":
            continue
        got = P.get(*key)
        if got is None:
            bad.append("unreadable " + os.path.basename(P.index[key]))
            continue
        z, meta = got
        for size in meta.get("sizes", []):
            k = "%s/px/real" % size
            if k not in z:
                continue
            kind = KIND.get(key[2], "n1")
            h = hashlib.sha256(np.ascontiguousarray(z[k]).tobytes()).hexdigest()[:16]
            if (size, kind) in seen and seen[(size, kind)][0] != h:
                bad.append("%s %s: %s differs from %s" % (size, kind, os.path.basename(P.index[key]), seen[(size, kind)][1]))
            seen.setdefault((size, kind), (h, os.path.basename(P.index[key])))
            counts[(size, kind)] = int(z[k].shape[0])
    return {"all_real_arrays_equal_per_size_and_kind": not bad, "differences": bad[:10], "episodes_100_each": all(n == 100 for n in counts.values()), "n_sets": len(counts)}


def compute(P, final_large_path=None, only="ACD", extra=True):
    V = {"made_by": "analyze_n3.py", "script_sha256": hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest(), "stats_sha256": hashlib.sha256(open(os.path.join(HERE, "n3_stats.py"), "rb").read()).hexdigest(),
         "core_sha256": hashlib.sha256(open(os.path.join(HERE, "n4_core.py"), "rb").read()).hexdigest(), "bootstrap": {"seed": S.BOOT_SEED, "draws": S.DRAWS, "size_order": S.SIZE_ORDER}}
    V["inputs"] = {"parts": {"%s_s%d_%s" % k: hashlib.sha256(open(f, "rb").read()).hexdigest()[:16] for k, f in sorted(P.index.items())}, "duplicates_ignored": ["%s_s%d_%s" % k for k, _ in P.dups]}
    V["checks"] = real_equal_check(P)
    large_sizes = P.sizes_of("all9lr", "lg1") or P.sizes_of("all9", "lg1") or P.sizes_of("pctrue", "lg1")
    fl_file = None
    if final_large_path and os.path.exists(final_large_path):
        fl_file = json.load(open(final_large_path))
        V["checks"]["final_large_file_equals_the_large_parts"] = bool(sorted(fl_file.get("final_sizes", [])) == sorted(large_sizes))
    V["large_sizes"] = large_sizes
    new, old = ab_arm(P, "all9lr"), ab_arm(P, "all9")
    vn = vneg(P, {"ln1": SMALL, "lg1": large_sizes})
    fo = f_out_table(new, old)
    hyp = hypotheses_ab(P, new, old, vn, large_sizes)
    hyp["H-swing"] = C.h_swing(fo.get("a010", {}).get("g_roll", {}).get("q_out"), fo.get("a010", {}).get("g_roll", {}).get("per_seed_new", {}), fo.get("a010", {}).get("g_roll", {}).get("per_seed_old", {}))
    ind_large = {}
    for s in large_sizes:
        if P.has("ind", "lg1") and s in P.sizes_of("ind", "lg1"):
            blk = block(P, "ind", "lg1", s, -1.0, 0)
            sv = seed_mean(blk, lambda v: v["g_roll"])
            ind_large[s] = bnd(S.mean_draws(list(sv.values()))) if sv else None
    hyp["H-large-toward"] = h_large_toward_block(new, old, ind_large)
    V["A"] = {"all9lr": {"rows": new["rows"], "classes": new["classes"], "points": new["points"]}, "all9": {"rows": old["rows"], "classes": old["classes"], "points": old["points"]}, "V-neg": vn, "F_out": fo, "hypotheses": hyp,
              "V-trained": vtrained(P)}
    if "C" in only:
        V["C"] = c_analysis(P)
    if "D" in only:
        V["D"] = d_analysis(P, hyp)
    both = [k for k in ("H-law", "H-range", "H-motion", "H-swing", "H-large-toward") if hyp.get(k, {}).get("mark") == "both"]
    V["checks"]["no_hypothesis_has_both_conditions_true"] = not both
    if extra:                                    # the values that design 7 and 9.2 list and the first version did not write: NEW keys under `extra` only (n4_extra.py), no existing value changes
        import n4_extra as X
        V["extra"] = X.compute_extra(P, sys.modules[__name__], large_sizes)
    return clean(V)


def write_new(path, text):
    if os.path.exists(path):
        sys.exit("%s exists: an output is never overwritten" % path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--eval_dirs", default=",".join(DEFAULT_DIRS))
    ap.add_argument("--out_dir", default=os.path.join(HERE, "values_n"))
    ap.add_argument("--final_large", default=os.path.join(HERE, "values", "final_large.json"))
    ap.add_argument("--no_figures", action="store_true")
    ap.add_argument("--only", default="ACD")
    ap.add_argument("--no_extra", action="store_true", help="without the `extra` block (the first version's values)")
    ap.add_argument("--name", default="n_values")
    a = ap.parse_args()
    t0 = time.time()
    P = Parts([d for d in a.eval_dirs.split(",") if d])
    if not P.index:
        sys.exit("no part_<arm>_s<seed>_<cond>.npz in %s" % a.eval_dirs)
    V = compute(P, a.final_large, a.only, extra=not a.no_extra)
    out_json = os.path.join(a.out_dir, a.name + ".json")
    write_new(out_json, json.dumps(V, indent=1, sort_keys=True, allow_nan=False))
    import n4_report as RP
    write_new(os.path.join(a.out_dir, "tables_n.md" if a.name == "n_values" else "tables_%s.md" % a.name), RP.tables(V))
    if not a.no_figures:
        RP.figures(V, P, os.path.join(a.out_dir, "figures_n" if a.name == "n_values" else "figures_%s" % a.name))
    write_new(os.path.join(a.out_dir, "n_run.json" if a.name == "n_values" else "%s_run.json" % a.name), json.dumps({"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seconds": round(time.time() - t0, 1),
              "python": sys.version.split()[0], "numpy": np.__version__, "device": "cpu"}, indent=1))
    print("wrote", out_json, "(%d parts, %.0f s); checks:" % (len(P.index), time.time() - t0), json.dumps(V["checks"]))


if __name__ == "__main__":
    main()
