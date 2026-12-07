"""n4_core.py: the decision rules of the second round of the size conservation law test as pure functions (design results/lab/design/20261124_size_law_next/design.md 7, 9.1, 9.2, 9.4 R2-R6, 9.5 and the first round's
ANALYSIS_SPEC.md 6, 9; request N4; Coder 2026-11-24). Standard library only (math). No data is read here: analyze_n3.py calls these with the numbers it computed, and its --selftest calls them with hand inputs.
Conventions (the first round's, ANALYSIS_SPEC.md 2.3): thresholds are compared with <=, >=, <, > exactly, no slack; 1/3 = 1.0 / 3.0 and 2/3 = 2.0 / 3.0; a value that is None or not finite makes a class `undetermined`.
A "band" argument is a pair (lo, hi) of a seed value's 95 % interval. A mark is "true", "false" or "undetermined" (the design's wording is written by the Designer; here only the arithmetic).
"""
import math

THIRD, TWO_THIRDS = 1.0 / 3.0, 2.0 / 3.0
E_FILLED, E_NOT_FILLED = 0.10, 0.20
GAP = 0.10                      # H-range: both seeds g(far) - g(near) >= 0.10
MIN_D_LARGE = 0.30              # a large size counts for a class only when d >= 0.30 (design 8, R6)


def fin(x):
    return x is not None and isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _all_fin(values, bands):
    return len(values) > 0 and all(fin(v) for v in values) and all(fin(b[0]) and fin(b[1]) for b in bands)


def classify_u(values, bands, lo=THIRD, hi=TWO_THIRDS):
    """the class of a u (u_edge or u_rel): kept, clamped, partial or undetermined. values: the u of the run-checkpoints (ten); bands: the two seeds' (lo, hi). The order of the first round: kept, clamped, partial."""
    if not _all_fin(values, bands):
        return "undetermined"
    if all(v <= lo for v in values) and all(b[1] <= lo for b in bands):
        return "kept"
    if all(v >= hi for v in values) and all(b[0] >= hi for b in bands):
        return "clamped"
    if all(lo <= v <= hi for v in values) and all(b[0] >= lo and b[1] <= hi for b in bands):
        return "partial"
    return "undetermined"


def classify_e(values, bands, lo=E_FILLED, hi=E_NOT_FILLED):
    """the class of an error e (C): filled (all e <= 0.10 and both seed intervals' upper ends <= 0.10), not_filled (all e >= 0.20 and both lower ends >= 0.20), partial (all values and both intervals in [0.10, 0.20]), else undetermined"""
    if not _all_fin(values, bands):
        return "undetermined"
    if all(v <= lo for v in values) and all(b[1] <= lo for b in bands):
        return "filled"
    if all(v >= hi for v in values) and all(b[0] >= hi for b in bands):
        return "not_filled"
    if all(lo <= v <= hi for v in values) and all(b[0] >= lo and b[1] <= hi for b in bands):
        return "partial"
    return "undetermined"


def classify_pc(values, bands):
    """the class of the explicit-state model (D): kept when every |u_edge| <= 1/3 and both seed intervals lie in [-1/3, 1/3]; otherwise not_kept; undetermined when a number is missing"""
    if not _all_fin(values, bands):
        return "undetermined"
    if all(abs(v) <= THIRD for v in values) and all(b[0] >= -THIRD and b[1] <= THIRD for b in bands):
        return "kept"
    return "not_kept"


def mark(true_condition, false_condition):
    if true_condition and false_condition:
        return "both"           # cannot happen: a check fails when it does
    return "true" if true_condition else ("false" if false_condition else "undetermined")


# ------------------------------------------------------------------------------------------------------------------------------ F_out, q_out, H-swing
def f_out(g_by_seed):
    """F_out of one size and one model: g_by_seed {seed: [g of the epochs 26, 27, 28, 29, 30]} (point values). Per seed the mean over the four neighbour pairs of |g(e + 1) - g(e)|, then the mean over the seeds.
    -> (value, {seed: per-seed value}); None when a value is missing"""
    per = {}
    for sd, g in g_by_seed.items():
        if len(g) < 2 or not all(fin(x) for x in g):
            return None, {str(s): None for s in g_by_seed}
        per[str(sd)] = sum(abs(g[i + 1] - g[i]) for i in range(len(g) - 1)) / (len(g) - 1)
    return sum(per.values()) / len(per), per


def q_out(f_new, f_old):
    return f_new / f_old if fin(f_new) and fin(f_old) and f_old != 0 else None


def h_swing(q, per_seed_new, per_seed_old):
    """true: q_out <= 0.5 and F_out smaller in both seeds; false: q_out >= 0.8; else undetermined (design 9.2)"""
    reduced = [fin(per_seed_new.get(s)) and fin(per_seed_old.get(s)) and per_seed_new[s] < per_seed_old[s] for s in sorted(per_seed_new)]
    t = bool(fin(q) and q <= 0.5 and len(reduced) > 0 and all(reduced))
    f = bool(fin(q) and q >= 0.8)
    return {"q_out": q, "reduced_in_both_seeds": reduced, "true_condition": t, "false_condition": f, "mark": mark(t, f)}


# ------------------------------------------------------------------------------------------------------------------------------ A and B
def side_classes(stage_main_class, classes_edge, classes_rel):
    """The two stages of a verdict (design 9.2, R2). classes_edge, classes_rel: {condition: class} of the farthest used size of one side, by u_edge and by u_rel. The first stage judges with u_edge. The second stage replaces
    every class of that size by its u_rel class only when the main class (n1, start 0) by u_edge is undetermined. -> (classes used, stage)"""
    if stage_main_class == "undetermined":
        return dict(classes_rel), "u_rel"
    return dict(classes_edge), "u_edge"


def h_law(sides):
    """H-law (ANALYSIS_SPEC.md 9). sides {side: {"classes": {"ln1": c, "ln3": c or None, "ln1s4": c}, "has_n3": bool}} of the used sides (the farthest used size of each).
    true_part: ln1 kept, ln3 kept when the size has an n3 set, ln1s4 kept. false_part: ln1 partial or clamped. true: at least one used side and all true_part; false: any false_part."""
    per = {}
    for side, s in sides.items():
        c = s["classes"]
        tp = c.get("ln1") == "kept" and (not s["has_n3"] or c.get("ln3") == "kept") and c.get("ln1s4") == "kept"
        fp = c.get("ln1") in ("partial", "clamped")
        per[side] = {"true_part": bool(tp), "false_part": bool(fp), "classes": dict(c), "has_n3": bool(s["has_n3"]), "stage": s.get("stage")}
    t = bool(per) and all(v["true_part"] for v in per.values())
    f = any(v["false_part"] for v in per.values())
    return {"per_side": per, "true_condition": t, "false_condition": f, "mark": mark(t, f)}


def h_range(range_sides, h_law_true):
    """H-range: range_sides {side: {"g_far": {seed: g}, "g_near": {seed: g}, "far_class": class}} (only the sides with two or more used sizes). A seed's difference is g(far) - g(near) (point seed values).
    true: at least one range side and, in all of them, both seeds >= 0.10 and the far class partial or clamped. false: H-law true, or (a range side exists and in all of them both seeds <= 0)."""
    per = {}
    for side, s in range_sides.items():
        diffs = {sd: (s["g_far"][sd] - s["g_near"][sd]) if fin(s["g_far"].get(sd)) and fin(s["g_near"].get(sd)) else None for sd in sorted(s["g_far"])}
        ok = [v is not None for v in diffs.values()]
        ge = bool(all(ok) and all(v >= GAP for v in diffs.values()))
        le = bool(all(ok) and all(v <= 0 for v in diffs.values()))
        pc = s["far_class"] in ("partial", "clamped")
        per[side] = {"diff": diffs, "both_diff_ge_gap": ge, "both_diff_le_zero": le, "far_class": s["far_class"], "far_class_partial_or_clamped": bool(pc)}
    t = bool(per) and all(v["both_diff_ge_gap"] and v["far_class_partial_or_clamped"] for v in per.values())
    f = bool(h_law_true) or (bool(per) and all(v["both_diff_le_zero"] for v in per.values()))
    return {"per_side": per, "true_condition": t, "false_condition": f, "mark": mark(t, f)}


def h_motion(e1_by_rung):
    """H-motion: e1_by_rung {rung: {seed: E1 seed value}}. true: at least one size and in all of them both seeds <= 0.80. false: in any size both seeds >= 1.0."""
    per = {}
    for r, d in e1_by_rung.items():
        vals = [d[s] for s in sorted(d)]
        ok = all(fin(v) for v in vals) and len(vals) > 0
        per[r] = {"e1": dict(d), "both_le_0.80": bool(ok and all(v <= 0.80 for v in vals)), "both_ge_1.0": bool(ok and all(v >= 1.0 for v in vals))}
    t = bool(per) and all(v["both_le_0.80"] for v in per.values())
    f = any(v["both_ge_1.0"] for v in per.values())
    return {"per_rung": per, "true_condition": t, "false_condition": f, "mark": mark(t, f)}


def h_large_toward(g_rel_values, seed_bands):
    """H-large-toward: at the farthest chosen large size. true: all ten g_rel > 0 and both seeds' lower ends > 0. false: both seeds' upper ends <= 0. else undetermined."""
    if not _all_fin(g_rel_values, seed_bands):
        return {"true_condition": False, "false_condition": False, "mark": "undetermined"}
    t = all(v > 0 for v in g_rel_values) and all(b[0] > 0 for b in seed_bands)
    f = all(b[1] <= 0 for b in seed_bands)
    return {"true_condition": bool(t), "false_condition": bool(f), "mark": mark(bool(t), bool(f))}


def large_usable(d, vneg_pass, s0_pass=True):
    """a large size counts for the class (design 9.2): it passed Stage 0 (the list of final sizes), V-neg, and d >= 0.30"""
    return bool(s0_pass and vneg_pass is True and fin(d) and d >= MIN_D_LARGE)


def vneg_pass(u_ind):
    """V-neg (first round 7): the ind-only rollout u_edge, mean of three seeds, strictly above 1/3 (a point value). None when missing."""
    return bool(u_ind > THIRD) if fin(u_ind) else None


# ------------------------------------------------------------------------------------------------------------------------------ C
def h_fill(used_sizes_class):
    """H-fill-400 / H-fill-100: used_sizes_class {size: class of e}. true: at least one used size and all filled. false: any used size partial or not_filled. none used: not judged."""
    if not used_sizes_class:
        return {"true_condition": False, "false_condition": False, "mark": "not_judged", "used": []}
    t = all(c == "filled" for c in used_sizes_class.values())
    f = any(c in ("partial", "not_filled") for c in used_sizes_class.values())
    return {"true_condition": bool(t), "false_condition": bool(f), "mark": mark(bool(t), bool(f)), "used": sorted(used_sizes_class)}


def v_fill_ref(class_all9lr):
    """V-fill-ref: the all9-lr class of the size is filled"""
    return class_all9lr == "filled"


def v_zero(class_ends2lr, delta_e_bands):
    """V-zero (per size and arm): the dose-0 model's class is not filled, and in both seeds the interval of delta_e = e(0) - e(K) has its lower end above 0. delta_e_bands: the two seeds' (lo, hi)"""
    not_filled = class_ends2lr != "filled"
    pos = len(delta_e_bands) > 0 and all(fin(b[0]) and b[0] > 0 for b in delta_e_bands)
    return {"ends2lr_not_filled": bool(not_filled), "delta_e_lower_end_above_0_in_both_seeds": bool(pos), "pass": bool(not_filled and pos)}


def c_value(e_k, e_0):
    """c = 1 - e(K) / e(0), only where e(0) >= 0.20 (design 7); None otherwise"""
    return 1.0 - e_k / e_0 if fin(e_k) and fin(e_0) and e_0 >= E_NOT_FILLED else None


# ------------------------------------------------------------------------------------------------------------------------------ D
def h_pc(kept_by_size):
    """H-pc: kept_by_size {size: class of PC-true}. true: all kept; false: any size not kept (undetermined counts as not kept: R5 'a class that is undetermined makes it false')."""
    if not kept_by_size:
        return {"true_condition": False, "false_condition": False, "mark": "not_judged"}
    t = all(c == "kept" for c in kept_by_size.values())
    return {"true_condition": bool(t), "false_condition": bool(not t), "mark": "true" if t else "false", "classes": dict(kept_by_size)}


def positive_control(pc_true_class_far):
    """the positive control's reading (design 9.2 D): when PC-true is not kept at the size H-law uses, a 'false' of H-law at that size reads as undetermined"""
    return {"pc_true_kept_at_the_farthest_size": pc_true_class_far == "kept", "h_law_false_reads_as": "undetermined" if pc_true_class_far != "kept" else "false"}


def h_read(ratio_by_size):
    """H-read: ratio_by_size {size: {seed: mean sigma-hat / sigma}} of the out-of-range sizes. true: every size's seed mean in [0.90, 1.10] in both seeds. false: some size has both seeds outside. else undetermined."""
    per, t_all, f_any = {}, True, False
    for s, d in ratio_by_size.items():
        vals = [d[k] for k in sorted(d)]
        ok = len(vals) > 0 and all(fin(v) for v in vals)
        inside = [bool(fin(v) and 0.90 <= v <= 1.10) for v in vals]
        per[s] = {"ratio": dict(d), "both_inside": bool(ok and all(inside)), "both_outside": bool(ok and not any(inside))}
        t_all &= per[s]["both_inside"]
        f_any |= per[s]["both_outside"]
    t = bool(per) and t_all
    return {"per_size": per, "true_condition": bool(t), "false_condition": bool(f_any), "mark": mark(bool(t), bool(f_any)) if per else "not_judged"}
