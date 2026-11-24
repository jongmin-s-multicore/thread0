"""CL3: values of the 30-epoch runs of mid4 and the all-nine-size runs (design results/lab/design/20261118_cloth_mid4_longer/design.md, 7 and 9; request CL3). CPU, numpy only (matplotlib for the figures,
torch for the weight differences: both optional). Arithmetic only: no verdict sentence is written.

Input: the evaluation parts of the runs (run_eval.sh): part_mid4_s<0-3>.npz (labels mid4L_s<seed>_e<epoch>, epochs 10-15, 20, 25-30), part_all9_s<1,2>.npz (labels all9_s<seed>_e<epoch>) and part_ctrl.npz (the six
original checkpoints re-evaluated on the evaluation GPU: mid4_s0_e14 ... mid4_s2_e15); the Stage 0 parts and the Stage 2 part of the multisize test (the Real / Enc->Dec / copy rows); results_seeds.json
(the reference numbers, as analyze_ms.py reads them); b.json and stage2.json (the stored values of the original 15-epoch runs); the training logs and checks of the runs; vl2.json, vl4.json. Every measure is that of
results/lab/cloth_multisize and analyze_b.py (ms_lib.size_error_rows: the same bootstrap draws, 2,000 for P, 10,000 for E1, one fixed generator per size, so that the same episodes are resampled for every label).
Per run-checkpoint and size: P_roll, P_1, E1, M-MSE with 95 % intervals, u_law (rollout and one step; sizes 0.26, 0.40, 2.00, 2.48), v (sizes 0.26, 0.40, 1.00, 2.00, 2.48) as in analyze_b.py.
Design 7: D(s, e) = mean over the four trained sizes of |P_roll - 1|; dP(s, e) = mean of |P_roll(s, e) - P_roll(s, e-1)| (e-1 also evaluated); D_W, F_W = D and dP averaged over the seeds and the epochs of a window
(W1: epochs 11-15, dP pairs 10->11 ... 14->15; W2: epochs 26-30, pairs 25->26 ... 29->30); r_D = D_W2 / D_W1, r_F = F_W2 / F_W1 (primary); per-seed direction D_W2(s) < D_W1(s), F_W2(s) < F_W1(s) (point values);
in-range count per window (all four trained sizes in 0.90-1.10, inclusive); the one-step counterparts (P_1); the small-side swings (u_law of 0.26 and 0.40, neighbouring epochs); the rerun control (retrained
epochs 10, 14, 15 against the original checkpoints: sha256 of the training states, P_roll, P_1, u_law differences on the same GPU through the control part and against the stored values of the other GPU).
Intervals of D_W, F_W, r_D, r_F: the episode bootstrap of the draws of ms_lib (the draws of every run-checkpoint are paired through the same resampled episodes); not used by the conditions.
all9: D9, dP9, r_D9, r_F9 over the nine sizes (window rules as above, two seeds), reference values per size (E1, validation loss, M-MSE, P_1, P_roll at epochs 10, 15, 30), untrained gap (a value of an arm
minus the mean of the two all9 seeds at the same size and epoch, for the four 15-epoch arms at epochs 10 and 15 and for the mid4 30-epoch run at 10, 15, 30; trained cells too), episode-count gap (all9 minus mid4 at
the four common sizes, epochs 15 and 30).
Conditions (9.2, 9.3), arithmetic only (condition_true, condition_false; neither = the design says "가를 수 없음"): H-L1 true: r_D <= 0.5 and D_W2(s) < D_W1(s) for at least three of four seeds; false: r_D >= 0.8.
H-L2 the same with r_F. H-L0 true: H-L1 and H-L2 both false; false: H-L1 or H-L2 true. H-L1n, H-L2n (all9): the same with r_D9, r_F9 and both seeds. H-L3: the run-checkpoints of seeds 0-3 at epochs 29 and 30
(8), the size classes (kept, partial, clamped; analyze_b.classify3 with the epoch-30 intervals) of the rollout and one-step u_law at 2.48: true when the rollout is partial and the one step kept; false when the
rollout is kept or clamped, or the one step partial or clamped. The classes of 0.26, 0.40, 2.00 and the E1 classes (v) are written the same way.
VL5: the values of test B's VB1 at the trained sizes of every run-checkpoint (mid4: E1 <= the reference level + 0.03, P_1 0.95-1.05, P_roll 0.90-1.10; all9: P_1 and P_roll at the nine sizes, E1 where a level
exists); no run-checkpoint is left out for it. VL1, VL2, VL3, VL4, VL6: the numbers the design asks for (initial loss against the original run of the seed, vl2.json, the rerun control, vl4.json, completeness).
An incomplete set (--allow_partial) gives the values of what exists: a window that lacks a run-checkpoint is marked "complete": false and its conditions are null.

usage: python results/lab/cloth_mid4_longer/analyze_longer.py [--parts_dir runs/lab/cloth_mid4_longer/leval/eval] [--train_dir runs/lab/cloth_mid4_longer/train] [--out_dir results/lab/cloth_mid4_longer]
         [--allow_partial] [--selftest] [--parts p1.npz,p2.npz] [--no_figures]
Output: <out_dir>/values/longer.json (no time stamp), values/longer_run.json (time, sha256), tables_longer.md, figures/*.png.
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ["DINO_WORK"]
MS = f"{ROOT}/results/lab/cloth_multisize"
for p in (MS, f"{ROOT}/results/lab/cloth_mid4_seeds03", f"{ROOT}/results/lab/analysis/loss_table"):
    sys.path.insert(0, p)
import analyze_ms as AM  # noqa: E402
import ms_design as DS  # noqa: E402
import ms_lib as L  # noqa: E402
import analyze_b as AB  # noqa: E402  (adds mid4_s0 and mid4_s3 to ms_lib.RUNS)

SIZES = list(L.SIZES)
AREA = dict(L.AREA)
SIZE_NAME = dict(AB.SIZE_NAME)
MID4 = ["a060", "a080", "a125", "a160"]
EVAL_EPOCHS = [10, 11, 12, 13, 14, 15, 20, 25, 26, 27, 28, 29, 30]
WINDOWS = {"W1": list(range(11, 16)), "W2": list(range(26, 31))}
BOUNDS = (0.90, 1.10)
R_TRUE, R_FALSE = 0.5, 0.8
SEEDS = {"mid4": [0, 1, 2, 3], "all9": [1, 2]}
LABEL_TAG = {"mid4": "mid4L", "all9": "all9"}
U_SIZES = ["a026", "a040", "a200", "a248"]
CTRL = ["mid4_s0_e14", "mid4_s0_e15", "mid4_s3_e14", "mid4_s3_e15", "mid4_s1_e15", "mid4_s2_e15"]
VL1_REF = {0: 2.979112507906827, 1: 2.964103942524303, 2: 2.9582587465806442, 3: 2.9645595297379925}
ORIG_STATE = {  # the training states of the original 15-epoch runs: (seed, epoch) -> path
    **{(s, e): f"{ROOT}/runs/lab/cloth_mid4_seeds03/train/out/train_cloth_sim_h1f5_mid4_s{s}_ep{e}.pt" for s in (0, 3) for e in (10, 14, 15)},
    **{(s, e): f"{ROOT}/runs/lab/cloth_multisize/train/mid4_s12/out/train_cloth_sim_h1f5_mid4_s{s}_ep{e}.pt" for s in (1, 2) for e in (10, 15)}}
for _s in range(4):
    L.RUNS[f"mid4L_s{_s}"] = ("mid4L", _s)
for _s in (1, 2):
    L.RUNS[f"all9_s{_s}"] = ("all9", _s)
L.TRAINED["mid4L"] = list(L.TRAINED["mid4"])
L.TRAINED["all9"] = list(SIZES)
STAGE_PARTS = AB.STAGE_PARTS


def band(v):
    return AM.draws_band(v)


def sha256(path):
    return L.sha256(path)


# ------------------------------------------------------------------ the arithmetic of the windows (pure functions of arrays of draws; element 0 is the point value) ------------------------------
def series(PD, run, epoch, sizes, kind):
    """D (kind "D") or dP (kind "F") of one run at one epoch as an array of draws, or None when an epoch or size is missing. PD[run][epoch][size] -> array (draws + 1,)"""
    P = PD.get(run, {})
    if kind == "D":
        if epoch not in P or any(s not in P[epoch] for s in sizes):
            return None
        return np.mean([np.abs(P[epoch][s] - 1.0) for s in sizes], axis=0)
    prev = epoch - 1
    if epoch not in P or prev not in P or any(s not in P[epoch] or s not in P[prev] for s in sizes):
        return None
    return np.mean([np.abs(P[epoch][s] - P[prev][s]) for s in sizes], axis=0)


def window_summary(PD, runs, epochs, sizes, kind):
    """the values of one window: per_run_epoch, by_run (mean over the window's epochs of a run), overall (mean over all run-epochs), missing (run, epoch), complete"""
    per, missing = {}, []
    for r in runs:
        per[r] = {}
        for e in epochs:
            v = series(PD, r, e, sizes, kind)
            if v is None:
                missing.append([r, e])
            else:
                per[r][e] = v
    allv = [v for r in runs for v in per[r].values()]
    return {"per_run_epoch": per, "by_run": {r: (np.mean(list(per[r].values()), axis=0) if per[r] else None) for r in runs}, "overall": (np.mean(allv, axis=0) if allv else None),
            "n_values": len(allv), "missing": missing, "complete": bool(not missing)}


def ratio(num, den):
    """-> (array of ratios or None, defined). Defined when both exist and the denominator's point value is not 0 (a zero window, e.g. equal epochs: no ratio)"""
    if num is None or den is None:
        return None, False
    with np.errstate(all="ignore"):
        r = np.asarray(num, float) / np.asarray(den, float)
    return r, bool(np.isfinite(r[0]))


def directions(w1, w2, runs):
    """per run: W2 value < W1 value (point values); None when a window lacks the run"""
    out = {}
    for r in runs:
        a, b = w1["by_run"].get(r), w2["by_run"].get(r)
        out[r] = None if a is None or b is None or not w1["complete"] or not w2["complete"] else bool(b[0] < a[0])
    return out


def hypothesis(r_arr, defined, dirs, need, complete):
    """true: r <= 0.5 and at least `need` runs went down; false: r >= 0.8. Both null when a window is incomplete; both false (undefined true) when r is not defined"""
    n_down = int(sum(1 for v in dirs.values() if v is True))
    out = {"r": None if r_arr is None else float(r_arr[0]), "defined": bool(defined), "n_runs_down": n_down, "n_runs": len(dirs), "need_runs_down": need, "thresholds": {"true_at_most": R_TRUE, "false_at_least": R_FALSE},
           "complete": bool(complete)}
    if not complete:
        out.update({"condition_true": None, "condition_false": None, "reason": "a window lacks run-checkpoints"})
        return out
    if not defined:
        out.update({"condition_true": False, "condition_false": False, "undefined": True, "reason": "r is not defined (a window is zero)"})
        return out
    out.update({"condition_true": bool(out["r"] <= R_TRUE and n_down >= need), "condition_false": bool(out["r"] >= R_FALSE), "undefined": False})
    return out


def inrange_count(PD, runs, epochs, sizes):
    """run-checkpoints of a window with every size's P_roll point value in 0.90-1.10 (inclusive): count, available, planned"""
    n_ok, n_av = 0, 0
    for r in runs:
        for e in epochs:
            if e in PD.get(r, {}) and all(s in PD[r][e] for s in sizes):
                n_av += 1
                n_ok += int(all(BOUNDS[0] <= PD[r][e][s][0] <= BOUNDS[1] for s in sizes))
    return {"count": n_ok, "available": n_av, "planned": len(runs) * len(epochs)}


def pack_array(a):
    return None if a is None else band(a)


def pack_summary(sm):
    return {"overall": pack_array(sm["overall"]), "by_run": {r: pack_array(v) for r, v in sm["by_run"].items()}, "n_values": sm["n_values"], "complete": sm["complete"], "missing": sm["missing"],
            "per_run_epoch": {r: {str(e): pack_array(v) for e, v in d.items()} for r, d in sm["per_run_epoch"].items()}}


def arm_arithmetic(PD, runs, sizes, need, name):
    """everything of design 7 / 9.2 for one measure (PD = the draws of P_roll or of P_1) of one arm: windows, ratios, per-run values, directions, in-range counts, hypothesis conditions"""
    S = {}
    for kind in ("D", "F"):
        for w, eps in WINDOWS.items():
            S[f"{kind}_{w}"] = window_summary(PD, runs, eps, sizes, kind)
    out = {"name": name, "runs": runs, "sizes": sizes, "windows": {k: pack_summary(v) for k, v in S.items()}}
    comp = {k: v["complete"] for k, v in S.items()}
    for kind in ("D", "F"):
        r, ok = ratio(S[f"{kind}_W2"]["overall"], S[f"{kind}_W1"]["overall"])
        dirs = directions(S[f"{kind}_W1"], S[f"{kind}_W2"], runs)
        per_run_r = {}
        for run in runs:
            a, b = S[f"{kind}_W1"]["by_run"].get(run), S[f"{kind}_W2"]["by_run"].get(run)
            rr, rok = ratio(b, a)
            per_run_r[run] = None if rr is None or not rok else float(rr[0])
        out[f"r_{kind}"] = {"band": (band(r) if r is not None and ok else None), "defined": ok, "per_run": per_run_r, "per_run_direction_W2_below_W1": dirs}
        out[f"hypothesis_{kind}"] = hypothesis(r, ok, dirs, need, comp[f"{kind}_W1"] and comp[f"{kind}_W2"])
    out["in_range"] = {w: inrange_count(PD, runs, eps, sizes) for w, eps in WINDOWS.items()}
    return out


# ------------------------------------------------------------------ measures of the labels ------------------------------------------------------------------
def collect_l(data, labels, W):
    """draws[label][size] = {P_roll, P_1, E1, M_MSE}: arrays of draws + 1, element 0 the point value (ms_lib.size_error_rows)"""
    out = {}
    for lab in labels:
        P = data.label[lab]["part"]
        out[lab] = {}
        for size in data.sizes:
            if size in P.sizes:
                se = L.size_error_rows(P, size, lab, W[size][0], W[size][1])
                out[lab][size] = {k: se[k] for k in ("P_roll", "P_1", "E1", "M_MSE")}
    return out


def label_cols(draws, ref):
    cols = AB.label_columns(draws, ref)
    for s, d in draws.items():
        cols[s]["M_MSE"] = band(d["M_MSE"])
    return cols


def read_jsonl(path):
    out = []
    if path and os.path.exists(path):
        for line in open(path):
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def val_losses(train_dir, tag, seed):
    """{epoch: {size: val_<size>_test_z_visual_loss}} of the new run's log (the last record of an epoch)"""
    out = {}
    for r in read_jsonl(os.path.join(train_dir, "out", f"train_cloth_sim_h1f5_{tag}_s{seed}.jsonl")):
        if "val_z_visual_loss" in r:
            out[int(r["epoch"])] = {s: r.get(f"val_{s}_test_z_visual_loss") for s in SIZES}
    return out


def mean_or_none(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


# ------------------------------------------------------------------ main analysis ------------------------------------------------------------------
def analyze(parts_new, out_dir, train_dir, allow_partial=False, figures=True, ref_parts=None, stage2_json=None, b_json=None):
    t0 = time.time()
    old = json.load(open(f"{ROOT}/results/cloth_sim_exp/results_seeds.json"))
    ref = DS.reference_numbers(old)
    data_ref = L.Data(ref_parts or STAGE_PARTS)
    data = L.Data(parts_new)
    W = {s: (L.weights(len(data_ref.reference_part(s).arr(s, "px/real")), L.B_RATIO, s), L.weights(len(data_ref.reference_part(s).arr(s, "px/real")), L.B_MEAN, s)) for s in data_ref.sizes}
    labels = sorted(data.label, key=lambda l: (data.label[l]["arm"], data.label[l]["seed"], data.label[l]["epoch"]))
    info = {lab: {k: data.label[lab][k] for k in ("run", "arm", "seed", "epoch")} for lab in labels}
    draws = collect_l(data, labels, W)
    cols = {lab: label_cols(draws[lab], ref) for lab in labels}
    # the arithmetic series: PD[kind][run][epoch][size]
    PR, P1, UR, UO = {}, {}, {}, {}
    for lab in labels:
        i = info[lab]
        if i["arm"] not in ("mid4L", "all9"):
            continue
        for size, d in draws[lab].items():
            PR.setdefault(i["run"], {}).setdefault(i["epoch"], {})[size] = d["P_roll"]
            P1.setdefault(i["run"], {}).setdefault(i["epoch"], {})[size] = d["P_1"]
            if size in U_SIZES:
                UR.setdefault(i["run"], {}).setdefault(i["epoch"], {})[size] = AB.u_of(d, ref, size, "roll")
                UO.setdefault(i["run"], {}).setdefault(i["epoch"], {})[size] = AB.u_of(d, ref, size, "one")
    runs = {arm: [f"{LABEL_TAG[arm]}_s{s}" for s in SEEDS[arm]] for arm in SEEDS}
    present = {arm: [r for r in runs[arm] if r in PR] for arm in runs}
    planned = {r: [e for e in EVAL_EPOCHS] for arm in runs for r in runs[arm]}
    missing_labels = [f"{r}_e{e}" for arm in runs for r in runs[arm] for e in planned[r] if r not in PR or e not in PR[r]]
    if missing_labels and not allow_partial:
        raise SystemExit(f"labels missing ({len(missing_labels)}): {missing_labels[:8]} ... (--allow_partial gives the values of what exists)")
    doc = {"script": os.path.relpath(os.path.abspath(__file__), ROOT), "script_sha256": sha256(os.path.abspath(__file__)), "partial": bool(missing_labels), "missing_labels": missing_labels,
           "config": {"b_ratio": L.B_RATIO, "b_mean": L.B_MEAN, "boot_seed": L.BOOT_SEED, "windows": {k: v for k, v in WINDOWS.items()}, "eval_epochs": EVAL_EPOCHS, "bounds": list(BOUNDS), "r_thresholds": {"true_at_most": R_TRUE, "false_at_least": R_FALSE},
                      "trained_sizes_mid4": MID4, "trained_sizes_all9": SIZES, "seeds": SEEDS, "thresholds_classes": {"third": AB.THIRD, "two_thirds": AB.TWO_THIRDS}},
           "inputs": {"parts": [{"path": p.path, "sha256": p.sha256, "gpu_name": p.gpu, "labels": p.labels} for p in data.parts],
                      "reference_parts": [{"path": p.path, "sha256": p.sha256, "gpu_name": p.gpu} for p in data_ref.parts], "results_seeds_json": f"{ROOT}/results/cloth_sim_exp/results_seeds.json"},
           "labels": info, "columns": cols}
    # ---- mid4 and all9: the arithmetic of design 7 and 9.2
    doc["mid4"] = {"P_roll": arm_arithmetic(PR, runs["mid4"], MID4, 3, "mid4: D, dP of P_roll (four trained sizes)"), "P_1": arm_arithmetic(P1, runs["mid4"], MID4, 3, "mid4: one-step counterparts D_1, dP_1 (P_1)")}
    doc["all9"] = {"P_roll": arm_arithmetic(PR, runs["all9"], SIZES, 2, "all9: D9, dP9 of P_roll (nine trained sizes)"), "P_1": arm_arithmetic(P1, runs["all9"], SIZES, 2, "all9: one-step counterparts (P_1)")}
    # small-side swings: |u_law(e) - u_law(e-1)| of 0.26 and 0.40, mean over runs and the epochs of a window (point values)
    sw = {}
    for tag, UD in (("rollout", UR), ("one_step", UO)):
        sw[tag] = {}
        for size in ("a026", "a040"):
            sw[tag][size] = {}
            for w, eps in WINDOWS.items():
                v = [abs(UD[r][e][size][0] - UD[r][e - 1][size][0]) for r in runs["mid4"] for e in eps if r in UD and e in UD[r] and e - 1 in UD[r] and size in UD[r][e] and size in UD[r][e - 1]]
                sw[tag][size][w] = {"mean_abs_neighbour_difference": mean_or_none(v), "n": len(v)}
    doc["mid4"]["small_side_swings"] = sw
    # H-L0
    h1, h2 = doc["mid4"]["P_roll"]["hypothesis_D"], doc["mid4"]["P_roll"]["hypothesis_F"]
    known = all(h["condition_true"] is not None for h in (h1, h2))
    doc["mid4"]["hypothesis_H_L0"] = {"condition_true": bool(h1["condition_false"] and h2["condition_false"]) if known else None, "condition_false": bool(h1["condition_true"] or h2["condition_true"]) if known else None,
                                      "from": ["hypothesis_D (H-L1)", "hypothesis_F (H-L2)"]}
    # ---- H-L3 and the classes at epochs 29 and 30 (seeds 0-3)
    ul = [l for l in labels if info[l]["arm"] == "mid4L" and info[l]["epoch"] in (29, 30)]
    u30 = [l for l in ul if info[l]["epoch"] == 30]
    h3 = {"run_checkpoints": ul, "complete": bool(len(ul) == 8), "size_classes": {}, "e1_classes": {}}
    for size in U_SIZES:
        h3["size_classes"][size] = {}
        for meas, key in (("P_roll", "u_law_roll"), ("P_1", "u_law_one")):
            c = AB.classify3([cols[l][size][key]["value"] for l in ul], [cols[l][size][key] for l in u30], ("kept", "partial", "clamped"))
            h3["size_classes"][size][meas] = {**c, "values": {l: cols[l][size][key]["value"] for l in ul}, "epoch30_intervals": {l: [cols[l][size][key]["lo"], cols[l][size][key]["hi"]] for l in u30}}
    for size in AB.E1_SIZES:
        if all(size in cols[l] and "v" in cols[l][size] for l in ul):
            c = AB.classify3([cols[l][size]["v"]["value"] for l in ul], [cols[l][size]["v"] for l in u30], ("in-range", "partial", "degraded"))
            h3["e1_classes"][size] = {**c, "values": {l: cols[l][size]["v"]["value"] for l in ul}, "epoch30_intervals": {l: [cols[l][size]["v"]["lo"], cols[l][size]["v"]["hi"]] for l in u30}}
    if ul:
        rc, oc = h3["size_classes"]["a248"]["P_roll"]["class"], h3["size_classes"]["a248"]["P_1"]["class"]
        h3["H_L3"] = {"2.48_P_roll_class": rc, "2.48_P_1_class": oc, "complete": h3["complete"],
                      "condition_true": bool(h3["complete"] and rc == "partial" and oc == "kept") if h3["complete"] else None,
                      "condition_false": bool(h3["complete"] and (rc in ("kept", "clamped") or oc in ("partial", "clamped"))) if h3["complete"] else None}
    doc["mid4"]["H_L3_and_classes"] = h3
    # ---- VL5: the values of VB1 at the trained sizes (never a reason to leave a run-checkpoint out)
    vl5 = {}
    for lab in labels:
        i = info[lab]
        if i["arm"] == "mid4L":
            vl5[lab] = AB.vb1_row(draws[lab], ref)
        elif i["arm"] == "all9":
            row, ok = {}, True
            for s in SIZES:
                d = draws[lab][s]
                e1, p1, pr = float(d["E1"][0]), float(d["P_1"][0]), float(d["P_roll"][0])
                r = {"E1": e1, "E1_max": ref["v4_thresholds"].get(s), "E1_ok": (None if s not in ref["v4_thresholds"] else bool(e1 <= ref["v4_thresholds"][s])), "P_1": p1, "P_1_ok": bool(AB.VB1_BOUNDS["P_1"][0] <= p1 <= AB.VB1_BOUNDS["P_1"][1]),
                     "P_roll": pr, "P_roll_ok": bool(AB.VB1_BOUNDS["P_roll"][0] <= pr <= AB.VB1_BOUNDS["P_roll"][1])}
                r["pass"] = bool(r["P_1_ok"] and r["P_roll_ok"] and r["E1_ok"] is not False)
                ok &= r["pass"]
                row[s] = r
            row["pass"] = bool(ok)
            vl5[lab] = row
    doc["checks"] = {"VL5_trained_sizes": {"note": "values of test B's VB1 at the trained sizes; no run-checkpoint is left out", "rows": vl5,
                                           "n_pass": int(sum(1 for r in vl5.values() if r["pass"])), "n_rows": len(vl5)}}
    # ---- rerun control (VL3) and VL4
    doc["rerun_control"] = rerun_control(cols, info, train_dir, b_json or f"{ROOT}/results/lab/cloth_mid4_seeds03/values/b.json")
    vl4p = f"{out_dir}/values/vl4.json"
    doc["checks"]["VL4_evaluation_gpu"] = ({"path": vl4p, "sha256": sha256(vl4p), "pass": json.load(open(vl4p)).get("pass"), "largest_abs_diff": json.load(open(vl4p)).get("largest_abs_diff_of_the_condition_measures")} if os.path.exists(vl4p) else {"missing": vl4p})
    vl2p = f"{out_dir}/values/vl2.json"
    doc["checks"]["VL2_milestone_neutrality"] = ({"path": vl2p, "sha256": sha256(vl2p), "pass": json.load(open(vl2p)).get("pass"), "checks": json.load(open(vl2p)).get("checks")} if os.path.exists(vl2p) else {"missing": vl2p})
    doc["checks"]["VL1_initial_state"], doc["training"] = vl1_and_training(train_dir)
    doc["checks"]["VL6_completeness"] = completeness(data, info, train_dir, runs, planned)
    # ---- all9: reference values, untrained gap, episode-count gap
    doc["all9_reference"] = all9_reference(cols, info, train_dir, runs)
    doc["gaps"] = gaps(cols, info, train_dir, runs, doc["all9_reference"], stage2_json or f"{MS}/values/stage2.json")
    # ---- Real, Enc->Dec and copy rows
    doc["rows"] = reference_rows(data_ref, W, ref)
    doc = AM.clean(doc)
    os.makedirs(os.path.join(out_dir, "values"), exist_ok=True)
    out = os.path.join(out_dir, "values", "longer.json")
    with open(out + ".tmp", "w") as f:
        json.dump(doc, f, indent=1, allow_nan=False)
    os.replace(out + ".tmp", out)
    with open(os.path.join(out_dir, "values", "longer_run.json"), "w") as f:
        json.dump({"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "elapsed_s": round(time.time() - t0, 1), "values_json": out, "values_json_sha256": sha256(out), "script_sha256": doc["script_sha256"],
                   "partial": doc["partial"], "missing_labels": len(missing_labels)}, f, indent=1)
    with open(os.path.join(out_dir, "tables_longer.md"), "w") as f:
        f.write(tables(doc))
    if figures:
        try:
            make_figures(doc, os.path.join(out_dir, "figures"))
        except Exception as e:  # the values are the product; a figure that cannot be drawn is reported
            print(f"figures not made: {e!r}", file=sys.stderr)
    return doc


# ------------------------------------------------------------------ pieces ------------------------------------------------------------------
def rerun_control(cols, info, train_dir, b_json):
    """VL3: the retrained epochs 10, 14, 15 against the original checkpoints: weights sha256, and P_roll, P_1, u_law differences (same GPU through the control part for the six original checkpoints that were
    evaluated again; against the stored values of the other GPU otherwise)"""
    b = json.load(open(b_json)) if os.path.exists(b_json) else None
    out = {"note": "same_gpu: new label minus the control label (original checkpoint evaluated again on the evaluation GPU); stored: new label minus the stored value of the original (RTX 3090 in b.json / stage2.json)", "cells": {}}
    for seed in range(4):
        for ep in (10, 14, 15):
            new = f"mid4L_s{seed}_e{ep}"
            if new not in cols:
                continue
            cell = {"weights": None, "same_gpu": None, "stored": None}
            op, np_ = ORIG_STATE.get((seed, ep)), os.path.join(train_dir, "out", f"train_cloth_sim_h1f5_mid4_s{seed}_ep{ep}.pt")
            if op and os.path.exists(op) and os.path.exists(np_):
                cell["weights"] = {"original": op, "original_sha256": sha256(op), "retrained": np_, "retrained_sha256": sha256(np_)}
                cell["weights"]["sha256_equal"] = bool(cell["weights"]["original_sha256"] == cell["weights"]["retrained_sha256"])
                cell["weights"]["max_abs_tensor_difference"] = weight_difference(op, np_)
            def diffs(other):
                d = {}
                for meas, sizes in (("P_roll", SIZES), ("P_1", SIZES), ("u_law_roll", U_SIZES), ("u_law_one", U_SIZES)):
                    v = [(s, cols[new][s][meas]["value"] - other[s][meas]["value"]) for s in sizes if s in cols[new] and meas in cols[new][s] and s in other and meas in other[s]]
                    if v:
                        a = [abs(x) for _, x in v]
                        d[meas] = {"max_abs": max(a), "mean_abs": float(np.mean(a)), "worst_size": v[int(np.argmax(a))][0], "by_size": {s: x for s, x in v}, "n_sizes": len(v)}
                # D of the four trained sizes
                if all(s in cols[new] and s in other for s in MID4):
                    d["D_roll"] = {"new": float(np.mean([abs(cols[new][s]["P_roll"]["value"] - 1) for s in MID4])), "other": float(np.mean([abs(other[s]["P_roll"]["value"] - 1) for s in MID4]))}
                    d["D_roll"]["difference"] = d["D_roll"]["new"] - d["D_roll"]["other"]
                return d
            ctrl = f"mid4_s{seed}_e{ep}"
            if ctrl in cols:
                cell["same_gpu"] = {"label": ctrl, **diffs(cols[ctrl])}
            if b:
                st = b["columns"].get(ctrl) or b["reference_columns"].get(ctrl)
                if st:
                    cell["stored"] = {"label": ctrl, **diffs(st)}
            out["cells"][f"s{seed}_e{ep}"] = cell
    return out


def weight_difference(pa, pb):
    """largest |difference| over the tensors of the three trained modules of two training states (torch when it can be imported, else None)"""
    try:
        import torch
    except Exception:
        return None
    A, B = torch.load(pa, map_location="cpu"), torch.load(pb, map_location="cpu")
    m = 0.0
    for mod in ("predictor", "action_encoder", "proprio_encoder"):
        for k in A[mod]:
            m = max(m, float((A[mod][k].double() - B[mod][k].double()).abs().max()))
    return m


def vl1_and_training(train_dir):
    """VL1 per run: the epoch-0 validation loss against the original run of the seed (relative <= 1e-4) from the log (and the watcher's summary); the step counts and the checkpoint check of every run"""
    vl1, tr = {}, {}
    for arm, seeds in SEEDS.items():
        for s in seeds:
            name = f"{arm}_s{s}"
            log = os.path.join(train_dir, "out", f"train_cloth_sim_h1f5_{arm}_s{s}.jsonl")
            recs = read_jsonl(log)
            e0 = [r for r in recs if r.get("epoch") == 0 and "val_z_visual_loss" in r]
            last = [r for r in recs if "steps_total" in r]
            v = e0[0]["val_z_visual_loss"] if e0 else None
            rel = None if v is None else abs(v - VL1_REF[s]) / VL1_REF[s]
            vl1[name] = {"log": log if os.path.exists(log) else None, "epoch0_val_z_visual_loss": v, "reference_original_run_of_the_seed": VL1_REF[s], "relative_difference": rel, "tolerance": 1e-4, "pass": (None if rel is None else bool(rel <= 1e-4))}
            wp = os.path.join(train_dir, f"vl_checks_{name}.json")
            if os.path.exists(wp):
                w = json.load(open(wp))
                vl1[name]["watcher_summary"] = {"path": wp, "sha256": sha256(wp), "vl1": w.get("vl1"), "validation_losses_epoch0": {k: w["validation_losses_epoch0"].get(k) for k in ("keys_compared", "largest_relative_difference", "all_within_tolerance")} if w.get("validation_losses_epoch0") else None}
            cp = os.path.join(train_dir, "check", f"run_{name}.json")
            tr[name] = {"last_epoch": last[-1]["epoch"] if last else None, "steps_total_last_epoch": last[-1]["steps_total"] if last else None, "driver_done": (open(os.path.join(train_dir, f"DRIVER_DONE_{name}")).read().strip() if os.path.exists(os.path.join(train_dir, f"DRIVER_DONE_{name}")) else None),
                        "run_check": ({"path": cp, "sha256": sha256(cp), "pass": json.load(open(cp)).get("pass"), "n_checkpoints": json.load(open(cp))["checks"].get("n_checkpoints")} if os.path.exists(cp) else None)}
    return {"note": "epoch-0 validation loss of every run against the original run of the same seed (all9 seeds 1 and 2: the mid4 value of that seed; same validation set)", "runs": vl1, "n_pass": int(sum(1 for r in vl1.values() if r["pass"] is True)),
            "n_runs": len(vl1)}, tr


def completeness(data, info, train_dir, runs, planned):
    """VL6: the planned labels exist, nine sizes, 100 episodes each; the planned training checkpoints exist"""
    out = {"runs": {}}
    for arm in runs:
        for r in runs[arm]:
            labs = [l for l, i in info.items() if i["run"] == r]
            have = sorted(info[l]["epoch"] for l in labs)
            parts = {data.label[l]["part"] for l in labs}
            sizes_ok = bool(parts and all(p.sizes == SIZES for p in parts))
            n_ok = bool(parts and all(len(p.z[f"{s}/kf"]) == 100 for p in parts for s in p.sizes))
            out["runs"][r] = {"epochs_present": have, "epochs_planned": planned[r], "epochs_missing": [e for e in planned[r] if e not in have], "nine_sizes": sizes_ok, "episodes_100_each": n_ok,
                              "training_checkpoints": sorted(int(os.path.basename(f).split("_ep")[1][:-3]) for f in glob.glob(os.path.join(train_dir, "out", f"train_cloth_sim_h1f5_{arm}_s{r.split('_s')[1]}_ep*.pt")))}
    out["pass"] = bool(all(not v["epochs_missing"] and v["nine_sizes"] and v["episodes_100_each"] for v in out["runs"].values()))
    return out


METRICS5 = ("E1", "val_loss", "M_MSE", "P_1", "P_roll")


def metric_of(cols_label_size, meas):
    c = cols_label_size.get({"E1": "E1", "M_MSE": "M_MSE", "P_1": "P_1", "P_roll": "P_roll"}[meas]) if meas != "val_loss" else None
    return None if c is None else c["value"]


def all9_reference(cols, info, train_dir, runs):
    """per size and seed: E1, validation loss, M-MSE, P_1, P_roll of all9 at epochs 10, 15, 30 (+ the mean of the seeds)"""
    out = {}
    vl = {s: val_losses(train_dir, "all9", s) for s in SEEDS["all9"]}
    for ep in (10, 15, 30):
        out[f"ep{ep}"] = {}
        for size in SIZES:
            per = {}
            for s in SEEDS["all9"]:
                lab = f"all9_s{s}_e{ep}"
                c = cols.get(lab, {}).get(size)
                per[str(s)] = {"E1": c["E1"] if c else None, "M_MSE": c["M_MSE"] if c else None, "P_1": c["P_1"] if c else None, "P_roll": c["P_roll"] if c else None, "val_loss": vl[s].get(ep, {}).get(size)}
            mean = {m: mean_or_none([(per[k][m]["value"] if isinstance(per[k][m], dict) else per[k][m]) if per[k][m] is not None else None for k in per]) for m in METRICS5}
            out[f"ep{ep}"][size] = {"per_seed": per, "seed_mean": mean, "n_seeds": int(sum(1 for k in per if per[k]["P_roll"] is not None))}
    return out


def arm_means_stage2(stage2_json):
    """seed means of the four 15-epoch arms from stage2.json (E1, M_MSE, P_roll, P_1) and the training logs (val_loss): {arm: {epoch: {size: {metric: mean}}}}"""
    import extract_losses as EL
    s2 = json.load(open(stage2_json))
    logs = EL.read_logs()
    out = {}
    for arm in ("ind_only", "ind_a026", "ind_a248", "ref"):
        out[arm] = {}
        for ep in (10, 15):
            labs = [l for l, v in s2["labels"].items() if v["arm"] == arm and v["epoch"] == ep]
            seeds = sorted(s2["labels"][l]["seed"] for l in labs)
            out[arm][ep] = {"seeds": seeds, "sizes": {}}
            for size in SIZES:
                row = {}
                for m, key in (("E1", "E1"), ("M_MSE", "M_MSE"), ("P_1", "P_1"), ("P_roll", "P_roll")):
                    row[m] = mean_or_none([s2["rows"][size][l][key]["value"] for l in labs])
                vals = [logs[(arm, sd)]["epochs"][ep].get(f"val_{size}_test_z_visual_loss") for sd in seeds if (arm, sd) in logs and ep in logs[(arm, sd)]["epochs"]]
                row["val_loss"] = mean_or_none(vals)
                out[arm][ep]["sizes"][size] = row
    return out


def gaps(cols, info, train_dir, runs, ref9, stage2_json):
    """untrained gap (arm value - all9 mean, same size and epoch; trained cells too) and episode-count gap (all9 - mid4 at the four common sizes)"""
    out = {"untrained_gap": {}, "episode_count_gap": {}}
    arms = {}
    try:
        arms = arm_means_stage2(stage2_json)
    except Exception as e:  # the Stage 2 sources are not there (a test): the gap of the 15-epoch arms is not made
        out["untrained_gap_note"] = f"15-epoch arms not read: {e!r}"
    vlm = {s: val_losses(train_dir, "mid4", s) for s in SEEDS["mid4"]}
    mid4 = {}
    for ep in (10, 15, 30):
        mid4[ep] = {"seeds": [s for s in SEEDS["mid4"] if f"mid4L_s{s}_e{ep}" in cols], "sizes": {}}
        for size in SIZES:
            row = {}
            for m, key in (("E1", "E1"), ("M_MSE", "M_MSE"), ("P_1", "P_1"), ("P_roll", "P_roll")):
                row[m] = mean_or_none([cols[f"mid4L_s{s}_e{ep}"][size][key]["value"] for s in mid4[ep]["seeds"] if size in cols[f"mid4L_s{s}_e{ep}"]])
            row["val_loss"] = mean_or_none([vlm[s].get(ep, {}).get(size) for s in mid4[ep]["seeds"]])
            mid4[ep]["sizes"][size] = row
    arms["mid4_30"] = mid4
    case_arm = {"ind_only": "ind_only", "ind_a026": "ind_a026", "ind_a248": "ind_a248", "ref": "ref", "mid4_30": "mid4"}
    for arm, byep in arms.items():
        out["untrained_gap"][arm] = {}
        for ep, d in byep.items():
            r9 = ref9.get(f"ep{ep}")
            if not r9:
                continue
            out["untrained_gap"][arm][f"ep{ep}"] = {"seeds": d["seeds"], "cells": {}}
            for size in SIZES:
                cell = {"case": L.case_of(case_arm[arm], size), "metrics": {}}
                for m in METRICS5:
                    a, b9 = d["sizes"][size][m], r9[size]["seed_mean"][m]
                    cell["metrics"][m] = {"arm": a, "all9": b9, "gap": (None if a is None or b9 is None else a - b9)}
                out["untrained_gap"][arm][f"ep{ep}"]["cells"][size] = cell
    for ep in (15, 30):
        r9 = ref9.get(f"ep{ep}")
        if not r9 or ep not in mid4:
            continue
        out["episode_count_gap"][f"ep{ep}"] = {}
        for size in MID4:
            m4 = mid4[ep]["sizes"][size]
            out["episode_count_gap"][f"ep{ep}"][size] = {m: {"all9": r9[size]["seed_mean"][m], "mid4": m4[m], "gap": (None if r9[size]["seed_mean"][m] is None or m4[m] is None else r9[size]["seed_mean"][m] - m4[m])} for m in METRICS5}
    return out


def reference_rows(data_ref, W, ref):
    """Real, Enc->Dec and copy rows of every size (as analyze_b.py)"""
    rows = {}
    for size in data_ref.sizes:
        rp = data_ref.reference_part(size)
        base = L.size_error_rows_reference(rp, size, W[size][0], W[size][1])
        r = {name: {k: band(v) for k, v in d.items()} for name, d in base.items()}
        if size in ref["size_table_9_2"]:
            one = np.ones(len(W[size][0]))
            r["real"]["u_law_roll"], r["real"]["u_law_one"] = band(AM.ln_ratio(one, ref["size_table_9_2"][size]["Q_law_roll"])), band(AM.ln_ratio(one, ref["size_table_9_2"][size]["Q_law_one"]))
            r["recon"]["u_law_roll"], r["recon"]["u_law_one"] = band(AM.ln_ratio(base["recon"]["P_roll"], ref["size_table_9_2"][size]["Q_law_roll"])), band(AM.ln_ratio(base["recon"]["P_1"], ref["size_table_9_2"][size]["Q_law_one"]))
        if size in AB.E1_SIZES:
            tab = ref["e1_table_9_4"][size]
            for name in ("real", "copy"):
                r[name]["v"] = band((base[name]["E1"] - tab["L"]) / tab["D_law"])
        rows[size] = r
    return rows


# ------------------------------------------------------------------ tables ------------------------------------------------------------------
def f3(v, d=3):
    return "–" if v is None else f"{v:.{d}f}"


def bt(b, d=3):
    return "–" if not b or b.get("value") is None else f"{b['value']:.{d}f} [{b['lo']:.{d}f}, {b['hi']:.{d}f}]"


def tables(doc):
    T = ["# Values of the 30-epoch runs (analyze_longer.py; numbers only, no verdict)", ""]
    T += [f"Partial: {doc['partial']} (missing labels: {len(doc['missing_labels'])}). D = mean |P_roll − 1| over the trained sizes, dP = mean |P_roll(e) − P_roll(e−1)|; windows W1 = epochs 11–15, W2 = epochs 26–30; "
          "ratios r = W2 / W1; intervals = episode bootstrap (not used by the conditions).", ""]
    for arm, title in (("mid4", "mid4 (0.60, 0.80, 1.25, 1.60), seeds 0–3"), ("all9", "all9 (nine sizes), seeds 1, 2")):
        for meas, mname in (("P_roll", "rollout P_roll"), ("P_1", "one step P_1")):
            a = doc[arm][meas]
            T += [f"## {title}: {mname}", "", "| | W1 | W2 | r = W2 / W1 |", "|---|---|---|---|"]
            for kind, nm in (("D", "D"), ("F", "dP")):
                T.append(f"| {nm} (all runs) | {bt(a['windows'][f'{kind}_W1']['overall'])} | {bt(a['windows'][f'{kind}_W2']['overall'])} | {bt(a[f'r_{kind}']['band']) if a[f'r_{kind}']['defined'] else 'not defined'} |")
            T += ["", "| run | D W1 | D W2 | D down | dP W1 | dP W2 | dP down | r_D | r_F |", "|---|---|---|---|---|---|---|---|---|"]
            for r in a["runs"]:
                g = lambda k, w: a["windows"][f"{k}_{w}"]["by_run"].get(r)
                T.append(f"| {r} | {f3(g('D', 'W1') and g('D', 'W1')['value'])} | {f3(g('D', 'W2') and g('D', 'W2')['value'])} | {a['r_D']['per_run_direction_W2_below_W1'].get(r)} | "
                         f"{f3(g('F', 'W1') and g('F', 'W1')['value'])} | {f3(g('F', 'W2') and g('F', 'W2')['value'])} | {a['r_F']['per_run_direction_W2_below_W1'].get(r)} | {f3(a['r_D']['per_run'].get(r))} | {f3(a['r_F']['per_run'].get(r))} |")
            T += ["", f"In-range (all sizes 0.90–1.10): W1 {a['in_range']['W1']['count']} of {a['in_range']['W1']['available']} (planned {a['in_range']['W1']['planned']}), W2 {a['in_range']['W2']['count']} of {a['in_range']['W2']['available']} (planned {a['in_range']['W2']['planned']}).", ""]
            if meas == "P_roll":
                for k, nm in (("hypothesis_D", "H-L1" if arm == "mid4" else "H-L1n"), ("hypothesis_F", "H-L2" if arm == "mid4" else "H-L2n")):
                    h = a[k]
                    T.append(f"- {nm}: r = {f3(h['r'])}, runs down {h['n_runs_down']} of {h['n_runs']} (need {h['need_runs_down']}): condition true {h['condition_true']}, condition false {h['condition_false']}" + (f" ({h['reason']})" if h.get('reason') else ""))
                if arm == "mid4":
                    h0 = doc["mid4"]["hypothesis_H_L0"]
                    T.append(f"- H-L0: condition true {h0['condition_true']}, condition false {h0['condition_false']}")
                T.append("")
    h3 = doc["mid4"]["H_L3_and_classes"]
    if h3.get("H_L3"):
        T += ["## H-L3 and the classes at epochs 29 and 30 (mid4 seeds 0–3)", "", f"H-L3: 2.48 rollout class {h3['H_L3']['2.48_P_roll_class']}, one-step class {h3['H_L3']['2.48_P_1_class']}: condition true {h3['H_L3']['condition_true']}, condition false {h3['H_L3']['condition_false']}", "",
              "| size | rollout class | one-step class | E1 class |", "|---|---|---|---|"]
        for s in U_SIZES:
            T.append(f"| {SIZE_NAME[s]} | {h3['size_classes'][s]['P_roll']['class']} | {h3['size_classes'][s]['P_1']['class']} | {h3['e1_classes'].get(s, {}).get('class', '–')} |")
        T.append("")
    T += ["## Checks", "", "| Check | Result |", "|---|---|"]
    c = doc["checks"]
    T.append(f"| VL1 initial state | {c['VL1_initial_state']['n_pass']} of {c['VL1_initial_state']['n_runs']} runs within 1e-4 |")
    T.append(f"| VL2 milestone neutrality | {c['VL2_milestone_neutrality'].get('pass')} |")
    T.append(f"| VL4 evaluation GPU | {c['VL4_evaluation_gpu'].get('pass')} (largest difference {c['VL4_evaluation_gpu'].get('largest_abs_diff')}) |")
    T.append(f"| VL5 trained sizes (VB1 values) | {c['VL5_trained_sizes']['n_pass']} of {c['VL5_trained_sizes']['n_rows']} run-checkpoints within the bounds; none left out |")
    T.append(f"| VL6 completeness | {c['VL6_completeness']['pass']} |")
    T += ["", "## Rerun control (VL3): retrained against the original, P_roll and P_1 differences", "", "| run, epoch | weights equal | max tensor diff | same GPU: P_roll max | P_1 max | stored (RTX 3090): P_roll max | P_1 max |", "|---|---|---|---|---|---|---|"]
    for k, cell in doc["rerun_control"]["cells"].items():
        w, sg, st = cell["weights"], cell["same_gpu"], cell["stored"]
        T.append(f"| {k} | {w['sha256_equal'] if w else '–'} | {f3(w['max_abs_tensor_difference'], 6) if w and w['max_abs_tensor_difference'] is not None else '–'} | {f3(sg['P_roll']['max_abs']) if sg and 'P_roll' in sg else '–'} | "
                 f"{f3(sg['P_1']['max_abs']) if sg and 'P_1' in sg else '–'} | {f3(st['P_roll']['max_abs']) if st and 'P_roll' in st else '–'} | {f3(st['P_1']['max_abs']) if st and 'P_1' in st else '–'} |")
    T += ["", "## all9: reference values (seed mean) at epochs 10, 15, 30", ""]
    for ep in ("ep10", "ep15", "ep30"):
        T += [f"### {ep}", "", "| size | E1 | val loss | M-MSE | P_1 | P_roll |", "|---|---|---|---|---|---|"]
        for s in SIZES:
            m = doc["all9_reference"][ep][s]["seed_mean"]
            T.append(f"| {SIZE_NAME[s]} | {f3(m['E1'])} | {f3(m['val_loss'], 4)} | {f3(m['M_MSE'], 2)} | {f3(m['P_1'])} | {f3(m['P_roll'])} |")
        T.append("")
    T += ["## Untrained gap (E1: arm − all9, seed means; case T trained, I, B, O not trained)", ""]
    for arm, byep in doc["gaps"]["untrained_gap"].items():
        for ep, d in byep.items():
            T += [f"### {arm} {ep} (seeds {d['seeds']})", "", "| size | case | arm E1 | all9 E1 | gap E1 | gap val loss | gap P_roll |", "|---|---|---|---|---|---|---|"]
            for s in SIZES:
                c_ = d["cells"][s]
                T.append(f"| {SIZE_NAME[s]} | {c_['case']} | {f3(c_['metrics']['E1']['arm'])} | {f3(c_['metrics']['E1']['all9'])} | {f3(c_['metrics']['E1']['gap'])} | {f3(c_['metrics']['val_loss']['gap'], 4)} | {f3(c_['metrics']['P_roll']['gap'])} |")
            T.append("")
    T += ["## Episode-count gap (all9 − mid4 at the four common sizes)", ""]
    for ep, d in doc["gaps"]["episode_count_gap"].items():
        T += [f"### {ep}", "", "| size | E1 gap | val loss gap | M-MSE gap | P_1 gap | P_roll gap |", "|---|---|---|---|---|---|"]
        for s in MID4:
            g = d[s]
            T.append(f"| {SIZE_NAME[s]} | {f3(g['E1']['gap'])} | {f3(g['val_loss']['gap'], 4)} | {f3(g['M_MSE']['gap'], 2)} | {f3(g['P_1']['gap'])} | {f3(g['P_roll']['gap'])} |")
        T.append("")
    T += ["## Real, Enc→Dec and copy rows (P_roll, P_1, E1)", "", "| size | Real | Enc→Dec P_roll | Enc→Dec P_1 | copy E1 |", "|---|---|---|---|---|"]
    for s in SIZES:
        r = doc["rows"][s]
        T.append(f"| {SIZE_NAME[s]} | 1 | {bt(r['recon']['P_roll'])} | {bt(r['recon']['P_1'])} | {bt(r['copy']['E1'])} |")
    return "\n".join(T) + "\n"


def make_figures(doc, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(fig_dir, exist_ok=True)
    cols, info = doc["columns"], doc["labels"]
    pal = ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974", "#64B5CD", "#8C613C", "#DA8BC3", "#797979"]
    for arm, sizes, seeds, fname in (("mid4", MID4, SEEDS["mid4"], "fig_mid4_p_roll.png"), ("all9", SIZES, SEEDS["all9"], "fig_all9_p_roll.png")):
        n = len(seeds)
        fig, axes = plt.subplots(2 if arm == "mid4" else 1, n, figsize=(3.4 * n, 5.6 if arm == "mid4" else 3.2), squeeze=False, sharex=True)
        for j, s in enumerate(seeds):
            run = f"{LABEL_TAG[arm]}_s{s}"
            ax = axes[0][j]
            for k, size in enumerate(sizes):
                pts = [(info[l]["epoch"], cols[l][size]["P_roll"]["value"]) for l in cols if info[l]["run"] == run and size in cols[l]]
                pts.sort()
                if pts:
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", ms=3, lw=1.1, color=pal[k % len(pal)], label=SIZE_NAME[size])
            ax.axhline(1.0, color="black", lw=1.0)
            ax.axhline(BOUNDS[0], color="grey", lw=0.8, ls="--")
            ax.axhline(BOUNDS[1], color="grey", lw=0.8, ls="--")
            ax.set_title(f"{arm} seed {s}", fontsize=9)
            if j == 0:
                ax.set_ylabel("P_roll (Real = 1)")
                ax.legend(fontsize=6, ncol=2)
            if arm == "mid4":
                ax2 = axes[1][j]
                for tag, key, ls in (("rollout", "u_law_roll", "-"), ("one step", "u_law_one", "--")):
                    pts = sorted((info[l]["epoch"], cols[l]["a248"][key]["value"]) for l in cols if info[l]["run"] == run and "a248" in cols[l] and key in cols[l]["a248"])
                    if pts:
                        ax2.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", ms=3, lw=1.1, ls=ls, color="#C44E52", label=f"2.48 {tag}")
                ax2.axhline(0, color="black", lw=1.0)
                ax2.axhline(1 / 3, color="grey", lw=0.8, ls="--")
                ax2.axhline(2 / 3, color="grey", lw=0.8, ls="--")
                if j == 0:
                    ax2.set_ylabel("u_law at 2.48")
                    ax2.legend(fontsize=6)
                ax2.set_xlabel("epoch")
            else:
                ax.set_xlabel("epoch")
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, fname), dpi=150)
        plt.close(fig)


# ------------------------------------------------------------------ self test ------------------------------------------------------------------
def selftest():
    """hand-made inputs for the arithmetic; the plumbing against the values of test B; a stand-in end-to-end run"""
    ok, n = True, 0

    def expect(cond, what):
        nonlocal ok, n
        n += 1
        if not cond:
            ok = False
            print(f"FAIL: {what}")
        else:
            print(f"ok:   {what}")

    K = 5  # draws
    def arr(x):
        return np.full(K + 1, float(x))

    def make(f_of, runs=("r0", "r1", "r2", "r3"), sizes=MID4, epochs=EVAL_EPOCHS):
        return {r: {e: {s: arr(f_of(r, e, s)) for s in sizes} for e in epochs} for r in runs}
    runs = ["r0", "r1", "r2", "r3"]
    # 1. every epoch equal: F = 0, r_F not defined, D constant
    PD = make(lambda r, e, s: 1.07)
    a = arm_arithmetic(PD, runs, MID4, 3, "eq")
    expect(abs(a["windows"]["F_W1"]["overall"]["value"]) < 1e-15 and abs(a["windows"]["F_W2"]["overall"]["value"]) < 1e-15, "all epochs equal: F_W1 = F_W2 = 0")
    expect(a["r_F"]["defined"] is False and a["r_F"]["band"] is None and a["hypothesis_F"]["undefined"] is True and a["hypothesis_F"]["condition_true"] is False and a["hypothesis_F"]["condition_false"] is False, "all epochs equal: r_F is not defined and marked (neither condition)")
    expect(abs(a["windows"]["D_W1"]["overall"]["value"] - 0.07) < 1e-12 and abs(a["r_D"]["band"]["value"] - 1.0) < 1e-12, "all epochs equal: D = 0.07, r_D = 1")
    expect(a["hypothesis_D"]["condition_true"] is False and a["hypothesis_D"]["condition_false"] is True, "all epochs equal: r_D = 1 >= 0.8 -> H-L1 condition false")
    # 2. the error of W2 is half of W1: r_D 0.5 (errors that are exact in binary, so that the thresholds are met exactly)
    PD = make(lambda r, e, s: 1.0 + (0.125 if e <= 15 else 0.0625))
    a = arm_arithmetic(PD, runs, MID4, 3, "half")
    expect(a["r_D"]["band"]["value"] == 0.5, "W2 error half of W1: r_D = 0.5")
    expect(a["hypothesis_D"]["condition_true"] is True and a["hypothesis_D"]["condition_false"] is False and a["hypothesis_D"]["n_runs_down"] == 4, "r_D = 0.5, four runs down -> H-L1 condition true (0.5 included)")
    expect(all(v is True for v in a["r_D"]["per_run_direction_W2_below_W1"].values()), "per-run direction: every run down")
    # 3. r_D 0.8 and in between; three of four runs down needed
    PD = make(lambda r, e, s: 1.0 + (0.3125 if e <= 15 else 0.25))
    a = arm_arithmetic(PD, runs, MID4, 3, "p8")
    expect(a["r_D"]["band"]["value"] == 0.8 and a["hypothesis_D"]["condition_false"] is True and a["hypothesis_D"]["condition_true"] is False, "r_D = 0.8: condition false (0.8 included)")
    PD = make(lambda r, e, s: 1.0 + (0.3125 if e <= 15 else 0.1875))
    a = arm_arithmetic(PD, runs, MID4, 3, "p6")
    expect(abs(a["r_D"]["band"]["value"] - 0.6) < 1e-12 and a["hypothesis_D"]["condition_false"] is False and a["hypothesis_D"]["condition_true"] is False, "r_D = 0.6: neither condition")
    PD = make(lambda r, e, s: 1.0 + (0.125 if e <= 15 else (0.125 if r == "r0" else 0.0)))
    a = arm_arithmetic(PD, runs, MID4, 3, "r0flat")
    expect(a["r_D"]["per_run_direction_W2_below_W1"]["r0"] is False and a["hypothesis_D"]["n_runs_down"] == 3 and a["r_D"]["band"]["value"] == 0.25 and a["hypothesis_D"]["condition_true"] is True, "r0 equal (not down), three runs down, r_D = 0.25: true")
    PD = make(lambda r, e, s: 1.0 + (0.125 if e <= 15 else (0.0 if r in ("r1", "r2") else 0.125)))
    a = arm_arithmetic(PD, runs, MID4, 3, "twodown")
    expect(a["hypothesis_D"]["n_runs_down"] == 2 and a["r_D"]["band"]["value"] == 0.5 and a["hypothesis_D"]["condition_true"] is False, "r_D = 0.5 but only two runs down: not true")
    # 4. dP: alternating +-0.02 between neighbouring epochs in W1 and +-0.01 in W2: F ratio 0.5; epochs 20 (no neighbour 19, 21) has no pair
    PD = make(lambda r, e, s: 1.0 + (0.02 * (-1) ** e if e <= 15 else 0.01 * (-1) ** e))
    a = arm_arithmetic(PD, runs, MID4, 3, "alt")
    expect(abs(a["windows"]["F_W1"]["overall"]["value"] - 0.04) < 1e-12 and abs(a["windows"]["F_W2"]["overall"]["value"] - 0.02) < 1e-12 and abs(a["r_F"]["band"]["value"] - 0.5) < 1e-12, "dP of an alternating series: W1 0.04, W2 0.02, r_F 0.5")
    expect(a["windows"]["F_W1"]["n_values"] == 20 and a["windows"]["D_W2"]["n_values"] == 20, "twenty values per window (four seeds x five epochs)")
    # 5. in-range counts
    PD = make(lambda r, e, s: 1.10 if (r == "r0" and e == 12) else (1.1000001 if (r == "r1" and e == 11) else 1.0))
    a = arm_arithmetic(PD, runs, MID4, 3, "inr")
    expect(a["in_range"]["W1"]["count"] == 19 and a["in_range"]["W2"]["count"] == 20, "in-range counts: 1.10 is inside, 1.1000001 outside (19 of 20 in W1, 20 of 20 in W2)")
    # 6. an incomplete window: conditions null
    PD = make(lambda r, e, s: 1.0 + (0.10 if e <= 15 else 0.05))
    del PD["r3"][27]
    a = arm_arithmetic(PD, runs, MID4, 3, "inc")
    expect(a["hypothesis_D"]["condition_true"] is None and a["hypothesis_D"]["condition_false"] is None and a["windows"]["D_W2"]["complete"] is False and a["windows"]["D_W2"]["missing"] == [["r3", 27]], "a missing run-checkpoint: window incomplete, conditions null")
    # 7. the plumbing against test B: the part of test B gives u_law and v of b.json
    b = json.load(open(f"{ROOT}/results/lab/cloth_mid4_seeds03/values/b.json"))
    data_ref = L.Data(STAGE_PARTS)
    data_b = L.Data([AB.B_PART])
    ref = DS.reference_numbers(json.load(open(f"{ROOT}/results/cloth_sim_exp/results_seeds.json")))
    W = {s: (L.weights(len(data_ref.reference_part(s).arr(s, "px/real")), L.B_RATIO, s), L.weights(len(data_ref.reference_part(s).arr(s, "px/real")), L.B_MEAN, s)) for s in data_ref.sizes}
    labs = ["mid4_s0_e15", "mid4_s3_e14"]
    dr = collect_l(data_b, labs, W)
    worst = 0.0
    cells = 0
    for lab in labs:
        c = label_cols(dr[lab], ref)
        for size, cc in c.items():
            for key in ("P_roll", "P_1", "E1", "u_law_roll", "u_law_one", "v"):
                if key in cc:
                    for part in ("value", "lo", "hi"):
                        worst, cells = max(worst, abs(cc[key][part] - b["columns"][lab][size][key][part])), cells + 1
    expect(cells > 200 and worst <= 1e-9, f"test B part: u_law, v, P, E1 (value, lo, hi) of two labels equal b.json ({cells} numbers, largest difference {worst:.1e})")
    # 8. end to end with stand-in parts (the same arrays under the names of the new labels); the values have no meaning, the structure is checked
    import tempfile
    tmp = tempfile.mkdtemp(prefix="longer_standin_")
    parts = make_standin_parts(tmp)
    out = os.path.join(tmp, "res")
    doc = analyze(parts, out, os.path.join(tmp, "no_train"), allow_partial=False, figures=False, ref_parts=STAGE_PARTS)
    d = json.load(open(os.path.join(out, "values", "longer.json")))
    expect(d["partial"] is False and d["mid4"]["P_roll"]["hypothesis_D"]["condition_true"] is not None, "stand-in parts: complete, conditions computed")
    expect(d["mid4"]["P_roll"]["r_F"]["defined"] is False, "stand-in parts (the same arrays at every epoch): r_F not defined")
    expect(abs(d["mid4"]["P_roll"]["r_D"]["band"]["value"] - 1.0) < 1e-9, "stand-in parts: r_D = 1")
    expect(d["mid4"]["H_L3_and_classes"]["complete"] is True and d["mid4"]["H_L3_and_classes"].get("H_L3") is not None, "stand-in parts: H-L3 over eight run-checkpoints")
    expect(os.path.exists(os.path.join(out, "tables_longer.md")), "tables_longer.md written")
    print(f"selftest: {n} checks, {'all pass' if ok else 'FAILED'}")
    return 0 if ok else 1


def make_standin_parts(tmp):
    """parts with the labels of the new runs made from the arrays of test B (seeds 0, 3) and Stage 2 (seeds 1, 2, all9): the same arrays at every epoch. Only for the self test."""
    import numpy as np
    src = {0: (AB.B_PART, "mid4_s0_e15"), 3: (AB.B_PART, "mid4_s3_e15"), 1: (f"{ROOT}/runs/lab/cloth_multisize/stage2/eval/part_mid4.npz", "mid4_s1_e15"), 2: (f"{ROOT}/runs/lab/cloth_multisize/stage2/eval/part_mid4.npz", "mid4_s2_e15")}
    out = []
    plan = [("mid4", s, f"part_mid4_s{s}.npz", f"mid4L_s{s}", src[s]) for s in range(4)] + [("all9", s, f"part_all9_s{s}.npz", f"all9_s{s}", src[s]) for s in (1, 2)]
    for arm, s, fname, prefix, (sp, slabel) in plan:
        z = np.load(sp)
        meta = json.loads(str(z["meta"]))
        new, models, cks = {}, {}, {}
        for k in z.files:
            if k == "meta":
                continue
            if k.endswith("/" + slabel):
                head = k[: -len(slabel)]
                for e in EVAL_EPOCHS:
                    new[f"{head}{prefix}_e{e}"] = z[k]
            elif any(k.endswith("/" + l) for l in meta["models"]):
                continue
            else:
                new[k] = z[k]
        for e in EVAL_EPOCHS:
            models[f"{prefix}_e{e}"] = [f"train_cloth_sim_h1f5_{prefix}", e]
            cks[f"{prefix}_e{e}"] = {"path": "stand-in", "bytes": 0, "sha256": "0" * 64}
        meta2 = dict(meta, models=models, checkpoints=cks)
        new["meta"] = np.array(json.dumps(meta2))
        path = os.path.join(tmp, fname)
        np.savez(path, **new)
        out.append(path)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--parts_dir", default=f"{ROOT}/runs/lab/cloth_mid4_longer/leval/eval")
    ap.add_argument("--parts", default=None, help="the parts (comma separated) instead of those of --parts_dir")
    ap.add_argument("--train_dir", default=f"{ROOT}/runs/lab/cloth_mid4_longer/train")
    ap.add_argument("--out_dir", default=f"{ROOT}/results/lab/cloth_mid4_longer")
    ap.add_argument("--allow_partial", action="store_true")
    ap.add_argument("--no_figures", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    parts = a.parts.split(",") if a.parts else sorted(glob.glob(os.path.join(a.parts_dir, "part_mid4_s*.npz")) + glob.glob(os.path.join(a.parts_dir, "part_all9_s*.npz")) + glob.glob(os.path.join(a.parts_dir, "part_ctrl.npz")))
    if not parts:
        raise SystemExit(f"no part in {a.parts_dir}")
    doc = analyze(parts, a.out_dir, a.train_dir, allow_partial=a.allow_partial, figures=not a.no_figures)
    print(f"analyze_longer: {len(doc['labels'])} labels, partial {doc['partial']}, written {a.out_dir}/values/longer.json and tables_longer.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
