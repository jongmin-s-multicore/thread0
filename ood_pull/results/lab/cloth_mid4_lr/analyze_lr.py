"""CS4 of design 20261119_cloth_mid4_lr_schedule (sections 7 and 9; Coder 2026-11-19; criteria: results/lab/shared/engineer/20261119_cloth_mid4_lr_schedule.md): the values of the four-size model with the learning rate lowered in the second half
against the constant-learning-rate runs of the 30-epoch test. CPU, numpy only (matplotlib for the figures, optional). Arithmetic only: no verdict sentence is written, only the conditions of design 9 as true, false or neither.
The measures are those of the 30-epoch test: this script imports analyze_longer_g.py (results/lab/cloth_mid4_longer, not changed) for the window arithmetic and ms_lib / analyze_b for P_roll, P_1, E1, u_law and the bootstrap, and registers the label tag
mid4S (the lowered runs) next to mid4L (the constant runs). The independent re-computation (recompute_lr_independent.py) does not import any of them.

Input
  lowered parts   runs/lab/cloth_mid4_lr/leval/eval/part_mid4S_s<seed>.npz: labels mid4S_s<seed>_e<epoch>, epochs 20 and 25-30 (and 10-15 for a seed whose VS1 did not pass)
  constant parts  runs/lab/cloth_mid4_longer/leval/eval/part_mid4_s<seed>.npz: labels mid4L_s<seed>_e<epoch>, epochs 10-15, 20, 25-30. The constant arm is read from these parts so that the bootstrap draws of the two arms are paired (the same
                  resampled episodes: ms_lib.weights has one fixed generator per size); its point values are compared with values/longer.json (constants.matches_longer_json)
  checks          the training records train/check/lr_<run>.json (VS1, VS2), run_<run>.json, place_<run>.json, vl_checks_<run>.json; values/vs3.json, values/vs4_s<seed>.json, values/command_compare.json (CS2); the evaluation parts' meta (GPU names)
Windows: W1 = epochs 11-15 (dP pairs 10->11 ... 14->15), W2 = epochs 26-30 (pairs 25->26 ... 29->30). The lowered run's epochs 10-15 are the constant run's when VS1 passed for the seed (equal weights: json "w1_source"), else its own.
Measures (design 7): D(run, e) = mean over the four trained sizes of |P_roll - 1|; dP(run, e) = mean of |P_roll(e) - P_roll(e-1)|; s(run, e) = mean of (P_roll - 1), the sign kept; D_W2, F_W2 = D and dP averaged over the four seeds and the epochs of W2
(20 values, 25 neighbouring pairs for F: five per seed); q_F = F_W2(lowered) / F_W2(constant), q_D = D_W2(lowered) / D_W2(constant) (primary; intervals from the same 2,000 resampled episodes in both arms); per seed the ratios and the direction
(lowered < constant, point values); s_W2(seed) with its interval; r_D, r_F of the lowered arm (W2 / W1); the transition (epochs 15 and 20), the epoch-30 validation loss and E1, the one-step versions (P_1), in-range counts (all four trained sizes in
0.90-1.10, inclusive), the classes of the sizes 0.26, 0.40, 2.00, 2.48 and the E1 classes at epochs 29 and 30 of the lowered run (the 30-epoch design 9.3 rule through analyze_b.classify3), VS5 (test B's VB1 at the trained sizes; no run-checkpoint is left out).
Conditions (design 9.2, 9.3; "or less" and "or more" include the threshold; condition_true / condition_false, neither = the design says "cannot be told apart"):
  H-S1 true: q_F <= 0.5 and F_W2(lowered) < F_W2(constant) in at least three of four seeds; false: q_F >= 0.8
  H-S2 true: H-S1 true and D_W2(lowered) >= 0.025 and at least three seeds with the same sign of s_W2 and |s_W2| >= 0.010; false: D_W2(lowered) <= 0.020
  H-S0 true: D_W2(lowered) <= 0.020 and D_W2(lowered) < D_W2(constant) in at least three seeds; false: D_W2(lowered) >= 0.025
  H-S3 (8 run-checkpoints: lowered seeds 0-3 at epochs 29 and 30) true: 2.48 rollout partial and 2.48 one step kept; false: rollout kept or clamped, or one step partial or clamped
An incomplete set (--allow_partial) gives the values of what exists: a window that lacks a run-checkpoint is marked "complete": false and its conditions are null.
usage: python results/lab/cloth_mid4_lr/analyze_lr.py [--parts_dir runs/lab/cloth_mid4_lr/leval/eval] [--constant_parts_dir runs/lab/cloth_mid4_longer/leval/eval] [--train_dir runs/lab/cloth_mid4_lr/train]
         [--out_dir results/lab/cloth_mid4_lr] [--allow_partial] [--no_figures] [--selftest]
Output: <out_dir>/values/lr.json (no time stamp), values/lr_run.json (time, sha256), tables_lr.md, figures/*.png. Exit code 0.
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
for p in (MS, f"{ROOT}/results/lab/cloth_mid4_seeds03", f"{ROOT}/results/lab/analysis/loss_table", f"{ROOT}/results/lab/cloth_mid4_longer"):
    sys.path.insert(0, p)
import analyze_ms as AM  # noqa: E402
import ms_design as DS  # noqa: E402
import ms_lib as L  # noqa: E402
import analyze_b as AB  # noqa: E402
import analyze_longer_g as G  # noqa: E402  (the 30-epoch analysis; registers the label tag mid4L)

SIZES = list(L.SIZES)
MID4 = ["a060", "a080", "a125", "a160"]
U_SIZES = list(G.U_SIZES)
SEEDS = [0, 1, 2, 3]
WINDOWS = {"W1": list(range(11, 16)), "W2": list(range(26, 31))}
FIRST_HALF = [10, 11, 12, 13, 14, 15]
LOWERED_EPOCHS = [20, 25, 26, 27, 28, 29, 30]
Q_TRUE, Q_FALSE = 0.5, 0.8
D_TRUE_MIN, D_FALSE_MAX = 0.025, 0.020
S_MIN, N_SEEDS = 0.010, 3
BOUNDS = (0.90, 1.10)
LR_FACTOR_EPOCH, LR_FACTOR = 16, 0.1
TOL_LONGER = 1e-9
for _s in SEEDS:
    L.RUNS[f"mid4S_s{_s}"] = ("mid4S", _s)
L.TRAINED["mid4S"] = list(L.TRAINED["mid4"])
RUN_S = lambda s: f"mid4S_s{s}"
RUN_L = lambda s: f"mid4L_s{s}"
LABEL_S = lambda s, e: f"mid4S_s{s}_e{e}"
LABEL_L = lambda s, e: f"mid4L_s{s}_e{e}"
STAGE0_PART = f"{ROOT}/runs/lab/cloth_multisize/stage0/eval/part_ind_only.npz"
LONGER_JSON = f"{ROOT}/results/lab/cloth_mid4_longer/values/longer.json"


def sha256(path):
    return L.sha256(path)


def pt(a):
    return None if a is None else float(np.asarray(a, float)[0])


def bnd(a):
    return None if a is None else G.band(a)


def read_json(path):
    return json.load(open(path)) if path and os.path.exists(path) else None


# ------------------------------------------------------------------ the arithmetic ------------------------------------------------------------------
def pd_maps(draws, info, tag):
    """PR[run][epoch][size] and P1[run][epoch][size]: the draws of P_roll and P_1 of the labels of the arm `tag` (mid4S or mid4L)"""
    PR, P1 = {}, {}
    for lab, i in info.items():
        if i["arm"] != tag:
            continue
        for size, d in draws[lab].items():
            PR.setdefault(i["run"], {}).setdefault(i["epoch"], {})[size] = d["P_roll"]
            P1.setdefault(i["run"], {}).setdefault(i["epoch"], {})[size] = d["P_1"]
    return PR, P1


def lowered_series(PD_S, PD_C, vs1):
    """the lowered arm as the windows read it: epochs 10-15 of a seed whose VS1 passed are the constant run's (equal weights), else the lowered run's own; epochs 20 and 25-30 the lowered run's.
    -> PD[run][epoch][size], source[seed][epoch]"""
    out, src = {}, {}
    for s in SEEDS:
        rs, rc = RUN_S(s), RUN_L(s)
        out[rs], src[s] = {}, {}
        for e in FIRST_HALF:
            if vs1.get(s) is True and e in PD_C.get(rc, {}):
                out[rs][e], src[s][e] = PD_C[rc][e], "constant run (VS1 passed: the weights are equal)"
            elif e in PD_S.get(rs, {}):
                out[rs][e], src[s][e] = PD_S[rs][e], ("lowered run (VS1 did not pass: first half differs)" if vs1.get(s) is False else "lowered run (no VS1 record)")
        for e in LOWERED_EPOCHS:
            if e in PD_S.get(rs, {}):
                out[rs][e], src[s][e] = PD_S[rs][e], "lowered run"
    return out, src


def windows_of(PD, runs, sizes):
    return {f"{k}_{w}": G.window_summary(PD, runs, eps, sizes, k) for k in ("D", "F") for w, eps in WINDOWS.items()}


def signed(PD, run, epoch, sizes):
    P = PD.get(run, {})
    if epoch not in P or any(s not in P[epoch] for s in sizes):
        return None
    return np.mean([P[epoch][s] - 1.0 for s in sizes], axis=0)


def signed_w2(PD, run, sizes):
    v = [signed(PD, run, e, sizes) for e in WINDOWS["W2"]]
    return None if any(x is None for x in v) else np.mean(v, axis=0)


def arm_pack(W, PD, runs, sizes):
    """windows of one arm as bands + the within-arm ratios (W2 / W1) and in-range counts"""
    out = {"runs": runs, "sizes": sizes, "windows": {k: G.pack_summary(v) for k, v in W.items()}, "in_range": {w: G.inrange_count(PD, runs, eps, sizes) for w, eps in WINDOWS.items()}}
    for kind in ("D", "F"):
        r, ok = G.ratio(W[f"{kind}_W2"]["overall"], W[f"{kind}_W1"]["overall"])
        per_run = {}
        for run in runs:
            rr, rok = G.ratio(W[f"{kind}_W2"]["by_run"].get(run), W[f"{kind}_W1"]["by_run"].get(run))
            per_run[run] = None if rr is None or not rok else float(rr[0])
        out[f"r_{kind}"] = {"band": (G.band(r) if r is not None and ok else None), "defined": bool(ok), "per_run": per_run}
    return out


def q_block(WS, WC):
    """q_F, q_D (primary), their per-seed pieces and directions: the draws of the two arms are paired (the same resampled episodes)"""
    out = {}
    for kind, name in (("F", "q_F"), ("D", "q_D")):
        r, ok = G.ratio(WS[f"{kind}_W2"]["overall"], WC[f"{kind}_W2"]["overall"])
        per, n_below = {}, 0
        for s in SEEDS:
            a, b = WS[f"{kind}_W2"]["by_run"].get(RUN_S(s)), WC[f"{kind}_W2"]["by_run"].get(RUN_L(s))
            rr, rok = G.ratio(a, b)
            below = None if a is None or b is None else bool(a[0] < b[0])
            n_below += int(below is True)
            per[str(s)] = {"lowered": bnd(a), "constant": bnd(b), "ratio": (None if rr is None or not rok else float(rr[0])), "ratio_band": (bnd(rr) if rr is not None and rok else None), "lowered_below_constant": below}
        out[name] = {"band": (G.band(r) if r is not None and ok else None), "defined": bool(ok), "lowered_overall": bnd(WS[f"{kind}_W2"]["overall"]), "constant_overall": bnd(WC[f"{kind}_W2"]["overall"]),
                     "per_seed": per, "n_seeds_lowered_below_constant": int(n_below)}
    return out


def s_block(PDS, sizes):
    """the signed error: per run-epoch (all epochs present) and s_W2 per seed with its band"""
    out = {"per_run_epoch": {}, "W2": {}}
    for s in SEEDS:
        run = RUN_S(s)
        out["per_run_epoch"][run] = {str(e): bnd(signed(PDS, run, e, sizes)) for e in sorted(PDS.get(run, {})) if signed(PDS, run, e, sizes) is not None}
        out["W2"][str(s)] = bnd(signed_w2(PDS, run, sizes))
    return out


# ------------------------------------------------------------------ the conditions ------------------------------------------------------------------
def hypotheses(q, sb, d_s, n_d_below, complete):
    """H-S1, H-S2, H-S0 (design 9.2): condition_true, condition_false (null when a window lacks run-checkpoints). q: q_block, sb: s_block, d_s: point value of D_W2(lowered), n_d_below: seeds with D_W2(lowered) < D_W2(constant)"""
    qf = q["q_F"]
    h1 = {"q_F": None if qf["band"] is None else qf["band"]["value"], "defined": qf["defined"], "n_seeds_lowered_F_below_constant": qf["n_seeds_lowered_below_constant"], "need_seeds": N_SEEDS,
          "thresholds": {"true_at_most": Q_TRUE, "false_at_least": Q_FALSE}, "complete": bool(complete)}
    if not complete:
        h1.update({"condition_true": None, "condition_false": None, "reason": "a window lacks run-checkpoints"})
    elif not qf["defined"]:
        h1.update({"condition_true": False, "condition_false": False, "undefined": True, "reason": "q_F is not defined (a window is zero)"})
    else:
        h1.update({"condition_true": bool(h1["q_F"] <= Q_TRUE and h1["n_seeds_lowered_F_below_constant"] >= N_SEEDS), "condition_false": bool(h1["q_F"] >= Q_FALSE), "undefined": False})
    s_vals = [None if sb["W2"][str(s)] is None else sb["W2"][str(s)]["value"] for s in SEEDS]
    n_pos = sum(1 for v in s_vals if v is not None and v >= S_MIN)
    n_neg = sum(1 for v in s_vals if v is not None and v <= -S_MIN)
    sign_ok = bool(max(n_pos, n_neg) >= N_SEEDS)
    h2 = {"D_W2_lowered": d_s, "s_W2_by_seed": {str(s): v for s, v in zip(SEEDS, s_vals)}, "n_seeds_s_W2_at_least_plus_0.010": n_pos, "n_seeds_s_W2_at_most_minus_0.010": n_neg, "sign_condition": sign_ok, "need_seeds": N_SEEDS,
          "requires_H_S1_condition_true": h1["condition_true"], "thresholds": {"true_at_least": D_TRUE_MIN, "false_at_most": D_FALSE_MAX, "abs_s_W2_at_least": S_MIN}, "complete": bool(complete)}
    h0 = {"D_W2_lowered": d_s, "n_seeds_lowered_D_below_constant": n_d_below, "need_seeds": N_SEEDS, "thresholds": {"true_at_most": D_FALSE_MAX, "false_at_least": D_TRUE_MIN}, "complete": bool(complete)}
    if not complete or d_s is None:
        h2.update({"condition_true": None, "condition_false": None})
        h0.update({"condition_true": None, "condition_false": None})
    else:
        h2.update({"condition_true": (None if h1["condition_true"] is None else bool(h1["condition_true"] and d_s >= D_TRUE_MIN and sign_ok)), "condition_false": bool(d_s <= D_FALSE_MAX)})
        h0.update({"condition_true": bool(d_s <= D_FALSE_MAX and n_d_below >= N_SEEDS), "condition_false": bool(d_s >= D_TRUE_MIN)})
    return {"H_S1": h1, "H_S2": h2, "H_S0": h0}


def classes_block(cols, info, ref):
    """H-S3 and the classes at the epochs 29 and 30 of the lowered run (seeds 0-3): the rule of the 30-epoch design 9.3 (analyze_b.classify3: all point values and the epoch-30 intervals)"""
    ul = sorted(l for l, i in info.items() if i["arm"] == "mid4S" and i["epoch"] in (29, 30))
    u30 = [l for l in ul if info[l]["epoch"] == 30]
    h3 = {"run_checkpoints": ul, "complete": bool(len(ul) == 8), "size_classes": {}, "e1_classes": {}}
    for size in U_SIZES:
        h3["size_classes"][size] = {}
        for meas, key in (("P_roll", "u_law_roll"), ("P_1", "u_law_one")):
            c = AB.classify3([cols[l][size][key]["value"] for l in ul], [cols[l][size][key] for l in u30], ("kept", "partial", "clamped"))
            h3["size_classes"][size][meas] = {**c, "values": {l: cols[l][size][key]["value"] for l in ul}, "epoch30_intervals": {l: [cols[l][size][key]["lo"], cols[l][size][key]["hi"]] for l in u30}}
    for size in AB.E1_SIZES:
        if ul and all(size in cols[l] and "v" in cols[l][size] for l in ul):
            c = AB.classify3([cols[l][size]["v"]["value"] for l in ul], [cols[l][size]["v"] for l in u30], ("in-range", "partial", "degraded"))
            h3["e1_classes"][size] = {**c, "values": {l: cols[l][size]["v"]["value"] for l in ul}, "epoch30_intervals": {l: [cols[l][size]["v"]["lo"], cols[l][size]["v"]["hi"]] for l in u30}}
    if ul:
        rc, oc = h3["size_classes"]["a248"]["P_roll"]["class"], h3["size_classes"]["a248"]["P_1"]["class"]
        h3["H_S3"] = {"2.48_P_roll_class": rc, "2.48_P_1_class": oc, "complete": h3["complete"], "condition_true": bool(h3["complete"] and rc == "partial" and oc == "kept") if h3["complete"] else None,
                      "condition_false": bool(h3["complete"] and (rc in ("kept", "clamped") or oc in ("partial", "clamped"))) if h3["complete"] else None}
    else:
        h3["H_S3"] = {"complete": False, "condition_true": None, "condition_false": None, "reason": "no run-checkpoint at the epochs 29 and 30"}
    return h3


# ------------------------------------------------------------------ records and checks ------------------------------------------------------------------
def vs_records(train_dir, results_dir):
    """VS1 and VS2 per seed from check/lr_<run>.json, VS3 from values/vs3.json, VS4 per seed from values/vs4_s<seed>.json, the CS2 command comparison, the run checks"""
    vs1, vs2, runchk, place, vl1 = {}, {}, {}, {}, {}
    for s in SEEDS:
        name = f"mid4_s{s}"
        d = read_json(os.path.join(train_dir, "check", f"lr_{name}.json"))
        if d:
            vs1[s] = {"path": os.path.join(train_dir, "check", f"lr_{name}.json"), "pass": d["vs1"]["pass"], "per_epoch": {e: {"n_tensors_compared": (c.get("tensors") or {}).get("n_tensors_compared"), "n_tensors_equal": (c.get("tensors") or {}).get("n_tensors_equal"),
                      "n_tensors_bit_identical": (c.get("tensors") or {}).get("n_tensors_bit_identical"), "max_abs_difference": (c.get("tensors") or {}).get("max_abs_difference"), "pass": c.get("pass"),
                      "new_sha256": c.get("new_sha256"), "reference_sha256": c.get("reference_sha256")} for e, c in d["vs1"]["per_epoch"].items()}}
            vs2[s] = {"path": os.path.join(train_dir, "check", f"lr_{name}.json"), "pass": d["vs2"]["pass"], "steps_total_last_epoch": d["vs2"]["steps_total_last_epoch"], "n_epochs_ok": d["vs2"]["n_epochs_ok"],
                      "per_epoch": {e: {"lr_predictor": c["lr_predictor"], "lr_action_encoder": c["lr_action_encoder"], "expected_predictor": c["expected_predictor"], "expected_action_encoder": c["expected_action_encoder"], "ok": c["ok"]}
                                    for e, c in d["vs2"]["per_epoch"].items()}}
        rc = read_json(os.path.join(train_dir, "check", f"run_{name}.json"))
        if rc:
            runchk[s] = {"pass": rc.get("pass"), "n_checkpoints": rc["checks"].get("n_checkpoints"), "last_record": rc.get("last_record")}
        pl = read_json(os.path.join(train_dir, f"place_{name}.json"))
        if pl:
            place[s] = pl
        w = read_json(os.path.join(train_dir, f"vl_checks_{name}.json"))
        if w:
            vl1[s] = {"vl1": w.get("vl1"), "validation_losses_epoch0": ({k: w["validation_losses_epoch0"].get(k) for k in ("keys_compared", "largest_relative_difference", "all_within_tolerance")} if w.get("validation_losses_epoch0") else None)}
    vs3 = read_json(os.path.join(results_dir, "values", "vs3.json"))
    vs4 = {s: read_json(os.path.join(results_dir, "values", f"vs4_s{s}.json")) for s in SEEDS}
    cmd = read_json(os.path.join(results_dir, "values", "command_compare.json"))
    return {"vs1": vs1, "vs2": vs2, "run_checks": runchk, "place": place, "vl1": vl1, "vs3": vs3, "vs4": vs4, "command_compare": cmd}


def vs_block(rec, results_dir):
    vs3 = rec["vs3"]
    out = {"VS1": {"rule": "the training states of the epochs 5, 10, 14, 15 equal those of the same seed's constant run in every tensor (same names, largest absolute difference 0)", "by_seed": {str(s): rec["vs1"].get(s) for s in SEEDS},
                   "pass_by_seed": {str(s): (rec["vs1"][s]["pass"] if s in rec["vs1"] else None) for s in SEEDS}},
           "VS2": {"rule": "epochs 1-15 at the config learning rates (predictor 5e-5, encoders 5e-4) and epochs 16-30 at 0.1 times them, steps_total 123,750", "by_seed": {str(s): rec["vs2"].get(s) for s in SEEDS},
                   "pass_by_seed": {str(s): (rec["vs2"][s]["pass"] if s in rec["vs2"] else None) for s in SEEDS}},
           "VS3": ({"path": os.path.join(results_dir, "values", "vs3.json"), "sha256": sha256(os.path.join(results_dir, "values", "vs3.json")), "pass": vs3.get("pass"), "made_utc": vs3.get("made_utc"), "device": vs3.get("device"), "precision": vs3.get("precision"),
                    "torch": vs3.get("torch"), "threads_per_run": vs3.get("threads_per_run"), "trainer_sha256": vs3["files"]["predictor_multi_lr"]["sha256"], "predictor_multi_sha256": vs3["files"]["predictor_multi"]["sha256"],
                    "checks": vs3.get("checks")} if vs3 else {"missing": os.path.join(results_dir, "values", "vs3.json")}),
           "CS2_command_comparison": ({"pass": rec["command_compare"].get("pass"), "pairs": {k: v.get("pass") for k, v in rec["command_compare"]["pairs"].items()}} if rec["command_compare"] else {"missing": True}),
           "VS4": {"rule": "the constant run's epoch 30 evaluated again on the seed's evaluation GPU: P_roll, P_1 and u_law within 1e-6 of the stored values", "by_seed": {}}}
    for s in SEEDS:
        v = rec["vs4"][s]
        out["VS4"]["by_seed"][str(s)] = ({"pass": v.get("pass"), "n_values_compared": v.get("n_values_compared"), "largest_abs_diff_to_longer_json": v.get("largest_abs_diff_to_longer_json"), "largest_abs_diff_to_stored_part": v.get("largest_abs_diff_to_stored_part"),
                                          "gpu_name": v["new_part"]["gpu_name"], "stored_gpu_name": v["stored_part"]["gpu_name"], "raw_arrays_bit_equal": [v["raw_arrays"]["n_bit_equal"], v["raw_arrays"]["n_arrays"]]} if v else None)
    return out


def completeness(data, info, planned_by_seed, stage0=STAGE0_PART):
    """VS6: the planned run-checkpoints of the lowered arm exist with nine sizes and 100 episodes of the Stage 0 episode names"""
    z0 = np.load(stage0)
    out = {"by_seed": {}}
    for s in SEEDS:
        labs = {i["epoch"]: l for l, i in info.items() if i["run"] == RUN_S(s)}
        planned = planned_by_seed[s]
        parts = {data.label[l]["part"] for l in labs.values()}
        names_ok = bool(parts and all(f"{z}/names" in p.z and list(p.z[f"{z}/names"]) == list(z0[f"{z}/names"])[: len(p.z[f"{z}/names"])] for p in parts for z in p.sizes))
        out["by_seed"][str(s)] = {"epochs_planned": planned, "epochs_present": sorted(labs), "epochs_missing": [e for e in planned if e not in labs], "nine_sizes": bool(parts and all(p.sizes == SIZES for p in parts)),
                                  "episodes_100_each": bool(parts and all(len(p.z[f"{z}/kf"]) == 100 for p in parts for z in p.sizes)), "episode_names_equal_stage0": names_ok}
    out["n_run_checkpoints_planned"] = int(sum(len(v) for v in planned_by_seed.values()))
    out["n_run_checkpoints_present"] = int(sum(len(v["epochs_present"]) for v in out["by_seed"].values()))
    out["pass"] = bool(all(not v["epochs_missing"] and v["nine_sizes"] and v["episodes_100_each"] and v["episode_names_equal_stage0"] for v in out["by_seed"].values()))
    return out


def place_block(rec, longer, data):
    """where every run trained and was evaluated: the lowered runs from place_<run>.json (chain), the constant runs from values/longer.json (training_place); the marks say what differs between the two arms of a seed"""
    out = {"by_seed": {}}
    gpus = {}
    for lab, v in data.label.items():
        gpus.setdefault(v["run"], set()).add(v["part"].gpu)
    for s in SEEDS:
        low = rec["place"].get(s)
        con = ((longer or {}).get("training_place") or {}).get("runs", {}).get(f"mid4_s{s}")
        cell = {"lowered": ({"where": "local (run_train_lr" + ("_pair" if s in (1, 2) else "") + ".sh)", "gpu_name": low["training_gpu"]["name"], "gpu_index": low["training_gpu"]["gpu_index"], "token_gpu_name": low["token_gpu"]["name"], "token_gpu_index": low["token_gpu"]["gpu_index"],
                              "driver_version": low["training_gpu"]["driver_version"], "torch": low["software"]["torch"], "torchvision": low["software"]["torchvision"], "cuda_of_the_torch_build": low["software"]["cuda"], "python": low["software"]["python"],
                              "precision": low["precision"], "command": low["command"], "trainer_sha256": low["trainer"]["sha256"], "source": f"train/place_mid4_s{s}.json"} if low else None),
                "constant": ({k: con.get(k) for k in ("where", "gpu_name", "gpu_index", "token_gpu", "torch", "torchvision", "cuda_of_the_torch_build", "python", "precision", "precision_source", "source")} if con else None),
                "evaluation_gpu_lowered": sorted(g for g in gpus.get(RUN_S(s), set()) if g), "evaluation_gpu_constant": sorted(g for g in gpus.get(RUN_L(s), set()) if g)}
        cell["evaluation_gpu_same"] = bool(cell["evaluation_gpu_lowered"] and cell["evaluation_gpu_lowered"] == cell["evaluation_gpu_constant"])
        marks = []
        if low and con:
            if (con.get("gpu_name") or "").replace("NVIDIA GeForce ", "") != (low["training_gpu"]["name"] or "").replace("NVIDIA GeForce ", ""):
                marks.append("the training GPU kind differs")
            if (con.get("torch") or "") != low["software"]["torch"]:
                marks.append("the torch version differs")
        cell["marks"] = marks
        out["by_seed"][str(s)] = cell
    out["note"] = "lowered: read from the record the chain wrote at the start of the run (GPU by nvidia-smi, torch of the training environment, options of the command). constant: the values of values/longer.json (training_place.runs). The GPU that makes the tokens is the first of --devices."
    return out


# ------------------------------------------------------------------ main analysis ------------------------------------------------------------------
def analyze(parts_lowered, parts_constant, out_dir, train_dir, allow_partial=False, figures=True, longer_json=LONGER_JSON, stage_parts=None, vs_override=None, results_dir=None, constant_train_dir=None, check_longer=True):
    t0 = time.time()
    results_dir = results_dir or out_dir
    constant_train_dir = constant_train_dir or f"{ROOT}/runs/lab/cloth_mid4_longer/train"
    ref = DS.reference_numbers(json.load(open(f"{ROOT}/results/cloth_sim_exp/results_seeds.json")))
    data_ref = L.Data(stage_parts or G.STAGE_PARTS)
    data = L.Data(list(parts_lowered) + list(parts_constant))
    W = {s: (L.weights(len(data_ref.reference_part(s).arr(s, "px/real")), L.B_RATIO, s), L.weights(len(data_ref.reference_part(s).arr(s, "px/real")), L.B_MEAN, s)) for s in data_ref.sizes}
    labels = sorted(data.label, key=lambda l: (data.label[l]["arm"], data.label[l]["seed"], data.label[l]["epoch"]))
    info = {lab: {**{k: data.label[lab][k] for k in ("run", "arm", "seed", "epoch")}, "gpu_name": data.label[lab]["part"].gpu} for lab in labels}
    draws = G.collect_l(data, labels, W)
    cols = {lab: G.label_cols(draws[lab], ref) for lab in labels}
    rec = vs_records(train_dir, results_dir)
    if vs_override:
        rec.update(vs_override)
    vs1 = {s: (rec["vs1"][s]["pass"] if s in rec["vs1"] else None) for s in SEEDS}
    PR_S, P1_S = pd_maps(draws, info, "mid4S")
    PR_C, P1_C = pd_maps(draws, info, "mid4L")
    runs_s, runs_c = [RUN_S(s) for s in SEEDS], [RUN_L(s) for s in SEEDS]
    PDS, src = lowered_series(PR_S, PR_C, vs1)
    PDS1, _ = lowered_series(P1_S, P1_C, vs1)
    WS, WC = windows_of(PDS, runs_s, MID4), windows_of(PR_C, runs_c, MID4)
    WS1, WC1 = windows_of(PDS1, runs_s, MID4), windows_of(P1_C, runs_c, MID4)
    planned = {s: sorted(set(LOWERED_EPOCHS) | (set(FIRST_HALF) if vs1.get(s) is False else set())) for s in SEEDS}
    missing = [LABEL_S(s, e) for s in SEEDS for e in planned[s] if e not in PR_S.get(RUN_S(s), {})]
    if missing and not allow_partial:
        raise SystemExit(f"labels missing ({len(missing)}): {missing[:8]} ... (--allow_partial gives the values of what exists)")
    complete = bool(all(WS[k]["complete"] and WC[k]["complete"] for k in ("D_W2", "F_W2")))
    q = q_block(WS, WC)
    qS = q_block(WS1, WC1)
    sb, sc = s_block(PDS, MID4), s_block({r: PR_C.get(r, {}) for r in runs_c} | {RUN_S(s): PR_C.get(RUN_L(s), {}) for s in SEEDS}, MID4)
    d_s = pt(WS["D_W2"]["overall"])
    n_d_below = q["q_D"]["n_seeds_lowered_below_constant"]
    hyp = hypotheses(q, sb, d_s, n_d_below, complete)
    h3 = classes_block(cols, info, ref)
    vs5 = {}
    for lab in labels:
        if info[lab]["arm"] in ("mid4S", "mid4L"):
            vs5[lab] = AB.vb1_row(draws[lab], ref)
    vs5_s = {l: r for l, r in vs5.items() if info[l]["arm"] == "mid4S"}
    longer = read_json(longer_json)
    # ---- the constant arm against values/longer.json
    cmp_l = {"largest_abs_diff": None, "n_values": 0, "pass": None}
    if check_longer and longer:
        worst, n = 0.0, 0
        for lab in labels:
            if info[lab]["arm"] != "mid4L":
                continue
            for size, c in cols[lab].items():
                for meas in ("P_roll", "P_1", "E1"):
                    v = longer["columns"].get(lab, {}).get(size, {}).get(meas)
                    if v is None:
                        worst = float("inf")
                    else:
                        worst, n = max(worst, abs(c[meas]["value"] - v["value"])), n + 1
        cmp_l = {"largest_abs_diff": worst, "n_values": n, "tolerance": TOL_LONGER, "pass": bool(worst <= TOL_LONGER and n > 0)}
    # ---- transition, epoch 30, one step
    def at(arm, s, e):
        lab = (LABEL_S(s, e) if arm == "lowered" and not (e in FIRST_HALF and vs1.get(s) is True) else LABEL_L(s, e))
        return lab if lab in cols else None
    trans = {}
    for arm in ("lowered", "constant"):
        trans[arm] = {}
        for s in SEEDS:
            trans[arm][str(s)] = {}
            for e in (15, 20):
                lab = at(arm, s, e) if arm == "lowered" else (LABEL_L(s, e) if LABEL_L(s, e) in cols else None)
                if lab is None:
                    trans[arm][str(s)][str(e)] = None
                    continue
                P = {size: cols[lab][size]["P_roll"] for size in MID4 if size in cols[lab]}
                sbar = np.mean([draws[lab][size]["P_roll"] - 1.0 for size in MID4], axis=0)
                trans[arm][str(s)][str(e)] = {"label": lab, "s_bar": G.band(sbar), "P_roll": P}
    vl = {arm: {s: G.val_losses(tdir, "mid4", s) for s in SEEDS} for arm, tdir in (("lowered", train_dir), ("constant", constant_train_dir))}
    ep30 = {}
    for arm, run_of, lab_of in (("lowered", RUN_S, LABEL_S), ("constant", RUN_L, LABEL_L)):
        ep30[arm] = {}
        for s in SEEDS:
            lab = lab_of(s, 30)
            ep30[arm][str(s)] = {"label": lab if lab in cols else None, "val_loss_by_size": (vl[arm][s].get(30) or None), "E1_by_size": ({z: cols[lab][z]["E1"] for z in SIZES if z in cols[lab]} if lab in cols else None)}
    one_step = {"lowered": arm_pack(WS1, PDS1, runs_s, MID4), "constant": arm_pack(WC1, P1_C, runs_c, MID4), "q": {"q_F_1": qS["q_F"]["band"], "q_D_1": qS["q_D"]["band"]}}
    arms = {"lowered": arm_pack(WS, PDS, runs_s, MID4), "constant": arm_pack(WC, PR_C, runs_c, MID4)}
    # ---- the doc
    doc = {"script": os.path.relpath(os.path.abspath(__file__), ROOT), "script_sha256": sha256(os.path.abspath(__file__)), "partial": bool(missing), "missing_labels": missing,
           "config": {"windows": WINDOWS, "first_half_epochs": FIRST_HALF, "lowered_epochs": LOWERED_EPOCHS, "constant_epochs": G.EVAL_EPOCHS, "bounds": list(BOUNDS), "trained_sizes": MID4, "u_sizes": U_SIZES, "seeds": SEEDS,
                      "q_thresholds": {"true_at_most": Q_TRUE, "false_at_least": Q_FALSE}, "d_thresholds": {"true_at_least": D_TRUE_MIN, "false_at_most": D_FALSE_MAX}, "signed_error_min": S_MIN, "seeds_needed": N_SEEDS,
                      "lr_schedule": {"drop_epoch": LR_FACTOR_EPOCH, "factor": LR_FACTOR}, "b_ratio": L.B_RATIO, "b_mean": L.B_MEAN, "boot_seed": L.BOOT_SEED, "thresholds_classes": {"third": AB.THIRD, "two_thirds": AB.TWO_THIRDS}},
           "inputs": {"lowered_parts": [{"path": p.path, "sha256": p.sha256, "gpu_name": p.gpu, "labels": p.labels} for p in data.parts if any(data.label[l]["arm"] == "mid4S" for l in p.labels)],
                      "constant_parts": [{"path": p.path, "sha256": p.sha256, "gpu_name": p.gpu, "labels": p.labels} for p in data.parts if any(data.label[l]["arm"] == "mid4L" for l in p.labels)],
                      "reference_parts": [{"path": p.path, "sha256": p.sha256, "gpu_name": p.gpu} for p in data_ref.parts], "longer_json": ({"path": longer_json, "sha256": sha256(longer_json)} if longer else None),
                      "results_seeds_json": f"{ROOT}/results/cloth_sim_exp/results_seeds.json"},
           "labels": info, "columns": cols, "w1_source": {str(s): {str(e): v for e, v in src[s].items()} for s in SEEDS}, "vs1_pass_by_seed": {str(s): v for s, v in vs1.items()},
           "constants": {"matches_longer_json": cmp_l}}
    doc["arms"] = arms
    doc["q"] = q
    doc["signed_error"] = {"lowered": sb, "constant": {"W2": {str(s): bnd(signed_w2(PR_C, RUN_L(s), MID4)) for s in SEEDS}}}
    doc["hypotheses"] = hyp
    doc["H_S3_and_classes"] = h3
    doc["one_step"] = one_step
    doc["transition"] = trans
    doc["epoch30"] = ep30
    doc["checks"] = vs_block(rec, results_dir)
    doc["checks"]["VS5_trained_sizes"] = {"note": "test B's VB1 at the trained sizes of every run-checkpoint of the lowered and the constant arm; no run-checkpoint is left out", "rows": vs5, "n_pass_lowered": int(sum(1 for r in vs5_s.values() if r["pass"])),
                                          "n_rows_lowered": len(vs5_s), "n_pass_constant": int(sum(1 for l, r in vs5.items() if info[l]["arm"] == "mid4L" and r["pass"])), "n_rows_constant": int(sum(1 for l in vs5 if info[l]["arm"] == "mid4L"))}
    doc["checks"]["VS6_completeness"] = completeness(data, info, planned)
    doc["checks"]["VL1_initial_state"] = {str(s): rec["vl1"].get(s) for s in SEEDS}
    doc["checks"]["run_checks"] = {str(s): rec["run_checks"].get(s) for s in SEEDS}
    doc["training_place"] = place_block(rec, longer, data)
    doc["rows"] = G.reference_rows(data_ref, W, ref)
    doc["rows_summary"] = rows_summary(doc["rows"])
    doc = AM.clean(doc)
    os.makedirs(os.path.join(out_dir, "values"), exist_ok=True)
    out = os.path.join(out_dir, "values", "lr.json")
    with open(out + ".tmp", "w") as f:
        json.dump(doc, f, indent=1, allow_nan=False)
    os.replace(out + ".tmp", out)
    with open(os.path.join(out_dir, "values", "lr_run.json"), "w") as f:
        json.dump({"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "elapsed_s": round(time.time() - t0, 1), "values_json": out, "values_json_sha256": sha256(out), "script_sha256": doc["script_sha256"],
                   "partial": doc["partial"], "missing_labels": len(missing)}, f, indent=1)
    with open(os.path.join(out_dir, "tables_lr.md"), "w") as f:
        f.write(tables(doc))
    if figures:
        try:
            make_figures(doc, os.path.join(out_dir, "figures"))
        except Exception as e:  # the values are the product; a figure that cannot be drawn is reported
            print(f"figures not made: {e!r}", file=sys.stderr)
    return doc


def rows_summary(rows):
    """Real and Enc->Dec at the four trained sizes: D (mean |P_roll - 1|) and the signed error (mean P_roll - 1) of the point values; copy E1 and Real E1"""
    out = {"real": {"D": 0.0, "s_bar": 0.0}}
    rec = [rows[z]["recon"]["P_roll"]["value"] for z in MID4 if z in rows]
    out["enc_dec"] = {"D": float(np.mean([abs(v - 1.0) for v in rec])) if len(rec) == 4 else None, "s_bar": float(np.mean([v - 1.0 for v in rec])) if len(rec) == 4 else None, "P_roll_by_size": {z: rows[z]["recon"]["P_roll"]["value"] for z in MID4 if z in rows}}
    out["copy_E1"] = {z: rows[z]["copy"]["E1"]["value"] for z in rows}
    out["real_E1"] = {z: rows[z]["real"]["E1"]["value"] for z in rows}
    return out


# ------------------------------------------------------------------ tables ------------------------------------------------------------------
f3, bt = G.f3, G.bt


def tables(doc):
    L_, A, Q, H = doc["labels"], doc["arms"], doc["q"], doc["hypotheses"]
    out = ["# Cloth mid4, the learning rate lowered in the second half: values (arithmetic only, no verdict)\n",
           f"Made by `{doc['script']}` (sha256 {doc['script_sha256'][:12]}...). Design `results/lab/design/20261119_cloth_mid4_lr_schedule/design.md`. The constant arm is the 30-epoch test (`runs/lab/cloth_mid4_longer`). Partial: {doc['partial']}. "
           f"Constant arm against values/longer.json: largest difference {doc['constants']['matches_longer_json']['largest_abs_diff']} over {doc['constants']['matches_longer_json']['n_values']} values.\n"]
    # ---- primary
    out += ["## 1 Primary values: q_F and q_D (design 7)\n", "| Value | Lowered | Constant | Ratio (lowered / constant) [95 % interval, paired draws] |", "|---|---|---|---|"]
    for key, name in (("q_F", "F_W2 (mean of dP, W2, four seeds)"), ("q_D", "D_W2 (mean of D, W2, four seeds)")):
        out.append(f"| {name} | {bt(Q[key]['lowered_overall'])} | {bt(Q[key]['constant_overall'])} | {bt(Q[key]['band'])} |")
    out += ["", "Per seed (W2, point values; direction: lowered < constant):\n", "| Seed | F_W2 lowered | F_W2 constant | q_F | F lower | D_W2 lowered | D_W2 constant | q_D | D lower | s_W2 lowered [95 %] |", "|---|---|---|---|---|---|---|---|---|---|"]
    for s in SEEDS:
        f, d = Q["q_F"]["per_seed"][str(s)], Q["q_D"]["per_seed"][str(s)]
        sw = doc["signed_error"]["lowered"]["W2"][str(s)]
        out.append(f"| {s} | {f3(None if f['lowered'] is None else f['lowered']['value'])} | {f3(None if f['constant'] is None else f['constant']['value'])} | {f3(f['ratio'])} | {f['lowered_below_constant']} | "
                   f"{f3(None if d['lowered'] is None else d['lowered']['value'])} | {f3(None if d['constant'] is None else d['constant']['value'])} | {f3(d['ratio'])} | {d['lowered_below_constant']} | {bt(sw)} |")
    out.append(f"\nSeeds with F lower in the lowered arm: {Q['q_F']['n_seeds_lowered_below_constant']} of 4. Seeds with D lower: {Q['q_D']['n_seeds_lowered_below_constant']} of 4.\n")
    # ---- conditions
    out += ["## 2 Conditions of design 9.2 and 9.3 (true / false / neither: the design says cannot be told apart)\n", "| Hypothesis | condition true | condition false | Pieces |", "|---|---|---|---|"]
    h1, h2, h0, h3 = H["H_S1"], H["H_S2"], H["H_S0"], doc["H_S3_and_classes"]["H_S3"]
    out.append(f"| H-S1 | {h1['condition_true']} | {h1['condition_false']} | q_F {f3(h1['q_F'])} (true at most {Q_TRUE}, false at least {Q_FALSE}), seeds with F lower {h1['n_seeds_lowered_F_below_constant']} (need {N_SEEDS}) |")
    out.append(f"| H-S2 | {h2['condition_true']} | {h2['condition_false']} | D_W2 lowered {f3(h2['D_W2_lowered'])} (true at least {D_TRUE_MIN}, false at most {D_FALSE_MAX}), seeds with s_W2 >= +0.010: {h2['n_seeds_s_W2_at_least_plus_0.010']}, <= -0.010: {h2['n_seeds_s_W2_at_most_minus_0.010']}, sign condition {h2['sign_condition']}, H-S1 true: {h2['requires_H_S1_condition_true']} |")
    out.append(f"| H-S0 | {h0['condition_true']} | {h0['condition_false']} | D_W2 lowered {f3(h0['D_W2_lowered'])}, seeds with D lower {h0['n_seeds_lowered_D_below_constant']} (need {N_SEEDS}) |")
    out.append(f"| H-S3 | {h3.get('condition_true')} | {h3.get('condition_false')} | 2.48 rollout class {h3.get('2.48_P_roll_class')}, one step class {h3.get('2.48_P_1_class')}, run-checkpoints {len(doc['H_S3_and_classes']['run_checkpoints'])} of 8 |")
    # ---- windows
    out += ["", "## 3 Windows (design 7): D and dP of the four trained sizes, both arms (point value [95 %])\n", "| Arm | D_W1 | D_W2 | F_W1 | F_W2 | r_D (W2 / W1) | r_F | in range W1 | in range W2 |", "|---|---|---|---|---|---|---|---|---|"]
    for arm in ("lowered", "constant"):
        a = A[arm]
        w = a["windows"]
        out.append(f"| {arm} | {bt(w['D_W1']['overall'])} | {bt(w['D_W2']['overall'])} | {bt(w['F_W1']['overall'])} | {bt(w['F_W2']['overall'])} | {bt(a['r_D']['band'])} | {bt(a['r_F']['band'])} | "
                   f"{a['in_range']['W1']['count']} of {a['in_range']['W1']['available']} | {a['in_range']['W2']['count']} of {a['in_range']['W2']['available']} |")
    out.append("\nThe lowered arm's W1 values are the constant run's for a seed whose VS1 passed (equal weights): " + ", ".join(f"seed {s}: {'constant run' if doc['vs1_pass_by_seed'].get(str(s)) is True else 'lowered run'}" for s in SEEDS) + ".\n")
    # ---- one step
    o = doc["one_step"]
    out += ["## 4 One-step versions (P_1)\n", "| Arm | D_1 W2 | dP_1 W2 | D_1 W1 | dP_1 W1 |", "|---|---|---|---|---|"]
    for arm in ("lowered", "constant"):
        w = o[arm]["windows"]
        out.append(f"| {arm} | {bt(w['D_W2']['overall'])} | {bt(w['F_W2']['overall'])} | {bt(w['D_W1']['overall'])} | {bt(w['F_W1']['overall'])} |")
    out.append(f"\nq_D_1 {bt(o['q']['q_D_1'])}, q_F_1 {bt(o['q']['q_F_1'])}.\n")
    # ---- transition
    out += ["## 5 Transition: epochs 15 and 20 (the signed error s and P_roll at the trained sizes)\n", "| Arm | Seed | Epoch | s [95 %] | " + " | ".join(f"P_roll {AB.SIZE_NAME[z]}" for z in MID4) + " |", "|---|---|---|---|" + "---|" * len(MID4)]
    for arm in ("lowered", "constant"):
        for s in SEEDS:
            for e in (15, 20):
                c = doc["transition"][arm][str(s)][str(e)]
                if c:
                    out.append(f"| {arm} | {s} | {e} | {bt(c['s_bar'])} | " + " | ".join(bt(c["P_roll"].get(z)) for z in MID4) + " |")
    # ---- epoch 30
    out += ["", "## 6 Epoch 30: validation loss and E1 (both arms)\n", "| Arm | Seed | " + " | ".join(f"val {AB.SIZE_NAME[z]}" for z in MID4) + " | " + " | ".join(f"E1 {AB.SIZE_NAME[z]}" for z in ("a026", "a040", "ind", "a200", "a248")) + " |", "|---|---|" + "---|" * (len(MID4) + 5)]
    for arm in ("lowered", "constant"):
        for s in SEEDS:
            c = doc["epoch30"][arm][str(s)]
            v, e1 = c["val_loss_by_size"] or {}, c["E1_by_size"] or {}
            out.append(f"| {arm} | {s} | " + " | ".join(f3(v.get(z), 4) for z in MID4) + " | " + " | ".join(bt(e1.get(z)) for z in ("a026", "a040", "ind", "a200", "a248")) + " |")
    # ---- classes
    hc = doc["H_S3_and_classes"]
    out += ["", "## 7 Classes at the epochs 29 and 30 of the lowered run (seeds 0-3, rule of the 30-epoch design 9.3)\n", "| Size | rollout class | one-step class |", "|---|---|---|"]
    for z in U_SIZES:
        out.append(f"| {AB.SIZE_NAME[z]} | {hc['size_classes'][z]['P_roll']['class']} | {hc['size_classes'][z]['P_1']['class']} |")
    out += ["", "| E1 size | class |", "|---|---|"] + [f"| {AB.SIZE_NAME[z]} | {c['class']} |" for z, c in hc["e1_classes"].items()]
    # ---- checks
    ck = doc["checks"]
    out += ["", "## 8 Checks VS1-VS6 and the command comparison\n", "| Check | Seed 0 | Seed 1 | Seed 2 | Seed 3 |", "|---|---|---|---|---|"]
    out.append("| VS1 first half unchanged (tensors equal of compared, largest difference, epochs 5, 10, 14, 15) | " + " | ".join(vs1_cell(ck["VS1"]["by_seed"][str(s)]) for s in SEEDS) + " |")
    out.append("| VS2 learning rate (epochs ok of 30, steps_total) | " + " | ".join(vs2_cell(ck["VS2"]["by_seed"][str(s)]) for s in SEEDS) + " |")
    out.append("| VS4 evaluation repeat (largest difference to longer.json, pass) | " + " | ".join(("–" if ck["VS4"]["by_seed"][str(s)] is None else f"{ck['VS4']['by_seed'][str(s)]['largest_abs_diff_to_longer_json']:.2e}, {ck['VS4']['by_seed'][str(s)]['pass']}") for s in SEEDS) + " |")
    vs6 = ck["VS6_completeness"]
    out.append("| VS6 completeness (epochs present of planned) | " + " | ".join(f"{len(vs6['by_seed'][str(s)]['epochs_present'])} of {len(vs6['by_seed'][str(s)]['epochs_planned'])}" for s in SEEDS) + " |")
    v5 = ck["VS5_trained_sizes"]
    out += ["", f"VS3 (CPU): {ck['VS3'].get('pass')}. Command comparison (CS2): {ck['CS2_command_comparison'].get('pass')}. VS5 (VB1 at the trained sizes), lowered arm: {v5['n_pass_lowered']} of {v5['n_rows_lowered']} run-checkpoints pass; constant arm: {v5['n_pass_constant']} of {v5['n_rows_constant']}. "
                f"VS6 pass: {vs6['pass']} ({vs6['n_run_checkpoints_present']} of {vs6['n_run_checkpoints_planned']} run-checkpoints).\n"]
    # ---- place
    out += ["## 9 Training place and evaluation GPU\n", "| Seed | Arm | Training GPU | Tokens made on | torch | Precision | Evaluation GPU |", "|---|---|---|---|---|---|---|"]
    for s in SEEDS:
        c = doc["training_place"]["by_seed"][str(s)]
        lo, co = c["lowered"], c["constant"]
        if lo:
            out.append(f"| {s} | lowered | {lo['gpu_name']} (GPU {lo['gpu_index']}) | {lo['token_gpu_name']} (GPU {lo['token_gpu_index']}) | {lo['torch']} | TF32 {lo['precision']['tf32']}, bf16 autocast {lo['precision']['bf16_autocast']} | {', '.join(c['evaluation_gpu_lowered'])} |")
        if co:
            prec = co.get("precision")
            out.append(f"| {s} | constant | {co.get('gpu_name')} | {(co.get('token_gpu') or {}).get('gpu_name') if isinstance(co.get('token_gpu'), dict) else co.get('token_gpu')} | {co.get('torch')} | {prec if not isinstance(prec, dict) else json.dumps(prec)} | {', '.join(c['evaluation_gpu_constant'])} |")
        out.append(f"| {s} | marks | {'; '.join(c['marks']) or 'none'} | | | | evaluation GPU the same for both arms: {c['evaluation_gpu_same']} |")
    # ---- rows
    rs = doc["rows_summary"]
    out += ["", "## 10 Real, Enc->Dec and copy rows\n", "| Row | D (trained sizes) | s (trained sizes) |", "|---|---|---|", f"| Real | {f3(rs['real']['D'])} | {f3(rs['real']['s_bar'])} |", f"| Enc->Dec | {f3(rs['enc_dec']['D'])} | {f3(rs['enc_dec']['s_bar'])} |", "",
            "| Size | Real P_roll | Real P_1 | Real E1 | copy E1 | Enc->Dec P_roll | Enc->Dec P_1 |", "|---|---|---|---|---|---|---|"]
    for z in SIZES:
        r = doc["rows"][z]
        out.append(f"| {AB.SIZE_NAME[z]} | {bt(r['real']['P_roll'])} | {bt(r['real']['P_1'])} | {bt(r['real']['E1'])} | {bt(r['copy']['E1'])} | {bt(r['recon']['P_roll'])} | {bt(r['recon']['P_1'])} |")
    return "\n".join(out) + "\n"


def vs1_cell(v):
    if not v:
        return "–"
    e = v["per_epoch"]
    return f"{v['pass']}: " + ", ".join(f"{k}: {e[k]['n_tensors_equal']} of {e[k]['n_tensors_compared']}, {e[k]['max_abs_difference']}" for k in sorted(e, key=int))


def vs2_cell(v):
    return "–" if not v else f"{v['pass']}: {v['n_epochs_ok']} of 30, steps_total {v['steps_total_last_epoch']}"


# ------------------------------------------------------------------ figures ------------------------------------------------------------------
def make_figures(doc, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"], "axes.formatter.use_mathtext": True, "mathtext.fontset": "cm", "axes.unicode_minus": False})
    os.makedirs(fig_dir, exist_ok=True)
    cols, info = doc["columns"], doc["labels"]
    pal = ["#4C72B0", "#55A868", "#C44E52", "#8172B2"]
    vs1 = doc["vs1_pass_by_seed"]

    def series(arm, s, size, key):
        pts = {}
        for lab, i in info.items():
            if i["seed"] != s or size not in cols[lab] or key not in cols[lab][size]:
                continue
            if i["arm"] == "mid4L" and (arm == "constant" or (arm == "lowered" and vs1.get(str(s)) is True and i["epoch"] <= 15)):
                pts[i["epoch"]] = cols[lab][size][key]["value"]
            if i["arm"] == "mid4S" and arm == "lowered":
                pts[i["epoch"]] = cols[lab][size][key]["value"]
        return sorted(pts.items())

    arm_handles = [Line2D([0], [0], color="black", lw=1.3, ls="-"), Line2D([0], [0], color="black", lw=0.9, ls="--")]
    arm_names = ["lowered", "constant"]

    def seed_label(ax, s):
        ax.text(0.02, 0.97, f"seed {s}", transform=ax.transAxes, ha="left", va="top", fontsize=7)

    def headroom(ys, floor, ceil, frac):
        """shared y limits: the data and the reference lines, with room above for the seed label and the legend (the values are not changed)"""
        lo, hi = min(ys + [floor]), max(ys + [ceil])
        return lo - 0.03 * (hi - lo), hi + frac * (hi - lo)

    fig, axes = plt.subplots(2, 4, figsize=(15.0, 6.4), sharex=True, sharey="row", gridspec_kw={"height_ratios": [3.2, 1.0], "hspace": 0.08, "wspace": 0.0})
    ys = []
    for j, s in enumerate(SEEDS):
        ax, ax2 = axes[0][j], axes[1][j]
        for k, size in enumerate(MID4):
            for arm, ls, lw in (("constant", "--", 0.9), ("lowered", "-", 1.3)):
                p = series(arm, s, size, "P_roll")
                if p:
                    ax.plot([x for x, _ in p], [y for _, y in p], ls=ls, lw=lw, marker="o", ms=2.5, color=pal[k], label=(AB.SIZE_NAME[size] if (arm == "lowered" and j == 0) else None))
                    ys += [y for _, y in p]
        ax.axhline(1.0, color="black", lw=0.9)
        ax.axhline(BOUNDS[0], color="grey", lw=0.7, ls=":")
        ax.axhline(BOUNDS[1], color="grey", lw=0.7, ls=":")
        ax.set_xlim(9, 31)
        seed_label(ax, s)
        if j == 0:
            ax.set_ylabel("$P_{\\rm roll}$")
            sizes_legend = ax.legend(fontsize=7, ncol=2, frameon=False, loc="lower right")
            ax.add_artist(sizes_legend)
            ax.legend(arm_handles, arm_names, fontsize=7, frameon=False, loc="upper right", handlelength=2.2)
        ep = np.arange(9, 31)
        ax2.step(ep, np.where(ep >= LR_FACTOR_EPOCH, LR_FACTOR, 1.0), where="post", color="#797979", lw=1.2)
        ax2.set_ylim(0, 1.2)
        ax2.set_yticks([0.1, 1.0])
        ax2.set_xlabel("epoch", fontsize=8)
        if j == 0:
            ax2.set_ylabel("learning rate")
    axes[0][0].set_ylim(*headroom(ys, BOUNDS[0], BOUNDS[1], 0.16))
    fig.savefig(os.path.join(fig_dir, "fig_lr_p_roll.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(1, 4, figsize=(15.0, 3.2), sharey=True, gridspec_kw={"wspace": 0.0})
    ys = []
    for j, s in enumerate(SEEDS):
        ax = axes[j]
        for arm, ls in (("constant", "--"), ("lowered", "-")):
            for key, col, tag in (("u_law_roll", "#C44E52", "rollout"), ("u_law_one", "#4C72B0", "one step")):
                p = series(arm, s, "a248", key)
                if p:
                    ax.plot([x for x, _ in p], [y for _, y in p], ls=ls, lw=1.2, marker="o", ms=2.5, color=col)
                    ys += [y for _, y in p]
        ax.axhline(0, color="black", lw=0.9)
        ax.axhline(1 / 3, color="grey", lw=0.7, ls=":")
        ax.axhline(2 / 3, color="grey", lw=0.7, ls=":")
        ax.set_xlim(9, 31)
        seed_label(ax, s)
        ax.set_xlabel("epoch", fontsize=8)
        if j == 0:
            ax.set_ylabel("$u_{\\rm law}$ at 2.48")
            handles = [Line2D([0], [0], color="#C44E52", lw=1.2, ls="-"), Line2D([0], [0], color="#4C72B0", lw=1.2, ls="-")] + arm_handles
            ax.legend(handles, ["rollout", "one step"] + arm_names, fontsize=7, frameon=False, loc="upper right", ncol=2, handlelength=2.2)
    axes[0].set_ylim(*headroom(ys, 0.0, 2 / 3, 0.30))
    fig.savefig(os.path.join(fig_dir, "fig_lr_u_law_248.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ self test ------------------------------------------------------------------
def make_lowered_parts(tmp, transform, epochs=LOWERED_EPOCHS, seeds=SEEDS, src_dir=f"{ROOT}/runs/lab/cloth_mid4_longer/leval/eval", gpus=None, drop=None):
    """parts of the lowered arm made from the constant parts (stand-ins, the self test only): label mid4S_s<seed>_e<e> from mid4L_s<seed>_e<e> of the epochs `epochs`; transform(seed, epoch, size, kind, array, array of epoch 25, real) -> array
    for the label-specific arrays (kind px, ahead1, z1, mmse, zb, zc; real is the px/real array of the size); drop: {(seed, epoch)} that are left out"""
    out = []
    for s in seeds:
        z = np.load(f"{src_dir}/part_mid4_s{s}.npz")
        meta = json.loads(str(z["meta"]))
        keep = {e for e in epochs if (s, e) not in (drop or set())}
        new, models, cks = {}, {}, {}
        for k in z.files:
            if k == "meta":
                continue
            head, _, label = k.rpartition("/")
            if label in meta["models"]:
                e = int(label.rsplit("_e", 1)[1])
                if e not in keep:
                    continue
                size, kind = head.split("/")
                ref_k = f"{head}/mid4L_s{s}_e25"
                new[f"{head}/{LABEL_S(s, e)}"] = transform(s, e, size, kind, z[k], z[ref_k] if ref_k in z.files else z[k], z[f"{size}/px/real"])
            else:
                new[k] = z[k]
        for e in sorted(keep):
            models[LABEL_S(s, e)] = [f"train_cloth_sim_h1f5_{RUN_S(s)}", e]
            cks[LABEL_S(s, e)] = {"path": "stand-in", "bytes": 0, "sha256": "0" * 64}
        meta2 = dict(meta, models=models, checkpoints=cks)
        if gpus and s in gpus:
            meta2["gpu_name"] = gpus[s]
        new["meta"] = np.array(json.dumps(meta2))
        path = os.path.join(tmp, f"part_mid4S_s{s}.npz")
        np.savez(path, **new)
        out.append(path)
    return out


def selftest():
    import tempfile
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

    with tempfile.TemporaryDirectory(dir=tmp_root) as tmp:
        vs_all_pass = {"vs1": {s: {"pass": True, "per_epoch": {}} for s in SEEDS}}

        def run(name, transform, vs1_pass=None, epochs=LOWERED_EPOCHS, drop=None, allow_partial=False, gpus=None):
            d = os.path.join(tmp, name)
            os.makedirs(d)
            parts = make_lowered_parts(d, transform, epochs=epochs, drop=drop, gpus=gpus)
            ovr = {"vs1": {s: {"pass": (True if vs1_pass is None else vs1_pass[s]), "per_epoch": {}} for s in SEEDS}}
            return analyze(parts, constant, os.path.join(d, "out"), os.path.join(d, "train"), allow_partial=allow_partial, figures=False, vs_override=ovr, results_dir=os.path.join(d, "out"), check_longer=(name == "same"))
        ident = lambda s, e, size, kind, a, ref, real: a
        # (1) hand input: the lowered arm equal to the constant arm -> q_F = q_D = 1 (point and every draw), the per-seed ratios 1, the constant arm equals values/longer.json
        d1 = run("same", ident)
        q = d1["q"]
        check("1 lowered equal to constant: q_F = 1 and q_D = 1 (point value, interval lo and hi)", all(abs(q[k]["band"][f]-1) < 1e-12 for k in ("q_F", "q_D") for f in ("value", "lo", "hi")))
        check("1 per-seed ratios are 1 and no seed is lower", all(abs(q[k]["per_seed"][str(s)]["ratio"] - 1) < 1e-12 and q[k]["per_seed"][str(s)]["lowered_below_constant"] is False for k in ("q_F", "q_D") for s in SEEDS))
        check("1 H-S1 false (q_F 1 >= 0.8), true is false", d1["hypotheses"]["H_S1"]["condition_false"] is True and d1["hypotheses"]["H_S1"]["condition_true"] is False)
        check("1 the constant arm equals values/longer.json (P_roll, P_1, E1)", d1["constants"]["matches_longer_json"]["pass"] is True and d1["constants"]["matches_longer_json"]["n_values"] > 1000)
        check("1 20 values in D_W2 and 20 in F_W2 for both arms, W1 of the lowered arm taken from the constant run (VS1 passed)", d1["arms"]["lowered"]["windows"]["D_W2"]["n_values"] == 20 and d1["arms"]["lowered"]["windows"]["F_W2"]["n_values"] == 20
              and d1["arms"]["constant"]["windows"]["D_W2"]["n_values"] == 20 and all("constant run" in v for v in d1["w1_source"]["0"].values() if v and "constant" in v) and d1["w1_source"]["0"]["12"].startswith("constant run"))
        # (2) hand input: the lowered F is half: px(e) = px(25) + 0.5 (px_constant(e) - px(25)) -> every neighbouring difference of P_roll is half, q_F = 0.5 exactly
        def half(s, e, size, kind, a, ref, real):
            return ref + 0.5 * (a - ref) if kind == "px" else a
        d2 = run("half", half)
        check("2 lowered F half: q_F = 0.5", abs(d2["q"]["q_F"]["band"]["value"] - 0.5) < 1e-12 and abs(d2["q"]["q_F"]["band"]["lo"] - 0.5) < 1e-12 and abs(d2["q"]["q_F"]["band"]["hi"] - 0.5) < 1e-12)
        check("2 every seed's ratio of F is 0.5 and lower", all(abs(d2["q"]["q_F"]["per_seed"][str(s)]["ratio"] - 0.5) < 1e-12 and d2["q"]["q_F"]["per_seed"][str(s)]["lowered_below_constant"] is True for s in SEEDS))
        # (3) hand input: P_roll is 1 + delta at every trained size and epoch; delta = +0.03 in three seeds and -0.02 in one: the sign condition holds, D_W2 = (3 x 0.03 + 0.02) / 4 = 0.0275
        delta = {0: 0.03, 1: 0.03, 2: 0.03, 3: -0.02}

        def shifted(dl):
            return lambda s, e, size, kind, a, ref, real: real * (1 + dl[s]) if kind == "px" else a
        d3 = run("shift", shifted(delta))
        s_w2 = [d3["signed_error"]["lowered"]["W2"][str(s)]["value"] for s in SEEDS]
        check("3 s_W2 = +0.03, +0.03, +0.03, -0.02 and D_W2 = 0.0275", all(abs(a - b) < 1e-9 for a, b in zip(s_w2, [0.03, 0.03, 0.03, -0.02])) and abs(d3["hypotheses"]["H_S2"]["D_W2_lowered"] - 0.0275) < 1e-9)
        h2 = d3["hypotheses"]["H_S2"]
        check("3 three seeds with the same sign and |s| >= 0.010: the sign condition holds, H-S1 true (F is 0), D_W2 >= 0.025: H-S2 true", h2["sign_condition"] is True and h2["n_seeds_s_W2_at_least_plus_0.010"] == 3 and d3["hypotheses"]["H_S1"]["condition_true"] is True and h2["condition_true"] is True)
        d3b = run("shift2", shifted({0: 0.03, 1: 0.03, 2: -0.03, 3: -0.02}))
        h2b = d3b["hypotheses"]["H_S2"]
        check("3 two seeds of each sign: the sign condition fails, H-S2 is neither true nor false (D_W2 0.0275 is between 0.020 and 0.025 or above, false needs <= 0.020)", h2b["sign_condition"] is False and h2b["condition_true"] is False and h2b["condition_false"] is False)
        # (4) VS5 only: one lowered run-checkpoint fails the trained-size E1 bound (z1 raised, P_roll and the others unchanged): the decision values equal those of the input without the change
        def e1_bad(s, e, size, kind, a, ref, real):
            return a * 5.0 if (kind == "z1" and s == 1 and e == 28 and size == "a080") else a
        d4 = run("vs5", e1_bad)
        row = d4["checks"]["VS5_trained_sizes"]["rows"][LABEL_S(1, 28)]
        same = lambda a, b: json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
        base_row = d1["checks"]["VS5_trained_sizes"]["rows"][LABEL_S(1, 28)]
        check("4 VS5 fails for exactly that run-checkpoint (it passed without the change) and for no other", base_row["pass"] is True and row["pass"] is False and row["a080"]["E1_ok"] is False
              and d4["checks"]["VS5_trained_sizes"]["n_pass_lowered"] == d1["checks"]["VS5_trained_sizes"]["n_pass_lowered"] - 1)
        check("4 q_F, q_D, the windows, s_W2, the classes and the conditions are those of the input without the change", all(same(d4[k], d1[k]) for k in ("q", "hypotheses", "H_S3_and_classes", "arms", "signed_error", "one_step", "transition")))
        # (5) VS1 did not pass for seed 2: the lowered arm's epochs 10-15 are its own (planned and read), W1 of that seed from the lowered run
        d5 = run("vs1fail", ident, vs1_pass={0: True, 1: True, 2: False, 3: True}, epochs=LOWERED_EPOCHS + FIRST_HALF)
        check("5 VS1 failed for seed 2: its first-half epochs come from the lowered run, the others' from the constant run", all(v.startswith("lowered run") for v in d5["w1_source"]["2"].values() if v) and d5["w1_source"]["0"]["12"].startswith("constant run"))
        check("5 VS6 plans epochs 10-15 for seed 2 only and finds them", d5["checks"]["VS6_completeness"]["by_seed"]["2"]["epochs_planned"] == sorted(LOWERED_EPOCHS + FIRST_HALF) and d5["checks"]["VS6_completeness"]["by_seed"]["0"]["epochs_planned"] == LOWERED_EPOCHS and d5["checks"]["VS6_completeness"]["pass"] is True)
        # (6) a missing run-checkpoint: refused without --allow_partial, with it the windows say incomplete and the conditions are null
        refused = False
        try:
            run("miss", ident, drop={(1, 27)})
        except SystemExit:
            refused = True
        check("6 a missing run-checkpoint is refused without --allow_partial", refused)
        d6 = run("miss2", ident, drop={(1, 27)}, allow_partial=True)
        check("6 --allow_partial: partial, the window W2 incomplete, the conditions null, VS6 not pass", d6["partial"] is True and d6["arms"]["lowered"]["windows"]["D_W2"]["complete"] is False and d6["hypotheses"]["H_S1"]["condition_true"] is None
              and d6["hypotheses"]["H_S2"]["condition_true"] is None and d6["checks"]["VS6_completeness"]["pass"] is False)
        # (7) the thresholds (pure function): inclusive at q_F 0.5 and 0.8, D 0.020 and 0.025, |s| 0.010
        def fake_q(qf, n_low=4):
            band = {"value": qf, "lo": qf, "hi": qf, "nan_draws": 0}
            return {"q_F": {"band": band, "defined": True, "n_seeds_lowered_below_constant": n_low}, "q_D": {"band": band, "defined": True, "n_seeds_lowered_below_constant": 4}}
        sb_pos = {"W2": {str(s): {"value": 0.010} for s in SEEDS}}
        t = lambda qf, d_s, sbv=sb_pos, n_low=4, n_d=4: hypotheses(fake_q(qf, n_low), sbv, d_s, n_d, True)
        check("7 q_F = 0.5 is true and q_F = 0.8 is false (inclusive), 0.6 is neither", t(0.5, 0.03)["H_S1"]["condition_true"] is True and t(0.8, 0.03)["H_S1"]["condition_false"] is True and t(0.6, 0.03)["H_S1"]["condition_true"] is False and t(0.6, 0.03)["H_S1"]["condition_false"] is False)
        check("7 H-S1 true needs three seeds with F lower: two is not enough", t(0.4, 0.03, n_low=3)["H_S1"]["condition_true"] is True and t(0.4, 0.03, n_low=2)["H_S1"]["condition_true"] is False)
        check("7 D_W2 = 0.025 is H-S2 true (with H-S1 and the signs) and 0.0249 is not; D_W2 = 0.020 is H-S2 false and H-S0 true, 0.0201 is neither", t(0.4, 0.025)["H_S2"]["condition_true"] is True and t(0.4, 0.0249)["H_S2"]["condition_true"] is False
              and t(0.4, 0.020)["H_S2"]["condition_false"] is True and t(0.4, 0.020)["H_S0"]["condition_true"] is True and t(0.4, 0.0201)["H_S2"]["condition_false"] is False and t(0.4, 0.0201)["H_S0"]["condition_true"] is False)
        check("7 |s_W2| = 0.010 counts (inclusive) and 0.0099 does not", t(0.4, 0.03)["H_S2"]["sign_condition"] is True and t(0.4, 0.03, sbv={"W2": {str(s): {"value": 0.0099} for s in SEEDS}})["H_S2"]["sign_condition"] is False)
        check("7 H-S0 true needs three seeds with D lower: two is not enough", t(0.4, 0.015, n_d=3)["H_S0"]["condition_true"] is True and t(0.4, 0.015, n_d=2)["H_S0"]["condition_true"] is False)
        # (8) the tables and the json of the first input
        txt = tables(d1)
        check("8 the table has the primary values, the conditions, the checks and the Real, Enc->Dec and copy rows", all(h in txt for h in ("## 1 Primary values", "## 2 Conditions", "## 8 Checks", "## 10 Real, Enc->Dec and copy rows", "| Real | 0.000 | 0.000 |")))
        check("8 no verdict sentence in the json or the table (no 'is true', 'is false' words of a verdict)", "is true" not in txt and "is false" not in txt and "refuted" not in txt.lower())
        check("8 the json of the first input has every key the criteria name", all(k in d1 for k in ("q", "arms", "signed_error", "hypotheses", "H_S3_and_classes", "one_step", "transition", "epoch30", "checks", "training_place", "rows", "rows_summary", "w1_source"))
              and all(k in d1["checks"] for k in ("VS1", "VS2", "VS3", "VS4", "VS5_trained_sizes", "VS6_completeness")))
        check("8 Real is 0 and Enc->Dec D and s are numbers", d1["rows_summary"]["real"]["D"] == 0.0 and d1["rows_summary"]["enc_dec"]["D"] is not None)
    print(f"selftest: {n_ok} of {n_all} checks pass")
    return 0 if n_ok == n_all else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--parts_dir", default=f"{ROOT}/runs/lab/cloth_mid4_lr/leval/eval")
    ap.add_argument("--constant_parts_dir", default=f"{ROOT}/runs/lab/cloth_mid4_longer/leval/eval")
    ap.add_argument("--train_dir", default=f"{ROOT}/runs/lab/cloth_mid4_lr/train")
    ap.add_argument("--constant_train_dir", default=f"{ROOT}/runs/lab/cloth_mid4_longer/train")
    ap.add_argument("--out_dir", default=f"{ROOT}/results/lab/cloth_mid4_lr")
    ap.add_argument("--allow_partial", action="store_true")
    ap.add_argument("--no_figures", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    low = sorted(glob.glob(os.path.join(a.parts_dir, "part_mid4S_s[0-3].npz")))
    con = sorted(glob.glob(os.path.join(a.constant_parts_dir, "part_mid4_s[0-3].npz")))
    if not low or len(con) != 4:
        raise SystemExit(f"parts: {len(low)} lowered in {a.parts_dir}, {len(con)} constant in {a.constant_parts_dir}")
    doc = analyze(low, con, a.out_dir, a.train_dir, allow_partial=a.allow_partial, figures=not a.no_figures, constant_train_dir=a.constant_train_dir)
    h = doc["hypotheses"]
    print(f"analyze_lr: {len(doc['labels'])} labels, partial {doc['partial']}; q_F {bt(doc['q']['q_F']['band'])}, q_D {bt(doc['q']['q_D']['band'])}; conditions H-S1 {h['H_S1']['condition_true']}/{h['H_S1']['condition_false']}, "
          f"H-S2 {h['H_S2']['condition_true']}/{h['H_S2']['condition_false']}, H-S0 {h['H_S0']['condition_true']}/{h['H_S0']['condition_false']}, H-S3 {doc['H_S3_and_classes']['H_S3'].get('condition_true')}/{doc['H_S3_and_classes']['H_S3'].get('condition_false')}; "
          f"written {a.out_dir}/values/lr.json and tables_lr.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
