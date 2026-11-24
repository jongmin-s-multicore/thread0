"""CB3: values of test B (design results/lab/design/20261112_cloth_mid4_seeds03/design.md, 7 and 9; request CB3). CPU, numpy only. Arithmetic only: no verdict sentence is written.

Input: the evaluation part of test B (runs/lab/cloth_mid4_seeds03/beval/eval/part_b03.npz: mid4 seeds 0 and 3, ep10, ep14, ep15, nine sizes), the Stage 0 parts and the Stage 2 part of the multisize test
(the Real / Enc->Dec / copy rows and the reference columns seed 1, 2), results_seeds.json (the reference numbers, as analyze_ms.py reads them). Every measure is that of results/lab/cloth_multisize
(ms_lib.size_error_rows: the same bootstrap draws, 2,000 for P, 10,000 for E1, one fixed generator per size), so that the reference columns equal stage2.json.
Per run-checkpoint and size: P_roll, P_1, E1 with 95 % intervals; u_law = ln P / ln Q_law (rollout and one step, sizes 0.26, 0.40, 2.00, 2.48; Q_law from the earlier design 9.2); the E1 share
v = (E1 - L) / D_law (sizes 0.26, 0.40, 1.00, 2.00, 2.48; L and D_law of the earlier design 9.4; for 1.00 L is raised by the mean of (E1 - L_ref) of the same run-checkpoint at a080 and a125, the draws of
the three sizes are independent). v and u_law are monotone in the draws, so their intervals are those of the draws.
VB1 (9.1): at a060, a080, a125, a160 E1 <= the reference level + 0.03 (v4_thresholds), P_1 in 0.95-1.05, P_roll in 0.90-1.10 (point values). Run-checkpoints used: seed 0 and 3 x ep14, ep15 that pass VB1.
A seed none of whose two checkpoints is used makes every verdict "indeterminate". ep10 is a description: its VB1 row is written, it is in no class.
Classes (9.2, 9.3), per size and measure over the used run-checkpoints: kept / in-range: all values <= 1/3 and the upper end of every used ep15 interval <= 1/3 (a negative u_law counts as kept);
partial: all values and every used ep15 interval strictly between 1/3 and 2/3; clamped / degraded: all values >= 2/3 and the lower end of every used ep15 interval >= 2/3; otherwise indeterminate.
Hypotheses (9.4): H-B1 condition true: 2.48 P_roll partial and 2.48 P_1 kept; false: 2.48 P_roll kept or clamped, or 2.48 P_1 partial or clamped. H-B0 is the opposite of H-B1.
H-B2: Delta = u_law(0.26) - u_law(2.48) of a run-checkpoint, interval = 2.5 and 97.5 percentile of the differences of the draws, the draws of the two sizes being independent (each size is resampled
apart, 2,000 draws); true: the interval is above 0 for every used run-checkpoint, P_roll and P_1; false: below 0 for every used run-checkpoint, P_roll and P_1.
Also: Real, Enc->Dec and copy rows, the reference columns (seeds 1, 2 of Stage 2, no verdict), the check against stage2.json (|difference| <= 1e-9), the training values (VB2b, VB3b, steps) from the logs of test B.
usage: python results/lab/cloth_mid4_seeds03/analyze_b.py [--b_part <npz>] [--out_dir results/lab/cloth_mid4_seeds03] [--selftest]
       [--b_labels l1,l2,...] [--judge_epochs 14,15]    (a test can use Stage 2 labels as stand-ins: --b_part the Stage 2 part --b_labels mid4_s1_e10,mid4_s1_e15,... --judge_epochs 10,15 --no_reference_columns)
Output: <out_dir>/values/b.json (no time stamp), <out_dir>/values/b_run.json (time, sha256), <out_dir>/tables_b.md.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ["DINO_WORK"]
MS = f"{ROOT}/results/lab/cloth_multisize"
sys.path.insert(0, MS)
import analyze_ms as AM  # noqa: E402
import ms_design as DS  # noqa: E402
import ms_lib as L  # noqa: E402

L.RUNS.update({"mid4_s0": ("mid4", 0), "mid4_s3": ("mid4", 3)})  # test B seeds: the same arm as seed 1, 2
SIZE_NAME = {"a026": "0.26", "a040": "0.40", "a060": "0.60", "a080": "0.80", "ind": "1.00", "a125": "1.25", "a160": "1.60", "a200": "2.00", "a248": "2.48"}
SIZE_CLASS_SIZES = ["a026", "a040", "a200", "a248"]
E1_SIZES = ["a026", "a040", "ind", "a200", "a248"]
TRAINED = ["a060", "a080", "a125", "a160"]
THIRD, TWO_THIRDS = 1 / 3, 2 / 3
VB1_BOUNDS = {"P_1": (0.95, 1.05), "P_roll": (0.90, 1.10)}
B_PART = f"{ROOT}/runs/lab/cloth_mid4_seeds03/beval/eval/part_b03.npz"
STAGE_PARTS = sorted(glob.glob(f"{ROOT}/runs/lab/cloth_multisize/stage0/eval/part_ind_*.npz") + glob.glob(f"{ROOT}/runs/lab/cloth_multisize/stage0/eval/part_ref.npz")) + [f"{ROOT}/runs/lab/cloth_multisize/stage2/eval/part_mid4.npz"]
REF_LABELS = ["mid4_s1_e10", "mid4_s1_e15", "mid4_s2_e10", "mid4_s2_e15"]
DEFAULT_B = [f"mid4_s{s}_e{e}" for s in (0, 3) for e in (10, 14, 15)]


def band(v):
    return AM.draws_band(v)


# ------------------------------------------------------------------ measures from draws -----------------------------------------------------------
def u_of(draws, ref, size, tag):
    """u_law draws of P (draws of P_roll for tag roll, of P_1 for tag one) at a size of the mid4 table"""
    return AM.ln_ratio(draws["P_roll" if tag == "roll" else "P_1"], ref["size_table_9_2"][size][f"Q_law_{tag}"])


def v_of(e1_by_size, ref, size):
    """E1 share v = (E1 - L) / D_law draws; for ind L is raised by the mean of (E1 - L_ref) at a080 and a125 (earlier design 9.4, last line)"""
    tab, Lr = ref["e1_table_9_4"][size], ref["L_ref_E1"]
    if size == "ind":
        shift = 0.5 * ((e1_by_size["a080"] - Lr["a080"]) + (e1_by_size["a125"] - Lr["a125"]))
        return (e1_by_size["ind"] - (tab["L"] + shift)) / tab["D_law"]
    return (e1_by_size[size] - tab["L"]) / tab["D_law"]


def delta_band(u_small, u_large):
    """Delta = u(0.26) - u(2.48): value from the point values (row 0), interval from the differences of the draws (independent draws of the two sizes)"""
    d = np.asarray(u_small, float) - np.asarray(u_large, float)
    return band(d)


def classify3(values, ep15_bands, names):
    """names = (low, mid, high); values: point values of the used run-checkpoints; ep15_bands: bands of the used ep15 run-checkpoints"""
    low, mid, high = names
    if not values:
        return {"class": "indeterminate", "reason": "no used run-checkpoint"}
    a = {"all_le_third": bool(all(x <= THIRD for x in values)), "all_between": bool(all(THIRD < x < TWO_THIRDS for x in values)), "all_ge_two_thirds": bool(all(x >= TWO_THIRDS for x in values)),
         "ep15_upper_le_third": bool(all(b["hi"] <= THIRD for b in ep15_bands)), "ep15_between": bool(all(THIRD < b["lo"] and b["hi"] < TWO_THIRDS for b in ep15_bands)),
         "ep15_lower_ge_two_thirds": bool(all(b["lo"] >= TWO_THIRDS for b in ep15_bands)), "n_values": len(values), "n_ep15_intervals": len(ep15_bands)}
    cls = low if a["all_le_third"] and a["ep15_upper_le_third"] else mid if a["all_between"] and a["ep15_between"] else high if a["all_ge_two_thirds"] and a["ep15_lower_ge_two_thirds"] else "indeterminate"
    return {"class": cls, "arithmetic": a}


# ------------------------------------------------------------------ the analysis ------------------------------------------------------------------
def collect(data, labels, W):
    """draws[label][size] = {P_roll, P_1, E1} (arrays of draws + 1, element 0 the point value)"""
    out = {}
    for lab in labels:
        P = data.label[lab]["part"]
        out[lab] = {}
        for size in data.sizes:
            if size not in P.sizes:
                continue
            se = L.size_error_rows(P, size, lab, W[size][0], W[size][1])
            out[lab][size] = {k: se[k] for k in ("P_roll", "P_1", "E1")}
    return out


def label_columns(draws, ref):
    """bands per size: P_roll, P_1, E1, u_law (4 sizes of the table), v (5 sizes)"""
    col = {}
    e1 = {s: d["E1"] for s, d in draws.items()}
    for size, d in draws.items():
        c = {"P_roll": band(d["P_roll"]), "P_1": band(d["P_1"]), "E1": band(d["E1"])}
        if size in ref["size_table_9_2"]:
            c["u_law_roll"], c["u_law_one"] = band(u_of(d, ref, size, "roll")), band(u_of(d, ref, size, "one"))
        if size in E1_SIZES and (size != "ind" or ("a080" in e1 and "a125" in e1)):
            c["v"] = band(v_of(e1, ref, size))
        col[size] = c
    return col


def vb1_row(draws, ref):
    """VB1 at the trained sizes (point values)"""
    row, ok = {}, True
    for s in TRAINED:
        e1, p1, pr = float(draws[s]["E1"][0]), float(draws[s]["P_1"][0]), float(draws[s]["P_roll"][0])
        r = {"E1": e1, "E1_max": ref["v4_thresholds"][s], "E1_ok": bool(e1 <= ref["v4_thresholds"][s]), "P_1": p1, "P_1_ok": bool(VB1_BOUNDS["P_1"][0] <= p1 <= VB1_BOUNDS["P_1"][1]),
             "P_roll": pr, "P_roll_ok": bool(VB1_BOUNDS["P_roll"][0] <= pr <= VB1_BOUNDS["P_roll"][1])}
        r["pass"] = bool(r["E1_ok"] and r["P_1_ok"] and r["P_roll_ok"])
        ok &= r["pass"]
        row[s] = r
    row["pass"] = bool(ok)
    return row


def training_values(train_dir):
    """VB2b, VB3b and the step count from the logs of the training chain (watcher summaries and the jsonl of every seed)"""
    out = {}
    for seed in (0, 3):
        t = {"vb_checks": None, "steps_total_last_epoch": None, "epoch0_val_z_visual_loss": None}
        p = os.path.join(train_dir, f"vb_checks_s{seed}.json")
        if os.path.exists(p):
            t["vb_checks"] = json.load(open(p))
            t["vb_checks_sha256"] = L.sha256(p)
        for f in glob.glob(os.path.join(train_dir, "out", f"*_mid4_s{seed}.jsonl")):
            recs = [json.loads(x) for x in open(f) if x.strip().startswith("{")]
            e0 = [r for r in recs if r.get("epoch") == 0 and "val_z_visual_loss" in r]
            last = [r for r in recs if "steps_total" in r]
            t["epoch0_val_z_visual_loss"] = e0[0]["val_z_visual_loss"] if e0 else None
            t["steps_total_last_epoch"] = last[-1]["steps_total"] if last else None
            t["last_epoch"] = last[-1]["epoch"] if last else None
            t["jsonl"] = f
        out[f"seed{seed}"] = t
    return out


def analyze(b_part, out_dir, b_labels=None, judge_epochs=(14, 15), reference_columns=True, old_json=None, stage2_json=None, train_dir=None, parts_stage=None):
    t0 = time.time()
    old = json.load(open(old_json or f"{ROOT}/results/cloth_sim_exp/results_seeds.json"))
    ref = DS.reference_numbers(old)
    stage_parts = parts_stage or STAGE_PARTS
    data_ref = L.Data(stage_parts)  # reference rows and seeds 1, 2 exactly as analyze_ms.py stage2 made them
    data_b = L.Data([b_part])
    W = {s: (L.weights(len(data_ref.reference_part(s).arr(s, "px/real")), L.B_RATIO, s), L.weights(len(data_ref.reference_part(s).arr(s, "px/real")), L.B_MEAN, s)) for s in data_ref.sizes}
    labels_b = b_labels or [l for l in DEFAULT_B if l in data_b.label]
    missing = [l for l in labels_b if l not in data_b.label]
    assert not missing, f"labels not in the part: {missing}"
    dr_b = collect(data_b, labels_b, W)
    cols_b = {lab: label_columns(dr_b[lab], ref) for lab in labels_b}
    vb1 = {lab: vb1_row(dr_b[lab], ref) for lab in labels_b}
    info = {lab: {k: data_b.label[lab][k] for k in ("run", "arm", "seed", "epoch")} for lab in labels_b}
    used = {lab: bool(info[lab]["epoch"] in judge_epochs and vb1[lab]["pass"]) for lab in labels_b}
    seeds = sorted({info[l]["seed"] for l in labels_b})
    seed_status = {str(s): {"judged_labels": [l for l in labels_b if info[l]["seed"] == s and info[l]["epoch"] in judge_epochs], "used_labels": [l for l in labels_b if info[l]["seed"] == s and used[l]]} for s in seeds}
    for s, st in seed_status.items():
        st["excluded"] = bool(not st["used_labels"])
    any_excluded = any(st["excluded"] for st in seed_status.values())
    ulabs = [l for l in labels_b if used[l]]
    u15 = [l for l in ulabs if info[l]["epoch"] == 15] if 15 in judge_epochs else []
    # classes
    size_classes, e1_classes = {}, {}
    for size in SIZE_CLASS_SIZES:
        size_classes[size] = {}
        for meas, key in (("P_roll", "u_law_roll"), ("P_1", "u_law_one")):
            c = classify3([cols_b[l][size][key]["value"] for l in ulabs], [cols_b[l][size][key] for l in u15], ("kept", "partial", "clamped"))
            if any_excluded:
                c = {"class": "indeterminate", "reason": "a seed has no used run-checkpoint (VB1)", "without_exclusion_rule": c["class"]}
            size_classes[size][meas] = {**c, "values": {l: cols_b[l][size][key]["value"] for l in ulabs}, "ep15_intervals": {l: [cols_b[l][size][key]["lo"], cols_b[l][size][key]["hi"]] for l in u15}}
    for size in E1_SIZES:
        c = classify3([cols_b[l][size]["v"]["value"] for l in ulabs], [cols_b[l][size]["v"] for l in u15], ("in-range", "partial", "degraded"))
        if any_excluded:
            c = {"class": "indeterminate", "reason": "a seed has no used run-checkpoint (VB1)", "without_exclusion_rule": c["class"]}
        e1_classes[size] = {**c, "values": {l: cols_b[l][size]["v"]["value"] for l in ulabs}, "ep15_intervals": {l: [cols_b[l][size]["v"]["lo"], cols_b[l][size]["v"]["hi"]] for l in u15}}
    # H-B2: Delta per run-checkpoint, sizes resampled apart
    delta = {}
    for lab in labels_b:
        delta[lab] = {meas: delta_band(u_of(dr_b[lab]["a026"], ref, "a026", tag), u_of(dr_b[lab]["a248"], ref, "a248", tag)) for meas, tag in (("P_roll", "roll"), ("P_1", "one"))}
    d_ok = lambda test: bool(ulabs and all(test(delta[l][m]) for l in ulabs for m in ("P_roll", "P_1")))
    h = {"H_B1": {"2.48_P_roll_class": size_classes["a248"]["P_roll"]["class"], "2.48_P_1_class": size_classes["a248"]["P_1"]["class"]}}
    h["H_B1"]["condition_true"] = bool(h["H_B1"]["2.48_P_roll_class"] == "partial" and h["H_B1"]["2.48_P_1_class"] == "kept")
    h["H_B1"]["condition_false"] = bool(h["H_B1"]["2.48_P_roll_class"] in ("kept", "clamped") or h["H_B1"]["2.48_P_1_class"] in ("partial", "clamped"))
    h["H_B0"] = {"condition_true": h["H_B1"]["condition_false"], "condition_false": h["H_B1"]["condition_true"]}
    h["H_B2"] = {"used_labels": ulabs, "condition_true": bool(not any_excluded and d_ok(lambda b: b["lo"] > 0)), "condition_false": bool(not any_excluded and d_ok(lambda b: b["hi"] < 0)),
                 "delta_by_label": {l: delta[l] for l in ulabs}}
    # reference rows and columns
    rows = {}
    for size in data_ref.sizes:
        rp = data_ref.reference_part(size)
        base = L.size_error_rows_reference(rp, size, W[size][0], W[size][1])
        r = {name: {k: band(v) for k, v in d.items()} for name, d in base.items()}
        for name in ("real", "recon", "copy"):
            e1 = {s: None for s in ()}
            if size in ref["size_table_9_2"]:
                tag_d = {"real": {"P_roll": np.ones(len(W[size][0])), "P_1": np.ones(len(W[size][0]))}, "recon": {k: base["recon"][k] for k in ("P_roll", "P_1")}}.get(name)
                if tag_d:
                    r[name]["u_law_roll"], r[name]["u_law_one"] = band(AM.ln_ratio(tag_d["P_roll"], ref["size_table_9_2"][size]["Q_law_roll"])), band(AM.ln_ratio(tag_d["P_1"], ref["size_table_9_2"][size]["Q_law_one"]))
            if size in E1_SIZES and name in ("real", "copy"):
                tab = ref["e1_table_9_4"][size]
                r[name]["v"] = band((base[name]["E1"] - tab["L"]) / tab["D_law"])
        rows[size] = r
    ref_cols, cross = {}, {"cells": 0, "max_abs_diff": 0.0, "worst": None}
    if reference_columns:
        labs = [l for l in REF_LABELS if l in data_ref.label]
        dr_ref = collect(data_ref, labs, W)
        ref_cols = {lab: label_columns(dr_ref[lab], ref) for lab in labs}
        s2 = json.load(open(stage2_json or f"{MS}/values/stage2.json"))
        for lab in labs:
            for size, c in ref_cols[lab].items():
                cell = s2["rows"][size][lab]
                for key, js in (("E1", "E1"), ("u_law_roll", "u_law_roll"), ("u_law_one", "u_law_one"), ("P_roll", "P_roll"), ("P_1", "P_1")):
                    if key in c and js in cell:
                        for part in ("value", "lo", "hi"):
                            d = abs(c[key][part] - cell[js][part])
                            cross["cells"] += 1
                            if d > cross["max_abs_diff"]:
                                cross["max_abs_diff"], cross["worst"] = d, f"{lab} {size} {key} {part}"
        cross["pass"] = bool(cross["cells"] > 0 and cross["max_abs_diff"] <= 1e-9)
        cross["stage2_json"] = {"path": stage2_json or f"{MS}/values/stage2.json", "sha256": L.sha256(stage2_json or f"{MS}/values/stage2.json")}
    tdir = train_dir or f"{ROOT}/runs/lab/cloth_mid4_seeds03/train"
    pre = {}
    for name, p in (("vb2a", f"{HERE}/values/vb2a.json"), ("vb4", f"{HERE}/values/vb4.json")):
        if os.path.exists(p):
            j = json.load(open(p))
            pre[name] = {"path": p, "sha256": L.sha256(p), "pass": j.get("pass", j.get("vb2a", {}).get("pass_all_seeds")), "verdict_text": j.get("verdict_text")}
    doc = {"script": os.path.relpath(os.path.abspath(__file__), ROOT), "script_sha256": L.sha256(os.path.abspath(__file__)),
           "inputs": {"b_part": {"path": os.path.abspath(b_part), "sha256": L.sha256(b_part), "gpu_name": data_b.parts[0].gpu, "labels": data_b.parts[0].labels},
                      "reference_parts": [{"path": p.path, "sha256": p.sha256, "gpu_name": p.gpu} for p in data_ref.parts], "results_seeds_json": f"{ROOT}/results/cloth_sim_exp/results_seeds.json"},
           "config": {"b_ratio": L.B_RATIO, "b_mean": L.B_MEAN, "boot_seed": L.BOOT_SEED, "judge_epochs": list(judge_epochs), "thresholds": {"third": THIRD, "two_thirds": TWO_THIRDS, "vb1": VB1_BOUNDS}},
           "reference": {"size_table_9_2": {s: ref["size_table_9_2"][s] for s in SIZE_CLASS_SIZES}, "e1_table_9_4": ref["e1_table_9_4"], "L_ref_E1": ref["L_ref_E1"], "v4_thresholds": ref["v4_thresholds"]},
           "labels": info, "vb1": vb1, "used_run_checkpoints": used, "seed_status": seed_status, "columns": cols_b, "rows": rows, "size_classes": size_classes, "e1_classes": e1_classes, "hypotheses": h,
           "reference_columns": ref_cols, "crosscheck_stage2": cross, "training": training_values(tdir), "pre_checks": pre}
    doc = AM.clean(doc)
    os.makedirs(os.path.join(out_dir, "values"), exist_ok=True)
    out = os.path.join(out_dir, "values", "b.json")
    with open(out + ".tmp", "w") as f:
        json.dump(doc, f, indent=1, allow_nan=False)
    os.replace(out + ".tmp", out)
    with open(os.path.join(out_dir, "values", "b_run.json"), "w") as f:
        json.dump({"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "elapsed_s": round(time.time() - t0, 1), "values_json": out, "values_json_sha256": L.sha256(out), "script_sha256": doc["script_sha256"]}, f, indent=1)
    with open(os.path.join(out_dir, "tables_b.md"), "w") as f:
        f.write(tables(doc))
    return doc


# ------------------------------------------------------------------ tables ------------------------------------------------------------------------
def f3(v):
    return "–" if v is None else f"{v:.3f}"


def bt(b):
    return "–" if not b else f"{f3(b['value'])} [{f3(b['lo'])}, {f3(b['hi'])}]"


def tables(doc):
    cols, used, vb1 = doc["columns"], doc["used_run_checkpoints"], doc["vb1"]
    labs = list(doc["labels"])
    t = ["# Test B (mid4, seeds 0 and 3): values (made by analyze_b.py; numbers only, no verdict)", "",
         f"Draws {doc['config']['b_ratio']} (P) and {doc['config']['b_mean']} (E1); intervals are 95 % percentile intervals. Judged epochs {doc['config']['judge_epochs']}; ep10 is a description.", "",
         "## Training values and checks before the training", "", "| Item | Value |", "|---|---|"]
    for seed, tr in doc["training"].items():
        t.append(f"| {seed}: steps_total of the last epoch line, epoch-0 validation loss | {tr['steps_total_last_epoch']}, {tr['epoch0_val_z_visual_loss']} |")
        vc = tr.get("vb_checks") or {}
        if vc.get("vb2b"):
            t.append(f"| {seed}: VB2b relative difference to {vc['vb2b']['reference']} | {vc['vb2b']['relative_difference']:.3e} (above 1e-4: {vc['vb2b']['above_tolerance']}) |")
        if vc.get("vb3"):
            rel = [format(r["relative_difference"], ".4f") for r in vc["vb3"]["compared_with"]]
            t.append(f"| {seed}: VB3b relative differences to {[r['reference'] for r in vc['vb3']['compared_with']]} | {rel} |")
    for name, p in doc["pre_checks"].items():
        t.append(f"| {name} | pass {p['pass']} ({p.get('verdict_text')}) |")
    t += ["", "## VB1: trained sizes", "", "| Label | Used | " + " | ".join(f"{SIZE_NAME[s]} E1 / P_1 / P_roll" for s in TRAINED) + " | VB1 |", "|---|---|" + "---|" * (len(TRAINED) + 1)]
    for l in labs:
        t.append(f"| {l} | {used[l]} | " + " | ".join(f"{f3(vb1[l][s]['E1'])} (≤ {f3(vb1[l][s]['E1_max'])}) / {f3(vb1[l][s]['P_1'])} / {f3(vb1[l][s]['P_roll'])}" for s in TRAINED) + f" | {vb1[l]['pass']} |")
    t += ["", "## u_law at the sizes beyond the range", "", "| Label | Measure | " + " | ".join(SIZE_NAME[s] for s in SIZE_CLASS_SIZES) + " |", "|---|---|" + "---|" * len(SIZE_CLASS_SIZES)]
    for l in labs:
        for meas, key in (("rollout", "u_law_roll"), ("one step", "u_law_one")):
            t.append(f"| {l} | {meas} | " + " | ".join(bt(cols[l][s][key]) for s in SIZE_CLASS_SIZES) + " |")
    t += ["", "## Size classes (9.2)", "", "| Size | P_roll class | P_1 class |", "|---|---|---|"]
    for s in SIZE_CLASS_SIZES:
        t.append(f"| {SIZE_NAME[s]} | {doc['size_classes'][s]['P_roll']['class']} | {doc['size_classes'][s]['P_1']['class']} |")
    t += ["", "## E1 share v (9.3)", "", "| Label | " + " | ".join(SIZE_NAME[s] for s in E1_SIZES) + " |", "|---|" + "---|" * len(E1_SIZES)]
    for l in labs:
        t.append(f"| {l} | " + " | ".join(bt(cols[l][s].get("v")) for s in E1_SIZES) + " |")
    t += ["", "| Size | E1 class |", "|---|---|"] + [f"| {SIZE_NAME[s]} | {doc['e1_classes'][s]['class']} |" for s in E1_SIZES]
    t += ["", "## H-B2: Delta = u_law(0.26) − u_law(2.48)", "", "| Label | Used | P_roll Delta [95 %] | P_1 Delta [95 %] |", "|---|---|---|---|"]
    for l in labs:
        d = doc["hypotheses"]["H_B2"]["delta_by_label"].get(l)
        t.append(f"| {l} | {used[l]} | " + (f"{bt(d['P_roll'])} | {bt(d['P_1'])}" if d else "– | –") + " |")
    h = doc["hypotheses"]
    t += ["", "## Hypothesis conditions (9.4, arithmetic)", "", "| Item | Value |", "|---|---|", f"| H-B1: 2.48 P_roll class, 2.48 P_1 class | {h['H_B1']['2.48_P_roll_class']}, {h['H_B1']['2.48_P_1_class']} |",
          f"| H-B1: condition true / condition false | {h['H_B1']['condition_true']} / {h['H_B1']['condition_false']} |", f"| H-B0: condition true / condition false | {h['H_B0']['condition_true']} / {h['H_B0']['condition_false']} |",
          f"| H-B2: condition true / condition false | {h['H_B2']['condition_true']} / {h['H_B2']['condition_false']} |", ""]
    t += ["## Real, Enc→Dec and copy rows", "", "| Size | Row | P_roll | P_1 | E1 | u_law roll | u_law one | v |", "|---|---|---|---|---|---|---|---|"]
    for s, r in doc["rows"].items():
        for name in ("real", "recon", "copy"):
            x = r[name]
            t.append(f"| {SIZE_NAME[s]} | {name} | {bt(x.get('P_roll'))} | {bt(x.get('P_1'))} | {bt(x.get('E1'))} | {bt(x.get('u_law_roll'))} | {bt(x.get('u_law_one'))} | {bt(x.get('v'))} |")
    if doc["reference_columns"]:
        t += ["", "## Reference columns: mid4 seeds 1 and 2 of Stage 2 (no verdict)", "", "| Label | Measure | " + " | ".join(SIZE_NAME[s] for s in SIZE_CLASS_SIZES) + " |", "|---|---|" + "---|" * len(SIZE_CLASS_SIZES)]
        for l, c in doc["reference_columns"].items():
            for meas, key in (("u_law rollout", "u_law_roll"), ("u_law one step", "u_law_one")):
                t.append(f"| {l} | {meas} | " + " | ".join(bt(c[s].get(key)) for s in SIZE_CLASS_SIZES) + " |")
            t.append(f"| {l} | v (E1 share) at {', '.join(SIZE_NAME[s] for s in E1_SIZES)} | " + " | ".join(bt(c[s].get("v")) for s in E1_SIZES) + " |")
        cs = doc["crosscheck_stage2"]
        t += ["", f"Check against stage2.json: {cs['cells']} cells, largest |difference| {cs['max_abs_diff']:.3g}, pass {cs.get('pass')}.", ""]
    return "\n".join(t) + "\n"


# ------------------------------------------------------------------ self test ---------------------------------------------------------------------
def selftest():
    bad = []

    def chk(name, ok, detail=None):
        print(("PASS  " if ok else "FAIL  ") + name + (f"   {detail}" if detail is not None else ""))
        if not ok:
            bad.append(name)
    # Delta of constant draws: the difference of the two u_law, interval of width 0
    n = 2001
    Q_a, Q_b = 1.603, 0.669
    P_a, P_b = np.full(n, 1.30), np.full(n, 0.80)
    ua, ub = AM.ln_ratio(P_a, Q_a), AM.ln_ratio(P_b, Q_b)
    d = delta_band(ua, ub)
    chk("Delta with all episodes equal: value = u(0.26) - u(2.48), interval width 0", abs(d["value"] - (np.log(1.30) / np.log(Q_a) - np.log(0.80) / np.log(Q_b))) < 1e-12 and d["lo"] == d["hi"] == d["value"], d)
    # independence: the draws of the two sizes are different streams; the band of the difference is the percentile of the elementwise difference
    rng = np.random.default_rng(1)
    A, B = rng.normal(0.5, 0.1, n), rng.normal(0.3, 0.05, n)
    d2 = delta_band(A, B)
    chk("Delta interval = 2.5 / 97.5 percentile of the elementwise differences of the draws (row 0 is the point value)", abs(d2["lo"] - np.percentile((A - B)[1:], 2.5)) < 1e-12 and abs(d2["hi"] - np.percentile((A - B)[1:], 97.5)) < 1e-12 and d2["value"] == A[0] - B[0])
    chk("Delta of the same draws for both sizes would have width 0 (so the sizes must be resampled apart): a stream per size", delta_band(A, A)["lo"] == 0.0 == delta_band(A, A)["hi"])
    import ms_lib
    chk("the bootstrap weights of two sizes are different draws (fixed generator per size)", not np.array_equal(ms_lib.weights(100, 50, "a026"), ms_lib.weights(100, 50, "a248")))

    class FakePart:  # the arrays of one label m at two sizes
        def __init__(self, z):
            self.z, self.sizes = z, ["a026", "a248"]

        def arr(self, size, key):
            return self.z[f"{size}/{key}"].astype(float)

        def has(self, size, key):
            return f"{size}/{key}" in self.z

    def fake(rng, identical):
        z = {}
        for size, scale in (("a026", 0.9), ("a248", 0.7)):
            real = np.tile(rng.uniform(900, 1100, 13), (100, 1)) if identical else rng.uniform(900, 1100, (100, 13))
            roll = real * scale * (1.0 if identical else rng.uniform(0.9, 1.1, (100, 13)))
            z.update({f"{size}/px/real": real, f"{size}/px/m": roll, f"{size}/ahead1/m": real * 0.98, f"{size}/z1/m": np.full((100, 13), 0.4), f"{size}/z1/copy": np.ones((100, 13)), f"{size}/mmse/m": np.full((100, 13), 0.01)})
        return FakePart(z)
    refq = {"size_table_9_2": {"a026": {"Q_law_roll": 1.603, "Q_law_one": 1.10}, "a248": {"Q_law_roll": 0.669, "Q_law_one": 0.828}}}

    def b_of(P):
        out = {}
        for size in ("a026", "a248"):
            se = L.size_error_rows(P, size, "m", L.weights(100, L.B_RATIO, size), L.weights(100, L.B_MEAN, size))
            out[size] = {k: se[k] for k in ("P_roll", "P_1", "E1")}
        return out
    same = b_of(fake(np.random.default_rng(3), True))
    dsame = delta_band(u_of(same["a026"], refq, "a026", "roll"), u_of(same["a248"], refq, "a248", "roll"))
    want = np.log(same["a026"]["P_roll"][0]) / np.log(1.603) - np.log(same["a248"]["P_roll"][0]) / np.log(0.669)
    chk("hand input, all 100 episodes equal at 0.26 and at 2.48 (through ms_lib.size_error_rows): Delta = the difference of the two u_law and the interval has width 0", abs(dsame["value"] - want) < 1e-12 and dsame["hi"] - dsame["lo"] < 1e-12, dsame)
    P = fake(np.random.default_rng(4), False)
    dr = b_of(P)
    got = delta_band(u_of(dr["a026"], refq, "a026", "roll"), u_of(dr["a248"], refq, "a248", "roll"))
    plain = []  # a plain-loop bootstrap: every size has its own weights (fixed generator of the size)
    Wa, Wb = L.weights(100, L.B_RATIO, "a026"), L.weights(100, L.B_RATIO, "a248")
    for r in range(1, L.B_RATIO + 1):
        Pa = sum((Wa[r] * P.arr("a026", "px/m")[:, k]).sum() for k in range(1, 13)) / sum((Wa[r] * P.arr("a026", "px/real")[:, k]).sum() for k in range(1, 13))
        Pb = sum((Wb[r] * P.arr("a248", "px/m")[:, k]).sum() for k in range(1, 13)) / sum((Wb[r] * P.arr("a248", "px/real")[:, k]).sum() for k in range(1, 13))
        plain.append(np.log(Pa) / np.log(1.603) - np.log(Pb) / np.log(0.669))
    chk("the Delta interval equals a plain-loop bootstrap in which each size is resampled with its own weights (2.5 and 97.5 percentile of the 2,000 differences)", abs(got["lo"] - np.percentile(plain, 2.5)) < 1e-9 and abs(got["hi"] - np.percentile(plain, 97.5)) < 1e-9,
        (got["lo"], float(np.percentile(plain, 2.5)), got["hi"], float(np.percentile(plain, 97.5))))
    # classes
    b = lambda lo, hi: {"lo": lo, "hi": hi, "value": (lo + hi) / 2}
    c1 = classify3([0.1, 0.2, 0.3, -0.2], [b(0.0, 0.3), b(0.1, 0.33)], ("kept", "partial", "clamped"))
    c2 = classify3([0.4, 0.5, 0.6, 0.55], [b(0.35, 0.6), b(0.4, 0.65)], ("kept", "partial", "clamped"))
    c3 = classify3([0.7, 0.8, 0.9, 1.0], [b(0.7, 0.9), b(0.67, 1.1)], ("kept", "partial", "clamped"))
    c4 = classify3([0.2, 0.5, 0.8, 0.7], [b(0.1, 0.9)], ("kept", "partial", "clamped"))
    c5 = classify3([0.2, 0.3, 0.25, 0.28], [b(0.2, 0.35)], ("kept", "partial", "clamped"))
    chk("classes: kept (a negative value counts), partial, clamped, mixed values and an interval over the threshold are indeterminate", (c1["class"], c2["class"], c3["class"], c4["class"], c5["class"]) == ("kept", "partial", "clamped", "indeterminate", "indeterminate"),
        (c1["class"], c2["class"], c3["class"], c4["class"], c5["class"]))
    # v: E1 share and the ind shift
    ref = {"e1_table_9_4": {"a248": {"L": 0.33, "D_law": 0.2}, "ind": {"L": 0.37, "D_law": 0.05}}, "L_ref_E1": {"a080": 0.40, "a125": 0.37, "ind": 0.37, "a248": 0.33}}
    e1 = {"a248": np.full(5, 0.43), "ind": np.full(5, 0.47), "a080": np.full(5, 0.60), "a125": np.full(5, 0.37)}
    v248, vind = v_of(e1, ref, "a248"), v_of(e1, ref, "ind")
    chk("v = (E1 - L) / D_law at 2.48 = 0.5, and at ind (L raised by mean(E1 - L_ref) of a080 and a125 = 0.1) = (0.47 - 0.37 - 0.1) / 0.05 = 0", np.allclose(v248, 0.5) and np.allclose(vind, 0.0), (v248[0], vind[0]))
    # hypotheses arithmetic of H-B1
    chk("VB1 bounds: P_1 0.95-1.05, P_roll 0.90-1.10 are inclusive; E1 <= level", VB1_BOUNDS == {"P_1": (0.95, 1.05), "P_roll": (0.90, 1.10)})
    print(f"selftest: {'all pass' if not bad else 'FAILED: ' + ', '.join(bad)}")
    return 0 if not bad else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--b_part", default=B_PART)
    ap.add_argument("--out_dir", default=HERE)
    ap.add_argument("--b_labels", default="")
    ap.add_argument("--judge_epochs", default="14,15")
    ap.add_argument("--no_reference_columns", action="store_true")
    ap.add_argument("--train_dir", default=None)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    doc = analyze(a.b_part, a.out_dir, [x for x in a.b_labels.split(",") if x] or None, tuple(int(e) for e in a.judge_epochs.split(",")), not a.no_reference_columns, train_dir=a.train_dir)
    print(f"written {a.out_dir}/values/b.json and tables_b.md; crosscheck vs stage2.json: {doc['crosscheck_stage2']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
