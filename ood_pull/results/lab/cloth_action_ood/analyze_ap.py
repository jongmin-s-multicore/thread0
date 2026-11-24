"""CP3: values of test A' (design results/lab/design/20261112_cloth_action_ood_prime/design.md 7, 9 and 11; request CP3). CPU, numpy. Arithmetic only: no verdict sentence is written.
analyze_a.py (test A) is imported for its building blocks (parts, per-episode statistics, bootstrap bands, groups) and is not changed. Notation as in analyze_a.py and ao_lib.py:
pairs (episode, model step k = 2..12) of the n3 split; X = c_real(k) - c_real(k-1), Y = c_one(k) - c_recon(k-1), Y_par = Y . X / |X|; groups M-in (r <= 1, both balls in the position box), M-hi (0.6 < r <= 1),
M-out (r > 1, in the box); the cloth centre (c) by r = max(r_b, r_r), the blue ball (b) by r_b.

Per run-checkpoint (label) and evaluated size (the blue ball is the secondary measure):
  rho_c (primary)   s_c(M-out) / s_c(M-in);  gamma_c = gain_c(M-out) / gain_c(M-hi);  rho_b, gamma_b the same for the blue ball;  intervals: 95 % percentile of 2,000 draws, all episodes of the n3 split
                    are resampled, numerator and denominator from the same draw (the n1 values apart); rho by bin (r or r_b 1-1.5, 1.5-2, above 2) for both objects, no class; the clipped split of the M-out pairs
  keep counts       per object (cloth, blue) and group (M-in, M-hi, M-out): (1) pairs in the box (metadata), (2) Real centres at k-1 and k present and the Real displacement |X| > 0, (3) (2) and the Enc->Dec centres
                    at k-1 and k present, (4) (2) and the Enc->Dec centre at k-1 and the one-step centre at k present = the pairs that enter the slope; (2)-(4) count only pairs with |X| > 0 (design 7.2, added 2026-11-12 20:54:45 UTC).
                    The pairs with the four centres present and |X| = 0 are counted apart (n4_present_with_zero_x), those with the Real centres present and |X| = 0 too (n2_excluded_zero_x); the remaining fractions (3)/(2), (4)/(2)
                    ((1) to (3) are those of the reference part: Real and Enc->Dec do not depend on the label; (4) is per run-checkpoint)
  dropped blue pairs  the M-out pairs of the blue ball in (2) that are not in (4) (the Enc->Dec centre at k-1 or the one-step centre at k is missing): their E1 / the E1 of the pairs of (4) (E1 = sum z1 / sum z1/copy), the median r_b of both
  Real cloth step   the share of the cloth M-out pairs whose Real |X_c| is above the 99th percentile of the Real |X_c| of all pairs of the n1 split of the same size
  E1(G), P_1(G)     as in analyze_a.py
Checks (design 9.1; the scope is a range = the existing arms on ind, mid4 on a125, mid4 on ind; thresholds are compared with the full values of the json):
  VA1c  cloth readout     (a) Enc->Dec s_c(M-out) in 0.95-1.05, (b) cloth M-out pairs with the Real centres present (2)/(1) >= 0.95, (c) of those the pairs with the Enc->Dec centres present (3)/(2) >= 0.95
  VA1b  blue readout      (a) Enc->Dec s_b(M-out) in 0.95-1.05, (b) (2)/(1) >= 0.95 for the blue M-out pairs, (c) the Enc->Dec remaining fraction (3)/(2) of M-out is not below that of M-in by more than 0.05
  VA2   code path         s_b(M-in) of the n1 split within 0.05 of the A0b value of the same label (not applicable for mid4 seeds 0 and 3); s_c(M-in) of n1 is written as a value
  VA3c / VA3b  power      the M-out pairs that enter the slope (4) >= 300, per run-checkpoint, cloth / blue
  VA4   seeds             the splits of a size have the same seed and x0 in the episodes they share; the seeds of the splits overlap none of the seeds stored in cloth_sim and in the data of test A
  VA5c  cloth drop        the prediction's remaining fraction (4)/(2) of the cloth M-out pairs >= 0.95 and not below that of the cloth M-in pairs by more than 0.05
  VA5b  blue drop         (a) the remaining fraction (4)/(2) of the blue M-out pairs is not below that of the blue M-in pairs by more than 0.05, (b) E1(dropped M-out pairs) / E1(M-out pairs in the slope) in 0.90-1.10
                          (no dropped pair: (b) is true and marked "vacuous")
  VA6   data counts       copied from values/ap1_check.json of the data check of the generation chain, when it exists
Classes (9.2): follows rho >= 2/3, saturates rho <= 1/3, partial between; an ep15 run-checkpoint needs its 95 % interval inside the class range, else "indeterminate". The cloth class (rho_c) follows VA1c, VA2,
VA3c, VA4 and VA5c only: a failed one makes it "indeterminate". The blue class (rho_b) is written only for a run-checkpoint that passes VA1b, VA2, VA3b, VA4 and VA5b (else class null with the reason).
Arms and hypotheses (9.3): the arm class = the class of all six run-checkpoints (mid4: four) when they are equal, else "indeterminate"; for the blue ball only when every run-checkpoint has a class. H-follow and
H-saturate conditions (true / false, from the four existing arms' cloth classes), "all four partial", H-arm-same (judged only when all 24 existing run-checkpoints pass VA1c, VA2, VA3c, VA4, VA5c: max - min of the four
arms' mean rho_c, true <= 0.15, false >= 0.30). mid4 by size and mid4 seeds 0 and 3 (test B, no verdict column, field seed03_b) enter no hypothesis.

usage: python results/lab/cloth_action_ood/analyze_ap.py [--parts <npz> ...] [--out_dir results/lab/cloth_action_ood] [--a0 <a0.json>] [--data_root <A' data>] [--ap1_check <json>] [--selftest]
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ao_lib as L  # noqa: E402
import analyze_a as A  # noqa: E402

M = A.M
DRAWS = 2000
T_FOLLOW, T_SAT = A.T_FOLLOW, A.T_SAT
BINS = A.BINS
TH = {"enc_s_low": 0.95, "enc_s_high": 1.05, "real_present_min": 0.95, "enc_present_min": 0.95, "margin": 0.05, "va2_tol": 0.05, "min_pairs": 300, "cloth_remaining_min": 0.95,
      "e1_ratio_low": 0.90, "e1_ratio_high": 1.10, "arm_same_true": 0.15, "arm_same_false": 0.30, "real_step_percentile": 99.0}
DATA_ROOT = os.environ.get("DATASET_DIR", os.environ["DINO_WORK"] + "/data") + "/cloth_sim_action_ood_prime"
OLD_ROOTS = [L.OLD_DATA, L.NEW_DATA]  # the seeds stored in cloth_sim and in the data of test A
PARTS_GLOB = f"{L.ROOT}/runs/lab/cloth_action_ood_prime/eval/*.npz"
OBJ = (("blue", "b"), ("cloth", "c"))
GROUPS = ("in", "hi", "out")


# ------------------------------------------------------------------ per-pair arrays -------------------------------------------------------------
def pair_arrays(P, split, label):
    """per object key (b, c): the (n_ep, 11) boolean masks and values of the pairs of one split for one run-checkpoint (label) -> dict.
    real_pres: Real centres at k-1 and k present; real2: real_pres and the Real displacement |X| > 0 (the pairs of (2), design 7.2 as added on 2026-11-12 20:54:45 UTC); zero_x: real_pres and |X| = 0 (left out of (2)-(4));
    enc2: Enc->Dec centres at k-1 and k present; pred: Enc->Dec k-1 and one step k present; used: real2 and pred (the pairs of the slope, (4)); four_zero_x: the four centres present and |X| = 0;
    xn_real: |X| of the Real centres (NaN where a Real centre is missing, zeros kept); xn, yp: |X| and Y_par of the used pairs"""
    out = {}
    k = L.KS
    for obj, key in OBJ:
        real, recon = M.centres(P, split, "real", obj), M.centres(P, split, "recon", obj)
        pred = M.centres(P, split, label, obj, one=True) if label else None
        X, Y, m = L.pair_xy(real, recon, pred, "model" if label else "recon")
        xn, yp = L.parallel(X, Y)
        used = m & np.isfinite(xn) & np.isfinite(yp)
        real_pres = M.present(real[:, k], real[:, k - 1])
        xn_real = np.where(real_pres, np.linalg.norm(real[:, k] - real[:, k - 1], axis=-1), np.nan)
        real2 = real_pres & (xn_real > 0)
        pred_ok = M.present(recon[:, k - 1], pred[:, k]) if label else None
        out[key] = {"real_pres": real_pres, "real2": real2, "zero_x": real_pres & ~(xn_real > 0), "enc2": M.present(recon[:, k], recon[:, k - 1]), "pred": pred_ok, "used": used,
                    "four_zero_x": (real_pres & ~(xn_real > 0) & pred_ok) if label else None, "xn": xn, "yp": yp, "xn_real": xn_real}
    return out


def count(mask):
    return int(np.asarray(mask).sum())


def keep_reference(arr, groups):
    """(1), (2), (3) per object and group: label-independent (the reference part); n2_excluded_zero_x: pairs with the Real centres present and |X| = 0, left out of (2)"""
    res = {}
    for obj, key in OBJ:
        a = arr[key]
        res[obj] = {}
        for g in GROUPS:
            gm = groups[f"{key}_{g}"]
            n1, n2, n3 = count(gm), count(gm & a["real2"]), count(gm & a["real2"] & a["enc2"])
            res[obj][g] = {"n1_in_the_box": n1, "n2_real_centres": n2, "n3_real_and_enc_dec": n3, "n2_excluded_zero_x": count(gm & a["zero_x"])}
    return res


def keep_label(arr, groups):
    """(2), (3) and (4) per object and group for one run-checkpoint (all three count only the pairs with |X| > 0); n4_present_with_zero_x counts the pairs with the four centres present and |X| = 0, n2_excluded_zero_x those with the
    Real centres present and |X| = 0 (left out of (2)-(4))"""
    res = {}
    for obj, key in OBJ:
        a = arr[key]
        res[obj] = {}
        for g in GROUPS:
            gm = groups[f"{key}_{g}"]
            n2, n3, n4 = count(gm & a["real2"]), count(gm & a["real2"] & a["enc2"]), count(gm & a["used"])
            res[obj][g] = {"n2_real_centres": n2, "n3_real_and_enc_dec": n3, "n4_in_the_slope": n4, "n4_present_with_zero_x": count(gm & a["four_zero_x"]), "n2_excluded_zero_x": count(gm & a["zero_x"])}
    return res


def pool_counts(items, fields, fractions):
    """sum the integer fields of a list of {object: {group: {field: n}}} (one per high split) and recompute the fractions {name: (numerator, denominator)}"""
    out = {}
    for o in items[0]:
        out[o] = {}
        for g in items[0][o]:
            c = {f: sum(it[o][g][f] for it in items) for f in fields}
            for name, (num, den) in fractions.items():
                c[name] = c[num] / c[den] if c[den] else None
            out[o][g] = c
    return out


def frac_ok(v):
    return v is not None and np.isfinite(v)


def e1_sets(P, split, label, groups, arr):
    """per-episode statistics (count, sum z1, sum z1/copy) of the blue M-out pairs that were dropped (Real centres present, not in the slope) and that were kept (in the slope)"""
    k = L.KS
    z1, cp = P.arr(split, f"z1/{label}")[:, k], P.arr(split, "z1/copy")[:, k]
    a, gm = arr["b"], groups["b_out"]
    return {"dropped": A.ratio_stats(z1, cp, gm & a["real2"] & ~a["used"]), "kept": A.ratio_stats(z1, cp, gm & a["used"])}


def real_cloth_step(ref_arr_high, ref_arr_n1, groups_high):
    """share of the cloth M-out pairs of (2) (Real centres present and |X_c| > 0) whose Real |X_c| is above the 99th percentile of the Real |X_c| of all pairs of the n1 split of the same size (all pairs with both Real centres, zeros kept)"""
    xn1 = np.concatenate([a["c"]["xn_real"].ravel() for a in ref_arr_n1])
    xn1 = xn1[np.isfinite(xn1)]
    q = float(np.percentile(xn1, TH["real_step_percentile"])) if len(xn1) else float("nan")
    xs = np.concatenate([a["c"]["xn_real"][g["c_out"] & a["c"]["real2"]] for a, g in zip(ref_arr_high, groups_high)])
    return {"percentile": TH["real_step_percentile"], "n1_pairs": int(len(xn1)), "n1_threshold_px": q, "cloth_M_out_pairs": int(len(xs)), "above_threshold": int((xs > q).sum()) if len(xs) else 0,
            "fraction_above": (float((xs > q).mean()) if len(xs) else None)}


# ------------------------------------------------------------------ classes ---------------------------------------------------------------------
def point_class(v):
    return "follows" if v >= T_FOLLOW else ("saturates" if v <= T_SAT else "partial")


def classify_ap(rho, epoch, checks, written_only_if_checks_pass):
    """-> {"class": follows|saturates|partial|indeterminate|None, "reason": ...}. checks: ordered list of (name, value) with value True, False or None (not applicable); the first false one decides.
    written_only_if_checks_pass (the blue ball): a failed check gives class None (not written) instead of "indeterminate"."""
    v, lo, hi = rho["value"], rho["lo"], rho["hi"]
    for name, ok in checks:
        if ok is False:
            return {"class": None if written_only_if_checks_pass else "indeterminate", "reason": f"{name} not passed"}
    if not np.isfinite(v):
        return {"class": "indeterminate", "reason": "no value"}
    cls = point_class(v)
    if epoch == 15:
        inside = {"follows": lo >= T_FOLLOW, "saturates": hi <= T_SAT, "partial": lo > T_SAT and hi < T_FOLLOW}[cls] if np.isfinite(lo) and np.isfinite(hi) else False
        if not inside:
            return {"class": "indeterminate", "reason": f"ep15 interval [{lo:.3f}, {hi:.3f}] not inside the range of {cls}", "point_class": cls}
    return {"class": cls, "reason": "interval inside" if epoch == 15 else "point value (ep10)"}


# ------------------------------------------------------------------ the analysis ------------------------------------------------------------------
def stored_seed_sets(roots):
    import torch
    out = {}
    for root in roots:
        s = set()
        if os.path.isdir(root):
            for sp in sorted(os.listdir(root)):
                mp = os.path.join(root, sp, "metadata.pt")
                if os.path.exists(mp):
                    s |= {int(e["seed"]) for e in torch.load(mp, map_location="cpu", weights_only=True)}
        out[root] = s
    return out


def analyze(parts_paths, a0_path, data_root, out_dir, ap1_check=None, draws=DRAWS, old_roots=None, b_json=None):
    t0 = time.time()
    parts = sorted((A.APart(p) for p in parts_paths), key=lambda p: p.path)
    a0, ranges = A.load_a0(a0_path)
    va2_ref = A.a0b_reference(a0)
    meta, groups = {}, {}
    sizes_all = sorted({A.size_of(s) for p in parts for s in p.splits})
    n_of = {}
    for p in parts:
        for sp in p.splits:
            n = int(len(p.z[f"{sp}/kf"]))
            assert n_of.setdefault(sp, n) == n, f"split {sp} has a different number of episodes in two parts"

    def groups_of(rng_name, split):
        key = (rng_name, split)
        if key not in groups:
            if split not in meta:
                full = L.load_split(data_root, split + "_test")
                n = n_of[split]
                assert [str(x) for x in full["names"][:n]] == [str(x) for x in next(p for p in parts if split in p.splits).z[f"{split}/names"]], f"the episodes of {split} in the part are not the first {n} of the metadata"
                meta[split] = {k: (v[:n] if isinstance(v, (np.ndarray, list)) else v) for k, v in full.items()}
            m = meta[split]
            groups[key] = L.pair_groups(m["actions"], m["x0"], A.size_of(split), ranges[rng_name], "A", commanded=m.get("commanded"))
        return groups[key]

    # VA4: the same seed and x0 for the episodes that the splits of a size share; the stored seeds against the seeds of cloth_sim and of the data of test A
    old = stored_seed_sets(old_roots if old_roots is not None else OLD_ROOTS)
    va4 = {}
    for size in sizes_all:
        sp = sorted({s for p in parts for s in p.splits if A.size_of(s) == size})
        for s in sp:
            groups_of("existing" if size == "ind" else "mid4", s)  # loads the metadata
        ref = meta[sp[0]]
        m_ = min(len(meta[s]["names"]) for s in sp)
        seeds_new = set().union(*[set(meta[s]["seed"].tolist()) for s in sp])
        overlap = {r: int(len(seeds_new & s)) for r, s in old.items()}
        va4[size] = {"splits": sp, "n_episodes": {s: len(meta[s]["names"]) for s in sp}, "shared_episodes": m_, "seed_equal": all(np.array_equal(meta[s]["seed"][:m_], ref["seed"][:m_]) for s in sp),
                     "x0_equal": all(np.array_equal(meta[s]["x0"][:m_], ref["x0"][:m_]) for s in sp), "names_equal": all(meta[s]["names"][:m_] == ref["names"][:m_] for s in sp),
                     "noise_scale": {s: meta[s].get("noise_scale") for s in sp}, "seeds_unique_in_split": all(len(set(meta[s]["seed"].tolist())) == len(meta[s]["seed"]) for s in sp),
                     "seeds_overlapping": overlap, "existing_folders_read": {r: bool(len(s) > 0) for r, s in old.items()}, "n_seeds_checked": len(seeds_new)}
        va4[size]["pass"] = bool(va4[size]["seed_equal"] and va4[size]["x0_equal"] and va4[size]["names_equal"] and va4[size]["seeds_unique_in_split"] and all(v == 0 for v in overlap.values())
                                 and all(va4[size]["existing_folders_read"].values()))
    res = {"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "draws": draws, "thresholds": {"follows": T_FOLLOW, "saturates": T_SAT, **TH},
           "inputs": {"a0_json": {"path": os.path.abspath(a0_path), "sha256": L.sha256(a0_path)}, "data_root": data_root, "parts": [{"path": p.path, "sha256": p.sha256, "gpu": p.gpu, "labels": p.labels, "splits": p.splits, "models": p.meta.get("models"), "checkpoints": p.meta.get("checkpoints")} for p in parts],
                      "metadata_sha256": {s: L.sha256(os.path.join(data_root, s + "_test", "metadata.pt")) for s in sorted(meta)}, "seed_folders": {r: len(s) for r, s in old.items()}},
           "range_used": {k: {"A_b": float(v["A"][1]), "A_r": float(v["A"][0])} for k, v in ranges.items()}, "VA4": va4, "run_checkpoints": [], "rows": {}, "checks": {},
           "bootstrap": {"draws": draws, "boot_seed": M.BOOT_SEED, "episodes_resampled": {s: {sp: n_of[sp] for sp in sorted(n_of) if A.size_of(sp) == s} for s in sizes_all},
                         "rule": "the intervals of rho and gamma (and of the clipped split, the bins and the E1 ratio of the dropped pairs) resample all episodes of the n3 split; the n1 values resample the episodes of n1 apart"}}
    Wcache = {}

    def W_of(size, n):
        if (size, n) not in Wcache:
            Wcache[(size, n)] = M.weights(n, draws, size)
        return Wcache[(size, n)]

    def split_lists(part, size):
        sp = [s for s in part.splits if A.size_of(s) == size]
        return [s for s in sp if A.split_k(s) > 1], [s for s in sp if A.split_k(s) == 1]

    # reference rows (Real, Enc->Dec, copy), keep counts (1)-(3), VA1c and VA1b, the Real cloth step: per range, from the first part that has the splits
    va1c, va1b = {}, {}
    for size in sizes_all:
        rp = [p for p in parts if any(A.size_of(s) == size for s in p.splits)][0]
        high, n1 = split_lists(rp, size)
        for rng_name in ("existing", "mid4"):
            if rng_name == "existing" and size != "ind":
                continue
            rows = {}
            assert len({len(meta[s]["names"]) for s in high}) == 1, f"the splits with k > 1 of {size} have different numbers of episodes: pooling needs the same episodes"
            W = W_of(size, len(meta[high[0]]["names"]))
            for row in ("real", "recon", "copy"):
                Sh = A.pooled([A.pair_data(rp, s, None, row, groups_of(rng_name, s)) for s in high])
                rows[row] = {"blue": A.measures(Sh, W, "b"), "cloth": A.measures(Sh, W, "c"), **A.frame_measures(Sh, W)}
            arr_high = [pair_arrays(rp, s, None) for s in high]
            arr_n1 = [pair_arrays(rp, s, None) for s in n1]
            keep = pool_counts([keep_reference(a_, groups_of(rng_name, s)) for s, a_ in zip(high, arr_high)], ("n1_in_the_box", "n2_real_centres", "n3_real_and_enc_dec", "n2_excluded_zero_x"),
                               {"real_present_fraction": ("n2_real_centres", "n1_in_the_box"), "enc_dec_remaining_fraction": ("n3_real_and_enc_dec", "n2_real_centres")})
            real_step = real_cloth_step(arr_high, arr_n1, [groups_of(rng_name, s) for s in high])
            rc_, rb_ = rows["recon"]["cloth"], rows["recon"]["blue"]
            kc, kb = keep["cloth"], keep["blue"]
            va1c[(rng_name, size)] = {"reference_part": os.path.basename(rp.path), "s_c_M_out_enc_dec": rc_["s_out"]["value"], "real_present_fraction_M_out": kc["out"]["real_present_fraction"], "enc_dec_remaining_fraction_M_out": kc["out"]["enc_dec_remaining_fraction"],
                                      "pairs": {"n1": kc["out"]["n1_in_the_box"], "n2": kc["out"]["n2_real_centres"], "n3": kc["out"]["n3_real_and_enc_dec"]}}
            va1c[(rng_name, size)]["pass"] = bool(frac_ok(va1c[(rng_name, size)]["s_c_M_out_enc_dec"]) and TH["enc_s_low"] <= va1c[(rng_name, size)]["s_c_M_out_enc_dec"] <= TH["enc_s_high"]
                                                  and frac_ok(kc["out"]["real_present_fraction"]) and kc["out"]["real_present_fraction"] >= TH["real_present_min"]
                                                  and frac_ok(kc["out"]["enc_dec_remaining_fraction"]) and kc["out"]["enc_dec_remaining_fraction"] >= TH["enc_present_min"])
            fin, fout = kb["in"]["enc_dec_remaining_fraction"], kb["out"]["enc_dec_remaining_fraction"]
            va1b[(rng_name, size)] = {"reference_part": os.path.basename(rp.path), "s_b_M_out_enc_dec": rb_["s_out"]["value"], "real_present_fraction_M_out": kb["out"]["real_present_fraction"], "enc_dec_remaining_fraction_M_out": fout, "enc_dec_remaining_fraction_M_in": fin,
                                      "M_in_minus_M_out": (fin - fout if frac_ok(fin) and frac_ok(fout) else None), "pairs": {"n1": kb["out"]["n1_in_the_box"], "n2": kb["out"]["n2_real_centres"], "n3": kb["out"]["n3_real_and_enc_dec"]}}
            va1b[(rng_name, size)]["pass"] = bool(frac_ok(va1b[(rng_name, size)]["s_b_M_out_enc_dec"]) and TH["enc_s_low"] <= va1b[(rng_name, size)]["s_b_M_out_enc_dec"] <= TH["enc_s_high"]
                                                  and frac_ok(kb["out"]["real_present_fraction"]) and kb["out"]["real_present_fraction"] >= TH["real_present_min"]
                                                  and frac_ok(va1b[(rng_name, size)]["M_in_minus_M_out"]) and va1b[(rng_name, size)]["M_in_minus_M_out"] <= TH["margin"])
            res["rows"][f"{rng_name}/{size}"] = {"range_arm": rng_name, "size": size, "reference_part": os.path.basename(rp.path), "splits_high": high, "splits_n1": n1, "rows": rows, "keep_counts_reference": keep, "real_cloth_step_vs_n1": real_step}
    res["checks"]["VA1c"] = {f"{k[0]}/{k[1]}": v for k, v in va1c.items()}
    res["checks"]["VA1b"] = {f"{k[0]}/{k[1]}": v for k, v in va1b.items()}
    # run-checkpoints
    for P in parts:
        for label in P.labels:
            info = A.label_info(label, P)
            rng_name = A.RANGE_OF[info["arm"]]
            for size in sorted({A.size_of(s) for s in P.splits}):
                if rng_name == "existing" and size != "ind":
                    continue
                high, n1 = split_lists(P, size)
                assert n1 and high, f"{label} {size}: needs a split with k = 1 and one with k > 1"
                assert len({len(meta[s]["names"]) for s in high}) == 1 and len({len(meta[s]["names"]) for s in n1}) == 1, f"{size}: the splits with k > 1 (and those with k = 1) need the same episodes"
                W = W_of(size, len(meta[high[0]]["names"]))
                W1 = W_of(size, len(meta[n1[0]]["names"]))
                gh = [groups_of(rng_name, s) for s in high]
                arr_h = [pair_arrays(P, s, label) for s in high]
                Sh = A.pooled([A.pair_data(P, s, label, None, g) for s, g in zip(high, gh)])
                S1 = A.pooled([A.pair_data(P, s, label, None, groups_of(rng_name, s)) for s in n1])
                blue, cloth = A.measures(Sh, W, "b"), A.measures(Sh, W, "c")
                cloth["rho_by_bin"] = {}
                for name, lo, hi in BINS:  # rho_c by r bin: the per-episode statistics of the bin, pooled over the high splits
                    st = sum(A.episode_stats(a["c"]["xn"], a["c"]["yp"], a["c"]["used"] & g["c_out"] & (g["r"] > lo) & (g["r"] <= hi)) for a, g in zip(arr_h, gh))
                    cloth["rho_by_bin"][name] = dict(M.band(A.ratio(A.slope_of(W @ st), A.slope_of(W @ Sh[("c", "in")]))), used_pairs=A.used(st))
                n1m = A.n1_measures(S1, W1)
                keep = pool_counts([keep_label(a, g) for a, g in zip(arr_h, gh)], ("n2_real_centres", "n3_real_and_enc_dec", "n4_in_the_slope", "n4_present_with_zero_x", "n2_excluded_zero_x"),
                                   {"remaining_fraction": ("n4_in_the_slope", "n2_real_centres"), "enc_dec_remaining_fraction": ("n3_real_and_enc_dec", "n2_real_centres")})
                for o in keep:  # (1) pairs in the box of the label's range
                    for gg in GROUPS:
                        keep[o][gg]["n1_in_the_box"] = sum(count(g_[f"{'b' if o == 'blue' else 'c'}_{gg}"]) for g_ in gh)
                e1sets = [e1_sets(P, s, label, g, a) for s, g, a in zip(high, gh, arr_h)]
                dst, kst = sum(x["dropped"] for x in e1sets), sum(x["kept"] for x in e1sets)
                e1_ratio = M.band(A.ratio(A.sum_ratio_of(W @ dst), A.sum_ratio_of(W @ kst)))
                nd, nk = int(dst[:, 0].sum()), int(kst[:, 0].sum())
                rb_d = np.concatenate([gg["r_b"][(gg["b_out"] & a["b"]["real2"] & ~a["b"]["used"])] for a, gg in zip(arr_h, gh)])
                rb_k = np.concatenate([gg["r_b"][(gg["b_out"] & a["b"]["used"])] for a, gg in zip(arr_h, gh)])
                kb_out = keep["blue"]["out"]
                dropped_info = {"dropped_pairs": nd, "kept_pairs": nk, "dropped_plus_kept_equals_n2_of_blue_M_out": bool(nd + nk == kb_out["n2_real_centres"]), "E1_ratio_dropped_over_kept": e1_ratio,
                                "E1_ratio_note": ("none: no dropped pair, the E1 ratio is not defined" if nd == 0 else None), "r_b_median_dropped": (float(np.median(rb_d)) if len(rb_d) else None), "r_b_median_kept": (float(np.median(rb_k)) if len(rb_k) else None)}
                ref = va2_ref.get((label, size))
                va2 = {"s_b_n1": n1m["b"]["s_in"]["value"], "s_b_a0b": ref, "abs_diff": (abs(n1m["b"]["s_in"]["value"] - ref) if ref is not None else None), "s_c_n1": n1m["c"]["s_in"]["value"]}
                va2["pass"] = None if ref is None else bool(va2["abs_diff"] <= TH["va2_tol"])
                va2["note"] = "not applicable: no A0b value for this label (mid4 seeds 0 and 3 of test B)" if ref is None else None
                kc, kb = keep["cloth"], keep["blue"]
                va3c = {"used_M_out_pairs_cloth": kc["out"]["n4_in_the_slope"], "m_out_pairs_in_box": kc["out"]["n1_in_the_box"], "min": TH["min_pairs"]}
                va3c["pass"] = bool(va3c["used_M_out_pairs_cloth"] >= TH["min_pairs"])
                va3c["equals_pairs_of_the_slope"] = bool(va3c["used_M_out_pairs_cloth"] == cloth["used_pairs"]["out"])
                va3b = {"used_M_out_pairs_blue": kb["out"]["n4_in_the_slope"], "m_out_pairs_in_box": kb["out"]["n1_in_the_box"], "min": TH["min_pairs"]}
                va3b["pass"] = bool(va3b["used_M_out_pairs_blue"] >= TH["min_pairs"])
                va3b["equals_pairs_of_the_slope"] = bool(va3b["used_M_out_pairs_blue"] == blue["used_pairs"]["out"])
                rem = lambda k_: (k_["in"]["remaining_fraction"], k_["out"]["remaining_fraction"])
                (c_in, c_out), (b_in, b_out) = rem(kc), rem(kb)
                va5c = {"remaining_fraction_M_in": c_in, "remaining_fraction_M_out": c_out, "M_in_minus_M_out": (c_in - c_out if frac_ok(c_in) and frac_ok(c_out) else None)}
                va5c["pass"] = bool(frac_ok(c_out) and c_out >= TH["cloth_remaining_min"] and va5c["M_in_minus_M_out"] is not None and va5c["M_in_minus_M_out"] <= TH["margin"])
                vac = e1_ratio["value"]
                vacuous = nd == 0
                va5b = {"remaining_fraction_M_in": b_in, "remaining_fraction_M_out": b_out, "M_in_minus_M_out": (b_in - b_out if frac_ok(b_in) and frac_ok(b_out) else None), "E1_ratio_dropped_over_kept": vac, "vacuous_no_dropped_pair": vacuous}
                va5b["pass_a"] = bool(va5b["M_in_minus_M_out"] is not None and va5b["M_in_minus_M_out"] <= TH["margin"])
                va5b["pass_b"] = bool(vacuous or (frac_ok(vac) and TH["e1_ratio_low"] <= vac <= TH["e1_ratio_high"]))
                va5b["pass"] = bool(va5b["pass_a"] and va5b["pass_b"])
                flags_c = [("VA1c", va1c[(rng_name, size)]["pass"]), ("VA2", va2["pass"]), ("VA4", va4[size]["pass"]), ("VA3c", va3c["pass"]), ("VA5c", va5c["pass"])]
                flags_b = [("VA1b", va1b[(rng_name, size)]["pass"]), ("VA2", va2["pass"]), ("VA4", va4[size]["pass"]), ("VA3b", va3b["pass"]), ("VA5b", va5b["pass"])]
                cls_c = classify_ap(cloth["rho"], info["epoch"], flags_c, False)
                cls_b = classify_ap(blue["rho"], info["epoch"], flags_b, True)
                entry = {**info, "size": size, "case": M.case_of(info["arm"] if info["arm"] in M.TRAINED else "mid4", size), "case_name": "motion variable beyond its range", "range_arm": rng_name,
                         "part": os.path.basename(P.path), "gpu": P.gpu, "splits_n1": n1, "splits_high": high, "k_high": [A.split_k(s) for s in high], "cloth": cloth, "blue": blue, **A.frame_measures(Sh, W), "n1": n1m,
                         "keep_counts": keep, "dropped_blue_pairs": dropped_info, "class_cloth": cls_c, "class_blue": cls_b, "VA1c": va1c[(rng_name, size)]["pass"], "VA1b": va1b[(rng_name, size)]["pass"], "VA2": va2, "VA3c": va3c, "VA3b": va3b,
                         "VA4": va4[size]["pass"], "VA5c": va5c, "VA5b": va5b, "cloth_checks_all_pass": bool(all(v is not False for _, v in flags_c)), "blue_checks_all_pass": bool(all(v is not False for _, v in flags_b)),
                         "bootstrap": {"episodes_resampled_high": int(len(meta[high[0]]["names"])), "episodes_resampled_n1": int(len(meta[n1[0]]["names"])), "draws": draws, "boot_seed": M.BOOT_SEED,
                                       "weights": "ms_lib.weights(n, draws, size): row 0 ones, rows 1.. multinomial counts of np.random.default_rng([BOOT_SEED, index of the size in ms_lib.SIZES, draws])"},
                         "verdict_column": info["arm"] != "mid4_b"}
                res["run_checkpoints"].append(entry)
                print(f"  {label} {size}: rho_c {cloth['rho']['value']:.3f} [{cloth['rho']['lo']:.3f}, {cloth['rho']['hi']:.3f}] {cls_c['class']}; rho_b {blue['rho']['value']:.3f} {cls_b['class']}; "
                      f"cloth M-out used {kc['out']['n4_in_the_slope']}, blue {kb['out']['n4_in_the_slope']}", flush=True)
    for name, key in (("VA2", "VA2"), ("VA3c", "VA3c"), ("VA3b", "VA3b"), ("VA5c", "VA5c"), ("VA5b", "VA5b")):
        res["checks"][name] = {f"{e['label']}/{e['size']}": e[key] for e in res["run_checkpoints"]}
    res["checks"]["VA4"] = va4
    if ap1_check and os.path.exists(ap1_check):
        j = json.load(open(ap1_check))
        res["checks"]["VA6"] = {"from": ap1_check, "sha256": L.sha256(ap1_check), "enforced": j.get("VA6", {}).get("enforced"), "cases": j.get("VA6", {}).get("cases"), "data_check_pass": j.get("pass")}
    else:
        res["checks"]["VA6"] = None
    arms_and_hypotheses(res)
    ckpt = {lab: {"model": p.meta["models"][lab], **p.meta["checkpoints"][lab]} for p in parts for lab in p.labels if p.meta.get("checkpoints") and lab in p.meta["checkpoints"]}
    for e in res["seed03_b"]["run_checkpoints"]:
        e["checkpoint"] = ckpt.get(e["label"])
    if b_json and os.path.exists(b_json):
        bj = json.load(open(b_json))
        res["seed03_b"]["vb1_from_b_json"] = {"path": b_json, "sha256": L.sha256(b_json), "vb1": bj.get("vb1")}
    else:
        res["seed03_b"]["vb1_from_b_json"] = None
    res["seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.join(out_dir, "values"), exist_ok=True)
    L.jdump(res, os.path.join(out_dir, "values", "ap.json"))
    with open(os.path.join(out_dir, "tables_ap.md"), "w") as f:
        f.write(tables(res))
    return res


def arms_and_hypotheses(res):
    """arm classes (cloth and blue), the conditions of the hypotheses of 9.3 and the field of mid4 seeds 0 and 3"""
    rc = [e for e in res["run_checkpoints"] if e["verdict_column"]]
    arms = {}
    for arm in A.EXISTING_ARMS + ["mid4"]:
        for size in sorted({e["size"] for e in rc if e["arm"] == arm}):
            es = [e for e in rc if e["arm"] == arm and e["size"] == size]
            cc = [e["class_cloth"]["class"] for e in es]
            bc = [e["class_blue"]["class"] for e in es]
            rho_c = [e["cloth"]["rho"]["value"] for e in es]
            blue_written = all(c is not None for c in bc)
            arms[f"{arm}/{size}"] = {"arm": arm, "size": size, "n_run_checkpoints": len(es), "labels": [e["label"] for e in es], "classes_cloth": cc, "classes_blue": bc,
                                     "arm_class_cloth": cc[0] if len(set(cc)) == 1 and cc[0] != "indeterminate" else "indeterminate",
                                     "arm_class_blue": (bc[0] if len(set(bc)) == 1 and bc[0] != "indeterminate" else "indeterminate") if blue_written else None,
                                     "blue_class_written_for_all": bool(blue_written), "rho_c_values": rho_c, "rho_c_mean": (float(np.mean([v for v in rho_c if np.isfinite(v)])) if any(np.isfinite(v) for v in rho_c) else None),
                                     "n_defined_rho_c": int(np.isfinite(rho_c).sum())}
    res["arms"] = arms
    ex = {a: arms.get(f"{a}/ind") for a in A.EXISTING_ARMS}
    complete = all(v is not None and v["n_run_checkpoints"] == 6 for v in ex.values())
    cl = {a: (v["arm_class_cloth"] if v else None) for a, v in ex.items()}
    means = [v["rho_c_mean"] for v in ex.values() if v and v["rho_c_mean"] is not None]
    spread = float(max(means) - min(means)) if len(means) == 4 else None
    status = lambda h: "condition_true" if h["condition_true"] else ("condition_false" if h["condition_false"] else "cannot_decide")
    existing = [e for e in rc if e["arm"] in A.EXISTING_ARMS]
    checks24 = bool(len(existing) == 24 and all(e["VA1c"] and e["VA2"]["pass"] is not False and e["VA3c"]["pass"] and e["VA4"] and e["VA5c"]["pass"] for e in existing))
    judged = bool(complete and checks24 and spread is not None)
    res["hypotheses"] = {
        "complete_existing_arms": complete, "existing_arm_classes_cloth": cl,
        "H_follow": {"condition_true": bool(complete and all(c == "follows" for c in cl.values())), "condition_false": bool(complete and all(c in ("saturates", "partial") for c in cl.values()))},
        "H_saturate": {"condition_true": bool(complete and all(c == "saturates" for c in cl.values())), "condition_false": bool(complete and all(c in ("follows", "partial") for c in cl.values()))},
        "all_four_partial": bool(complete and all(c == "partial" for c in cl.values())),
        "H_arm_same": {"arm_mean_rho_c": {a: (v["rho_c_mean"] if v else None) for a, v in ex.items()}, "max_minus_min": spread, "existing_run_checkpoints": len(existing), "all_24_pass_VA1c_VA2_VA3c_VA4_VA5c": checks24,
                       "judged": judged, "condition_true": bool(judged and spread <= TH["arm_same_true"]), "condition_false": bool(judged and spread >= TH["arm_same_false"])},
        "existing_arm_classes_blue": {a: (v["arm_class_blue"] if v else None) for a, v in ex.items()},
        "inputs": "the four existing arms only (ind only, ind + a026, ind + a248, ind + a026 + a248), run-checkpoints seed 0, 1, 2 x ep10, ep15; the hypotheses are judged on the cloth class (rho_c); mid4 and test B seeds are not in these conditions"}
    h = res["hypotheses"]
    h["H_follow"]["arithmetic_status"], h["H_saturate"]["arithmetic_status"], h["H_arm_same"]["arithmetic_status"] = status(h["H_follow"]), status(h["H_saturate"]), status(h["H_arm_same"])
    h["H_arm_same"]["reason_not_judged"] = (None if judged else ("the four existing arms are not complete" if not complete else ("not all 24 existing run-checkpoints pass VA1c, VA2, VA3c, VA4, VA5c" if not checks24 else "no spread")))
    res["seed03_b"] = {"note": "mid4 seeds 0 and 3 of test B: no verdict column; they enter no arm class and no hypothesis condition (design 9.3)", "run_checkpoints": [
        {"label": e["label"], "seed": e["seed"], "epoch": e["epoch"], "size": e["size"], "rho_c": e["cloth"]["rho"], "class_cloth": e["class_cloth"], "rho_b": e["blue"]["rho"], "class_blue": e["class_blue"],
         "used_M_out_pairs_cloth": e["VA3c"]["used_M_out_pairs_cloth"], "used_M_out_pairs_blue": e["VA3b"]["used_M_out_pairs_blue"]} for e in res["run_checkpoints"] if not e["verdict_column"]]}


# ------------------------------------------------------------------ the list of pairs ---------------------------------------------------------------------
PAIR_COLUMNS = ["split", "episode", "k", "r_b", "r", "in_box", "blue_group", "cloth_group"] + [f"{o}_{c}" for o in ("cloth", "blue") for c in ("real_km1", "real_k", "enc_km1", "enc_k", "one_k")] \
    + [f"{o}_{c}" for o in ("cloth", "blue") for c in ("x_zero", "n2", "n3", "n4")]


def group_name(g, key):
    """the group of a pair of the blue ball (key b, by r_b) or the cloth centre (key c, by r): M-in, M-hi (also in M-in), M-out, or none (position out)"""
    return "M-out" if g[f"{key}_out"] else ("M-in+M-hi" if g[f"{key}_hi"] else ("M-in" if g[f"{key}_in"] else "none"))


def finite(arr, e, idx):
    return bool(np.isfinite(arr[e, idx]).all())


def pair_list(parts_paths, label, size, a0_path, data_root, episodes=None, find_dropped=0):
    """one row per pair (episode, model step k = 2..12) of the n3 split of a run-checkpoint: r_b, r, in the position box, the group of the blue ball (by r_b) and of the cloth centre (by r), for each object the presence of the five
    centres (Real k-1, Real k, Enc->Dec k-1, Enc->Dec k, one step k), x_zero (the Real centres are present and |X| = 0: the pair is left out of n2-n4) and the keep counts, which count only pairs with |X| > 0: n2 (Real centres at k-1 and k),
    n3 (and the Enc->Dec centres at k-1 and k), n4 (and the Enc->Dec k-1 and the one step k centre: the pair enters the slope). Returns (rows as dicts, episodes listed). With find_dropped = N and no episodes: the first N episodes with a blue M-out pair in n2 that is not in the slope."""
    parts = [A.APart(p) for p in parts_paths]
    P = next(p for p in parts if label in p.labels)
    a0, ranges = A.load_a0(a0_path)
    info = A.label_info(label, P)
    rng_name = A.RANGE_OF[info["arm"]]
    high = [s for s in P.splits if A.size_of(s) == size and A.split_k(s) > 1]
    rows = []
    for sp in high:
        n = int(len(P.z[f"{sp}/kf"]))
        full = L.load_split(data_root, sp + "_test")
        m = {k: (v[:n] if isinstance(v, (np.ndarray, list)) else v) for k, v in full.items()}
        g = L.pair_groups(m["actions"], m["x0"], size, ranges[rng_name], "A", commanded=m.get("commanded"))
        arr = pair_arrays(P, sp, label)
        cen = {o: {"real": M.centres(P, sp, "real", obj), "recon": M.centres(P, sp, "recon", obj), "one": M.centres(P, sp, label, obj, one=True)} for obj, o in OBJ}
        dropped_eps = sorted({int(e) for e in np.argwhere(g["b_out"] & arr["b"]["real2"] & ~arr["b"]["used"])[:, 0]})
        if episodes is None:
            episodes = dropped_eps[:find_dropped] if find_dropped else list(range(n))
        for e in episodes:
            for j in range(11):
                k = j + 2
                row = {"split": sp, "episode": int(e), "k": k, "r_b": float(g["r_b"][e, j]), "r": float(g["r"][e, j]), "in_box": bool(not g["pos_out"][e, j]), "blue_group": group_name({kk: v[e, j] for kk, v in g.items() if kk.startswith("b_")}, "b"),
                       "cloth_group": group_name({kk: v[e, j] for kk, v in g.items() if kk.startswith("c_")}, "c")}
                for obj, o in (("cloth", "c"), ("blue", "b")):
                    c = cen[o]
                    row.update({f"{obj}_real_km1": finite(c["real"], e, k - 1), f"{obj}_real_k": finite(c["real"], e, k), f"{obj}_enc_km1": finite(c["recon"], e, k - 1), f"{obj}_enc_k": finite(c["recon"], e, k), f"{obj}_one_k": finite(c["one"], e, k)})
                    a = arr[o]
                    row.update({f"{obj}_x_zero": bool(a["zero_x"][e, j]), f"{obj}_n2": bool(a["real2"][e, j]), f"{obj}_n3": bool(a["real2"][e, j] and a["enc2"][e, j]), f"{obj}_n4": bool(a["used"][e, j])})
                rows.append(row)
    return rows, (sorted(set(r["episode"] for r in rows)))


# ------------------------------------------------------------------ tables ------------------------------------------------------------------------
f3 = A.f3
band_txt = A.band_txt


def f4(v):
    return "–" if v is None or not np.isfinite(v) else f"{v:.4f}"


def tables(res):
    c = res["checks"]
    L_ = ["# Test A': values (made by analyze_ap.py; numbers only, no verdict)", "",
          f"Draws {res['draws']}, intervals are 95 % percentile intervals (all episodes of the n3 split resampled). Classes: follows rho >= {T_FOLLOW:.3f}, saturates rho <= {T_SAT:.3f}; an ep15 class needs its interval inside the class range. "
          "The primary measure is the cloth centre (rho_c); the blue ball (rho_b) is secondary.", ""]
    L_ += ["## Readout checks per range (VA1c cloth, VA1b blue)", "", "| Range | Object | Reference part (Real, Enc→Dec) | Enc→Dec s(M-out) | Real present (2)/(1) | Enc→Dec remaining (3)/(2) M-out | M-in | pairs (1) / (2) / (3) | Pass |", "|---|---|---|---|---|---|---|---|---|"]
    for k, v in c["VA1c"].items():
        L_.append(f"| {k} | cloth VA1c | {v['reference_part']} | {f3(v['s_c_M_out_enc_dec'])} | {f4(v['real_present_fraction_M_out'])} | {f4(v['enc_dec_remaining_fraction_M_out'])} | – | {v['pairs']['n1']} / {v['pairs']['n2']} / {v['pairs']['n3']} | {v['pass']} |")
    for k, v in c["VA1b"].items():
        L_.append(f"| {k} | blue VA1b | {v['reference_part']} | {f3(v['s_b_M_out_enc_dec'])} | {f4(v['real_present_fraction_M_out'])} | {f4(v['enc_dec_remaining_fraction_M_out'])} | {f4(v['enc_dec_remaining_fraction_M_in'])} | {v['pairs']['n1']} / {v['pairs']['n2']} / {v['pairs']['n3']} | {v['pass']} |")
    L_ += ["", "## VA4 and VA6", "", "| Check | Where | Value | Pass |", "|---|---|---|---|"]
    for k, v in c["VA4"].items():
        L_.append(f"| VA4 same seeds | {k} | splits {', '.join(v['splits'])} (episodes {v['n_episodes']}); episodes 0-{v['shared_episodes'] - 1}: seed equal {v['seed_equal']}, x0 equal {v['x0_equal']}; seeds overlapping {v['seeds_overlapping']} of {v['n_seeds_checked']} | {v['pass']} |")
    if c.get("VA6"):
        for k, v in (c["VA6"].get("cases") or {}).items():
            L_.append(f"| VA6 data counts | {k} | blue M-out pairs {v.get('blue_M_out_pairs_in_the_box')}, threshold {v.get('threshold')} (expected {v.get('expected')}) | {v.get('pass')} |")
    L_ += ["", "## Run-checkpoints: cloth centre (primary)", "",
           "| Label | Size | Case | Epoch | rho_c [95 %] | Class | M-out pairs used (in the box) | s_c(M-in) | s_c(M-out) | gain_c(M-hi) | gain_c(M-out) | gamma_c [95 %] | VA1c | VA2 diff | VA3c | VA4 | VA5c |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for e in res["run_checkpoints"]:
        cl = e["cloth"]
        L_.append(f"| {e['label']} | {e['size']} | {e['case']} | {e['epoch']} | {band_txt(cl['rho'])} | {e['class_cloth']['class']} | {e['VA3c']['used_M_out_pairs_cloth']} ({e['VA3c']['m_out_pairs_in_box']}) | {f3(cl['s_in']['value'])} | {f3(cl['s_out']['value'])} | "
                  f"{f3(cl['gain_hi']['value'])} | {f3(cl['gain_out']['value'])} | {band_txt(cl['gamma'])} | {e['VA1c']} | {f3(e['VA2']['abs_diff'])} | {e['VA3c']['pass']} | {e['VA4']} | {e['VA5c']['pass']} |")
    L_ += ["", "## Run-checkpoints: blue ball (secondary; class only when VA1b, VA2, VA3b, VA4, VA5b pass)", "",
           "| Label | Size | Epoch | rho_b [95 %] | Class | M-out pairs used (in the box) | s_b(M-in) | s_b(M-out) | gamma_b [95 %] | VA1b | VA3b | VA5b (a) | VA5b (b) | Reason |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for e in res["run_checkpoints"]:
        b = e["blue"]
        L_.append(f"| {e['label']} | {e['size']} | {e['epoch']} | {band_txt(b['rho'])} | {e['class_blue']['class'] or 'not written'} | {e['VA3b']['used_M_out_pairs_blue']} ({e['VA3b']['m_out_pairs_in_box']}) | {f3(b['s_in']['value'])} | {f3(b['s_out']['value'])} | "
                  f"{band_txt(b['gamma'])} | {e['VA1b']} | {e['VA3b']['pass']} | {e['VA5b']['pass_a']} | {e['VA5b']['pass_b']} | {e['class_blue']['reason']} |")
    L_ += ["", "## Keep counts (per run-checkpoint; (1) in the box, (2) Real centres present, (3) and Enc→Dec present, (4) pairs in the slope; remaining fractions (3)/(2) and (4)/(2))", "",
           "| Label | Size | Cloth M-in (1) / (2) / (3) / (4) / (3)/(2) / (4)/(2) | Cloth M-hi | Cloth M-out | Blue M-in | Blue M-hi | Blue M-out |", "|---|---|---|---|---|---|---|---|"]
    for e in res["run_checkpoints"]:
        kk = e["keep_counts"]
        cells = [f"{kk[o][g]['n1_in_the_box']} / {kk[o][g]['n2_real_centres']} / {kk[o][g]['n3_real_and_enc_dec']} / {kk[o][g]['n4_in_the_slope']} / {f4(kk[o][g]['enc_dec_remaining_fraction'])} / {f4(kk[o][g]['remaining_fraction'])}" for o in ("cloth", "blue") for g in GROUPS]
        L_.append(f"| {e['label']} | {e['size']} | " + " | ".join(cells) + " |")
    L_ += ["", "## Keep counts of the reference (Real and Enc→Dec; (1) pairs in the box, (2) Real centres, (3) Real and Enc→Dec centres)", "", "| Range | Object | Group | (1) | (2) | (3) | (2)/(1) | (3)/(2) |", "|---|---|---|---|---|---|---|---|"]
    for key, r in res["rows"].items():
        for o in ("cloth", "blue"):
            for g in GROUPS:
                k_ = r["keep_counts_reference"][o][g]
                L_.append(f"| {key} | {o} | M-{g} | {k_['n1_in_the_box']} | {k_['n2_real_centres']} | {k_['n3_real_and_enc_dec']} | {f4(k_['real_present_fraction'])} | {f4(k_['enc_dec_remaining_fraction'])} |")
    L_ += ["", "## Dropped blue M-out pairs (Real centre present, not in the slope)", "", "| Label | Size | Dropped pairs | Kept pairs | E1 dropped / E1 kept [95 %] | r_b median dropped | r_b median kept | Remaining M-in | Remaining M-out |", "|---|---|---|---|---|---|---|---|---|"]
    for e in res["run_checkpoints"]:
        d = e["dropped_blue_pairs"]
        L_.append(f"| {e['label']} | {e['size']} | {d['dropped_pairs']} | {d['kept_pairs']} | {band_txt(d['E1_ratio_dropped_over_kept']) if d['dropped_pairs'] else 'none (no dropped pair)'} | {f3(d['r_b_median_dropped'])} | {f3(d['r_b_median_kept'])} | {f4(e['VA5b']['remaining_fraction_M_in'])} | {f4(e['VA5b']['remaining_fraction_M_out'])} |")
    L_ += ["", "## Real cloth step against the n1 split", "", "| Range | Size | n1 pairs | 99th percentile of Real |X_c| (px) | Cloth M-out pairs | Above | Fraction |", "|---|---|---|---|---|---|---|---|"]
    for key, r in res["rows"].items():
        s = r["real_cloth_step_vs_n1"]
        L_.append(f"| {r['range_arm']} | {r['size']} | {s['n1_pairs']} | {f3(s['n1_threshold_px'])} | {s['cloth_M_out_pairs']} | {s['above_threshold']} | {f4(s['fraction_above'])} |")
    L_ += ["", "## E1 and P_1 by group (groups by r; the frame-level quantities)", "", "| Label | Size | E1 M-in | E1 M-hi | E1 M-out | P_1 M-in | P_1 M-hi | P_1 M-out |", "|---|---|---|---|---|---|---|---|"]
    for e in res["run_checkpoints"]:
        L_.append(f"| {e['label']} | {e['size']} | " + " | ".join(band_txt(e["E1"]["r"][g]) for g in GROUPS) + " | " + " | ".join(band_txt(e["P_1"]["r"][g]) for g in GROUPS) + " |")
    L_ += ["", "## rho by bin (cloth by r, blue by r_b; no class)", "", "| Label | Size | rho_c 1–1.5 | 1.5–2 | above 2 | rho_b 1–1.5 | 1.5–2 | above 2 |", "|---|---|---|---|---|---|---|---|"]
    for e in res["run_checkpoints"]:
        L_.append(f"| {e['label']} | {e['size']} | " + " | ".join(band_txt(e["cloth"]["rho_by_bin"][n]) for n, _, _ in BINS) + " | " + " | ".join(band_txt(e["blue"]["rho_by_bin"][n]) for n, _, _ in BINS) + " |")
    L_ += ["", "## M-out pairs split by the commanded steps (no verdict)", "", "| Label | Size | Cloth: pairs clipped / unclipped | rho_c clipped [95 %] | rho_c unclipped [95 %] | Blue: pairs clipped / unclipped | rho_b clipped | rho_b unclipped |", "|---|---|---|---|---|---|---|---|"]
    for e in res["run_checkpoints"]:
        cc, cb = e["cloth"].get("clipped_split"), e["blue"].get("clipped_split")
        if cb and cc:
            L_.append(f"| {e['label']} | {e['size']} | {cc['clipped']['used_pairs']} / {cc['unclipped']['used_pairs']} | {band_txt(cc['clipped']['rho'])} | {band_txt(cc['unclipped']['rho'])} | "
                      f"{cb['clipped']['used_pairs']} / {cb['unclipped']['used_pairs']} | {f3(cb['clipped']['rho']['value'])} | {f3(cb['unclipped']['rho']['value'])} |")
    L_ += ["", "## Real, Enc→Dec and copy rows", "", "| Range | Size | Row | s_c(M-in) | s_c(M-out) | rho_c | gamma_c | s_b(M-in) | s_b(M-out) | rho_b | gamma_b | E1 (r, M-out) | P_1 (r, M-out) |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, r in res["rows"].items():
        for row, v in r["rows"].items():
            L_.append(f"| {r['range_arm']} | {r['size']} | {row} | {f3(v['cloth']['s_in']['value'])} | {f3(v['cloth']['s_out']['value'])} | {f3(v['cloth']['rho']['value'])} | {f3(v['cloth']['gamma']['value'])} | "
                      f"{f3(v['blue']['s_in']['value'])} | {f3(v['blue']['s_out']['value'])} | {f3(v['blue']['rho']['value'])} | {f3(v['blue']['gamma']['value'])} | {f3(v['E1']['r']['out']['value'])} | {f3(v['P_1']['r']['out']['value'])} |")
    L_ += ["", "## Arms (9.3)", "", "| Arm | Size | Run-checkpoints | Cloth classes | Cloth arm class | rho_c mean | Blue classes | Blue arm class |", "|---|---|---|---|---|---|---|---|"]
    for k, a in res["arms"].items():
        L_.append(f"| {a['arm']} | {a['size']} | {a['n_run_checkpoints']} | {', '.join(a['classes_cloth'])} | {a['arm_class_cloth']} | {f3(a['rho_c_mean'])} | {', '.join(str(x) for x in a['classes_blue'])} | {a['arm_class_blue']} |")
    h = res["hypotheses"]
    L_ += ["", "## Hypothesis conditions (arithmetic of 9.3; four existing arms; cloth class)", "", "| Item | Value |", "|---|---|",
           f"| complete existing arms (six run-checkpoints each) | {h['complete_existing_arms']} |", f"| existing arm classes (cloth) | {h['existing_arm_classes_cloth']} |",
           f"| H-follow: condition true / condition false ({h['H_follow']['arithmetic_status']}) | {h['H_follow']['condition_true']} / {h['H_follow']['condition_false']} |", f"| H-saturate: condition true / condition false ({h['H_saturate']['arithmetic_status']}) | {h['H_saturate']['condition_true']} / {h['H_saturate']['condition_false']} |",
           f"| all four partial | {h['all_four_partial']} |", f"| H-arm-same: arm mean rho_c | {', '.join(f'{a} {f3(v)}' for a, v in h['H_arm_same']['arm_mean_rho_c'].items())} |",
           f"| H-arm-same: max − min | {f3(h['H_arm_same']['max_minus_min'])} (all 24 pass VA1c, VA2, VA3c, VA4, VA5c: {h['H_arm_same']['all_24_pass_VA1c_VA2_VA3c_VA4_VA5c']}; judged: {h['H_arm_same']['judged']}; true ≤ 0.15: {h['H_arm_same']['condition_true']}, false ≥ 0.30: {h['H_arm_same']['condition_false']}; {h['H_arm_same']['arithmetic_status']}) |",
           f"| existing arm classes (blue) | {h['existing_arm_classes_blue']} |", ""]
    if res["seed03_b"]["run_checkpoints"]:
        L_ += ["## mid4 seeds 0 and 3 of test B (no verdict column)", "", "| Label | Size | Epoch | rho_c [95 %] | Class (cloth) | rho_b [95 %] | Class (blue) | M-out used (cloth / blue) | Checkpoint sha256 |", "|---|---|---|---|---|---|---|---|---|"]
        for e in res["seed03_b"]["run_checkpoints"]:
            L_.append(f"| {e['label']} | {e['size']} | {e['epoch']} | {band_txt(e['rho_c'])} | {e['class_cloth']['class']} | {band_txt(e['rho_b'])} | {e['class_blue']['class'] or 'not written'} | {e['used_M_out_pairs_cloth']} / {e['used_M_out_pairs_blue']} | {((e.get('checkpoint') or {}).get('sha256') or '–')[:16]} |")
        L_.append("")
    return "\n".join(L_) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--parts", nargs="*", default=None)
    ap.add_argument("--out_dir", default=f"{L.ROOT}/results/lab/cloth_action_ood")
    ap.add_argument("--a0", default=f"{L.ROOT}/results/lab/cloth_action_ood/a0.json")
    ap.add_argument("--data_root", default=DATA_ROOT)
    ap.add_argument("--ap1_check", default=f"{L.ROOT}/results/lab/cloth_action_ood/values/ap1_check.json")
    ap.add_argument("--draws", type=int, default=DRAWS)
    ap.add_argument("--b_json", default=f"{L.ROOT}/results/lab/cloth_mid4_seeds03/values/b.json", help="test B: its VB1 result goes into the field seed03_b")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--pairs", default=None, help="LABEL:SIZE (e.g. s0_e15:ind): write the list of pairs of the n3 split of this run-checkpoint (one row per pair, the keep counts (2)-(4) of both objects) instead of the analysis")
    ap.add_argument("--pairs_episodes", default=None, help="episodes of the list, e.g. 3,17 (default: with --pairs_find_dropped N the first N episodes that have a blue M-out pair in (2) that is not in the slope, else all)")
    ap.add_argument("--pairs_find_dropped", type=int, default=0)
    ap.add_argument("--pairs_out", default=None, help="tab separated file of the list (default: standard output)")
    a = ap.parse_args()
    if a.selftest:
        import ap_synth
        return ap_synth.selftest()
    paths = a.parts if a.parts else sorted(glob.glob(PARTS_GLOB))
    assert paths, f"no parts: {PARTS_GLOB}"
    if a.pairs:
        label, size = a.pairs.split(":")
        eps = [int(x) for x in a.pairs_episodes.split(",")] if a.pairs_episodes else None
        rows, eps_listed = pair_list(paths, label, size, a.a0, a.data_root, eps, a.pairs_find_dropped)
        out = open(a.pairs_out, "w") if a.pairs_out else sys.stdout
        out.write("\t".join(PAIR_COLUMNS) + "\n")
        for r in rows:
            out.write("\t".join((f"{r[c]:.6f}" if isinstance(r[c], float) else str(int(r[c])) if isinstance(r[c], bool) else str(r[c])) for c in PAIR_COLUMNS) + "\n")
        if a.pairs_out:
            out.close()
        print(f"{len(rows)} pairs of {label} on {size}, episodes {eps_listed[:50]}", file=sys.stderr)
        return 0
    res = analyze(paths, a.a0, a.data_root, a.out_dir, a.ap1_check, a.draws, b_json=a.b_json)
    print(f"written {a.out_dir}/values/ap.json and tables_ap.md ({res['seconds']} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
