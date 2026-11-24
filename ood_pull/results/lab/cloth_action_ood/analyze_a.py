"""CA4: values of the action-OOD test (design results/lab/design/20261112_cloth_action_ood/design.md, 7, 8 and 9; request CA4). CPU, numpy. Arithmetic only: no verdict sentence is written.

Input: the evaluation parts runs/lab/cloth_action_ood/eval/*.npz (eval_ood.py: keys <size>_n<k>/..., the keys of cloth_size_eval2.py), the metadata.pt of the new splits, a0.json (ranges of CA2).
Split names: <size>_n1 (k = 1: the training distribution, code-path check VA2, 100 episodes) and the split with k > 1 ("high": <size>_n3, 200 episodes for ind and 300 for a125 in the design of
2026-11-12 18:03:22 UTC; several high splits with the same episodes would be pooled).
Per run-checkpoint (label) and evaluated size, from the one-step centres (A.3 of the multisize design) of the blue ball (b) and the cloth centre (c):
  groups     blue: M-in, M-hi, M-out, Position-out by r_b; cloth centre: the same by r = max(r_b, r_r) (ao_lib.py)
  s(G), gain(G)   slope (with intercept) of Y_par on |X| and sum Y_par / sum |X| over the pairs of G;  rho = s(M-out) / s(M-in), gamma = gain(M-out) / gain(M-hi), same draw;
                  rho by r_b bin (1-1.5, 1.5-2, above 2) = s(bin) / s(M-in), blue only (no class)
  E1(G), P_1(G)   sum z1 / sum z1/copy and sum ahead1 / sum px(real) over the pairs of G, by r and by r_b
  intervals       95 % percentile of 2,000 draws; all episodes of the n3 split are resampled with replacement (design 7, 18:33:54 UTC), the 100 episodes of n1 apart (VA2);
                  numerator and denominator of a ratio come from the same draw (ms_lib.weights, fixed seed per size)
  clipped split   the M-out pairs split into clipped pairs (a blue step among the five env steps of the pair differs from the commanded step, ao_lib.CLIP_ATOL) and unclipped pairs: pairs, rho_b, gamma_b
                  of both (cloth centre and E1 / P_1: a step of either ball), no verdict (design 7)
  class (9.2)     follows rho >= 2/3, saturates rho <= 1/3, partial between; an ep15 run-checkpoint needs the 95 % interval inside the range of its class, otherwise "indeterminate";
                  also indeterminate: fewer than 300 used M-out pairs (VA3), VA1 or VA2 not passed, no value
  arm (9.3)       the class when all six run-checkpoints (mid4: four) have the same class, else "indeterminate"; the hypothesis conditions use the four existing arms only
  rows            Real, Enc->Dec (recon) and copy rows for every (range, size) from the reference part, with the same groups
Checks: VA1 (Enc->Dec s_b on M-out in 0.95-1.05, visible fraction >= 0.95), VA2 (s_b(M-in) of the n1 split within 0.05 of the A0b value of the same label), VA3 (>= 300 M-out pairs of the n3 split
that enter the slope: the four blue centres present (real k-1 and k, Enc->Dec k-1, one step k), clipped pairs included; the M-out pairs in the position box are in the json too), VA4 (same seed and x0 for the episodes that the splits of a size share, 0-99; the seeds of the new splits against the seeds of cloth_sim). mid4 seeds 0 and 3 (test B, arm "mid4_b") go to the separate field seed03_b and not into any class or condition.

usage: python results/lab/cloth_action_ood/analyze_a.py [--parts <npz> ...] [--out_dir results/lab/cloth_action_ood] [--a0 <a0.json>] [--data_root <new data>] [--b_json <b.json>] [--selftest]
"""
import argparse
import glob
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ao_lib as L  # noqa: E402

sys.path.insert(0, L.MS)
import ms_lib as M  # noqa: E402

RUNS_A = dict(M.RUNS)
RUNS_A.update({"mid4_s0": ("mid4_b", 0), "mid4_s3": ("mid4_b", 3)})  # test B seeds: no verdict column
EXISTING_ARMS = ["ind_only", "ind_a026", "ind_a248", "ref"]
RANGE_OF = {"ind_only": "existing", "ind_a026": "existing", "ind_a248": "existing", "ref": "existing", "mid4": "mid4", "mid4_b": "mid4"}
DRAWS = 2000
T_FOLLOW, T_SAT = 2 / 3, 1 / 3
BINS = [("1-1.5", 1.0, 1.5), ("1.5-2", 1.5, 2.0), (">2", 2.0, np.inf)]
VA = {"enc_s_low": 0.95, "enc_s_high": 1.05, "visible_min": 0.95, "va2_tol": 0.05, "m_out_min_pairs": 300}
DEFAULT_PARTS = f"{L.ROOT}/runs/lab/cloth_action_ood/eval/*.npz"


# ------------------------------------------------------------------ data --------------------------------------------------------------------------
class APart:
    """one evaluation npz (eval_ood.py): arrays under <split>/, meta"""

    def __init__(self, path):
        z = np.load(path)
        self.path, self.sha256 = os.path.abspath(path), L.sha256(path)
        self.meta = json.loads(str(z["meta"]))
        self.z = {k: z[k] for k in z.files if k != "meta"}
        self.splits = sorted({k.split("/")[0] for k in self.z if k.endswith("/kf")})
        self.labels = list(self.meta["models"])
        self.gpu = self.meta.get("gpu_name")

    def has(self, split, key):
        return f"{split}/{key}" in self.z

    def arr(self, split, key):
        return self.z[f"{split}/{key}"].astype(np.float64)


def split_k(split):
    """ind_n2 -> 2.0"""
    return float(split.split("_n")[1])


def size_of(split):
    return split.split("_n")[0]


def label_info(label, part):
    run, ep = M.parse_label(label, part.meta["models"])
    assert run in RUNS_A, f"unknown run {run} (label {label})"
    return {"label": label, "run": run, "arm": RUNS_A[run][0], "seed": RUNS_A[run][1], "epoch": ep}


# ------------------------------------------------------------------ statistics --------------------------------------------------------------------
def episode_stats(xn, yp, mask):
    """(n_ep, 5): per episode the count, sum x, sum y, sum x^2, sum xy over the pairs of the mask (x = |X|, y = Y_par)"""
    x, y = np.where(mask, xn, 0.0), np.where(mask, yp, 0.0)
    return np.stack([mask.sum(1), x.sum(1), y.sum(1), (x * x).sum(1), (x * y).sum(1)], 1).astype(float)


def ratio_stats(num, den, mask):
    """(n_ep, 3): per episode the count, sum num, sum den over the pairs of the mask (pairs with both finite only)"""
    mk = mask & np.isfinite(num) & np.isfinite(den)
    return np.stack([mk.sum(1), np.where(mk, num, 0.0).sum(1), np.where(mk, den, 0.0).sum(1)], 1).astype(float)


def slope_of(T):
    with np.errstate(all="ignore"):
        n, sx, sy, sxx, sxy = (T[:, i] for i in range(5))
        return (sxy - sx * sy / n) / (sxx - sx * sx / n)


def gain_of(T):
    with np.errstate(all="ignore"):
        return T[:, 2] / T[:, 1]


def sum_ratio_of(T):
    with np.errstate(all="ignore"):
        return T[:, 1] / T[:, 2]


def ratio(a, b):
    with np.errstate(all="ignore"):
        return a / b


def used(stats):
    return int(stats[:, 0].sum())


# ------------------------------------------------------------------ pairs of a split ------------------------------------------------------------
def pair_data(P, split, label, row, groups):
    """per-episode statistics of one split for one object-independent set: dict name -> (n_ep, 5 or 3) arrays.
    label: the model label or None for the rows real / recon / copy (row)."""
    out = {}
    for obj, key in (("blue", "b"), ("cloth", "c")):
        real, recon = M.centres(P, split, "real", obj), M.centres(P, split, "recon", obj)
        pred = M.centres(P, split, label, obj, one=True) if label else None
        X, Y, m = L.pair_xy(real, recon, pred, "model" if label else row)
        xn, yp = L.parallel(X, Y)
        ok = m & np.isfinite(xn) & np.isfinite(yp)
        out[f"{key}_visible"] = ok  # kept as a mask (n_ep, 11)
        for g in ("in", "hi", "out"):
            out[(key, g)] = episode_stats(xn, yp, ok & groups[f"{key}_{g}"])
        if f"{key}_out_clipped" in groups:  # the M-out pairs split by the commanded steps (blue ball for b; either ball for c)
            for sub in ("clipped", "unclipped"):
                out[(key, "out_" + sub)] = episode_stats(xn, yp, ok & groups[f"{key}_out_{sub}"])
        if key == "b":
            for name, lo, hi in BINS:
                out[("b", "bin_" + name)] = episode_stats(xn, yp, ok & groups["b_out"] & (groups["r_b"] > lo) & (groups["r_b"] <= hi))
    k = L.KS
    px_real = P.arr(split, "px/real")[:, k]
    if label:
        z1, z1c, ahead = P.arr(split, f"z1/{label}")[:, k], P.arr(split, "z1/copy")[:, k], P.arr(split, f"ahead1/{label}")[:, k]
    elif row == "real":
        z1, z1c, ahead = np.zeros_like(px_real), np.ones_like(px_real), px_real
    elif row == "recon":
        z1, z1c, ahead = np.full_like(px_real, np.nan), np.ones_like(px_real), P.arr(split, "px/recon")[:, k]
    else:
        z1, z1c, ahead = np.ones_like(px_real), np.ones_like(px_real), np.full_like(px_real, np.nan)
    for by, gk in (("r", "c"), ("b", "b")):
        for g in ("in", "hi", "out") + (("out_clipped", "out_unclipped") if f"{gk}_out_clipped" in groups else ()):
            out[("E1", by, g)] = ratio_stats(z1, z1c, groups[f"{gk}_{g}"])
            out[("P1", by, g)] = ratio_stats(ahead, px_real, groups[f"{gk}_{g}"])
    return out


def pooled(dicts):
    out = {}
    for d in dicts:
        for k, v in d.items():
            if isinstance(k, str):  # masks are not summed
                out[k] = v if k not in out else np.concatenate([out[k], v], axis=1)
            else:
                out[k] = out[k] + v if k in out else v.copy()
    return out


# ------------------------------------------------------------------ measures ----------------------------------------------------------------------
def measures(S, W, obj):
    """bands of s, gain, rho, gamma (and rho by bin for the blue ball) of one object from the pooled statistics S"""
    T = {g: W @ S[(obj, g)] for g in ("in", "hi", "out")}
    s_in, s_hi, s_out = slope_of(T["in"]), slope_of(T["hi"]), slope_of(T["out"])
    g_hi, g_out = gain_of(T["hi"]), gain_of(T["out"])
    res = {"s_in": M.band(s_in), "s_hi": M.band(s_hi), "s_out": M.band(s_out), "gain_hi": M.band(g_hi), "gain_out": M.band(g_out), "rho": M.band(ratio(s_out, s_in)), "gamma": M.band(ratio(g_out, g_hi)),
           "used_pairs": {g: used(S[(obj, g)]) for g in ("in", "hi", "out")}}
    if obj == "b":
        res["rho_by_bin"] = {name: dict(M.band(ratio(slope_of(W @ S[("b", "bin_" + name)]), s_in)), used_pairs=used(S[("b", "bin_" + name)])) for name, _, _ in BINS}
    if (obj, "out_clipped") in S:  # design 7, clipped split: no verdict
        res["clipped_split"] = {}
        for name in ("clipped", "unclipped"):
            Tn = W @ S[(obj, "out_" + name)]
            s_n, g_n = slope_of(Tn), gain_of(Tn)
            res["clipped_split"][name] = {"used_pairs": used(S[(obj, "out_" + name)]), "s_out": M.band(s_n), "gain_out": M.band(g_n), "rho": M.band(ratio(s_n, s_in)), "gamma": M.band(ratio(g_n, g_hi))}
    return res


def frame_measures(S, W):
    out = {"E1": {}, "P_1": {}}
    for by in ("r", "b"):
        gs = ("in", "hi", "out") + (("out_clipped", "out_unclipped") if ("E1", by, "out_clipped") in S else ())
        out["E1"][by] = {g: dict(M.band(sum_ratio_of(W @ S[("E1", by, g)])), used_pairs=used(S[("E1", by, g)])) for g in gs}
        out["P_1"][by] = {g: dict(M.band(sum_ratio_of(W @ S[("P1", by, g)])), used_pairs=used(S[("P1", by, g)])) for g in gs}
    return out


def n1_measures(S, W):
    """the code-path values of the n1 split: slope and gain of M-in, blue and cloth centre"""
    out = {}
    for obj in ("b", "c"):
        T = W @ S[(obj, "in")]
        out[obj] = {"s_in": M.band(slope_of(T)), "gain_in": M.band(gain_of(T)), "used_pairs": used(S[(obj, "in")])}
    return out


# ------------------------------------------------------------------ classes -----------------------------------------------------------------------
def classify(rho, epoch, n_out_pairs, va):
    """-> {"class": follows|saturates|partial|indeterminate, "reason": ...}; rho: band dict; n_out_pairs: the M-out pairs of the n3 split that enter the slope (the four blue centres present: real k-1 and k,
    Enc->Dec k-1, one step k), clipped pairs included (VA3, design of 2026-11-12 ~18:30 UTC)"""
    v, lo, hi = rho["value"], rho["lo"], rho["hi"]
    if not va["VA1"]:
        return {"class": "indeterminate", "reason": "VA1 not passed"}
    if va["VA2"] is False:
        return {"class": "indeterminate", "reason": "VA2 not passed"}
    if n_out_pairs < VA["m_out_min_pairs"]:
        return {"class": "indeterminate", "reason": f"VA3: {n_out_pairs} M-out pairs < {VA['m_out_min_pairs']}"}
    if not np.isfinite(v):
        return {"class": "indeterminate", "reason": "no value"}
    cls = "follows" if v >= T_FOLLOW else ("saturates" if v <= T_SAT else "partial")
    if epoch == 15:
        inside = {"follows": lo >= T_FOLLOW, "saturates": hi <= T_SAT, "partial": lo > T_SAT and hi < T_FOLLOW}[cls] if np.isfinite(lo) and np.isfinite(hi) else False
        if not inside:
            return {"class": "indeterminate", "reason": f"ep15 interval [{lo:.3f}, {hi:.3f}] not inside the range of {cls}", "point_class": cls}
    return {"class": cls, "reason": "interval inside" if epoch == 15 else "point value (ep10)"}


# ------------------------------------------------------------------ the analysis ------------------------------------------------------------------
def load_a0(path):
    a0 = json.load(open(path))
    ranges = {}
    for arm, r in a0["arms"].items():
        lo = np.array([[r["position_box"][ball][ax][0] for ax in "xyz"] for ball in ("red", "blue")])
        hi = np.array([[r["position_box"][ball][ax][1] for ax in "xyz"] for ball in ("red", "blue")])
        ranges[arm] = {"A": np.array([r["A_r"], r["A_b"]]), "A_aligned": np.array([r["A_r_aligned"], r["A_b_aligned"]]), "box": np.stack([lo, hi], -1)}
    return a0, ranges


def a0b_reference(a0):
    """(label, size) -> s_b(M-in) of A0b: the 24 Stage 0 labels on ind and the mid4 labels of Stage 2 on ind and a125"""
    ref = {}
    for r in a0["a0b"]["rows"] + a0["a0b"].get("extra_rows_mid4_stage2", []):
        ref[(r["label"], r["size"])] = r["s_b_m_in"]
    return ref


def analyze(parts_paths, a0_path, data_root, out_dir, b_json=None, draws=DRAWS):
    t0 = time.time()
    parts = sorted((APart(p) for p in parts_paths), key=lambda p: p.path)
    a0, ranges = load_a0(a0_path)
    va2_ref = a0b_reference(a0)
    meta, groups = {}, {}
    sizes_all = sorted({size_of(s) for p in parts for s in p.splits})

    n_of = {}  # episodes of a split in the parts (the evaluation may cover the first N episodes only, --max_eps)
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
            groups[key] = L.pair_groups(m["actions"], m["x0"], size_of(split), ranges[rng_name], "A", commanded=m.get("commanded"))
        return groups[key]

    # VA4: the same seed and x0 for every episode index that all splits of a size have (0-99 for n1 and n3), and the seeds of the new splits against the seeds stored in cloth_sim
    old_seeds = set()
    try:
        import torch
        for sp_old in sorted(os.listdir(L.OLD_DATA)):
            mp = os.path.join(L.OLD_DATA, sp_old, "metadata.pt")
            if os.path.exists(mp):
                old_seeds |= {int(e["seed"]) for e in torch.load(mp, map_location="cpu", weights_only=True)}
    except OSError:
        old_seeds = set()
    va4 = {}
    for size in sizes_all:
        sp = sorted({s for p in parts for s in p.splits if size_of(s) == size})
        for s in sp:
            groups_of("existing" if size == "ind" else "mid4", s)  # loads the metadata
        ref = meta[sp[0]]
        m_ = min(len(meta[s]["names"]) for s in sp)
        seeds_new = set().union(*[set(meta[s]["seed"].tolist()) for s in sp])
        va4[size] = {"splits": sp, "n_episodes": {s: len(meta[s]["names"]) for s in sp}, "shared_episodes": m_, "seed_equal": all(np.array_equal(meta[s]["seed"][:m_], ref["seed"][:m_]) for s in sp),
                     "x0_equal": all(np.array_equal(meta[s]["x0"][:m_], ref["x0"][:m_]) for s in sp), "names_equal": all(meta[s]["names"][:m_] == ref["names"][:m_] for s in sp),
                     "noise_scale": {s: meta[s].get("noise_scale") for s in sp}, "seeds_unique_in_split": all(len(set(meta[s]["seed"].tolist())) == len(meta[s]["seed"]) for s in sp),
                     "seeds_overlapping_cloth_sim": int(len(seeds_new & old_seeds)) if old_seeds else None, "n_seeds_checked": len(seeds_new)}
        va4[size]["pass"] = bool(va4[size]["seed_equal"] and va4[size]["x0_equal"] and va4[size]["names_equal"] and va4[size]["seeds_unique_in_split"] and va4[size]["seeds_overlapping_cloth_sim"] in (0, None))
    res = {"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "draws": draws, "thresholds": {"follows": T_FOLLOW, "saturates": T_SAT, **VA},
           "inputs": {"a0_json": {"path": os.path.abspath(a0_path), "sha256": L.sha256(a0_path)}, "data_root": data_root, "parts": [{"path": p.path, "sha256": p.sha256, "gpu": p.gpu, "labels": p.labels, "splits": p.splits} for p in parts],
                      "metadata_sha256": {s: L.sha256(os.path.join(data_root, s + "_test", "metadata.pt")) for s in sorted(meta)}},
           "range_used": {k: {"A_b": float(v["A"][1]), "A_r": float(v["A"][0])} for k, v in ranges.items()}, "VA4": va4, "run_checkpoints": [], "rows": {}, "checks": {},
           "bootstrap": {"draws": draws, "boot_seed": M.BOOT_SEED, "episodes_resampled": {s: {sp: n_of[sp] for sp in sorted(n_of) if size_of(sp) == s} for s in sizes_all},
                         "rule": "the intervals of rho_b and gamma_b (and of the clipped split) resample all episodes of the n3 split; the n1 values (VA2) resample the episodes of n1 apart"}}
    Wcache = {}

    def W_of(size, n):
        if (size, n) not in Wcache:
            Wcache[(size, n)] = M.weights(n, draws, size)
        return Wcache[(size, n)]

    # reference rows: Real, Enc->Dec, copy for every (range, size) from the first part that has the splits
    va1 = {}
    for size in sizes_all:
        rp = [p for p in parts if any(size_of(s) == size for s in p.splits)][0]
        sp = [s for s in rp.splits if size_of(s) == size]
        high, n1 = [s for s in sp if split_k(s) > 1], [s for s in sp if split_k(s) == 1]
        for rng_name in ("existing", "mid4"):
            if rng_name == "existing" and size != "ind":
                continue
            rows = {}
            for row in ("real", "recon", "copy"):
                per_split = [pair_data(rp, s, None, row, groups_of(rng_name, s)) for s in high]
                Sh = pooled(per_split)
                assert len({len(meta[s]["names"]) for s in high}) == 1, f"the splits with k > 1 of {size} have different numbers of episodes: pooling needs the same episodes"
                W = W_of(size, len(meta[high[0]]["names"]))
                rows[row] = {"blue": measures(Sh, W, "b"), "cloth": measures(Sh, W, "c"), **frame_measures(Sh, W)}
                if row == "recon":
                    out_cand = sum(int(groups_of(rng_name, s)["b_out"].sum()) for s in high)
                    vis = int(sum((pd["b_visible"] & groups_of(rng_name, s)["b_out"]).sum() for pd, s in zip(per_split, high)))
                    s_enc = rows["recon"]["blue"]["s_out"]["value"]
                    va1[(rng_name, size)] = {"s_b_M_out_enc_dec": s_enc, "visible_fraction": vis / out_cand if out_cand else float("nan"), "n_M_out_candidates": out_cand, "n_visible": vis,
                                             "pass": bool(out_cand > 0 and VA["enc_s_low"] <= s_enc <= VA["enc_s_high"] and vis / out_cand >= VA["visible_min"])}
            res["rows"][f"{rng_name}/{size}"] = {"range_arm": rng_name, "size": size, "reference_part": os.path.basename(rp.path), "splits_high": high, "splits_n1": n1, "rows": rows}
    res["checks"]["VA1"] = {f"{k[0]}/{k[1]}": v for k, v in va1.items()}
    # run-checkpoints
    for P in parts:
        for label in P.labels:
            info = label_info(label, P)
            rng_name = RANGE_OF[info["arm"]]
            for size in sorted({size_of(s) for s in P.splits}):
                if rng_name == "existing" and size != "ind":
                    continue
                sp = [s for s in P.splits if size_of(s) == size]
                high, n1 = [s for s in sp if split_k(s) > 1], [s for s in sp if split_k(s) == 1]
                assert n1 and high, f"{label} {size}: needs a split with k = 1 and one with k > 1: {sp}"
                assert len({len(meta[s]["names"]) for s in high}) == 1 and len({len(meta[s]["names"]) for s in n1}) == 1, f"{size}: the splits with k > 1 (and those with k = 1) need the same episodes"
                W = W_of(size, len(meta[high[0]]["names"]))  # all episodes of the n3 split are resampled (design 7, 2026-11-12 18:33:54 UTC)
                W1 = W_of(size, len(meta[n1[0]]["names"]))  # the n1 values (VA2) are resampled apart
                Sh = pooled([pair_data(P, s, label, None, groups_of(rng_name, s)) for s in high])
                S1 = pooled([pair_data(P, s, label, None, groups_of(rng_name, s)) for s in n1])
                blue, cloth = measures(Sh, W, "b"), measures(Sh, W, "c")
                n1m = n1_measures(S1, W1)
                ref = va2_ref.get((label, size))
                va2 = {"s_b_n1": n1m["b"]["s_in"]["value"], "s_b_a0b": ref, "abs_diff": (abs(n1m["b"]["s_in"]["value"] - ref) if ref is not None else None)}
                va2["pass"] = None if ref is None else bool(va2["abs_diff"] <= VA["va2_tol"])
                cand = {g: sum(int(groups_of(rng_name, s)[f"b_{g}"].sum()) for s in high) for g in ("in", "hi", "out")}
                cand["position_out"] = sum(int(groups_of(rng_name, s)["pos_out"].sum()) for s in high)
                if all("b_out_clipped" in groups_of(rng_name, s) for s in high):
                    cand["out_clipped"] = sum(int(groups_of(rng_name, s)["b_out_clipped"].sum()) for s in high)
                    cand["out_unclipped"] = sum(int(groups_of(rng_name, s)["b_out_unclipped"].sum()) for s in high)
                vals = {"VA1": va1[(rng_name, size)]["pass"], "VA2": va2["pass"]}
                cls_b = classify(blue["rho"], info["epoch"], blue["used_pairs"]["out"], vals)
                cls_c = classify(cloth["rho"], info["epoch"], cloth["used_pairs"]["out"], vals)
                entry = {**info, "size": size, "case": M.case_of(info["arm"] if info["arm"] in M.TRAINED else "mid4", size), "case_name": "motion variable beyond its range", "range_arm": rng_name,
                         "part": os.path.basename(P.path), "gpu": P.gpu, "splits_n1": n1, "splits_high": high, "k_high": [split_k(s) for s in high], "n_pairs_candidates_high": cand, "blue": blue, "cloth": cloth, **frame_measures(Sh, W),
                         "n1": n1m, "class_blue": cls_b, "class_cloth": cls_c, "VA2": va2, "VA3": {"used_M_out_pairs_blue": blue["used_pairs"]["out"], "m_out_pairs_in_box_clipped_included": cand["out"], "min": VA["m_out_min_pairs"], "pass": bool(blue["used_pairs"]["out"] >= VA["m_out_min_pairs"]),
                                 "definition": "pairs of the n3 split in the position box with r_b > 1 whose four blue centres (real k-1 and k, Enc->Dec k-1, one step k) are present, clipped pairs included; the pairs in the box are in m_out_pairs_in_box_clipped_included"},
                         "bootstrap": {"episodes_resampled_high": int(len(meta[high[0]]["names"])), "episodes_resampled_n1": int(len(meta[n1[0]]["names"])), "draws": draws, "boot_seed": M.BOOT_SEED,
                                       "weights": "ms_lib.weights(n, draws, size): row 0 ones, rows 1.. multinomial counts of np.random.default_rng([BOOT_SEED, index of the size in ms_lib.SIZES, draws])"},
                         "verdict_column": info["arm"] != "mid4_b"}
                res["run_checkpoints"].append(entry)
                print(f"  {label} {size}: rho_b {blue['rho']['value']:.3f} [{blue['rho']['lo']:.3f}, {blue['rho']['hi']:.3f}] {cls_b['class']}; M-out pairs used {blue['used_pairs']['out']} (in the box {cand['out']})", flush=True)
    res["checks"]["VA2"] = {f"{e['label']}/{e['size']}": e["VA2"] for e in res["run_checkpoints"]}
    res["checks"]["VA3"] = {f"{e['label']}/{e['size']}": e["VA3"] for e in res["run_checkpoints"]}
    res["checks"]["VA4"] = va4
    # arms and hypotheses (9.3): the four existing arms only; mid4 per size; seed 0 and 3 of test B apart
    rc = [e for e in res["run_checkpoints"] if e["verdict_column"]]
    arms = {}
    for arm in EXISTING_ARMS + ["mid4"]:
        for size in sorted({e["size"] for e in rc if e["arm"] == arm}):
            es = [e for e in rc if e["arm"] == arm and e["size"] == size]
            classes = [e["class_blue"]["class"] for e in es]
            arms[f"{arm}/{size}"] = {"arm": arm, "size": size, "n_run_checkpoints": len(es), "labels": [e["label"] for e in es], "classes": classes,
                                     "arm_class": classes[0] if len(set(classes)) == 1 and classes[0] != "indeterminate" else "indeterminate",
                                     "rho_b_values": [e["blue"]["rho"]["value"] for e in es], "rho_b_mean": (float(np.mean([v for v in rho if np.isfinite(v)])) if any(np.isfinite(v) for v in rho) else None) if (rho := [e["blue"]["rho"]["value"] for e in es]) else None,
                                     "n_defined_rho": int(np.isfinite([e["blue"]["rho"]["value"] for e in es]).sum())}
    res["arms"] = arms
    ex = {a: arms.get(f"{a}/ind") for a in EXISTING_ARMS}
    complete = all(v is not None and v["n_run_checkpoints"] == 6 for v in ex.values())
    cl = {a: (v["arm_class"] if v else None) for a, v in ex.items()}
    means = [v["rho_b_mean"] for v in ex.values() if v and v["rho_b_mean"] is not None]
    spread = float(max(means) - min(means)) if len(means) == 4 else None
    res["hypotheses"] = {
        "complete_existing_arms": complete, "existing_arm_classes": cl,
        "H_follow": {"condition_true": bool(complete and all(c == "follows" for c in cl.values())), "condition_false": bool(complete and all(c in ("saturates", "partial") for c in cl.values()))},
        "H_saturate": {"condition_true": bool(complete and all(c == "saturates" for c in cl.values())), "condition_false": bool(complete and all(c in ("follows", "partial") for c in cl.values()))},
        "all_four_partial": bool(complete and all(c == "partial" for c in cl.values())),
        "H_arm_same": {"arm_mean_rho_b": {a: (v["rho_b_mean"] if v else None) for a, v in ex.items()}, "max_minus_min": spread, "condition_true": bool(spread is not None and spread <= 0.15), "condition_false": bool(spread is not None and spread >= 0.30)},
        "inputs": "the four existing arms only (ind only, ind + a026, ind + a248, ind + a026 + a248), run-checkpoints seed 0, 1, 2 x ep10, ep15; mid4 and test B seeds are not in these conditions"}
    res["seed03_b"] = {"note": "mid4 seeds 0 and 3 of test B: no verdict column; they enter no arm class and no hypothesis condition (design 9.3, 17:16:45 UTC)", "run_checkpoints": [
        {"label": e["label"], "seed": e["seed"], "epoch": e["epoch"], "size": e["size"], "rho_b": e["blue"]["rho"], "class_blue": e["class_blue"], "used_M_out_pairs_blue": e["blue"]["used_pairs"]["out"]} for e in res["run_checkpoints"] if not e["verdict_column"]]}
    if b_json and os.path.exists(b_json):
        bj = json.load(open(b_json))
        res["seed03_b"]["vb1_from_b_json"] = {"path": b_json, "sha256": L.sha256(b_json), "vb1": bj.get("vb1")}
    else:
        res["seed03_b"]["vb1_from_b_json"] = None
    res["seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.join(out_dir, "values"), exist_ok=True)
    L.jdump(res, os.path.join(out_dir, "values", "a.json"))
    with open(os.path.join(out_dir, "tables_a.md"), "w") as f:
        f.write(tables(res))
    return res


# ------------------------------------------------------------------ tables ------------------------------------------------------------------------
def f3(v):
    return "–" if v is None or not np.isfinite(v) else f"{v:.3f}"


def band_txt(b):
    return f"{f3(b['value'])} [{f3(b['lo'])}, {f3(b['hi'])}]"


def tables(res):
    L_ = ["# Action-OOD test: values (made by analyze_a.py; numbers only, no verdict)", "",
          f"Draws {res['draws']}, intervals are 95 % percentile intervals. Classes: follows rho_b >= {T_FOLLOW:.3f}, saturates rho_b <= {T_SAT:.3f}; an ep15 class needs its interval inside the class range.", ""]
    L_ += ["## Checks", "", "| Check | Where | Value | Pass |", "|---|---|---|---|"]
    for k, v in res["checks"]["VA1"].items():
        L_.append(f"| VA1 Enc→Dec | {k} | s_b(M-out) {f3(v['s_b_M_out_enc_dec'])}, visible {f3(v['visible_fraction'])}, M-out candidates {v['n_M_out_candidates']} | {v['pass']} |")
    for k, v in res["checks"]["VA4"].items():
        L_.append(f"| VA4 same seeds | {k} | splits {', '.join(v['splits'])} (episodes {v['n_episodes']}); episodes 0-{v['shared_episodes'] - 1}: seed equal {v['seed_equal']}, x0 equal {v['x0_equal']}; seeds overlapping cloth_sim {v['seeds_overlapping_cloth_sim']} of {v['n_seeds_checked']} | {v['pass']} |")
    L_ += ["", "## Run-checkpoints (blue ball; high splits pooled)", "",
           "| Label | Size | Case | Epoch | rho_b [95 %] | Class | M-out pairs used (in the box) | s_b(M-in) | s_b(M-out) | gain_b(M-hi) | gain_b(M-out) | gamma_b [95 %] | rho_c [95 %] | Class (cloth) | VA2 diff | VA3 |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for e in res["run_checkpoints"]:
        b, c = e["blue"], e["cloth"]
        L_.append(f"| {e['label']} | {e['size']} | {e['case']} | {e['epoch']} | {band_txt(b['rho'])} | {e['class_blue']['class']} | {b['used_pairs']['out']} ({e['VA3']['m_out_pairs_in_box_clipped_included']}) | {f3(b['s_in']['value'])} | {f3(b['s_out']['value'])} | "
                  f"{f3(b['gain_hi']['value'])} | {f3(b['gain_out']['value'])} | {band_txt(b['gamma'])} | {band_txt(c['rho'])} | {e['class_cloth']['class']} | {f3(e['VA2']['abs_diff'])} | {e['VA3']['pass']} |")
    L_ += ["", "## E1 and P_1 by group (groups by r; the frame-level quantities)", "", "| Label | Size | E1 M-in | E1 M-hi | E1 M-out | P_1 M-in | P_1 M-hi | P_1 M-out |", "|---|---|---|---|---|---|---|---|"]
    for e in res["run_checkpoints"]:
        L_.append(f"| {e['label']} | {e['size']} | " + " | ".join(band_txt(e["E1"]["r"][g]) for g in ("in", "hi", "out")) + " | " + " | ".join(band_txt(e["P_1"]["r"][g]) for g in ("in", "hi", "out")) + " |")
    L_ += ["", "## rho_b by r_b bin (blue; no class)", "", "| Label | Size | 1–1.5 | 1.5–2 | above 2 |", "|---|---|---|---|---|"]
    for e in res["run_checkpoints"]:
        L_.append(f"| {e['label']} | {e['size']} | " + " | ".join(band_txt(e["blue"]["rho_by_bin"][n]) for n, _, _ in BINS) + " |")
    L_ += ["", "## M-out pairs split by the commanded steps (no verdict; clipped = a step of the pair was changed by the workspace limits or the sphere rule)", "",
           "| Label | Size | Blue: used pairs clipped / unclipped | rho_b clipped [95 %] | rho_b unclipped [95 %] | gamma_b clipped | gamma_b unclipped | Cloth: used pairs clipped / unclipped | rho_c clipped | rho_c unclipped |", "|---|---|---|---|---|---|---|---|---|---|"]
    for e in res["run_checkpoints"]:
        cb, cc = e["blue"].get("clipped_split"), e["cloth"].get("clipped_split")
        if cb and cc:
            L_.append(f"| {e['label']} | {e['size']} | {cb['clipped']['used_pairs']} / {cb['unclipped']['used_pairs']} | {band_txt(cb['clipped']['rho'])} | {band_txt(cb['unclipped']['rho'])} | {f3(cb['clipped']['gamma']['value'])} | "
                      f"{f3(cb['unclipped']['gamma']['value'])} | {cc['clipped']['used_pairs']} / {cc['unclipped']['used_pairs']} | {f3(cc['clipped']['rho']['value'])} | {f3(cc['unclipped']['rho']['value'])} |")
    L_ += ["", "## Real, Enc→Dec and copy rows", "", "| Range | Size | Row | s_b(M-in) | s_b(M-out) | rho_b | gain_b(M-hi) | gain_b(M-out) | gamma_b | rho_c | gamma_c | E1 (r, M-out) | P_1 (r, M-out) |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, r in res["rows"].items():
        for row, v in r["rows"].items():
            L_.append(f"| {r['range_arm']} | {r['size']} | {row} | {f3(v['blue']['s_in']['value'])} | {f3(v['blue']['s_out']['value'])} | {f3(v['blue']['rho']['value'])} | {f3(v['blue']['gain_hi']['value'])} | "
                      f"{f3(v['blue']['gain_out']['value'])} | {f3(v['blue']['gamma']['value'])} | {f3(v['cloth']['rho']['value'])} | {f3(v['cloth']['gamma']['value'])} | {f3(v['E1']['r']['out']['value'])} | {f3(v['P_1']['r']['out']['value'])} |")
    L_ += ["", "## Arms (9.3)", "", "| Arm | Size | Run-checkpoints | Classes | Arm class | rho_b mean |", "|---|---|---|---|---|---|"]
    for k, a in res["arms"].items():
        L_.append(f"| {a['arm']} | {a['size']} | {a['n_run_checkpoints']} | {', '.join(a['classes'])} | {a['arm_class']} | {f3(a['rho_b_mean'])} |")
    h = res["hypotheses"]
    L_ += ["", "## Hypothesis conditions (arithmetic of 9.3; four existing arms)", "", "| Item | Value |", "|---|---|",
           f"| complete existing arms (six run-checkpoints each) | {h['complete_existing_arms']} |", f"| existing arm classes | {h['existing_arm_classes']} |",
           f"| H-follow: condition true / condition false | {h['H_follow']['condition_true']} / {h['H_follow']['condition_false']} |", f"| H-saturate: condition true / condition false | {h['H_saturate']['condition_true']} / {h['H_saturate']['condition_false']} |",
           f"| all four partial | {h['all_four_partial']} |", f"| H-arm-same: arm mean rho_b | {', '.join(f'{a} {f3(v)}' for a, v in h['H_arm_same']['arm_mean_rho_b'].items())} |",
           f"| H-arm-same: max − min | {f3(h['H_arm_same']['max_minus_min'])} (true ≤ 0.15: {h['H_arm_same']['condition_true']}, false ≥ 0.30: {h['H_arm_same']['condition_false']}) |", ""]
    if res["seed03_b"]["run_checkpoints"]:
        L_ += ["## mid4 seeds 0 and 3 of test B (no verdict column)", "", "| Label | Size | Epoch | rho_b [95 %] | Class | M-out used |", "|---|---|---|---|---|---|"]
        for e in res["seed03_b"]["run_checkpoints"]:
            L_.append(f"| {e['label']} | {e['size']} | {e['epoch']} | {band_txt(e['rho_b'])} | {e['class_blue']['class']} | {e['used_M_out_pairs_blue']} |")
        L_.append("")
    return "\n".join(L_) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--parts", nargs="*", default=None)
    ap.add_argument("--out_dir", default=f"{L.ROOT}/results/lab/cloth_action_ood")
    ap.add_argument("--a0", default=f"{L.ROOT}/results/lab/cloth_action_ood/a0.json")
    ap.add_argument("--data_root", default=L.NEW_DATA)
    ap.add_argument("--b_json", default=f"{L.ROOT}/results/lab/cloth_mid4_seeds03/values/b.json")
    ap.add_argument("--draws", type=int, default=DRAWS)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        import ao_synth
        return ao_synth.selftest()
    paths = a.parts if a.parts else sorted(glob.glob(DEFAULT_PARTS))
    assert paths, f"no parts: {DEFAULT_PARTS}"
    res = analyze(paths, a.a0, a.data_root, a.out_dir, a.b_json, a.draws)
    print(f"written {a.out_dir}/values/a.json and tables_a.md ({res['seconds']} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
