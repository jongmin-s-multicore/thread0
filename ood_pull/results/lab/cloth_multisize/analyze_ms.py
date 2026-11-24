"""Values of the cloth multisize experiment (request C3 of results/lab/design/20261112_cloth_multisize/design.md, Appendix A; C5 added the same day). Coder, 2026-11-12.
CPU, numpy only. The script computes numbers and arithmetic conditions. It writes no verdict sentence: the verdicts are the Designer's (result.md).

usage (from the work root $DINO_WORK)
  le-wm/.venv/bin/python -I results/lab/cloth_multisize/analyze_ms.py <stage> <part.npz> [<part.npz> ...] [--out_dir results/lab/cloth_multisize]
        [--old_json results/cloth_sim_exp/results_seeds.json] [--design results/lab/design/20261112_cloth_multisize/design.md] [--train_logs <dir> ...]
  -> <out_dir>/values/<stage>.json (no time stamp: the same input gives the same bytes), <out_dir>/values/<stage>_run.json (time of the run, sha256 of the values),
     <out_dir>/tables_<stage>.md, <out_dir>/tables_<stage>_cells.json
  The parts are npz files of repro/eval/cloth_size_eval2.py (labels <run>_e<epoch>) or the old eval_all_seeds.npz (old keys only, labels = runs, epoch 15).
  Exit code: 0 all code checks ok, 1 a code check failed (the files are written anyway), 2 the input is unusable.

What the json holds (keys of the top level)
  inputs, config, labels, cases      parts with sha256 and GPU name, draws and seeds, run table, case (T, I, B, O) of every arm and size
  reference                          numbers of ms_design.py recomputed from --old_json (A.4, 3.3, 3.4, 8, 9.1, 9.2, 9.4)
  rows                               rows[size][row], row = real, recon, copy (reference rows) or a label: P_roll, P_1, E1, beta, gamma, M_MSE, u (vs the
                                     ind-only mean and, for the sizes of mid4 beyond its range, vs Q_law), cloth and blue g1, G, G(k), e, missing pairs, the
                                     gain by size of the real displacement (A.6), curves; every measure with value, lo, hi (2.5 and 97.5 percentiles), n = episodes
  arms                               per arm, size and epoch: run values, mean, spread (max - min), checkpoint difference ep15 - ep10
  motion_reference                   A.5: L, N, m of the reference arm for g1 and G of cloth and blue (six run-checkpoints)
  conditions                         arithmetic of 9.2, 9.3 and 9.4 (booleans and thresholds), no verdict. motion_9_3 has, since C5, cond_predicted_without_v3 and
                                     cond_not_predicted_without_v3: the same arithmetic without the V3 blocker (m > 0.25 and V1 at the size still block), the second column
                                     of the verdict table of design A.8; it is no verdict. Both columns are blocked by m > 0.25, by V1 failed at the size and, since the Designer's supplement
                                     of A.3 (2026-11-12 11:03:17 UTC), by more than 5 % missing pairs (blockers.missing_pairs_gt_5_percent): the one-step pairs for g1 or the
                                     rollout pairs for G of any run-checkpoint of the judged arm or of the reference arm at the size; missing_share lists the two largest shares
  checks                             V1-V6, PC3-a (old values, 1e-9), PC3-b (Real and copy rows), PC3-c (beta, gamma), PC7 (existing ep15 against results_seeds.json),
                                     PC9 (stop mark), PC10 (the Designer's numbers), each with value, tolerance and pass
  a8                                 C5, design A.8: values reported without a verdict at the sizes 0.26, 0.40, 1.00, 2.00, 2.48. rows[size][row] (row: real, recon, copy or a
                                     label) has dist (g1 and G of the cloth: value, L, m, d = value - L, side within/above/below, none where m > 0.25) and blue (the same
                                     for g1_b, G_b and whether V6 passed at the size); ranges[size][arm] has the six values (four for mid4), min, max and the counts of
                                     within, above, below of every value. The gain of the largest and of the smallest displacement fifth (value, 95 % interval, group
                                     edges) is rows[size][row][cloth][gain_fifths]; beta, gamma and gamma - beta^2 are in rows[size][row]
  training_logs                      validation loss by size at epochs 0, 5, 10, 15 per run (A.6), when --train_logs is given
  Checks: since C5 the range 0.98-1.02 of the copy error of the cloth (V2) is information (required false); the check lists the value, whether it is inside 0.98-1.02 and
  whether it is outside 0.90-1.10 for every size (design 9.1: outside 0.90-1.10 is reported to Lab).
"""
import argparse
import glob
import json
import os
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ms_design as DS  # noqa: E402
import ms_lib as L  # noqa: E402

ROOT = L.ROOT
N_EPISODES = 100  # test episodes per size
MEASURES_SIZE = ("P_roll", "P_1", "E1", "beta", "gamma", "M_MSE")
GPU_TYPE_OLD = {s: ("RTX 3090" if s in ("a026", "a040", "a060", "a080", "ind") else "RTX 3090 Ti") for s in L.SIZES}  # GPU of the old evaluation (post.sh, post_seeds.sh)


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def gpu_type(name):
    if not name:
        return None
    return "RTX 3090 Ti" if "3090 Ti" in name else "RTX 3090" if "3090" in name else name


def draws_band(v):
    b = L.band(v)
    return {"value": b["value"], "lo": b["lo"], "hi": b["hi"], "nan_draws": b["nan_draws"]}


def step_band(Gk):
    """G(k): value, lo, hi per step"""
    d = Gk[1:]
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a step with no finite draw gives NaN
        lo, hi = np.nanpercentile(d, 2.5, axis=0), np.nanpercentile(d, 97.5, axis=0)
    return {"value": Gk[0], "lo": lo, "hi": hi}


def ln_ratio(P, Q):
    with np.errstate(all="ignore"):
        return np.log(P) / np.log(Q)


# ---------------------------------------------------------------- one row ------------------------------------------------------------------
def motion_block(one, roll):
    return {"g1": draws_band(one["g1"]), "g1_intercept_px": one["intercept_px"], "one_step_pairs": {k: one[k] for k in ("pairs", "candidates", "missing")},
            "G": draws_band(roll["G"]), "G_k": step_band(roll["G_k"]), "e": draws_band(roll["e"]),
            "rollout_pairs": {k: roll[k] for k in ("pairs", "candidates", "missing")}, "centre_error_px_per_step": roll["centre_error_px_per_step"]}


def gain_pairs(real, recon, pred, row="model"):
    """the one-step pairs of A.6 with |X| > 0 and their group: X, Y, |X|, group (0 smallest fifth .. 4 largest), episode, edges. The edges are quintiles of |X| over the pairs of
    the size that have both real centres, so every row of a size has the same groups (A.8 value 2)"""
    ks = np.arange(2, 13)
    X = real[:, ks] - real[:, ks - 1]
    base = np.isfinite(X).all(-1)
    nx = np.linalg.norm(X, axis=-1)
    edges = np.quantile(nx[base & (nx > 0)], [0.2, 0.4, 0.6, 0.8]) if (base & (nx > 0)).sum() >= 5 else np.array([])
    if row == "model":
        Y, m = pred[:, ks] - recon[:, ks - 1], L.present(real[:, ks], real[:, ks - 1], pred[:, ks], recon[:, ks - 1])
    elif row == "real":
        Y, m = X, L.present(real[:, ks], real[:, ks - 1])
    elif row == "recon":
        Y, m = recon[:, ks] - recon[:, ks - 1], L.present(real[:, ks], real[:, ks - 1], recon[:, ks], recon[:, ks - 1])
    else:
        Y, m = np.zeros_like(X), L.present(real[:, ks], real[:, ks - 1], recon[:, ks - 1])
    m = m & (nx > 0)
    grp = np.searchsorted(edges, nx[m]) if len(edges) else np.zeros(m.sum(), int)
    ep = np.broadcast_to(np.arange(len(real))[:, None], m.shape)[m]
    return X[m], Y[m], nx[m], grp, ep, edges


def gain_by_displacement(real, recon, pred, row="model"):
    """A.6: one-step pairs split into five groups by |X| (quintiles of |X| over the pairs of the size that have both real centres); gain = sum(Y . X / |X|) / sum |X|"""
    Xm, Ym, nm, grp, _, _ = gain_pairs(real, recon, pred, row)
    out = []
    for g in range(5):
        s = grp == g
        out.append({"n_pairs": int(s.sum()), "mean_abs_X_px": float(nm[s].mean()) if s.any() else None,
                    "gain": float(((Ym[s] * Xm[s]).sum(-1) / nm[s]).sum() / nm[s].sum()) if s.any() else None})
    return out


def gain_fifths(real, recon, pred, W, row="model"):
    """A.8 value 2: the gain of the largest and of the smallest displacement fifth, with the 95 % interval of an episode bootstrap (the weights W of the size: 2,000 draws) and the
    group edges kept fixed. value is the gain of gain_by_displacement (the same formula over the pairs); the draws are the same sums per episode, weighted"""
    Xm, Ym, nm, grp, ep, edges = gain_pairs(real, recon, pred, row)
    n = W.shape[1]
    out = {"edges_px": edges, "draws": len(W) - 1}
    for name, g in (("smallest", 0), ("largest", 4)):
        s = grp == g
        num = np.bincount(ep[s], ((Ym[s] * Xm[s]).sum(-1) / nm[s]), n)
        den = np.bincount(ep[s], nm[s], n)
        with np.errstate(all="ignore"):
            draws = (W @ num) / (W @ den)
        draws[0] = float(((Ym[s] * Xm[s]).sum(-1) / nm[s]).sum() / nm[s].sum()) if s.any() else np.nan
        out[name] = {**draws_band(draws), "n_pairs": int(s.sum()), "mean_abs_X_px": float(nm[s].mean()) if s.any() else None}
    return out


def build_rows(data, old_ref, W):
    """rows[size][row] for the reference rows and every label"""
    rows = {}
    for size in data.sizes:
        W2, W10 = W[size]
        rp = data.reference_part(size)
        r = rows[size] = {}
        base = L.size_error_rows_reference(rp, size, W2, W10)
        ref = {name: {k: draws_band(v) for k, v in d.items()} for name, d in base.items()}
        for name in ("real", "copy"):
            ref[name]["gamma_minus_beta_sq"] = draws_band(base[name]["gamma"] - base[name]["beta"] ** 2)  # A.8 value 4
        if rp.has(size, "cx/real"):
            for obj in ("cloth", "blue"):
                for row, (one, roll) in L.motion_reference_rows(rp, size, obj, W2).items():
                    ref[row][obj] = motion_block(one, roll)
                real, recon = L.centres(rp, size, "real", obj), L.centres(rp, size, "recon", obj)
                for row in ("real", "recon", "copy"):
                    ref[row].setdefault(obj, {})["gain_by_displacement"] = gain_by_displacement(real, recon, None, row)
                    ref[row][obj]["gain_fifths"] = gain_fifths(real, recon, None, W2, row)
            vis = rp.arr(size, "bpx/real") >= 6
            ref["recon"]["blue_visible"] = {"real_visible_frames": int(vis.sum()), "also_visible_in_recon": int((vis & (rp.arr(size, "bpx/recon") >= 6)).sum()),
                                            "fraction": float((vis & (rp.arr(size, "bpx/recon") >= 6)).sum() / max(vis.sum(), 1))}
        px_r, px_c = rp.arr(size, "px/real"), rp.arr(size, "px/recon")
        ref["real"]["curves"] = {"P_k": np.ones(13)}
        ref["recon"]["curves"] = {"P_k": np.nanmean(px_c, 0) / np.nanmean(px_r, 0)}
        r.update(ref)
        for lab, v in data.label.items():
            P = v["part"]
            if size not in P.sizes:
                continue
            se = L.size_error_rows(P, size, lab, W2, W10)
            blk = {k: draws_band(x) for k, x in se.items()}
            blk.update({"run": v["run"], "arm": v["arm"], "seed": v["seed"], "epoch": v["epoch"], "case": L.case_of(v["arm"], size), "part": os.path.basename(P.path), "gpu": P.gpu,
                        "n_episodes": int(len(P.arr(size, "px/real")))})
            if old_ref is not None and size != "ind":
                blk["u_ref_roll"] = draws_band(ln_ratio(se["P_roll"], old_ref["P_bar"][size]))
                blk["u_ref_one"] = draws_band(ln_ratio(se["P_1"], old_ref["P_bar_1"][size]))
                if v["arm"] == "mid4" and size in old_ref["size_table_9_2"]:
                    t = old_ref["size_table_9_2"][size]
                    blk["u_law_roll"] = draws_band(ln_ratio(se["P_roll"], t["Q_law_roll"]))
                    blk["u_law_one"] = draws_band(ln_ratio(se["P_1"], t["Q_law_one"]))
            if "beta" in se:
                blk["pooled_E1"] = draws_band(1 - 2 * se["beta"] + se["gamma"])  # = sum z1 / sum z1/copy
                blk["gamma_minus_beta_sq"] = draws_band(se["gamma"] - se["beta"] ** 2)  # A.8 value 4
            blk["curves"] = {"P_k": np.nanmean(P.arr(size, f"px/{lab}"), 0) / np.nanmean(P.arr(size, "px/real"), 0)}
            if P.has(size, f"cx1/{lab}"):
                for obj in ("cloth", "blue"):
                    one, roll = L.motion_rows(P, size, lab, obj, W2)
                    blk[obj] = motion_block(one, roll)
                    pred_one = L.centres(P, size, lab, obj, one=True)
                    blk[obj]["gain_by_displacement"] = gain_by_displacement(L.centres(P, size, "real", obj), L.centres(P, size, "recon", obj), pred_one)
                    blk[obj]["gain_fifths"] = gain_fifths(L.centres(P, size, "real", obj), L.centres(P, size, "recon", obj), pred_one, W2)
                vis = P.arr(size, "bpx/real") >= 6
                blk["blue_visible"] = {"real_visible_frames": int(vis.sum()), "also_visible_in_rollout": int((vis & (P.arr(size, f"bpx/{lab}") >= 6)).sum())}
            r[lab] = blk
    return rows


# ---------------------------------------------------------------- arms, motion reference ---------------------------------------------------------
def val(b):
    return None if b is None else b["value"]


def scalar_paths(blk):
    """the point values of a label block that the arm summaries use: name -> value"""
    out = {k: val(blk.get(k)) for k in MEASURES_SIZE + ("u_ref_roll", "u_ref_one", "u_law_roll", "u_law_one") if k in blk}
    for obj, tag in (("cloth", ""), ("blue", "_b")):
        if obj in blk:
            out[f"g1{tag}"], out[f"G{tag}"], out[f"e{tag}"] = val(blk[obj]["g1"]), val(blk[obj]["G"]), val(blk[obj]["e"])
    return out


def build_arms(data, rows):
    arms = {}
    for arm in L.ARMS:
        for size in data.sizes:
            labs = [l for l, v in data.label.items() if v["arm"] == arm and l in rows[size]]
            if not labs:
                continue
            A = arms.setdefault(arm, {}).setdefault(size, {})
            for ep in sorted({data.label[l]["epoch"] for l in labs}):
                ls = [l for l in labs if data.label[l]["epoch"] == ep]
                vals = {data.label[l]["run"]: scalar_paths(rows[size][l]) for l in ls}
                names = sorted({k for v in vals.values() for k in v})
                col = lambda k: np.array([v.get(k) if v.get(k) is not None else np.nan for v in vals.values()], float)
                A[f"e{ep}"] = {"runs": vals, "mean": {k: float(np.nanmean(col(k))) if np.isfinite(col(k)).any() else None for k in names},
                               "spread": {k: float(np.nanmax(col(k)) - np.nanmin(col(k))) if np.isfinite(col(k)).any() else None for k in names}}
            if "e10" in A and "e15" in A:
                runs = sorted(set(A["e10"]["runs"]) & set(A["e15"]["runs"]))
                names = sorted(A["e15"]["mean"])
                nz = lambda x: np.nan if x is None else x
                diff = {k: [nz(A["e15"]["runs"][r].get(k)) - nz(A["e10"]["runs"][r].get(k)) for r in runs] for k in names}
                A["e15_minus_e10"] = {"runs": runs, "difference": diff, "mean": {k: float(np.nanmean(v)) if np.isfinite(v).any() else None for k, v in diff.items()},
                                      "max_abs": {k: float(np.nanmax(np.abs(v))) if np.isfinite(v).any() else None for k, v in diff.items()}}
    return arms


def build_motion_reference(data, rows):
    """A.5: the reference arm's run-checkpoints (up to six) at every size"""
    out = {}
    for size in data.sizes:
        labs = [l for l, v in data.label.items() if v["arm"] == "ref" and l in rows[size] and "cloth" in rows[size][l]]
        if not labs:
            continue
        out[size] = {}
        for X, obj, key in (("g1", "cloth", "g1"), ("G", "cloth", "G"), ("g1_b", "blue", "g1"), ("G_b", "blue", "G")):
            v = np.array([rows[size][l][obj][key]["value"] for l in labs], float)
            N = float(np.nanmax(v) - np.nanmin(v))
            out[size][X] = {"labels": labs, "values": v, "L": float(np.nanmean(v)), "N": N, "m": max(0.10, 2 * N), "n_values": int(np.isfinite(v).sum())}
    return out


# ---------------------------------------------------------------- checks ---------------------------------------------------------------------
def chk(name, ok, detail, required=False, values=None, extra=None):
    return {"name": name, "pass": None if ok is None else bool(ok), "required": required, "detail": detail, "values": values, **(extra or {})}


def build_checks(data, rows, mref, ref, train, design_text, old_json, stage):
    C = []
    sizes = data.sizes
    have_c = {s: "cloth" in rows[s].get("recon", {}) for s in sizes}
    # V1
    v1 = {}
    for s in sizes:
        if not have_c[s]:
            continue
        r = rows[s]["recon"]["cloth"]
        v1[s] = {"g1": r["g1"]["value"], "G": r["G"]["value"], "e": r["e"]["value"], "missing_fraction_one_step": r["one_step_pairs"]["missing"] / r["one_step_pairs"]["candidates"],
                 "missing_fraction_rollout": r["rollout_pairs"]["missing"] / r["rollout_pairs"]["candidates"]}
        v1[s]["pass"] = bool(0.95 <= v1[s]["g1"] <= 1.05 and 0.95 <= v1[s]["G"] <= 1.05 and v1[s]["e"] <= 0.10 and max(v1[s]["missing_fraction_one_step"], v1[s]["missing_fraction_rollout"]) <= 0.05)
    C.append(chk("V1 Enc->Dec centre of the cloth: g1 and G in 0.95-1.05, e <= 0.10, missing pairs <= 5 % (one size at a time)", all(v["pass"] for v in v1.values()) if v1 else None,
                 f"{sum(v['pass'] for v in v1.values())} of {len(v1)} sizes", values=v1))
    # V2 (PC3-b): Real and copy rows. The identities are code checks (always required); the range of the copy error of the cloth is a property of the data and is required
    # only when every size has all 100 episodes (a run with --max_eps is a check of the chain, and a few episodes can miss the range)
    v2 = {}
    for s in sizes:
        r = rows[s]
        d = {"real_P_roll": r["real"]["P_roll"]["value"], "real_P_1": r["real"]["P_1"]["value"], "real_E1": r["real"]["E1"]["value"], "copy_E1": r["copy"]["E1"]["value"]}
        ok = abs(d["real_P_roll"] - 1) <= 1e-12 and abs(d["real_P_1"] - 1) <= 1e-12 and abs(d["real_E1"]) <= 1e-12 and abs(d["copy_E1"] - 1) <= 1e-12
        if have_c[s]:
            for obj in ("cloth", "blue"):
                rc, rr = r["copy"][obj], r["real"][obj]
                d[f"copy_g1_{obj}"], d[f"copy_G_{obj}"] = rc["g1"]["value"], rc["G"]["value"]
                d[f"real_g1_{obj}"], d[f"real_G_{obj}"], d[f"real_e_{obj}"] = rr["g1"]["value"], rr["G"]["value"], rr["e"]["value"]
                ok = ok and abs(d[f"copy_g1_{obj}"]) <= 1e-12 and abs(d[f"copy_G_{obj}"]) <= 1e-12 and abs(d[f"real_g1_{obj}"] - 1) <= 1e-12 and abs(d[f"real_G_{obj}"] - 1) <= 1e-12 and abs(d[f"real_e_{obj}"]) <= 1e-12
            d["copy_e_cloth"] = r["copy"]["cloth"]["e"]["value"]
            d["copy_e_cloth_in_range"] = bool(0.98 <= d["copy_e_cloth"] <= 1.02)
        d["pass"] = bool(ok)
        v2[s] = d
    C.append(chk("V2 / PC3-b copy and Real rows: copy g1, G = 0, copy E1 = 1; Real P_roll, P_1 = 1, E1 = 0, g1, G = 1, e = 0 (1e-12)", all(v["pass"] for v in v2.values()),
                 f"{sum(v['pass'] for v in v2.values())} of {len(v2)} sizes", required=True, values=v2))
    full = all(len(data.reference_part(s).arr(s, "px/real")) == N_EPISODES for s in sizes)
    rng_ok = [v["copy_e_cloth_in_range"] for v in v2.values() if "copy_e_cloth_in_range" in v]
    # C5 (design 9.1 of 7df6280): the range of the copy error is a property of the data, not a pass condition. The value is listed with whether it is inside 0.98-1.02 and whether it is
    # outside 0.90-1.10 (the alert of 9.1: the Engineer reports it to Lab)
    flags = {s: {"value": v["copy_e_cloth"], "in_0_98_1_02": bool(0.98 <= v["copy_e_cloth"] <= 1.02), "outside_0_90_1_10": bool(not 0.90 <= v["copy_e_cloth"] <= 1.10)}
             for s, v in v2.items() if "copy_e_cloth" in v}
    C.append(chk("V2 copy row: cloth e in 0.98-1.02 (required when every size has 100 episodes)", all(rng_ok) if rng_ok else None, f"{sum(rng_ok)} of {len(rng_ok)} sizes, all sizes full: {full}", required=False,
                 values={s: v.get("copy_e_cloth") for s, v in v2.items()},
                 extra={"note": "information since C5 (design 9.1 of 7df6280); before C5 it was required when every size had 100 episodes", "copy_e_cloth_flags": flags,
                        "sizes_outside_0_90_1_10": [s for s, f in flags.items() if f["outside_0_90_1_10"]], "any_outside_0_90_1_10": bool(any(f["outside_0_90_1_10"] for f in flags.values()))}))
    # V3: reference arm at its trained sizes, g1 and G >= 0.70 in every run-checkpoint
    cells = {}
    for s in ("a026", "ind", "a248"):
        for l in [l for l, v in data.label.items() if v["arm"] == "ref" and s in rows and l in rows[s] and "cloth" in rows[s][l]]:
            cells[f"{s}/{l}"] = {"g1": rows[s][l]["cloth"]["g1"]["value"], "G": rows[s][l]["cloth"]["G"]["value"]}
            cells[f"{s}/{l}"]["pass"] = bool(cells[f"{s}/{l}"]["g1"] >= 0.70 and cells[f"{s}/{l}"]["G"] >= 0.70)
    C.append(chk("V3 reference arm shows motion: cloth g1 and G >= 0.70 at a026, ind, a248 in every run-checkpoint (36 cells with six run-checkpoints)", all(c["pass"] for c in cells.values()) if cells else None,
                 f"{sum(c['pass'] for c in cells.values())} of {len(cells)} run-checkpoints", values=cells))
    # V4: mid4 at its trained sizes (ep15)
    v4 = {}
    for l in data.labels_of(arm="mid4", epoch=15):
        for s in ("a060", "a080", "a125", "a160"):
            if s in rows and l in rows[s]:
                e1, p1 = rows[s][l]["E1"]["value"], rows[s][l]["P_1"]["value"]
                thr = ref["v4_thresholds"][s] if ref else None
                v4[f"{s}/{l}"] = {"E1": e1, "E1_threshold": thr, "P_1": p1, "pass": bool(thr is not None and e1 <= thr and 0.95 <= p1 <= 1.05)}
    C.append(chk("V4 trained sizes of mid4 at ep15: E1 <= reference + 0.03 and P_1 in 0.95-1.05", all(c["pass"] for c in v4.values()) if v4 else None, f"{sum(c['pass'] for c in v4.values())} of {len(v4)}", values=v4))
    # V5: epoch-0 validation loss of mid4
    expect = {"mid4_s1": 2.964104, "mid4_s2": 2.958259}
    v5 = {}
    for run, e0 in expect.items():
        rec = (train or {}).get(run, {}).get("0")
        if rec:
            v5[run] = {"val_z_visual_loss": rec["val_z_visual_loss"], "expected": e0, "relative_difference": abs(rec["val_z_visual_loss"] - e0) / e0, "note": rec.get("note")}
            # the note of the log names the GPU of the run (e.g. "random initialization, seed 1 on cuda:0"); the reader decides which tolerance applies
            v5[run]["pass_1e-5"], v5[run]["pass_1e-4"] = bool(v5[run]["relative_difference"] <= 1e-5), bool(v5[run]["relative_difference"] <= 1e-4)
    C.append(chk("V5 same initial weights: epoch-0 validation loss of mid4 against 2.964104 (seed 1) and 2.958259 (seed 2), 1e-5 on the same GPU type, 1e-4 on another", all(c["pass_1e-4"] for c in v5.values()) if v5 else None,
                 "tolerance by GPU type is for the reader: both are listed", values=v5))
    # V6: blue ball
    v6 = {}
    for s in sizes:
        if have_c[s] and "blue_visible" in rows[s]["recon"]:
            bv = rows[s]["recon"]["blue_visible"]
            b = rows[s]["recon"]["blue"]
            v6[s] = {"fraction_visible": bv["fraction"], "g1_b": b["g1"]["value"], "G_b": b["G"]["value"]}
            v6[s]["pass"] = bool(bv["fraction"] >= 0.95 and 0.90 <= v6[s]["g1_b"] <= 1.10 and 0.90 <= v6[s]["G_b"] <= 1.10)
    C.append(chk("V6 blue ball: Enc->Dec shows it in >= 95 % of the real-visible frames, g1_b and G_b in 0.90-1.10 (one size at a time)", all(v["pass"] for v in v6.values()) if v6 else None,
                 f"{sum(v['pass'] for v in v6.values())} of {len(v6)} sizes", values=v6))
    # PC3-c: beta, gamma identity
    c3 = {}
    for s in sizes:
        for l, v in data.label.items():
            if l in rows[s] and "beta" in rows[s][l]:
                P = v["part"]
                lhs = 1 - 2 * rows[s][l]["beta"]["value"] + rows[s][l]["gamma"]["value"]
                rhs = np.nansum(P.arr(s, f"z1/{l}")[:, 1:13]) / np.nansum(P.arr(s, "z1/copy")[:, 1:13])
                c3[f"{s}/{l}"] = {"one_minus_two_beta_plus_gamma": lhs, "sum_z1_over_sum_copy": rhs, "abs_diff": abs(lhs - rhs), "pass": bool(abs(lhs - rhs) <= 1e-4)}
    C.append(chk("PC3-c beta and gamma: abs((1 - 2 beta + gamma) - sum z1 / sum z1/copy) <= 1e-4", all(c["pass"] for c in c3.values()) if c3 else None,
                 f"{sum(c['pass'] for c in c3.values())} of {len(c3)}", required=True, values=c3))
    # PC9: stop mark
    stop = {}
    for X in ("g1", "G"):
        ms = {s: mref[s][X]["m"] for s in ("a026", "a248") if s in mref}
        stop[X] = {"m": ms, "stop_mark": bool(len(ms) == 2 and all(m > 0.25 for m in ms.values()))}
    C.append(chk("PC9 stop mark after Stage 0d: m > 0.25 at both 0.26 and 2.48 (for g1 and for G separately)", None, "values only; the decision is Lab's", values=stop))
    # PC3-a and PC7: values against results_seeds.json
    if old_json is not None:
        cmp = {}
        for s in sizes:
            for l, v in data.label.items():
                if v["epoch"] != 15 or l not in rows[s] or rows[s][l]["n_episodes"] != N_EPISODES:  # the old values are over all 100 test episodes
                    continue
                oc = [c for c, rs in old_json["configs"].items() if v["run"] in rs]  # the old configuration (ctrl, a026, a248, a026a248) of the run
                if not oc:
                    continue
                oc = oc[0]
                k = old_json["configs"][oc].index(v["run"])
                for new_k, old_k in (("P_roll", "size_ratio"), ("P_1", "size_ratio_1"), ("E1", "z1_rel"), ("M_MSE", "mmse")):
                    o = old_json["per_size"][s]["configs"][oc][old_k]["runs"][k]
                    n_ = rows[s][l][new_k]["value"]
                    gt_p, gt_o = gpu_type(v["part"].gpu), GPU_TYPE_OLD[s]
                    cmp[f"{s}/{l}/{new_k}"] = {"new": n_, "old": o, "abs_diff": abs(n_ - o), "same_gpu_type": (gt_p == gt_o) if gt_p else None, "gpu": v["part"].gpu}
        for c in cmp.values():
            old_file = c["gpu"] is None
            c["tolerance"] = 1e-9 if old_file else (1e-4 if c["same_gpu_type"] else 2e-4)
            c["pass"] = bool(c["abs_diff"] <= c["tolerance"])
        C.append(chk("PC3-a / PC7 ep15 values against results_seeds.json: 1e-9 for the old npz, 1e-4 (same GPU type) or 2e-4 (other GPU type) for a new evaluation (P_roll, P_1, E1, M-MSE)",
                     all(c["pass"] for c in cmp.values()) if cmp else None, f"{sum(c['pass'] for c in cmp.values())} of {len(cmp)}", required=True, values=cmp))
        rc = {}
        for s in sizes:
            rp = data.reference_part(s)
            if len(rp.arr(s, "px/real")) != N_EPISODES:
                continue
            o = old_json["per_size"][s]["recon_size_ratio"]
            n_ = rows[s]["recon"]["P_roll"]["value"]
            tol = 1e-9 if rp.gpu is None else (1e-4 if gpu_type(rp.gpu) == GPU_TYPE_OLD[s] else 2e-4)
            rc[s] = {"new": n_, "old": o, "abs_diff": abs(n_ - o), "tolerance": tol, "pass": bool(abs(n_ - o) <= tol)}
        C.append(chk("PC3-a / PC7 Enc->Dec P_roll against recon_size_ratio of results_seeds.json", all(c["pass"] for c in rc.values()) if rc else None, f"{sum(c['pass'] for c in rc.values())} of {len(rc)}",
                     required=True, values=rc))
    # PC6 completeness (information for the Engineer): the labels of the stage at every size, 100 episodes, no old-key array that is all NaN, a GPU name in every part
    exp = {f"{r}_e{e}" for r, (arm, _) in L.RUNS.items() for e in (10, 15) if arm != "mid4" or stage == "stage2"} if stage in ("stage0", "stage2") else set()
    pc6, ok6 = {}, True
    for s in sizes:
        labs = {l for l, v in data.label.items() if s in v["part"].sizes}
        allnan = [f"{fam}/{l}" for l, v in data.label.items() if s in v["part"].sizes for fam in ("px", "iou", "ahead1", "z1", "zr", "mse", "mmse")
                  if v["part"].has(s, f"{fam}/{l}") and np.isnan(v["part"].arr(s, f"{fam}/{l}")).all()]
        n = len(data.reference_part(s).arr(s, "px/real"))
        pc6[s] = {"labels": len(labs), "missing_expected_labels": sorted(exp - labs), "episodes": n, "all_nan_arrays": allnan}
        ok6 = ok6 and not (exp - labs) and n == N_EPISODES and not allnan
    gpus = {os.path.basename(p.path): p.gpu for p in data.parts}
    ok6 = ok6 and all(g for g in gpus.values())
    C.append(chk("PC6 completeness: expected labels at every size, 100 episodes, no all-NaN old-key array, a GPU name in every part (information)", ok6 if exp else None, f"{len(pc6)} sizes; GPU names {sorted(set(map(str, gpus.values())))}",
                 values={"sizes": pc6, "gpu_names": gpus}))
    # PC10: the Designer's numbers
    if design_text is not None and ref is not None:
        rows10 = DS.compare_designer(design_text, ref)
        C.append(chk("PC10 the numbers of the design recomputed (half unit of the last digit the Designer wrote)", all(r["pass"] for r in rows10),
                     f"{sum(r['pass'] for r in rows10)} of {len(rows10)} cells", values=rows10))
    return C


# ---------------------------------------------------------------- arithmetic conditions ----------------------------------------------------------
def side(values, thr, ge):
    return [(v >= thr) if ge else (v <= thr) for v in values]


MISSING_MAX = 0.05  # A.3: more than 5 % of the cloth pairs without a centre makes the motion of that arm, size and X "cannot be decided" (supplement of 2026-11-12 11:03:17 UTC)


def missing_share(blk, X):
    """share of the pairs without a centre of one label block: the one-step pairs for g1, the rollout pairs for G"""
    p = blk["cloth"]["one_step_pairs" if X == "g1" else "rollout_pairs"]
    return p["missing"] / p["candidates"]


def build_conditions(data, rows, mref, ref, checks):
    cond = {"size_9_2": {}, "e1_9_4": {}, "motion_9_3": {}}
    byname = {c["name"][:2]: c for c in checks}
    v1_ok = {s: v["pass"] for s, v in (byname["V1"]["values"] or {}).items()}
    v3_ok = byname["V3"]["pass"]

    def run_cps(arm, size):
        return [(l, v) for l, v in data.label.items() if v["arm"] == arm and size in v["part"].sizes and l in rows[size]]

    # 9.2 for mid4 sizes beyond the range, P_roll and P_1; 9.4 for E1 at the five sizes of mid4
    if ref:
        for s, t in ref["size_table_9_2"].items():
            cps = run_cps("mid4", s)
            if not cps:
                continue
            for tag, key in (("roll", "P_roll"), ("one", "P_1")):
                ge = t[f"Q_law_{tag}"] < 1  # beyond the large edge the drawn size is smaller: kept means P at or above the threshold
                kept, clamped = t[f"kept_{tag}"], t[f"clamped_{tag}"]
                vals = [rows[s][l][key] for l, _ in cps]
                e15 = [rows[s][l][key] for l, v in cps if v["epoch"] == 15]
                ok_k = all(side([b["value"] for b in vals], kept, ge)) and all(side([b["lo" if ge else "hi"] for b in e15], kept, ge))
                ok_c = all(side([b["value"] for b in vals], clamped, not ge)) and all(side([b["hi" if ge else "lo"] for b in e15], clamped, not ge))
                cond["size_9_2"][f"{s}/{key}"] = {"kept_threshold": kept, "clamped_threshold": clamped, "kept_is_at_or_above": bool(ge), "n_run_checkpoints": len(cps),
                                                  "values": {l: rows[s][l][key]["value"] for l, _ in cps}, "cond_kept": bool(ok_k), "cond_clamped": bool(ok_c)}
        for s, t in ref["e1_table_9_4"].items():
            cps = run_cps("mid4", s)
            if not cps:
                continue
            thr_in, thr_deg = t["in_range_le"], t["degraded_ge"]
            adj = None
            if s == "ind":  # raised by the excess of mid4 over the reference arm at the two neighbours a080 and a125 (9.4 last bullet)
                ex = []
                for n_ in ("a080", "a125"):
                    ms = [rows[n_][l]["E1"]["value"] for l, _ in run_cps("mid4", n_)] if n_ in rows else []
                    if ms:
                        ex.append(float(np.mean(ms)) - ref["L_ref_E1"][n_])
                if ex:
                    adj = float(np.mean(ex))
                    thr_in, thr_deg = thr_in + adj, thr_deg + adj
            vals = [rows[s][l]["E1"] for l, _ in cps]
            e15 = [rows[s][l]["E1"] for l, v in cps if v["epoch"] == 15]
            cond["e1_9_4"][s] = {"in_range_threshold": thr_in, "degraded_threshold": thr_deg, "raised_by": adj, "n_run_checkpoints": len(cps), "values": {l: rows[s][l]["E1"]["value"] for l, _ in cps},
                                 "cond_in_range": bool(all(side([b["value"] for b in vals], thr_in, False)) and all(side([b["hi"] for b in e15], thr_in, False))),
                                 "cond_degraded": bool(all(side([b["value"] for b in vals], thr_deg, True)) and all(side([b["lo"] for b in e15], thr_deg, True)))}
    # 9.3 motion: every arm at every size with centre values
    for arm in L.ARMS:
        for s in data.sizes:
            cps = [(l, v) for l, v in run_cps(arm, s) if "cloth" in rows[s][l]]
            if not cps or s not in mref:
                continue
            ref_cps = [(l, v) for l, v in run_cps("ref", s) if "cloth" in rows[s][l]]  # the run-checkpoints that give L and m
            for X, key in (("g1", "g1"), ("G", "G")):
                m_ = mref[s][X]
                Lx, mx = m_["L"], m_["m"]
                vals = [rows[s][l]["cloth"][key] for l, _ in cps]
                e15 = [rows[s][l]["cloth"][key] for l, v in cps if v["epoch"] == 15]
                miss_arm, miss_ref = max(missing_share(rows[s][l], X) for l, _ in cps), max(missing_share(rows[s][l], X) for l, _ in ref_cps)
                blockers = {"m_gt_0_25": bool(mx > 0.25), "v1_failed_at_size": (not v1_ok.get(s, False)), "v3_failed": (v3_ok is False),
                            "missing_pairs_gt_5_percent": bool(miss_arm > MISSING_MAX or miss_ref > MISSING_MAX)}
                blockers_wo_v3 = {k: blockers[k] for k in ("m_gt_0_25", "v1_failed_at_size", "missing_pairs_gt_5_percent")}  # C5: the second column of the verdict table (A.8), no verdict
                pred = bool(all(b["value"] >= Lx - mx for b in vals) and all(b["lo"] > Lx - 2 * mx for b in e15))
                notp = bool(all(b["value"] <= Lx - 2 * mx for b in vals) and all(b["hi"] < Lx - mx for b in e15))
                cond["motion_9_3"][f"{arm}/{s}/{X}"] = {"L": Lx, "N": m_["N"], "m": mx, "n_run_checkpoints": len(cps), "values": {l: rows[s][l]["cloth"][key]["value"] for l, _ in cps},
                                                        "ep15_interval": {l: [rows[s][l]["cloth"][key]["lo"], rows[s][l]["cloth"][key]["hi"]] for l, v in cps if v["epoch"] == 15},
                                                        "cond_predicted": pred and not any(blockers.values()), "cond_not_predicted": notp and not any(blockers.values()), "blockers": blockers,
                                                        "case": L.case_of(arm, s), "cond_predicted_without_v3": pred and not any(blockers_wo_v3.values()),
                                                        "cond_not_predicted_without_v3": notp and not any(blockers_wo_v3.values()), "blockers_without_v3": blockers_wo_v3,
                                                        "missing_share": {"pairs": "one_step" if X == "g1" else "rollout", "arm_max": miss_arm, "reference_max": miss_ref}}
    return cond


# ---------------------------------------------------------------- A.8 ---------------------------------------------------------------------------
A8_SIZES = ("a026", "a040", "ind", "a200", "a248")  # 0.26, 0.40, 1.00, 2.00, 2.48
M_STOP = 0.25


def side_of(d, m):
    """A.8 value 1: |d| <= m is within, d > m above, d < -m below; none where m > 0.25 (only d is written)"""
    if m > M_STOP:
        return None
    return "within" if abs(d) <= m else ("above" if d > m else "below")


def dist_block(x, ref):
    """x: a value, ref: {"L", "m"} of motion_reference"""
    if x is None:
        return None
    d = x - ref["L"]
    return {"value": x, "L": ref["L"], "m": ref["m"], "d": d, "side": side_of(d, ref["m"]), "m_gt_0_25": bool(ref["m"] > M_STOP)}


def range_block(values, ref=None):
    """the values of the run-checkpoints of an arm (None left out): min, max and, with a reference, the same for d and the numbers of within, above, below"""
    v = [x for x in values if x is not None]
    out = {"values": list(values), "min": min(v) if v else None, "max": max(v) if v else None}
    if ref is not None and v:
        d = [x - ref["L"] for x in v]
        sides = [side_of(x, ref["m"]) for x in d]
        out.update({"d_min": min(d), "d_max": max(d), "m_gt_0_25": bool(ref["m"] > M_STOP),
                    "n_within": sides.count("within"), "n_above": sides.count("above"), "n_below": sides.count("below")})
    return out


def build_a8(data, rows, mref, checks):
    """Appendix A.8 (request C5): values reported without a verdict at 0.26, 0.40, 1.00, 2.00, 2.48.
    1 distance to the reference arm on both sides: d = X - L of g1 and G of the cloth, within / above / below with m (L and m of motion_reference; none of the three where m > 0.25)
    3 blue-ball slopes g1_b and G_b with d = X - L from motion_reference g1_b, G_b; v6_passed says whether V6 passed at the size
    ranges of the run-checkpoints of every arm for the values 1-4. Values 2 (gain of the fifths) and 4 (beta, gamma, gamma - beta^2) are in rows (they have intervals)."""
    v6 = {s: v["pass"] for s, v in (next(c["values"] for c in checks if c["name"].startswith("V6")) or {}).items()}
    out = {"sizes": [s for s in A8_SIZES if s in data.sizes and s in mref], "rows": {}, "ranges": {}}

    def val(b):
        return None if b is None else b["value"]

    for s in out["sizes"]:
        r = out["rows"][s] = {}
        for key in ["real", "recon", "copy"] + [l for l in data.label if l in rows[s]]:
            blk = rows[s][key]
            if "cloth" not in blk:
                continue
            e = {"dist": {X: dist_block(val(blk["cloth"][X]), mref[s][X]) for X in ("g1", "G")}}
            if "blue" in blk:
                e["blue"] = {"g1_b": dist_block(val(blk["blue"]["g1"]), mref[s]["g1_b"]), "G_b": dist_block(val(blk["blue"]["G"]), mref[s]["G_b"]), "v6_passed": v6.get(s),
                             "v6_note": "V6 not passed" if v6.get(s) is False else None}
            r[key] = e
        out["ranges"][s] = {}
        for arm in L.ARMS:
            labs = [l for l, v in data.label.items() if v["arm"] == arm and l in rows[s] and "cloth" in rows[s][l]]
            if not labs:
                continue
            g = lambda f: [f(rows[s][l]) for l in labs]
            out["ranges"][s][arm] = {"labels": labs, "case": L.case_of(arm, s),
                                     "g1": range_block(g(lambda b: val(b["cloth"]["g1"])), mref[s]["g1"]), "G": range_block(g(lambda b: val(b["cloth"]["G"])), mref[s]["G"]),
                                     "gain_largest": range_block(g(lambda b: val(b["cloth"]["gain_fifths"]["largest"]))),
                                     "gain_smallest": range_block(g(lambda b: val(b["cloth"]["gain_fifths"]["smallest"]))),
                                     "g1_b": range_block(g(lambda b: val(b["blue"]["g1"])), mref[s]["g1_b"]), "G_b": range_block(g(lambda b: val(b["blue"]["G"])), mref[s]["G_b"]),
                                     "beta": range_block(g(lambda b: val(b.get("beta")))), "gamma": range_block(g(lambda b: val(b.get("gamma")))),
                                     "gamma_minus_beta_sq": range_block(g(lambda b: val(b.get("gamma_minus_beta_sq"))))}
    return out


# ---------------------------------------------------------------- training logs --------------------------------------------------------------
def read_train_logs(dirs):
    out = {}
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "**", "*.jsonl"), recursive=True)):
            for line in open(f):
                if not line.strip():
                    continue
                r = json.loads(line)
                name = r.get("model", "")
                tag = name.replace("train_cloth_sim_h1f5", "").lstrip("_") or "s0"
                run = {"ind_s1": "s1", "ind_s2": "s2"}.get(tag, tag)
                if run in L.RUNS and "val_z_visual_loss" in r:
                    out.setdefault(run, {})[str(r["epoch"])] = {k: v for k, v in r.items() if k.startswith("val_") or k == "note"}
    return out


# ---------------------------------------------------------------- main -----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("parts", nargs="+")
    ap.add_argument("--out_dir", default=os.path.join(ROOT, "results", "lab", "cloth_multisize"))
    ap.add_argument("--old_json", default=os.path.join(ROOT, "results", "cloth_sim_exp", "results_seeds.json"))
    ap.add_argument("--design", default=os.path.join(ROOT, "results", "lab", "design", "20261112_cloth_multisize", "design.md"))
    ap.add_argument("--train_logs", nargs="*", default=[])
    a = ap.parse_args()
    t0 = time.time()
    try:
        data = L.Data(a.parts)
    except (AssertionError, KeyError, OSError, ValueError) as e:
        print(f"analyze_ms: unusable input: {e}", file=sys.stderr)
        sys.exit(2)
    old_json = json.load(open(a.old_json)) if os.path.exists(a.old_json) else None
    ref = DS.reference_numbers(old_json) if old_json else None
    design_text = open(a.design, encoding="utf-8").read() if os.path.exists(a.design) else None
    train = read_train_logs(a.train_logs) if a.train_logs else None
    W = {s: (L.weights(len(data.reference_part(s).arr(s, "px/real")), L.B_RATIO, s), L.weights(len(data.reference_part(s).arr(s, "px/real")), L.B_MEAN, s)) for s in data.sizes}
    rows = build_rows(data, ref, W)
    arms = build_arms(data, rows)
    mref = build_motion_reference(data, rows)
    checks = build_checks(data, rows, mref, ref, train, design_text, old_json, a.stage)
    cond = build_conditions(data, rows, mref, ref, checks)
    a8 = build_a8(data, rows, mref, checks) if mref else None
    doc = {"script": os.path.relpath(os.path.abspath(__file__), ROOT), "script_sha256": L.sha256(os.path.abspath(__file__)),
           "request": "Lab request of 2026-11-12, C3 of results/lab/design/20261112_cloth_multisize/design.md", "stage": a.stage,
           "inputs": {"parts": [{"path": p.path, "sha256": p.sha256, "labels": p.labels, "sizes": p.sizes, "gpu_name": p.gpu, "script_sha256": p.meta.get("script_sha256"), "git_head": p.meta.get("git_head")}
                                for p in data.parts], "old_json": {"path": os.path.abspath(a.old_json), "sha256": L.sha256(a.old_json)} if old_json else None,
                      "design": {"path": os.path.abspath(a.design), "sha256": L.sha256(a.design)} if design_text else None},
           "config": {"b_ratio": L.B_RATIO, "b_mean": L.B_MEAN, "boot_seed": L.BOOT_SEED, "sizes": data.sizes, "area": L.AREA},
           "labels": {l: {k: v[k] for k in ("run", "arm", "seed", "epoch")} | {"part": os.path.basename(v["part"].path)} for l, v in data.label.items()},
           "cases": {arm: {s: L.case_of(arm, s) for s in L.SIZES} for arm in L.ARMS}, "reference": ref, "rows": rows, "arms": arms, "motion_reference": mref, "conditions": cond,
           "checks": checks, "training_logs": train, "request_c5": "Lab request of 2026-11-12, C5 of the same design.md (lab git 28310b8) and Appendix A.8: a8, cond_*_without_v3, the V2 copy range as information", "a8": a8}
    doc = clean(doc)
    os.makedirs(os.path.join(a.out_dir, "values"), exist_ok=True)
    out = os.path.join(a.out_dir, "values", f"{a.stage}.json")
    with open(out + ".tmp", "w") as f:
        json.dump(doc, f, indent=1, allow_nan=False)
    os.replace(out + ".tmp", out)
    # the values json has no time stamp, so two runs on the same input give the same bytes (check PC3-d); the time of the run is beside it
    with open(os.path.join(a.out_dir, "values", f"{a.stage}_run.json"), "w") as f:
        json.dump({"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "elapsed_s": round(time.time() - t0), "stage": a.stage, "values_json": out, "values_json_sha256": L.sha256(out),
                   "script_sha256": doc["script_sha256"]}, f, indent=1)
    try:
        import ms_tables as T  # noqa: E402
        T.write_tables(out, os.path.join(a.out_dir, f"tables_{a.stage}.md"), os.path.join(a.out_dir, f"tables_{a.stage}_cells.json"))
    except ImportError:
        print("analyze_ms: ms_tables.py not found, tables not written", file=sys.stderr)
    bad = [c["name"] for c in doc["checks"] if c["required"] and c["pass"] is False]
    print(f"analyze_ms {a.stage}: {len(data.label)} labels, {len(data.sizes)} sizes, {len(doc['checks'])} checks ({sum(c['pass'] is True for c in doc['checks'])} pass, "
          f"{sum(c['pass'] is False for c in doc['checks'])} fail, {sum(c['pass'] is None for c in doc['checks'])} not evaluated), {time.time() - t0:.0f}s -> {out}")
    for c in doc["checks"]:
        print(f"  {'pass' if c['pass'] else 'FAIL' if c['pass'] is False else 'n/a '}{' *' if c['required'] else '  '} {c['name'][:110]}: {c['detail']}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
