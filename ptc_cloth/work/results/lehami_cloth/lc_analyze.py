"""LC analysis (notes/lehami.md "## LC", sha256 a28c5d1e66a0c6c3; results/lab/design/20261128_lehami_cloth_measure/measure.md, 43fd3bb025fd25b2 = 0871b89a +
the 08:05:39Z change: a probe pair per run-checkpoint; Coder 2026-11-28). CPU, numpy. Numbers and marks; the verdict sentences are LeHami's.

Inputs (read only): runs/lehami_cloth/prep/counts.npz (lc_prep.py: Real pixels), runs/lehami_cloth/eval/<arm>_s<seed>_e<k>.npz (lc_eval.py; arm LeWM, K5A,
  K5B, K2A, K2B; seed 0, 1; k = 26..30 = the checkpoint at k/30 of the run), runs/lehami_cloth/eval/dino_all9lr.npz (cloth_size_tokmean_eval.py; labels
  all9lr_s<seed>_e<epoch>, seeds 1, 2, epochs 26..30), the size test's parts for the DINO-WM V-same (runs/lab/size_law/eval_n, large_42).
Imported unchanged: size_law/n3_stats.py (label_draws, weights, R_of, distance, band), n4_core.py (classify_u), large_42/analyze_large42.py (pair_label),
  fixed_token/analyze_ft.py (tree, class_block, points, classify, clean, write_new).

Probe (measure.md 2.2, per run-checkpoint; DINO-WM: one pair, its z is the frozen encoder's token mean): lc_common.Ridge (standardized z, intercept, alpha 1)
  on a = ln(px), px >= 6. probe_0 = the in-range frames (zfit: 9 sizes x 100 episodes x 13 raw-5k frames x unshifted + four 16-pixel shifts, px recounted on
  the shifted frames) + the odd-numbered episodes of the out-of-range sets (lc_common.OOR_FIT, their 13 frames unshifted + four shifts); probe_1 the same with
  the even-numbered. Episode i of any set is read by probe_(i mod 2). px_hat = exp(probe(z)).
Parts (per run-checkpoint, the size test's keys, so n3_stats.label_draws reads them): px/real = the counted px, px/recon = px_hat of the real z (Enc->Probe),
  px/<label> = px_hat of the rollout z (k = 1..12), ahead1/<label> = px_hat of the five-step one step (k = 2..12; k = 1 the rollout's), z1/<label> = the
  mean over dims of (z_one - z_real)^2 and z1/copy = of (z_real(k-1) - z_real(k))^2, both at k = 2..12 (NaN at 0, 1: E1 = measure.md 8, k = 2..12).
  DINO-WM: its own z1 (all tokens, k = 1..12). copy row: px_hat of the real z of step 0 at every step, with LeWM's probe of the same run-checkpoint.
Gates (measure.md 3, per run-checkpoint, the nine in-range test sets, point values): G1 0.90 <= P_EncProbe (PE_roll) <= 1.10 at all nine; G2
  e = |ln(P_roll / PE_roll)| <= 0.10 at the seven middle sizes and <= 0.20 at a026 and a248; G3 E1 <= 0.80 at all nine. An arm passes when its ten
  run-checkpoints pass all three (a missing run-checkpoint fails).
Small side (analyze_ft.small_side's lines with a part per run-checkpoint): d = |ln(R_s / R_a026)| (bn1/a026), u_edge = g_roll / d, u_rel = (g_roll(size) -
  g_roll(a026, same label)) / d; class (n4_core) of the ten u and the two seed intervals; the class used = u_edge's, or u_rel's when u_edge's is undetermined.
Large side: pair_label (the pair's own draw), u_rel = g_rel / d, d = |ln(R_K / R_a248 of the pair)|; class of the ten u_rel. 3.5x is written with 4.2x.
V-read (2.3): a set is used for an arm only when P_EncProbe of every run-checkpoint is in [0.90, 1.10]; else its class is "not used (V-read)". The small
  side's end set (bn1/a026) is needed only when the class falls back to u_rel (reading addition (4); judge_small).
V-pos: on the 0.10x set, |ln(sum px_hat(moved up 8 / 16 px) / sum px_hat(not moved))| over steps 1-12 <= 0.10 for both, episodes whose counted px changes
  with the shift left out; a run-checkpoint failing it makes the arm's small side "undetermined (V-pos)".
V-bridge: DINO-WM all9-lr probe row: 0.10x u_edge and 4.2x u_rel arm values within 0.10 of 0.522 and 0.054 and the classes partial and kept.
V-leak: no (set, episode) read by probe_j is among probe_j's fitting frames, and the fitting frames are real frames only (checked by name).
Hypotheses (note LC 619218fb, with the reading additions (1)-(3)): H-LC1 one or more of the four LeHami arms passes the gate -> 맞음, all four fail -> 반박;
  H-LC2 per gate-passing K5 arm (u_edge 0.10x of the arm - of LeWM, same seed, same draws; seed value = mean over the five checkpoints): both seeds' upper
  ends >= 0 -> 맞음, both < 0 -> 반박, a seed whose arm or LeWM fails the 0.10x V-read or V-pos at any checkpoint counts for neither; joined: all arms 맞음 ->
  맞음, all 반박 -> 반박, else 가르지 못함; LeWM failing the gate or no gate-passing K5 arm -> 읽지 않음. H-LC3 over the gate-passing LeHami arms: 4.2x class kept
  -> 맞음, partial or clamped -> 반박, a 4.2x or pair-set V-read failure -> 가르지 못함; joined: all 맞음 -> 맞음, one 반박 -> 반박, else 가르지 못함; none -> 읽지 않음.
Narrative: per-step g_roll(k), g_one(k) at 0.10x and 4.2x, 0.20 / 0.15x, e and E1 of the nine sizes, the out-of-range E1, steps 1-2 only (P, g, u_edge),
  raw-1 one step (g over steps 1-12), the probe R2 on the in-range test frames, P_EncProbe of a probe fitted on the in-range frames only, F_out.
Outputs (never overwritten): <out_dir>/lc_values.json, lc_tables.md.
usage: CUDA_VISIBLE_DEVICES= envs/dino_wm/bin/python -I lc_analyze.py [--eval_dir runs/lehami_cloth/eval] [--out_dir results/lehami_cloth/out]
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
ROOT = os.environ.get("DINO_WORK", "<ROOT>")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "results", "lab", "fixed_token"))
import lc_common as LC  # noqa: E402
import analyze_ft as A  # noqa: E402  (also puts size_law, large_42 on the path)

S, K, L42 = A.S, A.K, A.L42
ARMS_LH = ("K5A", "K5B", "K2A", "K2B")
ARMS = ("LeWM",) + ARMS_LH
KS = (26, 27, 28, 29, 30)
SMALL, END, LARGE, PARTNER = ("a020", "a015", "a010"), "a026", ("a350", "a420"), "a248"
MIDDLE = ("a040", "a060", "a080", "ind", "a125", "a160", "a200")
G1, G2_MID, G2_END, G3 = (0.90, 1.10), 0.10, 0.20, 0.80
VPOS_MAX, BRIDGE = 0.10, {"u_edge_a010": (0.522, "partial"), "u_rel_a420": (0.054, "kept")}
TRUE, FALSE, UNDET, NOTREAD = "맞음", "반박", "가르지 못함", "읽지 않음"
fl = S.fl


# ------------------------------------------------------------------------------------------------ probes
def fit_pair(zfit, fit_px, oor, fit_ids_in, oor_names):
    """zfit (9, n, 13, 5, D), fit_px (9, n, 13, 5); oor {set: (z (n, 13, 5, D) unshifted + 4 shifts, px (n, 13, 5), episode numbers (n,))};
    fit_ids_in: the in-range fitting episodes ("<split>/<name>"); oor_names {set: names} -> (probe_0, probe_1), the episodes each probe was fitted on"""
    Xi, yi = LC.fit_rows(zfit, fit_px)
    pr, ids = [], []
    for par in (1, 0):                       # probe_0 fits the odd numbers, probe_1 the even
        Xs, ys, used = [Xi], [yi], set(fit_ids_in)
        for key, (z, px, num) in oor.items():
            m = (num % 2) == par
            x, y = LC.fit_rows(z[m], px[m])
            Xs.append(x)
            ys.append(y)
            used |= {f"{key}/{nm}" for nm in np.asarray(oor_names[key])[m]}
        pr.append(LC.Ridge(1.0).fit(np.concatenate(Xs), np.concatenate(ys)))
        ids.append(used)
    return pr, ids


def read(probes, z, num):
    """px_hat of latents z (n, ..., D) with probe_(num mod 2) per episode"""
    out = np.full(z.shape[:-1], np.nan)
    for j in (0, 1):
        m = (num % 2) == j
        if m.any():
            zz = np.asarray(z[m], np.float64)
            ok = np.isfinite(zz).all(-1)
            v = np.full(zz.shape[:-1], np.nan)
            v[ok] = np.exp(probes[j].predict(zz[ok]))
            out[m] = v
    return out


def latents(E, key, label=None):
    if label is None:
        return E[key]
    return E[key.replace("/", f"/{label}/", 1)] if "/" in key else E[key]


# ------------------------------------------------------------------------------------------------ one run-checkpoint
def checkpoint_parts(E, counts, label, dino=False, copy=False):
    """-> parts {cond: dict}, extras (V-pos, R2, in-range-only probe, raw1, leak) for one run-checkpoint (E: the eval npz of it, or the DINO-WM file)"""
    num = {k: np.array([LC.ep_number(x) for x in counts[f"names/{k}"]]) for k in LC.SETS}
    g = (lambda q, k: E[f"{q}/{label}/{k}"]) if dino else (lambda q, k: E[f"{q}/{k}"])
    oor = {k: (np.concatenate([E[f"z_real/{k}"][:, :, None], E[f"zs/{k}"]], 2), np.concatenate([counts[f"px/{k}"][:, :, None], counts[f"pxs/{k}"]], 2), num[k])
           for k in LC.OOR_FIT}
    probes, fit_ids = fit_pair(E["zfit"], counts["fit_px"], oor, [str(x) for x in np.ravel(counts["fit_names"])], {k: counts[f"names/{k}"] for k in LC.OOR_FIT})
    parts, ex = {}, {"V-leak": leak_check(counts, num, fit_ids)}
    for key in LC.SETS:
        cond, size = key.split("/")
        p = parts.setdefault(cond, {})
        zr = E[f"z_real/{key}"]
        recon = read(probes, zr, num[key])
        p[f"{size}/px/real"] = np.asarray(counts[f"px/{key}"], np.float64)
        p[f"{size}/px/recon"] = recon
        p[f"{size}/names"] = counts[f"names/{key}"]
        if copy:
            roll = np.repeat(recon[:, :1], 13, 1)
            one = roll.copy()
            one[:, 0] = np.nan
            z1 = np.full((len(zr), 13), np.nan)
        else:
            roll = read(probes, g("z_roll", key), num[key])
            one = read(probes, g("z_one", key), num[key])
            if dino:
                z1 = E[f"z1/{label}/{key}"]
            else:
                z1 = np.full((len(zr), 13), np.nan)
                z1[:, 2:] = ((E[f"z_one/{key}"][:, 2:] - zr[:, 2:]) ** 2).mean(-1)
        one[:, 0] = np.nan
        p[f"{size}/px/{label}"] = roll
        p[f"{size}/ahead1/{label}"] = one
        p[f"{size}/z1/{label}"] = z1
        if dino:
            p[f"{size}/z1/copy"] = E[f"z1/copy/{key}"]
        else:
            zc = np.full((len(zr), 13), np.nan)
            zc[:, 2:] = ((zr[:, 1:-1] - zr[:, 2:]) ** 2).mean(-1)
            p[f"{size}/z1/copy"] = zc
        if not dino and not copy:
            ex.setdefault("raw1_px", {})[key] = read(probes, E[f"z_raw1/{key}"], num[key])
        ex.setdefault("recon_px", {})[key] = recon
    # V-pos
    zv = E[f"zv/{LC.VPOS_SET}"]
    base = parts[LC.VPOS_SET.split("/")[0]][f"{LC.VPOS_SET.split('/')[1]}/px/recon"]
    pxv, px0 = counts[f"pxv/{LC.VPOS_SET}"], counts[f"px/{LC.VPOS_SET}"]
    vp = {}
    for j, (dx, dy) in enumerate(LC.VPOS):
        keep = (pxv[:, :, j] == px0).all(1)
        mv = read(probes, zv[:, :, j], num[LC.VPOS_SET])
        r = np.log(np.nansum(mv[keep][:, 1:13]) / np.nansum(base[keep][:, 1:13])) if keep.any() else np.nan
        vp[f"up{-dy}"] = {"ln_ratio": fl(r), "episodes_kept": int(keep.sum())}
    vp["passed"] = bool(all(v["ln_ratio"] is not None and abs(v["ln_ratio"]) <= VPOS_MAX for v in vp.values()))
    ex["V-pos"] = vp
    # probe R2 on the in-range test frames; P_EncProbe of the in-range-only probe on the out-of-range sets
    r2 = {}
    for s in LC.NINE:
        a = np.log(np.asarray(counts[f"px/nine/{s}"], np.float64))
        ph = np.log(parts["nine"][f"{s}/px/recon"])
        m = np.isfinite(a) & np.isfinite(ph) & (np.asarray(counts[f"px/nine/{s}"]) >= LC.MIN_PX)
        r2[s] = fl(1 - ((a[m] - ph[m]) ** 2).sum() / ((a[m] - a[m].mean()) ** 2).sum()) if m.sum() > 1 else None
    ex["probe_R2_in_range"] = r2
    Xi, yi = LC.fit_rows(E["zfit"], counts["fit_px"])
    pin = LC.Ridge(1.0).fit(Xi, yi)
    ex["P_EncProbe_in_range_probe"] = {k: fl(np.nansum(np.exp(pin.predict(np.asarray(E[f"z_real/{k}"], np.float64)))[:, 1:13]) / np.asarray(counts[f"px/{k}"], np.float64)[:, 1:13].sum())
                                       for k in LC.OOR_FIT}
    return parts, ex


def leak_check(counts, num, fit_ids):
    """every (set, episode) read with probe_(number mod 2) is not among the episodes that probe was fitted on (fit_ids: what fit_pair used; the in-range
    fitting episodes are named "<training split>/<name>", the out-of-range ones "<set>/<name>", the read ones "<set>/<name>"); the fitting rows are the
    real-frame latents z_real, zs, zfit only (by construction of checkpoint_parts)"""
    bad, n_read = 0, 0
    for k in LC.SETS:
        for nm, n in zip(counts[f"names/{k}"], num[k]):
            n_read += 1
            if f"{k}/{nm}" in fit_ids[n % 2] or f"{LC.SETS[k][1]}/{nm}" in fit_ids[n % 2]:
                bad += 1
    return {"passed": bad == 0, "violations": bad, "reads": n_read, "fit_episodes": [len(x) for x in fit_ids]}


# ------------------------------------------------------------------------------------------------ per arm
def label_of(arm, sd, k):
    return f"{arm}_s{sd}_e{k}"


def in_range_gate(parts, label):
    nine = parts["nine"]
    vals = {}
    for s in LC.NINE:
        v = S.label_draws(nine, s, label, +1.0)
        pe, e, e1 = fl(v["PE_roll"][0]), fl(abs(v["g_roll"][0])), fl(v["E1"][0])
        vals[s] = {"PE": pe, "e": e, "E1": e1}
    g1 = all(v["PE"] is not None and G1[0] <= v["PE"] <= G1[1] for v in vals.values())
    g2 = all(v["e"] is not None and v["e"] <= (G2_END if s in ("a026", "a248") else G2_MID) for s, v in vals.items())
    g3 = all(v["E1"] is not None and v["E1"] <= G3 for v in vals.values())
    return {"G1": g1, "G2": g2, "G3": g3, "passed": bool(g1 and g2 and g3), "values": vals}


def v_read(parts, label, keys):
    out = {}
    for key in keys:
        cond, size = key.split("/")
        v = S.label_draws(parts[cond], size, label, +1.0)
        pe = fl(v["PE_roll"][0])
        out[key] = {"PE": pe, "passed": bool(pe is not None and G1[0] <= pe <= G1[1])}
    return out


def small_side(per):
    """per {(sd, k): (parts, label)} of one arm -> {size: ...} (analyze_ft.small_side's lines with a part per run-checkpoint)"""
    out = {}
    for size in SMALL:
        g, gend, one, d = {}, {}, {}, None
        for (sd, k), (parts, l) in per.items():
            z, ze = parts["ln1"], parts["bn1"]
            if d is None:
                d = S.distance(S.R_of(z, size), S.R_of(ze, END))
            v = S.label_draws(z, size, l, +1.0)
            ve = S.label_draws(ze, END, l, +1.0)
            g.setdefault(sd, {})[k] = v["g_roll"]
            one.setdefault(sd, {})[k] = v["g_one"]
            gend.setdefault(sd, {})[k] = v["g_roll"] - ve["g_roll"]
        u = {sd: {k: S.div(x, d) for k, x in e.items()} for sd, e in g.items()}
        ur = {sd: {k: S.div(x, d) for k, x in e.items()} for sd, e in gend.items()}
        u1 = {sd: {k: S.div(x, d) for k, x in e.items()} for sd, e in one.items()}
        tu, su, cu = A.class_block(u)
        tr, sr, cr = A.class_block(ur)
        out[size] = {"d": fl(d), "g_roll": A.tree(g)[0], "u_edge": tu, "u_rel": tr, "u_edge_one_step": A.tree(u1)[0], "class_u_edge": cu, "class_u_rel": cr,
                     "class_used": cu if cu != "undetermined" else cr, "class_used_note": None if cu != "undetermined" else "u_rel class (the pull of the end size taken out)",
                     "_u_seed": su, "_points": A.points(u), "F_out_g_roll": f_out(g)}
    return out


def large_side(per):
    out = {}
    for size in LARGE:
        cond = "pr" + size[1:]
        gr, ur, ur1, d = {}, {}, {}, None
        for (sd, k), (parts, l) in per.items():
            z = parts[cond]
            if d is None:
                d = S.distance(S.R_of(z, size), S.R_of(z, PARTNER))
            pl = L42.pair_label(z, size, l, PARTNER)
            gr.setdefault(sd, {})[k] = pl["g_rel"]
            ur.setdefault(sd, {})[k] = S.div(pl["g_rel"], d)
            ur1.setdefault(sd, {})[k] = S.div(pl["g_rel_one"], d)
        t, seed, c = A.class_block(ur)
        out[size] = {"d": fl(d), "g_rel": A.tree(gr)[0], "u_rel": t, "u_rel_one_step": A.tree(ur1)[0], "class_u_rel": c, "_u_seed": seed, "_points": A.points(ur),
                     "F_out_g_rel": f_out(gr)}
    return out


def f_out(g):
    """the mean |change of g| between neighbouring checkpoints (point values), per seed"""
    out = {}
    for sd, e in g.items():
        pts = [float(e[k][0]) for k in sorted(e)]
        out[str(sd)] = fl(np.mean(np.abs(np.diff(pts)))) if len(pts) > 1 else None
    return out


def steps_table(per, key, sgn):
    """g(k) per step k = 1..12 of the rollout and k = 2..12 of the one step on one set (draws per label -> tree)"""
    cond, size = key.split("/")
    roll, one = {}, {}
    for (sd, k), (parts, l) in per.items():
        z = parts[cond]
        n = z[f"{size}/px/real"].shape[0]
        W = S.weights(n, size)
        rec = z[f"{size}/px/recon"]
        for st in range(1, 13):
            pr = S.div(S.sw(W, z[f"{size}/px/{l}"], [st]), S.sw(W, rec, [st]))
            roll.setdefault(st, {}).setdefault(sd, {})[k] = sgn * S.ln(pr)
            if st >= 2:
                po = S.div(S.sw(W, z[f"{size}/ahead1/{l}"], [st]), S.sw(W, rec, [st]))
                one.setdefault(st, {}).setdefault(sd, {})[k] = sgn * S.ln(po)
    return {"g_roll": {str(st): A.tree(v)[0]["arm"] for st, v in roll.items()}, "g_one": {str(st): A.tree(v)[0]["arm"] for st, v in one.items()}}


def short_length(per, d_small):
    """steps 1-2 only: P_roll, g_roll, u_edge at the small sizes (narrative)"""
    out = {}
    for size in SMALL:
        P, g = {}, {}
        for (sd, k), (parts, l) in per.items():
            z = parts["ln1"]
            W = S.weights(z[f"{size}/px/real"].shape[0], size)
            p = S.div(S.sw(W, z[f"{size}/px/{l}"], [1, 2]), S.sw(W, z[f"{size}/px/real"], [1, 2]))
            pe = S.div(S.sw(W, z[f"{size}/px/recon"], [1, 2]), S.sw(W, z[f"{size}/px/real"], [1, 2]))
            P.setdefault(sd, {})[k] = p
            g.setdefault(sd, {})[k] = S.ln(S.div(p, pe))
        d = d_small.get(size)
        out[size] = {"P_roll": A.tree(P)[0]["arm"], "g_roll": A.tree(g)[0]["arm"],
                     "u_edge": A.tree({sd: {k: S.div(x, d) for k, x in e.items()} for sd, e in g.items()})[0]["arm"] if d else None}
    return out


def judge_small(c_edge, c_rel, vread_size, vread_end, vpos):
    """the judged class of a small size: V-pos failure -> undetermined (measure.md 2.3); the size's own V-read failure -> not used; the u_edge class when it
    is determined (the end set's V-read is not needed: d comes from counted pixels); else the u_rel class, which needs the end set's (a026) V-read, and
    without it the small side is undetermined (note LC, reading addition (4), aae690278e8012c1)"""
    if not vpos:
        return "undetermined (V-pos)"
    if not vread_size:
        return "not used (V-read)"
    if c_edge != "undetermined":
        return c_edge
    if not vread_end:
        return "undetermined (V-read a026, u_rel)"
    return c_rel


def arm_block(per, extras, gates=True):
    blk = {"labels": sorted(l for _, l in per.values()), "small": small_side(per), "large": large_side(per)}
    if gates:
        gs = {l: in_range_gate(parts, l) for parts, l in per.values()}
        blk["gate"] = {"per_checkpoint": gs, "passed": bool(len(gs) == 10 and all(v["passed"] for v in gs.values())), "complete": len(gs) == 10}
    vr = {l: v_read(parts, l, ["ln1/a020", "ln1/a015", "ln1/a010", "bn1/a026", "pr350/a350", "pr350/a248", "pr420/a420", "pr420/a248"]) for parts, l in per.values()}
    blk["V-read"] = {key: all(v[key]["passed"] for v in vr.values()) for key in next(iter(vr.values()))}
    blk["V-read_values"] = vr
    blk["V-pos"] = {l: extras[l]["V-pos"] for _, l in per.values()}
    blk["V-pos_passed"] = all(v["passed"] for v in blk["V-pos"].values())
    for size in SMALL:
        b = blk["small"][size]
        b["judged_class"] = judge_small(b["class_u_edge"], b["class_u_rel"], blk["V-read"][f"ln1/{size}"], blk["V-read"]["bn1/a026"], blk["V-pos_passed"])
    for size in LARGE:
        cond = "pr" + size[1:]
        b = blk["large"][size]
        b["judged_class"] = b["class_u_rel"] if blk["V-read"][f"{cond}/{size}"] and blk["V-read"][f"{cond}/{PARTNER}"] else "not used (V-read)"
    blk["steps_a010"] = steps_table(per, "ln1/a010", +1.0)
    blk["steps_a420"] = steps_table(per, "pr420/a420", -1.0)
    blk["short_length"] = short_length(per, {s: blk["small"][s]["d"] for s in SMALL})
    blk["E1_out_of_range"] = {key: A.tree({sd: {k: S.label_draws(parts[key.split("/")[0]], key.split("/")[1], l, +1.0)["E1"] for (sd2, k), (parts, l) in per.items() if sd2 == sd}
                                            for sd in sorted({sd for sd, _ in per})})[0]["arm"] for key in ("ln1/a020", "ln1/a015", "ln1/a010", "pr350/a350", "pr420/a420")}
    if any("raw1_px" in extras[l] for _, l in per.values()):
        r1 = {}
        for (sd, k), (parts, l) in per.items():
            z = parts["ln1"]
            W = S.weights(z["a010/px/real"].shape[0], "a010")
            r1.setdefault(sd, {})[k] = S.ln(S.div(S.sw(W, extras[l]["raw1_px"]["ln1/a010"], S.ROLL), S.sw(W, z["a010/px/recon"], S.ROLL)))
        blk["raw1_g_a010"] = A.tree(r1)[0]["arm"]
    blk["probe_R2_in_range"] = {l: extras[l]["probe_R2_in_range"] for _, l in per.values()}
    blk["P_EncProbe_in_range_probe"] = {l: extras[l]["P_EncProbe_in_range_probe"] for _, l in per.values()}
    blk["V-leak"] = all(extras[l]["V-leak"]["passed"] for _, l in per.values())
    return blk


# ------------------------------------------------------------------------------------------------ hypotheses
def hyp_lc1(arms):
    have = [a for a in ARMS_LH if a in arms and arms[a]["gate"]["complete"]]
    passed = [a for a in have if arms[a]["gate"]["passed"]]
    if passed:
        return {"mark": TRUE, "arms_passing": passed}
    if len(have) == len(ARMS_LH):
        return {"mark": FALSE, "arms_passing": []}
    return {"mark": UNDET, "arms_passing": [], "why": "not all four arms complete"}


def small_checks_failed(arms, arm, sd):
    """the 0.10x checks of one arm and seed (LeHami note, LC, reading addition (3)): V-read of ln1/a010 and V-pos, every checkpoint of the seed"""
    out = []
    b = arms[arm]
    for l, vr in sorted(b["V-read_values"].items()):
        if not l.startswith(f"{arm}_s{sd}_"):
            continue
        if not vr["ln1/a010"]["passed"]:
            out.append({"model": arm, "checkpoint": l, "check": "V-read ln1/a010", "value": vr["ln1/a010"]["PE"]})
        if not b["V-pos"][l]["passed"]:
            out.append({"model": arm, "checkpoint": l, "check": "V-pos", "value": {k: v for k, v in b["V-pos"][l].items() if k != "passed"}})
    return out


def hyp_lc2(arms):
    """per gate-passing K5 arm and seed: the difference (u_edge 0.10x of the arm - of LeWM, same draws); a seed whose arm or LeWM fails V-read (ln1/a010)
    or V-pos at any of its five checkpoints meets neither condition, and the arm is then 가르지 못함 with the failures listed (the 0.26x V-read does not
    block). Arm: both seeds' upper ends >= 0 -> 맞음, both < 0 -> 반박. Joined (note LC, reading addition (1)): every gate-passing K5 arm 맞음 -> 맞음,
    every one 반박 -> 반박, else (mixed included) 가르지 못함; no gate-passing K5 arm -> 읽지 않음"""
    if "LeWM" not in arms or not arms["LeWM"]["gate"]["passed"]:
        return {"mark": NOTREAD, "why": "LeWM does not pass the gate"}
    lw = arms["LeWM"]["small"]["a010"]["_u_seed"]
    per = {}
    for a in ("K5A", "K5B"):
        if a in arms and arms[a]["gate"]["passed"]:
            us = arms[a]["small"]["a010"]["_u_seed"]
            diff = {str(sd): S.band(us[sd] - lw[sd]) for sd in sorted(us) if sd in lw}
            failed = {str(sd): small_checks_failed(arms, a, sd) + small_checks_failed(arms, "LeWM", sd) for sd in sorted(us)}
            ok = {sd: not f for sd, f in failed.items()}
            pred = len(diff) == 2 and all(ok[sd] and b["hi"] is not None and b["hi"] >= 0 for sd, b in diff.items())
            refu = len(diff) == 2 and all(ok[sd] and b["hi"] is not None and b["hi"] < 0 for sd, b in diff.items())
            mark = TRUE if pred else FALSE if refu else UNDET
            per[a] = {"mark": mark, "differences": diff, "checks_failed": failed,
                      "note": None if all(ok.values()) else "a seed failed V-read or V-pos at 0.10x: the difference is written as narrative only"}
    if not per:
        return {"mark": NOTREAD, "why": "no K5 arm passes the gate", "arms": {}}
    marks = [v["mark"] for v in per.values()]
    mark = TRUE if all(m == TRUE for m in marks) else FALSE if all(m == FALSE for m in marks) else UNDET
    return {"mark": mark, "arms": per, "differences": {a: v["differences"] for a, v in per.items()}}


def hyp_lc3(arms):
    """gate-passing LeHami arms: 4.2x class kept -> 맞음 for that arm; partial or clamped -> 반박; a V-read failure of the 4.2x set or its pair at any
    checkpoint -> 가르지 못함 (not counted as kept; LeHami note, LC, reading addition (3)). Joined: all 맞음 -> 맞음, one 반박 -> 반박, else 가르지 못함;
    no gate-passing LeHami arm -> 읽지 않음 (reading addition (2); LeWM's 4.2x class is narrative, in its arm block)"""
    passed = [a for a in ARMS_LH if a in arms and arms[a]["gate"]["passed"]]
    if not passed:
        return {"mark": NOTREAD, "why": "no LeHami arm passes the gate"}
    per = {}
    for a in passed:
        b = arms[a]
        fails = [{"checkpoint": l, "set": k, "PE": vr[k]["PE"]} for l, vr in sorted(b["V-read_values"].items()) for k in ("pr420/a420", "pr420/a248") if not vr[k]["passed"]]
        c = b["large"]["a420"]["class_u_rel"]
        m = UNDET if fails else TRUE if c == "kept" else FALSE if c in ("partial", "clamped") else UNDET
        per[a] = {"mark": m, "class": c, "V-read_failed": fails}
    marks = [v["mark"] for v in per.values()]
    mark = FALSE if any(x == FALSE for x in marks) else TRUE if all(x == TRUE for x in marks) else UNDET
    return {"mark": mark, "arms": per, "classes": {a: v["class"] for a, v in per.items()}}


# ------------------------------------------------------------------------------------------------ DINO-WM
def dino_block(path, counts):
    E = dict(np.load(path, allow_pickle=False))
    meta = json.loads(str(E["meta"]))
    per, extras = {}, {}
    for lab in meta["models"]:
        m = re.match(r"all9lr_s(\d+)_e(\d+)$", lab)
        sd, k = int(m.group(1)), int(m.group(2))
        L = label_of("DINO", sd, k)
        Ed = {key.replace(f"/{lab}/", f"/{L}/"): v for key, v in E.items()}
        parts, ex = checkpoint_parts(Ed, counts, L, dino=True)
        per[(sd, k)] = (parts, L)
        extras[L] = ex
    blk = arm_block(per, extras, gates=False)
    s, l = blk["small"]["a010"], blk["large"]["a420"]
    vb = {"u_edge_a010": {"value": s["u_edge"]["arm"]["value"], "class": s["class_u_edge"]}, "u_rel_a420": {"value": l["u_rel"]["arm"]["value"], "class": l["class_u_rel"]}}
    for key, (ref, c) in BRIDGE.items():
        vb[key].update(reference=ref, reference_class=c, passed=bool(vb[key]["value"] is not None and abs(vb[key]["value"] - ref) <= 0.10 and vb[key]["class"] == c))
    vb["passed"] = all(v["passed"] for k, v in vb.items() if k in BRIDGE)
    blk["V-bridge"] = vb
    blk["V-same"] = dino_same(E, meta)
    return blk


SAME_PARTS = {"nine": "eval_n/part_all9lr_s{s}_nine.npz", "ln1": "eval_n/part_all9lr_s{s}_ln1.npz", "bn1": "eval_n/part_all9lr_s{s}_bn1.npz",
              "pr350": "eval_large/part_all9lr_s{s}_pr350.npz", "pr420": "large_42/eval_42/part_all9lr_s{s}_pr420.npz"}


def dino_same(E, meta):
    """V-same of the token file (Engineer's criteria 2): the decoder pixels (px/real, px/recon, the rollout px/<m>, ahead1/<m>) and the latent errors z1, zr
    against the size test's stored parts of the same checkpoints and episodes (runs/lab/size_law/<SAME_PARTS>), cell for cell (NaN = NaN); names too"""
    out, names_ok = {}, {}
    for cond, pat in SAME_PARTS.items():
        for sd in (1, 2):
            p = os.path.join(ROOT, "runs/lab/size_law", pat.format(s=sd))
            if not os.path.exists(p):
                out[f"{cond}/s{sd}"] = {"missing_part": p}
                continue
            z = np.load(p, allow_pickle=False)
            for key in [k for k in LC.SETS if k.startswith(cond + "/")]:
                size = key.split("/")[1]
                if f"{size}/names" in z.files and key in meta.get("names", {}):
                    n = len(meta["names"][key])
                    names_ok[f"{key}/s{sd}"] = bool([str(x) for x in z[f"{size}/names"][:n]] == list(meta["names"][key]))
                pairs = [(f"px/real/{key}", f"{size}/px/real"), (f"px/recon/{key}", f"{size}/px/recon")]
                for lab in [x for x in meta["models"] if x.startswith(f"all9lr_s{sd}_")]:
                    pairs += [(f"px/{lab}/{key}", f"{size}/px/{lab}"), (f"ahead1/{lab}/{key}", f"{size}/ahead1/{lab}"), (f"z1/{lab}/{key}", f"{size}/z1/{lab}"),
                              (f"zr/{lab}/{key}", f"{size}/zr/{lab}")]
                for mk, pk in pairs:
                    if mk not in E or pk not in z.files:
                        continue
                    mine = np.asarray(E[mk], np.float64)
                    theirs = np.asarray(z[pk], np.float64)[: len(mine), : mine.shape[1]]
                    same = (mine == theirs) | (np.isnan(mine) & np.isnan(theirs))
                    d = np.abs(np.nan_to_num(mine) - np.nan_to_num(theirs))
                    out[f"s{sd}:{mk}"] = {"cells": int(mine.size), "cells_differ": int((~same).sum()), "max_abs": float(d.max()) if d.size else 0.0}
    cmp_ = {k: v for k, v in out.items() if "cells" in v}
    return {"compared": len(cmp_), "all_equal": bool(cmp_) and all(v["cells_differ"] == 0 for v in cmp_.values()), "cells_differ": sum(v["cells_differ"] for v in cmp_.values()),
            "max_abs": max([v["max_abs"] for v in cmp_.values()], default=None), "names_equal": names_ok, "missing": [v["missing_part"] for v in out.values() if "missing_part" in v],
            "gpu_kind_of_this_file": meta.get("gpu_name"), "detail": out}


# ------------------------------------------------------------------------------------------------ main
def compute(eval_dir, counts_path):
    counts = dict(np.load(counts_path, allow_pickle=False))
    arms, rows = {}, {}
    files = sorted(glob.glob(os.path.join(eval_dir, "*_s*_e*.npz")))
    by_arm = {}
    for f in files:
        m = re.match(r"^([A-Za-z0-9]+)_s(\d+)_e(\d+)\.npz$", os.path.basename(f))
        if m and m.group(1) in ARMS:
            by_arm.setdefault(m.group(1), {})[(int(m.group(2)), int(m.group(3)))] = f
    copy_per, copy_ex = {}, {}
    for arm, fs in by_arm.items():
        per, extras = {}, {}
        for (sd, k), f in sorted(fs.items()):
            E = dict(np.load(f, allow_pickle=False))
            L = label_of(arm, sd, k)
            parts, ex = checkpoint_parts(E, counts, L)
            per[(sd, k)] = (parts, L)
            extras[L] = ex
            if arm == "LeWM":
                Lc = label_of("copy", sd, k)
                cp, cx = checkpoint_parts(E, counts, Lc, copy=True)
                copy_per[(sd, k)] = (cp, Lc)
                copy_ex[Lc] = cx
        arms[arm] = arm_block(per, extras)
    if copy_per:
        rows["copy"] = arm_block(copy_per, copy_ex, gates=False)
    dino = os.path.join(eval_dir, "dino_all9lr.npz")
    if os.path.exists(dino):
        rows["DINO-WM all9-lr (probe)"] = dino_block(dino, counts)
    V = {"arms": arms, "rows": rows, "hypotheses": {"H-LC1": hyp_lc1(arms), "H-LC2": hyp_lc2(arms), "H-LC3": hyp_lc3(arms)},
         "complete": {a: sorted(f"s{sd}_e{k}" for sd, k in by_arm.get(a, {})) for a in ARMS}}
    V["checks"] = {"V-complete": {a: len(by_arm.get(a, {})) == 10 for a in ARMS}, "V-leak": all(b["V-leak"] for b in list(arms.values()) + list(rows.values())),
                   "V-bridge": rows.get("DINO-WM all9-lr (probe)", {}).get("V-bridge"), "DINO V-same": (rows.get("DINO-WM all9-lr (probe)", {}).get("V-same") or {}).get("all_equal")}
    return V


def f3(x):
    return "-" if x is None else f"{x:.3f}"


def bt(b):
    return "-" if not b else f"{f3(b['value'])} [{f3(b['lo'])}, {f3(b['hi'])}]"


def tables(V):
    L = ["# LC: the cloth size test with LeWM and LeHami (values)", "", f"notes/lehami.md '## LC', measure.md 43fd3bb0. Values and marks only. Made {V['meta']['utc']}.", ""]
    L += ["## Gate (per arm)", "", "| arm | run-checkpoints | G1 | G2 | G3 | gate |", "|---|---|---|---|---|---|"]
    for a, b in V["arms"].items():
        g = b["gate"]["per_checkpoint"]
        L.append(f"| {a} | {len(g)} | {sum(v['G1'] for v in g.values())} | {sum(v['G2'] for v in g.values())} | {sum(v['G3'] for v in g.values())} | {'passed' if b['gate']['passed'] else 'not passed'} |")
    L += ["", "## Small side (0.10x judged; 0.20, 0.15x narrative)", "", "| row | size | u_edge (arm) | class u_edge | u_rel (arm) | class u_rel | judged class | V-read | V-pos |", "|---|---|---|---|---|---|---|---|---|"]
    allrows = {**V["arms"], **V["rows"]}
    for a, b in allrows.items():
        for s in SMALL:
            x = b["small"][s]
            L.append(f"| {a} | {s} | {bt(x['u_edge']['arm'])} | {x['class_u_edge']} | {bt(x['u_rel']['arm'])} | {x['class_u_rel']} | {x['judged_class']} | {b['V-read'][f'ln1/{s}']} | "
                     f"{b['V-pos_passed'] if s == 'a010' else ''} |")
    L += ["", "## Large side (4.2x judged, 3.5x with it)", "", "| row | size | u_rel (arm) | class | judged class |", "|---|---|---|---|---|"]
    for a, b in allrows.items():
        for s in LARGE:
            x = b["large"][s]
            L.append(f"| {a} | {s} | {bt(x['u_rel']['arm'])} | {x['class_u_rel']} | {x['judged_class']} |")
    L += ["", "## Hypotheses", ""] + [f"- {h}: {v['mark']}" + (f" ({v.get('why')})" if v.get("why") else "") for h, v in V["hypotheses"].items()]
    if "DINO-WM all9-lr (probe)" in V["rows"]:
        vb = V["rows"]["DINO-WM all9-lr (probe)"]["V-bridge"]
        L += ["", f"V-bridge: u_edge 0.10x {f3(vb['u_edge_a010']['value'])} ({vb['u_edge_a010']['class']}) vs 0.522 (partial); u_rel 4.2x {f3(vb['u_rel_a420']['value'])} "
                  f"({vb['u_rel_a420']['class']}) vs 0.054 (kept); {'passed' if vb['passed'] else 'not passed'}."]
    L += ["", "## Steps (arm values): g_roll(k) / g_one(k)", ""]
    for a, b in allrows.items():
        for key in ("steps_a010", "steps_a420"):
            t = b[key]
            L.append(f"- {a} {key[6:]}: " + ", ".join(f"k{k} {f3(t['g_roll'][k]['value'])}/{f3(t['g_one'][k]['value']) if k in t['g_one'] else '-'}" for k in sorted(t["g_roll"], key=int)))
    L += ["", "## Checks", ""] + [f"- {k}: {json.dumps(v, ensure_ascii=False) if not isinstance(v, dict) else json.dumps({kk: vv for kk, vv in v.items() if kk != 'detail'}, ensure_ascii=False)}"
                                  for k, v in V["checks"].items()]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval_dir", default=os.path.join(ROOT, "runs/lehami_cloth/eval"))
    ap.add_argument("--counts", default=os.path.join(ROOT, "runs/lehami_cloth/prep/counts.npz"))
    ap.add_argument("--out_dir", default=os.path.join(HERE, "out"))
    a = ap.parse_args(argv)
    t0 = time.time()
    ins = sorted(glob.glob(os.path.join(a.eval_dir, "*.npz"))) + [a.counts]
    before = {p: A_sha(p) for p in ins}
    V = compute(a.eval_dir, a.counts)
    V["checks"]["inputs_same_after"] = before == {p: A_sha(p) for p in ins}
    V["meta"] = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "note_sha256": "aae690278e8012c1 (LC section with the reading additions (1)-(4); a28c5d1e66a0c6c3 at first)", "measure_sha256": "43fd3bb025fd25b2", "inputs_sha256": before,
                 "script_sha256": A_sha(os.path.abspath(__file__)), "lc_common_sha256": A_sha(LC.__file__), "analyze_ft_sha256": A_sha(A.__file__), "seconds": round(time.time() - t0, 1)}
    os.makedirs(a.out_dir, exist_ok=True)
    A.write_new(os.path.join(a.out_dir, "lc_values.json"), json.dumps(A.clean(V), indent=1, ensure_ascii=False))
    A.write_new(os.path.join(a.out_dir, "lc_tables.md"), tables(A.clean(V)))
    print("wrote", a.out_dir, flush=True)
    return 0


def A_sha(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


if __name__ == "__main__":
    sys.exit(main())
