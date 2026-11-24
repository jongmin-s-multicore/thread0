"""Independent recomputation of values of ap.json (Engineer's criteria for A', design 20261112_cloth_action_ood_prime 7, 9 and 11; request CP3). Plain python loops over the pairs. It does not import
analyze_ap.py, analyze_a.py or ao_lib.py. ao_recompute.py (test A) is imported only for its small helpers, which do not import them either: the file lookup, ball_start (cloth_env), the least-squares slope,
the weights of the bootstrap rule (ms_lib.weights written again), the weighted slope and gain, the percentile and the band.

For each case label:size it rebuilds, from the high splits (k > 1, the n3 split) of the size, the pairs (episode e, model step k = 2..12):
  d_b, d_r = 15 x the sum of the executed actions of the env steps 5(k-1)..5k-1; r_b = |d_b| / A_b, r_r = |d_r| / A_r, r = max(r_b, r_r) (A from a0.json of the range arm: existing for the first four arms, mid4 for the labels
  that start with mid4); the ball positions in the frames 5(k-1) and 5k; position out = a coordinate outside the box in one of the two frames; M-in: r <= 1 (blue: r_b), M-hi: 0.6 < r <= 1, M-out: r > 1,
  all with the position in; the blue ball by r_b, the cloth centre by r.
  For each object (blue b, cloth c): X = centre(real, k) - centre(real, k-1), Y = centre(one step, k) - centre(Enc->Dec, k-1), Y_par = Y . X / |X|; the keep counts: (1) pairs of the group in the box,
  (2) the Real centres at k-1 and k present and the Real displacement |X| > 0, (3) (2) and the Enc->Dec centres at k-1 and k present, (4) (2) and the Enc->Dec k-1 and one step k centres present = the pairs of the
  slope (design 7.2, added 2026-11-12 20:54:45 UTC: (2)-(4) count only pairs with |X| > 0); the pairs with the Real centres present and |X| = 0 and those with the four centres present and |X| = 0 are counted apart.
Values: s(M-in), s(M-out) (least-squares slope with an intercept, two-pass), rho = s(M-out) / s(M-in), gain(M-hi), gain(M-out) (sum Y_par / sum |X|), gamma = gain(M-out) / gain(M-hi), the 95 % interval
(2.5 and 97.5 percentile of the finite draws, linear interpolation) of rho and gamma from a.json["bootstrap"]["draws"] resamples of all episodes of the n3 split with the rule of ms_lib.weights written again,
the two-pass weighted slope and gain per draw, numerator and denominator from the same draw; for the blue M-out pairs the dropped pairs (Real centres present, not in the slope) and the kept pairs (in the slope):
their numbers, E1 (sum z1 / sum z1/copy) of both, the ratio of the two with its interval, the median r_b of both; the remaining fractions (4)/(2) of M-in and M-out. For the (range, size): the keep counts (1)-(3)
and the Real cloth step against n1 (the 99th percentile of the Real |X_c| of all pairs of the n1 split and the share of the cloth M-out pairs above it), the values of VA1c and VA1b (the Enc->Dec slope of the
M-out pairs of both objects, Y = c_recon(k) - c_recon(k-1), the Real-present fractions (2)/(1), the Enc->Dec remaining fractions (3)/(2) of M-out and of the blue M-in) and the count of VA6 (the blue M-out pairs
in the box of the n3 split, from the metadata alone; compared with ap.json's VA6 and with (1) of the blue M-out of the run-checkpoints of the range).
They are compared with the same entries of ap.json: counts equal, values and interval ends within 1e-9.
usage: python results/lab/cloth_action_ood/ap_recompute.py [--ap_json <ap.json>] [--parts_glob <glob>] [--data_root <A' data>] [--a0 <a0.json>] [--cases s0_e15:ind,a026a248_s2_e10:ind,mid4_s1_e15:a125,mid4_s2_e15:ind,mid4_s3_e14:a125]
       [--out <json>]   (the default cases are the five run-checkpoints of the Engineer's criteria: they cover the three ranges)
Exit code 0 when every compared value agrees, 1 otherwise.
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ao_recompute as R  # noqa: E402

ROOT = R.ROOT
KEYS = {"b": ("bx", "by"), "c": ("cx", "cy")}
GROUPS = ("in", "hi", "out")
NAN = float("nan")


def present(zx, zy, e, k):
    return bool(math.isfinite(zx[e, k]) and math.isfinite(zy[e, k]))


def pairs_of_split(meta, n_ep, size, arm):
    """the pairs (episode e, model step k = 2..12) of a split whose two balls are inside the position box in both frames -> (e, k, r_b, r), r = max(r_b, r_r)"""
    A_b, A_r = arm["A_b"], arm["A_r"]
    box = {ball: {ax: arm["position_box"][ball][ax] for ax in "xyz"} for ball in ("red", "blue")}
    y0, zr, zb = R.ball_start(size)
    for e, rec in enumerate(meta[:n_ep]):
        a = rec["actions"].numpy().astype(np.float64)
        x0 = float(rec["x0"])
        for k in range(2, 13):
            lo, hi = 5 * (k - 1), 5 * k
            db = [15.0 * sum(a[t, 4 + j] for t in range(lo, hi)) for j in range(3)]
            dr = [15.0 * sum(a[t, j] for t in range(lo, hi)) for j in range(3)]
            r_b, r_r = math.sqrt(sum(v * v for v in db)) / A_b, math.sqrt(sum(v * v for v in dr)) / A_r
            out_of_box = False
            for frame in (lo, hi):
                for ball, col, start in (("red", 0, (x0, y0, zr)), ("blue", 4, (x0, y0, zb))):
                    for j, ax in enumerate("xyz"):
                        pos = start[j] + 15.0 * sum(a[t, col + j] for t in range(frame))
                        if pos < box[ball][ax][0] or pos > box[ball][ax][1]:
                            out_of_box = True
            if not out_of_box:
                yield e, k, r_b, max(r_b, r_r)


def groups_of(v):
    return ["out"] if v > 1 else (["in", "hi"] if v > 0.6 else ["in"])


def split_names(z, size):
    splits = sorted({k.split("/")[0] for k in z.files if k.endswith("/kf") and k.split("/")[0].startswith(size + "_n")})
    return [s for s in splits if float(s.split("_n")[1]) > 1], [s for s in splits if float(s.split("_n")[1]) == 1]


def reference_counts(part, size, arm, data_root):
    """label-independent values from the reference part of the (range, size) that ap.json names: the keep counts (1)-(3) per object and group and the Real cloth step against n1"""
    import torch
    z = np.load(part)
    high, n1s = split_names(z, size)
    cnt = {(o, g): {"n1": 0, "n2": 0, "n3": 0, "nz": 0} for o in KEYS for g in GROUPS}
    enc = {o: ([], []) for o in KEYS}  # |X| and Y_par of the Enc->Dec row (Y = recon(k) - recon(k-1)) of the M-out pairs
    xn1 = []
    for sp in n1s:
        cx, cy = z[f"{sp}/cx/real"], z[f"{sp}/cy/real"]
        for e in range(len(z[f"{sp}/kf"])):
            for k in range(2, 13):
                if present(cx, cy, e, k) and present(cx, cy, e, k - 1):
                    xn1.append(math.hypot(cx[e, k] - cx[e, k - 1], cy[e, k] - cy[e, k - 1]))
    q = R.percentile(sorted(xn1), 99.0) if xn1 else NAN
    step_n = step_above = 0
    for sp in high:
        meta = torch.load(os.path.join(data_root, sp + "_test", "metadata.pt"), map_location="cpu", weights_only=True)
        for e, k, r_b, r in pairs_of_split(meta, len(z[f"{sp}/kf"]), size, arm):
            for o, v in (("b", r_b), ("c", r)):
                rx, ry = z[f"{sp}/{KEYS[o][0]}/real"], z[f"{sp}/{KEYS[o][1]}/real"]
                ex, ey = z[f"{sp}/{KEYS[o][0]}/recon"], z[f"{sp}/{KEYS[o][1]}/recon"]
                real_pres = present(rx, ry, e, k) and present(rx, ry, e, k - 1)
                real2 = real_pres and math.hypot(rx[e, k] - rx[e, k - 1], ry[e, k] - ry[e, k - 1]) > 0  # (2): the Real centres are present and |X| > 0
                enc2 = present(ex, ey, e, k) and present(ex, ey, e, k - 1)
                gs = groups_of(v)
                for g in gs:
                    cnt[(o, g)]["n1"] += 1
                    cnt[(o, g)]["n2"] += int(real2)
                    cnt[(o, g)]["n3"] += int(real2 and enc2)
                    cnt[(o, g)]["nz"] += int(real_pres and not real2)
                if "out" in gs and real2 and enc2:  # the Enc->Dec row: X from the Real centres, Y from the Enc->Dec centres
                    X = (rx[e, k] - rx[e, k - 1], ry[e, k] - ry[e, k - 1])
                    Y = (ex[e, k] - ex[e, k - 1], ey[e, k] - ey[e, k - 1])
                    xn = math.hypot(*X)
                    if xn > 0:
                        enc[o][0].append(xn)
                        enc[o][1].append((Y[0] * X[0] + Y[1] * X[1]) / xn)
                if o == "c" and "out" in gs and real2:
                    step_n += 1
                    step_above += int(math.hypot(rx[e, k] - rx[e, k - 1], ry[e, k] - ry[e, k - 1]) > q)
    return {"part": part, "counts": {o: {g: dict(cnt[(o, g)]) for g in GROUPS} for o in KEYS}, "real_cloth_step": {"n1_pairs": len(xn1), "n1_threshold_px": q, "cloth_M_out_pairs": step_n, "above_threshold": step_above},
            "enc_dec_s_M_out": {o: R.slope(enc[o][0], enc[o][1]) for o in KEYS}}


def va6_count(size, arm, data_root):
    """VA6: the pairs of the n3 split with r_b > 1 and both balls inside the position box, from the metadata alone (all episodes of the split)"""
    import torch
    meta = torch.load(os.path.join(data_root, f"{size}_n3_test", "metadata.pt"), map_location="cpu", weights_only=True)
    return sum(1 for e, k, r_b, r in pairs_of_split(meta, len(meta), size, arm) if r_b > 1), len(meta)


def one_case(label, size, parts_glob, data_root, a0, draws):
    import torch
    part = R.find_part(parts_glob, label)
    z = np.load(part)
    rng_name = "mid4" if label.startswith(R.EXISTING_ARMS_PREFIX) else "existing"
    arm = a0["arms"][rng_name]
    high, _ = split_names(z, size)
    n_eps = {}
    # counts and lists of the pairs: per object and group; (2) and (4) are those of this run-checkpoint (its own part)
    cnt = {(o, g): {"n1": 0, "n2": 0, "n3": 0, "n4": 0, "nz": 0, "n4z": 0} for o in KEYS for g in GROUPS}
    pairs = {(o, g): ([], [], []) for o in KEYS for g in GROUPS}  # |X|, Y_par, episode of the pairs of the slope
    drop, keep_b = {"z1": [], "cp": [], "ep": [], "rb": []}, {"z1": [], "cp": [], "ep": [], "rb": []}
    for sp in high:
        meta = torch.load(os.path.join(data_root, sp + "_test", "metadata.pt"), map_location="cpu", weights_only=True)
        n_ep = len(z[f"{sp}/kf"])
        n_eps[sp] = n_ep
        c = {o: {t: (z[f"{sp}/{KEYS[o][0]}/{t}"], z[f"{sp}/{KEYS[o][1]}/{t}"]) for t in ("real", "recon")} for o in KEYS}
        one = {o: (z[f"{sp}/{KEYS[o][0]}1/{label}"], z[f"{sp}/{KEYS[o][1]}1/{label}"]) for o in KEYS}
        z1, cp = z[f"{sp}/z1/{label}"], z[f"{sp}/z1/copy"]
        for e, k, r_b, r in pairs_of_split(meta, n_ep, size, arm):
            for o, v in (("b", r_b), ("c", r)):
                gs = groups_of(v)
                rx, ry = c[o]["real"]
                ex, ey = c[o]["recon"]
                px, py = one[o]
                real_pres = present(rx, ry, e, k) and present(rx, ry, e, k - 1)
                xn_r = math.hypot(rx[e, k] - rx[e, k - 1], ry[e, k] - ry[e, k - 1]) if real_pres else NAN
                real2 = real_pres and xn_r > 0  # (2): the Real centres are present and |X| > 0
                enc2 = present(ex, ey, e, k) and present(ex, ey, e, k - 1)
                pred_ok = present(ex, ey, e, k - 1) and present(px, py, e, k)
                four = real2 and pred_ok  # (4)
                xn = ypar = NAN
                if four:
                    X = (rx[e, k] - rx[e, k - 1], ry[e, k] - ry[e, k - 1])
                    Y = (px[e, k] - ex[e, k - 1], py[e, k] - ey[e, k - 1])
                    xn = xn_r
                    ypar = (Y[0] * X[0] + Y[1] * X[1]) / xn
                used = four and math.isfinite(ypar)
                for g in gs:
                    cc = cnt[(o, g)]
                    cc["n1"] += 1
                    cc["n2"] += int(real2)
                    cc["n3"] += int(real2 and enc2)
                    cc["n4"] += int(used)
                    cc["nz"] += int(real_pres and not real2)
                    cc["n4z"] += int(real_pres and not real2 and pred_ok)
                    if used:
                        pairs[(o, g)][0].append(xn)
                        pairs[(o, g)][1].append(ypar)
                        pairs[(o, g)][2].append(e)
                if o == "b" and "out" in gs and real2:  # the blue M-out pairs of (2): dropped (the Enc->Dec k-1 or the one step k centre is missing, so not in (4)) or kept (in (4))
                    tgt = keep_b if used else drop
                    tgt["z1"].append(float(z1[e, k]))
                    tgt["cp"].append(float(cp[e, k]))
                    tgt["ep"].append(e)
                    tgt["rb"].append(r_b)
    assert len(set(n_eps.values())) == 1, f"the high splits {n_eps} have different numbers of episodes"
    n_ep = next(iter(n_eps.values()))
    W = R.weights(n_ep, draws, size)
    res = {"part": part, "range_arm": rng_name, "high_splits": high, "episodes_resampled": n_eps, "draws": draws, "counts": {o: {g: dict(cnt[(o, g)]) for g in GROUPS} for o in KEYS}, "values": {}, "intervals": {}}
    for o in KEYS:
        xin, yin = pairs[(o, "in")][:2]
        xhi, yhi = pairs[(o, "hi")][:2]
        xout, yout = pairs[(o, "out")][:2]
        s_in, s_out = R.slope(xin, yin), R.slope(xout, yout)
        gain = lambda xs, ys: (sum(ys) / sum(xs)) if xs and sum(xs) != 0 else NAN
        v = {"s_in": s_in, "s_out": s_out, "rho": R.ratio(s_out, s_in), "gain_hi": gain(xhi, yhi), "gain_out": gain(xout, yout)}
        v["gamma"] = R.ratio(v["gain_out"], v["gain_hi"])
        res["values"][o] = v
        G = {g: tuple(np.asarray(t) for t in (pairs[(o, g)][0], pairs[(o, g)][1])) + (np.asarray(pairs[(o, g)][2], int),) for g in GROUPS}
        rho_d, gam_d = [], []
        for row in W:
            w = {g: row[G[g][2]] for g in GROUPS}
            s_i = R.wslope(G["in"][0], G["in"][1], w["in"])
            rho_d.append(R.ratio(R.wslope(G["out"][0], G["out"][1], w["out"]), s_i))
            gam_d.append(R.ratio(R.wgain(G["out"][0], G["out"][1], w["out"]), R.wgain(G["hi"][0], G["hi"][1], w["hi"])))
        for name, vals in (("rho", rho_d), ("gamma", gam_d)):
            lo_, hi_, nan_ = R.band(vals)
            res["intervals"][f"{name}_{o}"] = {"lo": lo_, "hi": hi_, "nan_draws": nan_, "row0_equals_point_estimate": bool((not math.isfinite(vals[0]) and not math.isfinite(v[name])) or abs(vals[0] - v[name]) <= 1e-12)}
    # the dropped and the kept blue M-out pairs
    e1 = lambda d: (sum(d["z1"]) / sum(d["cp"])) if d["cp"] and sum(d["cp"]) != 0 else NAN
    dz, dc, de = (np.asarray(drop[t]) for t in ("z1", "cp", "ep"))
    kz, kc_, ke = (np.asarray(keep_b[t]) for t in ("z1", "cp", "ep"))
    ratios = []
    for row in W:
        ed = R.ratio(float((row[de.astype(int)] * dz).sum()), float((row[de.astype(int)] * dc).sum())) if len(dz) else NAN
        ek = R.ratio(float((row[ke.astype(int)] * kz).sum()), float((row[ke.astype(int)] * kc_).sum())) if len(kz) else NAN
        ratios.append(R.ratio(ed, ek))
    lo_, hi_, nan_ = R.band(ratios)
    med = lambda xs: (float(np.median(xs)) if len(xs) else None)
    res["dropped_blue_pairs"] = {"dropped_pairs": len(dz), "kept_pairs": len(kz), "E1_dropped": e1(drop), "E1_kept": e1(keep_b), "E1_ratio": R.ratio(e1(drop), e1(keep_b)), "E1_ratio_lo": lo_, "E1_ratio_hi": hi_, "nan_draws": nan_,
                                 "r_b_median_dropped": med(drop["rb"]), "r_b_median_kept": med(keep_b["rb"])}
    return res


def diff(mine, theirs):
    if theirs is None or (isinstance(theirs, float) and not math.isfinite(theirs)):
        return 0.0 if (mine is None or not math.isfinite(mine)) else float("inf")
    if mine is None or not math.isfinite(mine):
        return float("inf")
    return abs(mine - theirs)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ap_json", default=f"{ROOT}/results/lab/cloth_action_ood/values/ap.json")
    ap.add_argument("--parts_glob", default=f"{ROOT}/runs/lab/cloth_action_ood_prime/eval/*.npz")
    ap.add_argument("--data_root", default=os.environ.get("DATASET_DIR", os.environ["DINO_WORK"] + "/data") + "/cloth_sim_action_ood_prime")
    ap.add_argument("--a0", default=f"{ROOT}/results/lab/cloth_action_ood/a0.json")
    ap.add_argument("--cases", default="s0_e15:ind,a026a248_s2_e10:ind,mid4_s1_e15:a125,mid4_s2_e15:ind,mid4_s3_e14:a125")
    ap.add_argument("--out", default=f"{ROOT}/results/lab/cloth_action_ood/values/recompute_ap.json")
    a = ap.parse_args()
    aj, a0 = json.load(open(a.ap_json)), json.load(open(a.a0))
    draws = int(aj["bootstrap"]["draws"])
    rc = {(e["label"], e["size"]): e for e in aj["run_checkpoints"]}
    res, ok = {"cases": {}, "ranges": {}, "tolerance": 1e-9}, True
    ranges_done = {}
    for case in a.cases.split(","):
        label, size = case.split(":")
        mine = one_case(label, size, a.parts_glob, a.data_root, a0, draws)
        e = rc[(label, size)]
        ref = aj["rows"][f"{e['range_arm']}/{size}"]
        ref_part = os.path.join(os.path.dirname(mine["part"]), ref["reference_part"])  # the part of the label-independent values (keep counts (1)-(3), Real cloth step)
        mine_ref = reference_counts(ref_part, size, a0["arms"][e["range_arm"]], a.data_root)
        ranges_done[(e["range_arm"], size)] = (mine_ref, ref, ref_part, [x for x in aj["run_checkpoints"] if x["range_arm"] == e["range_arm"] and x["size"] == size])
        diffs, count_eq = {}, {}
        for o, name in (("b", "blue"), ("c", "cloth")):
            m_, t_ = mine["values"][o], e[name]
            for key in ("s_in", "s_out", "rho", "gain_hi", "gain_out", "gamma"):
                diffs[f"{key}_{o}"] = diff(m_[key], t_[key]["value"])
            for key in ("rho", "gamma"):
                iv = mine["intervals"][f"{key}_{o}"]
                diffs[f"{key}_{o}_lo"], diffs[f"{key}_{o}_hi"] = diff(iv["lo"], t_[key]["lo"]), diff(iv["hi"], t_[key]["hi"])
                count_eq[f"nan_draws_{key}_{o}"] = iv["nan_draws"] == t_[key]["nan_draws"]
            for g in GROUPS:  # keep counts: (1)-(3) of the reference part, (2) and (4) of the run-checkpoint
                c, cr, kl, kr = mine["counts"][o][g], mine_ref["counts"][o][g], e["keep_counts"][name][g], ref["keep_counts_reference"][name][g]
                count_eq[f"{o}_{g}_n1"] = c["n1"] == kl["n1_in_the_box"]
                count_eq[f"{o}_{g}_n2"] = c["n2"] == kl["n2_real_centres"]
                count_eq[f"{o}_{g}_n3"] = c["n3"] == kl["n3_real_and_enc_dec"]
                count_eq[f"{o}_{g}_n4"] = c["n4"] == kl["n4_in_the_slope"]
                count_eq[f"{o}_{g}_zero_x_counts"] = (c["nz"], c["n4z"]) == (kl["n2_excluded_zero_x"], kl["n4_present_with_zero_x"])
                count_eq[f"{o}_{g}_reference_n1_n2_n3_zero_x"] = (cr["n1"], cr["n2"], cr["n3"], cr["nz"]) == (kr["n1_in_the_box"], kr["n2_real_centres"], kr["n3_real_and_enc_dec"], kr["n2_excluded_zero_x"])
        d_, t = mine["dropped_blue_pairs"], e["dropped_blue_pairs"]
        count_eq["dropped_pairs"], count_eq["kept_pairs"] = d_["dropped_pairs"] == t["dropped_pairs"], d_["kept_pairs"] == t["kept_pairs"]
        diffs["E1_ratio"], diffs["E1_ratio_lo"], diffs["E1_ratio_hi"] = diff(d_["E1_ratio"], t["E1_ratio_dropped_over_kept"]["value"]), diff(d_["E1_ratio_lo"], t["E1_ratio_dropped_over_kept"]["lo"]), diff(d_["E1_ratio_hi"], t["E1_ratio_dropped_over_kept"]["hi"])
        count_eq["nan_draws_E1_ratio"] = d_["nan_draws"] == t["E1_ratio_dropped_over_kept"]["nan_draws"]
        diffs["r_b_median_dropped"], diffs["r_b_median_kept"] = diff(d_["r_b_median_dropped"], t["r_b_median_dropped"]), diff(d_["r_b_median_kept"], t["r_b_median_kept"])
        rs = ref["real_cloth_step_vs_n1"]
        ms = mine_ref["real_cloth_step"]
        diffs["real_cloth_step_threshold"] = diff(ms["n1_threshold_px"], rs["n1_threshold_px"])
        count_eq["real_cloth_step_n1_pairs"], count_eq["real_cloth_step_cloth_M_out_pairs"], count_eq["real_cloth_step_above"] = ms["n1_pairs"] == rs["n1_pairs"], ms["cloth_M_out_pairs"] == rs["cloth_M_out_pairs"], ms["above_threshold"] == rs["above_threshold"]
        count_eq["draws_recorded"] = mine["draws"] == e["bootstrap"]["draws"] == aj["bootstrap"]["draws"]
        count_eq["episodes_recorded"] = all(mine["episodes_resampled"][sp] == aj["bootstrap"]["episodes_resampled"][size][sp] for sp in mine["high_splits"]) and sorted(mine["episodes_resampled"].values())[0] == e["bootstrap"]["episodes_resampled_high"]
        case_ok = bool(all(v <= 1e-9 for v in diffs.values()) and all(count_eq.values()))
        ok &= case_ok
        res["cases"][case] = {"recomputed": mine, "abs_diff": diffs, "counts_equal": count_eq, "pass": case_ok}
        show = lambda v: "undefined" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.6f}"
        iv = mine["intervals"]
        print(f"{'PASS' if case_ok else 'FAIL'}  {case}: rho_c {show(mine['values']['c']['rho'])} [{show(iv['rho_c']['lo'])}, {show(iv['rho_c']['hi'])}] vs {show(e['cloth']['rho']['value'])} [{show(e['cloth']['rho']['lo'])}, {show(e['cloth']['rho']['hi'])}]; "
              f"rho_b {show(mine['values']['b']['rho'])} vs {show(e['blue']['rho']['value'])}; cloth M-out (1)/(2)/(4) {mine['counts']['c']['out']['n1']}/{mine['counts']['c']['out']['n2']}/{mine['counts']['c']['out']['n4']}; "
              f"blue dropped/kept {d_['dropped_pairs']}/{d_['kept_pairs']}, E1 ratio {show(d_['E1_ratio'])}; max |diff| {max(diffs.values()):.3g}; counts equal {all(count_eq.values())} ({len(count_eq)} counts)", flush=True)
        bad = [k for k, v in count_eq.items() if not v] + [k for k, v in diffs.items() if v > 1e-9]
        if bad:
            print("   differs:", bad[:12])
    # the values of VA1c and VA1b and the count of VA6 per (range, size) of the cases
    for (rng_name, size), (mine_ref, ref, ref_part, entries) in sorted(ranges_done.items()):
        key = f"{rng_name}/{size}"
        c = mine_ref["counts"]
        mv = {"VA1c": {"s_c_M_out_enc_dec": mine_ref["enc_dec_s_M_out"]["c"], "real_present_fraction_M_out": R.ratio(c["c"]["out"]["n2"], c["c"]["out"]["n1"]), "enc_dec_remaining_fraction_M_out": R.ratio(c["c"]["out"]["n3"], c["c"]["out"]["n2"])},
              "VA1b": {"s_b_M_out_enc_dec": mine_ref["enc_dec_s_M_out"]["b"], "real_present_fraction_M_out": R.ratio(c["b"]["out"]["n2"], c["b"]["out"]["n1"]), "enc_dec_remaining_fraction_M_out": R.ratio(c["b"]["out"]["n3"], c["b"]["out"]["n2"]),
                       "enc_dec_remaining_fraction_M_in": R.ratio(c["b"]["in"]["n3"], c["b"]["in"]["n2"])}}
        mv["VA1b"]["M_in_minus_M_out"] = mv["VA1b"]["enc_dec_remaining_fraction_M_in"] - mv["VA1b"]["enc_dec_remaining_fraction_M_out"]
        theirs = {"VA1c": aj["checks"]["VA1c"][key], "VA1b": aj["checks"]["VA1b"][key]}
        rdiffs = {f"{chk}_{f}": diff(v, theirs[chk][f]) for chk, vals in mv.items() for f, v in vals.items()}
        n_va6, n_ep = va6_count(size, a0["arms"][rng_name], a.data_root)
        va6_json = ((aj["checks"].get("VA6") or {}).get("cases") or {}).get(f"{rng_name}/{size}_n3_test")
        eq = {"enc_dec_part_is_the_reference_part_of_ap_json": os.path.basename(ref_part) == theirs["VA1c"]["reference_part"] == theirs["VA1b"]["reference_part"],
              "va6_count_equals_blue_M_out_n1_of_every_run_checkpoint_of_the_range": all(x["keep_counts"]["blue"]["out"]["n1_in_the_box"] == n_va6 for x in entries)}
        if va6_json is not None:
            eq["va6_count_equals_ap_json_va6"] = n_va6 == va6_json["blue_M_out_pairs_in_the_box"]
        range_ok = bool(all(v <= 1e-9 for v in rdiffs.values()) and all(eq.values()))
        ok &= range_ok
        res["ranges"][key] = {"reference_part": os.path.basename(ref_part), "recomputed": mv, "va6_count": n_va6, "va6_episodes": n_ep, "abs_diff": rdiffs, "counts_equal": eq, "pass": range_ok}
        print(f"{'PASS' if range_ok else 'FAIL'}  range {key}: VA1c s_c(M-out) {mv['VA1c']['s_c_M_out_enc_dec']:.6f}, (2)/(1) {mv['VA1c']['real_present_fraction_M_out']:.6f}, (3)/(2) {mv['VA1c']['enc_dec_remaining_fraction_M_out']:.6f}; "
              f"VA1b s_b(M-out) {mv['VA1b']['s_b_M_out_enc_dec']:.6f}, (2)/(1) {mv['VA1b']['real_present_fraction_M_out']:.6f}, M-in - M-out {mv['VA1b']['M_in_minus_M_out']:.6f}; VA6 count {n_va6} of {n_ep} episodes; max |diff| {max(rdiffs.values()):.3g}; counts equal {all(eq.values())}", flush=True)
    res["pass"] = bool(ok)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1, default=str)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
