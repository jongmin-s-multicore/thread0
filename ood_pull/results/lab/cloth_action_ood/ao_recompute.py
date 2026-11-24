"""Independent recomputation of some values of a.json (Engineer's criteria "A3: independent recomputation", design 20261112_cloth_action_ood 7 and 9). Plain python loops over the pairs; it does not
import analyze_a.py or ao_lib.py (it reads the npz of the evaluation, the metadata.pt of the new splits and the ranges of a0.json, and uses cloth_env.ball_start of thread0 for the start of the balls).

For each case label:size it rebuilds, from the high splits (k > 1) of the size, the pairs (episode e, model step k = 2..12):
  d_b, d_r = 15 x the sum of the executed actions of the 5 env steps 5(k-1)..5k-1 (blue: columns 4-6, red: 0-2), r_b = |d_b| / A_b, r_r = |d_r| / A_r (A from a0.json of the range arm: existing for ind-only labels
  (the first four arms), mid4 for labels that start with mid4), ball positions in the frames 5(k-1) and 5k (start + 15 x cumulative action; start = ball_start(size) with the stored x0),
  position out = a coordinate outside the box of a0.json in one of the two frames; M-in: r_b <= 1 and position in, M-hi: 0.6 < r_b <= 1 and position in, M-out: r_b > 1 and position in;
  X = blue centre(real, k) - (real, k-1), Y = blue centre(one step, k) - blue centre(Enc->Dec, k-1) (px; pairs with a missing centre or |X| = 0 are left out), Y_par = Y . X / |X|.
Values: the number of used pairs per group, s_b(M-in), s_b(M-out) (least-squares slope of Y_par on |X| with an intercept, two-pass formula), rho_b = s_b(M-out) / s_b(M-in),
gain_b(M-hi), gain_b(M-out) (sum Y_par / sum |X|) and gamma_b = gain_b(M-out) / gain_b(M-hi). The M-out pairs are also split into clipped pairs (a blue step among the five env steps of the pair
differs from the commanded step in metadata.pt by more than 1e-9) and unclipped pairs: pairs, rho_b and gamma_b of both. They are compared with the same entries of a.json: counts must be equal,
values within 1e-9. M-in, M-hi and M-out are the pairs of the splits with k > 1 (n3); the number of episodes of a split is that of the npz.
Intervals (Engineer, design 7): the 95 % interval (2.5 and 97.5 percentile of the finite draws, linear interpolation) of rho_b, gamma_b, and of rho_b and gamma_b of the clipped and the unclipped M-out pairs,
from a.json["bootstrap"]["draws"] resamples (2,000) of all episodes of the n3 split with replacement; the pairs of an episode get the weight of the episode. The weights are written here again from the rule of
ms_lib.weights (numpy default_rng([0, index of the size in ms_lib.SIZES, draws]); row 0 ones, rows 1.. multinomial(n, 1/n) counts; one row per draw, the same row for the numerator and the denominator of a
ratio). Per draw the slope and the gain are the weighted least squares of the pairs (a two-pass formula on the pairs, not the sums of per-episode statistics of the analysis). lo, hi and the number of
non-finite draws are compared with a.json (1e-9, counts equal), as are the number of resampled episodes and the number of draws that a.json records.

usage: python results/lab/cloth_action_ood/ao_recompute.py [--a_json <a.json>] [--parts_glob <glob>] [--data_root <new data>] [--a0 <a0.json>] [--cases s0_e15:ind,mid4_s1_e15:a125] [--out <json>]
Exit code 0 when every compared value agrees, 1 otherwise.
"""
import argparse
import glob
import json
import math
import os
import sys
import types

import numpy as np

ROOT = os.environ["DINO_WORK"]
EXISTING_ARMS_PREFIX = ("mid4",)


def ball_start(size):
    sys.modules.setdefault("pyflex", types.ModuleType("pyflex"))
    sys.path.insert(0, f"{ROOT}/thread0/repro/cloth_sim")
    sys.dont_write_bytecode = True
    import cloth_env
    return cloth_env.ball_start(size)


def find_part(parts_glob, label):
    for p in sorted(glob.glob(parts_glob)):
        z = np.load(p)
        if label in json.loads(str(z["meta"]))["models"]:
            return p
    raise SystemExit(f"label {label} is in none of {parts_glob}")


def slope(xs, ys):
    n = len(xs)
    if n < 3:
        return float("nan")
    xm, ym = sum(xs) / n, sum(ys) / n
    sxx = sum((x - xm) ** 2 for x in xs)
    return sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / sxx if sxx > 0 else float("nan")


SIZES = ["a026", "a040", "a060", "a080", "ind", "a125", "a160", "a200", "a248"]  # the order of ms_lib.SIZES: the index of the size is a part of the generator key
BOOT_SEED = 0
NAN = float("nan")


def weights(n, draws, size):
    """(draws + 1, n): row 0 ones, rows 1.. counts of a resample of the n episodes with replacement"""
    rng = np.random.default_rng([BOOT_SEED, SIZES.index(size), draws])
    W = np.ones((draws + 1, n))
    W[1:] = rng.multinomial(n, np.full(n, 1.0 / n), size=draws)
    return W


def wslope(x, y, w):
    """weighted least-squares slope of y on x with an intercept (two-pass), pair weights w"""
    sw = float(w.sum())
    if not sw > 0:
        return NAN
    xm, ym = float((w * x).sum()) / sw, float((w * y).sum()) / sw
    sxx = float((w * (x - xm) ** 2).sum())
    return float((w * (x - xm) * (y - ym)).sum()) / sxx if sxx > 0 else NAN


def wgain(x, y, w):
    sx = float((w * x).sum())
    return float((w * y).sum()) / sx if sx != 0 else NAN


def ratio(a, b):
    return a / b if (math.isfinite(a) and math.isfinite(b) and b != 0) else NAN


def percentile(sorted_v, q):
    """linear interpolation between the order statistics (the default of numpy.percentile)"""
    pos = q / 100.0 * (len(sorted_v) - 1)
    i = int(math.floor(pos))
    j = min(i + 1, len(sorted_v) - 1)
    return sorted_v[i] + (sorted_v[j] - sorted_v[i]) * (pos - i)


def band(vals):
    """(lo, hi, number of non-finite draws) of a list of values per row of W (row 0 is the data and not a draw)"""
    d = sorted(v for v in vals[1:] if math.isfinite(v))
    return (percentile(d, 2.5), percentile(d, 97.5), len(vals) - 1 - len(d)) if d else (NAN, NAN, len(vals) - 1)


def draw_values(groups, W):
    """rho_b, gamma_b and the clipped / unclipped ones for every row of W (the same row for numerator and denominator)"""
    G = {g: (np.asarray(v[0], float), np.asarray(v[1], float), np.asarray(v[2], int)) for g, v in groups.items()}
    vals = {k: [] for k in ("rho_b", "gamma_b", "rho_b_clipped", "rho_b_unclipped", "gamma_b_clipped", "gamma_b_unclipped")}
    for row in W:
        w = {g: row[G[g][2]] for g in G}
        s_in = wslope(G["in"][0], G["in"][1], w["in"])
        g_hi = wgain(G["hi"][0], G["hi"][1], w["hi"])
        vals["rho_b"].append(ratio(wslope(G["out"][0], G["out"][1], w["out"]), s_in))
        vals["gamma_b"].append(ratio(wgain(G["out"][0], G["out"][1], w["out"]), g_hi))
        for name in ("clipped", "unclipped"):
            g = "out_" + name
            vals["rho_b_" + name].append(ratio(wslope(G[g][0], G[g][1], w[g]), s_in))
            vals["gamma_b_" + name].append(ratio(wgain(G[g][0], G[g][1], w[g]), g_hi))
    return vals


def one_case(label, size, parts_glob, data_root, a0, draws):
    import torch
    part = find_part(parts_glob, label)
    z = np.load(part)
    rng_name = "mid4" if label.startswith(EXISTING_ARMS_PREFIX) else "existing"
    arm = a0["arms"][rng_name]
    A_b, A_r = arm["A_b"], arm["A_r"]
    box = {ball: {ax: arm["position_box"][ball][ax] for ax in "xyz"} for ball in ("red", "blue")}
    y0, zr, zb = ball_start(size)
    splits = sorted({k.split("/")[0] for k in z.files if k.endswith("/kf") and k.split("/")[0].startswith(size + "_n")})
    high = [s for s in splits if float(s.split("_n")[1]) > 1]
    groups = {"in": ([], [], []), "hi": ([], [], []), "out": ([], [], []), "out_clipped": ([], [], []), "out_unclipped": ([], [], [])}  # |X|, Y_par, episode index of every pair
    n_eps = {}
    for sp in high:
        meta = torch.load(os.path.join(data_root, sp + "_test", "metadata.pt"), map_location="cpu", weights_only=True)
        bx, by = z[f"{sp}/bx/real"], z[f"{sp}/by/real"]
        rx, ry = z[f"{sp}/bx/recon"], z[f"{sp}/by/recon"]
        px, py = z[f"{sp}/bx1/{label}"], z[f"{sp}/by1/{label}"]
        n_ep = len(z[f"{sp}/kf"])  # the evaluation may cover the first N episodes only
        n_eps[sp] = n_ep
        for e, rec in enumerate(meta[:n_ep]):
            a = rec["actions"].numpy().astype(np.float64)
            cmd = np.asarray(rec["commanded_actions"], np.float64) if "commanded_actions" in rec else None  # the splits of cloth_sim have no commanded steps
            x0 = float(rec["x0"])
            for k in range(2, 13):
                lo, hi = 5 * (k - 1), 5 * k
                db = [15.0 * sum(a[t, 4 + j] for t in range(lo, hi)) for j in range(3)]
                dr = [15.0 * sum(a[t, j] for t in range(lo, hi)) for j in range(3)]
                r_b = math.sqrt(sum(v * v for v in db)) / A_b
                out_of_box = False
                for frame in (lo, hi):
                    for ball, col, start in (("red", 0, (x0, y0, zr)), ("blue", 4, (x0, y0, zb))):
                        for j, ax in enumerate("xyz"):
                            pos = start[j] + 15.0 * sum(a[t, col + j] for t in range(frame))
                            if pos < box[ball][ax][0] or pos > box[ball][ax][1]:
                                out_of_box = True
                if out_of_box:
                    continue
                if r_b > 1:
                    gs = ["out"]
                    if cmd is not None:
                        gs.append("out_clipped" if any(abs(a[t, 4 + j] - cmd[t, 4 + j]) > 1e-9 for t in range(lo, hi) for j in range(3)) else "out_unclipped")
                elif r_b > 0.6:
                    gs = ["in", "hi"]
                else:
                    gs = ["in"]
                cx = [bx[e, k], bx[e, k - 1], px[e, k], rx[e, k - 1]]
                cy = [by[e, k], by[e, k - 1], py[e, k], ry[e, k - 1]]
                if not all(math.isfinite(v) for v in cx + cy):
                    continue
                X = (bx[e, k] - bx[e, k - 1], by[e, k] - by[e, k - 1])
                Y = (px[e, k] - rx[e, k - 1], py[e, k] - ry[e, k - 1])
                xn = math.hypot(*X)
                if xn == 0:
                    continue
                ypar = (Y[0] * X[0] + Y[1] * X[1]) / xn
                for gname in gs:
                    groups[gname][0].append(xn)
                    groups[gname][1].append(ypar)
                    groups[gname][2].append(e)
    out = {"part": part, "range_arm": rng_name, "high_splits": high, "n": {g: len(v[0]) for g, v in groups.items()}, "episodes_resampled": n_eps, "draws": draws}
    s_in, s_out = slope(groups["in"][0], groups["in"][1]), slope(groups["out"][0], groups["out"][1])
    gain = lambda g: sum(groups[g][1]) / sum(groups[g][0]) if groups[g][0] else float("nan")
    out.update({"s_b_in": s_in, "s_b_out": s_out, "rho_b": s_out / s_in if s_in else float("nan"), "gain_b_hi": gain("hi"), "gain_b_out": gain("out")})
    out["gamma_b"] = out["gain_b_out"] / out["gain_b_hi"] if out["gain_b_hi"] else float("nan")
    for name in ("clipped", "unclipped"):
        sn = slope(groups["out_" + name][0], groups["out_" + name][1])
        out[f"rho_b_{name}"] = sn / s_in if s_in else float("nan")
        out[f"gamma_b_{name}"] = gain("out_" + name) / out["gain_b_hi"] if out["gain_b_hi"] else float("nan")
    # intervals: all episodes of the n3 split are resampled; the high splits of a size have the same episodes
    assert len(set(n_eps.values())) == 1, f"the high splits {n_eps} have different numbers of episodes"
    n_ep = next(iter(n_eps.values()))
    W = weights(n_ep, draws, size)
    vals = draw_values(groups, W)
    out["nan_draws"] = {}
    out["row0_equals_point_estimate"] = {}
    for name, v in vals.items():
        out[name + "_lo"], out[name + "_hi"], out["nan_draws"][name] = band(v)
        out["row0_equals_point_estimate"][name] = bool((not math.isfinite(v[0]) and not math.isfinite(out[name])) or abs(v[0] - out[name]) <= 1e-12)
    try:  # the rule written here is the one of ms_lib.weights (a check of this file, not a value of the comparison)
        sys.path.insert(0, f"{ROOT}/results/lab/cloth_multisize")
        import ms_lib
        out["weights_equal_ms_lib"] = bool(np.array_equal(W, ms_lib.weights(n_ep, draws, size)))
    except Exception as ex:  # noqa: BLE001
        out["weights_equal_ms_lib"] = f"not checked: {type(ex).__name__}"
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--a_json", default=f"{ROOT}/results/lab/cloth_action_ood/values/a.json")
    ap.add_argument("--parts_glob", default=f"{ROOT}/runs/lab/cloth_action_ood/eval/*.npz")
    ap.add_argument("--data_root", default=os.environ.get("DATASET_DIR", os.environ["DINO_WORK"] + "/data") + "/cloth_sim_action_ood")
    ap.add_argument("--a0", default=f"{ROOT}/results/lab/cloth_action_ood/a0.json")
    ap.add_argument("--cases", default="s0_e15:ind,mid4_s1_e15:a125")
    ap.add_argument("--out", default=f"{ROOT}/results/lab/cloth_action_ood/recompute.json")
    a = ap.parse_args()
    aj, a0 = json.load(open(a.a_json)), json.load(open(a.a0))
    draws = int(aj["bootstrap"]["draws"])
    rc = {(e["label"], e["size"]): e for e in aj["run_checkpoints"]}
    res, ok = {"cases": {}, "tolerance": 1e-9}, True
    for case in a.cases.split(","):
        label, size = case.split(":")
        mine = one_case(label, size, a.parts_glob, a.data_root, a0, draws)
        e = rc[(label, size)]
        b = e["blue"]
        theirs = {"s_b_in": b["s_in"]["value"], "s_b_out": b["s_out"]["value"], "rho_b": b["rho"]["value"], "gain_b_hi": b["gain_hi"]["value"], "gain_b_out": b["gain_out"]["value"], "gamma_b": b["gamma"]["value"]}
        counts = {"in": b["used_pairs"]["in"], "hi": b["used_pairs"]["hi"], "out": b["used_pairs"]["out"]}
        theirs.update({"rho_b_lo": b["rho"]["lo"], "rho_b_hi": b["rho"]["hi"], "gamma_b_lo": b["gamma"]["lo"], "gamma_b_hi": b["gamma"]["hi"]})
        nan_theirs = {"rho_b": b["rho"]["nan_draws"], "gamma_b": b["gamma"]["nan_draws"]}
        cs = b.get("clipped_split")
        if cs:
            for name in ("clipped", "unclipped"):
                theirs[f"rho_b_{name}"], theirs[f"gamma_b_{name}"] = cs[name]["rho"]["value"], cs[name]["gamma"]["value"]
                counts["out_" + name] = cs[name]["used_pairs"]
                for q in ("rho", "gamma"):
                    theirs[f"{q}_b_{name}_lo"], theirs[f"{q}_b_{name}_hi"] = cs[name][q]["lo"], cs[name][q]["hi"]
                    nan_theirs[f"{q}_b_{name}"] = cs[name][q]["nan_draws"]
        else:  # an a.json without the clipped split (no commanded steps in the data): those two groups are not compared
            mine = {k: v for k, v in mine.items() if "clipped" not in k}
            mine["n"] = {k: v for k, v in mine["n"].items() if "clipped" not in k}
            mine["nan_draws"] = {k: v for k, v in mine["nan_draws"].items() if "clipped" not in k}
        # the resampling that a.json records: draws and the number of episodes
        rec = {"draws": mine["draws"] == e["bootstrap"]["draws"] == aj["bootstrap"]["draws"], "episodes": all(mine["episodes_resampled"][sp] == aj["bootstrap"]["episodes_resampled"][size][sp] for sp in mine["high_splits"])
               and sorted(mine["episodes_resampled"].values())[0] == e["bootstrap"]["episodes_resampled_high"]}
        diffs = {k: (abs(mine[k] - theirs[k]) if theirs[k] is not None and math.isfinite(mine[k]) else (0.0 if theirs[k] is None and not math.isfinite(mine[k]) else float("inf"))) for k in theirs}
        # the "in" group of the analysis holds M-hi pairs too (M-hi is a part of r_b <= 1): the counts are compared as they are defined there
        nan_equal = mine["nan_draws"] == nan_theirs
        case_ok = bool(mine["n"] == counts and all(d <= 1e-9 for d in diffs.values()) and nan_equal and all(rec.values()))
        ok &= case_ok
        res["cases"][case] = {"recomputed": mine, "a_json": theirs, "a_json_counts": counts, "a_json_nan_draws": nan_theirs, "abs_diff": diffs, "counts_equal": mine["n"] == counts, "nan_draws_equal": nan_equal,
                              "a_json_records_bootstrap_as_used": rec, "pass": case_ok}
        show = lambda v: "undefined" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.6f}"
        print(f"{'PASS' if case_ok else 'FAIL'}  {case}: counts {mine['n']} vs {counts}; max |diff| {max(diffs.values()):.3g}; rho_b {show(mine['rho_b'])} [{show(mine['rho_b_lo'])}, {show(mine['rho_b_hi'])}] vs {show(theirs['rho_b'])} "
              f"[{show(theirs['rho_b_lo'])}, {show(theirs['rho_b_hi'])}]; gamma_b {show(mine['gamma_b'])} [{show(mine['gamma_b_lo'])}, {show(mine['gamma_b_hi'])}] vs {show(theirs['gamma_b'])} [{show(theirs['gamma_b_lo'])}, {show(theirs['gamma_b_hi'])}]; "
              f"draws {draws}, episodes {mine['episodes_resampled']}, nan draws equal {nan_equal}, recorded bootstrap equal {all(rec.values())}, weights = ms_lib {mine['weights_equal_ms_lib']}")
    res["pass"] = bool(ok)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1, default=str)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
