"""A0 of the action-OOD test (design results/lab/design/20261112_cloth_action_ood/design.md 6, 8, 9.1, 10; request CA2). CPU only, no simulator, no GPU.

A0a  training ranges and the choice of the noise scale k.
     Arms (design 6): "existing" = the 1,800 training episodes of ind_train (the slim file's train_names; all four existing arms), "mid4" = the 3,800 training episodes of a060, a080, a125,
     a160 (episode number mod 40 in 0..18, 950 per split; the list is the one of the Stage 1 training and is compared with its split json). Per arm: A_b, A_r (the largest |displacement| of
     the blue / red ball over the 5 env steps of a training window, world units), the position box (see ao_lib.py), counts.
     For k in 1, 1.5, 2, 2.5, 3, 4 and the sizes ind (arm existing) and a125 (arm mid4): 2,000 episodes from actions_ood.py (same seeds for every k; x0 and noise draws as in gen_dataset_ood.py,
     seeds 40,000,000 / 41,000,000 + i, not used for data) -> M-out fraction (r_b > 1 over the pairs k = 2..12), the fraction of moving env steps (steps 3..63) changed by the limits,
     the fraction of the 13 frames (0, 5, ..., 60) with a ball outside the position box; the pass of the two conditions of 9.1 (M-out >= 0.10, frames outside the box <= 0.10, both sizes; since the
     design of 2026-11-12 18:03:22 UTC the share of clipped env steps is a value and not a condition) and the choice of k by the rule of 9.1 (every k that passes). The M-out pairs in the box are split
     into clipped pairs (a blue step among the five env steps of the pair was changed by the workspace limits or the sphere rule) and unclipped pairs (counts per 200 episodes).
A0b  s_b(M-in), s_c(M-in) of the 24 run-checkpoints of Stage 0 (ind_test, existing arms, r_b from the metadata of ind_test and the existing arm's A_b) and N_s = max - min.
     Extra rows (not in N_s): the four mid4 run-checkpoints of Stage 2 on ind and a125 with the mid4 range, the reference values of VA2 for the mid4 labels.

No verdict is written: the json holds numbers, the comparison with the conditions, and the arithmetic of the choice rule. Output: results/lab/cloth_action_ood/a0.json (and a0_tables.md).
usage (training env, cwd anywhere): python results/lab/cloth_action_ood/a0.py [--out a0.json] [--n 2000] [--selftest]
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ao_lib as L  # noqa: E402

KS_A0 = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
SIZES_A0 = {"ind": "existing", "a125": "mid4"}  # size -> the arm whose range is used
A0_SEED = {"ind": 40_000_000, "a125": 41_000_000}
CANDIDATES = [1.5, 2.0, 2.5, 3.0, 4.0]
STAGE0_PARTS = sorted(p for p in glob.glob(f"{L.ROOT}/runs/lab/cloth_multisize/stage0/eval/part_*.npz"))
STAGE2_PART = f"{L.ROOT}/runs/lab/cloth_multisize/stage2/eval/part_mid4.npz"
STAGE1_SPLIT = f"{L.ROOT}/runs/lab/cloth_multisize/train/mid4_s12/out/train_cloth_sim_h1f5_mid4_split.json"


def training_arms():
    """-> {arm: {"train": [dicts], "range": ao_lib.arm_range, "info": ...}}"""
    import torch
    S = torch.load(L.SLIM, map_location="cpu", weights_only=False)
    ind = L.load_split(L.OLD_DATA, "ind_train")
    by = {n: i for i, n in enumerate(ind["names"])}
    existing = [L.subset(ind, [by[n] for n in S["train_names"]])]
    mid4, per, rem, names = [], {}, {}, {}
    for sp in L.MID4_SPLITS:
        d = L.load_split(L.OLD_DATA, sp)
        m, rs = L.MID4_RULE[3:].split("=")
        keep = [i for i, n in enumerate(d["names"]) if L.episode_number(n) % int(m) in {int(r) for r in rs.split(".")}]
        mid4.append(L.subset(d, keep))
        per[sp] = len(keep)
        rem[sp] = sorted({L.episode_number(d["names"][i]) % int(m) for i in keep})
        names[sp] = [d["names"][i] for i in keep]
    info = {"existing": {"split": "ind_train", "source": "train_names of the slim file " + L.SLIM, "n_episodes": len(S["train_names"])},
            "mid4": {"rule": L.MID4_RULE, "per_split": per, "remainders": rem, "n_episodes": sum(per.values())}}
    if os.path.exists(STAGE1_SPLIT):
        rec = json.load(open(STAGE1_SPLIT))["splits"]
        info["mid4"]["list_equals_stage1_split_json"] = bool(all(rec[sp]["train"] == names[sp] for sp in L.MID4_SPLITS))
        info["mid4"]["stage1_split_json"] = STAGE1_SPLIT
    else:
        info["mid4"]["list_equals_stage1_split_json"] = None
    info["existing"]["names_equal_train_names"] = bool(set(existing[0]["names"]) == set(S["train_names"]) and len(existing[0]["names"]) == len(S["train_names"]))
    out = {}
    for arm, train in (("existing", existing), ("mid4", mid4)):
        out[arm] = {"train": train, "range": L.arm_range(train), "info": info[arm]}
    return out


def sample_episodes(size, k, n):
    """n episodes of the new sampler: actions (n, 64, 8) float32 (the executed steps), stored x0 (5 decimals, as the generator stores it), clipped (n, 64) bool, commanded (n, 64, 8) float32"""
    actions, O, cloth_env = L.cloth_modules()
    a, x0s, cl, cmd = [], [], [], []
    for i in range(n):
        rng = np.random.default_rng(A0_SEED[size] + i)
        x0 = float(rng.uniform(*cloth_env.SIZES[size]["x0"]))
        parts = O.sample_parts(rng, k, *cloth_env.ball_start(size), x0=x0)
        a.append(parts["actions"])
        cmd.append(parts["commanded"])
        x0s.append(round(x0, 5))
        cl.append(O.clipped_steps(parts))
    return np.stack(a), np.array(x0s), np.stack(cl), np.stack(cmd)


def se_of(per_episode):
    return float(np.std(per_episode, ddof=1) / np.sqrt(len(per_episode)))


def a0a(arms, n):
    cloth_env = L.cloth_modules()[2]
    res = {}
    for size, arm in SIZES_A0.items():
        rng = arms[arm]["range"]
        res[size] = {"arm": arm, "per_k": {}}
        for k in KS_A0:
            a, x0, clipped, cmd = sample_episodes(size, k, n)
            row = {"k": k, "n_episodes": n}
            for use, tag in (("A", "windows"), ("A_aligned", "aligned")):
                g = L.pair_groups(a, x0, size, rng, use, commanded=cmd)
                v = {"m_out_fraction": float((g["r_b"] > 1).mean()), "m_out_fraction_se": se_of((g["r_b"] > 1).mean(1)),
                     "m_out_in_box_fraction": float(g["b_out"].mean()), "m_hi_in_box_fraction": float(g["b_hi"].mean()),
                     "m_out_red_fraction": float((g["r_r"] > 1).mean()), "cloth_r_out_fraction": float((g["r"] > 1).mean())}
                if tag == "windows":
                    pos_all = L.ball_paths(a, L.starts_of(cloth_env, size, x0))
                    lo, hi = rng["box"][..., 0], rng["box"][..., 1]
                    out65 = ((pos_all < lo) | (pos_all > hi)).any(axis=(-1, -2))
                    v.update({"out_of_box_frame_fraction": float(g["frame_out"].mean()), "out_of_box_frame_fraction_se": se_of(g["frame_out"].mean(1)),
                              "out_of_box_frame_fraction_all65": float(out65.mean()), "position_out_pair_fraction": float(g["pos_out"].mean()),
                              "r_b_quantiles": {str(q): float(np.quantile(g["r_b"], q)) for q in (0.5, 0.9, 0.99)},
                              "r_b_bins": {"<=0.6": float((g["r_b"] <= 0.6).mean()), "0.6-1": float(((g["r_b"] > 0.6) & (g["r_b"] <= 1)).mean()), "1-1.5": float(((g["r_b"] > 1) & (g["r_b"] <= 1.5)).mean()),
                                           "1.5-2": float(((g["r_b"] > 1.5) & (g["r_b"] <= 2)).mean()), ">2": float((g["r_b"] > 2).mean())},
                              "m_out_pairs_per_200_episodes_in_box": float(g["b_out"].sum() * 200 / n),
                              "m_out_clipped_pairs_per_200_episodes": float(g["b_out_clipped"].sum() * 200 / n), "m_out_unclipped_pairs_per_200_episodes": float(g["b_out_unclipped"].sum() * 200 / n),
                              "m_out_unclipped_share": float(g["b_out_unclipped"].sum() / g["b_out"].sum()) if g["b_out"].sum() else None})
                row[tag] = v
            row["clipped_env_step_fraction"] = float(clipped[:, 3:].mean())  # the 61 steps that are sampled (steps 0-2 are zero)
            row["clipped_env_step_fraction_se"] = se_of(clipped[:, 3:].mean(1))
            row["clipped_env_step_fraction_all64"] = float(clipped.mean())
            w = row["windows"]
            row["pass"] = {"m_out": bool(w["m_out_fraction"] >= L.CONDITIONS["m_out_min"]), "position": bool(w["out_of_box_frame_fraction"] <= L.CONDITIONS["position_out_max"])}
            row["pass"]["all"] = bool(all(row["pass"].values()))
            res[size]["per_k"][format(k, "g")] = row
            print(f"A0a {size} k={k:g}: M-out {w['m_out_fraction']:.4f} (aligned range {row['aligned']['m_out_fraction']:.4f}), clipped {row['clipped_env_step_fraction']:.4f}, out-of-box frames {w['out_of_box_frame_fraction']:.4f}  pass {row['pass']}", flush=True)
    return res


def choose_k(res):
    """9.1 (design of 2026-11-12 18:03:22 UTC): every k of 1.5, 2, 2.5, 3, 4 that passes both conditions (M-out >= 0.10, frames outside the box <= 0.10) on ind and on a125; none -> stop (tell Lab)"""
    g = lambda k: format(k, "g")
    passing = {g(k): all(res[s]["per_k"][g(k)]["pass"]["all"] for s in res) for k in CANDIDATES}
    chosen = [k for k in CANDIDATES if passing[g(k)]]
    return {"passing_on_both_sizes": passing, "chosen": chosen, "stop_none_passes": len(chosen) == 0, "basis": "every k that passes both conditions on ind and on a125",
            "rule": "design 9.1 VA0 as changed on 2026-11-12 18:03:22 UTC (the share of clipped env steps is a value, not a condition)", "conditions": L.CONDITIONS}


def a0b_rows(data, meta, rng, size, labels, tag):
    """s_b(M-in), s_c(M-in) of the labels on the size: the groups come from the metadata (actions, x0) of the test split and the range of the arm"""
    sys.path.insert(0, L.MS)
    from ms_lib import centres
    names = meta["names"]
    g = L.pair_groups(meta["actions"], meta["x0"], size, rng, "A")
    rows = []
    for lab in labels:
        v = data.label[lab]
        P = v["part"]
        assert [str(x) for x in P.z[f"{size}/names"]] == names, f"{lab}: the episode names of the npz differ from the metadata of the split"
        row = {"label": lab, "run": v["run"], "arm": v["arm"], "seed": v["seed"], "epoch": v["epoch"], "part": os.path.basename(P.path), "part_sha256": P.sha256, "gpu": P.gpu, "size": size, "source": tag}
        for obj, key in (("blue", "b"), ("cloth", "c")):
            X, Y, m = L.pair_xy(centres(P, size, "real", obj), centres(P, size, "recon", obj), centres(P, size, lab, obj, one=True))
            xn, yp = L.parallel(X, Y)
            st = L.group_stats(xn, yp, m & g[f"{key}_in"])
            row.update({f"n_pairs_all_{key}": int(m.sum()), f"n_pairs_m_in_{key}": st["n"], f"s_{key}_m_in": st["slope"], f"gain_{key}_m_in": st["gain"],
                        f"n_pairs_zero_x_{key}": int((m & (xn != xn)).sum())})
        rows.append(row)
    return rows


def a0b(arms):
    sys.path.insert(0, L.MS)
    from ms_lib import Data
    d0 = Data(STAGE0_PARTS)
    labels = sorted(d0.label, key=lambda s: (d0.label[s]["arm"], d0.label[s]["seed"], d0.label[s]["epoch"]))
    assert len(labels) == 24, f"{len(labels)} labels in {STAGE0_PARTS}"
    ind_test = L.load_split(L.OLD_DATA, "ind_test")
    rows = a0b_rows(d0, ind_test, arms["existing"]["range"], "ind", labels, "stage0")
    N = {}
    for key in ("b", "c"):
        v = np.array([r[f"s_{key}_m_in"] for r in rows])
        N[key] = {"min": float(np.nanmin(v)), "max": float(np.nanmax(v)), "N_s": float(np.nanmax(v) - np.nanmin(v)), "exceeds_0_2": bool(np.nanmax(v) - np.nanmin(v) > 0.2)}
    extra = []
    if os.path.exists(STAGE2_PART):
        d2 = Data([STAGE2_PART])
        labs2 = sorted(d2.label, key=lambda s: (d2.label[s]["seed"], d2.label[s]["epoch"]))
        for size in ("ind", "a125"):
            extra += a0b_rows(d2, L.load_split(L.OLD_DATA, f"{size}_test"), arms["mid4"]["range"], size, labs2, "stage2")
    return {"n_run_checkpoints": len(rows), "range_arm": "existing (ind_train, 1,800 episodes), r_b from ind_test", "rows": rows, "N_s": N, "extra_rows_mid4_stage2": extra,
            "stage0_parts": [{"path": p, "sha256": L.sha256(p)} for p in STAGE0_PARTS]}


def tables(res):
    lines = ["# A0a: noise scale k (made by a0.py; numbers only)", "",
             "M-out = r_b > 1 over the pairs k = 2..12 (range over all training windows); clipped = moving env steps changed by the limits (a value, not a condition); out = frames (0, 5, ..., 60) with a ball outside the position box.",
             f"Conditions: M-out >= {L.CONDITIONS['m_out_min']}, out <= {L.CONDITIONS['position_out_max']}. SE: standard error of the mean over episodes. M-out pairs per 200 episodes (in the box): clipped / unclipped.", ""]
    for size, r in res["a0a"].items():
        lines += [f"## {size} (arm {r['arm']}, A_b {res['arms'][r['arm']]['A_b']:.4f}, A_r {res['arms'][r['arm']]['A_r']:.4f})", "",
                  "| k | M-out (SE) | M-out, aligned range | clipped (SE) | out of box (SE) | M-out pairs per 200 episodes: clipped / unclipped | pass M-out | pass out |", "|---|---|---|---|---|---|---|---|"]
        for k, row in r["per_k"].items():
            w, al = row["windows"], row["aligned"]
            lines.append(f"| {k} | {w['m_out_fraction']:.4f} ({w['m_out_fraction_se']:.4f}) | {al['m_out_fraction']:.4f} | {row['clipped_env_step_fraction']:.4f} ({row['clipped_env_step_fraction_se']:.4f}) | "
                         f"{w['out_of_box_frame_fraction']:.4f} ({w['out_of_box_frame_fraction_se']:.4f}) | {w['m_out_clipped_pairs_per_200_episodes']:.1f} / {w['m_out_unclipped_pairs_per_200_episodes']:.1f} | {row['pass']['m_out']} | {row['pass']['position']} |")
        lines.append("")
    c = res["choice"]
    lines += ["## Choice (9.1)", "", f"- passing on both sizes: {c['passing_on_both_sizes']}", f"- chosen: {c['chosen']} ({c['basis']}); none passes: {c['stop_none_passes']}", ""]
    b = res["a0b"]
    lines += ["## A0b: s(M-in) of the 24 run-checkpoints (ind_test)", "", f"- blue: min {b['N_s']['b']['min']:.4f}, max {b['N_s']['b']['max']:.4f}, N_s {b['N_s']['b']['N_s']:.4f}, above 0.2: {b['N_s']['b']['exceeds_0_2']}",
              f"- cloth centre: min {b['N_s']['c']['min']:.4f}, max {b['N_s']['c']['max']:.4f}, N_s {b['N_s']['c']['N_s']:.4f}, above 0.2: {b['N_s']['c']['exceeds_0_2']}", ""]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ self test ---------------------------------------------------------------------
def selftest():
    """hand-made inputs: windows, paths, groups and slopes against plain loops and known values"""
    bad = []

    def chk(name, ok, detail=None):
        print(("PASS  " if ok else "FAIL  ") + name + (f"   {detail}" if detail is not None else ""))
        if not ok:
            bad.append(name)
    rs = np.random.default_rng(0)
    a = rs.normal(0, 0.01, (3, 64, 8)).astype(np.float32)
    a[..., [3, 7]] = 1.0
    wd, ad = L.window_disp(a), L.aligned_disp(a)
    w_ref = np.array([[[[L.SCALE * sum(float(a[e, t, 4 * b + j]) for t in range(s, s + 5)) for j in range(3)] for b in range(2)] for s in range(55)] for e in range(3)])
    ad_ref = np.array([[[[L.SCALE * sum(float(a[e, t, 4 * b + j]) for t in range(5 * (m - 1), 5 * m)) for j in range(3)] for b in range(2)] for m in range(1, 13)] for e in range(3)])
    chk("window displacement (55 windows) equals plain loops", np.abs(wd - w_ref).max() < 1e-12, np.abs(wd - w_ref).max())
    chk("aligned displacement (12 model steps) equals plain loops", np.abs(ad - ad_ref).max() < 1e-12, np.abs(ad - ad_ref).max())
    chk("aligned displacement of the model steps 1-11 is a part of the window displacement (step 12 starts at env step 55, no training window starts there)",
        all(np.allclose(ad[:, m - 1], wd[:, 5 * (m - 1)]) for m in range(1, 12)))
    cloth_env = L.cloth_modules()[2]
    st = L.starts_of(cloth_env, "ind", np.array([0.3, 0.4, 0.35]))
    p = L.ball_paths(a, st)
    p_ref = np.zeros_like(p)
    for e in range(3):
        cur = st[e].copy()
        p_ref[e, 0] = cur
        for t in range(64):
            cur = cur + L.SCALE * np.stack([a[e, t, 0:3], a[e, t, 4:7]]).astype(np.float64)
            p_ref[e, t + 1] = cur
    chk("ball paths equal a step-by-step loop", np.abs(p - p_ref).max() < 1e-12, np.abs(p - p_ref).max())
    # groups by hand: blue ball moves 0.01 per env step in x (0.75 per model step), range A_b = 0.5 -> r_b = 1.5 (M-out); a second episode moves 0.003 (r_b = 0.45, M-in);
    # a third 0.005 (r_b = 0.75, M-hi); a fourth moves 0.0002 and stays in the box
    b = np.zeros((4, 64, 8), np.float32)
    b[..., [3, 7]] = 1.0
    b[:, 3:, 4] = np.array([0.01, 0.003, 0.005, 0.0002])[:, None]
    x0 = np.full(4, 0.3)
    big = {"A": np.array([9.0, 0.5]), "box": np.stack([np.full((2, 3), -9.0), np.full((2, 3), 9.0)], -1)}
    g = L.pair_groups(b, x0, "ind", big)
    chk("r_b of constant steps: 1.5, 0.45, 0.75", np.allclose(g["r_b"][:3, 5], [1.5, 0.45, 0.75]), g["r_b"][:3, 5])
    chk("groups: M-out, M-in, M-hi / M-in", bool(g["b_out"][0, 5] and not g["b_in"][0, 5] and g["b_in"][1, 5] and not g["b_hi"][1, 5] and g["b_hi"][2, 5] and g["b_in"][2, 5]))
    small = {"A": big["A"], "box": np.stack([np.full((2, 3), -9.0), np.stack([np.full(2, 0.6), np.full(2, 9.0), np.full(2, 9.0)], -1)], -1)}  # x may not exceed 0.6
    g2 = L.pair_groups(b, x0, "ind", small)
    # episode 0: x of the blue ball = 0.3 + 0.15 per env step after step 3 -> above 0.6 at frame 10 (every pair k >= 2 is position out); episode 3 reaches 0.47 at the end
    chk("a pair whose frame leaves the box is position out and not M-out", bool(g2["pos_out"][0, -1] and not g2["b_out"][0, -1] and not g2["pos_out"][3, -1]), (g2["pos_out"][0], g2["pos_out"][3]))
    chk("every pair is in exactly one of M-in, M-out, Position-out (blue)", bool(((g2["b_in"] | g2["b_out"] | g2["pos_out"]).all()) and (g2["b_in"].astype(int) + g2["b_out"] + g2["pos_out"]).max() == 1))
    # slopes
    x = rs.uniform(1, 10, 50)
    chk("slope of Y = X is 1, of constant Y is 0, gain of Y = X is 1", abs(L.ls_slope(x, x) - 1) < 1e-12 and abs(L.ls_slope(x, np.full(50, 3.0))) < 1e-12 and abs(L.group_stats(x, x, np.ones(50, bool))["gain"] - 1) < 1e-12)
    chk("slope with an intercept: Y = 2 X + 5 gives 2", abs(L.ls_slope(x, 2 * x + 5) - 2) < 1e-12)
    real = rs.normal(100, 10, (5, 13, 2))
    X, Y, m = L.pair_xy(real, real, real, "real")
    xn, yp = L.parallel(X, Y)
    chk("Real row: Y_par = |X|, slope 1", np.allclose(xn[m], yp[m]) and abs(L.group_stats(xn, yp, m)["slope"] - 1) < 1e-12)
    X, Y, m = L.pair_xy(real, real, real, "copy")
    xn, yp = L.parallel(X, Y)
    chk("copy row: Y_par = 0, slope 0, gain 0", np.allclose(yp[m], 0) and abs(L.group_stats(xn, yp, m)["slope"]) < 1e-12 and abs(L.group_stats(xn, yp, m)["gain"]) < 1e-12)
    print(f"selftest: {'all pass' if not bad else 'FAILED: ' + ', '.join(bad)}")
    return 0 if not bad else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=f"{L.ROOT}/results/lab/cloth_action_ood/a0.json")
    ap.add_argument("--n", type=int, default=2000, help="episodes per size and k")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    t0 = time.time()
    arms = training_arms()
    arm_out = {}
    for name, a in arms.items():
        r = a["range"]
        arm_out[name] = {"A_b": float(r["A"][L.BLUE]), "A_r": float(r["A"][L.RED]), "A_b_aligned": float(r["A_aligned"][L.BLUE]), "A_r_aligned": float(r["A_aligned"][L.RED]),
                         "position_box": {"red": dict(zip("xyz", r["box"][L.RED].tolist())), "blue": dict(zip("xyz", r["box"][L.BLUE].tolist()))}, "n_training_episodes": r["n_episodes"], **a["info"]}
        print(f"arm {name}: {r['n_episodes']} training episodes, A_b {r['A'][L.BLUE]:.4f} (aligned {r['A_aligned'][L.BLUE]:.4f}), A_r {r['A'][L.RED]:.4f}", flush=True)
    res = {"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "primary_range": "windows: the largest |displacement| over the action group of every training window (start 0..54); 'aligned' = over the 12 model steps only",
           "arms": arm_out, "size_to_arm": SIZES_A0, "a0a_seeds": A0_SEED, "n_episodes_per_size_and_k": args.n}
    res["a0a"] = a0a(arms, args.n)
    res["choice"] = choose_k(res["a0a"])
    k1 = {s: res["a0a"][s]["per_k"]["1"]["windows"]["m_out_fraction"] for s in res["a0a"]}
    res["checks"] = {"k1_m_out_fraction": k1, "k1_m_out_at_most_0.001": bool(all(v <= 0.001 for v in k1.values())),
                     "train_counts": {"existing": arm_out["existing"]["n_training_episodes"], "mid4": arm_out["mid4"]["n_training_episodes"]},
                     "train_counts_ok": bool(arm_out["existing"]["n_training_episodes"] == 1800 and arm_out["mid4"]["n_training_episodes"] == 3800 and all(v == 950 for v in arm_out["mid4"]["per_split"].values())
                                             and all(r == list(range(19)) for r in arm_out["mid4"]["remainders"].values())),
                     "mid4_list_equals_stage1_split_json": arm_out["mid4"]["list_equals_stage1_split_json"]}
    res["a0b"] = a0b(arms)
    nb = res["a0b"]["N_s"]["b"]
    print(f"A0b: {res['a0b']['n_run_checkpoints']} run-checkpoints, s_b(M-in) {nb['min']:.4f}..{nb['max']:.4f}, N_s {nb['N_s']:.4f} (above 0.2: {nb['exceeds_0_2']}); cloth N_s {res['a0b']['N_s']['c']['N_s']:.4f}", flush=True)
    res["files"] = {n: {"path": p, "sha256": L.sha256(p)} for n, p in (("a0.py", os.path.abspath(__file__)), ("ao_lib.py", os.path.join(os.path.dirname(os.path.abspath(__file__)), "ao_lib.py")),
                                                                      ("actions_ood.py", f"{L.CLOTHSIM}/actions_ood.py"), ("actions.py", f"{L.CLOTHSIM}/actions.py"), ("ms_lib.py", f"{L.MS}/ms_lib.py"), ("slim", L.SLIM))}
    res["seconds"] = round(time.time() - t0, 1)
    L.jdump(res, args.out)
    with open(os.path.splitext(args.out)[0] + "_tables.md", "w") as f:
        f.write(tables(res))
    print(f"choice: {res['choice']['chosen']} ({res['choice']['basis']}); none passes: {res['choice']['stop_none_passes']}; checks {res['checks']}\nwritten {args.out} ({res['seconds']} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
