"""Checks of the measures of ms_lib.py against straightforward loops that follow the text of Appendix A.3 literally, and against cases with a known answer
(Coder, 2026-11-12). CPU, numpy only. Nothing here reads the experiment data.

usage: le-wm/.venv/bin/python -I results/lab/cloth_multisize/selftest_ms.py [<out.json>]    (exit code 1 when a check fails)

Checks
  1  g1, G(k), G, e of ms_lib against the loops (random centres with 8 % NaN cells, every row: model, Real, Enc->Dec, copy), point estimates and 30 bootstrap rows
     (the loops resample with the same counts), max |difference| <= 1e-10
  2  known answer: pred = recon(0) + 0.6 (real - real(0)) + 3 px gives G(k) = 0.6 for every k, G = 0.6, e from the construction; one step Y = 0.6 X + 2 gives g1 = 0.6
     and the intercepts 2 px; the Real row gives 1 and 0, copy 0
  3  missing cells: an episode with a NaN centre at a step leaves that pair out and is counted as missing
  4  weights: row 0 ones, every other row sums to n, the same call gives the same weights, the generator differs by size and by number of draws
  5  intervals: percentile interval of a mean of normal data within 10 % of the analytic one; NaN draws are left out and counted
  6  case labels of every arm and size equal the table of design 3.1 (written out here)
  7  size and error measures: P_roll, P_1, E1, beta, gamma against loops on random arrays; 1 - 2 beta + gamma = sum z1 / sum copy when z1 = copy - 2 zb + zc
  8  (C5) gain of the largest and smallest displacement fifth of analyze_ms (gain_by_displacement and gain_fifths: groups from the Real pairs of the size, the same for every row,
     value, 95 % interval of the weighted episode sums) against loops over pairs and episodes, rows model, Real, Enc->Dec, copy, 31 weight rows, NaN cells
  9  (C5) A.8 value 1 on numbers that are exact in binary: within, above, below at and beyond the edges, no side where m > 0.25; ranges and counts of range_block
  10 (C5) build_a8 on a small hand-made input: d, side, V6 note, ranges, the labels without a cloth block are left out
  11 (C5, A.3 supplement) the missing-pairs blocker of 9.3: more than 5 % (strictly) one-step pairs for g1 or rollout pairs for G in a run-checkpoint of the arm or of the reference arm
     at the size blocks both columns of that arm, size and X only; exactly 5 % does not block
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ms_lib as L  # noqa: E402
import analyze_ms as AM  # noqa: E402

rng = np.random.default_rng(11)
results = []


def check(name, ok, detail):
    results.append({"name": name, "pass": bool(ok), "detail": detail})
    print(("ok   " if ok else "FAIL ") + name + ": " + detail, flush=True)


def naive_one_step(real, recon, pred, W, row):
    """A.3, one step, written as loops over pairs. W (rows, n) weights"""
    out = []
    for w in W:
        P = []
        for e in range(len(real)):
            for k in range(2, 13):
                if row == "model":
                    cs = (real[e, k], real[e, k - 1], pred[e, k], recon[e, k - 1])
                    ok = all(np.isfinite(c).all() for c in cs)
                    X, Y = real[e, k] - real[e, k - 1], pred[e, k] - recon[e, k - 1]
                elif row == "real":
                    ok = np.isfinite(real[e, k]).all() and np.isfinite(real[e, k - 1]).all()
                    X = real[e, k] - real[e, k - 1]
                    Y = X
                elif row == "recon":
                    ok = all(np.isfinite(c).all() for c in (real[e, k], real[e, k - 1], recon[e, k], recon[e, k - 1]))
                    X, Y = real[e, k] - real[e, k - 1], recon[e, k] - recon[e, k - 1]
                else:
                    ok = all(np.isfinite(c).all() for c in (real[e, k], real[e, k - 1], recon[e, k - 1]))
                    X, Y = real[e, k] - real[e, k - 1], np.zeros(2)
                if ok and w[e] > 0:
                    P.append((w[e], X, Y))
        sw = sum(p[0] for p in P)
        num = den = 0.0
        for a in range(2):
            mx, my = sum(p[0] * p[1][a] for p in P) / sw, sum(p[0] * p[2][a] for p in P) / sw
            num += sum(p[0] * (p[1][a] - mx) * (p[2][a] - my) for p in P)
            den += sum(p[0] * (p[1][a] - mx) ** 2 for p in P)
        out.append(num / den)
    return np.array(out)


def naive_rollout(real, recon, pred, W, row):
    Gs, Gk_all, es = [], [], []
    for w in W:
        nums, dens, gk, e_num, e_den = 0.0, 0.0, [], 0.0, 0.0
        for k in range(1, 13):
            P = []
            for e in range(len(real)):
                if row == "model":
                    ok = all(np.isfinite(c).all() for c in (real[e, k], real[e, 0], pred[e, k], recon[e, 0]))
                    X, Y, err = real[e, k] - real[e, 0], pred[e, k] - recon[e, 0], np.linalg.norm(pred[e, k] - real[e, k])
                elif row == "real":
                    ok = all(np.isfinite(c).all() for c in (real[e, k], real[e, 0]))
                    X = real[e, k] - real[e, 0]
                    Y, err = X, 0.0
                elif row == "recon":
                    ok = all(np.isfinite(c).all() for c in (real[e, k], real[e, 0], recon[e, k], recon[e, 0]))
                    X, Y, err = real[e, k] - real[e, 0], recon[e, k] - recon[e, 0], np.linalg.norm(recon[e, k] - real[e, k])
                else:
                    ok = all(np.isfinite(c).all() for c in (real[e, k], real[e, 0], recon[e, 0]))
                    X, Y, err = real[e, k] - real[e, 0], np.zeros(2), np.linalg.norm(recon[e, 0] - real[e, k])
                if ok and w[e] > 0:
                    P.append((w[e], X, Y))
                    e_num += w[e] * err
                    e_den += w[e] * np.linalg.norm(real[e, k] - real[e, 0])
            sw = sum(p[0] for p in P)
            num = den = 0.0
            for a in range(2):
                mx, my = sum(p[0] * p[1][a] for p in P) / sw, sum(p[0] * p[2][a] for p in P) / sw
                num += sum(p[0] * (p[1][a] - mx) * (p[2][a] - my) for p in P)
                den += sum(p[0] * (p[1][a] - mx) ** 2 for p in P)
            gk.append(num / den)
            nums, dens = nums + num, dens + den
        Gs.append(nums / dens)
        Gk_all.append(gk)
        es.append(e_num / e_den)
    return np.array(Gk_all), np.array(Gs), np.array(es)


def make(n=40, nan=0.08):
    real = np.cumsum(rng.normal(0, 4, (n, 13, 2)), 1) + 112
    recon = real + rng.normal(0, 0.7, real.shape)
    pred = recon[:, [0]] + 0.8 * (real - real[:, [0]]) + rng.normal(0, 2, real.shape)
    one = real - np.roll(real, 1, 1) + recon + rng.normal(0, 1.5, real.shape)
    for a in (real, recon, pred, one):
        a[rng.random((n, 13)) < nan] = np.nan
    return real, recon, pred, one


def main():
    t0 = time.time()
    # 1
    real, recon, pred, one = make()
    W = L.weights(len(real), 30, "ind")
    worst = 0.0
    for row in ("model", "real", "recon", "copy"):
        g = L.one_step_motion(real, recon, one, W, row)["g1"]
        worst = max(worst, float(np.abs(g - naive_one_step(real, recon, one, W, row)).max()))
        r = L.rollout_motion(real, recon, pred, W, row)
        Gk, G, e = naive_rollout(real, recon, pred, W, row)
        worst = max(worst, float(np.abs(r["G_k"] - Gk).max()), float(np.abs(r["G"] - G).max()), float(np.abs(r["e"] - e).max()))
    check("1 g1, G(k), G, e against loops (all four rows, 31 weight rows, NaN cells)", worst <= 1e-10, f"max |difference| {worst:.2e}")
    # 2
    n = 100
    real = np.cumsum(rng.normal(0, 4, (n, 13, 2)), 1) + 112
    recon = real + 0.0
    pred = recon[:, [0]] + 0.6 * (real - real[:, [0]]) + 3.0
    one = np.concatenate([real[:, :1], recon[:, :-1] + 0.6 * (real[:, 1:] - real[:, :-1]) + 2.0], 1)
    W1 = np.ones((1, n))
    r = L.rollout_motion(real, recon, pred, W1)
    o = L.one_step_motion(real, recon, one, W1)
    ks = np.arange(1, 13)
    e_expect = np.linalg.norm(pred[:, ks] - real[:, ks], axis=-1).sum() / np.linalg.norm(real[:, ks] - real[:, [0]], axis=-1).sum()
    rr, oo = L.rollout_motion(real, recon, None, W1, "real"), L.one_step_motion(real, recon, None, W1, "real")
    cp = L.rollout_motion(real, recon, None, W1, "copy")
    check("2 known answer (G 0.6, g1 0.6, intercept 2 px, Real 1 and 0, copy 0)",
          np.allclose(r["G_k"][0], 0.6, atol=1e-10) and abs(r["G"][0] - 0.6) < 1e-10 and abs(r["e"][0] - e_expect) < 1e-10 and abs(o["g1"][0] - 0.6) < 1e-10
          and np.allclose(o["intercept_px"], [2.0, 2.0], atol=1e-9) and rr["G"][0] == 1.0 and rr["e"][0] == 0.0 and abs(oo["g1"][0] - 1.0) < 1e-12 and cp["G"][0] == 0.0,
          f"G {r['G'][0]:.12f}, g1 {o['g1'][0]:.12f}, intercepts {o['intercept_px']}, Real G {rr['G'][0]}, e {rr['e'][0]}, copy G {cp['G'][0]}, e {r['e'][0]:.6f} (expected {e_expect:.6f})")
    # 3
    real2, pred2 = real.copy(), pred.copy()
    pred2[0, 5] = np.nan
    r3 = L.rollout_motion(real2, recon, pred2, W1)
    o3 = L.one_step_motion(real2, recon, np.where(np.isnan(pred2), np.nan, one), W1)
    check("3 a NaN centre removes its pair and is counted", r3["missing"] == 1 and r3["pairs"] == n * 12 - 1 and o3["missing"] >= 1, f"rollout missing {r3['missing']}, one-step missing {o3['missing']}")
    # 4
    a, b = L.weights(100, 50, "ind"), L.weights(100, 50, "ind")
    c, d = L.weights(100, 50, "a026"), L.weights(100, 60, "ind")
    check("4 weights", (a[0] == 1).all() and np.allclose(a[1:].sum(1), 100) and np.array_equal(a, b) and not np.array_equal(a[1:], c[1:]) and not np.array_equal(a[1:51], d[1:51]),
          f"row sums {a[1:].sum(1).min():.0f}-{a[1:].sum(1).max():.0f}, same call equal {np.array_equal(a, b)}")
    # 5
    x = rng.normal(size=200)
    W2 = L.weights(200, L.B_RATIO, "ind")
    bnd = L.band(L.weighted_mean(x, W2))
    ana = 2 * 1.96 * x.std(ddof=1) / np.sqrt(200)
    v = np.array([1.0, 2.0, np.nan, 3.0, 4.0])
    bn = L.band(v)
    check("5 intervals", abs((bnd["hi"] - bnd["lo"]) / ana - 1) <= 0.10 and bn["nan_draws"] == 1 and bn["value"] == 1.0, f"width {bnd['hi'] - bnd['lo']:.4f} against {ana:.4f}, NaN draws counted {bn['nan_draws']}")
    # 6
    expect = {"ind_only": "OOOOTOOOO", "ind_a026": "TIIIT" + "BBBB", "ind_a248": "BBBBT" + "IIIT", "ref": "TIIIT" + "IIIT", "mid4": "BBTTI" + "TTBB"}
    got = {arm: "".join(L.case_of(arm, s) for s in L.SIZES) for arm in L.ARMS}
    check("6 cases of design 3.1", got == expect, "; ".join(f"{a} {g}" for a, g in got.items()))
    # 7
    n = 30
    px, real_px, a1 = rng.uniform(50, 300, (n, 13)), rng.uniform(50, 300, (n, 13)), rng.uniform(50, 300, (n, 13))
    copy, zb, zc = rng.uniform(0.5, 1.5, (n, 13)), rng.uniform(0.1, 0.4, (n, 13)), rng.uniform(0.2, 0.9, (n, 13))
    z1 = copy - 2 * zb + zc
    for arr in (a1, z1, copy, zb, zc):
        arr[:, 0] = np.nan
    W = L.weights(n, 20, "a125")
    pr = L.ratio_of_sums(px, real_px, slice(1, 13), W)
    p1 = L.ratio_of_sums(a1, real_px, slice(2, 13), W)
    e1 = L.weighted_mean(L.e1_episode(z1, copy), W)
    be, ga = L.ratio_of_sums(zb, copy, slice(1, 13), W), L.ratio_of_sums(zc, copy, slice(1, 13), W)
    ok = True
    for i in (0, 3, 11):
        w = W[i]
        ok &= abs(pr[i] - sum(w[e] * px[e, k] for e in range(n) for k in range(1, 13)) / sum(w[e] * real_px[e, k] for e in range(n) for k in range(1, 13))) < 1e-12
        ok &= abs(p1[i] - sum(w[e] * a1[e, k] for e in range(n) for k in range(2, 13)) / sum(w[e] * real_px[e, k] for e in range(n) for k in range(2, 13))) < 1e-12
        ok &= abs(e1[i] - sum(w[e] * np.nanmean(z1[e, 1:13]) / np.nanmean(copy[e, 1:13]) for e in range(n)) / w.sum()) < 1e-12
        ok &= abs(be[i] - sum(w[e] * zb[e, k] for e in range(n) for k in range(1, 13)) / sum(w[e] * copy[e, k] for e in range(n) for k in range(1, 13))) < 1e-12
    pooled = np.nansum(z1[:, 1:13]) / np.nansum(copy[:, 1:13])
    check("7 P_roll, P_1, E1, beta against loops; 1 - 2 beta + gamma = sum z1 / sum copy", ok and abs(1 - 2 * be[0] + ga[0] - pooled) < 1e-12, f"identity difference {abs(1 - 2 * be[0] + ga[0] - pooled):.1e}")
    # 8: the gain of the displacement fifths against loops (A.6 and A.8 value 2)
    n = 40
    real, recon, pred, one = make(n)
    W = L.weights(n, 30, "a125")
    worst, worst_ci, n_cmp, structure_ok = 0.0, 0.0, 0, True
    for row in ("model", "real", "recon", "copy"):
        got = AM.gain_fifths(real, recon, one, W, row)
        old = AM.gain_by_displacement(real, recon, one, row)
        pairs, nxs = [], []  # (episode, X, Y) of the pairs of the row with |X| > 0; |X| of every Real pair with both real centres present (the edges)
        for e in range(n):
            for k in range(2, 13):
                if not (np.isfinite(real[e, k]).all() and np.isfinite(real[e, k - 1]).all()):
                    continue
                X = real[e, k] - real[e, k - 1]
                nxs.append(float(np.linalg.norm(X)))
                if row == "model":
                    ok, Y = np.isfinite(one[e, k]).all() and np.isfinite(recon[e, k - 1]).all(), one[e, k] - recon[e, k - 1]
                elif row == "real":
                    ok, Y = True, X
                elif row == "recon":
                    ok, Y = np.isfinite(recon[e, k]).all() and np.isfinite(recon[e, k - 1]).all(), recon[e, k] - recon[e, k - 1]
                else:
                    ok, Y = np.isfinite(recon[e, k - 1]).all(), np.zeros(2)
                if ok and np.linalg.norm(X) > 0:
                    pairs.append((e, X, Y))
        edges = np.quantile([v for v in nxs if v > 0], [0.2, 0.4, 0.6, 0.8])
        grp = lambda x: sum(1 for t in edges if t < x)  # the group of |X|: the number of edges below it
        for name, g in (("smallest", 0), ("largest", 4)):
            mine = [(e, X, Y) for e, X, Y in pairs if grp(np.linalg.norm(X)) == g]
            draws = []
            for w in W:
                num = sum(w[e] * float(Y @ X) / float(np.linalg.norm(X)) for e, X, Y in mine)
                den = sum(w[e] * float(np.linalg.norm(X)) for e, X, Y in mine)
                draws.append(num / den if den > 0 else np.nan)
            draws = np.array(draws)
            lo, hi = np.percentile(draws[1:][np.isfinite(draws[1:])], [2.5, 97.5])
            worst = max(worst, abs(got[name]["value"] - draws[0]), abs(got[name]["value"] - old[g]["gain"]))
            worst_ci = max(worst_ci, abs(got[name]["lo"] - lo), abs(got[name]["hi"] - hi))
            n_cmp += 1
            structure_ok &= got[name]["n_pairs"] == len(mine) == old[g]["n_pairs"]
        structure_ok &= bool(np.allclose(got["edges_px"], edges))
    check("8 gain of the largest and smallest fifth against loops (rows model, Real, Enc->Dec, copy; 30 draws; NaN cells)", worst <= 1e-12 and worst_ci <= 1e-10 and structure_ok,
          f"{n_cmp} gains, max |value difference| {worst:.1e}, max |interval end difference| {worst_ci:.1e}, group sizes and edges equal: {structure_ok}")
    # 8b: a pair whose |X| equals an edge is in the lower group. One episode, |X| = 1, 2, ..., 11 (steps k = 2-12): the sorted index 2.0, 4.0, 6.0, 8.0 gives the edges 3, 5, 7, 9
    r1 = np.zeros((1, 13, 2))
    r1[0, 2:, 0] = np.cumsum(np.arange(1, 12))
    g8 = AM.gain_by_displacement(r1, r1, None, "real")
    gf = AM.gain_fifths(r1, r1, None, L.weights(1, 5, "ind"), "real")
    check("8b a pair on an edge goes to the lower group: |X| = 1..11 gives the groups of 3, 2, 2, 2, 2 pairs, mean |X| 2, 4.5, 6.5, 8.5, 10.5, Real gain 1",
          [g["n_pairs"] for g in g8] == [3, 2, 2, 2, 2] and [g["mean_abs_X_px"] for g in g8] == [2.0, 4.5, 6.5, 8.5, 10.5] and all(abs(g["gain"] - 1) < 1e-12 for g in g8) and list(gf["edges_px"]) == [3.0, 5.0, 7.0, 9.0]
          and gf["smallest"]["n_pairs"] == 3 and gf["largest"]["n_pairs"] == 2 and gf["largest"]["lo"] == gf["largest"]["hi"] == 1.0, f"group sizes {[g['n_pairs'] for g in g8]}, edges {list(gf['edges_px'])}")
    # 9: A.8 value 1 on exact numbers (L 0.75, m 0.125: within for d in [-0.125, 0.125])
    ref = {"L": 0.75, "m": 0.125}
    sides = [AM.side_of(x - 0.75, 0.125) for x in (0.5, 0.625, 0.75, 0.875, 1.0)]
    rb = AM.range_block([0.5, 0.625, 0.75, 0.875, 1.0, None], ref)
    big = AM.dist_block(0.9, {"L": 0.75, "m": 0.3})
    check("9 A.8 value 1: within at the edges, above and below beyond them, no side where m > 0.25; range_block counts",
          sides == ["below", "within", "within", "within", "above"] and AM.side_of(0.0, 0.25) == "within" and AM.side_of(0.5, 0.2500001) is None and big["side"] is None and big["m_gt_0_25"] and big["d"] == 0.15000000000000002
          and (rb["min"], rb["max"], rb["d_min"], rb["d_max"], rb["n_within"], rb["n_above"], rb["n_below"]) == (0.5, 1.0, -0.25, 0.25, 3, 1, 1),
          f"sides {sides}, range {rb['min']}-{rb['max']}, within/above/below {rb['n_within']}/{rb['n_above']}/{rb['n_below']}")
    # 10: build_a8 on a hand-made input
    class D:  # the part of Data that build_a8 reads
        sizes = ["a026", "a040", "ind"]
        label = {"s0_e10": {"arm": "ind_only"}, "s0_e15": {"arm": "ind_only"}, "mid4_s1_e15": {"arm": "mid4"}, "old_label": {"arm": "ind_only"}}
    def band(v):
        return {"value": v, "lo": v - 0.01, "hi": v + 0.01}
    def lab(g1, G, g1b, Gb):
        return {"cloth": {"g1": band(g1), "G": band(G), "gain_fifths": {"largest": band(1.0), "smallest": band(0.5)}}, "blue": {"g1": band(g1b), "G": band(Gb)}, "beta": band(0.5), "gamma": band(0.5)}
    rows = {s: {"real": lab(1.0, 1.0, 1.0, 1.0), "recon": lab(0.96, 0.98, 0.95, 0.97), "copy": lab(0.0, 0.0, 0.0, 0.0), "s0_e10": lab(0.375, 0.625, 0.875, 0.75), "s0_e15": lab(0.875, 0.75, 0.75, 0.875),
                "mid4_s1_e15": lab(0.75, 0.75, 0.75, 0.75), "old_label": {"P_roll": band(1.0)}} for s in D.sizes}
    mref = {s: {"g1": {"L": 0.75, "m": 0.125}, "G": {"L": 0.75, "m": 0.3}, "g1_b": {"L": 0.8125, "m": 0.125}, "G_b": {"L": 0.8125, "m": 0.125}} for s in D.sizes}
    checks = [{"name": "V1 ...", "values": {}}, {"name": "V6 blue ball ...", "values": {"a026": {"pass": False}, "a040": {"pass": True}, "ind": {"pass": True}}}]
    a8 = AM.build_a8(D, rows, mref, checks)
    r = a8["rows"]["a026"]
    ok = list(a8["sizes"]) == ["a026", "a040", "ind"] and "old_label" not in r and list(r) == ["real", "recon", "copy", "s0_e10", "s0_e15", "mid4_s1_e15"]
    ok &= r["s0_e10"]["dist"]["g1"]["d"] == -0.375 and r["s0_e10"]["dist"]["g1"]["side"] == "below" and r["s0_e15"]["dist"]["g1"]["side"] == "within"  # 0.875 - 0.75 = 0.125: within
    ok &= r["s0_e10"]["dist"]["G"]["side"] is None and r["s0_e10"]["dist"]["G"]["d"] == -0.125 and r["real"]["dist"]["g1"]["side"] == "above"  # m 0.3 > 0.25: no side; Real 1.0 - 0.75 = 0.25 > 0.125
    ok &= r["s0_e10"]["blue"]["g1_b"]["d"] == 0.0625 and r["s0_e10"]["blue"]["v6_note"] == "V6 not passed" and a8["rows"]["a040"]["s0_e10"]["blue"]["v6_note"] is None and a8["rows"]["a040"]["s0_e10"]["blue"]["v6_passed"] is True
    rg = a8["ranges"]["a026"]["ind_only"]  # the two ind_only labels with a cloth block; the old label is left out
    ok &= rg["labels"] == ["s0_e10", "s0_e15"] and rg["g1"]["min"] == 0.375 and rg["g1"]["max"] == 0.875 and (rg["g1"]["n_below"], rg["g1"]["n_within"]) == (1, 1) and rg["G"]["n_within"] == 0
    ok &= list(a8["ranges"]["a026"]) == ["ind_only", "mid4"] and a8["ranges"]["a026"]["mid4"]["labels"] == ["mid4_s1_e15"] and rg["gain_largest"]["min"] == 1.0 and rg["beta"]["max"] == 0.5
    check("10 build_a8 on a hand-made input (d, side, no side where m > 0.25, V6 note, ranges, a label without a cloth block is left out)", ok, f"rows {list(r)}, ranges {list(a8['ranges']['a026'])}")
    # 11: the missing-pairs blocker on a hand-made input (one-step candidates 1100: 55 = exactly 5 %, 56 above; rollout candidates 1200: 60 = exactly 5 %, 61 above)
    class P:
        def __init__(self, sizes):
            self.sizes = sizes
    class D11:
        sizes = ["a026", "a040"]
        label = {l: {"arm": a, "epoch": e, "part": P(["a026", "a040"])} for l, a, e in (("s0_e10", "ind_only", 10), ("s0_e15", "ind_only", 15), ("a026a248_e10", "ref", 10), ("a026a248_e15", "ref", 15))}
    def lab11(value, miss1=11, missr=12):
        b = {"value": value, "lo": value - 0.01, "hi": value + 0.01}
        return {"cloth": {"g1": b, "G": b, "one_step_pairs": {"pairs": 1100 - miss1, "candidates": 1100, "missing": miss1}, "rollout_pairs": {"pairs": 1200 - missr, "candidates": 1200, "missing": missr}}}
    def rows11(over=None):  # arm values far below L - 2m: "not predicted" holds by arithmetic; over: {(size, label): lab11(...)}
        r = {s: {"s0_e10": lab11(0.1), "s0_e15": lab11(0.1), "a026a248_e10": lab11(0.75), "a026a248_e15": lab11(0.75)} for s in D11.sizes}
        for (s, l), v in (over or {}).items():
            r[s][l] = v
        return r
    mref11 = {s: {X: {"L": 0.75, "N": 0.01, "m": 0.1} for X in ("g1", "G", "g1_b", "G_b")} for s in D11.sizes}
    checks11 = [{"name": "V1 ...", "values": {"a026": {"pass": True}, "a040": {"pass": True}}, "pass": True}, {"name": "V3 ...", "pass": True, "values": {}}]
    def cell(rows, arm, s, X):
        return AM.build_conditions(D11, rows, mref11, None, checks11)["motion_9_3"][f"{arm}/{s}/{X}"]
    c0 = cell(rows11(), "ind_only", "a026", "g1")
    cA = cell(rows11({("a026", "s0_e15"): lab11(0.1, miss1=56)}), "ind_only", "a026", "g1")
    cB = cell(rows11({("a026", "s0_e15"): lab11(0.1, miss1=56)}), "ind_only", "a026", "G")
    cC = cell(rows11({("a026", "a026a248_e10"): lab11(0.75, missr=61)}), "ind_only", "a026", "G")
    cD = cell(rows11({("a026", "a026a248_e10"): lab11(0.75, missr=61)}), "ind_only", "a026", "g1")
    cE = cell(rows11({("a026", "s0_e10"): lab11(0.1, miss1=55, missr=60)}), "ind_only", "a026", "g1")
    cF = cell(rows11({("a026", "s0_e10"): lab11(0.1, miss1=56)}), "ind_only", "a040", "g1")
    cG = cell(rows11({("a026", "a026a248_e15"): lab11(0.75, miss1=56)}), "ref", "a026", "g1")
    free = lambda c: (c["cond_not_predicted"], c["cond_not_predicted_without_v3"], c["blockers"].get("missing_pairs_gt_5_percent"), c["blockers_without_v3"].get("missing_pairs_gt_5_percent"))
    check("11 missing-pairs blocker (A.3 supplement): the arithmetic holds without a blocker; 56 of 1100 one-step pairs in a run-checkpoint of the arm blocks g1 in both columns, not G; "
          "61 of 1200 rollout pairs in a reference run-checkpoint blocks G, not g1; exactly 5 % (55, 60) and another size do not block; the reference arm is blocked by its own",
          free(c0) == (True, True, False, False) and free(cA) == (False, False, True, True) and free(cB) == (True, True, False, False) and free(cC) == (False, False, True, True)
          and free(cD) == (True, True, False, False) and free(cE) == (True, True, False, False) and free(cF) == (True, True, False, False) and free(cG) == (False, False, True, True)
          and abs(cA["missing_share"]["arm_max"] - 56 / 1100) < 1e-15 and cC["missing_share"]["pairs"] == "rollout" and abs(cC["missing_share"]["reference_max"] - 61 / 1200) < 1e-15,
          f"base {free(c0)}, arm 56 g1 {free(cA)}, arm 56 G {free(cB)}, reference 61 G {free(cC)}, reference 61 g1 {free(cD)}, exactly 5 % {free(cE)}, other size {free(cF)}, reference arm {free(cG)}")
    out = {"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "script": os.path.basename(__file__), "script_sha256": L.sha256(os.path.abspath(__file__)),
           "ms_lib_sha256": L.sha256(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ms_lib.py")), "checks": results}
    if len(sys.argv) > 1:
        json.dump(out, open(sys.argv[1], "w"), indent=1)
    print(f"selftest_ms: {sum(c['pass'] for c in results)} of {len(results)} checks ok, {time.time() - t0:.0f}s")
    sys.exit(0 if all(c["pass"] for c in results) else 1)


if __name__ == "__main__":
    main()
