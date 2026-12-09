"""PT-C mechanism, candidate P: the size probe and V-probe, M1, M2, M3's numbers, V-accel (design results/lab/design/20261208_ptc_mechanism/design.md 29.2-29.7,
51; Lab's order 2026-12-08; Coder). numpy (torch only for lehami's p_interp_series), CPU. Reads pm_p_roll.py's outputs under runs/ptc_mech/p/.

probe --cond mid4|nine (29.2, 51.3-51.5)
  frames: the real model frames (raw 0, 5, .., 60) of the evaluation tokens (data_ssd/lc6_patch/evaltok), standardized with the condition's statistics
    (mid4: data_ssd/cloth_mid4/token_stats.npz; nine: data_ssd/lc6_patch/token_stats.npz), flattened 196 x 384.
  fit: rows 20-59, all 13 frames, of the in-range training sizes (mid4: nine/a060, a080, a125, a160; nine: the nine nine/* sets). Target ln(px_pair) of
    runs/lc6_patch/stage0/vread.npz (the real tokens drawn by the decoder pair D_(n mod 2)); frames with px_pair <= 0 are left out and counted.
  PCA 64 from the Gram matrix of the centred fit frames (float64 blocks); ridge on the 64 scores standardized with the fit's mean and sd, the target
    standardized too, (Z^T Z / n + lambda I) beta = Z^T y / n, lambda from 1e-3 .. 1e3 by 5-fold CV over the fit episodes (fold = the episode's place in the
    fit list modulo 5; the list is set by set, rows 20..59), the smallest pooled validation squared error; refit on all fit frames.
  w: the gradient of the prediction in the standardized token space, sd_y * sum_k beta_k V_k / s_k, as a unit vector (196, 384); it points to a larger
    ln px.
  V-probe: 1 R^2 on rows 0-19 (all 13 frames) of the fit sets, pooled, >= 0.80; 2 the OLS slope (with intercept) of the set means (rows 0-19, 13 frames) of
    ln px_pair on the set means of the prediction over 1.00x (nine/ind) and the out-of-range sets (mid4: nine/a200, a248, pr420/a420; nine: pr420/a420,
    ln1/a010) in 0.8-1.2 (51.3); 3 per episode of rows 0-19 of the fit sets, the Pearson over the 13 frames of prediction and ln px_pair, median >= 0.5.
  -> p/probe_<cond>.json, p/probe_<cond>_w.npy
m1 (29.3, 51.1, 51.2, 51.6): per row of both conditions and set, the w-component (the condition's w) of the model's and the real acceleration at steps
  4..12: C-kind rows (C, PTC9, RTF) p_k - p_{k-1} of the stored p (p/pmom) and, for the real one, of lehami p_interp_series (fd_dt 1) of the real frames;
  the other rows z_k - 2 z_{k-1} + z_{k-2} of the stored tokens (frames 2, 3 real) and of the real tokens. phi = -sigma (a_model_w - a_real_w); sigma = +1
  but -1 for the small side out of range (a010). phi_tilde = mean(phi) / mean(|a_real_w|) over episodes x steps 4..12; bootstrap per set default_rng(0),
  10,000 episode draws, both means recomputed, 95 % percentile; the row value is the mean over its seeds (draw by draw for the interval).
  k_spring (mid4 rows): phi_tilde of a200, a248, a420 against d (29.3, 51.9: d = |ln(R_s / R_a160)|, R = the 100 episodes' real pixels of steps 4..12,
  counts.npz, as m4_report), through the origin: k = sum d phi / sum d^2, r2 = 1 - sum (phi - k d)^2 / sum (phi - mean phi)^2.
  -> p/m1.json, p/m1_<row>.npz (phi/<set>, a_real_w/<set>, a_model_w/<set> (20, 13), NaN at steps 0-3)
m2 (29.4, 51.7): a420, per episode Phi_k = cumsum of phi over k = 4..12 (not normalized), g_i(k) = -ln(px_roll_i(k) / px_pair_i(k)) (large side), rho = the
  Pearson of Phi and g over the nine steps, beta = the OLS slope (with intercept) of g on Phi; medians; beta's interval: default_rng(0), 10,000 episode
  draws of the median. Row: the mean of the seed medians (draw by draw for the interval); per-episode lists pooled seed by seed. -> p/m2.json
m3 (29.5, 51.8): from p/m3/<row>.npz of B, M, C: u(4.2) = g / d with g = -ln(sum px_variant / sum px_pair) over the 20 episodes and steps 4..12 and d the
  100-episode set constant; du_w = u_w - u_orig, u_r (five), du_r_mean; e = |ln(sum px / sum px_pair)| of ind (20 episodes) before and with w; E1 =
  m4_report.e1_of of z1 / copy before and with w. Row value = the mean over its seeds. -> p/m3.json
vaccel (29.7): the second difference and the p_interp_series difference are exact on a known quadratic sequence (relative 1e-10) -> p/v_accel.json
Outputs are never overwritten. No value is printed.
usage: CUDA_VISIBLE_DEVICES= python results/ptc_mech/pm_p.py probe --cond mid4 [--threads 8]
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
OUT = Path(os.environ.get("PM_P_OUT") or ROOT / "runs" / "ptc_mech" / "p")
sys.path.insert(0, str(HERE))
import pm_p_roll as PR  # noqa: E402  (labels, sets, rows; no model is loaded here)

EVTOK = ROOT / "data_ssd" / "lc6_patch" / "evaltok"
VREAD = ROOT / "runs" / "lc6_patch" / "stage0" / "vread.npz"
COUNTS = ROOT / "runs" / "lehami_cloth" / "prep" / "counts.npz"
STATS = {"mid4": ROOT / "data_ssd" / "cloth_mid4" / "token_stats.npz", "nine": ROOT / "data_ssd" / "lc6_patch" / "token_stats.npz"}
FIT = {"mid4": ["nine/a060", "nine/a080", "nine/a125", "nine/a160"],
       "nine": [f"nine/{s}" for s in ("a026", "a040", "a060", "a080", "ind", "a125", "a160", "a200", "a248")]}
SLOPE_SETS = {"mid4": ["nine/ind", "nine/a200", "nine/a248", "pr420/a420"], "nine": ["nine/ind", "pr420/a420", "ln1/a010"]}
SIGMA = {"ind": 1, "a200": 1, "a248": 1, "a420": 1, "a010": -1}
EDGE_LARGE, EDGE_SMALL = "nine/a160", "nine/a060"
RAW5 = list(range(0, 65, 5))
STEPS = list(range(4, 13))
PCA_K = 64
LAMBDAS = tuple(10.0 ** e for e in range(-3, 4))
BOOT = 10000
SEEDS = {"B": [1, 2, 3], "M": [0, 1, 2], "C": [0, 1, 2], "all9lr": [1, 2], "PTC9": [0, 1], "RTF": [0, 1, 2], "RTFq": [1]}


def sha256(p):
    return PR.sha256(p)


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def fresh(p):
    p = Path(p)
    if p.exists():
        raise SystemExit(f"{p} exists: never overwritten")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def write_json(p, obj):
    PR.write_json(fresh(p), obj)


def stats(cond):
    s = np.load(STATS[cond])
    return s["token_mean"].astype(np.float64), s["token_std"].astype(np.float64)


def real_tokens(key, rows, cond):
    """standardized real model frames (len(rows), 13, 75264) float32"""
    ev = json.load(open(EVTOK / "index.json"))
    t = np.load(EVTOK / ev["sets"][key]["file"], mmap_mode="r")
    mu, sd = stats(cond)
    x = (np.asarray(t[rows][:, RAW5], np.float64) - mu) / sd
    return x.reshape(len(rows), 13, -1).astype(np.float32)


def ln_pair(key, rows):
    """ln px_pair (rows, 13); NaN where px_pair <= 0 or not finite (left out, 51.5)"""
    px = np.asarray(np.load(VREAD)[f"px_pair/{key}"], np.float64)[rows]
    with np.errstate(all="ignore"):
        return np.where(np.isfinite(px) & (px > 0), np.log(np.where(px > 0, px, 1.0)), np.nan)


# ------------------------------------------------------------------------------------------------ probe
def ridge_cv(Z, y, folds):
    """standardized scores Z (n, k), standardized target y (n,), fold ids -> (lambda, cv errors)"""
    cv = []
    for lam in LAMBDAS:
        tot = 0.0
        for f in np.unique(folds):
            tr, va = folds != f, folds == f
            zm, ym = Z[tr].mean(0), y[tr].mean()
            Zc, yc = Z[tr] - zm, y[tr] - ym
            b = np.linalg.solve(Zc.T @ Zc / tr.sum() + lam * np.eye(Z.shape[1]), Zc.T @ yc / tr.sum())
            r = y[va] - (Z[va] - zm) @ b - ym
            tot += float(r @ r)
        cv.append(tot)
    return LAMBDAS[int(np.argmin(cv))], cv


def fit_probe(X, y, ep, k=PCA_K, block=512):
    """X (n, D) float32 fit frames, y (n,) ln px, ep (n,) fit-episode index -> probe dict"""
    n = X.shape[0]
    mean = X.astype(np.float64).mean(0)
    G = np.zeros((n, n))
    for i in range(0, n, block):
        Xi = X[i:i + block].astype(np.float64) - mean
        for j in range(i, n, block):
            Xj = X[j:j + block].astype(np.float64) - mean
            g = Xi @ Xj.T
            G[i:i + block, j:j + block] = g
            G[j:j + block, i:i + block] = g.T
    val, U = np.linalg.eigh(G)
    order = np.argsort(val)[::-1][:k]
    val, U = val[order], U[:, order]
    V = np.zeros((X.shape[1], k))
    for i in range(0, n, block):
        V += (X[i:i + block].astype(np.float64) - mean).T @ U[i:i + block]
    V /= np.sqrt(val)[None, :]
    S = U * np.sqrt(val)[None, :]                                           # scores of the fit frames
    sm, ss = S.mean(0), S.std(0)
    ym, ys = y.mean(), y.std()
    Z, yz = (S - sm) / ss, (y - ym) / ys
    lam, cv = ridge_cv(Z, yz, ep % 5)
    zm, yzm = Z.mean(0), yz.mean()
    beta = np.linalg.solve((Z - zm).T @ (Z - zm) / n + lam * np.eye(k), (Z - zm).T @ (yz - yzm) / n)
    g = ys * (V @ (beta / ss))
    return {"mean": mean, "V": V, "sm": sm, "ss": ss, "ym": ym, "ys": ys, "beta": beta, "b0": yzm - zm @ beta, "lambda": lam, "cv": cv,
            "w": (g / np.linalg.norm(g)).reshape(196, 384), "eig": val, "share": float(val.sum() / max(np.trace(G), 1e-300))}


def predict(pr, X):
    S = (X.astype(np.float64) - pr["mean"]) @ pr["V"]
    return pr["ym"] + pr["ys"] * (((S - pr["sm"]) / pr["ss"]) @ pr["beta"] + pr["b0"])


def cmd_probe(a):
    fj, fw = fresh(OUT / f"probe_{a.cond}.json"), fresh(OUT / f"probe_{a.cond}_w.npy")
    t0 = time.time()
    nfit = a.max_rows or 40
    rows_fit = np.arange(20, 20 + nfit)
    rows_hold = np.arange(0, a.max_rows or 20)
    Xs, ys, eps, dropped = [], [], [], 0
    for si, key in enumerate(FIT[a.cond]):
        x = real_tokens(key, rows_fit, a.cond)
        l = ln_pair(key, rows_fit)
        for i in range(len(rows_fit)):
            ok = np.isfinite(l[i])
            dropped += int((~ok).sum())
            Xs.append(x[i][ok])
            ys.append(l[i][ok])
            eps.append(np.full(int(ok.sum()), si * len(rows_fit) + i))
    X, y, ep = np.concatenate(Xs), np.concatenate(ys), np.concatenate(eps)
    del Xs
    pr = fit_probe(X, y, ep)
    del X
    # V-probe 1 and 3 on rows 0-19 of the fit sets
    ph, lh, corr = [], [], []
    for key in FIT[a.cond]:
        x = real_tokens(key, rows_hold, a.cond)
        l = ln_pair(key, rows_hold)
        p = predict(pr, x.reshape(-1, x.shape[-1])).reshape(l.shape)
        for i in range(len(rows_hold)):
            ok = np.isfinite(l[i])
            ph.append(p[i][ok])
            lh.append(l[i][ok])
            if ok.sum() >= 3 and np.std(p[i][ok]) > 0 and np.std(l[i][ok]) > 0:
                corr.append(float(np.corrcoef(p[i][ok], l[i][ok])[0, 1]))
    ph, lh = np.concatenate(ph), np.concatenate(lh)
    r2 = float(1 - ((lh - ph) ** 2).sum() / ((lh - lh.mean()) ** 2).sum())
    means = {}
    for key in SLOPE_SETS[a.cond]:
        x = real_tokens(key, rows_hold, a.cond)
        l = ln_pair(key, rows_hold)
        p = predict(pr, x.reshape(-1, x.shape[-1])).reshape(l.shape)
        ok = np.isfinite(l)
        means[key] = {"pred_mean": float(p[ok].mean()), "ln_px_mean": float(l[ok].mean()), "frames": int(ok.sum())}
    mx = np.array([means[k]["pred_mean"] for k in SLOPE_SETS[a.cond]])
    my = np.array([means[k]["ln_px_mean"] for k in SLOPE_SETS[a.cond]])
    slope = float(np.polyfit(mx, my, 1)[0])
    tc = float(np.median(corr)) if corr else float("nan")
    v = {"r2_heldout": r2, "slope_out": slope, "time_corr_median": tc, "passed1": r2 >= 0.80, "passed2": 0.8 <= slope <= 1.2, "passed3": tc >= 0.5}
    v["passed"] = bool(v["passed1"] and v["passed2"] and v["passed3"])
    np.save(str(fw)[:-4] + ".tmp.npy", pr["w"])
    os.replace(str(fw)[:-4] + ".tmp.npy", fw)
    rec = {"what": "P size probe and V-probe (design 29.2, 51.3-51.5)", "cond": a.cond, "lambda": pr["lambda"], "cv_sse": pr["cv"], "pca_k": PCA_K,
           "pca_share_of_fit_variance": pr["share"],
           "w_sha256": sha256(fw), "fit_sets": FIT[a.cond], "fit_rows": [int(rows_fit[0]), int(rows_fit[-1])], "fit_frames": int(len(y)),
           "fit_frames_dropped_px0": dropped, "heldout_rows": [0, int(rows_hold[-1])], "slope_sets": SLOPE_SETS[a.cond], "set_means": means,
           "v_probe": v, "stats_sha256": sha256(STATS[a.cond]), "vread_sha256": sha256(VREAD), "seconds": round(time.time() - t0, 1), "utc": utc(),
           "code_sha256": {"pm_p.py": sha256(__file__)}, "max_rows": a.max_rows}
    PR.write_json(fj, rec)
    print(f"P probe {a.cond}: written", flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ M1, M2
def accel_proj(z, w, ckind, pm=None):
    """(b, 13) the w-component of the step-k acceleration, NaN at k < 4. z (b, 13, D) tokens; pm (b, 13, D) p (C-kind)"""
    b = z.shape[0]
    out = np.full((b, 13), np.nan)
    if ckind:
        d = pm[:, 4:] - pm[:, 3:-1]
    else:
        d = z[:, 4:] - 2 * z[:, 3:-1] + z[:, 2:-2]
    out[:, 4:] = np.einsum("bkd,d->bk", d.astype(np.float64), np.asarray(w, np.float64).reshape(-1))
    return out


def real_p(x):
    """lehami p_interp_series (fd_dt 1) of the real frames: (b, 13, D) -> (b, 13, D)"""
    sys.path.insert(0, str(ROOT / "lehami" / "lehami" / "models"))
    import torch
    from lehami.derivative import p_interp_series
    return p_interp_series(torch.as_tensor(np.asarray(x, np.float32)), 1.0).numpy()


def boot_ratio(num, den, seed=0, B=BOOT):
    """episode bootstrap of mean(num) / mean(den); num, den (E,) per-episode means over equal step counts -> (point, draws)"""
    rng = np.random.default_rng(seed)
    E = len(num)
    idx = rng.integers(0, E, size=(B, E))
    return float(num.mean() / den.mean()), num[idx].mean(1) / den[idx].mean(1)


def d_of(key):
    """|ln(R_s / R_edge)|, R = the mean over the 100 episodes of the sum over steps 4..12 of the real pixels (m4_report's R and d)"""
    c = np.load(COUNTS)
    R = lambda k: np.asarray(c[f"px/{k}"], np.float64)[:, STEPS].sum() / len(c[f"px/{k}"])
    edge = EDGE_SMALL if key in ("ln1/a010", "nine/a026", "nine/a040") else EDGE_LARGE
    return float(abs(np.log(R(key) / R(edge))))


def m1_seed(row, cond, w):
    ck = PR.family(row) in PR.CKIND
    arr, per = {}, {}
    for lab, key in PR.SETS[cond].items():
        z = np.load(OUT / "tokens" / row / f"{lab}.npy").astype(np.float32)
        n = z.shape[0]
        z = z.reshape(n, 13, -1)
        x = real_tokens(key, np.arange(n), cond)
        if ck:
            pm = np.load(OUT / "pmom" / row / f"{lab}.npy").astype(np.float32).reshape(n, 13, -1)
            am = accel_proj(z, w, True, pm)
            ar = accel_proj(x, w, True, real_p(x))
        else:
            am = accel_proj(z, w, False)
            ar = accel_proj(x, w, False)
        phi = -SIGMA[lab] * (am - ar)
        arr[f"phi/{lab}"], arr[f"a_real_w/{lab}"], arr[f"a_model_w/{lab}"] = phi, ar, am
        pt, draws = boot_ratio(np.nanmean(phi[:, 4:], 1), np.nanmean(np.abs(ar[:, 4:]), 1))
        per[lab] = {"phi_tilde": pt, "ci": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))], "episodes": int(n), "_draws": draws}
    return arr, per


def cmd_m1(a):
    fj = fresh(OUT / "m1.json")
    ws = {c: np.load(OUT / f"probe_{c}_w.npy") for c in ("mid4", "nine")}
    per_seed, rows, draws = {}, {}, {}
    for cond, rlist in PR.ROWS.items():
        for row in rlist:
            fn = fresh(OUT / f"m1_{row}.npz")
            arr, per = m1_seed(row, cond, ws[cond])
            np.savez(str(fn) + ".tmp.npz", **arr)
            os.replace(str(fn) + ".tmp.npz", fn)
            draws[row] = {lab: v.pop("_draws") for lab, v in per.items()}
            per_seed[row] = per
            print(f"P m1 {row}", flush=True)
    for fam, seeds in SEEDS.items():
        labs = [f"{fam}_s{s}" for s in seeds]
        if not all(r in per_seed for r in labs):
            raise SystemExit(f"{fam}: m1 of {labs} is not complete")
        rows[fam] = {}
        for lab in per_seed[labs[0]]:
            pt = float(np.mean([per_seed[r][lab]["phi_tilde"] for r in labs]))
            dr = np.mean([draws[r][lab] for r in labs], 0)
            rows[fam][lab] = {"phi_tilde": pt, "ci": [float(np.percentile(dr, 2.5)), float(np.percentile(dr, 97.5))],
                              "episodes": per_seed[labs[0]][lab]["episodes"]}
    ks = {}
    dd = {lab: d_of(PR.SETS["mid4"][lab]) for lab in ("a200", "a248", "a420")}
    for fam in [f for f in ("B", "M", "C") if f in rows]:
        pts = [[dd[lab], rows[fam][lab]["phi_tilde"]] for lab in ("a200", "a248", "a420")]
        d, f = np.array(pts).T
        k = float((d * f).sum() / (d * d).sum())
        sst = ((f - f.mean()) ** 2).sum()
        ks[fam] = {"k": k, "r2": float(1 - ((f - k * d) ** 2).sum() / sst) if sst > 0 else None, "points": pts}
    rec = {"what": "M1 (design 29.3, 51.1, 51.2, 51.6, 51.9)", "seeds": SEEDS, "sigma": SIGMA, "rows": rows, "per_seed": per_seed, "k_spring": ks,
           "d": dd, "probe_w_sha256": {c: sha256(OUT / f"probe_{c}_w.npy") for c in ws}, "bootstrap": {"draws": BOOT, "rng": "default_rng(0) per set"},
           "utc": utc(), "code_sha256": {"pm_p.py": sha256(__file__), "pm_p_roll.py": sha256(PR.__file__)}}
    PR.write_json(fj, rec)
    print("P m1: written", flush=True)
    return 0


def m2_seed(row):
    z = np.load(OUT / f"m1_{row}.npz")
    phi = z["phi/a420"][:, 4:]
    px = np.load(OUT / "px" / row / "a420.npy")[:, 4:]
    pair = np.asarray(np.load(VREAD)["px_pair/pr420/a420"], np.float64)[: px.shape[0], 4:]
    g = -np.log(px / pair)
    Phi = np.cumsum(phi, 1)
    rho, beta = [], []
    for i in range(phi.shape[0]):
        rho.append(float(np.corrcoef(Phi[i], g[i])[0, 1]))
        beta.append(float(np.polyfit(Phi[i], g[i], 1)[0]))
    rho, beta = np.array(rho), np.array(beta)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(beta), size=(BOOT, len(beta)))
    bd = np.median(beta[idx], 1)
    return {"rho_median": float(np.median(rho)), "beta_median": float(np.median(beta)),
            "beta_ci": [float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))], "rho_per_episode": rho.tolist(),
            "beta_per_episode": beta.tolist(), "_draws": bd}


def cmd_m2(a):
    fj = fresh(OUT / "m2.json")
    per, rows = {}, {}
    for cond, rlist in PR.ROWS.items():
        for row in rlist:
            per[row] = {"a420": m2_seed(row)}
    for fam, seeds in SEEDS.items():
        labs = [f"{fam}_s{s}" for s in seeds]
        dr = np.mean([per[r]["a420"]["_draws"] for r in labs], 0)
        rows[fam] = {"a420": {"rho_median": float(np.mean([per[r]["a420"]["rho_median"] for r in labs])),
                              "beta_median": float(np.mean([per[r]["a420"]["beta_median"] for r in labs])),
                              "beta_ci": [float(np.percentile(dr, 2.5)), float(np.percentile(dr, 97.5))],
                              "rho_per_episode": sum((per[r]["a420"]["rho_per_episode"] for r in labs), []),
                              "beta_per_episode": sum((per[r]["a420"]["beta_per_episode"] for r in labs), [])}}
    for r in per:
        per[r]["a420"].pop("_draws")
    PR.write_json(fj, {"what": "M2 (design 29.4, 51.7)", "seeds": SEEDS, "rows": rows, "per_seed": per, "row_value": "mean of the seed medians",
                       "utc": utc(), "code_sha256": {"pm_p.py": sha256(__file__)}})
    print("P m2: written", flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ M3, V-accel
def cmd_m3(a):
    fj = fresh(OUT / "m3.json")
    sys.path.insert(0, str(ROOT / "results" / "cloth_mid4"))
    import m4_report as MR
    vr = np.load(VREAD)
    d = d_of("pr420/a420")
    per, rows = {}, {}
    for fam in [f for f in ("B", "M", "C") if f in SEEDS]:
        for s in SEEDS[fam]:
            row = f"{fam}_s{s}"
            z = np.load(OUT / "m3" / f"{row}.npz")
            n = z["px/orig/a420"].shape[0]
            pair = np.asarray(vr["px_pair/pr420/a420"], np.float64)[:n, 4:].sum()
            pair_i = np.asarray(vr["px_pair/nine/ind"], np.float64)[:n, 4:].sum()
            u = lambda v: float(-np.log(z[f"px/{v}/a420"][:, 4:].sum() / pair) / d)
            e = lambda v: float(abs(np.log(z[f"px/{v}/ind"][:, 4:].sum() / pair_i)))
            ur = [u(f"r{i}") for i in range(5)]
            rec = {"u_orig": u("orig"), "u_w": u("w"), "du_w": u("w") - u("orig"), "u_r": ur, "du_r_mean": float(np.mean(ur) - u("orig")),
                   "e_ind_before": e("orig"), "e_ind_after_w": e("w"), "E1_before": float(MR.e1_of(z["z1/orig/ind"], z["z1/copy/ind"])),
                   "E1_after_w": float(MR.e1_of(z["z1/w/ind"], z["z1/copy/ind"]))}
            rec["random_dirs_sha256"] = json.load(open(OUT / "m3" / f"{row}.json"))["random_dirs_sha256"]
            per[row] = rec
        keys = [k for k in per[f"{fam}_s{SEEDS[fam][0]}"] if k != "random_dirs_sha256"]
        rows[fam] = {k: (np.mean([per[f"{fam}_s{s}"][k] for s in SEEDS[fam]], 0).tolist()) for k in keys}
    PR.write_json(fj, {"what": "M3 (design 29.5, 51.8)", "seeds": {k: SEEDS[k] for k in ("B", "M", "C") if k in SEEDS}, "d_a420": d, "rows": rows, "per_seed": per,
                       "utc": utc(), "code_sha256": {"pm_p.py": sha256(__file__)}})
    print("P m3: written", flush=True)
    return 0


def cmd_vaccel(a):
    fj = fresh(OUT / "v_accel.json")
    rng = np.random.default_rng(0)
    t = np.arange(13, dtype=np.float64)[None, :, None]
    c0, c1, c2 = rng.normal(size=(3, 3, 1, 7))
    x = c0 + c1 * t + c2 * t ** 2
    a2 = accel_proj(x, np.ones(7), False)
    e2 = float(np.nanmax(np.abs(a2[:, 4:] - 2 * c2.sum(-1))) / np.abs(2 * c2.sum(-1)).max())
    p = real_p(x)
    ap = accel_proj(x, np.ones(7), True, p)
    ep = float(np.nanmax(np.abs(ap[:, 4:] - 2 * c2.sum(-1))) / np.abs(2 * c2.sum(-1)).max())
    rec = {"check": "V-accel (29.7): on a + b t + c t^2, the second difference and the difference of p_interp_series give 2c (relative 1e-10; "
                    "float32 inside p_interp_series: 1e-5)", "rel_err_second_diff": e2, "rel_err_p_diff": ep,
           "passed": bool(e2 < 1e-10 and ep < 1e-5), "utc": utc()}
    PR.write_json(fj, rec)
    print(f"V-accel passed {rec['passed']}", flush=True)
    return 0 if rec["passed"] else 3


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--cond", required=True, choices=("mid4", "nine"))
    p.add_argument("--max_rows", type=int, default=0, help="tests: rows per set")
    for name in ("m1", "m2", "m3", "vaccel"):
        sub.add_parser(name)
    a = ap.parse_args(argv)
    return {"probe": cmd_probe, "m1": cmd_m1, "m2": cmd_m2, "m3": cmd_m3, "vaccel": cmd_vaccel}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
