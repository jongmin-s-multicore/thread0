"""PT-C mechanism, F1: how much of the real token acceleration a velocity-squared term explains (design results/lab/design/20261208_ptc_mechanism/design.md
14.2, 17.3, 17.5; checks V-sg, V-ridge, V-pca (14.6, 17.4); Lab's order 2026-12-08; Coder). CPU, numpy only, no model. dino_wm env.

Data (14.2, 17.5). Every trajectory is in the standardized token space of its condition; model frames are raw 0, 5, .., 60 for cloth (13 frames) and every
stored frame for parabola (32 frames).
  mid4      fit: the mid4 training list (data_ssd/cloth_mid4/cache, index.json), per size a060, a080, a125, a160 the first 100 episodes by episode number
            (400); tokens of the mid4 cache, standardized with data_ssd/cloth_mid4/token_stats.npz (29ad454f); actions = the cache's train_actions.npy (the
            dataset's normalized actions). values: the LC6-patch eval tokens (data_ssd/lc6_patch/evaltok) of nine/a060, a080, a125, a160 (the test videos,
            100 each), the same standardization; actions = eval_sets.h5 raw actions z-scored with the mid4 cache's action_mean / action_std (lc6p_eval.fs_actions'
            rule, NaN -> 0). Described also: pr420/a420 (4.2x) with the same fit.
  nine      fit: the all9 training list (data_ssd/lc6_patch/cache), per size of the nine the first 45 by number (405); LC6-patch statistics
            (data_ssd/lc6_patch/token_stats.npz) and that cache's action statistics. values: nine/* (900). Described also: pr420/a420.
  parabola  fit: PW-patch stored train tokens, videos 0..399 (pieces: tsat_store/train_tokens.npy rows 0-299, f1_store/train_tokens_300_399.npy); values:
            the eval tokens (store/eval_tokens.npy) of group ID (make_report.groups: radius and velocity both "id", 176 videos); PW-patch statistics
            (store/token_stats.npz). No action.
Method (14.2):
  - q: the token (384) minus the fit tokens' mean, times the first K = 16 principal axes of the fit tokens (all model frames of the fit episodes; eigh of
    the 384 x 384 covariance; each axis signed so its largest-magnitude entry is positive).
  - q dot, q ddot: Savitzky-Golay, window 5, order 2, centred, step 1 model frame: d1 = (-2, -1, 0, 1, 2) / 10, d2 = (2, -1, -2, -1, 2) / 7. Frames 2 .. T-3.
  - u (cloth): the 30 actions of model step k (raw 5k .. 5k+4, the step that leaves frame k; lc6p_eval.fs_actions' joining) for the sample at frame k,
    reduced to the first 8 principal axes of the fit episodes' steps 0..11 (same sign rule).
  - features, every token of a frame one sample (no token position): (a) q, u, q⊗q upper triangle (136), q⊗u (128); (a') + q dot; (b) + q dot ⊗ q dot
    upper triangle (136). Parabola: the same without u. Features and the target q ddot (16) standardized with the fit samples' mean and standard deviation.
  - ridge with an unpenalized intercept: minimize mean squared error + lambda |beta|^2 over the standardized features, i.e. (Z^T Z / n + lambda I) beta =
    Z^T Y / n with Z, Y centred on the training samples. lambda from 1e-3, 1e-2, .., 1e3 by 5-fold cross-validation over the fit episodes (fold = the
    episode's place in the fit list modulo 5), per variant, the smallest pooled validation squared error over the 16 standardized targets; then refit on
    every fit episode. Everything above uses the fit episodes only (V-pca, V-ridge).
  - R^2 on the value episodes: 1 - sum_d SSE_d / sum_d SST_d over the 16 standardized targets (the variance-weighted mean of the per-dimension R^2), SST
    about the value set's own mean. Per episode the sums (n, sum y, sum y^2, SSE per variant) are kept, so the bootstrap (episodes only, default_rng(0),
    10,000, percentile 95 %) recomputes R^2(a), R^2(a'), R^2(b) and dR2_vel = R^2(b) - R^2(a') with the fit fixed (17.5).
  - Also written (17.3): the share of the fit tokens' variance and of the fit samples' q ddot variance (in the 384 channels) on the 16 axes.
Commands (outputs never overwritten; runs/ptc_mech/f1/):
  run   --cond mid4|nine|parabola  -> f1/<cond>.json (fit record, lambdas, shares, R^2 and intervals per value set) and f1/<cond>.npz (per-episode sums,
        bootstrap arrays of dR2_vel, PCA axes, coefficients)
  vsg   V-sg on a known quadratic sequence (relative 1e-10) -> f1/v_sg.json
  diff  dR2_vel(cloth mid4) - dR2_vel(parabola), the two bootstraps paired by draw (independent episode sets) -> f1/diff.json
No value is printed by run (keys and counts only).
usage:
  CUDA_VISIBLE_DEVICES= python results/ptc_mech/pm_f1.py run --cond mid4 [--threads 8] [--max_fit N --max_val N --out_dir DIR]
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
ROOT = Path(os.environ.get("DINO_WORK") or HERE.parents[1])
OUT = Path(os.environ.get("PM_F1_OUT") or ROOT / "runs" / "ptc_mech" / "f1")
K, KU = 16, 8
LAMBDAS = tuple(10.0 ** e for e in range(-3, 4))
NFOLD = 5
BOOT = 10000
D1 = np.array([-2, -1, 0, 1, 2], np.float64) / 10.0
D2 = np.array([2, -1, -2, -1, 2], np.float64) / 7.0
RAW5 = list(range(0, 65, 5))
M4 = ROOT / "data_ssd" / "cloth_mid4"
LC6 = ROOT / "data_ssd" / "lc6_patch"
EVTOK = LC6 / "evaltok"
EVAL_H5 = ROOT / "data_ssd" / "lehami_cloth" / "eval_sets.h5"
PW = ROOT / "data_ssd" / "pw_patch" / "solver_xfer" / "host4" / "pw"
PW_TRAIN = [(PW / "tsat_store" / "train_tokens.npy", 0, 300), (PW / "f1_store" / "train_tokens_300_399.npy", 300, 400)]
PW_EVAL = PW / "store" / "eval_tokens.npy"
PW_STATS = PW / "store" / "token_stats.npz"
PW_PARAMS = ROOT / "data_ssd" / "lewm_phyworld" / "parabola_eval.npz"
MID4_SIZES = ("a060", "a080", "a125", "a160")
NINE = ("a026", "a040", "a060", "a080", "ind", "a125", "a160", "a200", "a248")
SPLIT = {**{f"nine/{s}": f"{s}_test" for s in NINE}, "pr420/a420": "a420_pair_n1"}   # lehami_cloth/lc_common.SETS (the folder of each value set)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write_json(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    os.replace(tmp, p)


def fresh(p):
    p = Path(p)
    if p.exists():
        raise SystemExit(f"{p} exists: never overwritten")
    return p


def number(name):
    return int("".join(ch for ch in Path(name).stem if ch.isdigit()))


# ------------------------------------------------------------------------------------------------ SG, PCA, features
def sg(x):
    """x (T, ...) -> (q dot, q ddot) at frames 2 .. T-3 (Savitzky-Golay window 5, order 2, centred)"""
    T = x.shape[0]
    w = np.lib.stride_tricks.sliding_window_view(x, 5, axis=0)            # (T-4, ..., 5)
    return w @ D1, w @ D2


def pca_axes(s, ss, n, k):
    """sums of x, x x^T over n samples -> (mean, axes (d, k), eigenvalues (d,) descending), each axis signed by its largest-magnitude entry"""
    mean = s / n
    cov = ss / n - np.outer(mean, mean)
    val, vec = np.linalg.eigh(cov)
    order = np.argsort(val)[::-1]
    val, vec = val[order], vec[:, order]
    sign = np.sign(vec[np.abs(vec).argmax(0), np.arange(vec.shape[1])])
    sign[sign == 0] = 1.0
    return mean, vec[:, :k] * sign[:k], val


TRI = np.triu_indices(K)


def features(q, qd, u):
    """q, qd (n, 16), u (n, 8) or None -> (X (n, F), column slices of the variants a, a1 (a'), b)"""
    n = q.shape[0]
    qq = (q[:, :, None] * q[:, None, :])[:, TRI[0], TRI[1]]
    parts = [q] + ([u] if u is not None else []) + [qq] + ([(q[:, :, None] * u[:, None, :]).reshape(n, -1)] if u is not None else [])
    na = sum(p.shape[1] for p in parts)
    vv = (qd[:, :, None] * qd[:, None, :])[:, TRI[0], TRI[1]]
    X = np.concatenate(parts + [qd, vv], 1)
    return X, {"a": np.arange(na), "a1": np.arange(na + K), "b": np.arange(X.shape[1])}


# ------------------------------------------------------------------------------------------------ sources
class Source:
    """episodes of one data set: .items (ids), .load(i) -> (tokens (T, 196, 384) float32 standardized, actions (T, 30) float32 or None)"""

    def __init__(self, label, items, loader, meta):
        self.label, self.items, self._load, self.meta = label, items, loader, meta

    def load(self, i):
        return self._load(self.items[i])

    def __len__(self):
        return len(self.items)


def stats_of(path):
    s = np.load(path)
    return s["token_mean"].astype(np.float32), s["token_std"].astype(np.float32)


def cache_source(label, cache, stats_path, sizes, per_size, max_n=0):
    ix = json.load(open(cache / "index.json"))
    eps = ix["sets"]["train"]["episodes"]
    chosen = []
    for s in sizes:
        mine = sorted((e for e in eps if e["size"] == s), key=lambda e: number(e["name"]))
        if len(mine) < per_size:
            raise SystemExit(f"{cache}: {s} has {len(mine)} episodes, fewer than {per_size}")
        chosen += mine[:per_size]
    if max_n:
        chosen = chosen[:max_n]
    tok = np.load(cache / "train_tokens.npy", mmap_mode="r")
    act = np.load(cache / "train_actions.npy", mmap_mode="r")
    mu, sd = stats_of(stats_path)

    def load(e):
        if e["n_obs"] != 65 or e["n_act"] < 60:
            raise SystemExit(f"{e['split']}/{e['name']}: n_obs {e['n_obs']}, n_act {e['n_act']}")
        x = (np.asarray(tok[e["offset"] + np.array(RAW5)], np.float32) - mu) / sd
        a = np.nan_to_num(np.asarray(act[e["a_offset"]: e["a_offset"] + 60], np.float32), nan=0.0).reshape(12, 30)
        return x, a
    meta = {"cache": str(cache), "index_sha256": sha256(cache / "index.json"), "stats": str(stats_path), "stats_sha256": sha256(stats_path),
            "sizes": list(sizes), "per_size": per_size, "episodes": [f"{e['split']}/{e['name']}" for e in chosen], "token_path": ix.get("token_path"),
            "code_sha256": ix.get("code_sha256")}
    return Source(label, chosen, load, meta)


def eval_source(label, keys, stats_path, action_stats, max_n=0):
    import h5py
    ev = json.load(open(EVTOK / "index.json"))
    mu, sd = stats_of(stats_path)
    amean, astd = (np.asarray(v, np.float32) for v in action_stats)
    items = []
    for key in keys:
        names = ev["sets"][key]["names"]
        n = min(len(names), max_n) if max_n else len(names)
        items += [(key, i, names[i]) for i in range(n)]
    toks = {key: np.load(EVTOK / ev["sets"][key]["file"], mmap_mode="r") for key in keys}
    acts = {}
    with h5py.File(EVAL_H5, "r") as f:
        for key in keys:
            g = f[key]
            h5n = [x.decode() if isinstance(x, bytes) else str(x) for x in g["names"][:]]
            nn = len(ev["sets"][key]["names"])
            if h5n[:nn] != ev["sets"][key]["names"]:
                raise SystemExit(f"{key}: the names of eval_sets.h5 and the token index differ")
            acts[key] = np.asarray(g["action"][: nn * 65], np.float32).reshape(nn, 65, -1)

    def load(it):
        key, i, _ = it
        x = (np.asarray(toks[key][i][RAW5], np.float32) - mu) / sd
        a = np.nan_to_num((acts[key][i] - amean) / astd, nan=0.0)[:60].reshape(12, 30)
        return x, a
    meta = {"evaltok": str(EVTOK), "evaltok_index_sha256": sha256(EVTOK / "index.json"), "evaltok_code_sha256": ev.get("code_sha256"),
            "file_sha256": {k: ev["sets"][k].get("sha256") for k in keys}, "eval_h5": str(EVAL_H5), "stats": str(stats_path),
            "stats_sha256": sha256(stats_path), "keys": list(keys), "episodes": [f"{SPLIT[k]}/{nm}" for k, _, nm in items],
            "splits": {k: SPLIT[k] for k in keys}}
    return Source(label, items, load, meta)


def pw_sources(max_fit=0, max_val=0):
    mu, sd = stats_of(PW_STATS)
    n_fit = max_fit or 400
    need = [(p, a, b) for p, a, b in PW_TRAIN if a < n_fit]
    for p, _, _ in need:
        if not p.exists():
            raise SystemExit(f"{p} is not there (the parabola fit needs train videos 0..{n_fit - 1})")
    pieces = [(np.load(p, mmap_mode="r"), a, b) for p, a, b in need]

    def load_fit(i):
        for arr, a, b in pieces:
            if a <= i < b:
                return (np.asarray(arr[i - a], np.float32) - mu) / sd, None
        raise SystemExit(f"parabola train video {i} is not in the stored pieces")
    sys.path.insert(0, str(ROOT / "results" / "phyworld"))
    from make_report import groups
    params = np.load(PW_PARAMS)["params"]
    rc, vc = groups(params)
    ids = [int(v) for v in np.where((rc == "id") & (vc == "id"))[0]]
    if max_val:
        ids = ids[:max_val]
    ev = np.load(PW_EVAL, mmap_mode="r")

    def load_val(i):
        return (np.asarray(ev[i], np.float32) - mu) / sd, None
    meta_fit = {"pieces": [{"file": str(p), "rows": [a, b], "sha256": sha256(p)} for p, a, b in need], "stats": str(PW_STATS),
                "stats_sha256": sha256(PW_STATS), "videos": list(range(n_fit))}
    meta_val = {"file": str(PW_EVAL), "stats_sha256": sha256(PW_STATS), "params": str(PW_PARAMS), "params_sha256": sha256(PW_PARAMS),
                "group": "ID (radius and velocity both id)", "videos": ids}
    return Source("parabola_fit", list(range(n_fit)), load_fit, meta_fit), {"ID": Source("ID", ids, load_val, meta_val)}


def sources(cond, max_fit=0, max_val=0):
    if cond == "mid4":
        ix = json.load(open(M4 / "cache" / "index.json"))
        fit = cache_source("mid4_fit", M4 / "cache", M4 / "token_stats.npz", MID4_SIZES, 100, max_fit)
        astat = (ix["action_mean"], ix["action_std"])
        vals = {"in_range": eval_source("in_range", [f"nine/{s}" for s in MID4_SIZES], M4 / "token_stats.npz", astat, max_val),
                "x4.2": eval_source("x4.2", ["pr420/a420"], M4 / "token_stats.npz", astat, max_val)}
        return fit, vals
    if cond == "nine":
        ix = json.load(open(LC6 / "cache" / "index.json"))
        fit = cache_source("nine_fit", LC6 / "cache", LC6 / "token_stats.npz", NINE, 45, max_fit)
        astat = (ix["action_mean"], ix["action_std"])
        vals = {"nine": eval_source("nine", [f"nine/{s}" for s in NINE], LC6 / "token_stats.npz", astat, max_val),
                "x4.2": eval_source("x4.2", ["pr420/a420"], LC6 / "token_stats.npz", astat, max_val)}
        return fit, vals
    if cond == "parabola":
        return pw_sources(max_fit, max_val)
    raise SystemExit(f"unknown condition {cond}")


# ------------------------------------------------------------------------------------------------ fit and evaluation
def episode_samples(x, a, P):
    """one episode -> (X (n, F), Y (n, 16)) with the fit's PCA; x (T, 196, 384), a (T', 30) or None"""
    T = x.shape[0]
    q = (x.reshape(T, -1, x.shape[-1]) - P["mean"]) @ P["axes"]               # (T, 196, 16)
    qd, qdd = sg(q)                                                          # (T-4, 196, 16)
    qc = q[2: T - 2]
    n_tok = q.shape[1]
    u = None
    if a is not None:
        steps = np.arange(2, T - 2)
        uk = (a[steps] - P["umean"]) @ P["uaxes"]                            # (T-4, 8)
        u = np.repeat(uk[:, None, :], n_tok, 1).reshape(-1, KU)
    X, cols = features(qc.reshape(-1, K), qd.reshape(-1, K), u)
    return X, qdd.reshape(-1, K), cols


def fit(src, log=print):
    """the fit (fit episodes only): PCA, action PCA, feature and target statistics, lambda by 5-fold CV, coefficients"""
    d = None
    s_tok = ss_tok = None
    s_dd = ss_dd = None
    n_tok = n_dd = 0
    s_u = ss_u = None
    n_u = 0
    for i in range(len(src)):
        x, a = src.load(i)
        T = x.shape[0]
        flat = x.reshape(-1, x.shape[-1]).astype(np.float64)
        if d is None:
            d = flat.shape[1]
            s_tok, ss_tok, s_dd, ss_dd = np.zeros(d), np.zeros((d, d)), np.zeros(d), np.zeros((d, d))
        s_tok += flat.sum(0)
        ss_tok += flat.T @ flat
        n_tok += flat.shape[0]
        _, xdd = sg(x.astype(np.float64))
        f2 = xdd.reshape(-1, d)
        s_dd += f2.sum(0)
        ss_dd += f2.T @ f2
        n_dd += f2.shape[0]
        if a is not None:
            av = a.astype(np.float64)
            if s_u is None:
                s_u, ss_u = np.zeros(av.shape[1]), np.zeros((av.shape[1], av.shape[1]))
            s_u += av.sum(0)
            ss_u += av.T @ av
            n_u += av.shape[0]
    mean, axes, val = pca_axes(s_tok, ss_tok, n_tok, K)
    cov_dd = ss_dd / n_dd - np.outer(s_dd / n_dd, s_dd / n_dd)
    P = {"mean": mean, "axes": axes, "token_share": float(val[:K].sum() / val.sum()),
         "qdd_share": float(np.trace(axes.T @ cov_dd @ axes) / np.trace(cov_dd))}
    if s_u is not None:
        umean, uaxes, uval = pca_axes(s_u, ss_u, n_u, KU)
        P.update(umean=umean, uaxes=uaxes, action_share=float(uval[:KU].sum() / uval.sum()))
    else:
        P.update(umean=None, uaxes=None)
    log(f"F1 fit {src.label}: PCA from {len(src)} episodes")
    G = None
    for i in range(len(src)):
        x, a = src.load(i)
        X, Y, cols = episode_samples(x, a, P)
        f = i % NFOLD
        if G is None:
            F = X.shape[1]
            G = {"n": np.zeros(NFOLD), "sx": np.zeros((NFOLD, F)), "xx": np.zeros((NFOLD, F, F)), "sy": np.zeros((NFOLD, K)),
                 "xy": np.zeros((NFOLD, F, K)), "yy": np.zeros((NFOLD, K))}
        G["n"][f] += X.shape[0]
        G["sx"][f] += X.sum(0)
        G["xx"][f] += X.T @ X
        G["sy"][f] += Y.sum(0)
        G["xy"][f] += X.T @ Y
        G["yy"][f] += (Y * Y).sum(0)
    n = G["n"].sum()
    mx, my = G["sx"].sum(0) / n, G["sy"].sum(0) / n
    sx = np.sqrt(np.maximum(G["xx"].sum(0).diagonal() / n - mx ** 2, 0))
    sy = np.sqrt(np.maximum(G["yy"].sum(0) / n - my ** 2, 0))
    if np.any(sx == 0) or np.any(sy == 0):
        raise SystemExit("a feature or target has zero variance in the fit samples")
    P.update(fmean=mx, fstd=sx, ymean=my, ystd=sy)
    model = {"P": P, "cols": {k: v.tolist() for k, v in cols.items()}, "lambda": {}, "cv_sse": {}, "beta": {}, "intercept": {}}
    for var, c in cols.items():
        sse = []
        for lam in LAMBDAS:
            tot = 0.0
            for f in range(NFOLD):
                tr = [g for g in range(NFOLD) if g != f]
                b, b0 = solve(G, tr, c, lam, P)
                tot += val_sse(G, f, c, b, b0, P)
            sse.append(tot)
        best = LAMBDAS[int(np.argmin(sse))]
        b, b0 = solve(G, list(range(NFOLD)), c, best, P)
        model["lambda"][var], model["cv_sse"][var], model["beta"][var], model["intercept"][var] = best, sse, b, b0
    model["n_fit_samples"] = int(n)
    return model


def zstats(G, folds, c, P):
    """standardized centred normal equations of the folds: Z^T Z / n, Z^T Y / n, means of z and y"""
    n = G["n"][folds].sum()
    sx = G["sx"][folds].sum(0)[c]
    xx = G["xx"][folds].sum(0)[np.ix_(c, c)]
    sy = G["sy"][folds].sum(0)
    xy = G["xy"][folds].sum(0)[c]
    m, s, my, sdy = P["fmean"][c], P["fstd"][c], P["ymean"], P["ystd"]
    zmean = (sx / n - m) / s
    ymn = (sy / n - my) / sdy
    zz = ((xx / n - np.outer(sx / n, sx / n)) / s[:, None]) / s[None, :]
    zy = ((xy / n - np.outer(sx / n, sy / n)) / s[:, None]) / sdy[None, :]
    return n, zz, zy, zmean, ymn


def solve(G, folds, c, lam, P):
    _, zz, zy, zmean, ymn = zstats(G, folds, c, P)
    b = np.linalg.solve(zz + lam * np.eye(len(c)), zy)
    return b, ymn - zmean @ b


def val_sse(G, f, c, b, b0, P):
    """sum over samples of fold f and the 16 targets of (y_z - z b - b0)^2, from the fold's sums"""
    n = G["n"][f]
    m, s, my, sdy = P["fmean"][c], P["fstd"][c], P["ymean"], P["ystd"]
    sz = (G["sx"][f][c] - n * m) / s
    xx = G["xx"][f][np.ix_(c, c)]
    sxr = G["sx"][f][c]
    zz = (xx - np.outer(sxr, m) - np.outer(m, sxr) + n * np.outer(m, m)) / np.outer(s, s)
    syz = (G["sy"][f] - n * my) / sdy
    yy = (G["yy"][f] - 2 * my * G["sy"][f] + n * my ** 2) / sdy ** 2
    xy = G["xy"][f][c]
    zy = (xy - np.outer(m, G["sy"][f]) - np.outer(sxr, my) + n * np.outer(m, my)) / np.outer(s, sdy)
    # sum (y - zb - b0)^2 = yy - 2 b^T zy - 2 b0 syz + b^T zz b + 2 b0 (sz b) + n b0^2, per target
    r = yy - 2 * np.einsum("fk,fk->k", b, zy) - 2 * b0 * syz + np.einsum("fk,fg,gk->k", b, zz, b) + 2 * b0 * (sz @ b) + n * b0 ** 2
    return float(r.sum())


def evaluate(model, src):
    """per value episode: n, sum y_z, sum y_z^2 (16 each) and SSE (16) per variant"""
    P = model["P"]
    out = {"n": [], "sy": [], "yy": [], **{f"sse_{v}": [] for v in model["cols"]}}
    for i in range(len(src)):
        x, a = src.load(i)
        X, Y, _ = episode_samples(x, a, P)
        yz = (Y - P["ymean"]) / P["ystd"]
        out["n"].append(X.shape[0])
        out["sy"].append(yz.sum(0))
        out["yy"].append((yz * yz).sum(0))
        for v, c in model["cols"].items():
            z = (X[:, c] - P["fmean"][c]) / P["fstd"][c]
            r = yz - (z @ model["beta"][v] + model["intercept"][v])
            out[f"sse_{v}"].append((r * r).sum(0))
    return {k: np.asarray(v, np.float64) for k, v in out.items()}


def r2_from(stats, w=None):
    """R^2 per variant from per-episode sums; w (B, E) episode counts of bootstrap draws, or None for the set itself"""
    if w is None:
        w = np.ones((1, len(stats["n"])))
    n = w @ stats["n"]
    sy, yy = w @ stats["sy"], w @ stats["yy"]
    sst = (yy - sy ** 2 / n[:, None]).sum(1)
    return {v: 1.0 - (w @ stats[f"sse_{v}"]).sum(1) / sst for v in ("a", "a1", "b")}


def bootstrap(stats, seed=0, B=BOOT):
    rng = np.random.default_rng(seed)
    E = len(stats["n"])
    w = np.zeros((B, E))
    idx = rng.integers(0, E, size=(B, E))
    for bi in range(B):
        w[bi] = np.bincount(idx[bi], minlength=E)
    return r2_from(stats, w)


def summary(stats):
    r = {k: float(v[0]) for k, v in r2_from(stats).items()}
    bs = bootstrap(stats)
    d = bs["b"] - bs["a1"]
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    rec = {"episodes": int(len(stats["n"])), "samples": int(stats["n"].sum()), "R2_a": r["a"], "R2_a1": r["a1"], "R2_b": r["b"],
           "dR2_vel": r["b"] - r["a1"], "ci95": {"R2_a": ci(bs["a"]), "R2_a1": ci(bs["a1"]), "R2_b": ci(bs["b"]), "dR2_vel": ci(d)},
           "bootstrap": {"draws": BOOT, "rng": "default_rng(0)", "resampled": "value episodes only; PCA, standardization, lambda, coefficients fixed"}}
    return rec, d


# ------------------------------------------------------------------------------------------------ commands
def cmd_run(a):
    from threadpoolctl import threadpool_limits
    out_dir = Path(a.out_dir) if a.out_dir else OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    fj, fn = fresh(out_dir / f"{a.cond}.json"), fresh(out_dir / f"{a.cond}.npz")
    t0 = time.time()
    with threadpool_limits(a.threads):
        fit_src, vals = sources(a.cond, a.max_fit, a.max_val)
        overlap = sorted(set(map(str, fit_src.meta.get("episodes", []))) & {e for v in vals.values() for e in v.meta.get("episodes", [])})
        model = fit(fit_src)
        P = model["P"]
        rec = {"what": "F1 (design 14.2, 17.3)", "cond": a.cond, "utc": utc(), "fit": fit_src.meta, "fit_episodes": len(fit_src),
               "fit_samples": model["n_fit_samples"], "K": K, "KU": KU if P["uaxes"] is not None else None, "lambda_grid": list(LAMBDAS),
               "lambda": model["lambda"], "cv_sse": model["cv_sse"], "features": {v: len(c) for v, c in model["cols"].items()},
               "pca": {"token_share": P["token_share"], "qdd_share": P["qdd_share"], "action_share": P.get("action_share")},
               "gate_17_3": {"R2_b_min": 0.10, "qdd_share_min": 0.50}, "overlap_fit_value": overlap, "values": {},
               "code_sha256": {"pm_f1.py": sha256(__file__)}, "max_fit": a.max_fit, "max_val": a.max_val}
        if overlap:
            raise SystemExit(f"fit and value episodes overlap: {overlap[:3]}")
        arr = {"pca_mean": P["mean"], "pca_axes": P["axes"], "fmean": P["fmean"], "fstd": P["fstd"], "ymean": P["ymean"], "ystd": P["ystd"]}
        if P["uaxes"] is not None:
            arr.update(u_mean=P["umean"], u_axes=P["uaxes"])
        for v in model["cols"]:
            arr[f"beta/{v}"], arr[f"intercept/{v}"] = model["beta"][v], model["intercept"][v]
        for lab, src in vals.items():
            st = evaluate(model, src)
            rec["values"][lab], d = summary(st)
            rec["values"][lab]["meta"] = src.meta
            for k, v in st.items():
                arr[f"{lab}/{k}"] = v
            arr[f"{lab}/boot_dR2_vel"] = d
            print(f"F1 {a.cond} {lab}: {len(src)} episodes", flush=True)
    rec["seconds"] = round(time.time() - t0, 1)
    np.savez(str(fn) + ".tmp.npz", **arr)
    os.replace(str(fn) + ".tmp.npz", fn)
    write_json(fj, rec)
    print(f"F1 {a.cond}: written {fj.name}, {fn.name}", flush=True)
    return 0


def cmd_vsg(a):
    out = fresh(Path(a.out))
    rng = np.random.default_rng(0)
    T = 13
    t = np.arange(T, dtype=np.float64)
    c0, c1, c2 = rng.normal(size=(3, 7, 5))
    x = c0 + c1 * t[:, None, None] + c2 * t[:, None, None] ** 2
    qd, qdd = sg(x)
    tc = t[2: T - 2][:, None, None]
    e1 = np.abs(qd - (c1 + 2 * c2 * tc)).max() / np.abs(c1 + 2 * c2 * tc).max()
    e2 = np.abs(qdd - 2 * c2).max() / np.abs(2 * c2).max()
    rec = {"check": "V-sg (14.6): SG window 5 order 2 on a + b t + c t^2", "rel_err_qdot": float(e1), "rel_err_qddot": float(e2),
           "passed": bool(e1 < 1e-10 and e2 < 1e-10), "frames": f"2 .. {T - 3}", "utc": utc()}
    write_json(out, rec)
    print(f"V-sg passed {rec['passed']}", flush=True)
    return 0 if rec["passed"] else 3


def cmd_diff(a):
    out = fresh(Path(a.out))
    c = np.load(OUT / "mid4.npz")["in_range/boot_dR2_vel"]
    p = np.load(OUT / "parabola.npz")["ID/boot_dR2_vel"]
    jc, jp = json.load(open(OUT / "mid4.json")), json.load(open(OUT / "parabola.json"))
    d = c - p
    rec = {"what": "dR2_vel(cloth mid4 in range) - dR2_vel(parabola ID) (14.2, described)", "value": jc["values"]["in_range"]["dR2_vel"] - jp["values"]["ID"]["dR2_vel"],
           "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], "pairing": "draw b of each bootstrap (default_rng(0) each; independent sets)",
           "inputs_sha256": {"mid4.npz": sha256(OUT / "mid4.npz"), "parabola.npz": sha256(OUT / "parabola.npz")}, "utc": utc()}
    write_json(out, rec)
    print("F1 diff written", flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--cond", required=True, choices=("mid4", "nine", "parabola"))
    r.add_argument("--threads", type=int, default=8)
    r.add_argument("--max_fit", type=int, default=0, help="tests: the first N fit episodes")
    r.add_argument("--max_val", type=int, default=0, help="tests: the first N episodes of each value set key")
    r.add_argument("--out_dir", default="")
    v = sub.add_parser("vsg")
    v.add_argument("--out", default=str(OUT / "v_sg.json"))
    d = sub.add_parser("diff")
    d.add_argument("--out", default=str(OUT / "diff.json"))
    a = ap.parse_args(argv)
    return {"run": cmd_run, "vsg": cmd_vsg, "diff": cmd_diff}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
