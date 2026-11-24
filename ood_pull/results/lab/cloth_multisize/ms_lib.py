"""Shared code of the cloth multisize analysis: data, run table, bootstrap weights and the measures of Appendix A of
results/lab/design/20261112_cloth_multisize/design.md (Coder, 2026-11-12). CPU, numpy only. No verdict is written here.

Data. A "part" is one npz of repro/eval/cloth_size_eval2.py (or the old eval_all_seeds.npz of cloth_size_eval.py, old keys only). A label in a part is
<run>_e<epoch> (run: s0, a026_s1, mid4_s1, ...); a label without the suffix is an old label and means epoch 15 (meta models[label][1]). Every label is
measured with the arrays of its own part (real frames, encoder -> decoder frames and the copy error come from the same process as the prediction).

Bootstrap. Episodes of one size are resampled with replacement: rows of a weight matrix W (draws + 1, n), row 0 is the point estimate (all ones),
the other rows are multinomial counts, default_rng([BOOT_SEED, size index]). Ratios and slopes use 2,000 draws, means 10,000 (design section 7).
Percentile interval: 2.5 and 97.5 of the draws, NaN draws left out and counted.

Measures (all per size and label, episodes e = 0..n-1, model steps k = 0..12)
  P_roll   sum_k=1..12 mean_e px_roll / sum_k=1..12 mean_e px_real           (size_ratio of results_seeds.json)
  P_1      sum_k=2..12 mean_e px_ahead1 / sum_k=2..12 mean_e px_real          (size_ratio_1)
  E1       mean_e [ mean_k=1..12 z1 / mean_k=1..12 z1/copy ]                  (z1_rel)
  beta, gamma   sum zb / sum z1/copy and sum zc / sum z1/copy over e and k = 1..12
  M-MSE    mean_e 1e3 mean_k=1..12 mmse
  g1       one step, A.3: pairs (e, k = 2..12) with c_real(k), c_real(k-1), c_one(k), c_recon(k-1) all present; X = c_real(k) - c_real(k-1), Y = c_one(k) - c_recon(k-1),
           pooled slope of Y on X with an intercept per axis (x, y)
  G(k), G  rollout, A.3: step k uses the episodes with c_real(k), c_real(0), c_roll(k), c_recon(0) present; X = c_real(k) - c_real(0), Y = c_roll(k) - c_recon(0);
           G(k) = slope of Y on X over the episodes and both axes with the means of step k, G = (sum_k numerators) / (sum_k denominators), k = 1..12
  e        sum_k sum_e |c_roll(k) - c_real(k)| / sum_k sum_e |c_real(k) - c_real(0)|, the same episodes and steps as G
  Rows without a model: Real (prediction = real: Y = X, error 0), Enc->Dec (prediction = c_recon: one step Y = c_recon(k) - c_recon(k-1), rollout Y = c_recon(k) - c_recon(0)),
  copy (one step Y = 0, rollout Y = 0, the error uses c_recon(0)).
Missing pairs: candidates minus used pairs (one step: n x 11, rollout: n x 12).
"""
import hashlib
import json
import os
import re

import numpy as np

ROOT = os.environ["DINO_WORK"]
SIZES = ["a026", "a040", "a060", "a080", "ind", "a125", "a160", "a200", "a248"]
AREA = {"a026": 0.26, "a040": 0.40, "a060": 0.60, "a080": 0.80, "ind": 1.00, "a125": 1.25, "a160": 1.60, "a200": 2.00, "a248": 2.48}
# run -> (arm, seed). Seed k of every configuration starts from the same initial weights (results/cloth_sim_exp/analyze_seeds.py).
RUNS = {"s0": ("ind_only", 0), "s1": ("ind_only", 1), "s2": ("ind_only", 2),
        "a026": ("ind_a026", 0), "a026_s1": ("ind_a026", 1), "a026_s2": ("ind_a026", 2),
        "a248": ("ind_a248", 0), "a248_s1": ("ind_a248", 1), "a248_s2": ("ind_a248", 2),
        "a026a248": ("ref", 0), "a026a248_s1": ("ref", 1), "a026a248_s2": ("ref", 2),
        "mid4_s1": ("mid4", 1), "mid4_s2": ("mid4", 2)}
ARMS = ["ind_only", "ind_a026", "ind_a248", "ref", "mid4"]
TRAINED = {"ind_only": ["ind"], "ind_a026": ["a026", "ind"], "ind_a248": ["ind", "a248"], "ref": ["a026", "ind", "a248"], "mid4": ["a060", "a080", "a125", "a160"]}
OBJ_KEYS = {"cloth": ("cx", "cy"), "blue": ("bx", "by")}
BOOT_SEED, B_RATIO, B_MEAN = 0, 2000, 10000


def case_of(arm, size):
    """T trained size, O another size of a model that saw one size, I untrained size inside the trained range, B size beyond the range (design 3.1)"""
    tr = TRAINED[arm]
    if size in tr:
        return "T"
    if len(tr) == 1:
        return "O"
    a = [AREA[s] for s in tr]
    return "I" if min(a) < AREA[size] < max(a) else "B"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_label(label, meta_models):
    """-> run, epoch. New labels end with _e<epoch>; an old label is a run name and its epoch comes from the part's meta."""
    m = re.fullmatch(r"(.+)_e(\d+)", label)
    if m:
        return m.group(1), int(m.group(2))
    return label, int(meta_models[label][1])


class Part:
    def __init__(self, path):
        z = np.load(path)
        self.path, self.sha256 = os.path.abspath(path), sha256(path)
        self.meta = json.loads(str(z["meta"]))
        self.z = {k: z[k] for k in z.files if k != "meta"}
        self.sizes = [s for s in SIZES if f"{s}/kf" in self.z]
        self.labels = list(self.meta["models"])
        self.gpu = self.meta.get("gpu_name")

    def has(self, size, key):
        return f"{size}/{key}" in self.z

    def arr(self, size, key):
        return self.z[f"{size}/{key}"].astype(np.float64)


class Data:
    """parts merged: label -> (part, run, arm, seed, epoch)"""

    def __init__(self, paths):
        self.parts = [Part(p) for p in paths]
        self.label = {}
        for part in self.parts:
            for lab in part.labels:
                assert lab not in self.label, f"label {lab} is in two parts"
                run, ep = parse_label(lab, part.meta["models"])
                assert run in RUNS, f"unknown run {run} (label {lab})"
                self.label[lab] = {"part": part, "run": run, "arm": RUNS[run][0], "seed": RUNS[run][1], "epoch": ep}
        self.sizes = [s for s in SIZES if any(s in p.sizes for p in self.parts)]

    def labels_of(self, arm=None, epoch=None, size=None):
        return [l for l, v in self.label.items() if (arm is None or v["arm"] == arm) and (epoch is None or v["epoch"] == epoch) and (size is None or size in v["part"].sizes)]

    def reference_part(self, size):
        """the part that supplies the Enc->Dec and Real rows of a size: the first by file name that has the size"""
        return sorted((p for p in self.parts if size in p.sizes), key=lambda p: p.path)[0]


# ---------------------------------------------------------------- bootstrap -----------------------------------------------------------------
def weights(n, draws, size):
    """(draws + 1, n): row 0 ones, then multinomial counts of a resample with replacement. Fixed generator per size."""
    rng = np.random.default_rng([BOOT_SEED, SIZES.index(size), draws])
    W = np.ones((draws + 1, n))
    W[1:] = rng.multinomial(n, np.full(n, 1.0 / n), size=draws)
    return W


def band(v):
    """value, lo, hi, number of NaN draws of a vector of draws (element 0 is the point estimate)"""
    v = np.asarray(v, float)
    d = v[1:][np.isfinite(v[1:])]
    lo, hi = (np.percentile(d, [2.5, 97.5]) if len(d) else (np.nan, np.nan))
    return {"value": v[0], "lo": float(lo), "hi": float(hi), "nan_draws": int(len(v) - 1 - len(d))}


# ---------------------------------------------------------------- size and error --------------------------------------------------------------
def ratio_of_sums(num, den, steps, W):
    """sum over steps of the weighted mean of num / the same of den, one value per row of W (the factor 1 / sum W cancels)"""
    a, b = (W @ num[:, steps]).sum(1), (W @ den[:, steps]).sum(1)
    with np.errstate(all="ignore"):
        return a / b


def weighted_mean(v, W):
    return (W @ v) / W.sum(1)


def e1_episode(z1, copy):
    with np.errstate(all="ignore"):
        return np.nanmean(z1[:, 1:13], 1) / np.nanmean(copy[:, 1:13], 1)


def size_error_rows(P, size, label, W2, W10):
    """P_roll, P_1, E1, beta, gamma, M-MSE of one label; each a list of draws (element 0 is the point value)"""
    px, real = P.arr(size, f"px/{label}"), P.arr(size, "px/real")
    out = {"P_roll": ratio_of_sums(px, real, slice(1, 13), W2), "P_1": ratio_of_sums(P.arr(size, f"ahead1/{label}"), real, slice(2, 13), W2)}
    cp = P.arr(size, "z1/copy")
    out["E1"] = weighted_mean(e1_episode(P.arr(size, f"z1/{label}"), cp), W10)
    out["M_MSE"] = weighted_mean(1e3 * np.nanmean(P.arr(size, f"mmse/{label}")[:, 1:13], 1), W10)
    if P.has(size, f"zb/{label}"):
        out["beta"] = ratio_of_sums(P.arr(size, f"zb/{label}"), cp, slice(1, 13), W2)
        out["gamma"] = ratio_of_sums(P.arr(size, f"zc/{label}"), cp, slice(1, 13), W2)
    return out


def size_error_rows_reference(P, size, W2, W10):
    """Real, Enc->Dec and copy rows of the size and error measures"""
    real, rec, cp = P.arr(size, "px/real"), P.arr(size, "px/recon"), P.arr(size, "z1/copy")
    one = np.ones(len(W2))
    return {"real": {"P_roll": one, "P_1": one, "E1": 0 * np.ones(len(W10)), "beta": one, "gamma": one},
            "recon": {"P_roll": ratio_of_sums(rec, real, slice(1, 13), W2), "P_1": ratio_of_sums(rec, real, slice(2, 13), W2)},
            "copy": {"E1": np.ones(len(W10)), "beta": 0 * one, "gamma": 0 * one}}


# ---------------------------------------------------------------- motion ----------------------------------------------------------------------
def centres(P, size, kind, obj, one=False):
    """(n, 13, 2): centre (x, y) of cloth or blue. kind: real, recon or a label (its rollout; one=True: its one-step prediction)"""
    kx, ky = OBJ_KEYS[obj]
    s = "1" if one else ""
    return np.stack([P.arr(size, f"{kx}{s}/{kind}"), P.arr(size, f"{ky}{s}/{kind}")], -1)


def present(*c):
    m = np.ones(c[0].shape[:2], bool)
    for a in c:
        m &= np.isfinite(a).all(-1)
    return m


def pooled_slope(X, Y, ep, W):
    """slope of Y on X with an intercept per axis, pairs pooled: X, Y (pairs, 2), ep (pairs,) episode of every pair, W (rows, n) weights -> (rows,), intercepts of row 0.
    Per episode the sums n, sum x, sum y, sum x^2, sum xy of both axes are taken once, so a row of W is a weighted sum of them (the same value as the centred formula)."""
    n = W.shape[1]
    cnt = np.bincount(ep, minlength=n).astype(float)
    cols = [cnt]
    for a in range(2):
        x, y = X[:, a], Y[:, a]
        cols += [np.bincount(ep, x, n), np.bincount(ep, y, n), np.bincount(ep, x * x, n), np.bincount(ep, x * y, n)]
    T = W @ np.stack(cols, 1)
    S = T[:, 0]
    num = den = 0.0
    mean = []
    with np.errstate(all="ignore"):
        for a in range(2):
            sx, sy, sxx, sxy = (T[:, 1 + 4 * a + i] for i in range(4))
            num = num + (sxy - sx * sy / S)
            den = den + (sxx - sx * sx / S)
            mean.append((sx[0] / S[0], sy[0] / S[0]))
        g = num / den
    return g, [float(m_y - g[0] * m_x) for m_x, m_y in mean]


def one_step_motion(real, recon, pred, W, row="model"):
    """g1 of one object. real, recon, pred (n, 13, 2); row: model (pred = one-step centres), real, recon (Enc->Dec), copy"""
    n = len(real)
    ks = np.arange(2, 13)
    Xa = real[:, ks] - real[:, ks - 1]
    if row == "model":
        Ya, m = pred[:, ks] - recon[:, ks - 1], present(real[:, ks], real[:, ks - 1], pred[:, ks], recon[:, ks - 1])
    elif row == "real":
        Ya, m = Xa, present(real[:, ks], real[:, ks - 1])
    elif row == "recon":
        Ya, m = recon[:, ks] - recon[:, ks - 1], present(real[:, ks], real[:, ks - 1], recon[:, ks], recon[:, ks - 1])
    else:
        Ya, m = np.zeros_like(Xa), present(real[:, ks], real[:, ks - 1], recon[:, ks - 1])
    ep = np.broadcast_to(np.arange(n)[:, None], m.shape)[m]
    g, icpt = pooled_slope(Xa[m], Ya[m], ep, W)
    return {"g1": g, "intercept_px": icpt, "pairs": int(m.sum()), "candidates": int(m.size), "missing": int(m.size - m.sum())}


def rollout_motion(real, recon, pred, W, row="model"):
    """G(k), G and e of one object. pred (n, 13, 2) rollout centres for row model"""
    n = len(real)
    ks = np.arange(1, 13)
    Xa = real[:, ks] - real[:, [0]]
    if row == "model":
        Ya, m = pred[:, ks] - recon[:, [0]], present(real[:, ks], real[:, [0]], pred[:, ks], recon[:, [0]])
        err = np.linalg.norm(pred[:, ks] - real[:, ks], axis=-1)
    elif row == "real":
        Ya, m = Xa, present(real[:, ks], real[:, [0]])
        err = np.zeros(m.shape)
    elif row == "recon":
        Ya, m = recon[:, ks] - recon[:, [0]], present(real[:, ks], real[:, [0]], recon[:, ks], recon[:, [0]])
        err = np.linalg.norm(recon[:, ks] - real[:, ks], axis=-1)
    else:
        Ya, m = np.zeros_like(Xa), present(real[:, ks], real[:, [0]], recon[:, [0]])
        err = np.linalg.norm(recon[:, [0]] - real[:, ks], axis=-1)
    Xa, Ya = np.where(m[..., None], Xa, 0.0), np.where(m[..., None], Ya, 0.0)  # missing cells get weight 0 and must not carry NaN into the sums
    err = np.where(m, err, 0.0)
    Gk = np.full((len(W), 12), np.nan)
    num_t = np.zeros(len(W))
    den_t = np.zeros(len(W))
    with np.errstate(all="ignore"):
        for i in range(12):
            pw = W * m[:, i][None]
            S = pw.sum(1)
            num = den = 0.0
            for a in range(2):
                mx, my = (pw * Xa[:, i, a]).sum(1) / S, (pw * Ya[:, i, a]).sum(1) / S
                dx = Xa[:, i, a][None] - mx[:, None]
                num = num + (pw * dx * (Ya[:, i, a][None] - my[:, None])).sum(1)
                den = den + (pw * dx * dx).sum(1)
            Gk[:, i] = num / den
            num_t, den_t = num_t + num, den_t + den
        dist = np.where(m, np.linalg.norm(real[:, ks] - real[:, [0]], axis=-1), 0.0)
        e = (W @ err).sum(1) / (W @ dist).sum(1)
        centre_err = err.sum(0) / m.sum(0)  # point estimate per step, px
        G_all = num_t / den_t
    return {"G_k": Gk, "G": G_all, "e": e, "pairs": int(m.sum()), "candidates": int(m.size), "missing": int(m.size - m.sum()), "centre_error_px_per_step": centre_err}


def motion_rows(P, size, label, obj, W2):
    """g1, G(k), G, e of one label"""
    real, recon = centres(P, size, "real", obj), centres(P, size, "recon", obj)
    one = one_step_motion(real, recon, centres(P, size, label, obj, one=True), W2)
    roll = rollout_motion(real, recon, centres(P, size, label, obj), W2)
    return one, roll


def motion_reference_rows(P, size, obj, W2):
    """Real, Enc->Dec and copy rows of the motion measures"""
    real, recon = centres(P, size, "real", obj), centres(P, size, "recon", obj)
    return {row: (one_step_motion(real, recon, None, W2, row), rollout_motion(real, recon, None, W2, row)) for row in ("real", "recon", "copy")}
