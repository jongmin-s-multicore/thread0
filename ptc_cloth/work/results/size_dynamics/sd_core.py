"""Size as a dynamics parameter: the sums of design results/lab/design/20261202_size_as_dynamics/design.md 3 (Coder 2026-12-02). Pure functions (torch float64 on
the CPU); sd_run.py gives the tokens, sd_report.py pools the sums.

Per episode (frames standardized with LC6-patch Stage 0's token_stats.npz, one frame = 196 x 384 values as one vector):
  y (13, D) the real frames 0..12; yh (9, D) the one step of frames 4..12; yh2 (9, D) the same with the pair episode's action of step k - 1.
  Delta_k = y_k - y_(k-1), Deltahat_k = yh_k - y_(k-1) (k = 4..12); centred per episode: Delta~ = Delta - mean_k(Delta), Deltahat~ likewise.
  per step k: ip = <Deltahat~, Delta~>, nn = ||Delta~||^2, hh = ||Deltahat~||^2, dd = ||yh - yh2||^2, dh = ||Deltahat||^2, raw = ||Delta||^2
  per episode: bias = ||mean_k(Deltahat) - mean_k(Delta)||^2 (the constant offset the centring removes, narrative)
  E_n (V-floor, design 10 1): per frame ||(z - y) / token_std||^2 of a CPU encoding z of the same frame against the stored token y (enc_noise)
Pooled per size: G = sum ip / sum nn, r = sum ip / sqrt(sum nn sum hh), A = sum dd / sum dh.
"""
import numpy as np
import torch

STEPS = list(range(4, 13))
KEYS = ("ip", "nn", "hh", "dd", "dh", "raw")


def centred(x):
    """(b, 9, D) -> minus the mean over the 9 steps, per episode"""
    return x - x.mean(1, keepdim=True)


@torch.no_grad()
def step_sums(y, yh, yh2):
    """y (b, 13, D), yh, yh2 (b, 9, D) standardized (any float dtype) -> {key: (b, 9) float64 numpy} and bias (b,)"""
    y, yh, yh2 = y.double(), yh.double(), yh2.double()
    prev = y[:, 3:12]
    d, dhat = y[:, 4:13] - prev, yh - prev
    dc, hc = centred(d), centred(dhat)
    out = {"ip": (hc * dc).sum(-1), "nn": (dc * dc).sum(-1), "hh": (hc * hc).sum(-1), "dd": ((yh - yh2) ** 2).sum(-1), "dh": (dhat * dhat).sum(-1),
           "raw": (d * d).sum(-1)}
    bias = ((dhat.mean(1) - d.mean(1)) ** 2).sum(-1)
    return {k: v.numpy() for k, v in out.items()}, bias.numpy()


@torch.no_grad()
def enc_noise(z, y):
    """z, y (..., D) standardized: a second encoding and the stored token of the same frames -> (...) ||z - y||^2 float64"""
    return ((z.double() - y.double()) ** 2).sum(-1).numpy()


def pooled(S, mask=None):
    """S {key: (n, 9)} (one size; mask (n, 9) bool of the cells used) -> G, r, A and the sums; None where a denominator is 0 or a used cell is not finite"""
    m = np.ones_like(np.asarray(S["nn"]), bool) if mask is None else np.asarray(mask, bool)
    s = {k: np.asarray(S[k], np.float64)[m] for k in KEYS if k in S}
    bad = {k: int((~np.isfinite(v)).sum()) for k, v in s.items()}
    out = {"cells": int(m.sum()), "nonfinite": bad, **{f"sum_{k}": float(v.sum()) for k, v in s.items()}}
    if any(bad.values()):
        return dict(out, G=None, r=None, A=None)
    ip, nn, hh = out["sum_ip"], out["sum_nn"], out["sum_hh"]
    out["G"] = ip / nn if nn > 0 else None
    out["r"] = ip / np.sqrt(nn * hh) if nn > 0 and hh > 0 else None
    out["A"] = out["sum_dd"] / out["sum_dh"] if "sum_dd" in out and out["sum_dh"] > 0 else None
    return out


MIN_STEPS = 3


def slope_centred(pred, real, mask=None):
    """pred, real (n, 9) changes (e.g. ln px), centred per episode over its used steps -> slope sum(p~ r~) / sum(r~^2), cosine, and the counts; a step is used when
    mask (default all) and both values are finite; an episode with fewer than MIN_STEPS used steps is left out (design 10 3)"""
    p, r = np.asarray(pred, np.float64), np.asarray(real, np.float64)
    m = np.isfinite(p) & np.isfinite(r) if mask is None else (np.asarray(mask, bool) & np.isfinite(p) & np.isfinite(r))
    num = den = pp = 0.0
    used_eps = used_cells = 0
    for i in range(p.shape[0]):
        if m[i].sum() < MIN_STEPS:
            continue
        used_eps, used_cells = used_eps + 1, used_cells + int(m[i].sum())
        pi, ri = p[i, m[i]], r[i, m[i]]
        pi, ri = pi - pi.mean(), ri - ri.mean()
        num, den, pp = num + float(pi @ ri), den + float(ri @ ri), pp + float(pi @ pi)
    return {"slope": num / den if den > 0 else None, "cos": num / np.sqrt(den * pp) if den > 0 and pp > 0 else None, "cells_used": used_cells,
            "pairs_left_out": int(p.size - m.sum()), "episodes_used": used_eps, "episodes_left_out": int(p.shape[0] - used_eps)}


def px_mask(*pxs, min_px=6):
    """(n, 9) pixel counts -> the (episode, step) pairs where every count is >= min_px (MIN_PX, design 10 3)"""
    m = np.ones(np.shape(pxs[0]), bool)
    for x in pxs:
        x = np.asarray(x, np.float64)
        m &= np.isfinite(x) & (x >= min_px)
    return m


# ---------- verdict (design 5 with 10 4, 10 5) ----------
MARGIN_MIN, NO_DIFF, BAND_MIN = 0.10, 0.05, 7
TRUE, FALSE, UNDET, NOTJUDGED = "참", "거짓", "가르지 못함", "판정하지 않음"
SIGN_WORDS = {-1: "덜 반응한다 (무겁거나 뻣뻣한 천처럼)", 1: "더 반응한다 (가볍거나 무른 천처럼)"}
FALSE_SENTENCE = "범위 밖에서도 반응은 범위 안과 같고, 넓이의 오차는 반응이 아닌 곳 (일정한 치우침) 에서 온다"


def band_delta(g_in, g_o):
    """g_in {size: G or None} of the in-range sizes that passed their check, g_o the out-of-range G -> band, delta (None: fewer than BAND_MIN sizes or no G)"""
    vals = [v for v in g_in.values() if v is not None and np.isfinite(v)]
    if len(vals) < BAND_MIN or g_o is None or not np.isfinite(g_o):
        return {"band": None, "delta": None, "sizes_in_band": len(vals)}
    lo, hi = min(vals), max(vals)
    d = 0.0 if lo <= g_o <= hi else (g_o - lo if g_o < lo else g_o - hi)
    return {"band": [lo, hi], "delta": float(d), "sizes_in_band": len(vals)}


def verdict(deltas, seeds):
    """deltas {label: delta or None} of every planned run-checkpoint of a row (None: no band, V-device failed, diverged: in the denominator, neither condition),
    seeds {label: seed} -> the mark of design 5"""
    n = len(deltas)
    sv = {}
    for lab, d in deltas.items():
        if d is not None:
            sv.setdefault(seeds[lab], []).append(d)
    out = {"n": n, "seed_values": {s: float(np.mean(v)) for s, v in sv.items()}}
    seed_set = sorted(set(seeds.values()))
    if len(seed_set) != 2 or any(s not in sv for s in seed_set):
        out.update(mark=UNDET, why="seed 값 없음 (N_o 를 낼 수 없음)", counts={"with_delta": sum(d is not None for d in deltas.values())})
        return out
    N = abs(out["seed_values"][seed_set[0]] - out["seed_values"][seed_set[1]])
    m = max(MARGIN_MIN, 2 * N)
    neg = sum(1 for d in deltas.values() if d is not None and d <= -m)
    pos = sum(1 for d in deltas.values() if d is not None and d >= m)
    same = sum(1 for d in deltas.values() if d is not None and abs(d) < NO_DIFF)
    out.update(N_o=N, m_o=m, counts={"less": neg, "more": pos, "same": same, "none": sum(d is None for d in deltas.values())})
    half = n / 2
    if neg > half or pos > half:
        sg = -1 if neg > half else 1
        out.update(mark=TRUE, sign=sg, sentence=SIGN_WORDS[sg])
    elif same > half:
        out.update(mark=FALSE, sentence=FALSE_SENTENCE)
    else:
        out.update(mark=UNDET, why=f"덜 {neg}, 더 {pos}, 같음 {same}, 값 없음 {out['counts']['none']} / {n}")
    return out


def ln_change(px_k, px_prev):
    """(n, 9) pixel counts of frame k and of frame k - 1 -> ln(px_k / px_prev), NaN where either is 0 or not finite"""
    a, b = np.asarray(px_k, np.float64), np.asarray(px_prev, np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.log(a) - np.log(b)
    v[~((a > 0) & (b > 0) & np.isfinite(a) & np.isfinite(b))] = np.nan
    return v
