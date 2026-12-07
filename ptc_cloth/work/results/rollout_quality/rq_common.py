"""In-range rollout quality in the DINOv2 token space: the shared measures (design results/lab/design/20261202_inrange_rollout_quality/design.md 4-6, 12, 13;
Engineer criteria results/lab/shared/engineer/20261202_inrange_rollout_quality.md; Coder 2026-12-02). numpy, scipy.

Regions (4.1, C4): the real frame k's cloth mask (cloth_size_eval2.objects of to_u8 of the frame) cut into 14 x 14 cells of 16 x 16 pixels.
  C_k cloth cells: the cloth pixel fraction of the cell >= 0.25. B_k background cells: no cloth pixel in the cell and in its 8 neighbours inside the grid.
  The rest (border) counts in D_all only.
Per (episode, step) sums (pooled later as ratios of sums, design 13 4):
  d_all, d_C, d_B  sums of 1 - cos(yhat_i, y_i) over the cells (raw tokens, 384), with n_all = 196, n_C, n_B
  l2_all, l2_C, l2_B  sums over the cells of the mean squared difference of the standardized tokens (token_stats.npz token_mean, token_std; narrative)
  P_hat_<band>, P_y_<band>, P_err_<band>  sums of |F|^2 over the band, F = numpy.fft.fft2 of each channel of the standardized 14 x 14 x 384 grid, summed over channels
  M  ||mean(yhat) - mean(y)||^2 / 384 in the mean-token standardization (token_stats.npz mean_mean, mean_std); mean over the 196 raw tokens
Bands (4.2, C5): kappa = sqrt(kx^2 + ky^2), kx, ky = fftfreq(14) x 14; DC kappa = 0, low 0 < kappa <= 2, mid 2 < kappa <= 4.5, high kappa > 4.5.
Pooled (C6): D_X = sum d_X / sum n_X, R_b = sum P_hat_b / sum P_y_b, E_b = sum P_err_b / sum P_y_b, b = 1 - R_high, M = mean of M; a kept cell that is not finite
  is counted and no pooled value is given (Engineer 4, 06:42:14Z; the unpaired L-swap cells are left out by the mask).
"""
import numpy as np

G, CELL, VIS = 14, 16, 384
BANDS = ("DC", "low", "mid", "high")
C_FRAC = 0.25
KEYS = ("d_all", "n_all", "d_C", "n_C", "d_B", "n_B", "l2_all", "l2_C", "l2_B", "M") + tuple(f"P_{w}_{b}" for w in ("hat", "y", "err") for b in BANDS)


def band_masks(g=G):
    k = np.fft.fftfreq(g) * g
    kap = np.sqrt(k[:, None] ** 2 + k[None, :] ** 2)
    return {"DC": kap == 0, "low": (kap > 0) & (kap <= 2), "mid": (kap > 2) & (kap <= 4.5), "high": kap > 4.5}


BAND = band_masks()


def regions(mask):
    """mask (224, 224) bool -> C (196,) bool, B (196,) bool (row-major 14 x 14 cells, the DINOv2 patch order)"""
    from scipy.ndimage import maximum_filter
    m = np.asarray(mask, bool)
    assert m.shape == (G * CELL, G * CELL), m.shape
    frac = m.reshape(G, CELL, G, CELL).mean((1, 3))
    anyc = frac > 0
    near = maximum_filter(anyc.astype(np.uint8), size=3, mode="constant", cval=0) > 0
    return (frac >= C_FRAC).ravel(), (~near).ravel()


def one_minus_cos(yhat, y):
    """(196, 384) raw tokens -> (196,) float64"""
    a, b = np.asarray(yhat, np.float64), np.asarray(y, np.float64)
    return 1.0 - (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))


def power(xs):
    """standardized tokens (196, 384) -> P (14, 14) = sum over channels of |fft2|^2"""
    F = np.fft.fft2(np.asarray(xs, np.float64).reshape(G, G, -1), axes=(0, 1))
    return (np.abs(F) ** 2).sum(-1)


def measure(yhat, y, C, B, stats):
    """one (episode, step): yhat, y raw tokens (196, 384), C, B (196,) bool, stats {token_mean, token_std, mean_mean, mean_std} -> {key: float}"""
    d = one_minus_cos(yhat, y)
    mu, sd = stats["token_mean"], stats["token_std"]
    sh, sy = (np.asarray(yhat, np.float64) - mu) / sd, (np.asarray(y, np.float64) - mu) / sd
    l2 = ((sh - sy) ** 2).mean(-1)
    out = {"d_all": float(d.sum()), "n_all": float(d.size), "d_C": float(d[C].sum()), "n_C": float(C.sum()), "d_B": float(d[B].sum()), "n_B": float(B.sum()),
           "l2_all": float(l2.sum()), "l2_C": float(l2[C].sum()), "l2_B": float(l2[B].sum())}
    for w, P in (("hat", power(sh)), ("y", power(sy)), ("err", power(sh - sy))):
        for b in BANDS:
            out[f"P_{w}_{b}"] = float(P[BAND[b]].sum())
    mm = (np.asarray(yhat, np.float64).mean(0) - np.asarray(y, np.float64).mean(0)) / stats["mean_std"]
    out["M"] = float((mm ** 2).sum() / VIS)
    return out


def mean_token_of(tok):
    """the evaluation's mean token: float16 tokens cast to float32, mean over the 196 (lc6p_common.mean_token)"""
    return np.asarray(tok, np.float16).astype(np.float32).mean(-2)


def pooled(S, mask=None):
    """S {key: array (any shape)} -> pooled values; mask (same shape, bool) keeps some (episode, step) cells (design 13 4: ratios of sums). Engineer 4 (06:42:14Z):
    a kept cell that is not finite is never dropped: the count per key goes to "nonfinite" and no pooled value is given ("valid": False)"""
    sel = lambda k: (np.asarray(S[k], np.float64)[mask] if mask is not None else np.asarray(S[k], np.float64).ravel())  # noqa: E731
    bad = {k: int((~np.isfinite(sel(k))).sum()) for k in KEYS}
    names = ["D_all", "D_C", "D_B", "L2_all", "L2_C", "L2_B"] + [f"{x}_{b}" for b in BANDS for x in ("R", "E")] + ["b", "M"]
    out = {"nonfinite": {k: v for k, v in bad.items() if v}, "valid": not any(bad.values())}
    if not out["valid"]:
        out.update({k: None for k in names})
        return out
    tot = lambda k: float(np.sum(sel(k)))  # noqa: E731
    div = lambda a, b: a / b if b > 0 else None  # noqa: E731
    out.update({"D_all": div(tot("d_all"), tot("n_all")), "D_C": div(tot("d_C"), tot("n_C")), "D_B": div(tot("d_B"), tot("n_B")),
                "L2_all": div(tot("l2_all"), tot("n_all")), "L2_C": div(tot("l2_C"), tot("n_C")), "L2_B": div(tot("l2_B"), tot("n_B"))})
    for b in BANDS:
        out[f"R_{b}"] = div(tot(f"P_hat_{b}"), tot(f"P_y_{b}"))
        out[f"E_{b}"] = div(tot(f"P_err_{b}"), tot(f"P_y_{b}"))
    out["b"] = None if out["R_high"] is None else 1.0 - out["R_high"]
    m = sel("M")
    out["M"] = float(np.mean(m)) if m.size else None
    return out


def empty(shape):
    return {k: np.full(shape, np.nan) for k in KEYS}


def put(S, idx, vals):
    for k, v in vals.items():
        S[k][idx] = v


def swap_partner(px, numbers, tol=0.05):
    """px (episodes,) cloth pixel counts at one step, numbers (episodes,) episode numbers -> partner index per episode or -1 (design 5.2, 12 5, C7):
    candidates e' != e with |ln(px_e' / px_e)| <= tol; the closest px; ties -> the smaller episode number"""
    px = np.asarray(px, np.float64)
    out = np.full(len(px), -1, int)
    for e in range(len(px)):
        if not (np.isfinite(px[e]) and px[e] > 0):
            continue
        best = None
        for j in range(len(px)):
            if j == e or not (np.isfinite(px[j]) and px[j] > 0):
                continue
            if abs(np.log(px[j] / px[e])) > tol:
                continue
            key = (abs(px[j] - px[e]), int(numbers[j]))
            if best is None or key < best[0]:
                best = (key, j)
        if best is not None:
            out[e] = best[1]
    return out


def blur(vis, sigma):
    """vis (n, 3, 224, 224) float32 in [-1, 1] -> Gaussian blur per channel (scipy gaussian_filter, mode reflect, truncate 4.0; design 13 1)"""
    from scipy.ndimage import gaussian_filter
    v = np.asarray(vis, np.float32)
    return np.stack([gaussian_filter(x, sigma=(0, sigma, sigma), mode="reflect", truncate=4.0) for x in v]).astype(np.float32)


def erase(vis, masks, grow=3):
    """vis (n, 3, 224, 224), masks (n, 224, 224) bool -> the pixels outside the mask grown by `grow` pixels (3 x 3 square, `grow` times: a 7 x 7 square for 3) set to
    that outside region's per-channel median of the frame (design 13 2)"""
    from scipy.ndimage import binary_dilation
    v = np.array(vis, np.float32, copy=True)
    for i in range(len(v)):
        grown = binary_dilation(np.asarray(masks[i], bool), structure=np.ones((3, 3), bool), iterations=grow)
        out = ~grown
        if out.any():
            med = np.median(v[i][:, out], axis=1)
            v[i][:, out] = med[:, None]
    return v


def tblur(tok):
    """tokens (196, 384) -> 3 x 3 mean over the token grid per channel, edges replicated (scipy uniform_filter mode nearest)"""
    from scipy.ndimage import uniform_filter
    t = np.asarray(tok, np.float64).reshape(G, G, -1)
    return uniform_filter(t, size=(3, 3, 1), mode="nearest").reshape(G * G, -1)


# ------------------------------------------------------------------ section 6: classes and verdicts
TH_WRONG, TH_RIGHT, N_SIZES_MIN = 0.5, 0.25, 5


def classes(per_size, ladder, checks):
    """per_size {size: pooled values of the model (D_C, D_B, b)}, ladder {size: {"D_C_swap", "D_B_erase", "b1", "b2", "swap_short": bool}},
    checks {"V-blur", "V-swap", "V-erase": bool} -> the classes of design 6 with 12 1 (a short swap size has no S_C)"""
    sizes = list(per_size)
    S_C = {s: (None if ladder[s]["swap_short"] or not ladder[s]["D_C_swap"] or per_size[s]["D_C"] is None else per_size[s]["D_C"] / ladder[s]["D_C_swap"])
           for s in sizes}
    S_B = {s: (None if not ladder[s]["D_B_erase"] or per_size[s]["D_B"] is None else per_size[s]["D_B"] / ladder[s]["D_B_erase"]) for s in sizes}
    b = {s: per_size[s]["b"] for s in sizes}
    cnt = lambda f: sum(1 for s in sizes if f(s))  # noqa: E731
    ge = lambda a, b: a is not None and b is not None and a >= b  # noqa: E731  (a missing value never meets a condition)
    le = lambda a, b: a is not None and b is not None and a <= b  # noqa: E731
    out = {"S_C": S_C, "S_B": S_B, "b": b, "used": dict(checks)}
    out["모양 틀림"] = (cnt(lambda s: S_C[s] is not None and S_C[s] >= TH_WRONG) >= N_SIZES_MIN) if checks["V-swap"] else None
    out["흐림"] = (cnt(lambda s: ge(b[s], ladder[s]["b2"])) >= N_SIZES_MIN) if checks["V-blur"] else None
    out["배경 소실"] = (cnt(lambda s: S_B[s] is not None and S_B[s] >= TH_WRONG) >= N_SIZES_MIN) if checks["V-erase"] else None
    conds = []
    if checks["V-swap"]:
        conds.append(all(S_C[s] <= TH_RIGHT for s in sizes if S_C[s] is not None) and any(S_C[s] is not None for s in sizes))
    if checks["V-blur"]:
        conds.append(all(le(b[s], ladder[s]["b1"]) for s in sizes))
    if checks["V-erase"]:
        conds.append(all(le(S_B[s], TH_RIGHT) for s in sizes))
    out["모양 맞음"] = all(conds) if conds else None
    out["no_S_C_sizes"] = [s for s in sizes if S_C[s] is None]
    return out


def row_verdict(rcs, n_total):
    """rcs {label: {"area": bool, "classes": dict or None ("diverged" / "V-device" -> None)}}; n_total = 10 (or 4 under the time rule) -> design 6 with 12 2, 3"""
    thr = n_total // 2 + 1
    wrong = [l for l, v in rcs.items() if v["area"] and v["classes"] is not None and any(v["classes"].get(c) for c in ("모양 틀림", "흐림", "배경 소실"))]
    right = [l for l, v in rcs.items() if v["area"] and v["classes"] is not None and v["classes"].get("모양 맞음")]
    bad = [l for l, v in rcs.items() if not v["area"]]
    kinds = {c: sum(1 for l in wrong if rcs[l]["classes"].get(c)) for c in ("모양 틀림", "흐림", "배경 소실")}
    if len(wrong) >= thr:
        v = "넓이는 맞는데 모양이 틀림"
    elif len(right) >= thr:
        v = "넓이도 모양도 맞음"
    elif len(bad) >= thr:
        v = "넓이가 틀림"
    else:
        v = "가르지 못함"
    return {"verdict": v, "threshold": thr, "of": n_total, "n_area_ok_shape_wrong": len(wrong), "n_area_ok_shape_right": len(right), "n_area_wrong": len(bad),
            "wrong_kinds": kinds, "run_checkpoints": len(rcs)}
