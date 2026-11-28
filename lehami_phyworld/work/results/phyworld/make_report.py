"""Tables and figures of the PhyWorld parabola DINO-WM experiment, from repro/phyworld/eval_parabola.py output.

Measurements per decoded frame (224 px): red-mask area, centroid, border flag. A frame counts when the real ball is fully
inside the image. The predicted ball must not touch the border either (else its area is cut), and an empty predicted
mask is counted as "vanished" and left out of the radius and velocity means.
  radius   sqrt(area / pi) / k_r, k_r = median px radius per world unit on the real frames
  velocity horizontal centroid step / a_x * 10 fps (world units / s), a_x from a linear fit of the real centroid on the
           world x of position_streams. rollout: predicted frame t minus predicted frame t-1 (frame 2 = encoder -> decoder);
           onestep: predicted frame t minus encoder -> decoder of real frame t-1; recon and real: their own frames.
  groups   radius small < 0.7 <= id <= 1.5 < large, velocity slow < 1 <= id <= 4 < fast (the paper's eval split)
  retention r(k) = (group mean - ID mean) of the predicted value / (group mean - ID mean) of encoder -> decoder, at rollout
           step k (frame k + 2), over the videos measured at that step in both.

usage: python3 make_report.py <eval npz> [--narrow <eval npz of the narrow-band model>] [--series <npz> ...] [--out DIR]
  -> <out>/tables.md (setup.md and findings.md next to this script, then the tables), summary.json, fig_pred_vs_true.png, fig_retention.png
"""
import argparse
import json
from pathlib import Path
import numpy as np

KINDS = ("real", "recon", "rollout", "onestep")
CELLS = [(a, b) for a in ("small", "id", "large") for b in ("slow", "id", "fast")]
H = 3


def groups(params):
    r, v = params[:, 0].round(4), params[:, 1].round(4)
    return (np.where(r < 0.7, "small", np.where(r > 1.5, "large", "id")),
            np.where(v < 1.0, "slow", np.where(v > 4.0, "fast", "id")))


def analyse(path):
    d = np.load(path)
    P, X = d["params"], d["positions"]
    S = {k: d[f"stats_{k}"].astype(np.float64) for k in KINDS}
    N, T = P.shape[0], X.shape[1]
    rc, vc = groups(P)
    real = S["real"]
    inside = (real[..., 0] > 0) & (real[..., 3] == 0)
    ax, bx = np.polyfit(X[..., 0][inside], real[..., 1][inside], 1)
    ay, by = np.polyfit(X[..., 1][inside], real[..., 2][inside], 1)
    res = np.concatenate([real[..., 1][inside] - (ax * X[..., 0][inside] + bx), real[..., 2][inside] - (ay * X[..., 1][inside] + by)])
    rtrue = np.broadcast_to(P[:, :1], (N, T))
    k_r = float(np.median(np.sqrt(real[..., 0][inside] / np.pi) / rtrue[inside]))
    cal = {"a_x": ax, "b_x": bx, "a_y": ay, "b_y": by, "k_r": k_r, "centroid_fit_rms_px": float(np.sqrt(np.mean(res ** 2)))}

    soft = real.shape[-1] >= 8  # stats with the soft redness columns (common.STATS)
    if soft:
        k_s = float(np.median(np.sqrt(real[..., 4][inside] / np.pi) / rtrue[inside]))
        cal["k_r_soft"] = k_s
    ok, rad, rad_soft, vx, vy, gone, absent = {}, {}, {}, {}, {}, {}, {}
    for k in KINDS:
        s = S[k]
        present = s[..., 0] > 0
        ok[k] = inside & present & (s[..., 3] == 0)
        gone[k] = inside & ~present & ~np.isnan(s[..., 0])
        rad[k] = np.where(ok[k], np.sqrt(s[..., 0] / np.pi) / k_r, np.nan)
        if soft:  # soft area also where the hard mask is empty (faint ball); not where the hard mask touches the border
            oks = inside & (s[..., 4] > 0) & ~(s[..., 3] > 0)
            rad_soft[k] = np.where(oks, np.sqrt(s[..., 4] / np.pi) / k_s, np.nan)
            absent[k] = inside & (s[..., 4] == 0)
    cxr, cyr, okr = S["recon"][..., 1], S["recon"][..., 2], ok["recon"]
    for k in KINDS:
        cx, cy = S[k][..., 1], S[k][..., 2]
        if k in ("real", "recon", "rollout"):
            px, py, pok = np.roll(cx, 1, 1), np.roll(cy, 1, 1), np.roll(ok[k], 1, 1)
            if k == "rollout":  # the frame before the first predicted one is the last given frame
                px[:, H], py[:, H], pok[:, H] = cxr[:, H - 1], cyr[:, H - 1], okr[:, H - 1]
        else:
            px, py, pok = np.roll(cxr, 1, 1), np.roll(cyr, 1, 1), np.roll(okr, 1, 1)
        both = ok[k] & pok
        both[:, 0] = False
        vx[k] = np.where(both, (cx - px) / ax * 10, np.nan)
        vy[k] = np.where(both, (cy - py) / ay * 10, np.nan)
    vy_true = np.full((N, T), np.nan)
    vy_true[:, 1:] = np.diff(X[..., 1], axis=1) * 10
    return {"path": str(path), "N": N, "T": T, "params": P, "rc": rc, "vc": vc, "cal": cal, "ok": ok, "rad": rad, "vx": vx, "vy": vy,
            "rad_soft": rad_soft, "absent": absent, "soft": soft,
            "vy_true": vy_true, "gone": gone, "lat": {k: d[f"lat_{k}"] for k in ("rollout", "onestep", "copy")},
            "frames": {k: d[f"frames_{k}"] for k in KINDS}, "example_idx": d["example_idx"]}


def cell(A, a, b):
    return (A["rc"] == a) & (A["vc"] == b)


def nm(x, axis=None):
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.nanmean(x, axis=axis)


def per_video(q, frames):
    """mean over the given frames of each video (NaN-aware)"""
    return nm(q[:, frames], axis=1)


def retention(A, q, kind, g, steps):
    """r(k) of group mask g against the ID cell, for quantity dict q (rad or vx), at rollout steps k (frame k + 2)"""
    ind = cell(A, "id", "id")
    out = []
    for k in steps:
        t = k + H - 1
        okb = ~np.isnan(q[kind][:, t]) & ~np.isnan(q["recon"][:, t])
        gi, ii = g & okb, ind & okb
        if gi.sum() < 10 or ii.sum() < 10:
            out.append((np.nan, np.nan, int(gi.sum())))
            continue
        num = q[kind][gi, t].mean() - q[kind][ii, t].mean()
        den = q["recon"][gi, t].mean() - q["recon"][ii, t].mean()
        true = A["params"][:, 0 if q is A["rad"] else 1]
        den_true = true[gi].mean() - true[ii].mean()
        out.append((num / den, num / den_true, int(gi.sum())))
    return out


def slope(x, y):
    m = ~np.isnan(x) & ~np.isnan(y)
    x, y = x[m], y[m]
    if len(x) < 10:
        return np.nan
    xm = x - x.mean()
    return float((xm * (y - y.mean())).sum() / (xm ** 2).sum())


def f(x, n=2):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) or (isinstance(x, np.floating) and np.isnan(x)) else f"{x:.{n}f}"


def report(A, out, label, narrow=None, train_range=None):
    P, T = A["params"], A["T"]
    steps = list(range(1, 16))
    ks = (1, 5, 10)
    one_frames = list(range(H, H + 10))  # onestep over rollout steps 1..10 (frames 3..12)
    L, S = [], {"model": label, "eval": A["path"], "calibration": A["cal"]}
    c = A["cal"]
    L.append(f"## Measurement\n")
    L.append(f"Real frame 에서 centroid 를 position_streams 의 world 좌표에 linear fit 하면 x 는 {c['a_x']:.3f} px/unit, y 는 {c['a_y']:.3f} px/unit 이고 "
             f"residual RMS 는 {c['centroid_fit_rms_px']:.2f} px 다 (224 px frame). Radius 는 mask 면적에서 {c['k_r']:.3f} px/unit 로 환산한다.\n")

    # measurement check per cell
    L.append("| radius group | velocity group | videos | true r | real r | recon r | true v | real v | recon v |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    S["cells"] = {}
    allf = list(range(T))
    for a, b in CELLS:
        g = cell(A, a, b)
        row = {"n": int(g.sum()), "true_r": float(P[g, 0].mean()), "true_v": float(P[g, 1].mean())}
        for k in ("real", "recon"):
            row[f"{k}_r"] = float(nm(per_video(A["rad"][k], allf)[g]))
            row[f"{k}_v"] = float(nm(per_video(A["vx"][k], allf)[g]))
        S["cells"][f"{a}/{b}"] = row
        L.append(f"| {a} | {b} | {row['n']} | {f(row['true_r'])} | {f(row['real_r'])} | {f(row['recon_r'])} | {f(row['true_v'])} | {f(row['real_v'])} | {f(row['recon_v'])} |")
    L.append("")

    # predicted velocity and radius per cell
    for q, name, unit, pi in ((A["vx"], "velocity", "v", 1), (A["rad"], "radius", "r", 0)):
        L.append(f"## Predicted {name} per group\n")
        L.append(f"값은 group 평균 ({'world units/s' if unit == 'v' else 'world units'}). onestep 은 rollout step 1-10 에 해당하는 frame 3-12 의 평균이다. "
                 f"bias 는 predicted - true 의 평균, MAE 는 |predicted - true| 의 평균이다.\n")
        L.append(f"| radius group | velocity group | true {unit} | recon {unit} | onestep {unit} | onestep bias | onestep MAE | rollout k=1 | k=5 | k=10 | rollout k=10 bias | k=10 MAE |")
        L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for a, b in CELLS:
            g = cell(A, a, b)
            tv = P[g, pi]
            rec = nm(per_video(q["recon"], one_frames)[g])
            onev = per_video(q["onestep"], one_frames)[g]
            roll = {k: q["rollout"][g, k + H - 1] for k in ks}
            row = S["cells"][f"{a}/{b}"]
            row[f"onestep_{unit}"] = float(nm(onev)); row[f"onestep_{unit}_bias"] = float(nm(onev - tv)); row[f"onestep_{unit}_mae"] = float(nm(np.abs(onev - tv)))
            for k in ks:
                row[f"rollout_{unit}_k{k}"] = float(nm(roll[k]))
                row[f"rollout_{unit}_k{k}_n"] = int((~np.isnan(roll[k])).sum())
            row[f"rollout_{unit}_k10_bias"] = float(nm(roll[10] - tv)); row[f"rollout_{unit}_k10_mae"] = float(nm(np.abs(roll[10] - tv)))
            L.append(f"| {a} | {b} | {f(tv.mean())} | {f(rec)} | {f(row[f'onestep_{unit}'])} | {f(row[f'onestep_{unit}_bias'])} | {f(row[f'onestep_{unit}_mae'])} | "
                     f"{f(row[f'rollout_{unit}_k1'])} | {f(row[f'rollout_{unit}_k5'])} | {f(row[f'rollout_{unit}_k10'])} | {f(row[f'rollout_{unit}_k10_bias'])} | {f(row[f'rollout_{unit}_k10_mae'])} |")
        L.append("")

    # vanished balls
    L.append("## Vanished ball\n")
    L.append("Real ball 이 frame 안에 있는데 decoded frame 에 hard red mask 가 없는 비율 (frame 3-12). "
             "괄호 안은 redness 가 0.1 을 넘는 pixel 도 없는 비율이다 (공이 흐려진 것이 아니라 없는 경우).\n")
    L.append("| radius group | velocity group | recon | rollout | onestep |")
    L.append("|---|---|---:|---:|---:|")
    fr = slice(H, H + 10)
    for a, b in CELLS:
        g = cell(A, a, b)
        den = (A["ok"]["real"][g, fr]).sum()
        row = {k: A["gone"][k][g, fr].sum() / den for k in ("recon", "rollout", "onestep")}
        rowa = {k: A["absent"][k][g, fr].sum() / den for k in ("recon", "rollout", "onestep")} if A["soft"] else {}
        S["cells"][f"{a}/{b}"].update({f"vanished_{k}": float(v) for k, v in row.items()})
        S["cells"][f"{a}/{b}"].update({f"absent_{k}": float(v) for k, v in rowa.items()})
        L.append(f"| {a} | {b} | " + " | ".join(f"{f(row[k], 3)}" + (f" ({f(rowa[k], 3)})" if rowa else "") for k in ("recon", "rollout", "onestep")) + " |")
    L.append("")
    if A["soft"]:
        L.append("## Radius from the soft redness area\n")
        L.append("Hard mask 대신 redness 합으로 잰 radius. 흐린 공도 들어간다. onestep 은 frame 3-12 평균.\n")
        L.append("| radius group | velocity group | true r | recon r | onestep r | rollout k=1 | k=5 | k=10 |")
        L.append("|---|---|---:|---:|---:|---:|---:|---:|")
        q = A["rad_soft"]
        for a, b in CELLS:
            g = cell(A, a, b)
            row = [A["params"][g, 0].mean(), nm(per_video(q["recon"], one_frames)[g]), nm(per_video(q["onestep"], one_frames)[g])] + \
                  [nm(q["rollout"][g, k + H - 1]) for k in ks]
            S["cells"][f"{a}/{b}"].update(soft_r=[float(x) for x in row])
            L.append(f"| {a} | {b} | " + " | ".join(f(x) for x in row) + " |")
        L.append("")

    # outside the training range
    L.append("## Predictions outside the training range\n")
    TR = train_range or {"v": (1.015, 3.970), "r": (0.710, 1.393)}
    L.append(f"Video 별 predicted 값 (onestep 은 frame 3-12 평균, rollout 은 step 5 와 10) 이 학습 범위 (velocity {TR['v'][0]:.3f}-{TR['v'][1]:.3f}, radius {TR['r'][0]:.3f}-{TR['r'][1]:.3f}) 밖에 있는 video 의 비율. "
             "real 은 같은 video 의 true 값이 범위 밖인 비율이다. p10-p90 은 onestep 값의 10 % 와 90 % 분위수다.\n")
    L.append("slope in group 은 그 group 안에서 video 별 onestep 값을 true 값에 OLS fit 한 기울기다. 0 이면 group 안의 차이를 모두 지우고 1 이면 유지한다.\n")
    L.append("| group | videos | real | onestep | rollout k=5 | rollout k=10 | onestep mean | onestep p10-p90 | slope in group |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    S["outside"] = {}
    for gname, q, unit, side, g in (("ID velocity (1-4)", A["vx"], "v", "none", (A["rc"] == "id") & (A["vc"] == "id")),
                                    ("slow (v < 1)", A["vx"], "v", "low", (A["rc"] == "id") & (A["vc"] == "slow")),
                                    ("fast (v > 4)", A["vx"], "v", "high", (A["rc"] == "id") & (A["vc"] == "fast")),
                                    ("small (r < 0.7)", A["rad"], "r", "low", (A["rc"] == "small") & (A["vc"] == "id")),
                                    ("large (r > 1.5)", A["rad"], "r", "high", (A["rc"] == "large") & (A["vc"] == "id"))):
        lo, hi = TR[unit]
        out_ = (lambda x: x < lo) if side == "low" else (lambda x: x > hi) if side == "high" else (lambda x: (x < lo) | (x > hi))
        tv = P[g, 1 if unit == "v" else 0]
        one = per_video(q["onestep"], one_frames)[g]
        vals = [out_(tv).mean()]
        for x in (one, q["rollout"][g, 5 + H - 1], q["rollout"][g, 10 + H - 1]):
            x = x[~np.isnan(x)]
            vals.append(out_(x).mean() if len(x) else np.nan)
        o = one[~np.isnan(one)]
        sl = slope(tv, one)
        S["outside"][gname] = [float(v) for v in vals] + [float(o.mean()), float(np.percentile(o, 10)), float(np.percentile(o, 90)), sl]
        L.append(f"| {gname} | {int(g.sum())} | " + " | ".join(f(v) for v in vals) + f" | {f(o.mean())} | {f(np.percentile(o, 10))}-{f(np.percentile(o, 90))} | {f(sl)} |")
    L.append("")

    # retention
    L.append("## Retention r(k)\n")
    L.append("r = (group 평균 - ID 평균) / (같은 frame 의 encoder -> decoder 에서 group 평균 - ID 평균). 1 이면 OOD 차이를 그대로 유지하고 0 이면 ID 평균으로 당긴다. "
             "velocity 는 radius 가 ID 인 video, radius 는 velocity 가 ID 인 video 만 쓴다. 괄호 안은 그 step 에서 측정된 video 수다.\n")
    G = {"slow": (A["vx"], (A["rc"] == "id") & (A["vc"] == "slow")), "fast": (A["vx"], (A["rc"] == "id") & (A["vc"] == "fast")),
         "small": (A["rad"], (A["rc"] == "small") & (A["vc"] == "id")), "large": (A["rad"], (A["rc"] == "large") & (A["vc"] == "id"))}
    S["retention"] = {}
    for kind in ("rollout", "onestep"):
        for gname, (q, g) in G.items():
            S["retention"][f"{kind}/{gname}"] = retention(A, q, kind, g, steps)
    L.append("| k (frame) | slow v rollout | onestep | fast v rollout | onestep | small r rollout | onestep | large r rollout | onestep |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for i, k in enumerate(steps):
        cells_ = []
        for gname in ("slow", "fast", "small", "large"):
            for kind in ("rollout", "onestep"):
                rr, _, n = S["retention"][f"{kind}/{gname}"][i]
                cells_.append(f"{f(rr)} ({n})" if kind == "rollout" else f(rr))
        L.append(f"| {k} ({k + H - 1}) | " + " | ".join(cells_) + " |")
    L.append("")
    L.append("Per-step pull. r(1) 은 첫 예측 step 에서 남는 비율, factor 는 rollout 의 step 1-10 사이 평균 비율 (r(10) / r(1))^(1/9) 이다.\n")
    L.append("| group | rollout r(1) | rollout r(10) | factor per step | onestep r, step 1-10 평균 |")
    L.append("|---|---:|---:|---:|---:|")
    S["per_step"] = {}
    for gname in ("slow", "fast", "small", "large"):
        R = S["retention"][f"rollout/{gname}"]
        r1, r10 = R[0][0], R[9][0]
        fac = (r10 / r1) ** (1 / 9) if r1 > 0 and r10 > 0 else np.nan
        one = nm(np.array([x[0] for x in S["retention"][f"onestep/{gname}"][:10]]))
        S["per_step"][gname] = [float(r1), float(r10), float(fac), float(one)]
        L.append(f"| {gname} | {f(r1)} | {f(r10)} | {f(fac, 3)} | {f(one)} |")
    L.append("")
    L.append("같은 값을 true parameter 차이로 나눈 r (분모 = group 평균 true - ID 평균 true):\n")
    L.append("| k | slow v rollout | onestep | fast v rollout | onestep | small r rollout | onestep | large r rollout | onestep |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for i, k in enumerate(steps):
        if k not in (1, 2, 3, 5, 7, 10, 13, 15):
            continue
        cells_ = [f(S["retention"][f"{kind}/{gname}"][i][1]) for gname in ("slow", "fast", "small", "large") for kind in ("rollout", "onestep")]
        L.append(f"| {k} | " + " | ".join(cells_) + " |")
    L.append("")

    # pooled slope
    L.append("## Slope over all videos\n")
    L.append("Predicted 값을 encoder -> decoder 값에 OLS 로 fit 한 기울기. 모든 group 의 video 1056 개를 쓴다 (그 frame 에서 측정된 것만). 1 이면 차이를 유지하고 0 이면 모두 같은 값을 예측한다.\n")
    L.append("ID 열은 ID cell (radius 와 velocity 모두 ID, 176 개) 안에서만 잰 기울기다. 학습 범위 안에서 차이를 얼마나 따라가는지 보여 준다.\n")
    L.append("| k | velocity rollout | velocity onestep | velocity onestep, ID | radius rollout | radius onestep | radius onestep, ID |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    S["slope"] = {}
    ind = cell(A, "id", "id")
    for k in (1, 2, 3, 5, 7, 10, 13, 15):
        t = k + H - 1
        row = []
        for q in (A["vx"], A["rad"]):
            row += [slope(q["recon"][:, t], q["rollout"][:, t]), slope(q["recon"][:, t], q["onestep"][:, t]),
                    slope(q["recon"][ind, t], q["onestep"][ind, t])]
        S["slope"][k] = row
        L.append(f"| {k} | " + " | ".join(f(x) for x in row) + " |")
    L.append("")

    # vertical motion and latent error
    L.append("## Vertical motion and latent error\n")
    L.append("vy error 는 rollout 의 vertical velocity - position_streams 의 vertical velocity 평균 (world units/s, 아래가 음수). latent MSE 는 DINOv2 patch token 에서 잰 값이고 copy 는 직전 real frame 을 그대로 쓸 때다. 모두 step 1-10 평균.\n")
    L.append("| radius group | velocity group | rollout vy error k=5 | k=10 | latent MSE onestep | latent MSE rollout | latent MSE copy |")
    L.append("|---|---|---:|---:|---:|---:|---:|")
    for a, b in CELLS:
        g = cell(A, a, b)
        e5 = nm(A["vy"]["rollout"][g, 5 + H - 1] - A["vy_true"][g, 5 + H - 1])
        e10 = nm(A["vy"]["rollout"][g, 10 + H - 1] - A["vy_true"][g, 10 + H - 1])
        lo, lr, lc = (nm(A["lat"][k][g][:, fr]) for k in ("onestep", "rollout", "copy"))
        S["cells"][f"{a}/{b}"].update(vy_err_k5=float(e5), vy_err_k10=float(e10), lat_onestep=float(lo), lat_rollout=float(lr), lat_copy=float(lc))
        L.append(f"| {a} | {b} | {f(e5)} | {f(e10)} | {f(lo, 3)} | {f(lr, 3)} | {f(lc, 3)} |")
    L.append("")
    return L, S


def narrow_table(A, B):
    """radius per true value for the main model A and the narrow-band model B (videos with ID velocity)"""
    one_frames = list(range(H, H + 10))
    sel = A["vc"] == "id"
    vals = np.unique(A["params"][sel, 0].round(4))
    L = ["## Main model vs narrow radius band model\n",
         "Velocity 가 ID 인 video. 값은 radius (world units) 의 평균이다. onestep 은 frame 3-12 평균, rollout 은 step 10.\n",
         "| true r | videos | recon r | main onestep | main rollout k=10 | narrow onestep | narrow rollout k=10 |",
         "|---:|---:|---:|---:|---:|---:|---:|"]
    rows = []
    for v in vals:
        g = sel & (A["params"][:, 0].round(4) == v)
        row = [v, int(g.sum()), nm(per_video(A["rad"]["recon"], one_frames)[g]),
               nm(per_video(A["rad"]["onestep"], one_frames)[g]), nm(A["rad"]["rollout"][g, 10 + H - 1]),
               nm(per_video(B["rad"]["onestep"], one_frames)[g]), nm(B["rad"]["rollout"][g, 10 + H - 1])]
        rows.append(row)
        L.append("| " + " | ".join([f(row[0], 3), str(row[1])] + [f(x) for x in row[2:]]) + " |")
    L.append("")
    L.append("Range 별 slope (predicted radius 를 recon radius 에 OLS fit). main 의 학습 범위는 0.71-1.39, narrow 는 1.00-1.09 다.\n")
    L.append("| radius range | main onestep | main rollout k=10 | narrow onestep | narrow rollout k=10 |")
    L.append("|---|---:|---:|---:|---:|")
    out = {}
    for name, lo, hi in (("0.3-0.6", 0.29, 0.61), ("0.7-1.4", 0.69, 1.41), ("1.5-2.0", 1.49, 2.01), ("0.3-2.0", 0.29, 2.01)):
        g = sel & (A["params"][:, 0] >= lo) & (A["params"][:, 0] <= hi)
        x = per_video(A["rad"]["recon"], one_frames)[g]
        row = [slope(x, per_video(A["rad"]["onestep"], one_frames)[g]), slope(A["rad"]["recon"][g, 10 + H - 1], A["rad"]["rollout"][g, 10 + H - 1]),
               slope(x, per_video(B["rad"]["onestep"], one_frames)[g]), slope(A["rad"]["recon"][g, 10 + H - 1], B["rad"]["rollout"][g, 10 + H - 1])]
        out[name] = row
        L.append(f"| {name} | " + " | ".join(f(x) for x in row) + " |")
    L.append("")
    return L, {"per_value": rows, "slopes": out}


def series_table(paths):
    """key numbers per checkpoint: ID errors, one-step retention (mean over steps 1-10) and rollout retention at k=10"""
    L = ["## Over training steps\n",
         "onestep 의 r 은 step 1-10 평균, rollout 의 r 은 k=10 이다. ID MAE 는 ID cell 의 onestep 평균 오차, ID v slope 는 ID cell 안에서 video 별 onestep velocity (frame 3-12 평균) 를 recon velocity 에 fit 한 기울기다.\n",
         "| predictor step | ID v MAE | ID v slope | ID r MAE | slow v onestep | rollout | fast v onestep | rollout | small r onestep | rollout | large r onestep | rollout |",
         "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    out = []
    steps = list(range(1, 11))
    one_frames = list(range(H, H + 10))
    for p in paths:
        A = analyse(p)
        ind = cell(A, "id", "id")
        P = A["params"]
        vmae = nm(np.abs(per_video(A["vx"]["onestep"], one_frames)[ind] - P[ind, 1]))
        rmae = nm(np.abs(per_video(A["rad"]["onestep"], one_frames)[ind] - P[ind, 0]))
        vslope = slope(per_video(A["vx"]["recon"], one_frames)[ind], per_video(A["vx"]["onestep"], one_frames)[ind])
        row = {"path": str(p), "step": int(json.load(open(str(p).replace(".npz", ".json")))["predictor_step"]), "id_v_mae": float(vmae), "id_r_mae": float(rmae),
               "id_v_slope": vslope}
        G = {"slow": (A["vx"], (A["rc"] == "id") & (A["vc"] == "slow")), "fast": (A["vx"], (A["rc"] == "id") & (A["vc"] == "fast")),
             "small": (A["rad"], (A["rc"] == "small") & (A["vc"] == "id")), "large": (A["rad"], (A["rc"] == "large") & (A["vc"] == "id"))}
        cells_ = []
        for gname, (q, g) in G.items():
            one = nm(np.array([x[0] for x in retention(A, q, "onestep", g, steps)]))
            roll = retention(A, q, "rollout", g, [10])[0][0]
            row[f"{gname}_onestep"], row[f"{gname}_rollout_k10"] = float(one), float(roll)
            cells_ += [f(one), f(roll)]
        out.append(row)
        L.append(f"| {row['step']} | {f(vmae)} | {f(vslope)} | {f(rmae, 3)} | " + " | ".join(cells_) + " |")
    L.append("")
    return L, out


def figures(A, out, N=None, late=None, NM=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.unicode_minus": False,
                         "axes.formatter.use_mathtext": True, "font.size": 15, "axes.linewidth": 0.8, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False})
    ink, teal, orange, grey, plum = "#2b2b2b", "#2f7f86", "#c8742c", "#9a9a9a", "#7a4f7d"
    one_frames = list(range(H, H + 10))

    # predicted vs true
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 5.4))
    for axi, (q, pi, sel, rng, lab) in zip(axs, ((A["vx"], 1, A["rc"] == "id", (1.0, 4.0), "horizontal velocity"),
                                                 (A["rad"], 0, A["vc"] == "id", (0.71, 1.39), "radius"))):
        vals = np.unique(A["params"][sel, pi].round(4))
        def series(arr):
            return np.array([nm(arr[sel & (A["params"][:, pi].round(4) == v)]) for v in vals])
        axi.axvspan(*rng, color="#ece8e1", zorder=0, label="training range")
        lo, hi = vals.min(), vals.max()
        axi.plot([lo, hi], [lo, hi], ls=":", color=grey, lw=1.2)
        axi.plot(vals, series(per_video(q["recon"], one_frames)), color=grey, lw=1.6, label="encoder $\\to$ decoder")
        axi.plot(vals, series(per_video(q["onestep"], one_frames)), color=ink, lw=1.8, marker="o", ms=3.5, label="one step")
        axi.plot(vals, series(q["rollout"][:, 5 + H - 1]), color=teal, lw=1.8, marker="o", ms=3.5, label="rollout $k{=}5$")
        axi.plot(vals, series(q["rollout"][:, 10 + H - 1]), color=orange, lw=1.8, marker="o", ms=3.5, label="rollout $k{=}10$")
        if N is not None and pi == 0:
            leg = axi.legend(loc="upper left", fontsize=12)
            qn = N["rad"]
            hn = [axi.axvspan(1.0, 1.09, color="#d9cfe0", zorder=0, label="narrow training band"),
                  axi.plot(vals, series(per_video(qn["onestep"], one_frames)), color=plum, lw=1.6, ls="--", label="narrow, one step")[0],
                  axi.plot(vals, series(qn["rollout"][:, 10 + H - 1]), color=plum, lw=1.6, marker="s", ms=3.0, label="narrow, rollout $k{=}10$")[0]]
            axi.add_artist(leg)
            axi.legend(handles=hn, loc="lower right", fontsize=12)
        axi.set_xlabel(f"true {lab}")
        axi.set_ylabel(f"predicted {lab}")
    axs[0].legend(loc="upper left", fontsize=13)
    fig.tight_layout(pad=1.6, w_pad=3.0)
    fig.savefig(out / "fig_pred_vs_true.png", dpi=150)
    plt.close(fig)

    # retention per step
    steps = np.arange(1, 16)
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=True)
    G = (("slow", A["vx"], (A["rc"] == "id") & (A["vc"] == "slow"), teal), ("fast", A["vx"], (A["rc"] == "id") & (A["vc"] == "fast"), orange),
         ("small", A["rad"], (A["rc"] == "small") & (A["vc"] == "id"), teal), ("large", A["rad"], (A["rc"] == "large") & (A["vc"] == "id"), orange))
    runs = late if late else [A]  # several checkpoints: mean line and min-max band
    for i, (name, q, g, col) in enumerate(G):
        axi = axs[0 if i < 2 else 1]
        qk = "vx" if i < 2 else "rad"
        for kind, ls in (("rollout", "-"), ("onestep", "--")):
            R = np.array([[x[0] for x in retention(B, B[qk], kind, (B["rc"] == ("id" if i < 2 else name)) & (B["vc"] == (name if i < 2 else "id")), steps)]
                          for B in runs])
            axi.plot(steps, np.nanmean(R, 0), ls=ls, color=col, lw=1.8, marker="o" if kind == "rollout" else None, ms=3.5,
                     label=f"{name}, {'rollout' if kind == 'rollout' else 'one step'}")
            if len(runs) > 1:
                axi.fill_between(steps, np.nanmin(R, 0), np.nanmax(R, 0), color=col, alpha=0.12 if kind == "rollout" else 0.08, lw=0)
    # retention a prediction exactly at the edge of the training velocity range would have (1.015 for slow, 3.970 for fast)
    ind = cell(A, "id", "id")
    for name, edge, col in (("slow", 1.015, teal), ("fast", 3.970, orange)):
        g = (A["rc"] == "id") & (A["vc"] == name)
        r_edge = (edge - A["params"][ind, 1].mean()) / (A["params"][g, 1].mean() - A["params"][ind, 1].mean())
        axs[0].axhline(r_edge, color=col, lw=1.0, ls=(0, (1, 2)), label=f"{name}, at the training edge")
    if N is not None:  # narrow-band model, large balls
        g = (N["rc"] == "large") & (N["vc"] == "id")
        for kind, ls in (("rollout", "-"), ("onestep", "--")):
            r = np.array([x[0] for x in retention(N, N["rad"], kind, g, steps)])
            axs[1].plot(steps, r, ls=ls, color=plum, lw=1.8, marker="s" if kind == "rollout" else None, ms=3.2,
                        label=f"large, narrow, {'rollout' if kind == 'rollout' else 'one step'}")
    for axi, lab in zip(axs, ("velocity", "radius")):
        axi.axhline(1, color=grey, lw=0.8, ls=":")
        axi.axhline(0, color=grey, lw=0.8)
        axi.set_xlabel("rollout step $k$")
        axi.legend(fontsize=12, loc="lower left")
    axs[0].set_ylabel("retention $r(k)$")
    fig.tight_layout(pad=1.6, w_pad=3.0)
    fig.savefig(out / "fig_retention.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--narrow", default="")
    ap.add_argument("--narrow_main", default="", help="main-model eval npz for the narrow comparison (same step); default: the main npz")
    ap.add_argument("--out", default=str(Path(__file__).parent))
    ap.add_argument("--series", nargs="*", default=[], help="eval npz of several checkpoints of the main model")
    ap.add_argument("--late", nargs="*", default=[], help="eval npz of the checkpoints averaged in fig_retention.png (band = min-max)")
    args = ap.parse_args()
    out = Path(args.out)
    A = analyse(args.npz)
    L, S = report(A, out, "main")
    summary = {"main": S}
    if args.narrow:
        B = analyse(args.narrow)
        Ln, Sn = report(B, out, "narrow", train_range={"v": (1.015, 3.970), "r": (1.000, 1.088)})
        summary["narrow"] = Sn
        Am = analyse(args.narrow_main) if args.narrow_main else A
        Lc, Sc = narrow_table(Am, B)
        step_of = lambda p: json.load(open(str(p).replace(".npz", ".json")))["predictor_step"]
        Lc.insert(1, f"main step {step_of(args.narrow_main or args.npz)}, narrow step {step_of(args.narrow)}.\n")
        summary["narrow_vs_main"] = Sc
        L += Lc + ["# Narrow radius band model, all tables\n"] + Ln
    if args.series:
        Ls, Ss = series_table(args.series)
        summary["series"] = Ss
        L = Ls + L
    head = []
    for name in ("setup.md", "findings.md"):  # hand-written parts next to this script
        fp = Path(__file__).parent / name
        if fp.exists():
            head.append(fp.read_text().rstrip() + "\n")
    head.append("## Figures\n")
    head.append("![predicted vs true](fig_pred_vs_true.png)\n")
    step_of = lambda p: json.load(open(str(p).replace(".npz", ".json")))["predictor_step"]
    head.append(f"Main model step {step_of(args.npz)}. 왼쪽은 radius 가 ID 인 video 의 horizontal velocity, 오른쪽은 velocity 가 ID 인 video 의 radius 다. "
                "점은 true 값이 같은 video 의 평균이고, onestep 은 frame 3-12 평균이다. 회색 띠는 학습 범위다."
                + (f" 보라색은 narrow band model (step {step_of(args.narrow)}) 이고 보라색 띠는 그 학습 범위다." if args.narrow else "") + "\n")
    head.append("![retention per step](fig_retention.png)\n")
    head.append("Retention r(k). 실선은 rollout, 점선은 onestep 이다." + (f" 선은 main model checkpoint {', '.join(str(step_of(p)) for p in args.late)} 의 평균이고 띠는 최솟값-최댓값이다." if args.late else "")
                + " 왼쪽의 점 가로선은 예측이 학습 범위 끝 (1.015, 3.970) 에 있을 때의 r 이다."
                + (f" 보라색은 narrow band model (step {step_of(args.narrow)}) 의 large 공이다." if args.narrow else "") + "\n")
    (out / "tables.md").write_text("\n".join(head) + "\n" + "\n".join(L) + "\n")
    json.dump(summary, open(out / "summary.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))
    figures(A, out, B if args.narrow else None, [analyse(p) for p in args.late] if args.late else None, Am if args.narrow else None)
    print("\n".join(L))


if __name__ == "__main__":
    main()
