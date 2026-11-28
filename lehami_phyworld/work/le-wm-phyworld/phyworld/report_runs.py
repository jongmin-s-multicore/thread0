"""LeWM training runs on PhyWorld parabola next to DINO-WM (results/lewm_phyworld/PLAN2.md): the PLAN numbers and verdicts
per run with the ID-fit probe (eval_phyworld.py, PLAN.md) and the cross-fit probe (readout_cf.py, PLAN2.md), a paired
bootstrap of DINO-WM - LeWM over videos, and per-step curves.

Definitions as in report_phyworld.py: one step = frames 3-12 mean per video, radius-ID videos for velocity groups and
velocity-ID videos for radius groups; slope = OLS of the per-video value on the true value inside the group; radius
retention = mean over k = 1-10 of make_report.retention. Real = the true values from the simulator positions.

usage (python with numpy and matplotlib, e.g. envs/dino_wm):
  python -I report_runs.py <out dir> <dinowm eval npz> [<group>/]<name>=<eval npz> [...]
  (group LeWM by default, DINOv2 for frozen_dinov2.py runs; each eval npz needs <stem>_cf.npz from readout_cf.py)
-> <out>/runs.md, runs.json, fig_steps.png
"""
import os  # public release: $DINO_WORK
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, os.path.join(os.environ["DINO_WORK"], "results/phyworld"))
import make_report as MR  # noqa: E402
import report_phyworld as RP  # noqa: E402

H, T, ONE, STEPS = RP.H, RP.T, RP.ONE, list(range(1, 11))
READOUTS = (("ID-fit", "xy_mlp", "r_ridge"), ("cross-fit", "xy_cf", "r_cf"))
VGROUPS = (("ID", "id"), ("slow", "slow"), ("fast", "fast"))
RGROUPS = (("large", "large"), ("small", "small"))


def per_video(A, q, kind, g):
    return MR.per_video(A[q][kind], ONE)[g]


def summary(A, linear):
    """PLAN numbers of one model and readout"""
    s = {}
    for gname, b in VGROUPS:
        g = (A["rc"] == "id") & (A["vc"] == b)
        tv = A["params"][g, 1]
        real, one = per_video(A, "vx", "recon", g), per_video(A, "vx", "onestep", g)
        s[gname] = {"videos": int(g.sum()), "true": float(tv.mean()), "real": float(np.nanmean(real)), "real_slope": MR.slope(tv, real),
                    "onestep": float(np.nanmean(one)), "onestep_slope": MR.slope(tv, one),
                    "rollout_k10": float(np.nanmean(A["vx"]["rollout"][g, 10 + H - 1]))}
        if linear:
            lo = per_video(A, "vx", "lin_one", g)
            s[gname].update({"linear_onestep": float(np.nanmean(lo)), "linear_slope": MR.slope(tv, lo)})
    for gname, a in RGROUPS:
        g = (A["rc"] == a) & (A["vc"] == "id")
        s[gname] = {"videos": int(g.sum()), "true": float(A["params"][g, 0].mean()),
                    "real": float(np.nanmean(per_video(A, "rad", "recon", g))),
                    "onestep": float(np.nanmean(per_video(A, "rad", "onestep", g))),
                    "retention_onestep": float(np.nanmean(RP.retention(A, "r", gname, "onestep", STEPS)))}
    return s


def verdict(s):
    """PLAN2.md section 2"""
    f, sl = s["fast"], s["slow"]
    if not (f["real"] >= 4.7 and f["real_slope"] >= 0.7):
        return "not judged (real-frame readout)"
    slow_ok = sl["onestep"] <= 0.6 if sl["real"] <= 0.6 else True
    if f["onestep"] >= 4.7 and f["onestep_slope"] >= 0.5 and slow_ok:
        return "A true"
    if f["onestep"] <= 4.3 and f["onestep_slope"] <= 0.3:
        return "A false, B true" if s["large"]["retention_onestep"] >= 0.9 else "A false, B not judged (radius)"
    return "not judged (between)"


def boot(d, l, n=10000, seed=0):
    m = np.isfinite(d) & np.isfinite(l)
    x = d[m] - l[m]
    bs = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return {"diff": float(x.mean()), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)), "videos": int(m.sum())}


def f(x, n=2):
    return "-" if x is None or not np.isfinite(x) else f"{x:.{n}f}"


def main():
    out, dino = Path(sys.argv[1]), sys.argv[2]
    runs, group = [], {}
    for arg in sys.argv[3:]:
        key, path = arg.split("=", 1)
        g, name = key.split("/", 1) if "/" in key else ("LeWM", key)
        name = f"{g} {name}"  # LeWM/run1 and DINOv2/run1 are different runs
        assert name not in group, f"{name} given twice"
        runs.append((name, path))
        group[name] = g
    groups = {g: [n for n, _ in runs if group[n] == g] for g in dict.fromkeys(group.values())}
    out.mkdir(parents=True, exist_ok=True)
    D = MR.analyse(dino)
    ins = D["ok"]["real"]
    R, rmse, nn = {}, {}, {}
    for name, path in runs:
        L = dict(np.load(path))
        assert np.allclose(L["params"], D["params"]), "different eval videos"
        L.update(np.load(f"{Path(path).with_suffix('')}_cf.npz"))
        R[name] = {ro: RP.lewm_arrays(L, ins, xy, radius=r) for ro, xy, r in READOUTS}
        pos = L["positions"]
        rmse[name] = json.loads(Path(f"{Path(path).with_suffix('')}_cf.json").read_text())["check_real_frames"]
        nn[name] = nn_dist(L, ins, D["rc"], D["vc"])
    S = {"dinowm": summary(D, False), "runs": {}, "bootstrap": {}, "groups": groups}
    for name in R:
        S["runs"][name] = {ro: summary(R[name][ro], True) for ro, _, _ in READOUTS}
        for ro, _, _ in READOUTS:
            S["runs"][name][ro]["verdict"] = verdict(S["runs"][name][ro])
            A = R[name][ro]
            S["bootstrap"].setdefault(name, {})[ro] = {
                gname: boot(per_video(D, "vx", "onestep", g), per_video(A, "vx", "onestep", g))
                for gname, g in (("fast", (D["rc"] == "id") & (D["vc"] == "fast")), ("slow", (D["rc"] == "id") & (D["vc"] == "slow")))}
    S["dinowm"]["verdict"] = verdict(S["dinowm"])

    Lm = ["# LeWM runs on PhyWorld parabola, next to DINO-WM", "",
          f"DINO-WM `{dino}`. " + ", ".join(f"{n} `{p}`" for n, p in runs) +
          ". LeWM = LeWM trained end to end; DINOv2 = LeWM predictor on frozen DINOv2 CLS (frozen_dinov2.py, PLAN3.md). Definitions in `le-wm-phyworld/phyworld/report_runs.py`.", "",
          "ID-fit: probes fit on 3,000 ID training videos (eval_phyworld.py, PLAN.md). cross-fit: probes fit on the same ID videos plus the other half of the eval videos (readout_cf.py, PLAN2.md). DINO-WM is read by its measurement decoder.", "",
          "## Real-frame readout (first criterion: fast >= 4.7 and slope >= 0.7)", "",
          "| model | readout | fast true | fast real | slope | slow true | slow real | slope | large r true | large r real | small r true | small r real |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    rows = [("DINO-WM", "decoder", S["dinowm"])] + [(f"{n}", ro, S["runs"][n][ro]) for n in R for ro, _, _ in READOUTS]
    for n, ro, s in rows:
        Lm.append(f"| {n} | {ro} | {f(s['fast']['true'])} | {f(s['fast']['real'])} | {f(s['fast']['real_slope'])} | {f(s['slow']['true'])} | "
                  f"{f(s['slow']['real'])} | {f(s['slow']['real_slope'])} | {f(s['large']['true'])} | {f(s['large']['real'])} | "
                  f"{f(s['small']['true'])} | {f(s['small']['real'])} |")
    Lm += ["", "## Position RMSE of the probes on real frames (world units, frame 10 wide)", "",
           "| run | readout | ID | slow | fast | small r | large r |", "|---|---|---:|---:|---:|---:|---:|"]
    for n in R:
        for ro, key in (("ID-fit", "xy_rmse_id_fit"), ("cross-fit", "xy_rmse_cf")):
            Lm.append(f"| {n} | {ro} | " + " | ".join(f(rmse[n][g][key], 3) for g in ("ID", "slow", "fast", "small r", "large r")) + " |")
    S["position_rmse"] = rmse
    Lm += ["", "## One step, PLAN numbers and verdict", "",
           "| model | readout | ID v (true 2.50) | slow v (0.40) | fast v (5.25) | fast slope | fast, linear predictor | fast rollout k=10 | large r retention | small r retention | verdict |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for n, ro, s in rows:
        Lm.append(f"| {n} | {ro} | {f(s['ID']['onestep'])} | {f(s['slow']['onestep'])} | {f(s['fast']['onestep'])} | {f(s['fast']['onestep_slope'])} | "
                  f"{f(s['fast'].get('linear_onestep'))} | {f(s['fast']['rollout_k10'])} | {f(s['large']['retention_onestep'])} | "
                  f"{f(s['small']['retention_onestep'])} | {s['verdict']} |")
    Lm += ["", "## DINO-WM - model, one step per video (paired bootstrap 95 %, 10,000 resamples)", "",
           "| run | readout | fast | slow |", "|---|---|---|---|"]
    for n in R:
        for ro, _, _ in READOUTS:
            b = S["bootstrap"][n][ro]
            Lm.append(f"| {n} | {ro} | " + " | ".join(f"{f(b[g]['diff'])} [{f(b[g]['lo'])}, {f(b[g]['hi'])}] ({b[g]['videos']})" for g in ("fast", "slow")) + " |")
    S["spread"] = {}
    for g, ns in groups.items():
        for ro, _, _ in READOUTS:
            v = [S["runs"][n][ro]["fast"]["onestep"] for n in ns]
            d = [S["bootstrap"][n][ro]["fast"] for n in ns]
            S["spread"].setdefault(g, {})[ro] = {"fast_onestep": v, "fast_onestep_range": float(max(v) - min(v)),
                                                 "smallest_diff": float(min(x["diff"] for x in d)),
                                                 "all_ci_exclude_0": bool(all(x["lo"] > 0 or x["hi"] < 0 for x in d))}
    Lm += ["", "## Run-to-run (PLAN2.md section 3)", "",
           "| model | readout | fast one step per run | range over runs | smallest DINO-WM - model | all intervals exclude 0 |", "|---|---|---|---:|---:|---|"]
    for g in groups:
        for ro, _, _ in READOUTS:
            sp = S["spread"][g][ro]
            Lm.append(f"| {g} | {ro} | {', '.join(f(x) for x in sp['fast_onestep'])} | {f(sp['fast_onestep_range'])} | {f(sp['smallest_diff'])} | {sp['all_ci_exclude_0']} |")
    if "LeWM" in groups and "DINOv2" in groups:
        S["plan3"] = plan3(S, groups)
        p3 = S["plan3"]
        Lm += ["", "## PLAN3.md verdict (cross-fit probe)", "",
               "| check | value |", "|---|---|",
               f"| real-frame readout, fast (DINOv2 runs) | {', '.join(f(x) for x in p3['real'])} (slope {', '.join(f(x) for x in p3['real_slope'])}) |",
               f"| fast one step, LeWM runs | {', '.join(f(x) for x in p3['lewm'])} |",
               f"| fast one step, DINOv2 runs | {', '.join(f(x) for x in p3['dinov2'])} (mean {f(np.mean(p3['dinov2']))}) |",
               f"| large r retention, DINOv2 runs | {', '.join(f(x) for x in p3['large_retention'])} |",
               f"| \"the encoder makes LeWM pull harder\" | {p3['verdict']} |",
               f"| radius kept (all >= 0.9) | {p3['radius_kept']} |"]
    S["nearest_real"] = nn
    Lm += ["", "## Distance of embeddings to the nearest real frame of other videos (not in PLAN2.md)", "",
           "Median over frames 3-12 with the ball inside; the bank is the real frames of the other fold (all groups). step: median |e(t) - e(t-1)| of the real frames, for scale.", "",
           "| run | group | real | one step | rollout | linear one step | step |", "|---|---|---:|---:|---:|---:|---:|"]
    for n in R:
        for gname, _ in VGROUPS:
            v = nn[n][gname]
            Lm.append(f"| {n} | {gname} | {f(v['real'])} | {f(v['onestep'])} | {f(v['rollout'])} | {f(v['lin_one'])} | {f(v['step'])} |")
    (out / "runs.md").write_text("\n".join(Lm) + "\n")
    (out / "runs.json").write_text(json.dumps(S, indent=1, default=float))
    print("\n".join(Lm))
    figure(D, R, pos, ins, out / "fig_steps.png", group)
    scatter(D, R, out / "fig_velocity_cf.png", group)


def plan3(S, groups):
    """PLAN3.md section "판정 기준" on the cross-fit readout"""
    c = lambda n: S["runs"][n]["cross-fit"]
    lw, fd = [c(n)["fast"]["onestep"] for n in groups["LeWM"]], [c(n)["fast"]["onestep"] for n in groups["DINOv2"]]
    real, real_slope = [c(n)["fast"]["real"] for n in groups["DINOv2"]], [c(n)["fast"]["real_slope"] for n in groups["DINOv2"]]
    ret = [c(n)["large"]["retention_onestep"] for n in groups["DINOv2"]]
    if not all(r >= 4.7 and sl >= 0.7 for r, sl in zip(real, real_slope)):
        v = "not judged (real-frame readout)"
    elif all(x >= max(lw) + 0.4 for x in fd) and np.mean(fd) >= 3.7:
        v = "true"
    elif all(min(lw) - 0.3 <= x <= max(lw) + 0.3 for x in fd):
        v = "false"
    else:
        v = "not judged (between)"
    return {"lewm": lw, "dinov2": fd, "real": real, "real_slope": real_slope, "large_retention": ret, "verdict": v,
            "radius_kept": bool(all(r >= 0.9 for r in ret))}


def nn_dist(L, ins, rc, vc):
    """median distance of LeWM embeddings (frames 3-12, ball inside) to the nearest real embedding of the other fold"""
    fold = L["fold"]
    Er = L["emb_real"].astype(np.float32)
    out = {}
    for gname, b in VGROUPS:
        res = {k: [] for k in ("real", "onestep", "rollout", "lin_one")}
        step = []
        for fo in (0, 1):
            bank = Er[ins & (fold != fo)[:, None]]
            b2 = (bank ** 2).sum(1)
            q = ((rc == "id") & (vc == b)) & (fold == fo)
            m = ins[q][:, ONE]
            prev = ins[q][:, [t - 1 for t in ONE]] & m
            step.append(np.linalg.norm(Er[q][:, ONE][prev] - Er[q][:, [t - 1 for t in ONE]][prev], axis=1))
            for k in res:
                Q = L[f"emb_{k}"].astype(np.float32)[q][:, ONE][m]
                d2 = (Q ** 2).sum(1)[:, None] + b2[None] - 2 * Q @ bank.T
                res[k].append(np.sqrt(np.maximum(d2.min(1), 0)))
        out[gname] = {k: float(np.median(np.concatenate(v))) for k, v in res.items()}
        out[gname]["step"] = float(np.median(np.concatenate(step)))
    return out


COLORS = {"LeWM": ["#1f6f78", "#4f9aa3", "#86c0c6"], "DINOv2": ["#b3612c", "#cf8a57", "#e3b58f"]}


def scatter(D, R, png, group):
    """one-step velocity per radius-ID video against the true value; the diagonal is Real, grey band the training range"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                         "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 9,
                         "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in"})
    fig, ax = plt.subplots(figsize=(4.8, 3.9))
    g = D["rc"] == "id"
    tv = D["params"][g, 1]
    ax.axhspan(1.015, 3.970, color="#eeeeee", zorder=0)
    ax.plot([0, 6.1], [0, 6.1], color="#111111", lw=0.7, label="Real")
    seen = {}
    for n in R:
        if group[n] not in seen:
            seen[group[n]] = n
            ax.plot(tv, MR.per_video(R[n]["cross-fit"]["vx"]["recon"], ONE)[g], "o", ms=3.2, mfc="none", mec=COLORS[group[n]][0], mew=0.5,
                    alpha=0.7, label=f"{n}, real frames")
    ax.plot(tv, MR.per_video(D["vx"]["onestep"], ONE)[g], "o", ms=2.2, color="#777777", alpha=0.6, mec="none", label="DINO-WM")
    k = {}
    for n in R:
        i = k[group[n]] = k.get(group[n], -1) + 1
        ax.plot(tv, MR.per_video(R[n]["cross-fit"]["vx"]["onestep"], ONE)[g], "o", ms=2.2, color=COLORS[group[n]][i % 3],
                alpha=0.6, mec="none", label=f"{n}")
    ax.set_xlabel("true velocity")
    ax.set_ylabel("one-step velocity")
    ax.set_xlim(0, 6.1)
    ax.set_ylim(-0.6, 6.6)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(1.01, 1.0), markerscale=1.6)
    fig.savefig(png, dpi=200, bbox_inches="tight", pad_inches=0.06)
    print(png)


def figure(D, R, pos, ins, png, group):
    """one-step (top) and rollout (bottom) velocity per frame, group means over the videos valid for every line"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                         "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 8,
                         "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in"})
    both = ins.copy()
    both[:, 1:] &= ins[:, :-1]
    both[:, 0] = False
    true = np.full(both.shape, np.nan)
    true[:, 1:] = (pos[:, 1:, 0] - pos[:, :-1, 0]) * 10
    true = np.where(both, true, np.nan)
    frames = np.array(ONE)
    names, k = list(R), {}
    shade = {}
    for n in names:
        i = k[group[n]] = k.get(group[n], -1) + 1
        shade[n] = COLORS[group[n]][i % 3]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 3.9), sharex=True)
    for j, (gname, b) in enumerate(VGROUPS):
        g = (D["rc"] == "id") & (D["vc"] == b)
        for i, kind in enumerate(("onestep", "rollout")):
            ax = axes[i, j]
            lines = [("Real", true, "#111111", "-")] + [("DINO-WM", D["vx"][kind], "#888888", "-")] + \
                    [(f"{n}", R[n]["cross-fit"]["vx"][kind], shade[n], "-") for n in names]
            ok = np.ones(both.shape, bool)
            for _, q, _, _ in lines:
                ok &= np.isfinite(q)
            ax.axhspan(1.015, 3.970, color="#f0f0f0", zorder=0)
            for lab, q, col, ls in lines:
                y = [np.nanmean(np.where(ok[g, t], q[g, t], np.nan)) for t in frames]
                ax.plot(frames, y, ls, color=col, lw=1.1 if lab == "Real" else 0.9, label=lab)
            if i == 0:
                ax.text(0.03, 0.95, gname, transform=ax.transAxes, va="top", fontsize=8)
            ax.tick_params(length=2.5, width=0.5)
        axes[0, j].set_ylim(*{"ID": (1.4, 3.4), "slow": (-1.2, 2.2), "fast": (1.5, 6.0)}[gname])
        axes[1, j].set_ylim(*axes[0, j].get_ylim())
    axes[0, 0].set_ylabel("one-step velocity")
    axes[1, 0].set_ylabel("rollout velocity")
    for j in range(3):
        axes[1, j].set_xlabel("frame t (rollout step k = t - 2)" if j == 1 else "")
    fig.tight_layout(pad=0.6, w_pad=0.8, h_pad=0.5)
    h, lab = axes[0, 2].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(lab), handlelength=1.6)
    fig.savefig(png, dpi=200, bbox_inches="tight", pad_inches=0.06)
    print(png)


if __name__ == "__main__":
    main()
