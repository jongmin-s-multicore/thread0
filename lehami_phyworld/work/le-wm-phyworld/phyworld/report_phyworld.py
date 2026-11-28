"""Tables and a figure for the LeWM PhyWorld parabola test, next to DINO-WM on the same eval videos.

LeWM values come from eval_phyworld.py (probe readouts of embeddings), DINO-WM values from its eval npz through
results/phyworld/make_report.py (decoded frames). Same videos and the same frames: the real ball fully inside the image
(DINO-WM's real-frame red mask present and not touching the border), for a velocity in the previous frame too.
  velocity  (x(t) - x(t-1)) * 10 fps, world units / s. real: real embeddings (LeWM's counterpart of DINO-WM's
            encoder -> decoder); onestep: predicted t minus real t-1; rollout: predicted t minus predicted t-1 (frame 2
            real). lin_one / lin_roll: the linear predictor on LeWM embeddings.
  radius    the radius probe on the embedding of frame t.
  groups    make_report.groups; velocity groups use radius-ID videos, radius groups velocity-ID videos.
  retention make_report.retention: (group mean - ID mean) / the same on the real readout, at rollout step k.
  offset kept  projection of LeWM embeddings on the real (group mean - ID mean) axis of the same frame, fit on one half
            of the videos and applied to the other (2 folds); frames 3-12 with the ball inside; copy = frame 2 held.

usage (python with numpy and matplotlib, e.g. envs/dino_wm):
  python -I report_phyworld.py <lewm eval npz> <dinowm eval npz> <out dir> [--probe xy_mlp|xy_ridge]
  -> <out>/tables.md, summary.json, fig_velocity.png
"""
import os  # public release: $DINO_WORK
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.environ["DINO_WORK"], "results/phyworld"))
import make_report as MR  # noqa: E402

H, T = 3, 32
ONE = list(range(H, H + 10))  # onestep frames 3..12 = rollout steps 1..10
KINDS = ("real", "onestep", "rollout", "lin_one", "lin_roll")
GROUPS = [("ID velocity", "v", "id", "id"), ("slow", "v", "id", "slow"), ("fast", "v", "id", "fast"),
          ("ID radius", "r", "id", "id"), ("small", "r", "small", "id"), ("large", "r", "large", "id")]


def lewm_arrays(L, ins, probe, radius="r_ridge"):
    N = len(L["params"])
    x = {k: L[f"{probe}_{k}"][..., 0].astype(np.float64) for k in KINDS}
    r = {k: L[f"{radius}_{k}"][..., 0].astype(np.float64) for k in KINDS}
    both = ins.copy()
    both[:, 1:] &= ins[:, :-1]
    both[:, 0] = False

    def vel(cur, prev, t0):
        v = np.full((N, T), np.nan)
        v[:, 1:] = (cur[:, 1:] - prev[:, :-1]) * 10
        ok = both.copy()
        ok[:, :t0] = False
        return np.where(ok, v, np.nan)

    vx = {"recon": vel(x["real"], x["real"], 1), "onestep": vel(x["onestep"], x["real"], H),
          "rollout": vel(x["rollout"], x["rollout"], H), "lin_one": vel(x["lin_one"], x["real"], H),
          "lin_roll": vel(x["lin_roll"], x["lin_roll"], H)}
    rad = {"recon": np.where(ins, r["real"], np.nan)}
    for k in ("onestep", "rollout", "lin_one", "lin_roll"):
        rr = np.where(ins, r[k], np.nan)
        rr[:, :H] = np.nan
        rad[k] = rr
    rc, vc = MR.groups(L["params"])
    return {"params": L["params"], "rc": rc, "vc": vc, "vx": vx, "rad": rad}


def group_row(A, unit, a, b, one_kind, roll_kind):
    g = (A["rc"] == a) & (A["vc"] == b)
    q = A["vx"] if unit == "v" else A["rad"]
    tv = A["params"][g, 1 if unit == "v" else 0]
    real = MR.per_video(q["recon"], ONE)[g]
    one = MR.per_video(q[one_kind], ONE)[g]
    k5, k10 = q[roll_kind][g, 5 + H - 1], q[roll_kind][g, 10 + H - 1]
    return {"videos": int(g.sum()), "true": float(tv.mean()), "real": float(np.nanmean(real)),
            "onestep": float(np.nanmean(one)), "onestep_p10": float(np.nanpercentile(one, 10)),
            "onestep_p90": float(np.nanpercentile(one, 90)), "slope_in_group": MR.slope(tv, one),
            "rollout_k5": float(np.nanmean(k5)), "rollout_k10": float(np.nanmean(k10))}


def retention(A, unit, gname, kind, steps):
    q = A["vx"] if unit == "v" else A["rad"]
    g = {"slow": (A["rc"] == "id") & (A["vc"] == "slow"), "fast": (A["rc"] == "id") & (A["vc"] == "fast"),
         "small": (A["rc"] == "small") & (A["vc"] == "id"), "large": (A["rc"] == "large") & (A["vc"] == "id")}[gname]
    return [x[0] for x in MR.retention(A, q, kind, g, steps)]


def offsets(L, ins, A):
    """LeWM embedding offset kept on the real group axis, frames 3..12, 2 folds; {group: {kind: mean, ...}}"""
    E = {k: L[f"emb_{k}"].astype(np.float32) for k in KINDS}
    E["copy"] = np.repeat(E["real"][:, H - 1 : H], T, 1)
    rc, vc = A["rc"], A["vc"]
    sets = {"slow": ((rc == "id") & (vc == "slow"), (rc == "id") & (vc == "id")),
            "fast": ((rc == "id") & (vc == "fast"), (rc == "id") & (vc == "id")),
            "small": ((rc == "small") & (vc == "id"), (rc == "id") & (vc == "id")),
            "large": ((rc == "large") & (vc == "id"), (rc == "id") & (vc == "id"))}
    rng = np.random.default_rng(0)
    N = len(rc)
    fold = np.zeros(N, int)
    for m in {k: v[0] for k, v in sets.items()}.values():
        idx = rng.permutation(np.where(m)[0])
        fold[idx[: len(idx) // 2]] = 1
    idx = rng.permutation(np.where((rc == "id") & (vc == "id"))[0])
    fold[idx] = 0
    fold[idx[: len(idx) // 2]] = 1
    out = {}
    for gname, (gm, im) in sets.items():
        vals = {k: np.full((N, T), np.nan) for k in E}
        for t in ONE:
            for f in (0, 1):
                fit_g, fit_i = gm & ins[:, t] & (fold == f), im & ins[:, t] & (fold == f)
                ev = (gm | im) & ins[:, t] & (fold != f)
                if fit_g.sum() < 5 or fit_i.sum() < 5:
                    continue
                m_i = E["real"][fit_i, t].mean(0)
                u = E["real"][fit_g, t].mean(0) - m_i
                for k in E:
                    vals[k][ev, t] = (E[k][ev, t] - m_i) @ u / (u @ u)
        out[gname] = {k: float(np.nanmean(np.nanmean(v[gm][:, ONE], 1))) for k, v in vals.items()}
    return out


def f(x, n=2):
    return "-" if x is None or not np.isfinite(x) else f"{x:.{n}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lewm")
    ap.add_argument("dinowm")
    ap.add_argument("out")
    ap.add_argument("--probe", default="xy_mlp")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    D = MR.analyse(a.dinowm)
    L = dict(np.load(a.lewm))
    N = len(L["params"])
    assert np.allclose(L["params"], D["params"][:N]), "different eval videos"
    ins = D["ok"]["real"][:N]
    A = lewm_arrays(L, ins, a.probe)
    if N < len(D["params"]):  # a short test run: DINO-WM on the same videos only
        for key in ("params", "rc", "vc"):
            D[key] = D[key][:N]
        for key in ("vx", "rad"):
            D[key] = {k: v[:N] for k, v in D[key].items()}
    meta = json.loads(Path(a.lewm).with_suffix(".json").read_text())
    S = {"probe": a.probe, "lewm": str(a.lewm), "dinowm": str(a.dinowm), "check": meta["check"], "groups": {}, "retention": {}}
    rows = []
    for gname, unit, ra, vb in GROUPS:
        S["groups"][gname] = {"dinowm": group_row(D, unit, ra, vb, "onestep", "rollout"),
                              "lewm": group_row(A, unit, ra, vb, "onestep", "rollout"),
                              "lewm_linear": group_row(A, unit, ra, vb, "lin_one", "lin_roll")}
        rows.append((gname, unit))
    steps = list(range(1, 11))
    for gname, unit in (("slow", "v"), ("fast", "v"), ("small", "r"), ("large", "r")):
        S["retention"][gname] = {"dinowm": {k: retention(D, unit, gname, k, steps) for k in ("onestep", "rollout")},
                                 "lewm": {k: retention(A, unit, gname, k, steps) for k in ("onestep", "rollout")},
                                 "lewm_linear": {"onestep": retention(A, unit, gname, "lin_one", steps),
                                                 "rollout": retention(A, unit, gname, "lin_roll", steps)}}
    S["offset_kept"] = offsets(L, ins, A)

    Lm = ["# LeWM on PhyWorld parabola, next to DINO-WM", "",
          f"LeWM `{a.lewm}` (probe {a.probe}), DINO-WM `{a.dinowm}`. Definitions in `le-wm-phyworld/phyworld/report_phyworld.py`.", ""]
    c = meta["check"]
    Lm += ["## Probe check", "",
           "| probe | held-out ID train R² | eval real frames R² |", "|---|---|---|",
           f"| xy ridge | x {f(c['xy_ridge']['held_out_r2'][0], 3)}, y {f(c['xy_ridge']['held_out_r2'][1], 3)} | x {f(c['eval_real']['xy_ridge']['r2_x'], 3)}, y {f(c['eval_real']['xy_ridge']['r2_y'], 3)} |",
           f"| xy MLP | x {f(c['xy_mlp']['held_out_r2'][0], 3)}, y {f(c['xy_mlp']['held_out_r2'][1], 3)} | x {f(c['eval_real']['xy_mlp']['r2_x'], 3)}, y {f(c['eval_real']['xy_mlp']['r2_y'], 3)} |",
           f"| radius ridge | {f(c['r_ridge']['held_out_r2'][0], 3)} | {f(c['eval_real']['r_ridge']['r2'], 3)} |",
           f"| linear predictor (e(t-3..t-1) -> e(t)) | {f(c['lin_predictor']['held_out_r2'], 3)}, MSE {f(c['lin_predictor']['held_out_mse'], 4)} (copy {f(c['lin_predictor']['copy_mse'], 4)}) | |", ""]
    Lm += ["## One step and rollout, per group", "",
           "real: readout of the real frames (DINO-WM encoder -> decoder, LeWM probe on real embeddings). onestep: frames 3-12 mean per video, then the group mean. slope: OLS of per-video onestep on the true value inside the group.", "",
           "| group | videos | true | real DINO-WM / LeWM | onestep DINO-WM | LeWM | LeWM + linear | slope DINO-WM | LeWM | LeWM + linear | rollout k=10 DINO-WM | LeWM | LeWM + linear |",
           "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for gname, unit in rows:
        g = S["groups"][gname]
        d, l, li = g["dinowm"], g["lewm"], g["lewm_linear"]
        Lm.append(f"| {gname} ({unit}) | {l['videos']} | {f(l['true'])} | {f(d['real'])} / {f(l['real'])} | {f(d['onestep'])} | {f(l['onestep'])} | {f(li['onestep'])} | "
                  f"{f(d['slope_in_group'])} | {f(l['slope_in_group'])} | {f(li['slope_in_group'])} | {f(d['rollout_k10'])} | {f(l['rollout_k10'])} | {f(li['rollout_k10'])} |")
    Lm += ["", "## Retention r(k)", "", "r = (group mean - ID mean) of the prediction / the same of the real readout. onestep: mean of r over k = 1-10.", "",
           "| group | onestep DINO-WM | LeWM | LeWM + linear | rollout r(1) DINO-WM | LeWM | LeWM + linear | r(5) DINO-WM | LeWM | LeWM + linear | r(10) DINO-WM | LeWM | LeWM + linear |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for gname in ("slow", "fast", "small", "large"):
        R = S["retention"][gname]
        one = [np.nanmean(R[m]["onestep"]) for m in ("dinowm", "lewm", "lewm_linear")]
        cells = [f(x) for x in one]
        for i in (0, 4, 9):
            cells += [f(R[m]["rollout"][i]) for m in ("dinowm", "lewm", "lewm_linear")]
        Lm.append(f"| {gname} | " + " | ".join(cells) + " |")
    o = S["offset_kept"]
    Lm += ["", "## LeWM embedding: offset kept on the real group axis", "",
           "Real group mean = 1 and ID mean = 0 on the half that fits the axis; values are on the other half (so real is below 1). Frames 3-12 with the ball inside. copy: frame 2 held.", "",
           "| group | real | onestep | rollout | linear onestep | linear rollout | copy frame 2 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for gname in ("slow", "fast", "small", "large"):
        v = o[gname]
        Lm.append(f"| {gname} | {f(v['real'])} | {f(v['onestep'])} | {f(v['rollout'])} | {f(v['lin_one'])} | {f(v['lin_roll'])} | {f(v['copy'])} |")
    (out / "tables.md").write_text("\n".join(Lm) + "\n")
    (out / "summary.json").write_text(json.dumps(S, indent=1, default=float))
    print("\n".join(Lm))
    figure(D, A, out / "fig_velocity.png")


def figure(D, A, png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                         "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 9,
                         "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in"})
    # one-step velocity per radius-ID video (frames 3-12 mean) against the true value; grey band = training range
    fig, ax = plt.subplots(figsize=(4.8, 3.9))
    g = A["rc"] == "id"
    tv = A["params"][g, 1]
    ax.axhspan(1.015, 3.970, color="#eeeeee", zorder=0)
    ax.plot([0, 6], [0, 6], color="#999999", lw=0.6, ls=(0, (1, 2)))
    ax.plot(tv, MR.per_video(A["vx"]["recon"], ONE)[g], "o", ms=3.2, mfc="none", mec="#1f6f78", mew=0.5, alpha=0.7,
            label="LeWM, real frames")
    for q, kind, col, lab in ((D["vx"], "onestep", "#555555", "DINO-WM"), (A["vx"], "onestep", "#1f6f78", "LeWM"),
                              (A["vx"], "lin_one", "#b3612c", "LeWM + linear")):
        ax.plot(tv, MR.per_video(q[kind], ONE)[g], "o", ms=2.2, color=col, alpha=0.6, mec="none", label=lab)
    ax.set_xlabel("true velocity")
    ax.set_ylabel("one-step velocity")
    ax.set_xlim(0, 6.1)
    ax.set_ylim(-0.3, 6.6)
    ax.legend(frameon=False, fontsize=8, loc="upper left", markerscale=1.6)
    fig.savefig(png, dpi=200, bbox_inches="tight", pad_inches=0.06)
    print(png)


if __name__ == "__main__":
    main()
