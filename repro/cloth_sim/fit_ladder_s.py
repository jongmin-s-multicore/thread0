"""Fit the linear scale s of the candidate sizes of the ladder (cloth_env_ladder.LADDER_AREA) like calib/tune_family.py, so that the cloth pixels at frame 3 are AREA * 14159.2375
(design results/lab/design/20261119_size_conservation_law/design.md 6; request CC1; cloth_env.py and tune_family.py are not changed).

An evaluation of s: N episodes (seed 1,000,000 + k, x0 = the first uniform draw of default_rng(seed) in the x0 range of the size, as tune_family.py), zero actions for the three settling steps
(action [0, 0, 0, 1, 0, 0, 0, 1]), the cloth pixels (measure.cloth_pixels, 512x512) of the frame after the third step = frame 3; the mean over the episodes. The search is tune_family.py's: a first
correction s1 = s0 * sqrt(T / a0), then secant steps until |a / T - 1| < tol, at most max_iter steps; the last evaluated s is kept. The first guess is cloth_env_ladder.LADDER_SCALE0 (or --start).

usage:  python fit_ladder_s.py <out.json> [--names a020,a015,...] [--n 8] [--calib results/cloth_sim/calib] [--start scales.json] [--tol 0.003] [--max_iter 4]
        python fit_ladder_s.py <out.json> --refit <old.json> --measured <measured.json> [--names ...]
          one correction step without simulation: s_new = s_old * sqrt(T / m) for every name of <measured.json> ({name: mean cloth pixels at frame 3 of the pilot}); n_refits + 1 (Stage 0 S0a:
          when the mean of the pilot is not within 3 % of the target, s is fitted again; a second miss drops the candidate)
The json: {"made_by", "time_utc", "target_mid", "names": {name: {"area", "target_px", "s", "mean_px", "std_px", "ratio", "n_refits", "history": [{"s", "mean_px", "std_px", "ratio", "how"}]}}}.
Needs pyflex and a GPU (EGL_GPU, CUDA_VISIBLE_DEVICES) in the fit mode; --refit needs neither.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

os.environ.pop("DISPLAY", None)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cloth_env_ladder as L  # noqa: E402


def evaluate(env, name, s, n):
    """mean and std of the cloth pixels at frame 3 over n episodes of size name with scale s (the method of tune_family.area)"""
    from cloth_env import SIZES, family_spec
    from measure import cloth_pixels
    SIZES[name] = family_spec(s)
    px = []
    for k in range(n):
        seed = 1_000_000 + k
        env.reset(seed=seed, size=name, x0=float(np.random.default_rng(seed).uniform(*SIZES[name]["x0"])))
        for _ in range(3):
            f = env.step(np.array([0, 0, 0, 1, 0, 0, 0, 1], np.float32))
        px.append(cloth_pixels(f))
    return float(np.mean(px)), float(np.std(px))


def fit(env, name, s_start, n, tol, max_iter):
    target = L.target_pixels(name)
    hist = []
    s0 = s_start
    a0, sd = evaluate(env, name, s0, n)
    hist.append({"s": s0, "mean_px": a0, "std_px": sd, "ratio": a0 / target, "how": "start"})
    print(f"{name}: s {s0:.4f} -> {a0:.0f} (std {sd:.0f}) target {target:.0f} ratio {a0 / target:.4f}", flush=True)
    s1 = s0 * np.sqrt(target / a0)
    for it in range(max_iter):
        if abs(a0 / target - 1) < tol:
            break
        a1, sd = evaluate(env, name, float(s1), n)
        hist.append({"s": float(s1), "mean_px": a1, "std_px": sd, "ratio": a1 / target, "how": "correction" if it == 0 else "secant"})
        print(f"{name}: s {s1:.4f} -> {a1:.0f} (std {sd:.0f}) ratio {a1 / target:.4f}", flush=True)
        s_new = s1 + (target - a1) * (s1 - s0) / (a1 - a0) if a1 != a0 else s1
        s0, a0, s1 = float(s1), a1, float(np.clip(s_new, L.S_MIN, L.S_MAX))
    last = hist[-1]
    return {"area": L.LADDER_AREA[name], "target_px": target, "s": round(last["s"], 4), "mean_px": last["mean_px"], "std_px": last["std_px"], "ratio": last["ratio"], "n_refits": 0, "history": hist}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out")
    ap.add_argument("--names", default=",".join(L.LADDER_AREA))
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--calib", default=os.path.join(os.environ.get("DINO_WORK", "."), "results/cloth_sim/calib"))
    ap.add_argument("--start", default="", help="json with the first guess of s (default cloth_env_ladder.LADDER_SCALE0)")
    ap.add_argument("--tol", type=float, default=0.003)
    ap.add_argument("--max_iter", type=int, default=4)
    ap.add_argument("--refit", default="", help="json of an earlier fit: one correction step from --measured, no simulation")
    ap.add_argument("--measured", default="", help="json {name: mean cloth pixels at frame 3} (the pilot mean) for --refit")
    args = ap.parse_args(argv)
    names = [x for x in args.names.split(",") if x]
    assert all(x in L.LADDER_AREA for x in names), f"names from {list(L.LADDER_AREA)}"
    t_mid = json.load(open(os.path.join(args.calib, "targets.json")))["mid"]
    assert abs(t_mid - L.TARGET_MID) < 1e-6, f"targets.json mid {t_mid} is not cloth_env_ladder.TARGET_MID {L.TARGET_MID}"
    out = {"made_by": "fit_ladder_s.py", "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "target_mid": t_mid, "n_episodes_per_evaluation": args.n, "names": {}}
    if args.refit:
        old = json.load(open(args.refit))["names"]
        meas = json.load(open(args.measured))
        out["method"] = "refit: s_new = s_old * sqrt(T / measured mean of the pilot), no simulation"
        for name in old:  # every name of the old file is in the new one; only the names in --names that have a measurement are fitted again
            if name not in names or name not in meas:
                out["names"][name] = old[name]
                continue
            e = dict(old[name])
            m = float(meas[name])
            s_new = float(np.clip(e["s"] * np.sqrt(e["target_px"] / m), L.S_MIN, L.S_MAX))
            e["history"] = list(e["history"]) + [{"s_old": e["s"], "pilot_mean_px": m, "pilot_ratio": m / e["target_px"], "s": s_new, "how": "refit from the pilot"}]
            e.update(s=round(s_new, 4), n_refits=int(e.get("n_refits", 0)) + 1, mean_px=None, std_px=None, ratio=None)
            out["names"][name] = e
            print(f"{name}: pilot mean {m:.0f} target {e['target_px']:.0f} -> s {e['history'][-1]['s_old']:.4f} -> {e['s']:.4f}", flush=True)
    else:
        start = L.load_scales(args.start) if args.start else L.LADDER_SCALE0
        from cloth_env import ClothMoveEnv
        env = ClothMoveEnv()
        out["method"] = "tune_family.py: first correction, then secant steps; N episodes per evaluation at frame 3, zero actions for the 3 settling steps"
        for name in names:
            out["names"][name] = fit(env, name, float(start[name]), args.n, args.tol, args.max_iter)
            print(f"{name}: s = {out['names'][name]['s']}  particles {env.n_particles}  cloth {env.info['cloth_dimx']} x {env.info['cloth_dimy']}", flush=True)
            out["names"][name]["particles"] = int(env.n_particles)
    tmp = args.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=1)
    os.replace(tmp, args.out)
    print("wrote", args.out, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
