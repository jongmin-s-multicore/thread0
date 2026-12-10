#!/usr/bin/env python3
"""gen_wacwm_v4.py: gen_wacwm_v3.py (SHA256SUMS_gen_wacwm_v3 ff3b2635, V passed, imported unchanged) with three fixes from Hardware's host2 GPU run (Coder0 2026-12-09):
  (a) camera-side +z light direction: wacwm_cfg_v4.json and run_wacwm_look_v2.sh include +z light directions (0,5,3.5 and 0,5,2.5) so the front face of the water block reaches target B=218 without clipping;
  (b) tune_fill convergence: fixed cup positions across rounds (drawn once from default_rng(7)), damped power step ((target/f)^0.55) until a bracket (lo, hi) is formed, then safeguarded secant/bisection
      inside [lo + 0.2*(hi-lo), hi - 0.2*(hi-lo)] with an integer-row quantization guard (default 10 rounds; eliminates the d(ln fill)/d(ln scale) > 1 oscillation seen in v3);
  (c) config merging: load_cfg(path) merges AM_COLORS first (when set) and the --config file on top, so passing --config never drops tuned colours from AM_COLORS unless the config file overrides them;
      and colors --tune evaluates all seven regions (region_median_v3) and writes both colors_cfg.json (the two colour keys) and cfg_colors.json (the full merged config).
usage: as gen_wacwm_v3.py
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen_wacwm_v3 as V3  # noqa: E402
import wacwm_env as E  # noqa: E402
import wacwm_measure as M  # noqa: E402

V1 = V3.V1
G = V3.G
ALL_REGIONS = ("background", "background_band", "table", "table_left", "table_centre", "table_right", "water")


def load_cfg_v4(path=None):
    """default cfg -> AM_COLORS (if set and exists) -> --config path (if given): nothing is dropped between stages"""
    cfg = E.load_cfg(None)
    am = os.environ.get("AM_COLORS")
    if am and Path(am).exists():
        cfg.update(json.load(open(am)))
    if path:
        cfg.update(json.load(open(path)))
    return cfg


def colors_v4(a):
    """V-color across all seven v3 regions; --tune adjusts water_color and table_color (up to 4 updates) and writes colors_cfg.json + full cfg_colors.json"""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = V1.env_of(a)
    C = V1.acwm_c()["colors"]
    tgt = {**C, **V3.EXTRA_TARGETS}
    cfg = dict(env.cfg)
    rep = []
    for rnd in range(5 if a.tune else 1):
        env.cfg = cfg
        img = env.frame0(E.rows_of(cfg, 1.0), float(np.mean(cfg["cup_x"])), float(np.mean(cfg["cup_z"])))[0]
        ours = {k: V3.region_median_v3(img, k) for k in ALL_REGIONS}
        dev = {k: float(np.abs(ours[k] - np.array(tgt[k])).max()) for k in ours}
        rep.append({"round": rnd, "ours": {k: v.tolist() for k, v in ours.items()}, "max_dev": dev,
                    "water_color": list(cfg["water_color"]), "table_color": list(cfg["table_color"])})
        print(json.dumps(rep[-1]), flush=True)
        if not a.tune or all(v <= 10 for k, v in dev.items() if not k.startswith("background")):
            break
        for key, k in (("water_color", "water"), ("table_color", "table")):
            ratio = np.array(tgt[k]) / np.maximum(ours[k], 1.0)
            cfg[key] = [float(min(max(c * r, 0.0), 1.0)) for c, r in zip(cfg[key], ratio)]
    passed = bool(all(v <= 10 for v in rep[-1]["max_dev"].values()))
    G.write_json(str(out / "colors.json"), {"target": tgt, "rounds": rep, "passed": passed, "code_sha256": V1.sha256(__file__)})
    if a.tune:
        G.write_json(str(out / "colors_cfg.json"), {k: cfg[k] for k in ("water_color", "table_color")})
        G.write_json(str(out / "cfg_colors.json"), cfg)
    V1.png(str(out / "colors_frame0.png"), img)
    return 0


def next_scale(scale, f, target, lo, hi, base_rows, seen_rows):
    """damped power step until bracketed, then safeguarded secant inside [lo + 0.2*(hi-lo), hi - 0.2*(hi-lo)], nudging by 1 row if quantized to a seen row"""
    if lo is not None and hi is not None and hi[0] > lo[0]:
        s0, f0 = lo
        s1, f1 = hi
        w = (target - f0) / (f1 - f0) if f1 > f0 else 0.5
        w = min(max(w, 0.2), 0.8)
        nxt = s0 + w * (s1 - s0)
    else:
        step = min(max((target / max(f, 1e-6)) ** 0.55, 0.5), 2.0)
        nxt = min(max(scale * step, 0.2), 5.0)
    r_cur = int(round(base_rows * scale))
    r_nxt = int(round(base_rows * nxt))
    if r_nxt in seen_rows:
        r_try = r_cur + (1 if f < target else -1)
        if r_try >= int(E.DEFAULT_CFG["lz"]) and r_try not in seen_rows:
            nxt = r_try / base_rows
        else:
            return None
    return float(min(max(nxt, 0.2), 5.0))


def tune_fill_v4(a):
    """rows_scale so that 1.0x probe fill median is within a.tol of fill_1x, using fixed cup positions and bracketed secant/bisection -> tune_fill.json, cfg_fill.json"""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = V1.env_of(a)
    cfg = dict(env.cfg)
    target, scale = float(cfg["fill_1x"]), float(cfg.get("rows_scale", 1.0))
    base_rows = target * cfg["cup_h"] / E.R_FLUID * cfg["lz"]
    rng = np.random.default_rng(7)
    positions = [(float(rng.uniform(*cfg["cup_x"])), float(rng.uniform(*cfg["cup_z"]))) for _ in range(a.per)]
    rounds, seen_rows, lo, hi, ok = [], {}, None, None, False
    for _ in range(a.rounds):
        cfg["rows_scale"] = scale
        env.cfg = cfg
        r_int = E.rows_of(cfg, 1.0)
        fills = []
        for x, z in positions:
            img, _, _ = env.frame0(r_int, x, z)
            pr = M.probe(img)
            if pr:
                fills.append(pr["fill"])
        f = float(np.median(fills)) if fills else float("nan")
        rounds.append({"rows_scale": scale, "rows_1x": r_int, "fill_median": f, "ratio_to_target": f / target,
                       "n_particles_1x": E.n_particles(cfg, 1.0), "n_probes": len(fills)})
        print(json.dumps(rounds[-1]), flush=True)
        if fills and abs(f / target - 1) <= a.tol:
            ok = True
            break
        if not fills:
            break
        seen_rows[r_int] = (scale, f)
        if f < target:
            if lo is None or scale > lo[0]:
                lo = (scale, f)
        else:
            if hi is None or scale < hi[0]:
                hi = (scale, f)
        nxt = next_scale(scale, f, target, lo, hi, base_rows, seen_rows)
        if nxt is None:
            break
        scale = nxt
    best = min((r for r in rounds if np.isfinite(r["fill_median"])), key=lambda r: abs(r["fill_median"] / target - 1), default=None)
    if best is not None and not ok and abs(best["fill_median"] / target - 1) <= a.tol:
        ok = True
        cfg["rows_scale"] = float(best["rows_scale"])
    res = {"rule": f"rows_scale so that the 1.0x probe fill median is within {a.tol} (relative) of {target} (fixed cup positions, damped + bracketed secant)",
           "target": target, "rounds": rounds, "passed": ok, "rows_scale": float(cfg["rows_scale"]), "code_sha256": V1.sha256(__file__)}
    G.write_json(str(out / "tune_fill.json"), res)
    if ok:
        G.write_json(str(out / "cfg_fill.json"), cfg)
    return 0 if ok else 3


V1.load_cfg = load_cfg_v4
V1.colors = colors_v4
V3.tune_fill = tune_fill_v4


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(allow_abbrev=False, add_help=False)
    ap.add_argument("out")
    ap.add_argument("--config", default=None)
    ap.add_argument("--per", type=int, default=6)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--tol", type=float, default=0.02)
    ap.add_argument("--tune_fill", action="store_true")
    a, _ = ap.parse_known_args(argv)
    if a.tune_fill:
        return tune_fill_v4(a)
    return V3.main(argv)


if __name__ == "__main__":
    sys.exit(main())
