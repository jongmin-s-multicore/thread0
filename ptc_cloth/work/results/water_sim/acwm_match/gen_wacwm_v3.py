#!/usr/bin/env python3
"""gen_wacwm_v3.py: gen_wacwm_v2.py (SHA256SUMS_gen_wacwm_v2 9f2898f9, V passed, imported unchanged) with the fixes of the Engineer's GPU smoke of v2 (water_sim.md 25; Coder0 2026-12-09). The scene settings
that change are cfg values (wacwm_cfg_v3.json), the rest is code:
  - look: wacwm_env_v2 (render without the floor plane; light and settle in cfg); smoke V-color also reads a background band (rows 150-185, columns 305-355: the floor band of v2 showed there) and three table
    regions (rows 320-356, columns 20-80 / 140-220 / 280-340: the light's oval spot), each within 10 per channel of the ACWM frames' (255, 255, 255 / 243, 243, 240: the original is flat to the pixel);
    mode --look renders one 1.0x frame 0 with the cfg's light and reports all regions (one process per light setting: pyflex.init once);
  - V-fill: --tune_fill sets cfg rows_scale so that the probe's 1.0x fill median is within 2 % of 0.3999 (water settles denser than the lattice); V-amount (the particle counts proportional to the amount) stays;
  - V-settle: --sweep_settle finds the shortest settle (60, 120, 180, 240, 300 solver steps) at which every amount's frames 0-3 water pixels change at most 2 %; cfg_settle.json;
  - V-cam: the box's front right edge column is read in columns 250-330 only (v2 read the vignette at column 359), the bottom edge row as before;
  - V-pos: cfg cup_x moves toward the original (design 14: "the range is moved toward the original's when V-pos fails"): wacwm_cfg_v3.json cup_x [-0.81, -0.71].
usage: as gen_wacwm_v2.py plus --tune_fill [--rounds 6 --tol 0.02], --sweep_settle [--settles 60 120 180 240 300], --look (all with --config and --per)."""
import inspect
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen_wacwm_v2 as V2  # noqa: E402
import wacwm_env_v2  # noqa: E402,F401  (patches wacwm_env)
import wacwm_env as E  # noqa: E402
import wacwm_measure as M  # noqa: E402
from gen_wacwm import (TEST_AMOUNTS, FAR_CANDIDATES, OVERFLOW_MAX, TARGET_TOP, TARGET_WIDTH, TOP_TOL, POS_COL, POS_STD, CAM_OBS, G, acwm_c, env_of, png, sha256)  # noqa: E402,F401
import os  # noqa: E402,F401

V1 = V2.V1
REGIONS = {"background": (slice(0, 30), slice(0, 360)), "background_band": (slice(150, 185), slice(305, 355)), "table": (slice(330, 360), slice(100, 260)),
           "table_left": (slice(320, 356), slice(20, 80)), "table_centre": (slice(320, 356), slice(140, 220)), "table_right": (slice(320, 356), slice(280, 340))}
EXTRA_TARGETS = {"background_band": [255.0, 255.0, 255.0], "table_left": [243.0, 243.0, 240.0], "table_centre": [243.0, 243.0, 240.0], "table_right": [243.0, 243.0, 240.0]}   # original ind_test 0-9 frame 0, flat to the pixel
SETTLE_CHANGE_MAX = 0.02


def region_median_v3(img, kind):
    if kind in REGIONS:
        r, c = REGIONS[kind]
        return np.median(img[r, c].reshape(-1, 3), 0)
    m = M.water_mask(img)
    return np.median(img[m], 0) if m.any() else np.zeros(3)


def cam_check_v3(img):
    """V-cam: the box's front right edge column (the rightmost gray wire pixel in rows 200-290 and columns 250-330) and front bottom edge row (the lowest, columns 200-290, rows < 300)"""
    f = img.astype(np.int16)
    g = f.mean(-1)
    gray = (g > 150) & (g < 225) & ((f.max(-1) - f.min(-1)) < 8)
    cols = np.nonzero(gray[200:290, 250:330].any(0))[0] + 250
    rows = np.nonzero(gray[:, 200:290].any(1))[0]
    rc = float(cols.max()) if len(cols) else float("nan")
    br = float(rows[rows < 300].max()) if len(rows[rows < 300]) else float("nan")
    return {"right_col": rc, "bottom_row": br, "obs": CAM_OBS, "passed": bool(abs(rc - CAM_OBS["right_col"]) <= 2.0 and abs(br - CAM_OBS["bottom_row"]) <= 2.0)}


def _smoke_source():
    src = inspect.getsource(V2.smoke)
    for old, new in (('cam_check(img)', 'cam_check_v3(img)'),
                     ('col = {k: region_median(img, k).tolist() for k in ("background", "table", "water")}', 'col = {k: region_median_v3(img, k).tolist() for k in ("background", "background_band", "table", "table_left", "table_centre", "table_right", "water")}'),
                     ('tgt = C["colors"]', 'tgt = {**C["colors"], **EXTRA_TARGETS}'),
                     ('"rule": "median colours of the background, table and water pixels within 10 per channel of the ACWM frames"', '"rule": "median colours of the background (top rows and the floor band rows), the table (three regions) and the water pixels within 10 per channel of the ACWM frames"'),
                     ('"gen_wacwm_sha256": sha256(HERE / "gen_wacwm.py"),', '"gen_wacwm_sha256": sha256(HERE / "gen_wacwm.py"), "gen_wacwm_v2_sha256": sha256(HERE / "gen_wacwm_v2.py"), "wacwm_env_v2_sha256": sha256(HERE / "wacwm_env_v2.py"),')):
        if old not in src:
            raise RuntimeError(f"the v2 smoke does not contain {old[:60]}")
        src = src.replace(old, new)
    return src


exec(compile(_smoke_source().replace("def smoke(a):", "def smoke_v3(a):", 1), "gen_wacwm_v3_smoke", "exec"), globals())
V1.smoke = smoke_v3
V1.cam_check = cam_check_v3


def tune_fill(a):
    """rows_scale so that the probe's fill median of 1.0x frame 0 is within a.tol of cfg fill_1x; -> <out>/tune_fill.json and cfg_fill.json (the cfg with rows_scale)"""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = env_of(a)
    cfg = env.cfg
    target, scale = cfg["fill_1x"], float(cfg.get("rows_scale", 1.0))
    rng = np.random.default_rng(7)
    rounds, ok = [], False
    for _ in range(a.rounds):
        cfg["rows_scale"] = scale
        fills = []
        for k in range(a.per):
            x, z = float(rng.uniform(*cfg["cup_x"])), float(rng.uniform(*cfg["cup_z"]))
            img, cnt, px = env.frame0(E.rows_of(cfg, 1.0), x, z)
            pr = M.probe(img)
            if pr:
                fills.append(pr["fill"])
        f = float(np.median(fills)) if fills else float("nan")
        rounds.append({"rows_scale": scale, "fill_median": f, "ratio_to_target": f / target, "n_particles_1x": E.n_particles(cfg, 1.0), "n_probes": len(fills)})
        print(json.dumps(rounds[-1]), flush=True)
        if fills and abs(f / target - 1) <= a.tol:
            ok = True
            break
        if not fills:
            break
        scale = float(min(max(scale * min(max(target / f, 1 / 3), 3.0), 0.2), 5.0))      # one round changes it at most 3 times; between 0.2 and 5
    res = {"rule": f"rows_scale so that the 1.0x probe fill median is within {a.tol} (relative) of {target}", "target": target, "rounds": rounds, "passed": ok, "rows_scale": float(cfg["rows_scale"]),
           "code_sha256": sha256(__file__)}
    G.write_json(str(out / "tune_fill.json"), res)
    if ok:
        G.write_json(str(out / "cfg_fill.json"), cfg)
    return 0 if ok else 3


def settle_change(env, cfg, act0, rng, per):
    """the largest frames 0-3 water-pixel change per amount (4-frame episodes at `per` cup positions)"""
    res = {}
    for name, amt in TEST_AMOUNTS.items():
        ch = []
        for k in range(per):
            x, z = float(rng.uniform(*cfg["cup_x"])), float(rng.uniform(*cfg["cup_z"]))
            fr, rec = env.episode(E.rows_of(cfg, amt), x, z, act0, n_frames=4)
            if fr is None:
                ch.append(float("inf"))
                continue
            w = np.array(rec["water_px"], float)
            ch.append(float(np.abs(w[1:] - w[0]).max() / max(w[0], 1.0)))
        res[name] = float(max(ch))
    return res


def sweep_settle(a):
    """the shortest settle (solver steps before frame 0) at which every amount's frames 0-3 change at most 2 %; -> <out>/settle.json and cfg_settle.json"""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = env_of(a)
    cfg = env.cfg
    act0 = np.array(acwm_c()["episodes"][0]["actions"], np.float32)
    rng = np.random.default_rng(11)
    rows, chosen = [], None
    for s in a.settles:
        cfg["settle"] = int(s)
        t0 = time.time()
        ch = settle_change(env, cfg, act0, rng, a.per)
        rows.append({"settle": int(s), "max_change": max(ch.values()), "change_max": ch, "seconds": round(time.time() - t0, 1), "passed": bool(max(ch.values()) <= SETTLE_CHANGE_MAX)})
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items() if k != "change_max"}), flush=True)
        if rows[-1]["passed"]:
            chosen = int(s)
            break
    res = {"rule": f"the shortest settle with the frames 0-3 water pixels changing at most {SETTLE_CHANGE_MAX} in every amount", "rows": rows, "chosen_settle": chosen, "code_sha256": sha256(__file__)}
    G.write_json(str(out / "settle.json"), res)
    if chosen is not None:
        G.write_json(str(out / "cfg_settle.json"), dict(cfg, settle=chosen))
    return 0 if chosen is not None else 3


def look(a):
    """one 1.0x frame 0 at the middle position with the cfg's light: every region's median colour against the ACWM's (one process per light setting), the PNG"""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = env_of(a)
    cfg = env.cfg
    C = acwm_c()["colors"]
    tgt = {**C, **EXTRA_TARGETS}
    img = env.frame0(E.rows_of(cfg, 1.0), float(np.mean(cfg["cup_x"])), float(np.mean(cfg["cup_z"])))[0]
    ours = {k: region_median_v3(img, k) for k in ("background", "background_band", "table", "table_left", "table_centre", "table_right", "water")}
    dev = {k: float(np.abs(ours[k] - np.array(tgt[k])).max()) for k in ours}
    res = {"light_dir": cfg.get("light_dir"), "light_fov": cfg.get("light_fov"), "draw_planes": cfg.get("draw_planes"), "ours": {k: v.tolist() for k, v in ours.items()}, "max_dev": dev,
           "passed": bool(all(v <= 10 for v in dev.values())), "table_spread": float(np.ptp([ours["table_left"], ours["table_centre"], ours["table_right"]], 0).max())}
    G.write_json(str(out / "look.json"), res)
    png(str(out / "look_frame0.png"), img)
    print(json.dumps(res), flush=True)
    return 0 if res["passed"] else 3


def main(argv=None):
    import argparse
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(allow_abbrev=False, add_help=False)
    ap.add_argument("out")
    ap.add_argument("--config", default=None)
    ap.add_argument("--per", type=int, default=6)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--tol", type=float, default=0.02)
    ap.add_argument("--settles", type=int, nargs="+", default=[60, 120, 180, 240, 300])
    ap.add_argument("--tune_fill", action="store_true")
    ap.add_argument("--sweep_settle", action="store_true")
    ap.add_argument("--look", action="store_true")
    a, rest = ap.parse_known_args(argv)
    if a.tune_fill:
        return tune_fill(a)
    if a.sweep_settle:
        return sweep_settle(a)
    if a.look:
        return look(a)
    return V1.main(argv)


if __name__ == "__main__":
    sys.exit(main())
