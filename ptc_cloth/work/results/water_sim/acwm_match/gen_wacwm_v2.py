#!/usr/bin/env python3
"""gen_wacwm_v2.py: gen_wacwm.py (SHA256SUMS_gen_wacwm 3944734c, sent for V, imported unchanged) with two more smoke checks of design 18 (Designer 2026-12-09; Coder0), after the Engineer's V (water_sim.md 18):
  - V-fill: the fill fraction of our frame 0, measured with the probe that counted the original (wacwm_measure.probe), 1.0x median within 5 % of 0.3999; 0.5-2.25x: fill / (0.3999 a) described
    (a250, a300 left out): checks.json "V-fill";
  - V-settle: the screen water pixels of frames 0-3 (the cup is still) change at most 2 % in every amount (a 4-frame episode per amount and position): checks.json "V-settle".
  V-cam (the box's front line, 2 px), the range amounts' permutation, C2 1.68, 60 settle steps and the cup's margins stay as in gen_wacwm.py (accepted in design 18).
The smoke here is gen_wacwm.smoke with these two blocks inserted; everything else (modes, splits, generation, merge, scene) is gen_wacwm's. The result's "passed" needs V-fill and V-settle too.
usage: as gen_wacwm.py
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen_wacwm as V1  # noqa: E402
import wacwm_measure as M  # noqa: E402
from gen_wacwm import (TEST_AMOUNTS, FAR_CANDIDATES, OVERFLOW_MAX, TARGET_TOP, TARGET_WIDTH, TOP_TOL, POS_COL, POS_STD, G, acwm_c, cam_check, env_of, png, region_median, sha256)  # noqa: E402,F401
import json  # noqa: E402,F401
import os  # noqa: E402,F401
import time  # noqa: E402,F401


def smoke(a):
    import wacwm_env as E
    out = Path(a.out)
    if (out / "checks.json").exists():
        raise SystemExit(f"{out}/checks.json exists")
    out.mkdir(parents=True, exist_ok=True)
    env = env_of(a)
    cfg = env.cfg
    C = acwm_c()
    res = {"cfg": cfg, "per": a.per, "code_sha256": sha256(__file__), "gen_wacwm_sha256": sha256(HERE / "gen_wacwm.py"), "env_sha256": sha256(HERE / "wacwm_env.py"), "amounts": {}}
    n1 = E.n_particles(cfg, 1.0)
    rng = np.random.default_rng(5)
    t0 = time.time()
    px_med, n_med, hsv_med, ok_count = {}, {}, {}, True
    for name, amt in TEST_AMOUNTS.items():
        rows, ov, pxs, hsv, probes = E.rows_of(cfg, amt), [], [], [], []
        for k in range(a.per):
            x, z = float(rng.uniform(*cfg["cup_x"])), float(rng.uniform(*cfg["cup_z"]))
            img, cnt, px = env.frame0(rows, x, z)
            n = E.n_particles(cfg, amt)
            ok_count &= sum(cnt) == n == env.n_water
            ov.append(1.0 - cnt[0] / n)
            pxs.append(px)
            hsv.append(int(M.hsv_mask(img).sum()))
            pr = M.probe(img)
            if pr:
                probes.append(pr)
            if k == 0:
                png(str(out / f"frame0_{name}.png"), img)
        px_med[name], n_med[name], hsv_med[name] = float(np.median(pxs)), E.n_particles(cfg, amt), float(np.median(hsv))
        res["amounts"][name] = {"amount": amt, "rows": rows, "n_particles": n_med[name], "n_over_amount_n1": n_med[name] / (amt * n1), "overflow_median": float(np.median(ov)),
                                "overflow_max": float(max(ov)), "water_px_median": px_med[name], "water_px_hsv_median": hsv_med[name], "fill_probe_median": float(np.median([p["fill"] for p in probes])) if probes else None,
                                "droplet_share_median": float(np.median([p["outside_share"] for p in probes])) if probes else None, "seconds_per_frame0": round((time.time() - t0) / (len(res["amounts"]) + 1) / a.per, 2)}
        print(name, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res["amounts"][name].items()}), flush=True)
    res["V-amount"] = {"rule": "n particles within 2 % of amount x n(1.0)", "max_abs_dev": max(abs(v["n_over_amount_n1"] - 1) for v in res["amounts"].values()),
                       "passed": bool(all(abs(v["n_over_amount_n1"] - 1) <= 0.02 for v in res["amounts"].values()))}
    names = list(TEST_AMOUNTS)
    corr = float(np.corrcoef([px_med[n] for n in names], [n_med[n] for n in names])[0, 1])
    corr_h = float(np.corrcoef([px_med[n] for n in names], [hsv_med[n] for n in names])[0, 1])
    res["V-mask"] = {"rule": "water mask pixels vs particles over the amounts, correlation >= 0.9; and the colour rule's pixel counts vs the October tool's HSV mask (hue 98-110, S > 70, V > 100) over the amounts, correlation >= 0.95 (design 17)",
                     "corr": corr, "corr_hsv": corr_h, "passed": bool(corr >= 0.9 and corr_h >= 0.95)}
    res["V-count"] = {"rule": "in cup + in box + outside + lost = particles, every frame 0 here and every frame of the full episodes", "frame0_passed": bool(ok_count)}
    # V-fill (design 18): the probe's fill fraction (the one that counted the original) of our frame 0 against 0.3999 a; 1.0x within 5 %, the others described, 2.5x and 3.0x left out
    fl = {n: res["amounts"][n]["fill_probe_median"] for n in names}
    ratio = {n: (fl[n] / (cfg["fill_1x"] * TEST_AMOUNTS[n]) if fl[n] else None) for n in names if TEST_AMOUNTS[n] <= 2.25}
    one = fl["a100"]
    res["V-fill"] = {"rule": f"the 1.0x frame 0 fill fraction (water bbox height / cup height, the original's probe) within 5 % of {cfg['fill_1x']} (design 18)", "fill_probe_a100": one,
                     "ratio_a100_to_target": (one / cfg["fill_1x"]) if one else None, "passed": bool(one and abs(one / cfg["fill_1x"] - 1) <= 0.05),
                     "ratio_to_target_0.5_to_2.25_described": ratio, "left_out": ["a250", "a300"]}
    # V-settle (design 18): the screen water pixels of frames 0-3 (the cup is still) change at most 2 % in every amount
    act0 = np.array(C["episodes"][0]["actions"], np.float32)
    settle_change = {}
    for name, amt in TEST_AMOUNTS.items():
        ch = []
        for k in range(a.per):
            x, z = float(rng.uniform(*cfg["cup_x"])), float(rng.uniform(*cfg["cup_z"]))
            fr4, rec4 = env.episode(E.rows_of(cfg, amt), x, z, act0, n_frames=4)
            if fr4 is None:
                ch.append(float("inf"))
                continue
            w = np.array(rec4["water_px"], float)
            ch.append(float(np.abs(w[1:] - w[0]).max() / max(w[0], 1.0)))
        settle_change[name] = float(max(ch))
    res["V-settle"] = {"rule": "frames 0-3 screen water pixels change at most 2 % in every amount (design 18)", "change_max": settle_change, "max_change": max(settle_change.values()),
                       "passed": bool(max(settle_change.values()) <= 0.02)}
    # V-cup, V-cam, V-color, V-pos at 1.0
    mid = (float(np.mean(cfg["cup_x"])), float(np.mean(cfg["cup_z"])))
    img, cnt, _ = env.frame0(E.rows_of(cfg, 1.0), *mid)
    pr = M.probe(img)
    png(str(out / "frame0_a100_middle.png"), img)
    res["V-cup"] = {"rule": f"1.0x at the middle position: top line {TARGET_TOP} +- {TOP_TOL}, outer width {TARGET_WIDTH} +- {TOP_TOL} px", "top": pr["top"] if pr else None, "cup_w": pr["cup_w"] if pr else None,
                    "water_w": pr["water_w"] if pr else None, "passed": bool(pr and abs(pr["top"] - TARGET_TOP) <= TOP_TOL and abs(pr["cup_w"] - TARGET_WIDTH) <= TOP_TOL)}
    res["V-cam"] = cam_check(img)
    col = {k: region_median(img, k).tolist() for k in ("background", "table", "water")}
    tgt = C["colors"]
    res["V-color"] = {"rule": "median colours of the background, table and water pixels within 10 per channel of the ACWM frames", "ours": col, "acwm": {k: tgt[k] for k in col},
                      "passed": bool(all(np.abs(np.array(col[k]) - np.array(tgt[k])).max() <= 10 for k in col))}
    cc, pos_rows = [], []
    for k in range(a.n_pos):
        x, z = float(rng.uniform(*cfg["cup_x"])), float(rng.uniform(*cfg["cup_z"]))
        pr_k = M.probe(env.frame0(E.rows_of(cfg, 1.0), x, z)[0])
        if pr_k:
            cc.append(pr_k["centre_col"])
            pos_rows.append({"x": x, "z": z, "centre_col": pr_k["centre_col"], "cup_w": pr_k["cup_w"], "top": pr_k["top"]})
    res["V-pos"] = {"rule": f"cup centre column median within 5 of {POS_COL}, std 0.5-2 x {POS_STD}", "median": float(np.median(cc)) if cc else None, "std": float(np.std(cc)) if cc else None, "n": len(cc),
                    "passed": bool(cc and abs(np.median(cc) - POS_COL) <= 5 and 0.5 * POS_STD <= np.std(cc) <= 2 * POS_STD), "rows": pos_rows}
    # full episodes: V-action, V-count, stability
    full = {}
    act = np.array(C["episodes"][0]["actions"], np.float32)
    for name, amt in (("a100", 1.0), ("a225", 2.25)):
        t1 = time.time()
        frames, rec = env.episode(E.rows_of(cfg, amt), *mid, act)
        if frames is None:
            full[name] = {"failed": rec["fail"]}
            continue
        tot = np.array([rec["particles_in_cup"], rec["particles_in_box"], rec["particles_outside"], rec["particles_lost"]]).sum(0)
        cum = np.degrees(np.concatenate([[0.0], np.cumsum(act[:E.N_FRAMES - 1, 3])]))
        dev = float(np.abs(np.array(rec["cup_angle_deg"]) - cum).max())
        full[name] = {"seconds": round(time.time() - t1, 1), "count_ok": bool((tot == rec["n_particles"]).all()), "angle_dev_max_deg": dev, "box_px_last": rec["band_px"][-1],
                      "water_px_f0": rec["water_px"][0], "water_px_last": rec["water_px"][-1], "outside_last_over_n": rec["particles_outside"][-1] / rec["n_particles"], "lost_last_over_n": rec["particles_lost"][-1] / rec["n_particles"]}
        for f in [f for f in (0, 60, 150, 299) if f < len(frames)]:
            png(str(out / f"{name}_f{f:03d}.png"), frames[f])
    res["full_episodes"] = full
    res["V-action"] = {"rule": "the cup angle read back from the shape sent to the solver equals the cumulated ACWM action within 1 degree, every frame", "dev_max_deg": {k: v.get("angle_dev_max_deg") for k, v in full.items()},
                       "passed": bool(full and all(v.get("angle_dev_max_deg", 99) <= 1.0 for v in full.values()))}
    res["V-count"]["full_passed"] = bool(full and all(v.get("count_ok") for v in full.values()))
    res["V-count"]["passed"] = bool(res["V-count"]["frame0_passed"] and res["V-count"]["full_passed"])
    ov = {n: res["amounts"][n]["overflow_median"] for n in FAR_CANDIDATES}
    far = next((n for n in FAR_CANDIDATES if ov[n] <= OVERFLOW_MAX), None)
    res["far_amount"] = {"rule": f"the largest of {FAR_CANDIDATES} with the overflow median <= {OVERFLOW_MAX} (design 13)", "overflow_median": ov, "chosen": far,
                         "a200_overflow_median": res["amounts"]["a200"]["overflow_median"]}
    res["passed"] = bool(all(res[k]["passed"] for k in ("V-amount", "V-fill", "V-settle", "V-mask", "V-count", "V-cup", "V-cam", "V-color", "V-pos", "V-action")))
    G.write_json(str(out / "checks.json"), res)
    print(json.dumps({k: res[k]["passed"] for k in res if k.startswith("V-")}), flush=True)
    return 0


V1.smoke = smoke


def main(argv=None):
    return V1.main(argv)


if __name__ == "__main__":
    sys.exit(main())
