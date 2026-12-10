#!/usr/bin/env python3
"""gen_wacwm.py: generator of the water data matched to the ACWM Pour Water scene (design results/lab/design/20261209_water_acwm_match 2-8, 12-16; Coder0 2026-12-09). Scene and env: wacwm_env.py.
Splits (each episode = 300 frames of 360 x 360, 10 fps; <out>/<split>/episode_%05d.mp4, .meta/episode_%05d.json, metadata.pt after --merge):
  one_train 900 (amount 1.0), range_train 900 (amount = one of the 98 original fill fractions / fill_1x, drawn by turning default_rng(0).permutation(98) round), the same 900 ACWM ind_train action
  rows and the same cup positions in both (paired); a<amount*100>_test 50 (the 50 ACWM ind_test action rows) and a<amount*100>_dec 80 (the 80 ind_train rows left over) for every amount of TEST_AMOUNTS.
  The 900 rows: default_rng(0).permutation of the 980 intact ind_train episodes (60-79 are broken), the first 900 train, the last 80 decoder.
  The cup position (x, z) is drawn per episode from the example's ranges (cfg cup_x, cup_z) with default_rng([seed, 11]); episodes of a kind with the same index use the same seed (paired over amounts).
Modes: --acwm_stats (CPU, ACWM files: fill fractions, C1-C3 of 20 episodes, colours -> wacwm_acwm_c.json), --smoke, --colors [--tune], --calibrate (S in 1, 2, 4), --bench, --claim / default (generate),
  --status, --merge, --clean_claims, --write_scene, --list_acwm. usage: see run_gen_wacwm.sh. A GPU is needed for everything except --acwm_stats, --status, --merge, --write_scene, --list_acwm."""
import argparse
import glob
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "sand_sim"))
import wacwm_measure as M  # noqa: E402
import gen_sand as G  # noqa: E402  (paths, is_done, write_json, sha256, who_am_i, tasks_of, status, clean_claims: generic helpers; not changed)

ACWM = Path(os.environ.get("WA_ACWM", "$DATA/data/acwm_phys/particle/pour_water"))
FILL98 = HERE / "wacwm_fill98.json"
ACWM_C = HERE / "wacwm_acwm_c.json"
TEST_AMOUNTS = {"a050": 0.5, "a069": 0.687, "a075": 0.75, "a100": 1.0, "a125": 1.25, "a147": 1.467, "a200": 2.0, "a203": 2.025, "a225": 2.25, "a250": 2.5, "a300": 3.0}
FAR_CANDIDATES = ("a300", "a250", "a225")                    # design 13: the largest whose smoke overflow median is <= OVERFLOW_MAX
OVERFLOW_MAX = 0.10
RANGE_GATE = ("a100", "a147")
N_TRAIN, N_TEST, N_DEC, N_BROKEN = 900, 50, 80, range(60, 80)
SEED_BASE, KIND_ID = 300_000_000, {"train": 1, "test": 2, "dec": 3}
MAX_ATTEMPTS = 5
TARGET_TOP, TARGET_WIDTH, TOP_TOL = 76.0, 72.0, 4.0           # design 12: V-cup at the middle position
POS_COL, POS_STD = 110.0, 7.99                                # design 14: V-pos
CAM_OBS = {"right_col": 298.5, "bottom_row": 285.0}           # geom_fit.json: the box's front right edge column and front bottom edge row


def sha256(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def name_of(amount):
    return f"a{int(math.floor(amount * 100 + 0.5 + 1e-9)):03d}"


def split_info(split):
    """-> (kind, amount name or None for one/range)"""
    if split in ("one_train", "range_train"):
        return "train", split.split("_")[0]
    name, kind = split.split("_")
    if kind not in ("test", "dec") or name not in TEST_AMOUNTS:
        raise ValueError(f"unknown split {split}")
    return kind, name


def counts(full=False):
    out = {"one_train": N_TRAIN, "range_train": N_TRAIN}
    out.update({f"{n}_test": N_TEST for n in TEST_AMOUNTS})
    out.update({f"{n}_dec": N_DEC for n in TEST_AMOUNTS})
    return out


def seed_of(kind, i, attempt=0):
    return int(np.random.SeedSequence([SEED_BASE, KIND_ID[kind], int(i), int(attempt)]).generate_state(1)[0])


_META = {}


def acwm_actions(split):
    """the ACWM metadata.pt's actions: array (n, 300, 4)"""
    if split not in _META:
        import torch
        m = torch.load(ACWM / split / "metadata.pt", map_location="cpu", weights_only=False)
        _META[split] = np.stack([np.asarray(e["actions"], np.float32) for e in m])
    return _META[split]


def train_rows():
    """(train indices (900), decoder indices (80)) of the ACWM ind_train, the intact 980 in the order default_rng(0).permutation"""
    valid = np.array([e for e in range(1000) if e not in N_BROKEN])
    p = np.random.default_rng(0).permutation(valid)
    return p[:N_TRAIN], p[N_TRAIN:N_TRAIN + N_DEC]


def fill_values():
    return json.load(open(FILL98))["values"]


def range_amounts(cfg, n=N_TRAIN):
    """the amounts of range_train: the 98 fill fractions turned round in the order of default_rng(0).permutation(98), divided by fill_1x"""
    v = np.array(fill_values())
    order = np.random.default_rng(0).permutation(len(v))
    return np.array([v[order[i % len(v)]] / cfg["fill_1x"] for i in range(n)])


def spec(cfg, split, i, attempt=0):
    """everything that makes episode i of a split: amount, rows, cup position, action rows, seed"""
    import wacwm_env as E
    kind, key = split_info(split)
    seed = seed_of(kind, i, attempt)
    rng = np.random.default_rng([seed, 11])
    x, z = float(rng.uniform(*cfg["cup_x"])), float(rng.uniform(*cfg["cup_z"]))
    if kind == "train":
        idx, src = int(train_rows()[0][i]), "ind_train"
        amount = 1.0 if key == "one" else float(range_amounts(cfg)[i])
    elif kind == "test":
        idx, src, amount = int(i), "ind_test", TEST_AMOUNTS[key]
    else:
        idx, src, amount = int(train_rows()[1][i]), "ind_train", TEST_AMOUNTS[key]
    return {"amount": amount, "rows": E.rows_of(cfg, amount), "x": x, "z": z, "seed": seed, "orig_split": src, "orig_index": idx, "actions": acwm_actions(src)[idx]}


def write_video(path, frames):
    import wacwm_env as E
    tmp = path + ".part.mp4"
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{E.IMG}x{E.IMG}", "-r", str(E.FPS), "-i", "-", "-an",
           "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-threads", "2", tmp]
    p = subprocess.run(cmd, input=np.ascontiguousarray(frames).tobytes(), capture_output=True)
    if p.returncode != 0:
        raise RuntimeError("ffmpeg failed: " + p.stderr.decode()[-500:])
    os.replace(tmp, path)


def make_one(env, out, split, i, who):
    t0 = time.time()
    for attempt in range(MAX_ATTEMPTS):
        sp = spec(env.cfg, split, i, attempt)
        frames, rec = env.episode(sp["rows"], sp["x"], sp["z"], sp["actions"])
        if frames is not None:
            break
    else:
        raise RuntimeError(f"{split} episode {i}: {MAX_ATTEMPTS} unstable attempts")
    d, mp4, meta = G.paths(out, split, i)
    os.makedirs(os.path.join(d, ".meta"), exist_ok=True)
    t_sim = time.time() - t0
    write_video(mp4, frames)
    n = rec["n_particles"]
    rec.update(video_path=os.path.basename(mp4), actions=np.asarray(sp["actions"]).tolist(), length=len(frames), seed=sp["seed"], attempt=attempt, amount=sp["amount"], rows=sp["rows"],
               cup_x=sp["x"], cup_z=sp["z"], orig_split=sp["orig_split"], orig_index=sp["orig_index"], solver_steps_per_frame=int(env.cfg["S"]), fps=10,
               overflow_frame0=float(1.0 - rec["particles_in_cup"][0] / n), gen_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), t_sim_s=round(t_sim, 2),
               t_s=round(time.time() - t0, 2), code_sha256=sha256(__file__), **who)
    G.write_json(meta, rec)
    return rec


def generate(a, splits, num):
    import wacwm_env as E
    env = E.WaterACWMEnv(load_cfg(a.config))
    who = G.who_am_i(a)
    done, t0 = 0, time.time()
    for split, i in G.tasks_of(splits, num):
        if G.is_done(a.out, split, i):
            continue
        if a.claim:
            cd = os.path.join(a.out, ".claim")
            os.makedirs(cd, exist_ok=True)
            try:
                os.close(os.open(os.path.join(cd, f"{split}_{i:05d}"), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            except FileExistsError:
                continue
        make_one(env, a.out, split, i, who)
        done += 1
        if done % 10 == 0:
            print(f"[{who['gen_worker']}] {done} episodes, {(time.time() - t0) / done:.1f} s/episode", flush=True)
    print(f"[{who['gen_worker']}] done: {done} episodes, {time.time() - t0:.0f} s", flush=True)
    return 0


def merge(out, splits):
    import torch
    res = {}
    for split in splits:
        files = sorted(glob.glob(os.path.join(out, split, ".meta", "episode_*.json")))
        if not files:
            continue
        recs = []
        for j, f in enumerate(files):
            r = json.load(open(f))
            if r["video_path"] != f"episode_{j:05d}.mp4":
                raise SystemExit(f"{split}: episode numbers are not 0 .. {len(files) - 1}")
            r["actions"] = torch.tensor(r["actions"], dtype=torch.float32)
            recs.append(r)
        torch.save(recs, os.path.join(out, split, "metadata.pt"))
        res[split] = len(recs)
    return res


def load_cfg(path=None):
    import wacwm_env as E
    return E.load_cfg(path or os.environ.get("AM_COLORS"))


def acwm_c():
    return json.load(open(ACWM_C))


# ------------------------------------------------------------------ the ACWM side (CPU)
def c_values(frames_water, frames_band):
    """C1: first frame where the band's water pixels reach half of the last frame's; C2: last / first frame water pixels; C3: share of the last frame's water pixels outside the band's columns"""
    b = np.asarray(frames_band, float)
    w = np.asarray(frames_water, float)
    c1 = int(np.argmax(b >= 0.5 * b[-1])) if b[-1] > 0 else -1
    return c1, float(w[-1] / max(w[0], 1.0))


def acwm_stats(a):
    import decord
    import torch
    out = {"fill_1x": load_cfg(a.config)["fill_1x"]}
    tr = torch.load(ACWM / "ind_train" / "metadata.pt", map_location="cpu", weights_only=False)
    valid = [e for e in range(1000) if e not in N_BROKEN]
    pick = [int(e) for e in np.random.default_rng(1).choice(valid, 20, replace=False)]
    eps = []
    for e in pick:
        v = decord.VideoReader(str(ACWM / "ind_train" / tr[e]["video_path"]), num_threads=1)
        fr = v.get_batch(list(range(len(v)))).asnumpy()
        ms = [M.water_mask(f) for f in fr]
        water = [int(m.sum()) for m in ms]
        band = [M.band_px(m) for m in ms]
        pr = M.probe(fr[0])
        c1, c2 = c_values(water, band)
        eps.append({"episode": e, "actions": np.asarray(tr[e]["actions"], np.float32).tolist(), "fill": pr["fill"] if pr else None, "C1": c1, "C2": c2, "water_px_f0": water[0],
                    "band_px_last": band[-1], "C3": float(1.0 - band[-1] / max(water[-1], 1))})
    out["episodes"] = eps
    f1 = [e["C1"] for e in eps]
    out["C1_median"], out["C2_median"], out["C3_median"] = float(np.median(f1)), float(np.median([e["C2"] for e in eps])), float(np.median([e["C3"] for e in eps]))
    te = torch.load(ACWM / "ind_test" / "metadata.pt", map_location="cpu", weights_only=False)
    bg, tab, wat = [], [], []
    for e in range(10):
        f = decord.VideoReader(str(ACWM / "ind_test" / te[e]["video_path"]), num_threads=1)[0].asnumpy()
        bg.append(np.median(f[0:30].reshape(-1, 3), 0))
        tab.append(np.median(f[330:360, 100:260].reshape(-1, 3), 0))
        m = M.water_mask(f)
        wat.append(np.median(f[m], 0))
    out["colors"] = {"background": np.median(bg, 0).tolist(), "table": np.median(tab, 0).tolist(), "water": np.median(wat, 0).tolist(),
                     "regions": "background rows 0-30, table rows 330-360 x columns 100-260 (frame 0 of ind_test 0-9), water = the mask's pixels"}
    G.write_json(str(a.out), out)
    print(json.dumps({k: v for k, v in out.items() if k not in ("episodes",)}), flush=True)
    return 0


# ------------------------------------------------------------------ smoke, colours, calibration, bench (GPU)
def env_of(a):
    import wacwm_env as E
    return E.WaterACWMEnv(load_cfg(a.config))


def png(path, img):
    from PIL import Image
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(np.asarray(img)).save(path)


def region_median(img, kind):
    if kind == "background":
        return np.median(img[0:30].reshape(-1, 3), 0)
    if kind == "table":
        return np.median(img[330:360, 100:260].reshape(-1, 3), 0)
    m = M.water_mask(img)
    return np.median(img[m], 0) if m.any() else np.zeros(3)


def cam_check(img):
    """V-cam: the rendered box's front right edge column (the rightmost gray wire pixel in rows 200-290) and front bottom edge row (the lowest, columns 200-290)"""
    f = img.astype(np.int16)
    g = f.mean(-1)
    gray = (g > 150) & (g < 225) & ((f.max(-1) - f.min(-1)) < 8)
    cols = np.nonzero(gray[200:290].any(0))[0]
    rows = np.nonzero(gray[:, 200:290].any(1))[0]
    rc = float(cols.max()) if len(cols) else float("nan")
    br = float(rows[rows < 300].max()) if len(rows[rows < 300]) else float("nan")
    return {"right_col": rc, "bottom_row": br, "obs": CAM_OBS, "passed": bool(abs(rc - CAM_OBS["right_col"]) <= 2.0 and abs(br - CAM_OBS["bottom_row"]) <= 2.0)}


def smoke(a):
    import wacwm_env as E
    out = Path(a.out)
    if (out / "checks.json").exists():
        raise SystemExit(f"{out}/checks.json exists")
    out.mkdir(parents=True, exist_ok=True)
    env = env_of(a)
    cfg = env.cfg
    C = acwm_c()
    res = {"cfg": cfg, "per": a.per, "code_sha256": sha256(__file__), "env_sha256": sha256(HERE / "wacwm_env.py"), "amounts": {}}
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
    res["passed"] = bool(all(res[k]["passed"] for k in ("V-amount", "V-mask", "V-count", "V-cup", "V-cam", "V-color", "V-pos", "V-action")))
    G.write_json(str(out / "checks.json"), res)
    print(json.dumps({k: res[k]["passed"] for k in res if k.startswith("V-")}), flush=True)
    return 0


def colors(a):
    """V-color: one 1.0x frame 0, the rendered medians against the ACWM frames'; --tune adjusts cfg colours (up to 4 rounds) -> colors_cfg.json"""
    import wacwm_env as E
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = env_of(a)
    C = acwm_c()["colors"]
    cfg = dict(env.cfg)
    rep = []
    for rnd in range(5 if a.tune else 1):
        env.cfg = cfg
        img = env.frame0(E.rows_of(cfg, 1.0), float(np.mean(cfg["cup_x"])), float(np.mean(cfg["cup_z"])))[0]
        ours = {k: region_median(img, k) for k in ("background", "table", "water")}
        dev = {k: float(np.abs(ours[k] - np.array(C[k])).max()) for k in ours}
        rep.append({"round": rnd, "ours": {k: v.tolist() for k, v in ours.items()}, "max_dev": dev, "water_color": cfg["water_color"], "table_color": cfg["table_color"]})
        print(json.dumps(rep[-1]), flush=True)
        if not a.tune or all(v <= 10 for k, v in dev.items() if k != "background"):
            break
        for key, k in (("water_color", "water"), ("table_color", "table")):
            ratio = np.array(C[k]) / np.maximum(ours[k], 1.0)
            cfg[key] = [float(min(max(c * r, 0.0), 1.0)) for c, r in zip(cfg[key], ratio)]
    G.write_json(str(out / "colors.json"), {"target": C, "rounds": rep})
    if a.tune:
        G.write_json(str(out / "colors_cfg.json"), {k: cfg[k] for k in ("water_color", "table_color")})
    png(str(out / "colors_frame0.png"), img)
    return 0


def rows_of_episode(env, C, e, S):
    import wacwm_env as E
    cfg = env.cfg
    cfg["S"] = S
    amt = e["fill"] / cfg["fill_1x"]
    rng = np.random.default_rng([e["episode"], 11])
    x, z = float(rng.uniform(*cfg["cup_x"])), float(rng.uniform(*cfg["cup_z"]))
    t0 = time.time()
    frames, rec = env.episode(E.rows_of(cfg, amt), x, z, np.array(e["actions"], np.float32))
    return frames, rec, time.time() - t0


def calibrate(a):
    """C1, C2, C3 for S in a.S on the 20 ACWM episodes (the actions and fill fractions in wacwm_acwm_c.json); the S whose C1 median is closest to the ACWM median (within 2 frames: C2 closest)"""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = env_of(a)
    C = acwm_c()
    res = {"acwm": {k: C[k] for k in ("C1_median", "C2_median", "C3_median")}, "S": {}}
    for S in a.S:
        c1, c2, c3, t = [], [], [], []
        for e in C["episodes"][:a.n]:
            frames, rec, dt = rows_of_episode(env, C, e, S)
            if frames is None:
                continue
            u1, u2 = c_values(rec["water_px"], rec["band_px"])
            c1.append(u1)
            c2.append(u2)
            c3.append(float(1.0 - rec["band_px"][-1] / max(rec["water_px"][-1], 1)))
            t.append(dt)
        res["S"][str(S)] = {"n": len(c1), "C1_median": float(np.median(c1)) if c1 else None, "C2_median": float(np.median(c2)) if c2 else None, "C3_median": float(np.median(c3)) if c3 else None,
                            "C1": c1, "seconds_per_episode_median": float(np.median(t)) if t else None}
        print(S, json.dumps({k: v for k, v in res["S"][str(S)].items() if k not in ("C1",)}), flush=True)
        G.write_json(str(out / "calibrate.json"), res)
    ok = {S: v for S, v in res["S"].items() if v["C1_median"] is not None}
    d = {S: abs(v["C1_median"] - C["C1_median"]) for S, v in ok.items()}
    best = min(d, key=d.get)
    near = [S for S in d if d[S] <= d[best] + 2]
    pick = min(near, key=lambda S: abs(ok[S]["C2_median"] - C["C2_median"])) if len(near) > 1 else best
    res["chosen_S"] = int(pick)
    res["rule"] = "S with the C1 median closest to the ACWM median; within 2 frames of the best: the C2 median closest to the ACWM's"
    res["C1_gap_frames_to_acwm"] = d[pick]
    res["lab_note_if_gap_over_10"] = bool(d[pick] > 10)
    G.write_json(str(out / "calibrate.json"), res)
    print(json.dumps({"chosen_S": res["chosen_S"], "C1_gap": d[pick]}), flush=True)
    return 0


def bench(a):
    """generation time per episode (simulation + mp4 encoding) at three amounts and the projected hours of all splits on one host with one worker, and with --workers"""
    import wacwm_env as E
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = env_of(a)
    act = np.array(acwm_c()["episodes"][0]["actions"], np.float32)
    res, mid = {}, (float(np.mean(env.cfg["cup_x"])), float(np.mean(env.cfg["cup_z"])))
    num = counts()
    for name in ("a100", "a225", "a300"):
        ts = []
        for _ in range(a.per):
            t0 = time.time()
            frames, rec = env.episode(E.rows_of(env.cfg, TEST_AMOUNTS[name]), *mid, act)
            if frames is None:
                continue
            tmp = out / "bench.mp4"
            write_video(str(tmp), frames)
            os.remove(tmp)
            ts.append(time.time() - t0)
        res[name] = {"seconds_per_episode_median": float(np.median(ts)) if ts else None}
    secs = lambda n: res["a300" if TEST_AMOUNTS[n] >= 2.5 else "a225" if TEST_AMOUNTS[n] >= 2.0 else "a100"]["seconds_per_episode_median"]
    total = sum(secs(s.split("_")[0]) * c if s not in ("one_train", "range_train") else res["a100"]["seconds_per_episode_median"] * c for s, c in num.items())
    res["episodes"] = sum(num.values())
    res["hours_one_worker"] = total / 3600
    res["hours_with_workers"] = {str(w): total / 3600 / w for w in (1, 2, 3)}
    res["rule"] = "all splits on one host within 36 hours (design 8)"
    res["passed_with_2_workers"] = bool(total / 3600 / 2 <= 36)
    G.write_json(str(out / "bench.json"), res)
    print(json.dumps(res), flush=True)
    return 0


def write_scene(a):
    """chosen_scene.json for the sealed reader (design 15-16): S, viscosity, the far amount, C1 medians, ranges, gate amounts, overflow medians, the checks' sha256"""
    cfg = load_cfg(a.config)
    cal = json.load(open(a.calibrate_file))
    chk = json.load(open(a.smoke_checks))
    C = acwm_c()
    out = Path(a.out) / "chosen_scene.json"
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    v = np.array(fill_values()) / cfg["fill_1x"]
    scene = {"solver_steps_per_frame": int(cal["chosen_S"]), "viscosity": cfg["viscosity"], "far_amount": chk["far_amount"]["chosen"], "C1_median_ours": cal["S"][str(cal["chosen_S"])]["C1_median"],
             "C1_median_acwm": C["C1_median"], "config_sha256": hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(), "cfg": cfg,
             "smoke_overflow_median": {n: chk["amounts"][n]["overflow_median"] for n in ("a200", "a225", "a250", "a300")}, "smoke_checks_sha256": sha256(a.smoke_checks),
             "range_bounds": [float(v.min()), float(v.max())], "range_gate_amounts": list(RANGE_GATE), "fill_fraction_1x": cfg["fill_1x"], "test_amounts": TEST_AMOUNTS,
             "far_candidates": list(FAR_CANDIDATES), "overflow_max": OVERFLOW_MAX, "code_sha256": sha256(__file__), "calibrate_sha256": sha256(a.calibrate_file)}
    G.write_json(str(out), scene)
    print(json.dumps({k: scene[k] for k in ("solver_steps_per_frame", "far_amount", "range_bounds")}), flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    ap.add_argument("out")
    ap.add_argument("--splits", default="")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--claim", action="store_true")
    ap.add_argument("--name", default="")
    ap.add_argument("--config", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--per", type=int, default=6)
    ap.add_argument("--n_pos", type=int, default=20)
    ap.add_argument("--colors", action="store_true")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--S", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--acwm_stats", action="store_true")
    ap.add_argument("--list_acwm", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--clean_claims", action="store_true")
    ap.add_argument("--write_scene", action="store_true")
    ap.add_argument("--calibrate_file", default=None)
    ap.add_argument("--smoke_checks", default=None)
    a = ap.parse_args(argv)
    num = counts()
    splits = [s for s in (a.splits.split(",") if a.splits else num) if s]
    for s in splits:
        if s not in num:
            raise SystemExit(f"{s} has no count")
    if a.n:
        num = {s: a.n for s in num}
    if a.status:
        print(json.dumps(G.status(a.out, splits, num)), flush=True)
        return 0
    if a.merge:
        print(json.dumps(merge(a.out, splits)), flush=True)
        return 0
    if a.clean_claims:
        print(json.dumps({"removed": G.clean_claims(a.out, splits, num)}), flush=True)
        return 0
    if a.list_acwm:
        print(json.dumps({"dir": str(ACWM), "files": ["ind_train/metadata.pt", "ind_test/metadata.pt"]}), flush=True)
        return 0
    if a.acwm_stats:
        a.out = a.out if a.out.endswith(".json") else str(Path(a.out) / "wacwm_acwm_c.json")
        return acwm_stats(a)
    if a.write_scene:
        return write_scene(a)
    if a.colors:
        return colors(a)
    if a.calibrate:
        a.n = a.n or 20
        return calibrate(a)
    if a.bench:
        return bench(a)
    if a.smoke:
        return smoke(a)
    return generate(a, splits, num)


if __name__ == "__main__":
    sys.exit(main())
