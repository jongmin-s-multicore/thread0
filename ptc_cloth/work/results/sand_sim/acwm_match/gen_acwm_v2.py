#!/usr/bin/env python3
"""gen_acwm_v2.py: gen_acwm.py (SHA256SUMS_gen_acwm 06ee3fd0, sent for V, imported unchanged) plus what design 20261209_sand_acwm_match 12 added (Designer 2026-12-09; Coder0):
  - friction in the config: {"radius", "layers", "nx1", "friction"} (scene parameters 4 and 5: static = dynamic friction, default 1.0 = sand v3's), applied in Sim.reset;
  - colours: the sand colour and the table colour can be set in the config ("sand_color", "table_color") or in the json given by $AM_COLORS (the output of --colors --tune);
  - V-color: --colors renders one 1.0x episode with the board far away and checks the median sand pixel and a table patch against the targets (survey 3.3 / 3.2: sand (77, 219, 253),
    table (226, 224, 225)) within 10 per channel; --tune adjusts the colours (up to 6 rounds) and writes colors_cfg.json {"sand_color", "table_color", "passed", ...};
  - the second calibration stage (design 12): --calibrate2 --base_config cfg.json --frictions 0.25 0.5 1.0: the pair of the first stage (cfg_r<r>_L<L>.json) with each friction, nx1 tuned again
    to the 4,719 px target, then C1, C2, C3 on the same 20 ACWM episodes -> calibrate2_r<r>_L<L>.json and cfg_r<r>_L<L>_f<f>.json;
  - --benchall: the generation time of every cfg_*.json of a folder (one bench.json per config).
Everything else (scene, action law, D records, smoke, V-cam, calibrate, bench, gen, merge, status, claim) is gen_acwm.py's: this file patches that module's Sim, load_cfg, run_episode
and DEFAULT_CFG before calling its main(). The record of every episode gets "friction".
usage: python gen_acwm_v2.py <out> [gen_acwm.py's options] | --colors [--tune] | --calibrate2 --base_config F --frictions .. | --benchall --cfg_dir D
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen_acwm as B  # noqa: E402

B.DEFAULT_CFG.update({"friction": 1.0, "sand_color": None, "table_color": None})
DEF_SAND, DEF_TABLE = tuple(B.SAND_COLOR), tuple(B.TABLE_COLOR)      # gen_acwm's constants; B.SAND_COLOR / B.TABLE_COLOR are set at every reset
TARGET_SAND, TARGET_TABLE = np.array([77.0, 219.0, 253.0]), np.array([226.0, 224.0, 225.0])
COLOR_TOL = 10.0
_FAR = np.tile(np.array([[30.0, 30.0, 0.0]]), (2, 1))


def env_colors():
    p = os.environ.get("AM_COLORS")
    return json.load(open(p)) if p and os.path.exists(p) else {}


def colors_of(cfg):
    """(sand, table) colour: the config's, else $AM_COLORS's, else gen_acwm's constants"""
    e = env_colors()
    return tuple(cfg.get("sand_color") or e.get("sand_color") or DEF_SAND), tuple(cfg.get("table_color") or e.get("table_color") or DEF_TABLE)


class _PF:
    """pyflex with set_scene's static and dynamic friction (parameters 4 and 5) taken from the simulation's config"""

    def __init__(self, pf, sim):
        object.__setattr__(self, "_pf", pf)
        object.__setattr__(self, "_sim", sim)

    def __getattr__(self, k):
        return getattr(self._pf, k)

    def set_scene(self, i, params):
        p = np.array(params, np.float32)
        p[4] = p[5] = float(self._sim.cfg.get("friction", 1.0))
        return self._pf.set_scene(i, p)


class Sim(B.Sim):
    def __init__(self, cfg=None, red_table=False):
        super().__init__(cfg, red_table)
        self.pf = _PF(self.pf, self)

    def reset(self, amount, seed, jitter_frac=B.JITTER_FRAC):
        B.SAND_COLOR, B.TABLE_COLOR = colors_of(self.cfg)
        return super().reset(amount, seed, jitter_frac)


_run_episode = B.run_episode


def run_episode(sim, amount, seed, **kw):
    frames, rec, ok, ms = _run_episode(sim, amount, seed, **kw)
    rec["friction"] = float(sim.cfg.get("friction", 1.0))
    rec["sand_color"], rec["table_color"] = [float(x) for x in colors_of(sim.cfg)[0]], [float(x) for x in colors_of(sim.cfg)[1]]
    return frames, rec, ok, ms


B.Sim, B.run_episode = Sim, run_episode


# ------------------------------------------------------------------ V-color
def measure_colors(sim):
    """median sand pixel and a table patch of a settled 1.0x episode with the board far away -> (sand rgb, table rgb)"""
    fr, rec, ok, ms = B.run_episode(sim, 1.0, 1, poses=_FAR, settle=B.SETTLE)
    f = fr[0]
    return np.median(f[ms[0]], 0), np.median(f[215:225, 240:272].reshape(-1, 3), 0), int(ms[0].sum())


def colors_cmd(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = B.load_cfg(a.config)
    sand_c, table_c = [list(x) for x in colors_of(cfg)]
    sim = Sim(cfg)
    hist = []
    for k in range(6 if a.tune else 1):
        sim.cfg = dict(cfg, sand_color=sand_c, table_color=table_c)
        sand, table, n = measure_colors(sim)
        ok = bool((np.abs(sand - TARGET_SAND) <= COLOR_TOL).all() and (np.abs(table - TARGET_TABLE) <= COLOR_TOL).all())
        hist.append({"sand_color": sand_c, "table_color": table_c, "sand_median_rgb": sand.tolist(), "table_rgb": table.tolist(), "sand_px": n, "passed": ok})
        print(json.dumps(hist[-1]), flush=True)
        if ok or not a.tune:
            break
        sand_c = [float(np.clip(c + 0.8 * (t - m) / 255.0, 0.0, 1.0)) for c, t, m in zip(sand_c, TARGET_SAND, sand)]
        table_c = [float(np.clip(c + 0.8 * (t - m) / 255.0, 0.0, 1.0)) for c, t, m in zip(table_c, TARGET_TABLE, table)]
    res = dict(hist[-1], target={"sand": TARGET_SAND.tolist(), "table": TARGET_TABLE.tolist()}, tolerance=COLOR_TOL, rounds=len(hist), code_sha256=B.sha256(__file__))
    B.write_json(str(out / ("colors_cfg.json" if a.tune else "colors.json")), res)
    return 0 if res["passed"] else 3


# ------------------------------------------------------------------ second calibration stage
def tune_nx(sim, base, friction, nx, tmask, tol=0.03, rounds=6):
    seen = {}
    for _ in range(rounds):
        sim.cfg = dict(base, nx1=nx, friction=friction)
        _, rec, _, _ = B.run_episode(sim, 1.0, 11, poses=_FAR, tmask=tmask)
        px = rec["sand_px"][0]
        seen[nx] = px
        if abs(px / B.TARGET_PX - 1) <= tol:
            break
        new = int(round(nx * math.sqrt(B.TARGET_PX / px)))
        if new == nx or new in seen:
            new = nx + (1 if px < B.TARGET_PX else -1)
        if new in seen:
            break
        nx = new
    best = min(seen, key=lambda k: abs(seen[k] / B.TARGET_PX - 1))
    return best, seen[best]


def evaluate(sim, cfg, idx, m, orig, tm, out, tag):
    import cv2
    rows, t0 = [], time.time()
    sim.cfg = cfg
    for k, i in enumerate(idx):
        poses = B.poses_from_original(m[int(i)]["actions"].numpy())
        fr, rec, ok, ms = B.run_episode(sim, 1.0, 7_000 + int(i), poses=poses, tmask=tm)
        o = orig[k]
        iou = [float((ms[t] & B.sand_mask(o["frames"][t])).sum() / max((ms[t] | B.sand_mask(o["frames"][t])).sum(), 1)) for t in (12, 32, 63) if t < len(ms)]
        rows.append({"ok": ok, "px0": rec["sand_px"][0], "C1": rec["sand_px"][-1] / max(rec["sand_px"][0], 1), "C2": iou, "C3": rec["sand_px_off"][-1] / max(rec["sand_px"][0], 1),
                     "n": rec["n_particles"], "area_f0": rec["area_f0"], "h99_f0": rec["h99_f0"]})
        if k < 4:
            cv2.imwrite(str(out / f"{tag}_ep{int(i)}.png"), cv2.cvtColor(np.concatenate([np.concatenate([o["frames"][t] for t in (0, 32, 63)], 1), np.concatenate([fr[t] for t in (0, 32, 63)], 1)], 0),
                                                                          cv2.COLOR_RGB2BGR))
    px0, C1 = np.array([r["px0"] for r in rows], float), np.array([r["C1"] for r in rows])
    C2, C3 = np.array([np.mean(r["C2"]) for r in rows]), np.array([r["C3"] for r in rows])
    return {"n_particles": rows[0]["n"], "ok": int(sum(r["ok"] for r in rows)), "px0_median": float(np.median(px0)), "px0_vs_target": float(np.median(px0) / B.TARGET_PX - 1),
            "px0_within_10pct": bool(abs(np.median(px0) / B.TARGET_PX - 1) <= 0.10), "area_f0_median": float(np.median([r["area_f0"] for r in rows])),
            "h99_f0_median": float(np.median([r["h99_f0"] for r in rows])), "C1_median": float(np.median(C1)), "C1_q05_q95": [float(np.quantile(C1, .05)), float(np.quantile(C1, .95))],
            "C1_in_range_1.07_1.52": bool(1.07 <= float(np.median(C1)) <= 1.52), "C2_mean": float(C2.mean()), "C3_share_gt5pct": float((C3 > .05).mean()), "C3_median": float(np.median(C3)),
            "seconds_per_episode_64f": round((time.time() - t0) / len(idx), 2)}


def load_orig(n):
    import decord
    R, idx, m = B.load_acwm_episodes(n)
    orig = []
    for i in idx:
        v = decord.VideoReader(str(R / m[int(i)]["video_path"]), num_threads=1)
        fr = {t: v[t].asnumpy() for t in (0, 12, 32, 63)}
        orig.append({"frames": fr})
    return R, idx, m, orig


def calibrate2(a, n_episodes=20):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    base = json.load(open(a.base_config))
    base = {k: base[k] for k in ("radius", "layers", "nx1")}
    R, idx, m, orig = load_orig(n_episodes)
    tm = B.table_mask()
    res = {"base": base, "episodes": [int(i) for i in idx], "frictions": {}}
    sim = Sim(dict(base))
    for f in a.frictions:
        nx1, px_t = tune_nx(sim, base, f, base["nx1"], tm)
        cfg = dict(base, nx1=nx1, friction=f)
        ev = evaluate(sim, cfg, idx, m, orig, tm, out, f"r{base['radius']}_L{base['layers']}_f{f}")
        res["frictions"][str(f)] = dict(ev, nx1=nx1, px_tuned=px_t)
        B.write_json(str(out / f"cfg_r{base['radius']}_L{base['layers']}_f{f}.json"), cfg)
        B.write_json(str(out / f"calibrate2_r{base['radius']}_L{base['layers']}.json"), res)
        print(f, json.dumps(res["frictions"][str(f)]), flush=True)
    return 0


def benchall(a):
    """bench.json of every cfg_*.json in a.cfg_dir (a.per episodes per amount) into <out>/bench_<name>.json"""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted(Path(a.cfg_dir).glob("cfg_*.json")):
        if (out / f"bench_{f.stem}.json").exists():
            continue
        b = Path(a.out) / f"b_{f.stem}"
        b.mkdir(exist_ok=True)
        a2 = type(a)(**{**vars(a), "out": str(b), "config": str(f)})
        B.bench(a2)
        os.replace(b / "bench.json", out / f"bench_{f.stem}.json")
        b.rmdir()
    return 0


def main(argv=None):
    import argparse
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(allow_abbrev=False, add_help=False)
    ap.add_argument("out")
    ap.add_argument("--config", default=None)
    ap.add_argument("--per", type=int, default=3)
    ap.add_argument("--colors", action="store_true")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--calibrate2", action="store_true")
    ap.add_argument("--base_config", default=None)
    ap.add_argument("--frictions", type=float, nargs="+", default=[0.25, 0.5, 1.0])
    ap.add_argument("--benchall", action="store_true")
    ap.add_argument("--cfg_dir", default=None)
    a, rest = ap.parse_known_args(argv)
    if a.colors:
        return colors_cmd(a)
    if a.calibrate2:
        if not a.base_config:
            raise SystemExit("--base_config is required")
        return calibrate2(a)
    if a.benchall:
        if not a.cfg_dir:
            raise SystemExit("--cfg_dir is required")
        import types
        return benchall(types.SimpleNamespace(out=a.out, config=None, per=a.per, cfg_dir=a.cfg_dir))
    return B.main(argv)


if __name__ == "__main__":
    sys.exit(main())
