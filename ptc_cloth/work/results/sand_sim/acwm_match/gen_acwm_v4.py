#!/usr/bin/env python3
"""gen_acwm_v4.py: gen_acwm_v3.py (sent for V, imported unchanged) plus design 20261209_sand_acwm_match 18 and 19 (Designer 2026-12-09; Coder0):
  - config key "friction_settle": the friction (static = dynamic) of the settling phase, "friction" being that of the rest of the episode (frame 0 on). PyFleX has no call that changes the
    friction of a running scene (the parameters are set by the scene's Initialize), so the switch is made without a rebuild: the pile is settled in a scene made with friction_settle, its
    particle positions are read, the scene is made again with "friction" (same particle counts, colour, camera, shapes), the positions are put back (set_positions) and the velocities are
    zero. This happens at the first board() call after the settling, i.e. right before frame 0 is drawn. Without the key (or equal to friction) nothing changes. The record gets
    "friction_settle". An extra set_scene per episode (seconds on a GPU host; the Hardware run of --c1 shows the time per episode).
  - --tune_amounts with the two sides of the grid at most 1 apart (design 18; v3 allowed 2);
  - the amount 2.5 (design 20): a250_test (50 episodes) joins the splits, the smoke, the settle sweep and the area tuning (no a250_dec); the amounts are ordered by size (a250 between a220 and
    a300, so the seeds of a300 differ from v1-v3's);
  - --smoke: V-settle with the board far away (design 18; v3 used the plate-path change of v1's smoke, which is listed as "path_change_max" instead), and per amount the share of the first
    --n_overlap (50) test episodes whose plate starts overlapping >= 10 and >= 1 particles (design 20; the same seeds as the test split); the records have "start_pose";
  - --write_scene: chosen_scene.json (radius, layers, friction_settle, friction_push, C1_median, path "19.1" or "19.2") for the sealed reader (Analyst);
  - everything else is gen_acwm_v3.py's (settle sweep, c1, smoke, amount factors) and v2's / v1's.
Use (design 19): the settled pile of the 1.0-friction pair (cfg_r0.075_L5.json, nx1 19) with friction_settle 1.0 and friction 0.25 or 0.5: --c1 for each, then --tune_amounts, --smoke.
usage: python gen_acwm_v4.py <out> --c1 | --tune_amounts | --sweep_settle | --smoke --config cfg.json | other options of v3 / v2 / v1
"""
import json
import math
import sys
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen_acwm_v3 as V3  # noqa: E402

V = V3.V
B = V3.B
B.DEFAULT_CFG.update({"friction_settle": None})
MAX_SIDE_DIFF = 1
if "a250" not in dict(B.AMOUNTS):                       # design 20: the amount 2.5 (test only), ordered by size
    _am = list(B.AMOUNTS)
    _am.insert([n for n, _ in _am].index("a300"), ("a250", 2.5))
    B.AMOUNTS = tuple(_am)
    B.AMOUNT = dict(B.AMOUNTS)
    B.S_COUNTS["a250_test"] = 50
OVERLAP_MIN = 10


class Sim(V3.Sim):
    def reset(self, amount, seed, jitter_frac=B.JITTER_FRAC):
        fs, f = self.cfg.get("friction_settle"), self.cfg.get("friction", 1.0)
        self._switch = None
        if fs is not None and float(fs) != float(f):
            self._switch = (amount, seed)
            self.cfg = dict(self.cfg, friction=float(fs))           # the scene of the settling phase
            try:
                return super().reset(amount, seed, jitter_frac)
            finally:
                self.cfg = dict(self.cfg, friction=float(f))
        return super().reset(amount, seed, jitter_frac)

    def board(self, pose, prev=None):
        if self._switch is not None:
            amount, seed = self._switch
            self._switch = None
            keep = np.asarray(self.pf.get_positions(), np.float32).copy()
            super().reset(amount, seed, 0.0)                         # the scene again, now with "friction" (the cfg's); the lattice and jitter are replaced below
            if len(self.pf.get_positions()) != len(keep):
                raise RuntimeError("the particle count changed between the two scenes")
            self.pf.set_positions(keep)
            self.pf.set_velocities(np.zeros(len(keep) // 4 * 3, np.float32))
        return super().board(pose, prev)


_prev_run_episode = B.run_episode


def run_episode(sim, amount, seed, **kw):
    frames, rec, ok, ms = _prev_run_episode(sim, amount, seed, **kw)
    rec["start_pose"] = rec["poses"][0]
    fs = sim.cfg.get("friction_settle")
    rec["friction_settle"] = float(fs) if fs is not None else float(sim.cfg.get("friction", 1.0))
    return frames, rec, ok, ms


B.Sim, V3.Sim, V.Sim, B.run_episode = Sim, Sim, Sim, run_episode


def tune_amounts(a):
    """v3's tune_amounts with the sides at most MAX_SIDE_DIFF apart (the candidate filter is a literal 2 there, so this is a copy with the constant)"""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = B.load_cfg(a.config)
    sim = Sim(cfg)
    tm = B.table_mask()
    nx_by, table, a1 = {}, {}, None
    for name, amt in sorted(B.AMOUNTS, key=lambda t: t[0] != "a100"):
        target = V3.AREA_ACWM_1 if name == "a100" else V3.factor(name) * a1
        start = V3.pair_of(cfg, amt)
        seen, cur = {}, start
        for _ in range(12):
            if cur not in seen:
                seen[cur] = V3.measure_area(sim, cfg, name, amt, cur, a.per, tm)
            area = seen[cur]
            if abs(area / target - 1) <= V3.AREA_TOL_TUNE:
                break
            nxt = None
            if cur[0] == cur[1]:
                n = int(round(cur[0] * math.sqrt(target / area)))
                nxt = (n, n) if (n, n) not in seen else None
            if nxt is None:
                cand = [(cur[0] + dx, cur[1] + dz) for dx, dz in ((1, 0), (0, 1), (-1, 0), (0, -1)) if abs(cur[0] + dx - cur[1] - dz) <= MAX_SIDE_DIFF and cur[0] + dx > 2 and cur[1] + dz > 2]
                cand = [c for c in cand if c not in seen]
                if not cand:
                    break
                nxt = min(cand, key=lambda c: abs(area * c[0] * c[1] / (cur[0] * cur[1]) / target - 1))
            cur = nxt
        best = min(seen, key=lambda k: abs(seen[k] / target - 1))
        if name == "a100":
            a1 = seen[best]
        nx_by[name] = [int(best[0]), int(best[1])]
        table[name] = {"nx": int(best[0]), "nz": int(best[1]), "n_particles": int(best[0]) * int(best[1]) * cfg["layers"], "area": seen[best], "target_area": target,
                       "area_over_target": seen[best] / target, "factor": V3.factor(name), "tried": {f"{k[0]}x{k[1]}": v for k, v in seen.items()}}
        print(name, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in table[name].items() if k != "tried"}), flush=True)
    base = table["a100"]["n_particles"]
    for n in table:
        table[n]["particles_over_a100"] = table[n]["n_particles"] / base
        table[n]["area_over_a100_over_factor"] = table[n]["area"] / a1 / table[n]["factor"]
    ok = all(abs(v["area_over_target"] - 1) <= V3.AREA_TOL_CHECK for v in table.values()) and abs(table["a100"]["area_over_target"] - 1) <= V3.AREA_TOL_TUNE
    res = {"rule": "nx x nz per amount (the sides at most 1 apart): the settled frame-0 area is the factor times the 1.0x pile's measured area within 3 % (checked at 5 %); 1.0x: 3.3453 within 3 %; 2.2 group: 7.15 / 3.35 times",
           "area_acwm_1": V3.AREA_ACWM_1, "table": table, "passed": bool(ok), "cfg": cfg, "code_sha256": B.sha256(__file__)}
    B.write_json(str(out / "tune_amounts.json"), res)
    new = {k: v for k, v in dict(cfg, nx_by_amount=nx_by, nx1=nx_by["a100"][0]).items() if k in B.DEFAULT_CFG}
    B.write_json(str(out / "cfg_amt.json"), new)
    return 0 if ok else 3


V3.tune_amounts = tune_amounts


def smoke_cmd(a):
    """v3's smoke (v1's, then V-amount with the amount factors), then V-settle with the board far away (design 18) and the start-overlap shares of the test episodes (design 20)"""
    import types
    rc = V3.smoke_cmd(a)
    f = Path(a.out) / "checks.json"
    res = json.load(open(f))
    cfg = B.load_cfg(a.config)
    sim = Sim(cfg)
    tm = B.table_mask()
    far, over = {}, {}
    for name, amt in B.AMOUNTS:
        ch = [V3.change03(B.run_episode(sim, amt, B.seed_of(f"{name}_train", i), poses=V3._FAR, tmask=tm)[1]) for i in range(a.n_far)]
        ov = []
        for i in range(a.n_overlap):
            seed = B.seed_of(f"{name}_test", i)
            ov.append(B.run_episode(sim, amt, seed, poses=B.board_path(np.random.default_rng([seed, 31]))[:2], tmask=tm)[1]["start_overlap"])
        far[name] = float(max(ch))
        over[name] = {"episodes": len(ov), "ge10_share": float(np.mean(np.array(ov) >= OVERLAP_MIN)), "ge1_share": float(np.mean(np.array(ov) >= 1)), "max": int(max(ov))}
    res["path_change_max"] = {n: res["amounts"][n]["settle_change_f0_f3_max"] for n, _ in B.AMOUNTS}
    res["V-settle"] = {"rule": "frame 0-3 change of the sand pixels with the board far away, every amount <= 2 % (design 18)", "far_change_max": far, "max_change": max(far.values()),
                       "passed": bool(max(far.values()) <= V3.CHANGE_MAX), "plate_path_change_is_in": "path_change_max (description)"}
    res["start_overlap"] = over
    res["code_sha256_v4"] = B.sha256(__file__)
    B.write_json(str(f), res)
    print(json.dumps({"V-settle": res["V-settle"]["passed"], "start_overlap_ge10_share": {n: round(v["ge10_share"], 2) for n, v in over.items()}}), flush=True)
    return rc


def write_scene(a):
    """chosen_scene.json for the sealed reader: the geometry, the frictions and the C1 median of the chosen scene (design 19: path 19.1 = two frictions, 19.2 = friction 1.0 throughout)"""
    cfg = B.load_cfg(a.config)
    c1 = json.load(open(a.c1))
    out = Path(a.out) / "chosen_scene.json"
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    push = float(cfg.get("friction", 1.0))
    fs = cfg.get("friction_settle")
    extra = {}
    if a.smoke_checks:                                      # the smoke of the chosen scene: the overlap shares of the amounts that may be the far verdict amount (design 20)
        sm = json.load(open(a.smoke_checks))
        names = ("a200", "a220", "a250", "a300")
        extra = {"smoke_overlap_ge10_share": {n: sm["start_overlap"][n]["ge10_share"] for n in names}, "smoke_overlap_ge1_share": {n: sm["start_overlap"][n]["ge1_share"] for n in names},
                 "smoke_overlap_ge10_share_all_amounts": {n: v["ge10_share"] for n, v in sm["start_overlap"].items()}, "smoke_checks_sha256": B.sha256(a.smoke_checks)}
    B.write_json(str(out), {**extra, "radius": cfg["radius"], "layers": cfg["layers"], "friction_settle": float(fs) if fs is not None else push, "friction_push": push, "C1_median": c1["C1_median"],
                            "path": a.path, "settle": cfg.get("settle"), "nx_by_amount": cfg.get("nx_by_amount"), "config_sha256": B.sha256(a.config), "c1_sha256": B.sha256(a.c1),
                            "code_sha256": B.sha256(__file__)})
    print(f"wrote {out}", flush=True)
    return 0


def main(argv=None):
    import argparse
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(allow_abbrev=False, add_help=False)
    ap.add_argument("out")
    ap.add_argument("--config", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--per", type=int, default=None)
    ap.add_argument("--n_far", type=int, default=4)
    ap.add_argument("--n_overlap", type=int, default=50)
    ap.add_argument("--write_scene", action="store_true")
    ap.add_argument("--c1_file", default=None)
    ap.add_argument("--smoke_checks", default=None)
    ap.add_argument("--path", default="19.1", choices=("19.1", "19.2"))
    a, rest = ap.parse_known_args(argv)
    if a.write_scene:
        return write_scene(types.SimpleNamespace(out=a.out, config=a.config, c1=a.c1_file, path=a.path, smoke_checks=a.smoke_checks))
    if a.smoke:
        return smoke_cmd(types.SimpleNamespace(out=a.out, config=a.config, per=(a.per or 20), n_far=a.n_far, n_overlap=a.n_overlap))
    return V3.main(argv)


if __name__ == "__main__":
    sys.exit(main())
