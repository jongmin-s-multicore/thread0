#!/usr/bin/env python3
"""gen_acwm_v3.py: gen_acwm_v2.py (SHA256SUMS_gen_acwm_v2 bd0e078b, passed, imported unchanged) plus design 20261209_sand_acwm_match 16 (Designer 2026-12-09; Coder0): the smoke of
cfg_r0.075_L5_f0.25 failed V-settle and V-amount (the area of the settled pile is not proportional to the particle count at friction 0.25). Added:
  - config keys "settle" (solver steps of settling before frame 0, the same for every amount; default gen_acwm's 120) and "nx_by_amount" ({"a050": nx or [nx, nz], ..}: the particles
    per side of each amount, in x and in z when two numbers (an integer side moves the area by about 15 % per step at nx 14, so the tuning may use nx x nz, about 7 % per step); default
    nx1 sqrt(amount) as before);
  - --sweep_settle: for the settle lengths (120 .. 900) and every amount, --per episodes with the board far away and with the first 4 frames of the action law: the change of the sand pixels
    from frame 0 to frame 3 and the area of the settled pile -> settle.json, cfg_settle.json (the shortest length at which every episode of every amount changes <= 2 % with the board far away;
    the 3.0x pile is the largest; the change with the board's own start is listed too);
  - --tune_amounts: nx per amount so that the settled frame-0 area is the amount times the 1.0x area (2.2: 7.15 / 3.35 = 2.134 times), the 1.0x pile first to the ACWM ind_train median 3.3453
    (design 3) within 3 %, the others to the factor times the 1.0x pile's measured area (V-amount is relative to it), within 3 % (checked at 5 %) -> cfg_amt.json with nx_by_amount and a table of the counts;
  - --c1: C1, C2, C3 of design 2.2 again for a config on the same 20 ACWM episodes (design 16: 1.0x changed) -> c1.json with the range check 1.07-1.52;
  - --smoke: gen_acwm's smoke, then V-amount recomputed with the 2.2 group's target factor 2.134 (design 16) and the config's settle / nx_by_amount recorded in checks.json.
Everything else is gen_acwm.py's and gen_acwm_v2.py's (scene, action law, D records, colours, friction, V-cam, calibration, bench, generation, merge).
usage: python gen_acwm_v3.py <out> --sweep_settle|--tune_amounts|--c1|--smoke --config cfg.json [--per N] | gen_acwm_v2.py's / gen_acwm.py's options
"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen_acwm_v2 as V  # noqa: E402

B = V.B
B.DEFAULT_CFG.update({"settle": None, "nx_by_amount": None})
AREA_ACWM_1 = 3.3453                      # ACWM ind_train median frame-0 area at the table plane (survey 3.3, design 3)
EFF = {"a220": 7.15 / 3.35}               # design 16: the 2.2 group's target area 7.15 (2.134 times 3.35)
SETTLES = (120, 180, 240, 300, 420, 600, 900)
CHANGE_MAX, AREA_TOL_TUNE, AREA_TOL_CHECK = 0.02, 0.03, 0.05
_FAR = np.tile(np.array([[30.0, 30.0, 0.0]]), (4, 1))


def pair_of(cfg, amount):
    """(nx, nz) of the amount: the table's entry (an int or [nx, nz]) or the v1 formula for both"""
    t = cfg.get("nx_by_amount")
    if not t:
        n = _nx_of(cfg, amount)
        return n, n
    v = t[name_of(amount)]
    return (int(v), int(v)) if not isinstance(v, (list, tuple)) else (int(v[0]), int(v[1]))


def name_of(amount):
    for n, a in B.AMOUNTS:
        if abs(a - amount) < 1e-9:
            return n
    raise KeyError(f"no amount {amount}")


_nx_of = B.nx_of


def nx_of(cfg, amount):
    return pair_of(cfg, amount)[0]


_prev_run_episode = B.run_episode


def run_episode(sim, amount, seed, **kw):
    kw.setdefault("settle", sim.cfg.get("settle") or B.SETTLE)
    frames, rec, ok, ms = _prev_run_episode(sim, amount, seed, **kw)
    rec["nx"], rec["nz"] = pair_of(sim.cfg, amount)
    return frames, rec, ok, ms


class _PF3(V._PF):
    """v2's pyflex proxy; the scene's z particles per side and the lower corner in z follow the config's nz (set_scene's parameter 9, 3)"""

    def set_scene(self, i, params):
        p = np.array(params, np.float32)
        nz = getattr(self._sim, "_nz", None)
        if nz:
            p[9] = nz
            p[3] = -(nz - 1) * p[6] / 2
        return super().set_scene(i, p)


class Sim(V.Sim):
    def __init__(self, cfg=None, red_table=False):
        super().__init__(cfg, red_table)
        self.pf = _PF3(self.pf._pf, self)

    def reset(self, amount, seed, jitter_frac=B.JITTER_FRAC):
        self._nz = pair_of(self.cfg, amount)[1]
        return super().reset(amount, seed, jitter_frac)


B.nx_of, B.run_episode, B.Sim = nx_of, run_episode, Sim


def factor(name):
    return EFF.get(name, dict(B.AMOUNTS)[name])


def change03(rec):
    return abs(rec["sand_px"][3] - rec["sand_px"][0]) / max(rec["sand_px"][0], 1)


# ------------------------------------------------------------------ settle sweep
def sweep_settle(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = B.load_cfg(a.config)
    sim = Sim(cfg)
    tm = B.table_mask()
    rows = {}
    for s in SETTLES:
        rows[str(s)] = {}
        for name, amt in B.AMOUNTS:
            far, path, area = [], [], []
            for i in range(a.per):
                seed = B.seed_of(f"{name}_train", i)
                _, r1, ok1, _ = B.run_episode(sim, amt, seed, poses=_FAR, tmask=tm, settle=s)
                _, r2, ok2, _ = B.run_episode(sim, amt, seed, poses=B.board_path(np.random.default_rng([seed, 31]))[:4], tmask=tm, settle=s)
                far.append(change03(r1))
                path.append(change03(r2))
                area.append(r1["area_f0"])
            rows[str(s)][name] = {"far_change_max": float(max(far)), "path_change_max": float(max(path)), "area_median": float(np.median(area)), "episodes": a.per}
        worst = max(v["far_change_max"] for v in rows[str(s)].values())
        print(s, json.dumps({n: round(v["far_change_max"], 4) for n, v in rows[str(s)].items()}), "worst", round(worst, 4), flush=True)
    ok = [s for s in SETTLES if max(v["far_change_max"] for v in rows[str(s)].values()) <= CHANGE_MAX]
    chosen = ok[0] if ok else None
    res = {"rule": "the shortest settle (solver steps) at which every episode of every amount changes <= 2 % from frame 0 to frame 3 with the board far away (design 16)", "settles": rows,
           "chosen": chosen, "path_change_max_at_chosen": (max(v["path_change_max"] for v in rows[str(chosen)].values()) if chosen else None), "cfg": cfg, "code_sha256": B.sha256(__file__)}
    B.write_json(str(out / "settle.json"), res)
    if chosen:
        B.write_json(str(out / "cfg_settle.json"), {k: v for k, v in dict(cfg, settle=chosen).items() if k in B.DEFAULT_CFG})
    return 0 if chosen else 3


# ------------------------------------------------------------------ nx per amount
def measure_area(sim, cfg, name, amt, pair, per, tm):
    sim.cfg = dict(cfg, nx_by_amount=dict(cfg.get("nx_by_amount") or {}, **{name: [int(pair[0]), int(pair[1])]}))
    return float(np.median([B.run_episode(sim, amt, B.seed_of(f"{name}_train", i), poses=_FAR, tmask=tm)[1]["area_f0"] for i in range(per)]))


def tune_amounts(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = B.load_cfg(a.config)
    sim = Sim(cfg)
    tm = B.table_mask()
    nx_by, table = {}, {}
    a1 = None                                                      # the measured area of the tuned 1.0x pile: the others' targets are the factor times it (V-amount is relative to it)
    for name, amt in sorted(B.AMOUNTS, key=lambda t: t[0] != "a100"):
        target = AREA_ACWM_1 if name == "a100" else factor(name) * a1
        start = pair_of(cfg, amt)
        seen = {}
        cur = start
        for _ in range(10):
            if cur not in seen:
                seen[cur] = measure_area(sim, cfg, name, amt, cur, a.per, tm)
            area = seen[cur]
            if abs(area / target - 1) <= AREA_TOL_TUNE:
                break
            if cur[0] == cur[1]:                                   # square: the size that would give the target, then the neighbours below
                n = int(round(cur[0] * math.sqrt(target / area)))
                nxt = (n, n) if (n, n) not in seen else None
            else:
                nxt = None
            if nxt is None:                                        # the neighbours (nx +- 1, nz +- 1), at most 2 apart, the best untried by the guess area ~ nx nz
                cand = [(cur[0] + dx, cur[1] + dz) for dx, dz in ((1, 0), (0, 1), (-1, 0), (0, -1)) if abs(cur[0] + dx - cur[1] - dz) <= 2 and cur[0] + dx > 2 and cur[1] + dz > 2]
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
                       "area_over_target": seen[best] / target, "factor": factor(name), "tried": {f"{k[0]}x{k[1]}": v for k, v in seen.items()}}
        print(name, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in table[name].items() if k != "tried"}), flush=True)
    base = table["a100"]["n_particles"]
    for n in table:
        table[n]["particles_over_a100"] = table[n]["n_particles"] / base
        table[n]["area_over_a100_over_factor"] = table[n]["area"] / a1 / table[n]["factor"]
    ok = all(abs(v["area_over_target"] - 1) <= AREA_TOL_CHECK for v in table.values()) and abs(table["a100"]["area_over_target"] - 1) <= AREA_TOL_TUNE
    res = {"rule": "nx x nz per amount: the settled frame-0 area is the factor times 3.3453 within 3 % (checked at 5 %); 2.2 group: 7.15 / 3.35 times", "area_acwm_1": AREA_ACWM_1, "table": table,
           "passed": bool(ok), "cfg": cfg, "code_sha256": B.sha256(__file__)}
    B.write_json(str(out / "tune_amounts.json"), res)
    new = {k: v for k, v in dict(cfg, nx_by_amount=nx_by, nx1=nx_by["a100"][0]).items() if k in B.DEFAULT_CFG}
    B.write_json(str(out / "cfg_amt.json"), new)
    return 0 if ok else 3


# ------------------------------------------------------------------ C1 again, smoke
def c1_cmd(a, n_episodes=20):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = B.load_cfg(a.config)
    R, idx, m, orig = V.load_orig(n_episodes)
    sim = Sim(dict(cfg))
    ev = V.evaluate(sim, dict(cfg), idx, m, orig, B.table_mask(), out, "c1")
    res = dict(ev, cfg=cfg, episodes=[int(i) for i in idx], code_sha256=B.sha256(__file__))
    B.write_json(str(out / "c1.json"), res)
    print(json.dumps({k: res[k] for k in ("C1_median", "C1_q05_q95", "C1_in_range_1.07_1.52", "C2_mean", "C3_share_gt5pct", "ok")}), flush=True)
    return 0 if res["C1_in_range_1.07_1.52"] else 3


def smoke_cmd(a):
    rc = B.smoke(a)
    f = Path(a.out) / "checks.json"
    res = json.load(open(f))
    a1 = res["amounts"]["a100"]["area_f0_median"]
    ratio = {n: res["amounts"][n]["area_f0_median"] / a1 / factor(n) for n, _ in B.AMOUNTS}
    res["V-amount"] = {"area_ratio_to_a100_over_target_factor": {n: round(v, 3) for n, v in ratio.items()}, "target_factors": {n: round(factor(n), 4) for n, _ in B.AMOUNTS},
                       "passed": bool(all(abs(v - 1) <= AREA_TOL_CHECK for v in ratio.values()))}
    res["settle"] = res["cfg"].get("settle") or B.SETTLE
    res["nx_by_amount"] = res["cfg"].get("nx_by_amount") or {n: res["amounts"][n]["nx"] for n, _ in B.AMOUNTS}
    res["particles_over_a100"] = {n: round(res["amounts"][n]["n_particles"] / res["amounts"]["a100"]["n_particles"], 3) for n, _ in B.AMOUNTS}
    res["code_sha256_v3"] = B.sha256(__file__)
    B.write_json(str(f), res)
    print(json.dumps({k: v for k, v in res.items() if k.startswith("V-")}), flush=True)
    return rc


def main(argv=None):
    import argparse
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(allow_abbrev=False, add_help=False)
    ap.add_argument("out")
    ap.add_argument("--config", default=None)
    ap.add_argument("--per", type=int, default=4)
    ap.add_argument("--sweep_settle", action="store_true")
    ap.add_argument("--tune_amounts", action="store_true")
    ap.add_argument("--c1", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a, rest = ap.parse_known_args(argv)
    if a.sweep_settle:
        return sweep_settle(a)
    if a.tune_amounts:
        return tune_amounts(a)
    if a.c1:
        return c1_cmd(a)
    if a.smoke:
        import types
        return smoke_cmd(types.SimpleNamespace(out=a.out, config=a.config, per=(a.per if "--per" in argv else 20)))
    return V.main(argv)


if __name__ == "__main__":
    sys.exit(main())
