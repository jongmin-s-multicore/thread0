"""Test of gen_acwm_v3.py and run_gen_acwm_v3.sh (design 20261209_sand_acwm_match 16; Coder0 2026-12-09). CPU, dino_wm env, no GPU, no pyflex: a fake pyflex whose sand block grows with the
particles per side and spreads while the scene is stepped. Outputs in a temporary folder. No result value is printed (flags only).
  1 SHA256SUMS_gen_acwm_v3, v2, v1 and gen_sand.py v2 unchanged; bash -n
  2 nx_of: the default formula; nx_by_amount (a220 = 2.2); the settle of the config reaches the episode (record settle_steps); the default settle without the key
  3 --sweep_settle: the chosen settle is the shortest with every change <= 2 % (the one before fails); settle.json and cfg_settle.json (with "settle"); rc 3 and no cfg when no settle works
  4 --tune_amounts: nx per amount; every settled area within 5 % of the factor times 3.3453 (a220: 7.15 / 3.35); cfg_amt.json (nx_by_amount, nx1 = a100's); the table with the counts and the ratios
  5 --c1 on 2 ACWM episodes: c1.json with C1, C2, C3 and the range flag
  6 --smoke: the V-amount of v3 uses the target factors (a220 2.134); checks.json has settle, nx_by_amount and the particle ratios
  7 run_gen_acwm_v3.sh: the modes settle, tuneamt, c1 (settings needed) and the others as v2's (fake python)
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/sand_sim/acwm_match/tests/test_gen_acwm_v3.py
"""
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
AM = HERE.parent
SS = AM.parent
sys.path.insert(0, str(AM))
TD = Path(tempfile.mkdtemp(prefix="gen_acwm3_", dir=os.environ.get("TMPDIR") or None))
FAILS, N = [], [0]


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-500:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


# ---------------------------------------------------------------- the fake pyflex
class FakePyflex(types.ModuleType):
    def __init__(self):
        super().__init__("pyflex")
        self.log, self.pos, self.states, self.boxes, self.steps = [], None, None, [], 0
        self.screen = {}
        self.table_value = 230
        self.params = None
        self.k = 0
        self.tau = 100.0
        self.nx = 10
        self.scale = 4.0

    def set_screenWidth(self, w): self.screen["w"] = w
    def set_screenHeight(self, h): self.screen["h"] = h
    def set_light_dir(self, v): pass
    def set_light_fov(self, v): pass
    def init(self, headless): pass
    def set_camPos(self, v): self.log.append(("camPos", np.array(v).tolist()))
    def set_camAngle(self, v): self.log.append(("camAngle", np.array(v).tolist()))
    def set_color(self, v): self.log.append(("color", np.array(v).tolist()))

    def set_scene(self, i, params):
        self.boxes = []
        self.k = 0
        self.nx = int(params[7])
        self.nz = int(params[9])
        self.params = np.array(params)
        nx, ny, nz = int(params[7]), int(params[8]), int(params[9])
        self.log.append(("scene", i, len(params), (nx, ny, nz)))
        r = params[6]
        g = np.stack(np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"), -1).reshape(-1, 3) * r * 1.0001
        self.pos = np.concatenate([g + np.array(params[1:4]), np.ones((len(g), 1))], 1).astype(np.float32)

    def add_box(self, half, centre, quat, hide, colour):
        self.boxes.append((np.array(half), np.array(centre), np.array(colour)))

    def get_positions(self): return self.pos.ravel().copy()
    def set_positions(self, p): self.pos = np.array(p, np.float32).reshape(-1, 4)
    def set_shape_states(self, st): self.states = np.array(st); self.log.append(("states", self.states.shape))
    def get_n_particles(self): return len(self.pos)

    def step(self):
        self.steps += 1
        self.k += 1
        self.pos[1:, 1] = np.maximum(self.pos[1:, 1] - 0.01, 0.5)          # falls to the table
        if self.steps >= 50:
            self.pos[0, 1] = -1.0                                           # one particle has fallen through / off after 50 steps

    def render(self, render_depth=False):
        img = np.full((428, 512, 5), 230, np.uint8)
        img[:, :, :3][(np.arange(428)[:, None] > 250) & (np.arange(512)[None, :] > 100)] = getattr(self, 'table_value', 230)
        gr = 1.0 + 2.0 * (1.0 - math.exp(-self.k / self.tau))                                         # the pile spreads while it settles
        sx, sz = min(int(round(self.nx * self.scale * gr)), 400), min(int(round(self.nz * self.scale * gr)), 280)
        img[150 - sz // 2:150 + sz // 2, 256 - sx // 2:256 + sx // 2, :3] = (77, 219, 253)
        return img.ravel()


FAKE = FakePyflex()
sys.modules["pyflex"] = FAKE
os.environ.pop("AM_COLORS", None)
import gen_acwm as B  # noqa: E402
import gen_acwm_v3 as V3  # noqa: E402

CFG = {"radius": 0.075, "layers": 5, "nx1": 14, "friction": 0.25}


def cfgfile(name, **kw):
    p = TD / name
    p.write_text(json.dumps(dict(CFG, **kw)))
    return str(p)


def t1():
    for d, s in ((AM, "SHA256SUMS_gen_acwm_v3"), (AM, "SHA256SUMS_gen_acwm_v2"), (AM, "SHA256SUMS_gen_acwm"), (SS, "SHA256SUMS_gen_sand_v2")):
        p = subprocess.run(["sha256sum", "-c", s], cwd=d, capture_output=True, text=True)
        check(f"1 {s}", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(AM / "SHA256SUMS_gen_acwm_v3") if l.strip()}
    check("1 files; bash -n", names == {"gen_acwm_v3.py", "run_gen_acwm_v3.sh", "tests/test_gen_acwm_v3.py", "README_gen_acwm_v3.md"}
          and subprocess.run(["bash", "-n", str(AM / "run_gen_acwm_v3.sh")]).returncode == 0, names)


def t2():
    c = B.load_cfg(None)
    check("2 default config: settle and nx_by_amount are None", c["settle"] is None and c["nx_by_amount"] is None)
    check("2 default nx is nx1 sqrt(a)", V3.nx_of(dict(CFG), 2.0) == round(14 * 2 ** 0.5))
    t = {n: 10 + i for i, (n, _) in enumerate(B.AMOUNTS)}
    check("2 nx_by_amount by amount (a220 for 2.2); an entry [nx, nz] gives both", V3.nx_of(dict(CFG, nx_by_amount=t), 2.2) == t["a220"] and V3.nx_of(dict(CFG, nx_by_amount=t), 0.5) == t["a050"]
          and V3.pair_of(dict(CFG, nx_by_amount=dict(t, a100=[13, 15])), 1.0) == (13, 15) and V3.pair_of(dict(CFG), 1.0) == (14, 14))
    sim_nz = B.Sim(dict(CFG, nx_by_amount=dict(t, a100=[13, 15])))
    sim_nz.reset(1.0, 1)
    p = FAKE.params
    check("2 nz reaches set_scene (parameter 9) with the lower corner in z recentred (parameter 3); the record has nx and nz", int(p[7]) == 13 and int(p[9]) == 15 and abs(p[3] + 14 * 0.075 / 2) < 1e-6
          and B.run_episode(sim_nz, 1.0, 5, settle=2)[1]["nz"] == 15)
    sim = B.Sim(dict(CFG, settle=300))
    _, rec, ok, _ = B.run_episode(sim, 1.0, 5)
    sim.cfg = dict(CFG)
    _, rec0, ok0, _ = B.run_episode(sim, 1.0, 5)
    check("2 the config's settle reaches the episode; the default is 120", rec["settle_steps"] == 300 and rec0["settle_steps"] == B.SETTLE == 120 and ok and ok0)
    sim.cfg = dict(CFG, nx_by_amount=t)
    _, rec1, _, _ = B.run_episode(sim, 2.2, 5)
    check("2 the episode's nx is the table's", rec1["nx"] == t["a220"])


def t3():
    FAKE.tau = 100.0
    o = TD / "sw"
    rc = V3.sweep_settle(types.SimpleNamespace(out=str(o), config=cfgfile("c3.json"), per=2))
    j = json.load(open(o / "settle.json"))
    chosen = j["chosen"]
    rows = j["settles"]
    worst = lambda s: max(v["far_change_max"] for v in rows[str(s)].values())  # noqa: E731
    prev = [s for s in V3.SETTLES if s < chosen]
    check("3 the chosen settle is the shortest with every change <= 2 %; the one before fails", rc == 0 and worst(chosen) <= 0.02 and (not prev or worst(prev[-1]) > 0.02) and chosen > 120, (chosen, worst(chosen)))
    c = json.load(open(o / "cfg_settle.json"))
    check("3 cfg_settle.json has settle and the config's keys", c["settle"] == chosen and c["radius"] == 0.075 and c["layers"] == 5 and c["friction"] == 0.25 and set(rows[str(chosen)]) == {n for n, _ in B.AMOUNTS})
    keep, V3.CHANGE_MAX = V3.CHANGE_MAX, -1.0                   # nothing can satisfy it
    o2 = TD / "sw2"
    rc2 = V3.sweep_settle(types.SimpleNamespace(out=str(o2), config=cfgfile("c3.json"), per=1))
    V3.CHANGE_MAX = keep
    check("3 no settle works: rc 3, chosen null, no cfg_settle.json", rc2 == 3 and json.load(open(o2 / "settle.json"))["chosen"] is None and not (o2 / "cfg_settle.json").exists())
    FAKE.tau = 100.0


def t4():
    FAKE.scale = 1.75                                            # the settled 1.0x pile (nx 14) has the area of ACWM's 1.0x
    o = TD / "ta"
    rc = V3.tune_amounts(types.SimpleNamespace(out=str(o), config=cfgfile("c4.json", settle=240), per=2))
    j = json.load(open(o / "tune_amounts.json"))
    c = json.load(open(o / "cfg_amt.json"))
    t = j["table"]
    check("4 every amount's area is within 5 % of its target; passed", rc == 0 and j["passed"] is True and all(abs(v["area_over_target"] - 1) <= 0.05 for v in t.values()), {n: round(v["area_over_target"], 3) for n, v in t.items()})
    a1 = t["a100"]["area"]
    check("4 targets: a100 = 3.3453 (within 3 %); the others the factor times a100's measured area; a220 = 7.15 / 3.35 times; the relative areas are within 5 %", abs(t["a100"]["target_area"] - 3.3453) < 1e-9
          and abs(t["a100"]["area_over_target"] - 1) <= 0.03 and abs(t["a220"]["target_area"] - 7.15 / 3.35 * a1) < 1e-9 and abs(t["a300"]["target_area"] - 3.0 * a1) < 1e-9
          and all(abs(v["area_over_a100_over_factor"] - 1) <= 0.05 for v in t.values()))
    check("4 cfg_amt.json: nx_by_amount [nx, nz] of the eight amounts, nx1 = a100's nx, settle kept; counts = nx nz L; ratios to a100", set(c["nx_by_amount"]) == {n for n, _ in B.AMOUNTS}
          and c["nx1"] == c["nx_by_amount"]["a100"][0] and c["settle"] == 240 and all(v["n_particles"] == v["nx"] * v["nz"] * 5 for v in t.values()) and abs(t["a100"]["particles_over_a100"] - 1) < 1e-12
          and t["a300"]["n_particles"] > t["a100"]["n_particles"] > t["a050"]["n_particles"] and all(abs(v["nx"] - v["nz"]) <= 2 for v in t.values()))
    FAKE.tau = 100.0


def t5():
    o = TD / "c1"
    rc = V3.c1_cmd(types.SimpleNamespace(out=str(o), config=cfgfile("c5.json")), n_episodes=2)
    j = json.load(open(o / "c1.json"))
    check("5 c1.json: C1 median and range flag, C2, C3, 2 episodes", {"C1_median", "C1_q05_q95", "C1_in_range_1.07_1.52", "C2_mean", "C3_share_gt5pct", "ok"} <= set(j) and len(j["episodes"]) == 2 and j["ok"] == 2
          and rc in (0, 3) and (rc == 0) == j["C1_in_range_1.07_1.52"])


def t6():
    FAKE.scale = 1.75
    o = TD / "sm"
    cfg = json.load(open(TD / "ta" / "cfg_amt.json"))
    p = TD / "cfg_amt2.json"
    p.write_text(json.dumps(cfg))
    V3.smoke_cmd(types.SimpleNamespace(out=str(o), config=str(p), per=2))
    j = json.load(open(o / "checks.json"))
    f = j["V-amount"]["target_factors"]
    check("6 smoke: target factors (a220 2.134), settle, nx_by_amount and the particle ratios in checks.json", abs(f["a220"] - 7.15 / 3.35) < 1e-3 and f["a300"] == 3.0 and j["settle"] == 240
          and j["nx_by_amount"] == cfg["nx_by_amount"] and abs(j["particles_over_a100"]["a100"] - 1) < 1e-9 and "V-settle" in j and "V-count" in j and (o / "a100_f0.png").exists())
    check("6 V-amount passes with the tuned counts (the fake's area follows nx^2)", j["V-amount"]["passed"] is True, j["V-amount"])


def t7():
    out = TD / "run"
    py = TD / "fakepy"
    py.write_text("#!/usr/bin/env python3\nimport os, sys\nopen(os.environ['FAKE_LOG'], 'a').write(' '.join(sys.argv[1:]) + '\\n')\n")
    py.chmod(0o755)
    (TD / "pf" / "bindings" / "build").mkdir(parents=True)
    (TD / "pf" / "bindings" / "build" / "pyflex.cpython-39.so").write_text("x")
    log = TD / "fake.log"
    log.write_text("")
    env = dict(os.environ, SA_ROOT=str(TD), SA_OUT=str(out), SA_PY=str(py), SA_PYFLEX=str(TD / "pf"), FAKE_LOG=str(log), CUDA_VISIBLE_DEVICES="0")

    def run(mode, **kw):
        return subprocess.run(["bash", str(AM / "run_gen_acwm_v3.sh"), mode], capture_output=True, text=True, env=dict(env, **kw))
    r = [run(m) for m in ("settle", "tuneamt", "c1")]
    check("7 settle, tuneamt, c1 need SA_CONFIG (rc 2)", all(p.returncode == 2 for p in r) and log.read_text() == "")
    run("settle", SA_CONFIG="/x/c.json", SA_PER="3")
    run("tuneamt", SA_CONFIG="/x/c.json")
    run("c1", SA_CONFIG="/x/c.json")
    run("smoke", SA_CONFIG="/x/c.json")
    L = log.read_text().strip().split("\n")
    check("7 the modes call gen_acwm_v3.py's options with the config", f"{out}/settle --sweep_settle --config /x/c.json --per 3" in L[0] and f"{out}/tuneamt --tune_amounts --config /x/c.json --per 4" in L[1]
          and f"{out}/c1 --c1 --config /x/c.json" in L[2] and "--smoke" in L[3] and "--config /x/c.json" in L[3], L)
    check("7 v2's modes remain: calibrate2 needs SA_BASE_CONFIG; gen needs SA_CONFIG", run("calibrate2").returncode == 2 and run("gen", SA_DATA=str(TD / "data")).returncode == 1)


try:
    for t in (t1, t2, t3, t4, t5, t6, t7):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            import traceback
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e} {traceback.format_exc()[-400:]}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
