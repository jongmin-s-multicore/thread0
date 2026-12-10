"""Test of gen_acwm_v4.py and run_gen_acwm_v4.sh (design 20261209_sand_acwm_match 18, 19; Coder0 2026-12-09). CPU, dino_wm env, no GPU, no pyflex: the fake pyflex of test_gen_acwm_v3.py with
a record of the scenes made. Outputs in a temporary folder. No result value is printed (flags only).
  1 SHA256SUMS_gen_acwm_v4, v3, v2, v1 and gen_sand.py v2 unchanged; bash -n
  2 without friction_settle (or equal to friction): one scene per episode; the record has friction_settle = friction
  3 friction_settle 1.0, friction 0.25: two scenes per episode, the first with friction 1.0 (set_scene parameters 4 and 5), the second with 0.25 after the settling steps and before frame 0;
    the particle positions after the second scene are those before it (same count), the velocities are zero, the colour and camera are set again; the record has both frictions
  4 the cfg is restored: sim.cfg["friction"] is the push friction after the reset; a second episode behaves the same; a config with a nx x nz pair works
  5 --tune_amounts: the sides are at most 1 apart; the areas are within 5 % of the targets; cfg_amt.json keeps friction_settle
  6 --c1 with friction_settle on 2 ACWM episodes runs and writes c1.json
  7 run_gen_acwm_v4.sh: the modes call gen_acwm_v4.py (settle, tuneamt, c1 need SA_CONFIG; scene needs SA_CONFIG and SA_C1)
  8 the amount 2.5 (design 20): a250 between a220 and a300; a250_test 50, no a250_dec, no a250_train; the records have start_pose and start_overlap; seeds distinct
  9 --smoke: V-settle with the board far away (far_change_max per amount, passed), path_change_max listed, start_overlap shares (>= 10, >= 1) of the first test episodes equal a direct count;
    the amount factors of V-amount include 2.5
 10 --write_scene: chosen_scene.json with the geometry, the frictions, C1_median, path, the overlap shares and the smoke's sha256; never overwritten; friction_settle = friction when no split
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/sand_sim/acwm_match/tests/test_gen_acwm_v4.py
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
TD = Path(tempfile.mkdtemp(prefix="gen_acwm4_", dir=os.environ.get("TMPDIR") or None))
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
        self.scene_steps = getattr(self, "scene_steps", []) + [(self.steps, float(params[4]), float(params[5]))]
        r = params[6]
        g = np.stack(np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"), -1).reshape(-1, 3) * r * 1.0001
        self.pos = np.concatenate([g + np.array(params[1:4]), np.ones((len(g), 1))], 1).astype(np.float32)

    def add_box(self, half, centre, quat, hide, colour):
        self.boxes.append((np.array(half), np.array(centre), np.array(colour)))

    def get_positions(self): return self.pos.ravel().copy()
    def set_positions(self, p): self.pos = np.array(p, np.float32).reshape(-1, 4)
    def set_shape_states(self, st): self.states = np.array(st); self.log.append(("states", self.states.shape))
    def get_n_particles(self): return len(self.pos)
    def set_velocities(self, v): self.vel = np.array(v); self.log.append(("vel", len(v)))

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
import gen_acwm_v4 as V4  # noqa: E402

CFG = {"radius": 0.075, "layers": 5, "nx1": 14, "friction": 0.25}


def cfgfile(name, **kw):
    p = TD / name
    p.write_text(json.dumps(dict(CFG, **kw)))
    return str(p)


def t1():
    for d, s in ((AM, "SHA256SUMS_gen_acwm_v4"), (AM, "SHA256SUMS_gen_acwm_v3"), (AM, "SHA256SUMS_gen_acwm_v2"), (AM, "SHA256SUMS_gen_acwm"), (SS, "SHA256SUMS_gen_sand_v2")):
        p = subprocess.run(["sha256sum", "-c", s], cwd=d, capture_output=True, text=True)
        check(f"1 {s}", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(AM / "SHA256SUMS_gen_acwm_v4") if l.strip()}
    check("1 files; bash -n", names == {"gen_acwm_v4.py", "run_gen_acwm_v4.sh", "tests/test_gen_acwm_v4.py", "README_gen_acwm_v4.md"}
          and subprocess.run(["bash", "-n", str(AM / "run_gen_acwm_v4.sh")]).returncode == 0, names)


def episode(cfg, seed=5, settle=7):
    FAKE.scene_steps = []
    FAKE.log.clear()
    sim = B.Sim(dict(cfg))
    steps0 = FAKE.steps
    _, rec, ok, _ = B.run_episode(sim, 1.0, seed, settle=settle)
    return sim, rec, ok, steps0


def t2():
    _, rec, ok, _ = episode(CFG)
    check("2 one scene per episode without friction_settle; the record's friction_settle is the friction", len(FAKE.scene_steps) == 1 and rec["friction_settle"] == 0.25 and ok)
    _, rec, ok, _ = episode(dict(CFG, friction_settle=0.25))
    check("2 friction_settle equal to friction: one scene", len(FAKE.scene_steps) == 1 and rec["friction_settle"] == 0.25)


def t3():
    FAKE.scene_steps = []
    sim = B.Sim(dict(CFG, friction_settle=1.0))
    s0 = FAKE.steps
    FAKE.log.clear()
    # run reset + 7 settle steps + the first board() by hand, as run_episode does, to look at the positions around the switch
    sim.reset(1.0, 5)
    for _ in range(7):
        sim.step()
    before = np.asarray(FAKE.get_positions(), np.float32).copy()
    sim.board((1.0, 1.0, 0.3))
    after = np.asarray(FAKE.get_positions(), np.float32)
    sc = FAKE.scene_steps
    check("3 two scenes: the first with friction 1.0, the second with 0.25, 7 settling steps between", len(sc) == 2 and sc[0][1:] == (1.0, 1.0) and sc[1][1:] == (0.25, 0.25) and sc[1][0] - sc[0][0] == 7, sc)
    check("3 the positions are those before the second scene (same count); the velocities are set to zero", before.shape == after.shape and np.array_equal(before, after) and any(k[0] == "vel" for k in FAKE.log))
    kinds = [k[0] for k in FAKE.log]
    check("3 the colour and the camera are set again with the second scene", kinds.count("color") == 2 and kinds.count("camPos") == 2 and kinds.count("scene") == 2)
    check("3 sim.cfg friction is the push friction after the reset", sim.cfg["friction"] == 0.25 and sim.cfg["friction_settle"] == 1.0)
    sim2, rec, ok, _ = episode(dict(CFG, friction_settle=1.0))
    check("3 an episode: two scenes, the record has both frictions, a valid episode", len(FAKE.scene_steps) == 2 and rec["friction"] == 0.25 and rec["friction_settle"] == 1.0 and ok and rec["length"] == 64)


def t4():
    cfg = dict(CFG, friction_settle=1.0, nx_by_amount={n: [12, 13] for n, _ in B.AMOUNTS}, settle=5)
    FAKE.scene_steps = []
    sim = B.Sim(cfg)
    _, r1, ok1, _ = B.run_episode(sim, 1.5, 3)
    _, r2, ok2, _ = B.run_episode(sim, 1.5, 4)
    check("4 two episodes in a row with a nx x nz pair: both valid, the records have nx 12, nz 13 and the settle", ok1 and ok2 and (r1["nx"], r1["nz"]) == (12, 13) and r2["settle_steps"] == 5 and len(FAKE.scene_steps) == 4)


def t5():
    FAKE.scale = 1.75
    o = TD / "ta"
    rc = V4.tune_amounts(types.SimpleNamespace(out=str(o), config=cfgfile("c5.json", settle=240, friction_settle=1.0), per=2))
    j = json.load(open(o / "tune_amounts.json"))
    c = json.load(open(o / "cfg_amt.json"))
    t = j["table"]
    check("5 tune_amounts: the sides are at most 1 apart; every area within 5 %; passed", rc == 0 and j["passed"] and all(abs(v["nx"] - v["nz"]) <= 1 for v in t.values())
          and all(abs(v["area_over_a100_over_factor"] - 1) <= 0.05 for v in t.values()), {n: (v["nx"], v["nz"], round(v["area_over_target"], 3)) for n, v in t.items()})
    check("5 cfg_amt.json keeps friction_settle, settle and the pairs", c["friction_settle"] == 1.0 and c["settle"] == 240 and all(isinstance(v, list) and len(v) == 2 for v in c["nx_by_amount"].values()))


def t6():
    o = TD / "c1"
    rc = V4.V3.c1_cmd(types.SimpleNamespace(out=str(o), config=cfgfile("c6.json", friction_settle=1.0)), n_episodes=2)
    j = json.load(open(o / "c1.json"))
    check("6 c1 with friction_settle runs on 2 ACWM episodes", j["ok"] == 2 and "C1_median" in j and j["cfg"]["friction_settle"] == 1.0 and rc in (0, 3))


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
        return subprocess.run(["bash", str(AM / "run_gen_acwm_v4.sh"), mode], capture_output=True, text=True, env=dict(env, **kw))
    check("7 settle, tuneamt, c1 need SA_CONFIG; scene needs SA_CONFIG and SA_C1", all(run(m).returncode == 2 for m in ("settle", "tuneamt", "c1", "scene")) and run("scene", SA_CONFIG="/x/c.json").returncode == 2
          and log.read_text() == "")
    run("scene", SA_CONFIG="/x/c.json", SA_C1="/x/c1.json", SA_PATH="19.2", SA_SMOKE="/x/checks.json")
    check("7 scene calls --write_scene with the files", f"{out} --write_scene --config /x/c.json --c1_file /x/c1.json --path 19.2 --smoke_checks /x/checks.json" in log.read_text())
    log.write_text("")
    run("c1", SA_CONFIG="/x/c.json")
    run("tuneamt", SA_CONFIG="/x/c.json")
    L = log.read_text().strip().split("\n")
    check("7 c1 and tuneamt call gen_acwm_v4.py's options", f"{out}/c1 --c1 --config /x/c.json" in L[0] and f"{out}/tuneamt --tune_amounts --config /x/c.json" in L[1] and "gen_acwm_v4" in (AM / "run_gen_acwm_v4.sh").read_text())


def t8():
    names = [n for n, _ in B.AMOUNTS]
    check("8 the amounts: a250 = 2.5 between a220 and a300", names == ["a050", "a075", "a100", "a125", "a150", "a200", "a220", "a250", "a300"] and dict(B.AMOUNTS)["a250"] == 2.5)
    c = B.counts(False)
    check("8 a250_test 50; no a250_dec, no a250_train; the others unchanged", c["a250_test"] == 50 and "a250_dec" not in c and "a250_train" not in c and c["a300_test"] == 50 and c["a300_dec"] == 150 and len(c) == 3 + 9 + 8)
    seeds = {B.seed_of(k, i) for k, v in c.items() for i in range(v)}
    check("8 seeds are distinct over every episode", len(seeds) == sum(c.values()))
    out = TD / "gen8"
    who = {"gen_worker": "w", "gen_host": "h", "gen_gpu_name": None, "pyflex_so_sha256": None}
    sim = B.Sim(dict(CFG, settle=5))
    B.make_one(sim, str(out), "a250_test", 0, who)
    r = json.load(open(out / "a250_test" / ".meta" / "episode_00000.json"))
    check("8 the episode json of a250_test has start_pose (3) and the integer start_overlap; amount 2.5", len(r["start_pose"]) == 3 and isinstance(r["start_overlap"], int) and r["amount"] == 2.5 and r["start_pose"] == r["poses"][0])


def smoke_cfg(name):
    cfg = dict(CFG, settle=240, nx_by_amount={n: [36, 36] for n, _ in B.AMOUNTS})
    p = TD / name
    p.write_text(json.dumps(cfg))
    return str(p)


def t9():
    FAKE.scale = 1.75
    o = TD / "sm"
    ns = types.SimpleNamespace(out=str(o), config=smoke_cfg("s9.json"), per=2, n_far=2, n_overlap=8)
    V4.smoke_cmd(ns)
    j = json.load(open(o / "checks.json"))
    vs = j["V-settle"]
    check("9 V-settle with the board far: far_change_max for the nine amounts, max, passed; the plate-path change is listed apart", set(vs["far_change_max"]) == {n for n, _ in B.AMOUNTS}
          and vs["passed"] is True and vs["max_change"] <= 0.02 and set(j["path_change_max"]) == set(vs["far_change_max"]))
    exp = {}
    sim = V4.Sim(B.load_cfg(ns.config))
    for name, amt in B.AMOUNTS:
        ov = []
        for i in range(8):
            seed = B.seed_of(f"{name}_test", i)
            ov.append(B.run_episode(sim, amt, seed, poses=B.board_path(np.random.default_rng([seed, 31]))[:2], tmask=B.table_mask())[1]["start_overlap"])
        exp[name] = (float(np.mean(np.array(ov) >= 10)), float(np.mean(np.array(ov) >= 1)))
    so = j["start_overlap"]
    check("9 the overlap shares (>= 10, >= 1) equal a direct count of the first 8 test episodes; some amount overlaps", all(so[n]["ge10_share"] == exp[n][0] and so[n]["ge1_share"] == exp[n][1] and so[n]["episodes"] == 8 for n in exp)
          and any(v["ge1_share"] > 0 for v in so.values()) and all(v["ge10_share"] <= v["ge1_share"] for v in so.values()), {n: (so[n]["ge10_share"], so[n]["ge1_share"]) for n in so})
    check("9 V-amount factors include a250 (2.5); settle and nx_by_amount recorded", j["V-amount"]["target_factors"]["a250"] == 2.5 and j["settle"] == 240 and j["nx_by_amount"]["a100"] == [36, 36])


def t10():
    o = TD / "sm" / ".."
    cfg = TD / "c10.json"
    cfg.write_text(json.dumps(dict(CFG, friction_settle=1.0, settle=240, nx_by_amount={"a100": [14, 14]})))
    c1 = TD / "c1.json"
    c1.write_text(json.dumps({"C1_median": 1.1}))
    out = TD / "scene"
    out.mkdir()
    sm = TD / "sm" / "checks.json"
    rc = V4.write_scene(types.SimpleNamespace(out=str(out), config=str(cfg), c1=str(c1), path="19.1", smoke_checks=str(sm)))
    j = json.load(open(out / "chosen_scene.json"))
    sj = json.load(open(sm))
    check("10 chosen_scene.json: radius, layers, the two frictions, C1_median, path, the shares of a200 a220 a250 a300 and the smoke's sha", rc == 0 and j["radius"] == 0.075 and j["layers"] == 5 and j["friction_settle"] == 1.0
          and j["friction_push"] == 0.25 and j["C1_median"] == 1.1 and j["path"] == "19.1" and set(j["smoke_overlap_ge10_share"]) == {"a200", "a220", "a250", "a300"} and set(j["smoke_overlap_ge1_share"]) == set(j["smoke_overlap_ge10_share"])
          and j["smoke_overlap_ge10_share"]["a250"] == sj["start_overlap"]["a250"]["ge10_share"] and j["smoke_checks_sha256"] == B.sha256(str(sm)))
    try:
        V4.write_scene(types.SimpleNamespace(out=str(out), config=str(cfg), c1=str(c1), path="19.1", smoke_checks=None))
        refused = False
    except SystemExit:
        refused = True
    cfg2 = TD / "c10b.json"
    cfg2.write_text(json.dumps(dict(CFG, friction=1.0)))
    out2 = TD / "scene2"
    out2.mkdir()
    V4.write_scene(types.SimpleNamespace(out=str(out2), config=str(cfg2), c1=str(c1), path="19.2", smoke_checks=None))
    j2 = json.load(open(out2 / "chosen_scene.json"))
    check("10 never overwritten; without a split friction_settle = friction_push; path 19.2; no smoke fields without a smoke", refused and j2["friction_settle"] == 1.0 == j2["friction_push"] and j2["path"] == "19.2" and "smoke_checks_sha256" not in j2)


try:
    for t in (t1, t2, t3, t4, t5, t6, t7, t8, t9, t10):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            import traceback
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e} {traceback.format_exc()[-500:]}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
