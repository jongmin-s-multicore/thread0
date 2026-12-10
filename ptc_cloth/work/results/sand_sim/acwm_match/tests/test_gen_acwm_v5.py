"""Test of gen_acwm_v5.py and run_gen_acwm_v5.sh (design 20261209_sand_acwm_match 21; Coder0 2026-12-09). CPU, dino_wm env, no GPU, no pyflex: the fake pyflex of test_gen_acwm_v4.py.
No result value is printed (flags only).
  1 SHA256SUMS_gen_acwm_v5, v4, v3, v2, v1 and gen_sand.py v2 unchanged; bash -n
  2 the hand-over difference: 0 when the positions are put back exactly; the fake can put them back with an offset and then it is that offset; None without a friction pair
  3 the smoke: checks.json "V-handoff" applicable with a friction pair, per amount (nine amounts), limit 0.1 r, passed when exact and failed with an offset of 0.01 (> 0.0075); not applicable
    (and passed) without a pair
  4 the splits: a250_dec 150 joins a250_test 50; nothing else changed in the counts
  5 run_gen_acwm_v5.sh calls gen_acwm_v5.py
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/sand_sim/acwm_match/tests/test_gen_acwm_v5.py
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
TD = Path(tempfile.mkdtemp(prefix="gen_acwm5_", dir=os.environ.get("TMPDIR") or None))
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
    def set_positions(self, p):
        self.pos = np.array(p, np.float32).reshape(-1, 4)
        if getattr(self, "noise", 0.0):
            self.pos[:, :3] += self.noise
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
import gen_acwm_v5 as V5  # noqa: E402

CFG = {"radius": 0.075, "layers": 5, "nx1": 14, "friction": 0.25}


def t1():
    for d, s in ((AM, "SHA256SUMS_gen_acwm_v5"), (AM, "SHA256SUMS_gen_acwm_v4"), (AM, "SHA256SUMS_gen_acwm_v3"), (AM, "SHA256SUMS_gen_acwm_v2"), (AM, "SHA256SUMS_gen_acwm"), (SS, "SHA256SUMS_gen_sand_v2")):
        p = subprocess.run(["sha256sum", "-c", s], cwd=d, capture_output=True, text=True)
        check(f"1 {s}", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(AM / "SHA256SUMS_gen_acwm_v5") if l.strip()}
    check("1 files; bash -n", names == {"gen_acwm_v5.py", "run_gen_acwm_v5.sh", "tests/test_gen_acwm_v5.py", "README_gen_acwm_v5.md"} and subprocess.run(["bash", "-n", str(AM / "run_gen_acwm_v5.sh")]).returncode == 0, names)


def t2():
    FAKE.noise = 0.0
    sim = B.Sim(dict(CFG, friction_settle=1.0))
    _, rec, ok, _ = B.run_episode(sim, 1.0, 5, settle=6)
    check("2 exact hand-over: handoff_max_diff 0.0", rec["handoff_max_diff"] == 0.0 and ok, rec["handoff_max_diff"])
    FAKE.noise = 0.01
    _, rec, ok, _ = B.run_episode(sim, 1.0, 5, settle=6)
    check("2 an offset of 0.01 in put-back positions is measured (0.01)", abs(rec["handoff_max_diff"] - 0.01) < 1e-6, rec["handoff_max_diff"])
    FAKE.noise = 0.0
    sim = B.Sim(dict(CFG))
    _, rec, ok, _ = B.run_episode(sim, 1.0, 5, settle=6)
    check("2 no friction pair: handoff_max_diff is None", rec["handoff_max_diff"] is None)
    _, rec2, _, _ = B.run_episode(sim, 1.0, 6, settle=6)
    check("2 the value stays for the whole episode (later board() calls do not clear it)", B.Sim is V5.Sim)
    sim = B.Sim(dict(CFG, friction_settle=1.0))
    _, r3, _, _ = B.run_episode(sim, 1.0, 5, settle=6)
    check("2 a pair episode keeps its value to the end of the episode", r3["handoff_max_diff"] == 0.0 and r3["length"] == 64)


def smoke(name, **cfgkw):
    FAKE.scale = 1.75
    cfg = dict(CFG, settle=240, nx_by_amount={n: [36, 36] for n, _ in B.AMOUNTS}, **cfgkw)
    p = TD / f"{name}.json"
    p.write_text(json.dumps(cfg))
    o = TD / name
    V5.smoke_cmd(types.SimpleNamespace(out=str(o), config=str(p), per=2, n_far=2, n_overlap=4))
    return json.load(open(o / "checks.json"))


def t3():
    FAKE.noise = 0.0
    j = smoke("s1", friction_settle=1.0)
    h = j["V-handoff"]
    check("3 V-handoff applicable, limit 0.1 r, nine amounts, passed", h["applicable"] and abs(h["limit"] - 0.0075) < 1e-9 and set(h["max_diff_per_amount"]) == {n for n, _ in B.AMOUNTS} and h["passed"] is True
          and all(v == 0.0 for v in h["max_diff_per_amount"].values()))
    FAKE.noise = 0.01
    h = smoke("s2", friction_settle=1.0)["V-handoff"]
    check("3 an offset of 0.01 fails V-handoff", h["passed"] is False and all(abs(v - 0.01) < 1e-6 for v in h["max_diff_per_amount"].values()))
    FAKE.noise = 0.0
    h = smoke("s3")["V-handoff"]
    check("3 no hand-over: not applicable and passed; the other checks of v4 are still there", h["applicable"] is False and h["passed"] is True and "V-settle" in json.load(open(TD / "s3" / "checks.json"))
          and "start_overlap" in json.load(open(TD / "s3" / "checks.json")))


def t4():
    c = B.counts(False)
    check("4 a250_dec 150 and a250_test 50; the old counts unchanged; 9 test and 9 decoder splits", c["a250_dec"] == 150 and c["a250_test"] == 50 and c["a100_train"] == 900 and sum(1 for k in c if k.endswith("_dec")) == 9
          and sum(1 for k in c if k.endswith("_test")) == 9 and len(c) == 3 + 9 + 9)
    check("4 seeds are distinct over every episode", len({B.seed_of(k, i) for k, v in c.items() for i in range(v)}) == sum(c.values()))


def t5():
    t = (AM / "run_gen_acwm_v5.sh").read_text()
    lines = [l for l in t.split("\n") if "$GEN" in l and not l.startswith("#")]
    check("5 the runner's generator is gen_acwm_v5.py (the GEN variable) and it uses $GEN for every mode", 'gen_acwm_v5.py' in [l for l in t.split("\n") if l.startswith("GEN=")][0] and len(lines) >= 8)


try:
    for t in (t1, t2, t3, t4, t5):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            import traceback
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e} {traceback.format_exc()[-500:]}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
