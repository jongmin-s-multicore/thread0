"""Test of gen_acwm_v6.py and run_gen_acwm_v6.sh (the Engineer's V of v4 and v5 failed: the smoke made three Sims and pyflex.init cannot run twice in a process; Coder0 2026-12-09).
CPU, dino_wm env, no GPU, no pyflex: the fake pyflex of test_gen_acwm_v5.py, whose init raises at its second call (like the glAssert, rc 134). No result value is printed (flags only).
  1 SHA256SUMS_gen_acwm_v6, v5, v4, v3, v2, v1 and gen_sand.py v2 unchanged; the file list; bash -n
  2 the old smoke (v5) dies in the fake at the second init (the test sees the failure the Engineer saw)
  3 the v6 smoke runs to the end with a friction pair and without: pyflex.init once, checks.json "sims_made_in_smoke" 1, V-handoff, V-settle, start_overlap and the v4 checks there; the module names "Sim" are
    put back (B.Sim is the class again) also when the smoke raises
  4 a second Sim with another config raises (never a silent reuse)
  5 run_gen_acwm_v6.sh calls gen_acwm_v6.py
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/sand_sim/acwm_match/tests/test_gen_acwm_v6.py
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
TD = Path(tempfile.mkdtemp(prefix="gen_acwm6_", dir=os.environ.get("TMPDIR") or None))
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
    inits = 0

    def init(self, headless):
        FakePyflex.inits += 1
        if FakePyflex.inits > 1:
            raise RuntimeError("glAssert: pyflex.init called twice in one process")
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
import gen_acwm_v6 as V6  # noqa: E402

CFG = {"radius": 0.075, "layers": 5, "nx1": 14, "friction": 0.25}


def t1():
    for d, s in ((AM, "SHA256SUMS_gen_acwm_v6"), (AM, "SHA256SUMS_gen_acwm_v5"), (AM, "SHA256SUMS_gen_acwm_v4"), (AM, "SHA256SUMS_gen_acwm_v3"), (AM, "SHA256SUMS_gen_acwm_v2"), (AM, "SHA256SUMS_gen_acwm"),
                 (SS, "SHA256SUMS_gen_sand_v2")):
        p = subprocess.run(["sha256sum", "-c", s], cwd=d, capture_output=True, text=True)
        check(f"1 {s}", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(AM / "SHA256SUMS_gen_acwm_v6") if l.strip()}
    check("1 files; bash -n", names == {"gen_acwm_v6.py", "run_gen_acwm_v6.sh", "tests/test_gen_acwm_v6.py", "README_gen_acwm_v6.md"} and subprocess.run(["bash", "-n", str(AM / "run_gen_acwm_v6.sh")]).returncode == 0, names)


def args(name, **cfgkw):
    FAKE.scale = 1.75
    cfg = dict(CFG, settle=240, nx_by_amount={n: [36, 36] for n, _ in B.AMOUNTS}, **cfgkw)
    p = TD / f"{name}.json"
    p.write_text(json.dumps(cfg))
    return types.SimpleNamespace(out=str(TD / name), config=str(p), per=2, n_far=2, n_overlap=4)


def t2():
    FakePyflex.inits = 0
    try:
        V5.smoke_cmd(args("old", friction_settle=1.0))
        died = None
    except RuntimeError as e:
        died = str(e)
    check("2 the v5 smoke dies at the second pyflex.init in the fake (the Engineer's failure)", died is not None and "glAssert" in died and FakePyflex.inits == 2, died)


def t3():
    FAKE.noise = 0.0
    for tag, kw in (("pair", dict(friction_settle=1.0)), ("nopair", {})):
        FakePyflex.inits = 0
        V6.SIMS_MADE[0] = 0
        a = args("v6" + tag, **kw)
        V6.smoke_cmd(a)
        j = json.load(open(Path(a.out) / "checks.json"))
        check(f"3 {tag}: one pyflex.init, one Sim in checks.json", FakePyflex.inits == 1 and V6.SIMS_MADE[0] == 1 and j["sims_made_in_smoke"] == 1, (FakePyflex.inits, V6.SIMS_MADE[0]))
        check(f"3 {tag}: V-handoff, V-settle, V-amount, start_overlap, sha of v6 are in checks.json", all(k in j for k in ("V-handoff", "V-settle", "V-amount", "start_overlap", "code_sha256_v6", "code_sha256_v5"))
              and j["V-handoff"]["applicable"] is (tag == "pair") and j["V-handoff"]["passed"] is True)
        check(f"3 {tag}: the module names Sim are the classes again", B.Sim is V5.Sim and V5.V4.Sim is V5.Sim and V6.V3.Sim is V5.Sim and V6.V.Sim is V5.Sim and isinstance(B.Sim, type))
    FakePyflex.inits = 0
    bad = args("v6bad", friction_settle=1.0)
    orig = V5.smoke_cmd
    V5.smoke_cmd = lambda a: (_ for _ in ()).throw(RuntimeError("boom"))
    try:
        try:
            V6.smoke_cmd(bad)
        except RuntimeError:
            pass
    finally:
        V5.smoke_cmd = orig
    check("3 the names are put back also when the smoke raises", B.Sim is V5.Sim and isinstance(B.Sim, type))


def t4():
    one = V6.OneSim()
    FakePyflex.inits = 0
    s1 = one(dict(CFG))
    s2 = one(dict(CFG))
    try:
        one(dict(CFG, friction=1.0))
        raised = False
    except RuntimeError:
        raised = True
    check("4 same config gives the same Sim, another config raises", s1 is s2 and raised and FakePyflex.inits == 1)


def t5():
    t = (AM / "run_gen_acwm_v6.sh").read_text()
    lines = [l for l in t.split("\n") if "$GEN" in l and not l.startswith("#")]
    check("5 the runner's generator is gen_acwm_v6.py (GEN variable), used by every mode", "gen_acwm_v6.py" in [l for l in t.split("\n") if l.startswith("GEN=")][0] and len(lines) >= 8)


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
