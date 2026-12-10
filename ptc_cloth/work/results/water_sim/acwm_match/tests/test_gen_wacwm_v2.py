"""Test of gen_wacwm_v2.py and run_gen_wacwm_v2.sh (design 20261209_water_acwm_match 18: V-fill and V-settle in the smoke; Coder0 2026-12-09). CPU, dino_wm env, no GPU, no pyflex: the fake pyflex of
test_gen_wacwm.py (it can make the water pixels shrink after the settling). No result value is printed (flags only).
  1 SHA256SUMS_gen_wacwm_v2 files; gen_wacwm's SHA256SUMS_gen_wacwm unchanged; bash -n; the runner calls gen_wacwm_v2.py
  2 V-fill: passes when the probe's 1.0x fill median is within 5 % of 0.3999 and fails at 0.45; 0.5-2.25x described (a050 .. a225 incl. a069, a203), a250 and a300 left out
  3 V-settle: passes when the screen water pixels of frames 0-3 change <= 2 % in every amount and fails when they shrink by 10 %; per amount values; "passed" of the smoke needs both
  4 pyflex.init once in the v2 smoke; checks.json keeps v1's keys (V-amount, V-mask, V-count, V-cup, V-cam, V-color, V-pos, V-action, far_amount) and records the sha of gen_wacwm.py
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/water_sim/acwm_match/tests/test_gen_wacwm_v2.py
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
sys.path.insert(0, str(AM))
TD = Path(tempfile.mkdtemp(prefix="gen_wacwm2_", dir=os.environ.get("TMPDIR") or None))
FAILS, N = [], [0]


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-500:]})" if (not ok and str(info)) else ""), flush=True)
    if not ok:
        FAILS.append(name)


class FakePyflex(types.ModuleType):
    inits = 0

    def __init__(self):
        super().__init__("pyflex")
        self.pos = np.zeros((0, 4), np.float32)
        self.cam_pitch = 0.0
        self.shape_states = None
        self.nsteps = 0
        self.scene_params = None
        self.tilt = 0.0
        self.drift = 0.0

    def set_screenWidth(self, w): pass
    def set_screenHeight(self, h): pass
    def set_light_dir(self, v): pass
    def set_light_fov(self, v): pass

    def init(self, headless):
        FakePyflex.inits += 1
        if FakePyflex.inits > 1:
            raise RuntimeError("glAssert: pyflex.init called twice in one process")

    def set_scene(self, i, params):
        assert i == 17 and len(params) == 15
        self.scene_params = np.array(params)
        pts = []
        for b in (0, 6):
            x0, y0, z0, nx, ny, nz = (float(v) for v in params[b:b + 6])
            nx, ny, nz = int(nx), int(ny), int(nz)
            if nx * ny * nz:
                g = np.stack(np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"), -1).reshape(-1, 3) * 0.055
                pts.append(g + np.array([x0, y0, z0]))
        p = np.concatenate(pts, 0)
        self.pos = np.concatenate([p, np.ones((len(p), 1))], 1).astype(np.float32)
        self.boxes, self.cam = [], None
        self.nsteps = 0

    def set_fluid_color(self, c): pass
    def set_color(self, c): pass
    def add_mesh(self, *a, **k): pass
    def add_box(self, half, c, q, hide, col): self.boxes.append((np.array(half), np.array(c), np.array(q), np.array(col)))
    def set_hideShapes(self, h): pass
    def set_camPos(self, v): self.cam = np.array(v)
    def set_camAngle(self, v): self.cam_pitch = float(v[1])
    def set_shape_states(self, st): self.shape_states = np.array(st)
    def get_positions(self): return self.pos.ravel().copy()
    def get_n_particles(self): return len(self.pos)

    def step(self):
        self.nsteps += 1

    def render(self, render_depth=False):
        import wacwm_env as E
        W = E.IMG
        img = np.zeros((W, W, 5), np.float32)
        img[..., 4] = 1000.0
        img[300:, :, :3] = (243, 243, 240)
        img[300:, :, 4] = 6.0
        uv = E.project(self.pos[:, :3], math.degrees(self.cam_pitch))
        u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        ok = (u >= 0) & (u < W) & (v >= 0) & (v < W)
        if self.drift and self.nsteps > 2:
            ok = ok & (np.arange(len(ok)) >= int(self.drift * len(ok)))
        img[v[ok], u[ok], :3] = (106, 168, 218)
        img[v[ok], u[ok], 4] = 5.0
        wire = (190, 190, 190)

        def line(p, q):
            a = E.project(np.array([p, q]), math.degrees(self.cam_pitch))
            for t in np.linspace(0, 1, 400):
                c, r = (a[0] * (1 - t) + a[1] * t)
                c, r = int(round(c)), int(round(r))
                if 0 <= c < W and 0 <= r < W:
                    img[r, c, :3] = wire
                    img[r, c, 4] = 5.0

        # the box's front face edges (right column, bottom row) and the cup's wire frame at its pose
        x0, x1, y0, y1, zf = 0.4 - 0.6775, 0.4 + 0.6775, 1.2, 1.94, 0.6775
        for p, q in (((x1, y0, zf), (x1, y1, zf)), ((x0, y0, zf), (x1, y0, zf)), ((x0, y1, zf), (x1, y1, zf))):
            line(p, q)
        cx, cy, cz, ang = self.cup_pose
        size = E.cup_size(self.cfg_)
        R = E.rot(ang)
        h = size / 2 + E.BORDER
        for sx in (-1, 1):
            for sy in (-1, 1):
                a = np.array([cx, cy, cz]) + R @ np.array([sx * h[0], sy * h[1], h[2]])
                b = np.array([cx, cy, cz]) + R @ np.array([sx * h[0], -sy * h[1], h[2]])
                line(tuple(a), tuple(b))
        for sy in (-1, 1):
            a = np.array([cx, cy, cz]) + R @ np.array([-h[0], sy * h[1], h[2]])
            b = np.array([cx, cy, cz]) + R @ np.array([h[0], sy * h[1], h[2]])
            line(tuple(a), tuple(b))
        return img.ravel()


FAKE = FakePyflex()
sys.modules["pyflex"] = FAKE
os.environ.pop("AM_COLORS", None)
import wacwm_env as E  # noqa: E402
import wacwm_measure as M  # noqa: E402
import gen_wacwm as G  # noqa: E402
import gen_wacwm_v2 as V2  # noqa: E402

_orig_step = E.WaterACWMEnv.step


def _step(self, x, y, z, angle):
    FAKE.cup_pose, FAKE.cfg_ = (x, y, z, angle), self.cfg
    return _orig_step(self, x, y, z, angle)


E.WaterACWMEnv.step = _step
_orig_reset = E.WaterACWMEnv.reset


def _reset(self, rows, x, z):
    FAKE.cup_pose, FAKE.cfg_ = (x, E.Y_CUP, z, 0.0), self.cfg
    return _orig_reset(self, rows, x, z)


E.WaterACWMEnv.reset = _reset
CFG = E.load_cfg()
# a made-up ACWM folder (ind_train 1000 and ind_test 50 episodes, 300 x 4 actions with zero dimensions 0 and 2)
ACWM = TD / "acwm"
rng0 = np.random.default_rng(0)
import torch  # noqa: E402
for sp, n in (("ind_train", 1000), ("ind_test", 50)):
    (ACWM / sp).mkdir(parents=True)
    recs = []
    for e in range(n):
        a = np.zeros((300, 4), np.float32)
        a[10:120, 3] = -rng0.uniform(0.005, 0.026, 110)
        a[120:240, 3] = rng0.uniform(0.005, 0.02, 120)
        a[40:90, 1], a[150:200, 1] = 0.006, -0.006
        recs.append({"video_path": f"episode_{e:05d}.mp4", "actions": torch.tensor(a), "length": 300})
    torch.save(recs, ACWM / sp / "metadata.pt")
G.ACWM, G._META = ACWM, {}




def args(**kw):
    d = dict(out=str(TD / "out"), config=None, claim=False, name="t", per=2, n_pos=3, splits="", n=0, S=[1, 2], bench=False, tune=False)
    d.update(kw)
    return types.SimpleNamespace(**d)


CFGP = TD / "cfg.json"
CFGP.write_text(json.dumps({"settle": 2, "S": 2}))
E.N_FRAMES = 12


def smoke(name, fill=None, drift=0.0):
    FakePyflex.inits = 0
    FAKE.drift = drift
    orig = M.probe
    if fill is not None:
        def fake_probe(img):
            p = orig(img)
            return None if p is None else dict(p, fill=fill)
        M.probe = fake_probe
    try:
        V2.V1.smoke(args(out=str(TD / name), config=str(CFGP)))
    finally:
        M.probe = orig
        FAKE.drift = 0.0
    return json.load(open(TD / name / "checks.json"))


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_gen_wacwm_v2"], cwd=AM, capture_output=True, text=True)
    check("1 SHA256SUMS_gen_wacwm_v2", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(AM / "SHA256SUMS_gen_wacwm_v2") if l.strip()}
    check("1 file list", names == {"gen_wacwm_v2.py", "run_gen_wacwm_v2.sh", "tests/test_gen_wacwm_v2.py", "README_gen_wacwm_v2.md"}, names)
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_gen_wacwm"], cwd=AM, capture_output=True, text=True)
    check("1 gen_wacwm's SHA256SUMS_gen_wacwm unchanged (sent for V)", p.returncode == 0, p.stdout + p.stderr)
    t = (AM / "run_gen_wacwm_v2.sh").read_text()
    check("1 bash -n; the runner's GEN is gen_wacwm_v2.py", subprocess.run(["bash", "-n", str(AM / "run_gen_wacwm_v2.sh")]).returncode == 0 and "gen_wacwm_v2.py" in [l for l in t.split("\n") if l.startswith("GEN=")][0])


def t2_4():
    j = smoke("s_ok", fill=0.4)
    f = j["V-fill"]
    check("2 V-fill passes at a probe fill of 0.40 (0.3999 within 5 %); the ratio and the target are recorded", f["passed"] is True and abs(f["ratio_a100_to_target"] - 0.4 / 0.3999) < 1e-6, f)
    d = f["ratio_to_target_0.5_to_2.25_described"]
    check("2 the described amounts are the nine of 0.5-2.25 (a250, a300 left out)", set(d) == {"a050", "a069", "a075", "a100", "a125", "a147", "a200", "a203", "a225"} and f["left_out"] == ["a250", "a300"], sorted(d))
    j2 = smoke("s_bad", fill=0.45)
    check("2 V-fill fails at 0.45 (12.5 % over)", j2["V-fill"]["passed"] is False)
    s = j["V-settle"]
    check("3 V-settle passes when the water pixels do not change over frames 0-3; every amount has a value", s["passed"] is True and set(s["change_max"]) == set(V2.TEST_AMOUNTS) and s["max_change"] <= 0.02, s)
    j3 = smoke("s_drift", fill=0.4, drift=0.10)
    check("3 V-settle fails when the water pixels shrink by 10 % after the settling", j3["V-settle"]["passed"] is False and j3["V-settle"]["max_change"] > 0.02, j3["V-settle"]["max_change"])
    check("3 the smoke's passed needs V-fill and V-settle (the fake fails V-cup and V-pos anyway: passed false; the keys are in the rule)", j["passed"] is False and "V-fill" in j and "V-settle" in j)
    keys = {"V-amount", "V-mask", "V-count", "V-cup", "V-cam", "V-color", "V-pos", "V-action", "far_amount", "amounts", "full_episodes"}
    check("4 v1's keys stay; the sha of gen_wacwm.py and of gen_wacwm_v2.py are recorded", keys <= set(j) and j["gen_wacwm_sha256"] == V2.sha256(AM / "gen_wacwm.py") and j["code_sha256"] == V2.sha256(AM / "gen_wacwm_v2.py"))
    FakePyflex.inits = 0
    smoke("s_once", fill=0.4)
    check("4 pyflex.init once in the v2 smoke (the fake raises at the second)", FakePyflex.inits == 1)


try:
    for t in (t1, t2_4):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            import traceback
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e} {traceback.format_exc()[-700:]}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
