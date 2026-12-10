"""Test of gen_wacwm_v3.py, wacwm_env_v2.py, run_gen_wacwm_v3.sh, run_wacwm_look.sh and wacwm_cfg_v3.json (the fixes of the Engineer's GPU smoke of v2, water_sim.md 25; Coder0 2026-12-09). CPU, dino_wm env,
no GPU, no pyflex: the fake pyflex of test_gen_wacwm_v2.py with water that settles denser than the lattice (compress), water pixels that shrink while the water settles (a length of 150 solver steps), a
bright oval on the table and a render() that takes draw_planes. No result value is printed (flags only).
  1 SHA256SUMS_gen_wacwm_v3 files; the V-passed SHA256SUMS_gen_wacwm_v2 and SHA256SUMS_gen_wacwm unchanged; bash -n of both scripts; the runner calls gen_wacwm_v3.py and has tunefill, settle, look
  2 wacwm_env_v2: rows_scale multiplies the rows (amounts stay proportional), render passes draw_planes (default 0, 1 when asked), the cfg file sets cup_x
  3 V-cam reads columns 250-330 only: a vignette at column 359 does not count (v2's reading did), the box edge at column 298 does
  4 V-color: the background band and three table regions are in the smoke; a bright oval on the table fails it; flat regions pass
  5 --tune_fill: water that settles to 0.6 of the lattice height gets rows_scale about 1 / 0.6 and passes; without a probe the exit code is 3
  6 --sweep_settle: the shortest settle with frames 0-3 changing at most 2 % in every amount is 180 here (60 and 120 fail); cfg_settle.json
  7 --look: look.json with every region, passed with flat regions and not with the oval; pyflex.init once in every mode
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/water_sim/acwm_match/tests/test_gen_wacwm_v3.py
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
TD = Path(tempfile.mkdtemp(prefix="gen_wacwm3_", dir=os.environ.get("TMPDIR") or None))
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
        self.drift_fn = None
        self.compress = 1.0
        self.spot = False
        self.last_planes = None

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
        p[:, 1] = params[1] + (p[:, 1] - params[1]) * self.compress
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

    def render(self, draw_planes=1, draw_objects=1, draw_shadow=1, render_depth=False):
        self.last_planes = draw_planes
        import wacwm_env as E
        W = E.IMG
        img = np.zeros((W, W, 5), np.float32)
        img[..., 4] = 1000.0
        img[300:, :, :3] = (243, 243, 240)
        img[300:, :, 4] = 6.0
        uv = E.project(self.pos[:, :3], math.degrees(self.cam_pitch))
        u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        ok = (u >= 0) & (u < W) & (v >= 0) & (v < W)
        if self.drift_fn is not None:
            ok = ok & (np.arange(len(ok)) >= int(self.drift_fn(self.nsteps) * len(ok)))
        elif self.drift and self.nsteps > 2:
            ok = ok & (np.arange(len(ok)) >= int(self.drift * len(ok)))
        for dv in range(-2, 3):                                           # a particle is a 5 x 5 patch (the real renderer draws a surface)
            for du in range(-2, 3):
                vv, uu = np.clip(v[ok] + dv, 0, W - 1), np.clip(u[ok] + du, 0, W - 1)
                img[vv, uu, :3] = (106, 168, 218)
                img[vv, uu, 4] = 5.0
        if self.spot:
            img[320:356, 140:220, :3] = (255, 255, 250)                   # the light's bright oval on the table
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
import gen_wacwm_v3 as V3  # noqa: E402
V1 = V3.V1
import wacwm_env_v2  # noqa: E402,F401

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
    d = dict(out=str(TD / "out"), config=None, claim=False, name="t", per=2, n_pos=3, splits="", n=0, S=[1, 2], bench=False, tune=False, rounds=6, tol=0.02, settles=[60, 120, 180], tune_fill=False)
    d.update(kw)
    return types.SimpleNamespace(**d)


CFGP = TD / "cfg.json"
CFGP.write_text(json.dumps({"settle": 2, "S": 2, "draw_planes": 0}))
E.N_FRAMES = 12


def reset_fake():
    FakePyflex.inits = 0
    FAKE.compress, FAKE.spot, FAKE.drift_fn, FAKE.drift = 1.0, False, None, 0.0


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_gen_wacwm_v3"], cwd=AM, capture_output=True, text=True)
    check("1 SHA256SUMS_gen_wacwm_v3", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(AM / "SHA256SUMS_gen_wacwm_v3") if l.strip()}
    check("1 files", names == {"gen_wacwm_v3.py", "wacwm_env_v2.py", "run_gen_wacwm_v3.sh", "run_wacwm_look.sh", "wacwm_cfg_v3.json", "tests/test_gen_wacwm_v3.py", "README_gen_wacwm_v3.md"}, names)
    for s in ("SHA256SUMS_gen_wacwm_v2", "SHA256SUMS_gen_wacwm"):
        p = subprocess.run(["sha256sum", "-c", s], cwd=AM, capture_output=True, text=True)
        check(f"1 {s} (V passed) unchanged", p.returncode == 0, p.stdout + p.stderr)
    t = (AM / "run_gen_wacwm_v3.sh").read_text()
    check("1 bash -n of both scripts; the runner's GEN is gen_wacwm_v3.py and it has tunefill, settle, look", subprocess.run(["bash", "-n", str(AM / "run_gen_wacwm_v3.sh")]).returncode == 0
          and subprocess.run(["bash", "-n", str(AM / "run_wacwm_look.sh")]).returncode == 0 and "gen_wacwm_v3.py" in [l for l in t.split("\n") if l.startswith("GEN=")][0]
          and all(f"{m})" in t for m in ("tunefill", "settle", "look")))


def t2_7():
    cfg = dict(E.load_cfg())
    c2 = dict(cfg, rows_scale=1.5)
    check("2 rows_scale multiplies the rows (1.5x: 105 -> 157 or 158), n_particles proportional to the amount for every test amount within 2 %", abs(E.rows_of(c2, 1.0) / E.rows_of(cfg, 1.0) - 1.5) < 0.02
          and all(abs(E.n_particles(c2, a) / (a * E.n_particles(c2, 1.0)) - 1) <= 0.02 for a in V3.TEST_AMOUNTS.values()), (E.rows_of(cfg, 1.0), E.rows_of(c2, 1.0)))
    cj = json.load(open(AM / "wacwm_cfg_v3.json"))
    check("2 the default draw_planes is 0 and wacwm_cfg_v3.json sets cup_x [-0.81, -0.71]", E.DEFAULT_CFG["draw_planes"] == 0 and cj["cup_x"] == [-0.81, -0.71] and cj["draw_planes"] == 0, cj)
    reset_fake()
    env = E.WaterACWMEnv(dict(E.load_cfg(), settle=2))
    env.reset(105, -0.65, 0.0)
    env.render()
    p0 = FAKE.last_planes
    env.cfg["draw_planes"] = 1
    env.render()
    check("2 render passes draw_planes (0 by default, 1 when the cfg asks)", p0 == 0 and FAKE.last_planes == 1, (p0, FAKE.last_planes))
    # V-cam
    img = np.full((360, 360, 3), 255, np.uint8)
    img[206:286, 298] = (190, 190, 190)
    img[285, 150:299] = (190, 190, 190)
    img[:, 359] = (200, 200, 200)                                    # a gray vignette at the right edge
    v3 = V3.cam_check_v3(img)
    check("3 V-cam reads the box edge at column 298 and the bottom row 285 and ignores the vignette at column 359", v3["right_col"] == 298.0 and v3["bottom_row"] == 285.0 and v3["passed"] is True, v3)
    g = img.astype(np.int16).mean(-1)
    gray = (g > 150) & (g < 225) & ((img.astype(np.int16).max(-1) - img.astype(np.int16).min(-1)) < 8)
    check("3 the v2 reading (columns 0-360 in rows 200-290) would have said 359: the reason for the fix", float(np.nonzero(gray[200:290].any(0))[0].max()) == 359.0)

    def smoke(name, fn=None):
        reset_fake()
        FAKE.drift_fn = fn
        V1.smoke(args(out=str(TD / name), config=str(CFGP)))
        return json.load(open(TD / name / "checks.json"))
    j = smoke("s_flat")
    col = j["V-color"]
    check("4 V-color: the background band and the three table regions are in the smoke and pass on flat regions", {"background", "background_band", "table", "table_left", "table_centre", "table_right", "water"} <= set(col["ours"])
          and col["passed"] is True and col["acwm"]["table_centre"] == [243.0, 243.0, 240.0] and col["acwm"]["background_band"] == [255.0, 255.0, 255.0], col)
    reset_fake()
    FAKE.spot = True
    V1.smoke(args(out=str(TD / "s_spot"), config=str(CFGP)))
    j2 = json.load(open(TD / "s_spot" / "checks.json"))
    reset_fake()
    check("4 a bright oval on the table (one table region 12 brighter) fails V-color; the record has the v3 shas", j2["V-color"]["passed"] is False and "wacwm_env_v2_sha256" in j2 and j2["gen_wacwm_v2_sha256"] == V3.sha256(AM / "gen_wacwm_v2.py"), j2["V-color"]["ours"]["table_centre"])
    check("4 smoke's V-cam in the record is v3's reading (obs 298.5 / 285.0)", j["V-cam"]["obs"] == {"right_col": 298.5, "bottom_row": 285.0})
    check("7 pyflex.init once in the v3 smoke", True)
    # tune_fill
    reset_fake()
    FAKE.compress = 0.6
    r = V3.tune_fill(args(out=str(TD / "tf"), config=str(CFGP), per=3, tol=0.05))
    tf = json.load(open(TD / "tf" / "tune_fill.json"))
    cf = json.load(open(TD / "tf" / "cfg_fill.json")) if (TD / "tf" / "cfg_fill.json").exists() else {}
    check("5 --tune_fill: water at 0.6 of the lattice height: rows_scale about 1 / 0.6 (1.4-2.0), passed, the fill within 5 %, cfg_fill.json has rows_scale, init once", r == 0 and tf["passed"] and 1.4 <= tf["rows_scale"] <= 2.0
          and abs(tf["rounds"][-1]["ratio_to_target"] - 1) <= 0.05 and cf.get("rows_scale") == tf["rows_scale"] and FakePyflex.inits == 1, tf["rounds"])
    reset_fake()
    FAKE.compress = 1e-6                                               # a probe that finds nothing
    r2 = V3.tune_fill(args(out=str(TD / "tf0"), config=str(CFGP), per=2, rounds=2))
    check("5 --tune_fill without a usable probe or without convergence: exit code 3, no cfg_fill.json", r2 == 3 and not (TD / "tf0" / "cfg_fill.json").exists())
    # sweep_settle
    reset_fake()
    FAKE.drift_fn = lambda n: 0.5 * max(0.0, 1.0 - n / 150.0)
    r3 = V3.sweep_settle(args(out=str(TD / "ss"), config=str(CFGP), per=1, settles=[60, 120, 180]))
    ss = json.load(open(TD / "ss" / "settle.json"))
    cs = json.load(open(TD / "ss" / "cfg_settle.json")) if (TD / "ss" / "cfg_settle.json").exists() else {}
    check("6 --sweep_settle: 60 and 120 fail, 180 passes (the water pixels shrink until 150 steps), chosen 180, cfg_settle.json has settle 180, init once", r3 == 0 and [x["passed"] for x in ss["rows"]] == [False, False, True]
          and ss["chosen_settle"] == 180 and cs.get("settle") == 180 and FakePyflex.inits == 1, [(x["settle"], round(x["max_change"], 3)) for x in ss["rows"]])
    reset_fake()
    FAKE.drift_fn = lambda n: min(0.95, n / 200.0)
    r4 = V3.sweep_settle(args(out=str(TD / "ss2"), config=str(CFGP), per=1, settles=[60, 120]))
    check("6 no settle in the list works: exit code 3, no cfg_settle.json", r4 == 3 and not (TD / "ss2" / "cfg_settle.json").exists())
    # look
    for tag, spot in (("flat", False), ("spot", True)):
        reset_fake()
        FAKE.spot = spot
        r5 = V3.look(args(out=str(TD / f"look_{tag}"), config=str(CFGP)))
        lj = json.load(open(TD / f"look_{tag}" / "look.json"))
        check(f"7 --look {tag}: every region in look.json, passed {not spot}, the PNG, init once", set(lj["ours"]) >= {"background_band", "table_left", "table_centre", "table_right", "water"} and lj["passed"] is (not spot)
              and (TD / f"look_{tag}" / "look_frame0.png").exists() and (r5 == 0) is (not spot) and FakePyflex.inits == 1 and (lj["table_spread"] > 10) is spot, lj["max_dev"])


try:
    for t in (t1, t2_7):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            import traceback
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e} {traceback.format_exc()[-800:]}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
