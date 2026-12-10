"""Test of gen_wacwm_v4.py, run_gen_wacwm_v4.sh, run_wacwm_look_v2.sh and wacwm_cfg_v4.json (Hardware's three host2 GPU findings; Coder0 2026-12-09).
CPU, dino_wm env, no GPU, no model values: FakePyflex (raises on a second init).
  1 SHA256SUMS_gen_wacwm_v4 files; V-passed SHA256SUMS_gen_wacwm_v3, v2, v1 unchanged; bash -n of both scripts; runner exports AM_COLORS even when WA_CONFIG is set
  2 (a) wacwm_cfg_v4.json and run_wacwm_look_v2.sh include camera-side +z light directions (0,5,3.5 and 0,5,2.5)
  3 (b) steep superlinear fill curve d(ln fill)/d(ln scale) = 1.65 > 1 with x-dependent probe: v3's tune_fill oscillates and fails in 6 rounds, whereas v4's tune_fill_v4 uses fixed cup
    positions across rounds, brackets and converges within 2 % in <= 7 rounds, and preserves all incoming cfg keys in cfg_fill.json; quantization guard never repeats a seen row
  4 (c) load_cfg_v4 merges AM_COLORS underneath --config (nothing dropped, explicit --config colour wins); colors_v4 --tune checks all 7 regions and writes both colors_cfg.json and full cfg_colors.json
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/water_sim/acwm_match/tests/test_gen_wacwm_v4.py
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
TD = Path(tempfile.mkdtemp(prefix="gen_wacwm4_", dir=os.environ.get("TMPDIR") or None))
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
        self.water_rgb = np.array([106.0, 168.0, 218.0])
        self.table_rgb = np.array([243.0, 243.0, 240.0])
        self.cup_pose = (-0.76, 2.5, 0.0, 0.0)
        self.cfg_ = None
        self.rows_cur = 105
        self.pos_log = []

    def set_screenWidth(self, w): pass
    def set_screenHeight(self, h): pass
    def set_light_dir(self, v): pass
    def set_light_fov(self, v): pass

    def init(self, headless):
        FakePyflex.inits += 1
        if FakePyflex.inits > 1:
            raise RuntimeError("glAssert: pyflex.init called twice in one process")

    def set_scene(self, i, params):
        nx0, ny0, nz0 = int(params[3]), int(params[4]), int(params[5])
        nx1, ny1, nz1 = int(params[9]), int(params[10]), int(params[11])
        self.rows_cur = ny0 * nz0 + ny1 * nz1
        pts = []
        for b in (0, 6):
            x0, y0, z0, nx, ny, nz = (float(v) for v in params[b:b + 6])
            nx, ny, nz = int(nx), int(ny), int(nz)
            if nx * ny * nz:
                g = np.stack(np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"), -1).reshape(-1, 3) * 0.055
                pts.append(g + np.array([x0, y0, z0]))
        p = np.concatenate(pts, 0)
        self.pos = np.concatenate([p, np.ones((len(p), 1))], 1).astype(np.float32)

    def set_fluid_color(self, c):
        self.water_rgb = np.clip(np.asarray(c[:3]) * 255.0, 0, 255)

    def set_color(self, c): pass
    def add_mesh(self, *a, **k): pass

    def add_box(self, half, c, q, hide, col):
        if float(half[0]) > 1.5:  # the table
            self.table_rgb = np.clip(np.asarray(col[:3]) * 255.0, 0, 255)

    def set_hideShapes(self, h): pass
    def set_camPos(self, v): pass
    def set_camAngle(self, v): self.cam_pitch = float(v[1])
    def set_shape_states(self, st): pass
    def get_positions(self): return self.pos.ravel().copy()
    def get_n_particles(self): return len(self.pos)
    def step(self): pass

    def render(self, draw_planes=1, draw_objects=1, draw_shadow=1, render_depth=False):
        W = 360
        img = np.zeros((W, W, 5), np.float32)
        img[..., 4] = 1000.0
        img[300:, :, :3] = self.table_rgb
        img[300:, :, 4] = 6.0
        img[130:190, 80:140, :3] = self.water_rgb
        img[130:190, 80:140, 4] = 5.0
        return img.ravel()


FAKE = FakePyflex()
sys.modules["pyflex"] = FAKE
os.environ.pop("AM_COLORS", None)
import wacwm_env as E  # noqa: E402
import wacwm_measure as M  # noqa: E402
import gen_wacwm_v3 as V3  # noqa: E402

# keep a reference to v3's original tune_fill before v4 replaces V3.tune_fill
ORIG_V3_TUNE = V3.tune_fill
import gen_wacwm_v4 as V4  # noqa: E402

_orig_frame0 = E.WaterACWMEnv.frame0


def _logged_frame0(self, rows, x, z):
    FAKE.pos_log.append((round(x, 6), round(z, 6)))
    FAKE.cup_pose = (x, E.Y_CUP, z, 0.0)
    return _orig_frame0(self, rows, x, z)


E.WaterACWMEnv.frame0 = _logged_frame0


def t1():
    for s in ("SHA256SUMS_gen_wacwm_v4", "SHA256SUMS_gen_wacwm_v3", "SHA256SUMS_gen_wacwm_v2", "SHA256SUMS_gen_wacwm"):
        p = subprocess.run(["sha256sum", "-c", s], cwd=AM, capture_output=True, text=True)
        check(f"1 {s}", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(AM / "SHA256SUMS_gen_wacwm_v4") if l.strip()}
    want = {"gen_wacwm_v4.py", "run_gen_wacwm_v4.sh", "run_wacwm_look_v2.sh", "wacwm_cfg_v4.json", "tests/test_gen_wacwm_v4.py", "README_gen_wacwm_v4.md"}
    r4 = (AM / "run_gen_wacwm_v4.sh").read_text()
    am_line = [l for l in r4.split("\n") if "export AM_COLORS=" in l][0]
    check("1 files; bash -n; run_gen_wacwm_v4.sh calls gen_wacwm_v4.py and exports AM_COLORS unconditionally when colors_cfg.json exists",
          names == want and subprocess.run(["bash", "-n", str(AM / "run_gen_wacwm_v4.sh")]).returncode == 0
          and subprocess.run(["bash", "-n", str(AM / "run_wacwm_look_v2.sh")]).returncode == 0
          and "gen_wacwm_v4.py" in [l for l in r4.split("\n") if l.startswith("GEN=")][0]
          and '[ -z "${WA_CONFIG:-}" ]' not in am_line, (names ^ want, am_line))


def t2():
    c4 = json.load(open(AM / "wacwm_cfg_v4.json"))
    lk = (AM / "run_wacwm_look_v2.sh").read_text()
    check("2 wacwm_cfg_v4.json has +z light_dir [0.0, 5.0, 3.5], light_fov 100.0, cup_x [-0.81, -0.71], draw_planes 0; look_v2 starts with 0,5,3.5 and 0,5,2.5",
          c4["light_dir"] == [0.0, 5.0, 3.5] and c4["light_fov"] == 100.0 and c4["cup_x"] == [-0.81, -0.71] and c4["draw_planes"] == 0
          and "0,5,3.5 0,5,2.5" in lk and "run_gen_wacwm_v4.sh" in lk, c4)


def t3():
    # Superlinear curve matching host2's observation: fill(1.0) ~ 0.242, d(ln fill)/d(ln scale) = 1.65 > 1, plus cup-x sensitivity
    orig_probe = M.probe

    def steep_probe(img):
        x = FAKE.cup_pose[0]
        f = 0.242 * ((FAKE.rows_cur / 105.0) ** 1.65) * (1.0 + 0.25 * (x + 0.76))
        return {"fill": float(f)}

    cfg_in = TD / "in_cfg.json"
    cfg_in.write_text(json.dumps({"settle": 2, "cup_x": [-0.81, -0.71], "draw_planes": 0, "light_dir": [0.0, 5.0, 3.5], "light_fov": 100.0}))
    M.probe = steep_probe
    try:
        # v3 oscillates in 6 rounds because exponent 1.65 > 1 with un-damped scale *= target / f
        FakePyflex.inits = 0
        rc3 = ORIG_V3_TUNE(types.SimpleNamespace(out=str(TD / "tf_v3"), config=str(cfg_in), per=6, rounds=6, tol=0.02))
        j3 = json.load(open(TD / "tf_v3" / "tune_fill.json"))
        check("3 v3 tune_fill oscillates and fails in 6 rounds on the steep curve (reproduces host2's failure)", rc3 == 3 and j3["passed"] is False, j3["rounds"])

        # v4 converges with fixed cup positions and damped + bracketed secant
        FakePyflex.inits = 0
        FAKE.pos_log = []
        rc4 = V4.tune_fill_v4(types.SimpleNamespace(out=str(TD / "tf_v4"), config=str(cfg_in), per=6, rounds=10, tol=0.02))
        j4 = json.load(open(TD / "tf_v4" / "tune_fill.json"))
        cf4 = json.load(open(TD / "tf_v4" / "cfg_fill.json"))
        n_rnd = len(j4["rounds"])
        chunks = [FAKE.pos_log[k * 6: (k + 1) * 6] for k in range(n_rnd)]
        check("3 v4 tune_fill_v4 converges (rc 0, passed, <= 7 rounds), uses identical cup positions every round, and preserves all cfg keys in cfg_fill.json",
              rc4 == 0 and j4["passed"] is True and n_rnd <= 7 and all(c == chunks[0] for c in chunks)
              and abs(j4["rounds"][-1]["ratio_to_target"] - 1.0) <= 0.02
              and cf4["light_dir"] == [0.0, 5.0, 3.5] and cf4["cup_x"] == [-0.81, -0.71] and cf4["rows_scale"] == j4["rows_scale"] and FakePyflex.inits == 1,
              (rc4, n_rnd, j4["rounds"]))
    finally:
        M.probe = orig_probe

    # quantization guard unit check
    ns = V4.next_scale(1.50, 0.39, 0.3999, (1.50, 0.39), (1.502, 0.41), 105.0, {158: (1.50, 0.39)})
    check("3 quantization guard nudges by +1 row when secant quantizes to an already-seen row, and returns None when adjacent rows are both seen",
          ns is not None and int(round(105.0 * ns)) == 159
          and V4.next_scale(1.50, 0.39, 0.3999, (1.50, 0.39), (1.514, 0.41), 105.0, {158: (1.50, 0.39), 159: (1.514, 0.41)}) is None, ns)


def t4():
    am_f = TD / "am_colors.json"
    am_f.write_text(json.dumps({"water_color": [0.48, 0.75, 0.93], "table_color": [0.94, 0.94, 0.93]}))
    partial_cfg = TD / "partial.json"
    partial_cfg.write_text(json.dumps({"cup_x": [-0.81, -0.71], "light_dir": [0.0, 5.0, 3.5]}))
    override_cfg = TD / "override.json"
    override_cfg.write_text(json.dumps({"cup_x": [-0.81, -0.71], "water_color": [0.50, 0.70, 0.90]}))
    os.environ["AM_COLORS"] = str(am_f)
    try:
        m1 = V4.load_cfg_v4(str(partial_cfg))
        m2 = V4.load_cfg_v4(str(override_cfg))
    finally:
        os.environ.pop("AM_COLORS", None)
    check("4 load_cfg_v4 merges AM_COLORS underneath --config without dropping either, and explicit --config keys override AM_COLORS",
          m1["water_color"] == [0.48, 0.75, 0.93] and m1["table_color"] == [0.94, 0.94, 0.93] and m1["light_dir"] == [0.0, 5.0, 3.5] and m1["cup_x"] == [-0.81, -0.71]
          and m2["water_color"] == [0.50, 0.70, 0.90] and m2["table_color"] == [0.94, 0.94, 0.93], (m1, m2))

    # colors_v4 --tune writes both colors_cfg.json (2 keys) and cfg_colors.json (full merged config), checks all 7 regions
    start_cfg = TD / "c_in.json"
    start_cfg.write_text(json.dumps({"settle": 2, "cup_x": [-0.81, -0.71], "draw_planes": 0, "light_dir": [0.0, 5.0, 3.5], "light_fov": 100.0,
                                     "water_color": [0.30, 0.50, 0.70], "table_color": [0.85, 0.85, 0.85]}))
    FakePyflex.inits = 0
    rc = V4.colors_v4(types.SimpleNamespace(out=str(TD / "col"), config=str(start_cfg), tune=True))
    cj = json.load(open(TD / "col" / "colors.json"))
    cc2 = json.load(open(TD / "col" / "colors_cfg.json"))
    ccf = json.load(open(TD / "col" / "cfg_colors.json"))
    check("4 colors_v4 --tune converges in <= 3 rounds, checks all 7 regions, writes colors_cfg.json (2 keys) and full cfg_colors.json (preserving light_dir & cup_x), init once",
          rc == 0 and cj["passed"] is True and set(cj["rounds"][-1]["ours"]) == set(V4.ALL_REGIONS)
          and set(cc2) == {"water_color", "table_color"} and ccf["light_dir"] == [0.0, 5.0, 3.5] and ccf["cup_x"] == [-0.81, -0.71]
          and ccf["water_color"] == cc2["water_color"] and FakePyflex.inits == 1, (cj["passed"], set(ccf)))


try:
    for t in (t1, t2, t3, t4):
        t()
except Exception as e:  # noqa: BLE001
    import traceback
    check("test raised", False, f"{type(e).__name__}: {e} {traceback.format_exc()[-700:]}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
