"""Test of wacwm_env.py, wacwm_measure.py, gen_wacwm.py and run_gen_wacwm.sh (design 20261209_water_acwm_match 2-8, 12-17; Coder0 2026-12-09). CPU, dino_wm env (pybullet DIRECT is real), no GPU, no pyflex:
a fake pyflex draws the particles, the cup's and the box's wires. No result value is printed (flags only).
  1 SHA256SUMS_gen_wacwm files; bash -n; wacwm_fill98.json (98 values) and wacwm_acwm_c.json (20 episodes, colours)
  2 amounts: rows and particles per amount, the 2 % rule of V-amount for the eleven test amounts, scene_params (two blocks, partial layer, dims, a zero block), counts sum to the particles
  3 actions: pose_steps cumulates the ACWM actions (angle, height), interpolates S steps, rejects actions with x or z; the cup's angle sent to the solver equals the cumulated action
  4 splits and seeds: counts, one/range paired (same action rows, same cup positions), amounts paired over test splits, range amounts are the 98 fill values / fill_1x in the order of default_rng(0),
    train rows 900 + decoder rows 80 of the intact 980 (60-79 broken excluded), seeds distinct
  5 measures: probe on a synthetic frame, hsv_mask, c_values, water_mask
  6 pyflex.init once in generate, smoke, calibrate and bench (the fake raises at a second init)
  7 smoke: checks.json keys (V-amount V-mask with corr_hsv V-count V-cup V-cam V-color V-pos V-action, overflow medians, far_amount), frames saved
  8 generate with claims: mp4 + json per episode, claim files, status, merge -> metadata.pt (actions float32 (T, 4), keys of the record), resume skips finished episodes, clean_claims
  9 calibrate and bench write their json; write_scene writes the keys of the sealed reader and never overwrites
  10 run_gen_wacwm.sh calls gen_wacwm.py
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/water_sim/acwm_match/tests/test_gen_wacwm.py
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
TD = Path(tempfile.mkdtemp(prefix="gen_wacwm_", dir=os.environ.get("TMPDIR") or None))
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


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_gen_wacwm"], cwd=AM, capture_output=True, text=True)
    check("1 SHA256SUMS_gen_wacwm", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(AM / "SHA256SUMS_gen_wacwm") if l.strip()}
    want = {"wacwm_env.py", "wacwm_measure.py", "gen_wacwm.py", "run_gen_wacwm.sh", "wacwm_fill98.json", "wacwm_acwm_c.json", "tests/test_gen_wacwm.py", "README_gen_wacwm.md"}
    check("1 file list; bash -n", names == want and subprocess.run(["bash", "-n", str(AM / "run_gen_wacwm.sh")]).returncode == 0, names ^ want)
    f = json.load(open(AM / "wacwm_fill98.json"))
    c = json.load(open(AM / "wacwm_acwm_c.json"))
    check("1 98 fill values (0.37-0.62), 20 ACWM episodes with 300 x 4 actions, colours of three regions", len(f["values"]) == 98 and 0.37 <= min(f["values"]) and max(f["values"]) <= 0.62 and len(c["episodes"]) == 20
          and np.array(c["episodes"][0]["actions"]).shape == (300, 4) and set(c["colors"]) >= {"background", "table", "water"})


def new_env(cfg=None):
    FakePyflex.inits = 0
    return E.WaterACWMEnv(cfg or CFG)


def t2():
    n1 = E.n_particles(CFG, 1.0)
    dev = {n: E.n_particles(CFG, a) / (a * n1) for n, a in G.TEST_AMOUNTS.items()}
    check("2 every test amount's particles within 2 % of amount x n(1.0)", all(abs(v - 1) <= 0.02 for v in dev.values()), dev)
    check("2 test amounts: eleven names a<100 x amount>, the names of design 16", list(G.TEST_AMOUNTS) == ["a050", "a069", "a075", "a100", "a125", "a147", "a200", "a203", "a225", "a250", "a300"]
          and all(G.name_of(a) == n for n, a in G.TEST_AMOUNTS.items()))
    rows = E.rows_of(CFG, 1.0)
    sp = E.scene_params(CFG, rows, -0.65, 0.1)
    full, kz = divmod(rows, 12)
    check("2 scene_params: 15 numbers, block 0 = (12, full, 12) layers, block 1 = (12, 1, kz) one layer above, draw_mesh, viscosity, cohesion", len(sp) == 15 and sp[3] == 12 and sp[4] == full and sp[5] == 12
          and (sp[9], sp[10], sp[11]) == (12, 1, kz) and abs(sp[7] - (sp[1] + full * 0.055)) < 1e-5 and sp[12] == 1 and abs(sp[13] - 0.2) < 1e-6 and abs(sp[14] - 0.02) < 1e-6, sp)
    sp0 = E.scene_params(CFG, 12 * 9, -0.65, 0.1)
    check("2 no partial row: block 1 has dims (0, 0, 0)", tuple(sp0[9:12]) == (0, 0, 0))
    env = new_env()
    img, cnt, px = env.frame0(rows, -0.65, 0.0)
    check("2 frame 0: in cup + in box + outside + lost = the particles, the box is empty", sum(cnt) == E.n_particles(CFG, 1.0) == env.n_water and cnt[1] == 0 and px > 300, cnt)
    # an overfilled cup puts particles outside (above the rim)
    img, cnt3, _ = env.frame0(E.rows_of(CFG, 3.0), -0.65, 0.0)
    check("2 3.0x in the fake (no physics): particles above the rim are outside; the sum holds", sum(cnt3) == E.n_particles(CFG, 3.0) and cnt3[2] > 0, cnt3)
    try:
        E.scene_params(CFG, 5, -0.65, 0.0)
        raised = False
    except ValueError:
        raised = True
    check("2 less than one layer raises", raised)


def t3():
    a = np.zeros((300, 4), np.float32)
    a[10:100, 3] = -0.02
    a[50:60, 1] = 0.01
    ys, th, y_f, th_f = E.pose_steps(a, 4, 300)
    check("3 pose_steps: length (n - 1) S + 1", len(ys) == 299 * 4 + 1, len(ys))
    check("3 frame values are the cumulated actions (angle at frame 100, height at frame 60, 0 at frame 0)", abs(th_f[100] - (-0.02 * 90)) < 1e-6 and abs(y_f[60] - (E.Y_CUP + 0.1)) < 1e-6 and th_f[0] == 0.0,
          (th_f[100], y_f[60], th_f[0]))
    check("3 interpolation: step 2 of frame 10 is halfway; the value at step 4 f equals frame f", abs(th[10 * 4 + 2] - (th_f[10] + 0.5 * (th_f[11] - th_f[10]))) < 1e-9 and np.allclose(th[::4], th_f))
    check("3 S = 1 and S = 2 give the same frame values", np.allclose(E.pose_steps(a, 1, 300)[1], th_f) and np.allclose(E.pose_steps(a, 2, 300)[1][::2], th_f))
    b = a.copy()
    b[5, 0] = 0.01
    try:
        E.pose_steps(b, 4, 300)
        raised = False
    except ValueError:
        raised = True
    check("3 an action with x or z is refused", raised)
    env = new_env()
    cfg = dict(CFG, settle=2)
    env.cfg = cfg
    fr, rec = env.episode(E.rows_of(cfg, 1.0), -0.65, 0.0, a, n_frames=40)
    cum = np.degrees(np.concatenate([[0.0], np.cumsum(a[:39, 3])]))
    check("3 episode: 40 frames, the angle sent to the solver is the cumulated action within 1 degree, counts sum every frame",
          fr.shape == (40, 360, 360, 3) and np.abs(np.array(rec["cup_angle_deg"]) - cum).max() <= 1.0
          and (np.array([rec["particles_in_cup"], rec["particles_in_box"], rec["particles_outside"], rec["particles_lost"]]).sum(0) == rec["n_particles"]).all(), np.abs(np.array(rec["cup_angle_deg"]) - cum).max())


def t4():
    num = G.counts()
    check("4 counts: one/range 900, eleven test splits of 50, eleven decoder splits of 80", num["one_train"] == num["range_train"] == 900 and sum(1 for k in num if k.endswith("_test")) == 11
          and all(v == 50 for k, v in num.items() if k.endswith("_test")) and all(v == 80 for k, v in num.items() if k.endswith("_dec")) and len(num) == 24)
    tr, dec = G.train_rows()
    check("4 train rows 900 + decoder rows 80, disjoint, none of 60-79, all < 1000", len(tr) == 900 and len(dec) == 80 and not set(tr) & set(dec) and not (set(tr) | set(dec)) & set(range(60, 80)) and max(max(tr), max(dec)) < 1000)
    s1, s2 = G.spec(CFG, "one_train", 7), G.spec(CFG, "range_train", 7)
    check("4 one and range are paired: same action row, same cup position, same seed; the amounts differ (1.0 and the range value)", s1["orig_index"] == s2["orig_index"] and s1["x"] == s2["x"] and s1["z"] == s2["z"]
          and s1["seed"] == s2["seed"] and s1["amount"] == 1.0 and s2["amount"] != 1.0 and np.array_equal(s1["actions"], s2["actions"]))
    a, b = G.spec(CFG, "a100_test", 3), G.spec(CFG, "a300_test", 3)
    check("4 test splits are paired over the amounts: same action row (ind_test 3), same cup position", a["orig_index"] == b["orig_index"] == 3 and a["orig_split"] == "ind_test" and a["x"] == b["x"] and a["z"] == b["z"] and a["rows"] < b["rows"])
    d = G.spec(CFG, "a100_dec", 5)
    check("4 decoder rows come from the leftover ind_train rows", d["orig_split"] == "ind_train" and d["orig_index"] == int(dec[5]))
    ra = G.range_amounts(CFG)
    v = np.array(json.load(open(AM / "wacwm_fill98.json"))["values"])
    order = np.random.default_rng(0).permutation(98)
    check("4 range amounts: the 98 fill values / fill_1x turned round in the order of default_rng(0).permutation(98)", len(ra) == 900 and np.allclose(ra[:98], v[order] / CFG["fill_1x"]) and np.allclose(ra[98:196], ra[:98]))
    check("4 cup positions inside the example's ranges; seeds distinct over splits and indices", all(CFG["cup_x"][0] <= G.spec(CFG, "one_train", i)["x"] <= CFG["cup_x"][1] and CFG["cup_z"][0] <= G.spec(CFG, "one_train", i)["z"] <= CFG["cup_z"][1] for i in range(30))
          and len({G.seed_of(k, i) for k in ("train", "test", "dec") for i in range(900)}) == 2700)
    check("4 split_info rejects unknown names", all(_raises(lambda s=s: G.split_info(s)) for s in ("a999_test", "a100_val", "foo")))


def _raises(f):
    try:
        f()
    except BaseException:                                    # SystemExit too
        return True
    return False


def t5():
    f = np.zeros((360, 360, 3), np.uint8)
    f[:] = 255
    f[100:160, 80:140] = (106, 168, 218)
    f[40, 70:150] = (190, 190, 190)
    f[40:165, 70] = (190, 190, 190)
    f[40:165, 150] = (190, 190, 190)
    p = M.probe(f)
    check("5 probe on a synthetic frame: water bbox, top line 40, cup columns 70 / 150, fill = height / (top to bottom + 6)", p is not None and p["top"] == 40 and p["left"] == 70 and p["right"] == 150 and p["water_h"] == 59
          and abs(p["fill"] - 59 / (159 + 6 - 40)) < 1e-9 and p["outside_share"] == 0.0, p)
    check("5 water_mask: B - R > 40 and B - G > 5; hsv_mask agrees on the water colour and rejects white and gray", M.water_mask(f).sum() == 3600 and M.hsv_mask(f).sum() == 3600 and not M.water_mask(np.full((4, 4, 3), 200, np.uint8)).any())
    c1, c2 = G.c_values([100, 100, 120, 200, 200], [0, 10, 40, 90, 100])
    check("5 c_values: C1 = first frame at half of the last band value, C2 = last / first water pixels", c1 == 3 and abs(c2 - 2.0) < 1e-9)
    check("5 the band is the 224 screen x 87-193, y 140-187 scaled to 360", M.BAND == (140, 310, 225, 301), M.BAND)


def args(**kw):
    d = dict(out=str(TD / "out"), config=None, claim=False, name="t", per=2, n_pos=3, splits="", n=0, S=[1, 2], bench=False, tune=False)
    d.update(kw)
    return types.SimpleNamespace(**d)


def small():
    """short episodes for the end-to-end tests: 12 frames, 2 settle steps"""
    E.N_FRAMES = 12


def t6_9():
    small()
    cfgp = TD / "cfg.json"
    cfgp.write_text(json.dumps({"settle": 2, "S": 2}))
    # smoke
    FakePyflex.inits = 0
    o = TD / "smoke"
    G.smoke(args(out=str(o), config=str(cfgp), per=2, n_pos=3))
    j = json.load(open(o / "checks.json"))
    check("6 smoke: pyflex.init once (the fake raises at the second)", FakePyflex.inits == 1)
    keys = {"V-amount", "V-mask", "V-count", "V-cup", "V-cam", "V-color", "V-pos", "V-action", "far_amount", "full_episodes", "amounts"}
    check("7 smoke: checks.json keys, eleven amounts with overflow medians, V-mask with corr_hsv, the far amount is chosen from the three candidates by the 0.10 rule",
          keys <= set(j) and len(j["amounts"]) == 11 and "corr_hsv" in j["V-mask"] and set(j["far_amount"]["overflow_median"]) == {"a300", "a250", "a225"} and "chosen" in j["far_amount"], sorted(set(j)))
    check("7 smoke: V-amount passes (the particle counts do not depend on the fake), V-count passes, frames saved", j["V-amount"]["passed"] and j["V-count"]["passed"] and (o / "frame0_a100.png").exists()
          and (o / "a100_f000.png").exists())
    check("7 smoke refuses to write twice", _raises(lambda: G.smoke(args(out=str(o), config=str(cfgp)))))
    # calibrate and bench (a new process would init again: the fake is reset)
    for what, fn in (("calibrate", lambda a: G.calibrate(a)), ("bench", lambda a: G.bench(a))):
        FakePyflex.inits = 0
        oo = TD / what
        fn(args(out=str(oo), config=str(cfgp), n=2, per=1, S=[1, 2]))
        check(f"6 {what}: pyflex.init once", FakePyflex.inits == 1)
    c = json.load(open(TD / "calibrate" / "calibrate.json"))
    check("9 calibrate: C1/C2/C3 per S, chosen_S in the candidates, the ACWM medians, the gap", set(c["S"]) == {"1", "2"} and c["chosen_S"] in (1, 2) and "C1_median" in c["acwm"] and "C1_gap_frames_to_acwm" in c, sorted(c))
    b = json.load(open(TD / "bench" / "bench.json"))
    check("9 bench: three amounts, episodes 24 splits = 3,230, hours with 1-3 workers", set(b) >= {"a100", "a225", "a300", "hours_one_worker", "hours_with_workers"} and b["episodes"] == 2 * 900 + 11 * 50 + 11 * 80, b["episodes"])
    # generate with claims
    FakePyflex.inits = 0
    out = TD / "data"
    a = args(out=str(out), config=str(cfgp), claim=True, name="w1", splits="one_train,a100_test", n=2)
    num = {s: 2 for s in a.splits.split(",")}
    G.generate(a, a.splits.split(","), num)
    check("6 generate: pyflex.init once", FakePyflex.inits == 1)
    d = out / "one_train"
    check("8 mp4 and json per episode, claim files, status", all((d / f"episode_{i:05d}.mp4").exists() and (d / ".meta" / f"episode_{i:05d}.json").exists() for i in range(2)) and len(list((out / ".claim").iterdir())) == 4
          and G.G.status(str(out), a.splits.split(","), num) == {"one_train": {"asked": 2, "made": 2}, "a100_test": {"asked": 2, "made": 2}})
    r = json.load(open(d / ".meta" / "episode_00001.json"))
    need = {"video_path", "actions", "length", "seed", "amount", "rows", "n_particles", "cup_x", "cup_z", "orig_split", "orig_index", "solver_steps_per_frame", "overflow_frame0", "particles_in_cup", "particles_in_box",
            "particles_outside", "particles_lost", "water_px", "band_px", "cup_angle_deg", "code_sha256", "fps"}
    check("8 the record's keys; length 12, 12 per-frame values, overflow in [0, 1], amount 1.0", need <= set(r) and r["length"] == 12 and len(r["particles_in_cup"]) == 12 and 0 <= r["overflow_frame0"] <= 1 and r["amount"] == 1.0, need - set(r))
    chk = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,nb_frames,r_frame_rate", "-of", "csv=p=0", str(d / "episode_00000.mp4")], capture_output=True, text=True).stdout.strip()
    check("8 the video is 360 x 360, 12 frames, 10 fps", chk.startswith("h264") is False and chk.split(",")[:2] == ["360", "360"] and chk.split(",")[2] == "10/1" and chk.split(",")[3] == "12", chk)
    m = G.merge(str(out), a.splits.split(","))
    meta = torch.load(out / "one_train" / "metadata.pt", weights_only=False)
    check("8 merge: metadata.pt 2 episodes, actions float32 tensors (300, 4)", m == {"one_train": 2, "a100_test": 2} and len(meta) == 2 and meta[0]["actions"].dtype == torch.float32 and tuple(meta[0]["actions"].shape) == (300, 4))
    t0 = os.path.getmtime(d / "episode_00000.mp4")
    FakePyflex.inits = 0
    G.generate(args(out=str(out), config=str(cfgp), claim=False, splits=a.splits, n=2), a.splits.split(","), num)
    check("8 resume: finished episodes are skipped", os.path.getmtime(d / "episode_00000.mp4") == t0)
    os.remove(d / "episode_00001.mp4")
    check("8 clean_claims removes the claim of an unfinished episode", G.G.clean_claims(str(out), a.splits.split(","), num) == 1)
    # write_scene
    cfgfile = TD / "cfgsc.json"
    cfgfile.write_text(json.dumps({"settle": 2, "S": 2}))
    sc = TD / "scene"
    sc.mkdir()
    G.write_scene(types.SimpleNamespace(out=str(sc), config=str(cfgfile), calibrate_file=str(TD / "calibrate" / "calibrate.json"), smoke_checks=str(o / "checks.json")))
    s = json.load(open(sc / "chosen_scene.json"))
    want = {"solver_steps_per_frame", "viscosity", "far_amount", "C1_median_ours", "C1_median_acwm", "config_sha256", "smoke_overflow_median", "smoke_checks_sha256", "range_bounds", "range_gate_amounts", "fill_fraction_1x"}
    check("9 chosen_scene.json: the keys of the sealed reader (Analyst); range bounds = the 98 values / fill_1x; gate amounts a100, a147; smoke overflow medians of a200 a225 a250 a300",
          want <= set(s) and s["range_gate_amounts"] == ["a100", "a147"] and set(s["smoke_overflow_median"]) == {"a200", "a225", "a250", "a300"} and abs(s["range_bounds"][0] - 0.3719 / 0.3999) < 1e-3
          and s["fill_fraction_1x"] == 0.3999 and s["smoke_checks_sha256"] == G.sha256(o / "checks.json"), want - set(s))
    check("9 write_scene never overwrites", _raises(lambda: G.write_scene(types.SimpleNamespace(out=str(sc), config=str(cfgfile), calibrate_file=str(TD / "calibrate" / "calibrate.json"), smoke_checks=str(o / "checks.json")))))


def t10():
    t = (AM / "run_gen_wacwm.sh").read_text()
    lines = [l for l in t.split("\n") if "$GEN" in l and not l.startswith("#")]
    check("10 the runner's generator is gen_wacwm.py (GEN variable), used by every mode", "gen_wacwm.py" in [l for l in t.split("\n") if l.startswith("GEN=")][0] and len(lines) >= 8)


try:
    for t in (t1, t2, t3, t4, t5, t6_9, t10):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            import traceback
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e} {traceback.format_exc()[-700:]}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
