"""CPU test of the water_sim generator: real pybullet (DIRECT) and geometry, a stand-in pyflex (no FleX, no GPU; Coder1 2026-12-08).
usage: PYTHONPATH=<pybullet dep> python test_water_gen.py   (torch for merge_meta; FFMPEG or ffmpeg)"""
import json
import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
FAILS, N = [], [0]


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-400:]})" if not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


class Stub(types.ModuleType):
    def __init__(self):
        super().__init__("pyflex")
        self.shapes, self.steps, self.states = 0, 0, None

    def set_screenWidth(self, w): self.w = w
    def set_screenHeight(self, h): pass
    def init(self, headless): assert headless is True

    def set_scene(self, idx, sp):
        assert idx == 17 and sp.shape == (15,)
        self.shapes, blocks = 0, []
        for o in (0, 6):
            lo, d = sp[o:o + 3], sp[o + 3:o + 6].astype(int)
            g = np.stack(np.meshgrid(*[np.arange(k) for k in d], indexing="ij"), -1).reshape(-1, 3)
            blocks.append(lo + g * 0.055)
        self.pos = np.concatenate(blocks).astype(np.float32)

    def set_fluid_color(self, c): assert c.shape == (4,)
    def set_color(self, c): assert c.shape == (4,)

    def add_mesh(self, s, scaling, hide, color, tr, rot, tex):
        assert os.path.isfile(s)
        self.shapes += 1

    def add_box(self, half, c, q, hide, color): self.shapes += 1
    def set_hideShapes(self, h): assert len(h) == self.shapes == 35
    def set_camPos(self, c): pass
    def set_camAngle(self, c): pass

    def set_shape_states(self, st):
        assert st.shape == (35, 14) and st.dtype == np.float32 and np.isfinite(st).all()
        self.states = st

    def step(self): self.steps += 1
    def render(self): return np.tile(np.array([135.0, 206.0, 250.0, 255.0], np.float32), self.w * self.w)
    def get_positions(self): return np.concatenate([self.pos, np.ones((len(self.pos), 1), np.float32)], 1).ravel()


stub = Stub()
sys.modules["pyflex"] = stub
import water_env as W  # noqa: E402
import gen_dataset as G  # noqa: E402
import check_water as C  # noqa: E402

# 1 the trajectory
trs = [W.trajectory(s) for s in range(200)]
xs, zs, angs = (np.stack([t[k] for t in trs]) for k in range(3))
check("1 length (65 frames) and still until the start", angs.shape == (200, 257) and np.all(angs[:, : 4 * 4 + 1] == 0), angs.shape)
check("1 per solver step: |dx|, |dz| <= 0.01, tilt <= 0.8 deg; ranges", np.abs(np.diff(xs)).max() <= 0.01 + 1e-9 and np.abs(np.diff(zs)).max() <= 0.01 + 1e-9
      and np.abs(np.diff(angs)).max() <= 0.8 + 1e-9 and xs.min() >= -0.80 and xs.max() <= -0.65 and angs.min() >= 0 and angs.max() <= 125)
f45 = angs[:, 45 * 4]
first85 = np.array([np.argmax(x >= 85) / 4 for x in angs])
check("1 85 deg (0.5x spills) is reached in raw frames 20-60 in every of 200 seeds", (angs[:, 240] >= 85).all() and first85.min() >= 20 and first85.max() <= 60, (first85.min(), first85.max()))
long = W.trajectory(7, 276)
short = W.trajectory(7)
check("1 the long episode starts with the short one and keeps the tilt near the target", np.array_equal(long[2][:257], short[2]) and np.array_equal(long[0][:257], short[0])
      and abs(np.median(long[2][400:]) - np.median(long[2][300:400])) < 8 and long[2][400:].min() > 85, (long[2][400:].min(), long[2][400:].max()))
a = W.actions_of(*short)
check("1 actions (64, 3): sum of d_theta = last angle", a.shape == (64, 3) and np.isclose(a[:, 2].sum(), np.deg2rad(short[2][-1]), atol=1e-5) and a.dtype == np.float32)

# 2 geometry: the pivot is fixed in the cup; the cup never enters the catching box; the particles start inside the cup
for deg in (0.0, 60.0, 120.0):
    c = W.cup_centre(-0.65, 0.1, deg)
    check(f"2 pivot H/8 above the centre at {deg:.0f} deg", np.allclose(c + W.rot(deg) @ [0, 0.275, 0], [-0.65, 3.0, 0.1]), c)
catch = W.catch_boxes()[0]
over = 0
for x in W.LIM_X:
    for deg in np.linspace(0, 125, 126):
        for half, c, q in W.cup_boxes(x, 0.0, deg)[0]:
            g = np.stack(np.meshgrid(*[np.linspace(-1, 1, 9)] * 3, indexing="ij"), -1).reshape(-1, 3) * half
            pts = g @ W.rot(deg).T + c
            for h2, c2, _ in catch:
                over += int(np.sum(np.all(np.abs(pts - c2) < h2 - 1e-9, 1)))
check("2 the pouring cup never enters the catching box (x limits, 0-125 deg)", over == 0, over)
low = min((np.array([[sx, sy, 0] for sx in (-1, 1) for sy in (-1, 1)]) * [h[0], h[1], 0] @ W.rot(d).T + c)[:, 1].min()
          for d in np.linspace(0, 125, 126) for h, c, _ in W.cup_boxes(-0.72, 0.0, d)[0])
check("2 the cup stays above the table", low > W.TABLE_H + 0.02, low)
env = W.WaterPourEnv()
for amt, layers in W.AMOUNT_LAYERS.items():
    env.reset(layers, -0.68, 0.05)
    n = W.LAYER ** 2 * layers
    cnt = W.counts(env.positions(), -0.68, 0.05, 0.0, n)
    check(f"2 {amt}: {n} particles in the cup, {W.N_CATCH} in the box at the start", cnt == (n, 0, 0, 0, 0) and len(env.positions()) == n + W.N_CATCH, cnt)
check("2 the highest water layer is below the rim at 3x", 35 * 0.055 < W.CUP_H - 0.05)
u0, v0, u1, v1 = W.box_region()
check("2 the catching box and the cup's pivot are on the screen", 0 <= u0 < u1 <= 512 and 0 <= v0 < v1 <= 512 and np.all((W.project(np.array([[-0.80, 3.0, 0.0], [-0.80, 3.9, 0.0]])) > 0)),
      (u0, v0, u1, v1, W.project(np.array([[-0.80, 3.83, 0.0]]))))

# the spout (top right edge of the cup) stays inside the box's x range over the whole tilt
spout = [(W.cup_centre(x, 0.0, d) + W.rot(d) @ [W.CUP_SIZE[0] / 2, W.CUP_H / 2, 0])[0] for x in W.LIM_X for d in np.linspace(30, 125, 96)]
check("2 the spout is between -0.45 and 0.25 from 30 to 125 deg", min(spout) > -0.45 and max(spout) < 0.25, (min(spout), max(spout)))

# the pouring cup stays on the screen over the whole tilt (v2 camera) and the cup mask is the projected outline
uv = np.concatenate([np.array(W.cup_outline(x, z, d)) for x in W.LIM_X for z in W.LIM_Z for d in np.linspace(0, 125, 51)])
check("2 the pouring cup is on the screen at every pose", uv.min() >= 0 and uv.max() <= 512, (uv.min(0), uv.max(0)))
img = np.zeros((512, 512, 3), np.uint8)
cu, cv = W.project(W.cup_centre(-0.7, 0.0, 60.0)[None])[0].astype(int)
bu0, bv0, bu1, bv1 = W.box_region()
img[cv - 2:cv + 2, cu - 2:cu + 2] = img[bv1 - 6:bv1 - 2, bu1 - 6:bu1 - 2] = (135, 206, 250)
check("2 mask counts: 16 pixels in the cup, 16 in the box", W.mask_counts(img, -0.7, 0.0, 60.0) == (32, 16, 16), W.mask_counts(img, -0.7, 0.0, 60.0))

# V-pour per episode and V-mask of design 22 on made records
def made(n_pour, got, spill, px):
    f = lambda v: [v] * 65  # noqa: E731
    return dict(n_pour=n_pour, poured=f(got), spilled=f(spill), in_air=f(0), box_out=f(0), water_px=[px + t for t in range(65)], box_px=list(range(65)),
                cup_px=list(range(65)), in_cup=list(range(65)))


r = C.check_amount([made(1000, 300, 10, 500)] * 9 + [made(1000, 300, 60, 500)])
check("2 V-pour lines: 9 of 10 dry -> 0.9, one over 5 %", r["line1_share"] == 1.0 and abs(r["line2_share"] - 0.9) < 1e-9, r)

# v5: the validity check
base = np.array([[0.0, 1.3, 0.0], [-0.7, 3.0, 0.1]], np.float32)


def with_one(xyz):
    return np.concatenate([base, np.array([xyz], np.float32)])


check("v5 water sliding on the floor far from the table is valid", not W.invalid(with_one([25.0, 0.01, -11.0])) and not W.invalid(with_one([-199.0, 0.01, 199.0])))
check("v5 NaN, inf, higher than 20, |x| or |z| >= 200 are invalid", all(W.invalid(with_one(p)) for p in ([np.nan, 1, 0], [0, np.inf, 0], [0, 20.5, 0], [200.0, 0.01, 0],
      [0, 0.01, -200.0])))
env = W.WaterPourEnv()
real_pos = stub.get_positions
for far, want in ((25.0, ""), (300.0, "unstable at frame 0")):
    stub.get_positions = lambda far=far: np.concatenate([np.concatenate([stub.pos[:-1], np.array([[far, 0.01, 0.0]], np.float32)]),
                                                         np.ones((len(stub.pos), 1), np.float32)], 1).ravel()
    info = env.episode("a050", 3, n_frames=3)[2]
    check(f"v5 an episode with a particle at x = {far:.0f}: fail = {want!r}", info["fail"] == want, info["fail"])
stub.get_positions = real_pos

# 3 generation, merge, check
with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR") or None) as td:
    G.main([td + "/data", "--splits", "a050_dec,a100_dec", "--n", "2"])
    G.main([td + "/data", "--splits", "a050_dec,a100_dec", "--n", "2"])  # a second run skips everything
    log = [json.loads(x) for x in open(td + "/data/gen_log_0.jsonl")]
    check("3 four episodes, none made twice", len(log) == 4)
    m = json.load(open(td + "/data/a100_dec/.meta/episode_00001.json"))
    check("3 meta", m["video_path"] == "episode_00001.mp4" and len(m["actions"]) == 64 and m["length"] == 65 and m["amount"] == 1.0 and m["n_particles"] == 2028 + 3125
          and len(m["water_px"]) == 65 and m["seed"] == 20_000_000 + 2_000_000 + 700_000 + 1, {k: m[k] for k in ("amount", "n_particles", "seed")})
    check("3 test splits are 276 frames", G.split_info("a200_test")[3] == 276 and G.split_info("a100_train")[3] == 65)
    sizes = G.SIZES_S
    check("3 version S: 900 + 300 + 300 train, 50 test and 150 dec per amount", (sizes["a100_train"], sizes["a075_train"], sizes["a150_train"]) == (900, 300, 300)
          and sum(v for k, v in sizes.items() if k.endswith("test")) == 350 and sum(v for k, v in sizes.items() if k.endswith("dec")) == 1050)
    seeds = [G.split_info(s)[2] + i for s in sizes for i in (0, 1799)]
    check("3 seed ranges of the splits do not overlap", len(set(seeds)) == len(seeds))
    t = G.tasks_of(["a050_dec", "a100_dec"], {"a050_dec": 3, "a100_dec": 3}, 1, 2)
    check("3 worker 1 of 2 takes the odd episodes", t == [("a050_dec", 1), ("a100_dec", 1)], t)
    r = subprocess.run([sys.executable, str(HERE.parent / "merge_meta.py"), td + "/data"], capture_output=True, text=True)
    import torch
    md = torch.load(td + "/data/a100_dec/metadata.pt", weights_only=True) if r.returncode == 0 else []
    check("3 merge_meta -> metadata.pt readable with weights_only", len(md) == 2 and md[0]["actions"].shape == (64, 3), r.stderr[-300:])
    C.main([td + "/data", td + "/check"])
    res = json.load(open(td + "/check/check.json"))
    check("3 check_water: two amounts, view sheets", set(res["per_amount"]) == {"a050", "a100"} and "V_mask_total" in res["verdict"] and "line2_share" in res["per_amount"]["a100"] and os.path.exists(td + "/check/view_a100.png"), res.get("verdict"))
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
raise SystemExit(1 if FAILS else 0)
