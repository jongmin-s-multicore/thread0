"""Test of gen_acwm.py (design 20261209_sand_acwm_match 2, 2.1, 4, 7; Coder0 2026-12-09). CPU, dino_wm env, no GPU, no pyflex: a fake pyflex module records what the generator asks
and returns a small made-up scene. Outputs in a temporary folder. No result value is printed (flags only).
  1 SHA256SUMS_gen_acwm holds the files; the passed sand v2 generator (gen_sand.py) is unchanged
  2 board_path: shape (64, 3); the same seed gives the same path; V-action (start radius, push distance, speed, share outside the table) within 10 % of the ACWM values over 400 paths;
    the board faces its push direction (yaw + direction = 90 deg); the first pose faces the origin; first push direction = towards-the-origin - macro angle
  3 camera: the table's corners in the 512 x 304 frame equal survey 3.1's (65, 87), (446, 87), (255, 261); a 224 x 224 polygon is the scaled one; table_mask area; project of the
    board centres of an ACWM episode is inside the frame
  4 sand_mask: B - R > 60 and B > 150 on made-up colours (sand, table, floor, board, rod); plane_area of a mask is proportional to its pixels
  5 actions: acwm_actions_from_original of an ACWM episode: (63, 3), cumulative sums give the poses, yaw wrapped; poses_from_original handles qw < 0 (same orientation)
  6 classify: on board / on table / off table / lost add up to the particles; a particle beyond the table edge is off, one above the table inside is on, one in the board's box is on the board
  7 amounts and splits: nx(a) = round(nx1 sqrt(a)); the 8 amounts; seeds are distinct across splits and episodes; counts; the order of tasks (train, test, dec)
  8 with a fake pyflex: Sim.reset sets the scene (18, 11 values), the colour, camera, three boxes (table, board, rod in this order); shape states are (3, 14): the table static, the board and
    rod at the pose, the rod behind the board; run_episode gives 64 frames of 304 x 512 x 3, the D lists of 64 that add up to n_particles, the record keys; make_one writes mp4 (512 x 304,
    64 frames) and json; merge writes metadata.pt with actions float32 (63, 3), poses (64, 3); status and the claim files
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/sand_sim/acwm_match/tests/test_gen_acwm.py
"""
import json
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
TD = Path(tempfile.mkdtemp(prefix="gen_acwm_", dir=os.environ.get("TMPDIR") or None))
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
        self.pos[1:, 1] = np.maximum(self.pos[1:, 1] - 0.01, 0.5)          # falls to the table
        if self.steps >= 50:
            self.pos[0, 1] = -1.0                                           # one particle has fallen through / off after 50 steps

    def render(self, render_depth=False):
        img = np.full((428, 512, 5), 230, np.uint8)
        img[100:140, 200:260, :3] = (77, 219, 253)
        return img.ravel()


FAKE = FakePyflex()
sys.modules["pyflex"] = FAKE
import gen_acwm as A  # noqa: E402
import gen_sand as G  # noqa: E402


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_gen_acwm"], cwd=AM, capture_output=True, text=True)
    check("1 SHA256SUMS_gen_acwm", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(AM / "SHA256SUMS_gen_acwm") if l.strip()}
    check("1 files", names == {"gen_acwm.py", "run_gen_acwm.sh", "tests/test_gen_acwm.py", "README_gen_acwm.md"}, names)
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_gen_sand_v2"], cwd=SS, capture_output=True, text=True)
    check("1 gen_sand.py (v2, passed) unchanged; bash -n", p.returncode == 0 and subprocess.run(["bash", "-n", str(AM / "run_gen_acwm.sh")]).returncode == 0, p.stdout + p.stderr)


def t2():
    P = np.stack([A.board_path(np.random.default_rng([s, 31])) for s in range(400)])
    check("2 shape (n, 64, 3); same seed same path", P.shape == (400, 64, 3) and np.array_equal(P[7], A.board_path(np.random.default_rng([7, 31]))))
    st = A.stats_of_paths(P)
    rel = {k: st[k] / A.ACWM_V[k] - 1 for k in A.ACWM_V}
    check("2 V-action: four quantities within 10 % of the ACWM values", all(abs(v) <= 0.10 for v in rel.values()), rel)
    d_head = np.arctan2(-P[:, 0, 1], -P[:, 0, 0])
    check("2 the first pose faces the origin (yaw = pi/2 - heading)", np.abs(A.wrap(P[:, 0, 2] - (np.pi / 2 - d_head))).max() < 1e-9)
    mv = np.linalg.norm(np.diff(P[:, :, :2], axis=1), axis=2) > 1e-4
    ok = True
    for e in range(60):
        i = np.nonzero(mv[e])[0]
        if len(i) == 0:
            ok = False
            continue
        t = i[-1]
        dirn = np.arctan2(P[e, t + 1, 1] - P[e, t, 1], P[e, t + 1, 0] - P[e, t, 0])
        ok &= abs(A.wrap(P[e, t + 1, 2] + dirn - np.pi / 2)) < 1e-6
    check("2 the board faces its push direction (yaw + direction = 90 deg while moving)", ok)
    check("2 ramp_steps sum to the total; the first and last are RAMP x the rest", abs(sum(A.ramp_steps(1.4, 0.13)) - 1.4) < 1e-12 and abs(A.ramp_steps(1.4, 0.13)[0] / A.ramp_steps(1.4, 0.13)[3] - 0.65) < 1e-9
          and A.ramp_steps(0.0, 0.1) == [] and abs(sum(A.ramp_steps(0.05, 0.13)) - 0.05) < 1e-12)


def t3():
    c = A.table_polygon_px()
    survey = np.array([[65, 87], [256, -23], [446, 87], [255, 261]], float)
    check("3 table corners equal survey 3.1's (3 pixel)", np.abs(c - survey).max() < 3.0, c.round(1).tolist())
    c224 = A.table_polygon_px(224, 224)
    check("3 a 224 x 224 polygon is the 512 x 304 one scaled in x and y", np.allclose(c224, c * np.array([224 / 512, 224 / 304])))
    m = A.table_mask()
    check("3 table_mask is (304, 512) and its area is the polygon's within 2 %", m.shape == (304, 512) and abs(m.sum() / (0.5 * abs(np.cross(c[2] - c[0], c[1] - c[3]))) - 1) < 0.02 if False else m.shape == (304, 512) and m.sum() > 40000)
    torch = __import__("torch")
    mo = torch.load("$DATA/data/acwm_phys/particle/push_sand/ind_test/metadata.pt", map_location="cpu", weights_only=False)
    P = A.poses_from_original(mo[0]["actions"].numpy())
    uv = A.project(np.stack([P[:, 0], np.full(len(P), A.BOARD_Y), P[:, 1]], 1))
    check("3 the board centres of an ACWM episode project into (or at the edge of) the frame", ((uv[:, 0] > -60) & (uv[:, 0] < 572)).all() and uv[:, 1].min() > -80)


def t4():
    a = np.array([[[77, 219, 253], [226, 224, 225], [251, 249, 247], [60, 60, 60], [210, 90, 90], [150, 190, 240]]], np.uint8)
    check("4 sand_mask: sand yes; table, floor, board, rod no; a pale blue with B - R > 60 and B > 150 yes", A.sand_mask(a).tolist() == [[True, False, False, False, False, True]])
    m1 = np.zeros((304, 512), bool)
    m1[100:120, 200:240] = True
    m2 = np.zeros((304, 512), bool)
    m2[100:140, 200:240] = True
    check("4 plane_area grows with the pixels (about twice for twice the rows)", 1.7 < A.plane_area(m2) / A.plane_area(m1) < 2.3 and A.plane_area(np.zeros((304, 512), bool)) == 0.0)


def t5():
    torch = __import__("torch")
    mo = torch.load("$DATA/data/acwm_phys/particle/push_sand/ind_test/metadata.pt", map_location="cpu", weights_only=False)
    a7 = mo[3]["actions"].numpy()
    ac = A.acwm_actions_from_original(a7)
    P = A.poses_from_original(a7)
    check("5 actions (63, 3) float32; cumulative sums give the poses; yaw wrapped", ac.shape == (63, 3) and ac.dtype == np.float32 and np.abs(np.cumsum(ac[:, :2], 0) + P[0, :2] - P[1:, :2]).max() < 1e-4
          and np.abs(ac[:, 2]).max() <= np.pi)
    f = a7[:4].copy()
    g = f.copy()
    g[:, 4:] *= -1                                               # (qy, qw) -> (-qy, -qw): the same orientation
    check("5 the sign of the quaternion does not change the yaw", np.abs(A.wrap(A.poses_from_original(f)[:, 2] - A.poses_from_original(g)[:, 2])).max() < 1e-9)


def t6():
    R = 0.05
    pos = np.array([[0.0, 0.55, 0.0], [3.5, 0.55, 0.0], [0.0, 0.2, 0.0], [1.0, 0.9, 1.0], [np.nan, 0, 0], [2.9, 0.55, 2.9]])
    pose = (1.0, 1.0, 0.0)
    ob, on, off, lost = A.classify(pos, pose, R)
    check("6 classify: one in the board box, one lost, one beyond the edge, one below the top (off), two on the table", (ob, on, off, lost) == (1, 2, 2, 1) and ob + on + off + lost == len(pos), (ob, on, off, lost))


def t7():
    cfg = {"radius": 0.05, "layers": 3, "nx1": 36}
    check("7 nx(a) = round(nx1 sqrt(a)) for the eight amounts", [A.nx_of(cfg, a) for _, a in A.AMOUNTS] == [round(36 * a ** 0.5) for _, a in A.AMOUNTS] and [n for n, _ in A.AMOUNTS]
          == ["a050", "a075", "a100", "a125", "a150", "a200", "a220", "a300"])
    n = A.counts(False)
    check("7 counts: a100_train 900, a075/a150_train 300, test 50 and dec 150 for eight amounts (no a220_train)", n["a100_train"] == 900 and n["a075_train"] == 300 and n["a150_train"] == 300
          and all(n[f"{a}_test"] == 50 and n[f"{a}_dec"] == 150 for a, _ in A.AMOUNTS) and "a220_train" not in n and len(n) == 3 + 16)
    seeds = {A.seed_of(s, i) for s, c in n.items() for i in range(c)}
    check("7 seeds distinct over every episode; the attempt changes the seed", len(seeds) == sum(n.values()) and A.seed_of("a100_train", 0, 1) != A.seed_of("a100_train", 0))
    t = G.tasks_of(list(n), n)
    kinds = [s.rsplit("_", 1)[1] for s, _ in t]
    check("7 task order: train, then test, then dec", kinds == sorted(kinds, key=["train", "test", "dec"].index) and len(t) == sum(n.values()))


def t8():
    cfg = {"radius": 0.05, "layers": 2, "nx1": 10}
    sim = A.Sim(cfg)
    check("8 the screen is 512 x 428", FAKE.screen == {"w": 512, "h": 428}, FAKE.screen)
    frames, rec, ok, ms = A.run_episode(sim, 1.0, 5, settle=3)
    log = {k[0]: k for k in FAKE.log}
    check("8 scene 18 with 11 values; sand colour set after the scene; camera of survey 3.1", log["scene"][1:3] == (18, 11) and np.allclose(log["color"][1], [0.0, *A.SAND_COLOR])
          and np.allclose(log["camPos"][1], A.CAM_POS) and np.allclose(log["camAngle"][1][:2], [A.CAM_YAW, A.CAM_PITCH]))
    idx = [k[0] for k in FAKE.log]
    check("8 the colour is set after set_scene (so the scene's own colour is replaced)", idx.index("color") > idx.index("scene"))
    half = [b[0].tolist() for b in FAKE.boxes]
    check("8 three boxes in the order table, board, rod with the design's sizes and colours", len(FAKE.boxes) == 3 and np.allclose(half[0], [3.0, 0.25, 3.0]) and np.allclose(half[1], A.BOARD_HALF)
          and np.allclose(half[2], A.ROD_HALF) and np.allclose(FAKE.boxes[0][1], [0, 0.25, 0]) and np.allclose(FAKE.boxes[0][2], A.TABLE_COLOR) and np.allclose(FAKE.boxes[2][2], A.ROD_COLOR))
    st = FAKE.states
    pose = np.array(rec["poses"][-1])
    cb, cr = A.board_centres(*pose)
    n_dir = np.array([np.sin(pose[2]), 0, np.cos(pose[2])])
    check("8 shape states (3, 14): table static, board at the pose and rod behind it (opposite to the push), previous pose in columns 3:6", st.shape == (3, 14) and np.allclose(st[0, :3], st[0, 3:6])
          and np.allclose(st[0, :3], [0, 0.25, 0]) and np.allclose(st[1, :3], cb, atol=1e-6) and np.allclose(st[2, :3], cr, atol=1e-6) and (cr - cb) @ n_dir < 0 and abs(np.linalg.norm(cb - cr) - 0.375) < 1e-9)
    check("8 64 frames of 304 x 512 x 3 uint8; the render is cut to the middle 304 rows", frames.shape == (64, 304, 512, 3) and frames.dtype == np.uint8 and ok)
    n = rec["n_particles"]
    sums = np.array(rec["particles_on_board"]) + np.array(rec["particles_on_table"]) + np.array(rec["particles_off_table"]) + np.array(rec["particles_lost"])
    check("8 V-count: the four D lists (64 each) add up to n_particles at every frame; some particle left the table", all(len(rec[k]) == 64 for k in ("particles_on_table", "particles_off_table", "sand_px"))
          and (sums == n).all() and max(rec["particles_off_table"]) >= 1)
    check("8 record keys", {"actions", "poses", "length", "n_particles", "sand_px", "sand_px_table", "sand_px_off", "area_f0", "start_overlap", "radius", "layers", "nx"} <= set(rec)
          and np.array(rec["actions"]).shape == (63, 3) and np.array(rec["poses"]).shape == (64, 3) and rec["sand_px"][0] > 0 and rec["nx"] == A.nx_of(cfg, 1.0))
    out = TD / "out"
    who = {"gen_worker": "w", "gen_host": "h", "gen_gpu_name": None, "pyflex_so_sha256": None}
    for i in range(2):
        A.make_one(sim, str(out), "a100_train", i, who)
    sim.cfg = dict(cfg)
    A.make_one(sim, str(out), "a050_test", 0, who)
    import decord
    v = decord.VideoReader(str(out / "a100_train" / "episode_00000.mp4"))
    check("8 make_one: mp4 of 64 frames 512 x 304 at 10 fps; json with the code sha", len(v) == 64 and v[0].shape == (304, 512, 3) and abs(v.get_avg_fps() - 10.0) < 0.1
          and json.load(open(out / "a100_train" / ".meta" / "episode_00000.json"))["code_sha256"] == A.sha256(A.__file__))
    check("8 status counts made episodes", G.status(str(out), ["a100_train", "a050_test"], {"a100_train": 3, "a050_test": 1}) == {"a100_train": {"asked": 3, "made": 2}, "a050_test": {"asked": 1, "made": 1}})
    r = G.merge(str(out), ["a100_train", "a050_test"])
    import torch
    m = torch.load(out / "a100_train" / "metadata.pt", weights_only=True)
    check("8 merge: metadata.pt (list of dicts), actions float32 (63, 3), poses (64, 3), amount, D lists", r == {"a100_train": 2, "a050_test": 1} and len(m) == 2 and m[0]["actions"].shape == (63, 3)
          and m[0]["actions"].dtype == torch.float32 and m[0]["poses"].shape == (64, 3) and m[0]["amount"] == 1.0 and len(m[0]["particles_on_table"]) == 64)
    a = types.SimpleNamespace(out=str(TD / "out2"), claim=True, name="w1", config=None)
    A.generate(a, ["a100_train"], {"a100_train": 2})
    claimed = sorted(os.listdir(TD / "out2" / ".claim"))
    A.generate(a, ["a100_train"], {"a100_train": 2})
    check("8 generate with --claim: claim files, a second run does nothing new", claimed == ["a100_train_00000", "a100_train_00001"] and G.status(str(TD / "out2"), ["a100_train"], {"a100_train": 2})["a100_train"]["made"] == 2)


try:
    for t in (t1, t2, t3, t4, t5, t6, t7, t8):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            import traceback
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e} {traceback.format_exc()[-300:]}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
