#!/usr/bin/env python3
"""sand_sim matched to the ACWM Push Sand scene (design results/lab/design/20261209_sand_acwm_match 2, 2.1, 2.2, 2.3, 3, 4, 7; survey results/sand_sim/acwm_match/survey.md;
Lab and Designer 2026-12-09; Coder0). PyFleX scene 18 (GranularManip, tools/pyflex_sand build, no rebuild: the sand colour is set with pyflex.set_color after set_scene).
gen_sand.py (v2, passed) is imported for its generic helpers (wrap, paths, is_done, sha256, write_json, tasks_of, status, clean_claims, merge, who_am_i); nothing of it is edited.

Scene (design 2): a table (6 x 6, top y 0.5, 0.5 thick, light grey) on the floor plane; a board 1.412 x 0.79 x 0.05 (centre y 0.9, bottom 0.505) with a red rod of length 0.7 behind it
(opposite to the push direction); the camera of survey 3.1 (position (5.842, 8.675, -5.862), yaw 135.02 deg, pitch -51.83 deg) rendered 512 x 428 (PyFleX's vertical field of
view is fixed at 45 deg) and cut to the middle 304 rows (rows 62..365) = 512 x 304 with focal length 517 pixels; 64 frames, 10 fps, 6 solver steps per frame. Sand: sky blue
(pyflex.set_color), a grid of nx x L x nx particles of radius R (spacing 1.0001 R), jitter 0.2 R (as sand v3), dropped from 2 R above the table and settled SETTLE steps with the
board far away; frame 0 is the settled state. Amount a: nx(a) = round(nx1 x sqrt(a)), L the same for every amount (the area is proportional to a, design 3).
Actions (design 2.1): three pushes; each "turn in place, then straight". Start radius U(1.6, 2.0) at a random angle, facing the origin; direction d1 = (direction to the origin) -
macro1, d2 = d1 - macro2, d3 = d2 - macro3, macro angle U(-pi/2, pi/2), macro distance U(0.8, 2.0) = the push distance; nominal straight speed 0.130 per frame and turn 5.0 deg per frame times a per-episode scale that makes the three pushes take about 62 +- 2.5 frames, the
first and last step of every turn and every straight at 0.65 of that, the straight starting one frame before the turn ends; cut at 64 frames or held still. The board's yaw = pi/2 - d (its face is perpendicular to the push). It may leave the
table. Action stored per frame t (63): (dx, dz, dyaw) of the board from frame t to t + 1 (yaw wrapped), float32 (63, 3); poses (64, 3) = (x, z, yaw).
Particle counts D (design 4, 7 V-count), per frame 0..63: particles_on_board (within the radius of the board's box), particles_on_table (the others with |x| <= 3, |z| <= 3,
y >= 0.5 - R), particles_off_table (the others), particles_lost (not finite); the four add up to n_particles.
Also per frame: sand_px (mask B - R > 60 and B > 150 on the 512 x 304 RGB frame), sand_px_table (inside the table's top polygon), sand_px_off (outside it).
Splits <a>_{train,test,dec}: amounts a050 a075 a100 a125 a150 a200 a220 a300 (0.5 .. 3.0; a220 = the ACWM OoD area 2.2); counts (S): a100_train 900, a075_train 300, a150_train 300 (multi
uses the first 300 of a100), test 50 and dec 150 per amount. Seeds: 200,000,000 + 1,000,000 x amount index + (train 0, test 500,000, dec 700,000) + i + 10,000 x attempt; the board path from
default_rng([seed, 31]), the jitter from default_rng([seed, 47]).
Commands: gen_acwm.py <out> [--splits ..] [--n N] [--claim --name w] | --status | --merge | --clean_claims | --smoke [--per 20] | --vcam | --list_acwm | --calibrate --radius R [--layers L ..] [--nx1 N] | --colors | --bench --config cfg.json [--per 3]
Geometry (radius, layers, nx1) comes from the config file given by --config / $AM_CONFIG (json {"radius", "layers", "nx1"}), written by --calibrate's choice; defaults below.
env: PYFLEXROOT=<tools/pyflex_sand/PyFleX>, PYTHONPATH=<its bindings/build>; ffmpeg on PATH.
"""
import argparse
import glob
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import gen_sand as G  # noqa: E402

wrap, sha256, write_json, paths, is_done = G.wrap, G.sha256, G.write_json, G.paths, G.is_done

# ---- the scene
W, H, RENDER_H = 512, 304, 428
CROP0 = (RENDER_H - H) // 2          # 62
FPS, FRAMES, STEPS_PER_FRAME = 10, 64, 6
CAM_POS = np.array([5.842, 8.675, -5.862])
CAM_YAW, CAM_PITCH, FOCAL = np.deg2rad(135.02), np.deg2rad(-51.83), 517.2
TABLE_TOP, TABLE_HALF, TABLE_THICK = 0.5, 3.0, 0.5
TABLE_COLOR = (0.69, 0.69, 0.69)
SAND_COLOR = (0.02, 0.62, 0.93)
BOARD_HALF = np.array([0.706, 0.395, 0.025])
BOARD_Y = 0.9
ROD_HALF = np.array([0.03, 0.03, 0.35])
BOARD_COLOR, ROD_COLOR = (0.4, 0.4, 0.4), (0.85, 0.3, 0.3)
FAR_SHAPE = np.array([30.0, -30.0, 30.0])
SETTLE, JITTER_FRAC, DROP = 120, 0.2, 2.0
FAR = 50.0
MAX_ATTEMPTS = 10
# ---- amounts and splits
AMOUNTS = (("a050", 0.5), ("a075", 0.75), ("a100", 1.0), ("a125", 1.25), ("a150", 1.5), ("a200", 2.0), ("a220", 2.2), ("a300", 3.0))
AMOUNT = dict(AMOUNTS)
KIND_OFF = {"train": 0, "test": 500_000, "dec": 700_000}
SEED_BASE = 200_000_000
S_COUNTS = {"a100_train": 900, "a075_train": 300, "a150_train": 300, **{f"{n}_test": 50 for n, _ in AMOUNTS}, **{f"{n}_dec": 150 for n, _ in AMOUNTS}}
# ---- the action law (survey 2)
START_R = (1.60, 2.00)
MACRO_DIST, MACRO_ANG = (0.80, 2.00), (-np.pi / 2, np.pi / 2)
SPEED, TURN, RAMP = 0.130, np.deg2rad(5.0), 0.65      # nominal per-frame values; the per-frame median after the ramps is about 0.118 and 4.5 deg
PUSH_SD, OVERLAP, TOTAL_FRAMES, TOTAL_SD = 0.03, 1, 62.0, 2.5
DEFAULT_CFG = {"radius": 0.05, "layers": 3, "nx1": 38}
TARGET_PX = 4719.0   # ACWM ind_train frame 0 median (survey 3.3)


def load_cfg(path=None):
    path = path or os.environ.get("AM_CONFIG")
    cfg = dict(DEFAULT_CFG)
    if path:
        cfg.update({k: v for k, v in json.load(open(path)).items() if k in DEFAULT_CFG})
    return cfg


def nx_of(cfg, amount):
    return int(round(cfg["nx1"] * math.sqrt(amount)))


def seed_of(split, i, attempt=0):
    size, kind = split_parts(split)
    return SEED_BASE + 1_000_000 * [n for n, _ in AMOUNTS].index(size) + KIND_OFF[kind] + int(i) + 10_000 * attempt


def split_parts(split):
    size, kind = split.rsplit("_", 1)
    if size not in AMOUNT or kind not in KIND_OFF:
        raise SystemExit(f"unknown split {split}")
    return size, kind


def counts(full):
    return {k: v * (2 if full else 1) for k, v in S_COUNTS.items()}


# ---- camera model of survey 3.1 (pinhole, principal point at the image centre)
def cam_axes():
    yaw, pitch = CAM_YAW, CAM_PITCH
    fwd = np.array([-np.sin(yaw) * np.cos(pitch), np.sin(pitch), -np.cos(yaw) * np.cos(pitch)])
    right = np.array([np.cos(yaw), 0.0, -np.sin(yaw)])
    return right, np.cross(right, fwd), fwd


def project(X, width=W, height=H):
    """world points (n, 3) -> pixels (n, 2) of a width x height frame (the 512 x 304 frame scaled in x and y for other sizes)"""
    r, u, fw = cam_axes()
    d = np.asarray(X, float) - CAM_POS
    z = d @ fw
    uv = np.stack([W / 2 + FOCAL * (d @ r) / z, H / 2 - FOCAL * (d @ u) / z], 1)
    return uv * np.array([width / W, height / H])


def table_polygon_px(width=W, height=H):
    """the table's top face (the four corners (+-3, 0.5, +-3)) in pixels of a width x height frame, (4, 2)"""
    return project(np.array([[3, TABLE_TOP, 3], [-3, TABLE_TOP, 3], [-3, TABLE_TOP, -3], [3, TABLE_TOP, -3]], float), width, height)


def table_mask(width=W, height=H):
    """bool (height, width): the pixels inside the table's top face"""
    import cv2
    m = np.zeros((height, width), np.uint8)
    cv2.fillPoly(m, [np.round(table_polygon_px(width, height)).astype(np.int32)], 1)
    return m.astype(bool)


def sand_mask(rgb):
    """sky-blue sand: B - R > 60 and B > 150 (survey 3.3, 4); rgb uint8 (..., 3)"""
    a = np.asarray(rgb).astype(np.int16)
    return (a[..., 2] - a[..., 0] > 60) & (a[..., 2] > 150)


def plane_area(mask, height=TABLE_TOP):
    """area (world units^2) of the mask's pixels back-projected onto the plane y = height (survey 3.3)"""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return 0.0
    r, u, fw = cam_axes()

    def ray(x, y):
        return fw[None] + ((x - W / 2) / FOCAL)[:, None] * r + (-(y - H / 2) / FOCAL)[:, None] * u

    def on(x, y):
        d = ray(x, y)
        return CAM_POS + ((height - CAM_POS[1]) / d[:, 1])[:, None] * d
    x, y = xs.astype(float), ys.astype(float)
    a, b = on(x + .5, y) - on(x - .5, y), on(x, y + .5) - on(x, y - .5)
    return float(np.linalg.norm(np.cross(a, b), axis=1).sum())


# ---- actions
def ramp_steps(total, v):
    """frame steps of a move (or turn) of the given total: first and last at RAMP x v, the rest v, summing to total"""
    if total <= 1e-12:
        return []
    k = int(round(total / v - 2 * RAMP))
    if k < 0:
        return [total]
    s = np.array([RAMP * v] + [v] * k + [RAMP * v])
    return list(s * (total / s.sum()))


def _plan(pushes, sc, jit, d, yaw0):
    """per-frame increments of the three pushes at the speed scale sc -> (dxy list, dyaw list, number of frames used)"""
    dxy, dyw = [], []
    f0, cur_d, cur_yaw = 0, d, yaw0
    for (m, dist), (jt, jm) in zip(pushes, jit):
        d_new = wrap(cur_d - m)
        turn_total = wrap(np.pi / 2 - d_new - cur_yaw)
        ts = ramp_steps(abs(turn_total), TURN * sc * (1 + jt))
        ms = ramp_steps(dist, SPEED * sc * (1 + jm))
        m0 = f0 + max(len(ts) - OVERLAP, 0)
        end = max(f0 + len(ts), m0 + len(ms))
        while len(dxy) < end:
            dxy.append(np.zeros(2))
            dyw.append(0.0)
        for i, t in enumerate(ts):
            dyw[f0 + i] += np.sign(turn_total) * t
        u = np.array([np.cos(d_new), np.sin(d_new)])
        for i, v in enumerate(ms):
            dxy[m0 + i] = dxy[m0 + i] + v * u
        f0, cur_d, cur_yaw = end, d_new, wrap(np.pi / 2 - d_new)
    return dxy, dyw, f0


def board_path(rng, frames=FRAMES):
    """(frames, 3) float64 poses x, z, yaw (design 2.1). The speed scale of the episode is set so that the three pushes take about TOTAL_FRAMES frames (ACWM: turn plus move frames
    of an episode are 59-67, median 64), a small jitter per push; the straight move starts OVERLAP frames before the turn ends (ACWM: in 70 % of the pushes)"""
    th = rng.uniform(0, 2 * np.pi)
    r0 = rng.uniform(*START_R)
    p = r0 * np.array([np.cos(th), np.sin(th)])
    d = np.arctan2(-p[1], -p[0])                      # the heading, towards the origin; the board's face is along it
    yaw0 = wrap(np.pi / 2 - d)
    pushes = [(rng.uniform(*MACRO_ANG), rng.uniform(*MACRO_DIST)) for _ in range(3)]
    jit = [(rng.normal(0, PUSH_SD), rng.normal(0, PUSH_SD)) for _ in range(3)]
    target = float(np.clip(rng.normal(TOTAL_FRAMES, TOTAL_SD), 55, 70))
    sc = 1.0
    for _ in range(8):
        dxy, dyw, used = _plan(pushes, sc, jit, d, yaw0)
        if abs(used - target) <= 0.5:
            break
        sc = float(np.clip(sc * used / target, 0.5, 2.5))
    poses = np.zeros((max(frames, len(dxy) + 1), 3))
    poses[0] = (p[0], p[1], yaw0)
    for t in range(1, len(poses)):
        i = t - 1
        poses[t] = (poses[t - 1][0] + (dxy[i][0] if i < len(dxy) else 0.0), poses[t - 1][1] + (dxy[i][1] if i < len(dxy) else 0.0),
                    wrap(poses[t - 1][2] + (dyw[i] if i < len(dyw) else 0.0)))
    return poses[:frames]


def actions_of(poses):
    d = np.diff(poses, axis=0)
    d[:, 2] = wrap(d[:, 2])
    return d.astype(np.float32)


def poses_from_original(actions7):
    """ACWM Push Sand metadata actions (64, 7) = (x, 0.9, z, 0, qy, 0, qw) per frame -> poses (64, 3) (x, z, yaw = 2 atan2(qy, qw))"""
    a = np.asarray(actions7, float)
    return np.stack([a[:, 0], a[:, 2], wrap(2 * np.arctan2(a[:, 4], a[:, 6]))], 1)


def acwm_actions_from_original(actions7):
    """our action t = (dx, dz, dyaw) from frame t to t + 1 = original a[t + 1] - a[t] (the original's action t is the board's pose at frame t); (63, 3) float32"""
    return actions_of(poses_from_original(actions7))


def board_centres(x, z, yaw):
    n = np.array([np.sin(yaw), 0.0, np.cos(yaw)])
    c = np.array([x, BOARD_Y, z])
    return c, c - n * (BOARD_HALF[2] + ROD_HALF[2])


def in_box(pos, centre, yaw, half, margin):
    """particles within `margin` of the box (half edges, rotated by yaw about y, centre)"""
    c, s = np.cos(yaw), np.sin(yaw)
    rel = pos - centre
    local = np.stack([c * rel[:, 0] - s * rel[:, 2], rel[:, 1], s * rel[:, 0] + c * rel[:, 2]], 1)
    return (np.abs(local) <= half + margin).all(1)


def classify(pos, pose, radius):
    """-> (on_board, on_table, off_table, lost) particle counts"""
    fin = np.isfinite(pos).all(1)
    p = pos[fin]
    b = in_box(p, np.array([pose[0], BOARD_Y, pose[1]]), pose[2], BOARD_HALF, radius)
    rest = ~b
    on = rest & (np.abs(p[:, 0]) <= TABLE_HALF) & (np.abs(p[:, 2]) <= TABLE_HALF) & (p[:, 1] >= TABLE_TOP - radius)
    return int(b.sum()), int(on.sum()), int((rest & ~on).sum()), int((~fin).sum())


# ---- simulation
class Sim:
    def __init__(self, cfg=None, red_table=False):
        import pyflex
        self.pf = pyflex
        self.cfg = cfg or load_cfg()
        self.red_table = red_table
        pyflex.set_screenWidth(W)
        pyflex.set_screenHeight(RENDER_H)
        pyflex.set_light_dir(np.array([0.1, 5.0, 0.1]))
        pyflex.set_light_fov(70.0)
        pyflex.init(True)

    def states(self, pose, prev):
        """shape states (3, 14): table, board, rod"""
        st = np.zeros((3, 14))
        st[0, :3] = st[0, 3:6] = (0.0, TABLE_THICK / 2, 0.0)
        st[0, 9] = st[0, 13] = 1.0
        for k, ps in ((0, pose), (1, prev)):
            if ps is None:
                cb = cr = FAR_SHAPE
                yaw = 0.0
            else:
                cb, cr = board_centres(*ps)
                yaw = ps[2]
            q = [0.0, np.sin(yaw / 2), 0.0, np.cos(yaw / 2)]
            if k == 0:
                st[1, :3], st[1, 6:10] = cb, q
                st[2, :3], st[2, 6:10] = cr, q
            else:
                st[1, 3:6], st[1, 10:] = cb, q
                st[2, 3:6], st[2, 10:] = cr, q
        return st

    def reset(self, amount, seed, jitter_frac=JITTER_FRAC):
        r, L = self.cfg["radius"], self.cfg["layers"]
        nx = nx_of(self.cfg, amount)
        lo = (-(nx - 1) * r / 2, TABLE_TOP + DROP * r, -(nx - 1) * r / 2)
        self.pf.set_scene(18, np.array([1.0, lo[0], lo[1], lo[2], 1.0, 1.0, r, nx, L, nx, 0.0], np.float32))
        self.pf.set_color(np.array([0, *SAND_COLOR], np.float32))
        self.pf.set_camPos(CAM_POS)
        self.pf.set_camAngle(np.array([CAM_YAW, CAM_PITCH, 0.0]))
        tc = np.array((1.0, 0.0, 0.0) if self.red_table else TABLE_COLOR, np.float32)
        self.pf.add_box(np.array([TABLE_HALF, TABLE_THICK / 2, TABLE_HALF], np.float32), np.array([0, TABLE_THICK / 2, 0], np.float32), np.array([0, 0, 0, 1], np.float32), 0, tc)
        self.pf.add_box(BOARD_HALF.astype(np.float32), FAR_SHAPE.astype(np.float32), np.array([0, 0, 0, 1], np.float32), 0, np.array(BOARD_COLOR, np.float32))
        self.pf.add_box(ROD_HALF.astype(np.float32), FAR_SHAPE.astype(np.float32), np.array([0, 0, 0, 1], np.float32), 0, np.array(ROD_COLOR, np.float32))
        p = np.array(self.pf.get_positions(), np.float32).reshape(-1, 4)
        p[:, :3] += np.random.default_rng([seed, 47]).uniform(-jitter_frac * r, jitter_frac * r, size=(len(p), 3)).astype(np.float32)
        self.pf.set_positions(p.ravel())
        self.pf.set_shape_states(self.states(None, None))
        return p[:, :3].astype(np.float64)

    def board(self, pose, prev=None):
        self.pf.set_shape_states(self.states(pose, prev if prev is not None else pose))

    def particles(self):
        return np.asarray(self.pf.get_positions(), np.float64).reshape(-1, 4)[:, :3]

    def render(self):
        return np.asarray(self.pf.render(render_depth=True)).reshape(RENDER_H, W, 5)[CROP0:CROP0 + H, :, :3].astype(np.uint8)

    def step(self):
        self.pf.step()

    def n(self):
        return int(self.pf.get_n_particles())


def run_episode(sim, amount, seed, poses=None, settle=SETTLE, jitter_frac=JITTER_FRAC, tmask=None, keep_particles=False):
    """-> (frames uint8 (64, 304, 512, 3), record dict, ok)"""
    radius = sim.cfg["radius"]
    poses = board_path(np.random.default_rng([seed, 31])) if poses is None else np.asarray(poses, float)
    nf = len(poses)
    tmask = table_mask() if tmask is None else tmask
    sim.reset(amount, seed, jitter_frac)
    for _ in range(settle):
        sim.step()
    sim.board(tuple(poses[0]))
    frames, ok = [sim.render()], True
    pos = sim.particles()
    fin0 = bool(np.isfinite(pos).all() and np.abs(pos).max() < FAR)
    D = [classify(pos, poses[0], radius)]
    h99 = float(np.percentile(pos[:, 1], 99)) if fin0 else None
    start_overlap = D[0][0]
    for t in range(1, nf):
        a, b = poses[t - 1], poses[t]
        for k in range(1, STEPS_PER_FRAME + 1):
            w, wp = k / STEPS_PER_FRAME, (k - 1) / STEPS_PER_FRAME
            cur = (a[0] + w * (b[0] - a[0]), a[1] + w * (b[1] - a[1]), a[2] + w * wrap(b[2] - a[2]))
            old = (a[0] + wp * (b[0] - a[0]), a[1] + wp * (b[1] - a[1]), a[2] + wp * wrap(b[2] - a[2]))
            sim.board(cur, old)
            sim.step()
        pos = sim.particles()
        if not np.isfinite(pos).all() or np.abs(pos).max() >= FAR:
            ok = False
            break
        D.append(classify(pos, b, radius))
        frames.append(sim.render())
    frames = np.stack(frames)
    ms = [sand_mask(f) for f in frames]
    n = sim.n()
    rec = {"actions": actions_of(poses).tolist(), "poses": np.round(poses, 6).tolist(), "length": len(frames), "n_particles": n,
           "particles_on_board": [d[0] for d in D], "particles_on_table": [d[1] for d in D], "particles_off_table": [d[2] for d in D], "particles_lost": [d[3] for d in D],
           "sand_px": [int(m.sum()) for m in ms], "sand_px_table": [int((m & tmask).sum()) for m in ms], "sand_px_off": [int((m & ~tmask).sum()) for m in ms],
           "area_f0": plane_area(ms[0]), "start_overlap": start_overlap, "h99_f0": h99, "settle_steps": settle, "jitter_frac": jitter_frac,
           "radius": radius, "layers": sim.cfg["layers"], "nx": nx_of(sim.cfg, amount), "steps_per_frame": STEPS_PER_FRAME, "fps": FPS}
    return frames, rec, ok, ms


def write_video(path, frames):
    tmp = path + ".part.mp4"
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-an",
           "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-threads", "2", tmp]
    p = subprocess.run(cmd, input=np.ascontiguousarray(frames).tobytes(), capture_output=True)
    if p.returncode != 0:
        raise RuntimeError("ffmpeg failed: " + p.stderr.decode()[-500:])
    os.replace(tmp, path)


def make_one(sim, out, split, i, who):
    size, _ = split_parts(split)
    t0 = time.time()
    for attempt in range(MAX_ATTEMPTS):
        seed = seed_of(split, i, attempt)
        frames, rec, ok, _ = run_episode(sim, AMOUNT[size], seed)
        if ok:
            break
    else:
        raise RuntimeError(f"{split} episode {i}: {MAX_ATTEMPTS} unstable attempts")
    d, mp4, meta = paths(out, split, i)
    os.makedirs(os.path.join(d, ".meta"), exist_ok=True)
    write_video(mp4, frames)
    rec.update(video_path=os.path.basename(mp4), seed=seed, attempt=attempt, amount=AMOUNT[size], gen_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               t_s=round(time.time() - t0, 2), code_sha256=sha256(__file__), **who)
    write_json(meta, rec)
    return rec


def generate(a, splits, num):
    sim = Sim(load_cfg(a.config))
    who = G.who_am_i(a)
    done, t0 = 0, time.time()
    for split, i in G.tasks_of(splits, num):
        if is_done(a.out, split, i):
            continue
        if a.claim:
            cd = os.path.join(a.out, ".claim")
            os.makedirs(cd, exist_ok=True)
            try:
                os.close(os.open(os.path.join(cd, f"{split}_{i:05d}"), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            except FileExistsError:
                continue
        make_one(sim, a.out, split, i, who)
        done += 1
        if done % 20 == 0:
            print(f"[{who['gen_worker']}] {done} episodes, {(time.time() - t0) / done:.1f} s/episode", flush=True)
    print(f"[{who['gen_worker']}] done: {done} episodes, {time.time() - t0:.0f} s", flush=True)
    return 0


# ---- checks, calibration
def stats_of_paths(paths_):
    """V-action quantities of generated poses (n, 64, 3): start radius, macro distance (push distance), straight speed, share with the board centre outside the table"""
    P = np.asarray(paths_)
    r0 = np.linalg.norm(P[:, 0, :2], axis=1)
    sp = np.linalg.norm(np.diff(P[:, :, :2], axis=1), axis=2)
    mv = sp > 1e-4
    outside = (np.abs(P[:, :, :2]) > 3.0).any((1, 2))
    # push distance: path length of each of the three straight segments
    dist = []
    for e in range(len(P)):
        segs, i = [], 0
        while i < len(mv[e]):
            if mv[e][i]:
                j = i
                while j < len(mv[e]) and mv[e][j]:
                    j += 1
                segs.append(sp[e, i:j].sum())
                i = j
            else:
                i += 1
        dist += segs[:2]                                   # the last push may be cut by the frame limit
    return {"start_radius_median": float(np.median(r0)), "push_distance_median": float(np.median(dist)), "speed_median": float(np.median(sp[mv])),
            "outside_table_share": float(outside.mean())}


ACWM_V = {"start_radius_median": 1.798, "push_distance_median": 1.398, "speed_median": 0.118, "outside_table_share": 0.335}   # survey 2 (ind_train)


def smoke(a):
    import cv2
    out = Path(a.out)
    if (out / "checks.json").exists():
        raise SystemExit(f"{out}/checks.json exists")
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_cfg(a.config)
    sim = Sim(cfg)
    tm = table_mask()
    res = {"cfg": cfg, "per": a.per, "code_sha256": sha256(__file__), "amounts": {}}
    allpaths, px0, npart, areas = [], [], [], []
    t0 = time.time()
    for name, amt in AMOUNTS:
        recs, fr0 = [], []
        for i in range(a.per):
            fr, rec, ok, ms = run_episode(sim, amt, seed_of(f"{name}_train", i), tmask=tm)
            if not ok:
                continue
            recs.append(rec)
            fr0.append(fr)
            allpaths.append(np.array(rec["poses"]))
        cv2.imwrite(str(out / f"{name}_f0.png"), cv2.cvtColor(np.concatenate([f[0] for f in fr0[:3]], 1), cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(out / f"{name}_last.png"), cv2.cvtColor(np.concatenate([f[-1] for f in fr0[:3]], 1), cv2.COLOR_RGB2BGR))
        n = np.array([r["n_particles"] for r in recs])
        px = np.array([r["sand_px"][0] for r in recs], float)
        ar = np.array([r["area_f0"] for r in recs], float)
        sums = [np.array(r["particles_on_board"]) + np.array(r["particles_on_table"]) + np.array(r["particles_off_table"]) + np.array(r["particles_lost"]) for r in recs]
        s3 = np.array([abs(r["sand_px"][3] - r["sand_px"][0]) / max(r["sand_px"][0], 1) for r in recs])
        res["amounts"][name] = {"episodes": len(recs), "n_particles": int(n[0]), "nx": recs[0]["nx"], "px_f0_median": float(np.median(px)), "area_f0_median": float(np.median(ar)),
                                "V-count": bool(all((s == n[k]).all() for k, s in enumerate(sums))), "settle_change_f0_f3_max": float(s3.max()),
                                "start_overlap_max": int(max(r["start_overlap"] for r in recs)), "off_table_last_over_n_median": float(np.median([r["particles_off_table"][-1] / r["n_particles"] for r in recs])),
                                "px_off_last_over_f0_median": float(np.median([r["sand_px_off"][-1] / max(r["sand_px"][0], 1) for r in recs])),
                                "seconds_per_episode": round((time.time() - t0) / ((AMOUNTS.index((name, amt)) + 1) * a.per), 2)}
        px0.append(float(np.median(px)))
        npart.append(float(n[0]))
        areas.append(float(np.median(ar)))
        print(name, res["amounts"][name], flush=True)
    a1 = res["amounts"]["a100"]["area_f0_median"]
    res["V-amount"] = {"area_ratio_to_a100_over_amount": {n: round(res["amounts"][n]["area_f0_median"] / a1 / amt, 3) for n, amt in AMOUNTS},
                       "passed": bool(all(abs(res["amounts"][n]["area_f0_median"] / a1 / amt - 1) <= 0.05 for n, amt in AMOUNTS))}
    res["V-mask"] = {"corr_px_n": float(np.corrcoef(px0, npart)[0, 1]), "order_ok": bool(all(x < y for x, y in zip(px0, px0[1:]))), "passed": None}
    res["V-mask"]["passed"] = bool(res["V-mask"]["corr_px_n"] >= 0.9 and res["V-mask"]["order_ok"])
    res["V-settle"] = {"max_change": max(v["settle_change_f0_f3_max"] for v in res["amounts"].values()), "passed": None}
    res["V-settle"]["passed"] = bool(res["V-settle"]["max_change"] <= 0.02)
    res["V-count"] = {"passed": bool(all(v["V-count"] for v in res["amounts"].values()))}
    st = stats_of_paths(allpaths)
    res["V-action"] = {"ours": st, "acwm": ACWM_V, "relative_difference": {k: round(st[k] / ACWM_V[k] - 1, 3) for k in ACWM_V}, "passed": bool(all(abs(st[k] / ACWM_V[k] - 1) <= 0.10 for k in ACWM_V))}
    write_json(str(out / "checks.json"), res)
    print(json.dumps({k: v for k, v in res.items() if k.startswith("V-")}), flush=True)
    return 0


def v_cam(a):
    """V-cam (design 2.3): the table's visible corners and the board centre, rendered with a red table and compared with the projection"""
    import cv2
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sim = Sim(load_cfg(a.config), red_table=True)
    rng = np.random.default_rng(5)
    errs, board_errs = [], []
    corners = table_polygon_px()
    for i in range(20):
        poses = board_path(np.random.default_rng([i, 31]))
        fr, rec, ok, _ = run_episode(sim, 1.0, 1000 + i, poses=poses, settle=2)
        for t in (0, 20, 40, 63):
            f = fr[t].astype(int)
            red = (f[..., 0] > 200) & (f[..., 1] < 80) & (f[..., 2] < 80)
            ys, xs = np.nonzero(red)
            if len(xs) < 1000:
                continue
            if t == 0:
                left, right, bottom = (xs.min(), ys[xs.argmin()]), (xs.max(), ys[xs.argmax()]), (xs[ys.argmax()], ys.max())
                errs.append([np.hypot(*(np.array(left) - corners[0])), np.hypot(*(np.array(right) - corners[2])), np.hypot(*(np.array(bottom) - corners[3]))])
            dark = (f.max(-1) < 110) & ((f.max(-1) - f.min(-1)) < 25)
            from scipy import ndimage
            lab, n = ndimage.label(dark)
            if n == 0:
                continue
            big = lab == (1 + int(np.argmax(ndimage.sum(dark, lab, range(1, n + 1)))))
            by, bx = np.nonzero(big)
            if bx.min() < 3 or by.min() < 3 or bx.max() > W - 4 or by.max() > H - 4 or big.sum() < 150:
                continue
            p = poses[t]
            c = project(np.array([[p[0], BOARD_Y, p[1]]]))[0]
            board_errs.append(np.hypot((bx.min() + bx.max()) / 2 - c[0], (by.min() + by.max()) / 2 - c[1]))
        if i == 0:
            cv2.imwrite(str(out / "vcam_frame0.png"), cv2.cvtColor(fr[0], cv2.COLOR_RGB2BGR))
    errs = np.array(errs)
    res = {"table_corner_error_px_max": float(errs.max()) if len(errs) else None, "table_corner_error_px_median_each": errs.mean(0).tolist() if len(errs) else None,
           "board_centre_error_px_median": float(np.median(board_errs)) if board_errs else None, "board_frames": len(board_errs)}
    res["passed"] = bool(len(errs) and errs.max() <= 3.0 and board_errs and np.median(board_errs) <= 2.0)
    write_json(str(out / "v_cam.json"), res)
    print(json.dumps(res), flush=True)
    return 0 if res["passed"] else 3


def load_acwm_episodes(n=20):
    """the ACWM ind_train episodes of design 2.2: default_rng(0).choice(1784, 20, replace=False) -> (indices, poses list, metadata records)"""
    import torch
    R = Path(os.environ.get("AM_ACWM") or "$DATA/data/acwm_phys/particle/push_sand/ind_train")      # metadata.pt and the 20 mp4 files of --calibrate (listed by --list_acwm)
    m = torch.load(R / "metadata.pt", map_location="cpu", weights_only=False)
    idx = np.random.default_rng(0).choice(len(m), n, replace=False)
    return R, idx, m


def tune_nx(sim, radius, layers, nx, tmask, tol=0.03, rounds=6):
    """nx1 (grid side for the 1.0 amount) with the settled frame-0 sand pixels within `tol` of TARGET_PX (px is nearly proportional to nx^2 at fixed layers) -> (nx1, px)"""
    seen = {}
    for _ in range(rounds):
        sim.cfg = {"radius": radius, "layers": layers, "nx1": nx}
        _, rec, _, _ = run_episode(sim, 1.0, 11, poses=np.tile(np.array([[30.0, 30.0, 0.0]]), (2, 1)), tmask=tmask)
        px = rec["sand_px"][0]
        seen[nx] = px
        if abs(px / TARGET_PX - 1) <= tol:
            break
        new = int(round(nx * math.sqrt(TARGET_PX / px)))
        if new == nx or new in seen:
            new = nx + (1 if px < TARGET_PX else -1)
        if new in seen:
            break
        nx = new
    best = min(seen, key=lambda k: abs(seen[k] / TARGET_PX - 1))
    return best, seen[best]


def calibrate(a):
    """design 2.2: for the radius a.radius, the layers a.layers (a list) at nx1 = a.nx1: frame-0 pixels against 4,719, then C1 / C2 / C3 on the 20 ACWM episodes' actions"""
    import cv2
    import decord
    R, idx, m = load_acwm_episodes()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tm = table_mask()
    res = {"radius": a.radius, "nx1": a.nx1, "episodes": [int(i) for i in idx], "layers": {}}
    orig = []
    for i in idx:
        v = decord.VideoReader(str(R / m[int(i)]["video_path"]), num_threads=1)
        fr = {t: v[t].asnumpy() for t in (0, 12, 32, 63)}
        orig.append({"frames": fr, "px": [int(sand_mask(fr[t]).sum()) for t in (0, 63)], "off": int((sand_mask(fr[63]) & ~tm).sum())})
    res["acwm"] = {"px_f0_median": float(np.median([o["px"][0] for o in orig])), "C1_median": float(np.median([o["px"][1] / o["px"][0] for o in orig])),
                   "C3_share_gt5pct": float(np.mean([o["off"] / o["px"][0] > 0.05 for o in orig]))}
    sim = Sim({"radius": a.radius, "layers": a.layers[0], "nx1": a.nx1})
    for L in a.layers:
        nx1, px_t = tune_nx(sim, a.radius, L, a.nx1, tm)
        sim.cfg = {"radius": a.radius, "layers": L, "nx1": nx1}
        cfg = sim.cfg
        rows, t0 = [], time.time()
        for k, i in enumerate(idx):
            poses = poses_from_original(m[int(i)]["actions"].numpy())
            fr, rec, ok, ms = run_episode(sim, 1.0, 7_000 + int(i), poses=poses, tmask=tm)
            o = orig[k]
            iou = [float((ms[t] & sand_mask(o["frames"][t])).sum() / max((ms[t] | sand_mask(o["frames"][t])).sum(), 1)) for t in (12, 32, 63) if t < len(ms)]
            rows.append({"ok": ok, "px0": rec["sand_px"][0], "C1": rec["sand_px"][-1] / max(rec["sand_px"][0], 1), "C2": iou, "C3": rec["sand_px_off"][-1] / max(rec["sand_px"][0], 1),
                         "n": rec["n_particles"], "area_f0": rec["area_f0"], "h99_f0": rec["h99_f0"]})
            if k < 4:
                cv2.imwrite(str(out / f"r{a.radius}_L{L}_ep{int(i)}.png"), cv2.cvtColor(np.concatenate([np.concatenate([o["frames"][t] for t in (0, 32, 63)], 1), np.concatenate([fr[t] for t in (0, 32, 63)], 1)], 0), cv2.COLOR_RGB2BGR))
        secs = (time.time() - t0) / len(idx)
        px0 = np.array([r["px0"] for r in rows], float)
        C1 = np.array([r["C1"] for r in rows])
        C2 = np.array([np.mean(r["C2"]) for r in rows])
        C3 = np.array([r["C3"] for r in rows])
        res["layers"][str(L)] = {"nx1": nx1, "px_tuned": px_t, "n_particles": rows[0]["n"], "ok": int(sum(r["ok"] for r in rows)), "px0_median": float(np.median(px0)), "px0_vs_target": float(np.median(px0) / TARGET_PX - 1),
                                 "px0_within_10pct": bool(abs(np.median(px0) / TARGET_PX - 1) <= 0.10), "area_f0_median": float(np.median([r["area_f0"] for r in rows])),
                                 "h99_f0_median": float(np.median([r["h99_f0"] for r in rows])), "C1_median": float(np.median(C1)), "C1_q05_q95": [float(np.quantile(C1, .05)), float(np.quantile(C1, .95))],
                                 "C2_mean": float(C2.mean()), "C3_share_gt5pct": float((C3 > .05).mean()), "C3_median": float(np.median(C3)), "seconds_per_episode_64f": round(secs, 2)}
        write_json(str(out / f"cfg_r{a.radius}_L{L}.json"), cfg)
        print(L, json.dumps(res["layers"][str(L)]), flush=True)
        write_json(str(out / f"calibrate_r{a.radius}.json"), res)
    return 0


def bench(a):
    """generation time of the config (--config) per amount (a.per episodes with the train law) and the projected hours for the S counts and for the design's 3,400 episodes (8.1)"""
    sim = Sim(load_cfg(a.config))
    tm = table_mask()
    secs = {}
    for name, amt in AMOUNTS:
        t0 = time.time()
        for i in range(a.per):
            run_episode(sim, amt, seed_of(f"{name}_train", i), tmask=tm)
        secs[name] = (time.time() - t0) / a.per
        print(name, round(secs[name], 2), flush=True)
    n = counts(False)
    tot = sum(secs[k.rsplit("_", 1)[0]] * v for k, v in n.items())
    mean = float(np.mean(list(secs.values())))
    res = {"cfg": load_cfg(a.config), "seconds_per_episode": {k: round(v, 2) for k, v in secs.items()}, "episodes_S": sum(n.values()), "projected_hours_S_one_worker": round(tot / 3600, 2),
           "projected_hours_3400_mean_amount": round(3400 * mean / 3600, 2), "note": "one worker, the GPU of this run, rendering and encoding of the mp4 not included (about 1 s per episode)"}
    write_json(os.path.join(a.out, "bench.json"), res)
    print(json.dumps(res), flush=True)
    return 0


def colors(a):
    """rendered colour of the sand and the table in the current constants (median RGB of the sand mask, a table pixel)"""
    sim = Sim(load_cfg(a.config))
    fr, rec, ok, ms = run_episode(sim, 1.0, 1, settle=SETTLE)
    f = fr[0]
    print(json.dumps({"sand_median_rgb": np.median(f[ms[0]], 0).tolist(), "table_pixel_rgb": f[220, 256].tolist(), "target": {"sand": [77, 219, 253], "table": [226, 224, 225]}, "sand_px": int(ms[0].sum())}), flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    ap.add_argument("out")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--splits", default="")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--claim", action="store_true")
    ap.add_argument("--name", default="")
    ap.add_argument("--config", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--per", type=int, default=20)
    ap.add_argument("--vcam", action="store_true")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--colors", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--list_acwm", action="store_true")
    ap.add_argument("--radius", type=float, default=DEFAULT_CFG["radius"])
    ap.add_argument("--nx1", type=int, default=DEFAULT_CFG["nx1"])
    ap.add_argument("--layers", type=int, nargs="+", default=[DEFAULT_CFG["layers"]])
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--clean_claims", action="store_true")
    a = ap.parse_args(argv)
    num = counts(a.full)
    splits = [s for s in (a.splits.split(",") if a.splits else num) if s]
    for s in splits:
        split_parts(s)
        if s not in num:
            raise SystemExit(f"{s} has no count")
    if a.n:
        num = {s: a.n for s in num}
    if a.status:
        print(json.dumps(G.status(a.out, splits, num)), flush=True)
        return 0
    if a.merge:
        print(json.dumps(G.merge(a.out, splits)), flush=True)
        return 0
    if a.clean_claims:
        print(json.dumps({"removed": G.clean_claims(a.out, splits, num)}), flush=True)
        return 0
    if a.list_acwm:
        R, idx, m = load_acwm_episodes()
        names = [m[int(i)]["video_path"] for i in idx]
        print(json.dumps({"dir": str(R), "files": ["metadata.pt"] + names, "episodes": [int(i) for i in idx]}), flush=True)
        return 0
    if a.calibrate:
        return calibrate(a)
    if a.vcam:
        return v_cam(a)
    if a.colors:
        return colors(a)
    if a.bench:
        return bench(a)
    if a.smoke:
        return smoke(a)
    return generate(a, splits, num)


if __name__ == "__main__":
    sys.exit(main())
