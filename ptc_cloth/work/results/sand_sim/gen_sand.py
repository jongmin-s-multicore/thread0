#!/usr/bin/env python3
"""gen_sand.py: sand_sim, PyFleX sand pushed by a board, several amounts (design results/lab/design/20261209_multi_amount/design.md 1, 3, 10.2, 11, 12.1-12.5;
Lab 2026-12-08; Coder0). The scene is yz_GranularManip (scene 18) of the patched copy tools/pyflex_sand (granularmanip.patch: the 7-argument Initialize; a particle
grid dim_x x dim_y x dim_z with a jitter instead of the example's box mesh). Needs a GPU for the EGL rendering.

Amounts (design 11, 14.1): particle grids of spacing radius 0.075 centred on the origin, low slabs with the height about 1/3 of the base (ratio 10/28 within
  5.2 %), each within 2 % of amount x 7,840 (the 1.0 grid):
  a050 (22, 8, 22) 3,872   a075 (26, 9, 25) 5,850   a100 (28, 10, 28) 7,840   a125 (30, 11, 30) 9,900   a150 (33, 11, 32) 11,616
  a200 (35, 13, 35) 15,925  a300 (41, 14, 41) 23,534
Splits (design 1.3, 1.4; <size>_train / _test / _dec): S (default) train a100 900 (single), a075 300, a150 300 (multi = a075, the first 300 of a100, a150),
  test 50 of every amount, dec 150 of every amount; --full doubles every number. Test episodes have 276 frames (design 12.1), train and dec 65.
Initial shape (design 19.1, 20): the low slab grid with every particle moved by a uniform jitter of +-JITTER_FRAC (0.2) radius per axis (default_rng([seed, 47])),
  its lowest layer 2 radius above the table, then dropped and settled for SETTLE pyflex steps with the board far away; frame 0 is the settled state.
  V-collapse (19.1, 20, 21), per episode: collapse_disp = median over particles of |frame-0 position - position after the jitter| >= 0.5 radius; height_diff_p99 =
  the 99th percentile of |difference| of the max particle height of neighbouring table cells (side 0.15; empty cells 0; pairs with at least one occupied cell)
  < 0.225. --sweep finds the smallest settle (120, 180, ... 480) where three episodes of every amount pass V-collapse and V-settle.
Board (design 12.3 and the ACWM Push Sand actions): half edges (0.4, 0.9, 0.05) (thin axis = its local z), centre height 0.9, yaw about y with
  quat (0, sin(yaw/2), 0, cos(yaw/2)); yaw = atan2(vx, vz) of the push direction (the ACWM convention).
  Path: start at radius 2.3 (random angle; design 14.1, outside the 3.0 slab's half diagonal 2.12), facing the origin; REST = 4 still frames; then pushes: for each, a waypoint (first: uniform in the disk of radius 0.6;
  later: uniform in the disk of radius 1.8, at least 1.4 from the board, preferring a turn of at most 75 degrees: up to 100 draws, else the last), turn on the spot at
  most 4.5 deg per frame until facing it, then move 0.117 per frame (below the clip 0.16) to it. 65 frames: 3 pushes; 276 frames: 13 pushes (3 x 275 / 64 rounded);
  the path is cut at the last frame, or held still when the pushes end early.
  One frame = STEPS_PER_FRAME = 6 pyflex.step (1/10 s at 60 Hz, ACWM videos are 10 fps); the board moves linearly within a frame.
Action stored per frame t (T = frames - 1): (dx, dz, dyaw) of the board from frame t to t + 1 (yaw difference wrapped to (-pi, pi]), float32 (T, 3).
Seeds: 100,000,000 + 1,000,000 x amount index + (train 0, test 500,000, dec 700,000) + episode number + 10,000 x attempt; the board path from
  default_rng([seed, 31]). An episode with a non-finite or far particle (|p| >= 20) is drawn again with the next attempt (at most 10; cloth_sim's rule).
Video: 512 x 512, 16 fps, h264 yuv420p crf 23 (cloth_sim's call). Camera (4.5, 5.5, 4.5) looking with yaw 45 deg, pitch -40 deg; light from (0.1, 5, 0.1).
Mask (design 12.5): HSV hue 15-35, saturation >= 40, value > 60 on the RGB frame.
Per episode <out>/<split>/episode_%05d.mp4 and .meta/episode_%05d.json: video_path, actions (T, 3), poses (frames, 3: x, z, yaw), length, seed, attempt, amount,
  n_particles, dims, jitter, settle_steps, steps_per_frame, settle_speed_f3 (mean particle displacement per frame from frame 2 to 3, V-settle: < 0.1 x radius),
  touch_fraction (share of frames 1.. in which at least TOUCH_MIN = 10 particles are within radius of the board, V-push), touch_counts (per frame),
  pile_f0 {r50, r99, rmax (horizontal distance from the centre), h99 (height)} of the settled sand, start_overlap (particles at the board's start pose),
  board_start_in_view (the 8 corners of the board at its start pose project inside the image, pyflex view and projection matrices; V-view), px_f0, px_f3, px_last (mask pixels), gen_worker, gen_host,
  gen_gpu_name, pyflex_so_sha256, gen_utc, t_s. `merge` writes <split>/metadata.pt (list of dicts, actions float32 tensor; torch.load weights_only=True).
usage:  python gen_sand.py <out> [--full] [--splits a100_train,...] [--n N] [--claim --name w1]
        python gen_sand.py <out> --smoke [--per 20]      the smoke of design 5 / 11: per amount `per` 65-frame episodes into <out>, frame-0 PNGs and checks.json
        python gen_sand.py <out> --status | --merge | --clean_claims
env: PYFLEXROOT=<tools/pyflex_sand/PyFleX>, PYTHONPATH=<its bindings/build>; ffmpeg on PATH.
"""
import argparse
import glob
import hashlib
import json
import os
import socket
import subprocess
import sys
import time

import numpy as np

RADIUS = 0.075
AMOUNTS = (("a050", 0.5, (22, 8, 22)), ("a075", 0.75, (26, 9, 25)), ("a100", 1.0, (28, 10, 28)), ("a125", 1.25, (30, 11, 30)),
           ("a150", 1.5, (33, 11, 32)), ("a200", 2.0, (35, 13, 35)), ("a300", 3.0, (41, 14, 41)))
BASE_N = 28 * 10 * 28
SIZE = {n: (a, d) for n, a, d in AMOUNTS}
S_COUNTS = {"a100_train": 900, "a075_train": 300, "a150_train": 300, **{f"{n}_test": 50 for n, _, _ in AMOUNTS}, **{f"{n}_dec": 150 for n, _, _ in AMOUNTS}}
KIND_OFF = {"train": 0, "test": 500_000, "dec": 700_000}
FRAMES = {"train": 65, "dec": 65, "test": 276}
PUSHES = {65: 3, 276: 13}
SEED_BASE = 100_000_000
JITTER_FRAC = 0.2
SETTLE = 120
SWEEP = (120, 180, 240, 300, 360, 420, 480)
CELL, HEIGHT_DIFF_MAX, DISP_MIN = 2 * RADIUS, 3 * RADIUS, 0.5 * RADIUS
STEPS_PER_FRAME = 6
REST = 4
SPEED, TURN = 0.117, np.deg2rad(4.5)
START_R, WAY_FIRST_R, WAY_R, WAY_MIN = 2.3, 0.6, 1.8, 1.4
TURN_PREF = np.deg2rad(75.0)
CLIP = 0.16
HALF = np.array([0.4, 0.9, 0.05])
BOARD_Y = 0.9
IMG, FPS = 512, 16
MAX_ATTEMPTS = 10
FAR = 20.0
CAM_POS = np.array([4.5, 5.5, 4.5])
CAM_ANGLE = np.array([np.deg2rad(45.0), -np.deg2rad(40.0), 0.0])


def sand_mask(rgb):
    import cv2
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb, np.uint8), cv2.COLOR_RGB2HSV)
    return (hsv[..., 0] >= 15) & (hsv[..., 0] <= 35) & (hsv[..., 1] >= 40) & (hsv[..., 2] > 60)


# ------------------------------------------------------------------ names, seeds
def split_parts(split):
    size, kind = split.rsplit("_", 1)
    if size not in SIZE or kind not in KIND_OFF:
        raise SystemExit(f"unknown split {split}")
    return size, kind


def counts(full):
    return {k: v * (2 if full else 1) for k, v in S_COUNTS.items()}


def seed_of(split, i, attempt=0):
    size, kind = split_parts(split)
    idx = [n for n, _, _ in AMOUNTS].index(size)
    return SEED_BASE + 1_000_000 * idx + KIND_OFF[kind] + int(i) + 10_000 * attempt


# ------------------------------------------------------------------ the board path
def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def board_path(rng, frames):
    """(frames, 3) float64 poses x, z, yaw"""
    th = rng.uniform(0, 2 * np.pi)
    p = START_R * np.array([np.cos(th), np.sin(th)])
    yaw = np.arctan2(-p[0], -p[1])
    poses = [(p[0], p[1], yaw)] * (REST + 1)
    first = True
    for _ in range(PUSHES[frames]):
        if len(poses) >= frames:
            break
        for _try in range(100):
            r = np.sqrt(rng.uniform()) * (WAY_FIRST_R if first else WAY_R)
            a = rng.uniform(0, 2 * np.pi)
            w = r * np.array([np.cos(a), np.sin(a)])
            d = w - p
            if np.linalg.norm(d) < (0.3 if first else WAY_MIN):
                continue
            if first or abs(wrap(np.arctan2(d[0], d[1]) - yaw)) <= TURN_PREF:
                break
        first = False
        d = w - p
        target = np.arctan2(d[0], d[1])
        while abs(wrap(target - yaw)) > 1e-9 and len(poses) < frames:
            yaw = wrap(yaw + np.clip(wrap(target - yaw), -TURN, TURN))
            poses.append((p[0], p[1], yaw))
        dist = np.linalg.norm(w - p)
        u = (w - p) / max(dist, 1e-12)
        while dist > 1e-9 and len(poses) < frames:
            step = min(SPEED, dist)
            p = p + step * u
            dist -= step
            poses.append((p[0], p[1], yaw))
    while len(poses) < frames:
        poses.append(poses[-1])
    return np.array(poses[:frames])


def actions_of(poses):
    d = np.diff(poses, axis=0)
    d[:, 2] = wrap(d[:, 2])
    return d.astype(np.float32)


TOUCH_MIN = 10          # a frame "touches" when at least this many particles are within RADIUS of the board (a single stray grain does not count)


def board_corners(x, z, yaw):
    """the 8 corners of the board at pose (x, z, yaw), world coordinates"""
    c, s = np.cos(yaw), np.sin(yaw)
    out = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                lx, ly, lz = sx * HALF[0], sy * HALF[1], sz * HALF[2]
                out.append((x + c * lx + s * lz, BOARD_Y + ly, z - s * lx + c * lz))
    return np.array(out)


def in_view(points, view, proj):
    """all points project inside the image; view and proj are pyflex's 16-vectors (column-major)"""
    V = np.asarray(view, np.float64).reshape(4, 4).T
    P = np.asarray(proj, np.float64).reshape(4, 4).T
    h = np.concatenate([points, np.ones((len(points), 1))], 1) @ (P @ V).T
    ndc = h[:, :2] / h[:, 3:]
    return bool((h[:, 3] > 0).all() and (np.abs(ndc) <= 1.0).all())


def touches(pos, x, z, yaw):
    """number of particles within RADIUS of the board box at pose (x, z, yaw)"""
    c, s = np.cos(yaw), np.sin(yaw)
    rel = pos - np.array([x, BOARD_Y, z])
    local = np.stack([c * rel[:, 0] - s * rel[:, 2], rel[:, 1], s * rel[:, 0] + c * rel[:, 2]], 1)
    return int((np.abs(local) <= HALF + RADIUS).all(1).sum())


def height_diff_p99(pos):
    """V-collapse (3): max height per table cell of side CELL (empty = 0); the 99th percentile of the neighbour differences of pairs with an occupied cell"""
    ij = np.floor(pos[:, [0, 2]] / CELL).astype(int)
    lo = ij.min(0) - 1
    ij -= lo
    H = np.zeros(ij.max(0) + 2)
    np.maximum.at(H, (ij[:, 0], ij[:, 1]), pos[:, 1])
    occ = np.zeros(H.shape, bool)
    occ[ij[:, 0], ij[:, 1]] = True
    d = [np.abs(np.diff(H, axis=a))[(occ[1:] | occ[:-1]) if a == 0 else (occ[:, 1:] | occ[:, :-1])] for a in (0, 1)]
    return float(np.percentile(np.concatenate(d), 99))


# ------------------------------------------------------------------ simulation
class Sim:
    def __init__(self):
        import pyflex
        self.pf = pyflex
        pyflex.set_screenWidth(IMG)
        pyflex.set_screenHeight(IMG)
        pyflex.set_light_dir(np.array([0.1, 5.0, 0.1]))
        pyflex.set_light_fov(70.0)
        pyflex.init(True)

    def reset(self, size, jitter_frac, seed):
        """-> particle positions after the jitter (design 19.1, 20)"""
        nx, ny, nz = SIZE[size][1]
        lo = (-(nx - 1) * RADIUS / 2, 2 * RADIUS, -(nz - 1) * RADIUS / 2)
        self.pf.set_scene(18, np.array([1.0, lo[0], lo[1], lo[2], 1.0, 1.0, RADIUS, nx, ny, nz, 0.0], np.float32))
        self.pf.set_camPos(CAM_POS)
        self.pf.set_camAngle(CAM_ANGLE)
        self.pf.add_box(HALF, np.array([30.0, -30.0, 30.0]), np.array([0.0, 0.0, 0.0, 1.0]), 0, np.ones(3) * 0.4)
        p = np.array(self.pf.get_positions(), np.float32).reshape(-1, 4)
        p[:, :3] += np.random.default_rng([seed, 47]).uniform(-jitter_frac * RADIUS, jitter_frac * RADIUS, size=(len(p), 3)).astype(np.float32)
        self.pf.set_positions(p.ravel())
        return p[:, :3].astype(np.float64)

    def board(self, x, z, yaw, prev=None):
        q = np.array([0.0, np.sin(yaw / 2), 0.0, np.cos(yaw / 2)])
        px, pz, pyaw = prev if prev is not None else (x, z, yaw)
        pq = np.array([0.0, np.sin(pyaw / 2), 0.0, np.cos(pyaw / 2)])
        s = np.zeros((1, 14))
        s[0, :3], s[0, 3:6], s[0, 6:10], s[0, 10:] = (x, BOARD_Y, z), (px, BOARD_Y, pz), q, pq
        self.pf.set_shape_states(s)

    def view_of(self, pose):
        try:
            return in_view(board_corners(*pose), self.pf.get_viewMatrix(), self.pf.get_projMatrix())
        except AttributeError:
            return None

    def particles(self):
        return np.asarray(self.pf.get_positions(), np.float64).reshape(-1, 4)[:, :3]

    def render(self):
        return np.asarray(self.pf.render(render_depth=True)).reshape(IMG, IMG, 5)[..., :3].astype(np.uint8)

    def step(self):
        self.pf.step()

    def n(self):
        return int(self.pf.get_n_particles())


def run_episode(sim, split, seed, jitter_frac=JITTER_FRAC, settle=SETTLE):
    """-> (frames uint8 (F, 512, 512, 3), record dict, ok)"""
    size, kind = split_parts(split)
    nf = FRAMES[kind]
    poses = board_path(np.random.default_rng([seed, 31]), nf)
    p_init = sim.reset(size, jitter_frac, seed)
    for _ in range(settle):
        sim.step()
    sim.board(*poses[0])
    frames, ok, touched, pos = [sim.render()], True, [], None
    prev_pos = sim.particles()
    finite = bool(np.isfinite(prev_pos).all() and np.abs(prev_pos).max() < FAR)
    collapse = float(np.median(np.linalg.norm(prev_pos - p_init, axis=1))) if finite and len(prev_pos) == len(p_init) else None
    hd99 = height_diff_p99(prev_pos) if finite else None
    r0 = np.linalg.norm(prev_pos[:, [0, 2]], axis=1)
    pile = {"r50": float(np.percentile(r0, 50)), "r99": float(np.percentile(r0, 99)), "rmax": float(r0.max()), "h99": float(np.percentile(prev_pos[:, 1], 99))}
    start_overlap = touches(prev_pos, *poses[0])
    view = sim.view_of(poses[0])
    speed3 = None
    for t in range(1, nf):
        a, b = poses[t - 1], poses[t]
        for k in range(1, STEPS_PER_FRAME + 1):
            w = k / STEPS_PER_FRAME
            wp = (k - 1) / STEPS_PER_FRAME
            cur = (a[0] + w * (b[0] - a[0]), a[1] + w * (b[1] - a[1]), a[2] + w * wrap(b[2] - a[2]))
            old = (a[0] + wp * (b[0] - a[0]), a[1] + wp * (b[1] - a[1]), a[2] + wp * wrap(b[2] - a[2]))
            sim.board(*cur, prev=old)
            sim.step()
        pos = sim.particles()
        if not np.isfinite(pos).all() or np.abs(pos).max() >= FAR:
            ok = False
            break
        if t == 3:
            speed3 = float(np.linalg.norm(pos - prev_pos, axis=1).mean())
        touched.append(touches(pos, *poses[t]))
        prev_pos = pos
        frames.append(sim.render())
    rec = {"actions": actions_of(poses).tolist(), "poses": np.round(poses, 6).tolist(), "length": len(frames), "n_particles": sim.n(),
           "settle_speed_f3": speed3, "collapse_disp": collapse, "height_diff_p99": hd99, "touch_fraction": float(np.mean(np.array(touched) >= TOUCH_MIN)) if touched else None, "touch_counts": touched,
           "pile_f0": pile, "start_overlap": start_overlap, "board_start_in_view": view, "jitter_frac": jitter_frac, "settle_steps": settle, "start_r": START_R,
           "steps_per_frame": STEPS_PER_FRAME}
    if ok:
        rec.update(px_f0=int(sand_mask(frames[0]).sum()), px_f3=int(sand_mask(frames[3]).sum()), px_last=int(sand_mask(frames[-1]).sum()))
    return np.stack(frames), rec, ok


def write_video(path, frames):
    tmp = path + ".part.mp4"
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{IMG}x{IMG}", "-r", str(FPS), "-i", "-", "-an",
           "-c:v", "libx264", "-preset", "medium", "-crf", "23", "-pix_fmt", "yuv420p", "-threads", "2", tmp]
    p = subprocess.run(cmd, input=np.ascontiguousarray(frames).tobytes(), capture_output=True)
    if p.returncode != 0:
        raise RuntimeError("ffmpeg failed: " + p.stderr.decode()[-500:])
    os.replace(tmp, path)


def write_json(p, d):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + f".tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(d, f)
    os.replace(tmp, p)


def paths(out, split, i):
    d = os.path.join(out, split)
    return d, os.path.join(d, f"episode_{i:05d}.mp4"), os.path.join(d, ".meta", f"episode_{i:05d}.json")


def is_done(out, split, i):
    _, mp4, meta = paths(out, split, i)
    return os.path.exists(mp4) and os.path.exists(meta)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def who_am_i(a):
    gpu = None
    try:
        idx = os.environ.get("EGL_GPU") or os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0] or "0"
        gpu = subprocess.run(["nvidia-smi", "-i", idx, "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, timeout=60).stdout.strip() or None
    except Exception:
        pass
    so = None
    try:
        import pyflex
        so = sha256(pyflex.__file__)
    except Exception:
        pass
    return {"gen_worker": a.name or "w", "gen_host": socket.gethostname(), "gen_gpu_name": gpu, "pyflex_so_sha256": so}


def make_one(sim, out, split, i, who, jitter_frac=JITTER_FRAC, settle=SETTLE):
    """try seeds until a stable episode; write mp4 + json; -> record"""
    size, _ = split_parts(split)
    t0 = time.time()
    for attempt in range(MAX_ATTEMPTS):
        seed = seed_of(split, i, attempt)
        frames, rec, ok = run_episode(sim, split, seed, jitter_frac, settle)
        if ok:
            break
    else:
        raise RuntimeError(f"{split} episode {i}: {MAX_ATTEMPTS} unstable attempts")
    d, mp4, meta = paths(out, split, i)
    os.makedirs(os.path.join(d, ".meta"), exist_ok=True)
    write_video(mp4, frames)
    rec.update(video_path=os.path.basename(mp4), seed=seed, attempt=attempt, amount=SIZE[size][0], dims=list(SIZE[size][1]),
               gen_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), t_s=round(time.time() - t0, 2), **who)
    write_json(meta, rec)
    return rec, frames


def tasks_of(splits, num):
    """design 14.2: the train splits first, then test, then dec; within a kind the number i of every split before i + 1"""
    out = []
    for kind in ("train", "test", "dec"):
        ss = [s for s in splits if s.endswith("_" + kind)]
        if ss:
            top = max(num[s] for s in ss)
            out += [(s, i) for i in range(top) for s in ss if i < num[s]]
    return out


def generate(a, splits, num):
    sim = Sim()
    who = who_am_i(a)
    done, t0 = 0, time.time()
    for split, i in tasks_of(splits, num):
        if is_done(a.out, split, i):
            continue
        if a.claim:
            cd = os.path.join(a.out, ".claim")
            os.makedirs(cd, exist_ok=True)
            try:
                os.close(os.open(os.path.join(cd, f"{split}_{i:05d}"), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            except FileExistsError:
                continue
        make_one(sim, a.out, split, i, who, a.jitter_frac, a.settle)
        done += 1
        if done % 20 == 0:
            print(f"[{who['gen_worker']}] {done} episodes, {(time.time() - t0) / done:.1f} s/episode", flush=True)
    print(f"[{who['gen_worker']}] done: {done} episodes, {time.time() - t0:.0f} s", flush=True)
    return 0


def status(out, splits, num):
    return {s: {"asked": num[s], "made": sum(is_done(out, s, i) for i in range(num[s]))} for s in splits}


def clean_claims(out, splits, num):
    n = 0
    for s, i in tasks_of(splits, num):
        f = os.path.join(out, ".claim", f"{s}_{i:05d}")
        if os.path.exists(f) and not is_done(out, s, i):
            os.remove(f)
            n += 1
    return n


def merge(out, splits):
    """<split>/metadata.pt from the .meta json files (number order, no gaps)"""
    import torch
    res = {}
    for split in splits:
        files = sorted(glob.glob(os.path.join(out, split, ".meta", "episode_*.json")))
        if not files:
            continue
        recs = []
        for j, f in enumerate(files):
            r = json.load(open(f))
            if r["video_path"] != f"episode_{j:05d}.mp4":
                raise SystemExit(f"{split}: episode numbers are not 0 .. {len(files) - 1}")
            r["actions"] = torch.tensor(r["actions"], dtype=torch.float32)
            r["poses"] = torch.tensor(r["poses"], dtype=torch.float32)
            recs.append(r)
        torch.save(recs, os.path.join(out, split, "metadata.pt"))
        res[split] = len(recs)
    return res


def smoke(a, per):
    """design 5 / 11 / 12: per amount `per` train episodes (65 frames) into <out>, frame-0 PNGs, checks.json (V-amount, V-settle, V-push, V-mask)"""
    import cv2
    if os.path.exists(os.path.join(a.out, "checks.json")):
        raise SystemExit(f"{a.out}/checks.json exists")
    sim = Sim()
    who = who_am_i(a)
    os.makedirs(a.out, exist_ok=True)
    res = {"radius": RADIUS, "jitter_frac": a.jitter_frac, "settle_steps": a.settle, "start_r": START_R, "amounts": {}}
    for size, amount, dims in AMOUNTS:
        recs, sheet = [], []
        t0 = time.time()
        for i in range(per):
            rec, frames = make_one(sim, a.out, f"{size}_train", i, who, a.jitter_frac, a.settle)
            recs.append(rec)
            if size in ("a100", "a300"):                       # V-collapse (2): every episode's frame 0 and last frame for the eye check
                sheet.append(np.concatenate([cv2.resize(frames[0][..., ::-1], (256, 256)), cv2.resize(frames[-1][..., ::-1], (256, 256))], 1))
            if i == 0:
                cv2.imwrite(os.path.join(a.out, f"{size}_frame0.png"), frames[0][..., ::-1])
                cv2.imwrite(os.path.join(a.out, f"{size}_last.png"), frames[-1][..., ::-1])
        if sheet:
            while len(sheet) % 4:
                sheet.append(np.zeros_like(sheet[0]))
            cv2.imwrite(os.path.join(a.out, f"{size}_sheet.png"), np.concatenate([np.concatenate(sheet[k:k + 4], 1) for k in range(0, len(sheet), 4)], 0))
        n = dims[0] * dims[1] * dims[2]
        disp = [r["collapse_disp"] for r in recs]
        hd = [r["height_diff_p99"] for r in recs]
        views = [r["board_start_in_view"] for r in recs]
        sp = [r["settle_speed_f3"] for r in recs]
        res["amounts"][size] = {"amount": amount, "dims": dims, "n_particles": recs[0]["n_particles"], "n_grid": n,
                                "amount_error": abs(n / (amount * BASE_N) - 1), "V-amount": bool(abs(n / (amount * BASE_N) - 1) <= 0.02 and recs[0]["n_particles"] == n),
                                "board_start_in_view_all": None if any(v is None for v in views) else bool(all(views)),
                                "settle_speed_f3_max": max(sp), "V-settle": bool(max(sp) < 0.1 * RADIUS),
                                "collapse_disp": disp, "height_diff_p99": hd, "V-collapse_1": bool(min(disp) >= DISP_MIN), "V-collapse_3": bool(max(hd) < HEIGHT_DIFF_MAX),
                                "touch_fraction_mean": float(np.mean([r["touch_fraction"] for r in recs])), "V-push": bool(np.mean([r["touch_fraction"] for r in recs]) >= 0.5),
                                "pile_r99_mean": float(np.mean([r["pile_f0"]["r99"] for r in recs])), "pile_rmax_max": float(max(r["pile_f0"]["rmax"] for r in recs)),
                                "pile_h99_mean": float(np.mean([r["pile_f0"]["h99"] for r in recs])), "start_overlap_max": int(max(r["start_overlap"] for r in recs)),
                                "px_f3_mean": float(np.mean([r["px_f3"] for r in recs])), "px_f0_mean": float(np.mean([r["px_f0"] for r in recs])),
                                "seconds_per_episode": round((time.time() - t0) / per, 2)}
        print(size, res["amounts"][size], flush=True)
    px = [res["amounts"][s]["px_f3_mean"] for s, _, _ in AMOUNTS]
    nn = [res["amounts"][s]["n_particles"] for s, _, _ in AMOUNTS]
    res["V-mask"] = {"order_ok": bool(all(x < y for x, y in zip(px, px[1:]))), "corr": float(np.corrcoef(px, nn)[0, 1])}
    res["V-mask"]["passed"] = bool(res["V-mask"]["order_ok"] and res["V-mask"]["corr"] >= 0.9)
    res["code_sha256"] = sha256(__file__)
    res.update(who)
    write_json(os.path.join(a.out, "checks.json"), res)
    print("wrote", os.path.join(a.out, "checks.json"), flush=True)
    return 0


def sweep(a, per=3):
    """design 19.1: the smallest settle of SWEEP where `per` episodes of every amount pass V-collapse (1), (3) and V-settle; r99 of 3.0x there -> start radius"""
    if os.path.exists(os.path.join(a.out, "sweep.json")):
        raise SystemExit(f"{a.out}/sweep.json exists")
    sim = Sim()
    os.makedirs(a.out, exist_ok=True)
    res = {"jitter_frac": a.jitter_frac, "per": per, "settle_steps_tried": list(SWEEP), "amounts": {}}
    for size, _, _ in AMOUNTS:
        rows = []
        for i in range(per):
            seed = seed_of(f"{size}_train", i)
            p_init = sim.reset(size, a.jitter_frac, seed)
            done, row = 0, {}
            for st in SWEEP:
                for _ in range(st - done):
                    sim.step()
                done = st
                for _ in range(2 * STEPS_PER_FRAME):
                    sim.step()
                before = sim.particles()
                for _ in range(STEPS_PER_FRAME):
                    sim.step()
                after = sim.particles()
                done += 3 * STEPS_PER_FRAME
                speed = float(np.linalg.norm(after - before, axis=1).mean())
                disp = float(np.median(np.linalg.norm(before - p_init, axis=1)))
                hd = height_diff_p99(before)
                r99 = float(np.percentile(np.linalg.norm(before[:, [0, 2]], axis=1), 99))
                row[st] = {"disp": disp, "hd99": hd, "speed": speed, "r99": r99, "pass": bool(disp >= DISP_MIN and hd < HEIGHT_DIFF_MAX and speed < 0.1 * RADIUS)}
            rows.append(row)
        first = next((st for st in SWEEP if all(r[st]["pass"] for r in rows)), None)
        res["amounts"][size] = {"first_passing_settle": first, "episodes": rows}
        print(size, "first passing settle", first, flush=True)
    firsts = [v["first_passing_settle"] for v in res["amounts"].values()]
    res["settle"] = None if any(f is None for f in firsts) else max(firsts)
    if res["settle"] is not None:
        r99 = max(r[res["settle"]]["r99"] for r in res["amounts"]["a300"]["episodes"])
        res["a300_r99"] = r99
        res["start_r"] = START_R if r99 <= 2.2 else round(r99 + 0.3, 2)
    write_json(os.path.join(a.out, "sweep.json"), res)
    print("settle", res["settle"], "a300 r99", res.get("a300_r99"), "start_r", res.get("start_r"), flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    ap.add_argument("out")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--splits", default="")
    ap.add_argument("--n", type=int, default=0, help="episodes per split (default: the split's count)")
    ap.add_argument("--claim", action="store_true")
    ap.add_argument("--name", default="")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--settle", type=int, default=SETTLE)
    ap.add_argument("--jitter_frac", type=float, default=JITTER_FRAC)
    ap.add_argument("--per", type=int, default=20)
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
        print(json.dumps(status(a.out, splits, num)), flush=True)
        return 0
    if a.merge:
        print(json.dumps(merge(a.out, splits)), flush=True)
        return 0
    if a.clean_claims:
        print(json.dumps({"removed": clean_claims(a.out, splits, num)}), flush=True)
        return 0
    if a.sweep:
        return sweep(a)
    if a.smoke:
        return smoke(a, a.per)
    return generate(a, splits, num)


if __name__ == "__main__":
    sys.exit(main())
