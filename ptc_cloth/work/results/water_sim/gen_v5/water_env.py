"""water_sim: pouring water with a Kuka arm in PyFleX (scene 17 yz_FluidPour of the patched cloth build), after the PyFleX example
test_FluidManip_wKuka.py (design results/lab/design/20261209_multi_amount/design.md 10.3, 12 and 13; Coder1 2026-12-08).
v2 (after the calibration of results/water_sim/gen): the camera is 0.5 to the left (the tilted cup left the screen), the fluid surface is drawn by default
(design 13), the cup's pixels are those inside its projected outline, and water outside both vessels is split into settled (below the box rim) and in the air.
v3 (design 22, step 1): the tilt rate is capped at 0.8 deg per solver step (1.2 before), for a thinner stream.
v4 (design 24, step 1): the tilt starts in frames 4-10 (8-14 before), so that the pouring is not late.
v5 (2026-12-09, Lab): only the validity check of an episode changed (invalid()). v4 rejected |coordinate| >= 20; splashed water that left the table slides on
the floor past 20 in the 276-frame episodes without any instability. Scene, actions, rendering and counts are those of v4.

One amount = the number of 13 x 13 particle layers in the pouring cup (AMOUNT_LAYERS); the cup (height 2.2, same for every amount) and the 3,125 particles in
the catching box are fixed. The pouring cup turns about a pivot H/8 above its centre (the spout then lands inside the box at every angle); the pivot moves in x and z (random walk, |delta| <= 0.01 per solver
step, as in the example) and the tilt follows a damped random walk to a target angle. One frame = SIM_PER_FRAME solver steps (1/60 s each), 16 fps videos.
Action of frame t (3 numbers) = pose(t+1) - pose(t): pivot dx, pivot dz, tilt d_theta in radians (positive = pouring towards +x)."""
import math
import os

import numpy as np
from PIL import Image, ImageDraw

os.environ.pop("DISPLAY", None)  # headless EGL goes through X11 when DISPLAY is set
import kuka_scene as K  # noqa: E402
from transformations import rotation_matrix  # noqa: E402

IMG, FPS, SIM_PER_FRAME = 512, 16, 4
N_FRAMES, N_FRAMES_LONG = 65, 276
SETTLE = 60  # solver steps before frame 0 (not recorded)
AMOUNT_LAYERS = {"a050": 6, "a075": 9, "a100": 12, "a125": 15, "a150": 18, "a200": 24, "a300": 36}  # layers of 13 x 13 particles; a100 = 2,028
LAYER = 13
SPACING, BORDER, TABLE_H, TABLE_SIZE = 0.055, 0.02, 1.2, 4.0
CUP_H = 2.2
CUP_SIZE = np.array([LAYER * SPACING - 0.06, CUP_H, LAYER * SPACING - 0.06])
PIVOT_Y, PIVOT_UP = 3.0, CUP_H / 8  # world height of the pivot; the pivot sits this far above the cup's centre
LIM_X, LIM_Z = (-0.80, -0.65), (-0.35, 0.35)  # the cup's right wall stays left of the box (outer edge -0.28)
CATCH_DIM = (25, 5, 25)
CATCH_POS = np.array([0.4, 0.7 / 2 + BORDER + TABLE_H, 0.0])
CATCH_SIZE = np.array([CATCH_DIM[0] * SPACING - 0.06, 0.7, CATCH_DIM[2] * SPACING - 0.06])
N_CATCH = CATCH_DIM[0] * CATCH_DIM[1] * CATCH_DIM[2]
VISCOSITY, COHESION = 0.2, 0.02
# tilt law (per solver step): still until frame START, then rate += U(-0.1, 0.1) - K_SPRING (angle - target) - K_DAMP rate, |rate| <= 0.8 deg
START_FRAMES, TARGET_DEG, MAX_DEG = (4, 10), (105.0, 115.0), 125.0
K_SPRING, K_DAMP, MAX_RATE, RATE_NOISE = 0.002, 0.09, 0.8, 0.1
WATER = np.array([0.529, 0.808, 0.98, 0.0], dtype=np.float32)
KUKA_SCALE, KUKA_POS, KUKA_ORN = 4.5, [-3.5, 0.14, 0.0], [-0.70710678, 0.0, 0.0, 0.70710678]
WHITE, ORANGE, DARK = (0.92, 0.92, 0.92), (1.0, 0.42, 0.04), (0.25, 0.25, 0.25)
LINK_COLORS = [DARK, WHITE, WHITE, ORANGE, WHITE, WHITE, ORANGE, DARK]
FRAME_COLOR, TABLE_COLOR = np.array([0.72, 0.72, 0.72], np.float32), np.array([0.95, 0.95, 0.93], np.float32)
CAM_POS, CAM_FOV = np.array([-0.5, 1.5 + TABLE_H, 5.0]), math.pi / 4  # looks towards -z, no pitch
DRAW_MESH = int(os.environ.get("WS_DRAW_MESH", "1"))  # 1: fluid surface (design 13); 0: particles drawn as points
Z_AXIS = np.array([0.0, 0.0, 1.0])


def trajectory(seed, n_frames=N_FRAMES):
    """pivot x, pivot z and tilt (deg) after every solver step of the whole episode, index 0 = frame 0; length (n_frames - 1) * SIM_PER_FRAME + 1.
    The same seed gives the same first part for every n_frames and every amount."""
    rng = np.random.default_rng(seed)
    x, z = rng.uniform(*LIM_X), rng.uniform(*LIM_Z)
    start = int(rng.integers(START_FRAMES[0], START_FRAMES[1] + 1)) * SIM_PER_FRAME
    target = rng.uniform(*TARGET_DEG)
    n = (n_frames - 1) * SIM_PER_FRAME + 1
    xs, zs, angs = np.empty(n), np.empty(n), np.empty(n)
    xs[0], zs[0], angs[0] = x, z, 0.0
    dx = dz = rate = 0.0
    for i in range(1, n):
        u = rng.uniform(-1.0, 1.0, 3)  # drawn every step, so the sequence does not depend on the branch
        dx = float(np.clip(dx + 0.002 * u[0] - (x - sum(LIM_X) / 2) * 0.002, -0.01, 0.01))
        dz = float(np.clip(dz + 0.003 * u[1] - (z - sum(LIM_Z) / 2) * 0.003, -0.01, 0.01))
        x = float(np.clip(x + dx, *LIM_X))
        z = float(np.clip(z + dz, *LIM_Z))
        ang = angs[i - 1]
        if i > start:
            rate = float(np.clip(rate + RATE_NOISE * u[2] - K_SPRING * (ang - target) - K_DAMP * rate, -MAX_RATE, MAX_RATE))
            ang = float(min(max(ang + rate, 0.0), MAX_DEG))
        xs[i], zs[i], angs[i] = x, z, ang
    return xs, zs, angs


def actions_of(xs, zs, angs):
    """(n_frames - 1, 3) float32: dx, dz, d_theta (rad) from frame t to frame t + 1"""
    f = slice(0, None, SIM_PER_FRAME)
    return np.stack([np.diff(xs[f]), np.diff(zs[f]), np.deg2rad(np.diff(angs[f]))], 1).astype(np.float32)


def rot(deg):
    """3x3 world-from-cup rotation of a tilt of deg towards +x"""
    return rotation_matrix(np.deg2rad(-deg), Z_AXIS)[:3, :3]


def cup_centre(x, z, deg):
    return np.array([x, PIVOT_Y, z]) - rot(deg) @ np.array([0.0, PIVOT_UP, 0.0])


def cup_boxes(x, z, deg):
    return K.calc_container_boxes(pos=cup_centre(x, z, deg), angle=np.deg2rad(-deg), direction=Z_AXIS, size=CUP_SIZE, border=BORDER)


def catch_boxes():
    return K.calc_container_boxes(pos=CATCH_POS, angle=0.0, direction=Z_AXIS, size=CATCH_SIZE, border=BORDER)


def scene_params(layers, x, z):
    c = cup_centre(x, z, 0.0)
    return np.array([c[0] - (LAYER - 1) / 2 * SPACING, c[1] - CUP_H / 2, c[2] - (LAYER - 1) / 2 * SPACING, LAYER, layers, LAYER,
                     CATCH_POS[0] - (CATCH_DIM[0] - 1) / 2 * SPACING, BORDER + TABLE_H, CATCH_POS[2] - (CATCH_DIM[2] - 1) / 2 * SPACING,
                     *CATCH_DIM, DRAW_MESH, VISCOSITY, COHESION], dtype=np.float32)


def counts(p, x, z, deg, n_pour):
    """particles of the pouring cup's water: still in the cup, in the catching box (poured), settled outside both (below the box rim), in the air outside both
    (above the rim: the stream and splashes); of the box's water: outside the box"""
    loc = (p - cup_centre(x, z, deg)) @ rot(deg)
    tol = 0.04
    in_cup = (np.abs(loc[:, 0]) < CUP_SIZE[0] / 2 + tol) & (loc[:, 1] > -CUP_H / 2 - tol) & (loc[:, 1] < CUP_H / 2 + tol) & (np.abs(loc[:, 2]) < CUP_SIZE[2] / 2 + tol)
    d = p - CATCH_POS
    in_box = (np.abs(d[:, 0]) < CATCH_SIZE[0] / 2 + tol) & (d[:, 1] > -CATCH_SIZE[1] / 2 - tol) & (d[:, 1] < CATCH_SIZE[1] / 2 + 0.06) & (np.abs(d[:, 2]) < CATCH_SIZE[2] / 2 + tol)
    in_box &= ~in_cup
    src = np.arange(len(p)) < n_pour
    out = src & ~in_cup & ~in_box
    air = out & (p[:, 1] > CATCH_POS[1] + CATCH_SIZE[1] / 2)
    return (int((src & in_cup).sum()), int((src & in_box).sum()), int((out & ~air).sum()), int(air.sum()), int((~src & ~in_box).sum()))


def project(pts):
    """pixel (u, v) of world points for the fixed camera"""
    f = (IMG / 2) / math.tan(CAM_FOV / 2)
    d = CAM_POS[2] - pts[:, 2]
    return np.stack([IMG / 2 + f * (pts[:, 0] - CAM_POS[0]) / d, IMG / 2 - f * (pts[:, 1] - CAM_POS[1]) / d], 1)


def box_region():
    """pixel rectangle (u0, v0, u1, v1) of the catching box on the screen"""
    h = CATCH_SIZE / 2 + BORDER
    corners = CATCH_POS + np.array([[sx * h[0], sy * h[1], sz * h[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    uv = project(corners)
    return tuple(int(v) for v in (np.floor(uv[:, 0].min()), np.floor(uv[:, 1].min()), np.ceil(uv[:, 0].max()), np.ceil(uv[:, 1].max())))


def water_mask(img):
    a = img.astype(np.int16)
    return (a[..., 2] - a[..., 0] > 40) & (a[..., 2] - a[..., 1] > 5)


def cup_outline(x, z, deg):
    """convex outline (pixels) of the pouring cup's eight outer corners"""
    h = CUP_SIZE / 2 + BORDER
    corners = cup_centre(x, z, deg) + np.array([[sx * h[0], sy * h[1], sz * h[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) @ rot(deg).T
    pts = sorted(map(tuple, project(corners).tolist()))
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])  # noqa: E731

    def half(points):
        out = []
        for q in points:
            while len(out) >= 2 and cross(out[-2], out[-1], q) <= 0:
                out.pop()
            out.append(q)
        return out[:-1]

    return half(pts) + half(pts[::-1])


def mask_counts(img, x, z, deg):
    """water pixels in the whole frame, inside the catching box's screen rectangle (without the cup), and inside the cup's outline"""
    m = water_mask(img)
    canvas = Image.new("1", (IMG, IMG), 0)
    ImageDraw.Draw(canvas).polygon(cup_outline(x, z, deg), fill=1)
    cup = np.array(canvas, dtype=bool)
    u0, v0, u1, v1 = box_region()
    box = np.zeros_like(m)
    box[max(v0, 0):v1, max(u0, 0):u1] = True
    return int(m.sum()), int((m & box & ~cup).sum()), int((m & cup).sum())


MAX_HEIGHT, MAX_AWAY = 20.0, 200.0  # water sliding on the floor moved about 0.1 per frame: far below MAX_AWAY in 276 frames


def invalid(pts):
    """a broken simulation: a coordinate that is not finite, a particle higher than MAX_HEIGHT, or |x| or |z| >= MAX_AWAY"""
    return not (np.isfinite(pts).all() and pts[:, 1].max() <= MAX_HEIGHT and np.abs(pts[:, [0, 2]]).max() < MAX_AWAY)


class WaterPourEnv:
    def __init__(self):
        import pybullet_data  # noqa: PLC0415
        import pyflex  # noqa: PLC0415
        self.p = pyflex
        self.meshes = os.path.join(pybullet_data.getDataPath(), "kuka_iiwa", "meshes")
        pyflex.set_screenWidth(IMG)
        pyflex.set_screenHeight(IMG)
        pyflex.init(True)

    def reset(self, layers, x, z):
        p = self.p
        p.set_scene(17, scene_params(layers, x, z))
        p.set_fluid_color(WATER)
        if not DRAW_MESH:  # points take the colour of their phase group 0
            p.set_color(np.array([0, *WATER[:3]], dtype=np.float32))
        self.kuka = K.KukaFleXContainer()
        self.kuka.add_kuka(rest_pos=KUKA_POS, rest_orn=KUKA_ORN, scaling=KUKA_SCALE)
        for i in range(8):
            p.add_mesh(os.path.join(self.meshes, f"link_{i}.obj"), KUKA_SCALE, 0, np.array(LINK_COLORS[i], np.float32),
                       np.zeros(3, np.float32), np.array([0, 0, 0, 1], np.float32), False)
        self._ee(x, z, 0.0)
        self.table = K.calc_table_shapes(TABLE_SIZE, BORDER, TABLE_H)
        for half, c, q in self.table:
            p.add_box(np.array(half, np.float32), np.array(c, np.float32), np.array(q, np.float32), 0, TABLE_COLOR)
        pour, hide_p = cup_boxes(x, z, 0.0)
        self.catch, hide_c = catch_boxes()
        for half, c, q in pour + self.catch:
            p.add_box(np.array(half, np.float32), np.array(c, np.float32), np.array(q, np.float32), 0, FRAME_COLOR)
        p.set_hideShapes(np.concatenate([np.zeros(8), np.zeros(len(self.table)), hide_p, hide_c]).astype(np.float32))
        p.set_camPos(CAM_POS.astype(np.float32))
        p.set_camAngle(np.zeros(3, np.float32))
        self.pose = (x, z, 0.0)
        self.n_pour = LAYER * LAYER * layers
        for _ in range(SETTLE):
            self.step(x, z, 0.0)

    def _ee(self, x, z, deg):
        e, o = K.calc_kuka_ee_state(pos=cup_centre(x, z, deg), angle=np.deg2rad(-deg), direction=Z_AXIS, size=CUP_SIZE, border=BORDER)
        self.kuka.set_ee_state(pos=e, orn=o)

    def step(self, x, z, deg):
        """one solver step; the cup goes from the last pose to (x, z, deg)"""
        self._ee(x, z, deg)
        st = [row for row in self.kuka.get_link_state()]
        for _, c, q in self.table:
            st.append(np.concatenate([c, c, q, q]))
        for (_, c, q), (_, c0, q0) in zip(cup_boxes(x, z, deg)[0], cup_boxes(*self.pose)[0]):
            st.append(np.concatenate([c, c0, q, q0]))
        for _, c, q in self.catch:
            st.append(np.concatenate([c, c, q, q]))
        self.p.set_shape_states(np.array(st, dtype=np.float32))
        self.p.step()
        self.pose = (x, z, deg)

    def render(self):
        img = self.p.render().reshape(IMG, IMG, 4)[..., :3]
        return np.clip(np.rint(img), 0, 255).astype(np.uint8)

    def positions(self):
        return np.array(self.p.get_positions(), dtype=np.float32).reshape(-1, 4)[:, :3]

    def episode(self, amount, seed, n_frames=N_FRAMES, keep_positions=False):
        """frames (n, IMG, IMG, 3), actions (n - 1, 3), info (per-frame counts and mask pixels), positions (n, N, 3) float16 or None"""
        xs, zs, angs = trajectory(seed, n_frames)
        self.reset(AMOUNT_LAYERS[amount], xs[0], zs[0])
        frames, pos, per = [], [], []
        for f in range(n_frames):
            if f:
                for s in range((f - 1) * SIM_PER_FRAME + 1, f * SIM_PER_FRAME + 1):
                    self.step(xs[s], zs[s], angs[s])
            i = f * SIM_PER_FRAME
            frames.append(self.render())
            pts = self.positions()
            if invalid(pts):
                return None, None, dict(fail=f"unstable at frame {f}"), None
            per.append(counts(pts, xs[i], zs[i], angs[i], self.n_pour) + mask_counts(frames[-1], xs[i], zs[i], angs[i]))
            if keep_positions:
                pos.append(pts.astype(np.float16))
        per = np.array(per)
        info = dict(fail="", n_pour=self.n_pour, n_particles=int(len(pts)), in_cup=per[:, 0].tolist(), poured=per[:, 1].tolist(), spilled=per[:, 2].tolist(),
                    in_air=per[:, 3].tolist(), box_out=per[:, 4].tolist(), water_px=per[:, 5].tolist(), box_px=per[:, 6].tolist(), cup_px=per[:, 7].tolist())
        return np.stack(frames), actions_of(xs, zs, angs), info, (np.stack(pos) if keep_positions else None)
