"""wacwm_env.py: PyFleX Pour Water matched to the ACWM Pour Water frames (design results/lab/design/20261209_water_acwm_match, 2, 12-15; Coder0 2026-12-09). Own file: gen_v5 is not changed
(kuka_scene.py and transformations.py of results/water_sim/gen_v5 are imported, read only).
Differences to gen_v5/water_env.py (every one has a reason in the design or in survey.md):
  - the cup turns about its own centre, as in the PyFleX example test_FluidManip_wKuka.py; centre height 1.3 + table height = 2.5, size (lx r - 0.06, cup_h, lz r - 0.06) with r = 0.055 and cup_h = 1.2
    (example lines 196-210); the pourer's x and z are drawn per episode from the example's ranges and stay fixed (the ACWM action has no x and z);
  - the box is empty (the second particle block holds the partial top layer of the cup's water instead of the box's water);
  - actions: the original ACWM (T, 4) action (0, dy, 0, dtheta), dtheta in rad is the change of the cup's rotation angle (negative = pouring towards +x), dy the change of the centre height; frame t to t + 1
    takes S solver steps with the pose moved in equal parts;
  - the camera of survey 3.1 (geom_fit.json): position (-0.003, 2.547, 4.572), pitch -5.47 deg (negative = looking down), vertical fov 45 deg (fixed in PyFleX), 360 x 360;
  - the background is white: pixels at the depth of the clear colour are set to 255 (render_depth), because the build never sets g_clearColor (black); cfg "bg" "depth" (default) or "render";
  - amount: the water height as a share of the cup height: share = fill_1x * a, in particle rows (one row = lx particles, lz rows per layer; layer pitch 0.055): rows = round(a * fill_1x * cup_h / 0.055 * lz).
Counts per frame (V-count): particles in the cup (inside the cup's box, the rim at the top without a margin, 0.04 at the sides and below), in the box, lost (below the table: y < 1.1), outside (the rest)."""
import math
import os
import sys
from pathlib import Path

import numpy as np

os.environ.pop("DISPLAY", None)                              # headless EGL goes through X11 when DISPLAY is set
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gen_v5"))
import kuka_scene as K  # noqa: E402
from transformations import rotation_matrix  # noqa: E402
sys.path.insert(0, str(HERE))
import wacwm_measure as M  # noqa: E402

IMG, FPS, N_FRAMES = 360, 10, 300
R_FLUID, BORDER, TABLE_H, TABLE_SIZE = 0.055, 0.02, 1.2, 4.0
Y_CUP = 1.3 + TABLE_H
CATCH_DIM = (25, 5, 25)
CATCH_POS = np.array([0.4, 0.7 / 2 + BORDER + TABLE_H, 0.0])
CATCH_SIZE = np.array([CATCH_DIM[0] * R_FLUID - 0.06, 0.7, CATCH_DIM[2] * R_FLUID - 0.06])
CAM_POS = np.array([-0.003, 2.547, 4.572], np.float32)
CAM_F = (IMG / 2) / math.tan(math.radians(22.5))             # f 434.6
KUKA_SCALE, KUKA_POS, KUKA_ORN = 4.5, [-3.5, 0.14, 0.0], [-0.70710678, 0.0, 0.0, 0.70710678]
WHITE, ORANGE, DARK = (0.92, 0.92, 0.92), (1.0, 0.42, 0.04), (0.25, 0.25, 0.25)
LINK_COLORS = [DARK, WHITE, WHITE, ORANGE, WHITE, WHITE, ORANGE, DARK]
Z_AXIS = np.array([0.0, 0.0, 1.0])
SIDE_TOL, BOX_TOP = 0.04, 0.06
BG_DEPTH = 100.0                                             # depth of any real object is a few units; the clear colour has the far plane's depth
MAX_HEIGHT, MAX_AWAY = 20.0, 200.0
LOST_Y = TABLE_H - 0.1
DEFAULT_CFG = {"lx": 12, "lz": 12, "cup_h": 1.2, "fill_1x": 0.3999, "cup_x": [-0.7, -0.6], "cup_z": [-0.35, 0.35], "S": 4, "viscosity": 0.2, "cohesion": 0.02, "settle": 60,
               "bg": "depth", "cam_pitch_deg": -5.47, "draw_mesh": 1, "water_color": [0.416, 0.659, 0.855], "table_color": [0.96, 0.94, 0.95], "frame_color": [0.72, 0.72, 0.72],
               "light_dir": None, "light_fov": None}


def load_cfg(path=None):
    import json
    cfg = dict(DEFAULT_CFG)
    if path:
        cfg.update(json.load(open(path)))
    return cfg


def cup_size(cfg):
    return np.array([cfg["lx"] * R_FLUID - 0.06, cfg["cup_h"], cfg["lz"] * R_FLUID - 0.06])


def rows_of(cfg, amount):
    """particle rows (lx particles each) of an amount: the water height as a share of the cup height is fill_1x * amount"""
    return int(round(amount * cfg["fill_1x"] * cfg["cup_h"] / R_FLUID * cfg["lz"]))


def n_particles(cfg, amount):
    return rows_of(cfg, amount) * cfg["lx"]


def pose_steps(actions, S, n_frames=None):
    """cup centre height and rotation angle (rad) after every solver step, index 0 = frame 0; length (n_frames - 1) * S + 1. actions: (T >= n_frames - 1, 4) the ACWM actions."""
    n_frames = n_frames or N_FRAMES
    a = np.asarray(actions, np.float64)
    if a.shape[0] < n_frames - 1 or a.shape[1] != 4 or np.abs(a[:, [0, 2]]).max() != 0.0:
        raise ValueError("an ACWM action is (T >= n_frames - 1, 4) with zero dimensions 0 and 2")
    y_f = Y_CUP + np.concatenate([[0.0], np.cumsum(a[:n_frames - 1, 1])])
    th_f = np.concatenate([[0.0], np.cumsum(a[:n_frames - 1, 3])])
    k = (np.arange((n_frames - 1) * S + 1) / S)
    i = np.minimum(k.astype(int), n_frames - 2)
    w = k - i
    return y_f[i] + w * (y_f[i + 1] - y_f[i]), th_f[i] + w * (th_f[i + 1] - th_f[i]), y_f, th_f


def rot(angle):
    return rotation_matrix(angle, Z_AXIS)[:3, :3]


def cup_boxes(cfg, x, y, z, angle):
    return K.calc_container_boxes(pos=np.array([x, y, z]), angle=angle, direction=Z_AXIS, size=cup_size(cfg), border=BORDER)


def catch_boxes():
    return K.calc_container_boxes(pos=CATCH_POS, angle=0.0, direction=Z_AXIS, size=CATCH_SIZE, border=BORDER)


def scene_params(cfg, rows, x, z):
    """15 numbers of scene 17: block 0 (full layers) and block 1 (the partial top layer), draw mesh, viscosity, cohesion"""
    lx, lz = cfg["lx"], cfg["lz"]
    full, kz = divmod(rows, lz)
    if full < 1:
        raise ValueError(f"{rows} rows: less than one layer")
    x0 = x - (lx - 1) / 2 * R_FLUID
    y0 = Y_CUP - cfg["cup_h"] / 2
    z0 = z - (lz - 1) / 2 * R_FLUID
    b1 = [x0, y0 + full * R_FLUID, z0 + (lz - kz) / 2 * R_FLUID, lx, 1, kz] if kz else [x0, y0 + full * R_FLUID, z0, 0, 0, 0]
    return np.array([x0, y0, z0, lx, full, lz, *b1, cfg["draw_mesh"], cfg["viscosity"], cfg["cohesion"]], dtype=np.float32)


def counts(cfg, p, x, y, z, angle):
    """(in cup, in box, outside, lost) of all particles: the four sum to the number of particles"""
    size = cup_size(cfg)
    loc = (p - np.array([x, y, z])) @ rot(angle)
    in_cup = (np.abs(loc[:, 0]) < size[0] / 2 + SIDE_TOL) & (loc[:, 1] > -size[1] / 2 - SIDE_TOL) & (loc[:, 1] < size[1] / 2) & (np.abs(loc[:, 2]) < size[2] / 2 + SIDE_TOL)
    d = p - CATCH_POS
    in_box = (np.abs(d[:, 0]) < CATCH_SIZE[0] / 2 + SIDE_TOL) & (d[:, 1] > -CATCH_SIZE[1] / 2 - SIDE_TOL) & (d[:, 1] < CATCH_SIZE[1] / 2 + BOX_TOP) & (np.abs(d[:, 2]) < CATCH_SIZE[2] / 2 + SIDE_TOL)
    in_box &= ~in_cup
    lost = (p[:, 1] < LOST_Y) & ~in_cup & ~in_box
    out = ~in_cup & ~in_box & ~lost
    return int(in_cup.sum()), int(in_box.sum()), int(out.sum()), int(lost.sum())


def invalid(pts):
    return not (np.isfinite(pts).all() and pts[:, 1].max() <= MAX_HEIGHT and np.abs(pts[:, [0, 2]]).max() < MAX_AWAY)


def project(pts, pitch_deg=-5.47, cam_pos=CAM_POS, f=CAM_F):
    """pixel (u, v) of world points for the camera of the survey (the pinhole of geom_fit.py: looks towards -z, tilted by pitch, negative = down)"""
    p = np.deg2rad(pitch_deg)
    c, s = np.cos(p), np.sin(p)
    d = np.asarray(pts, np.float64) - np.asarray(cam_pos, np.float64)
    zc = -(d[:, 2] * c - d[:, 1] * s)
    yc = d[:, 1] * c + d[:, 2] * s
    return np.stack([IMG / 2 + f * d[:, 0] / zc, IMG / 2 - f * yc / zc], 1)


def quat_angle_z(q):
    """rotation angle about z of a quaternion (x, y, z, w)"""
    return 2.0 * math.atan2(q[2], q[3])


class WaterACWMEnv:
    def __init__(self, cfg=None):
        import pybullet_data  # noqa: PLC0415
        import pyflex  # noqa: PLC0415
        self.cfg = cfg or load_cfg()
        self.p = pyflex
        self.meshes = os.path.join(pybullet_data.getDataPath(), "kuka_iiwa", "meshes")
        pyflex.set_screenWidth(IMG)
        pyflex.set_screenHeight(IMG)
        if self.cfg.get("light_dir") is not None:
            pyflex.set_light_dir(np.array(self.cfg["light_dir"], np.float32))
        if self.cfg.get("light_fov") is not None:
            pyflex.set_light_fov(float(self.cfg["light_fov"]))
        pyflex.init(True)

    def reset(self, rows, x, z):
        p, cfg = self.p, self.cfg
        p.set_scene(17, scene_params(cfg, rows, x, z))
        p.set_fluid_color(np.array([*cfg["water_color"], 0.0], np.float32))
        if not cfg["draw_mesh"]:
            p.set_color(np.array([0, *cfg["water_color"]], dtype=np.float32))
        self.kuka = K.KukaFleXContainer()
        self.kuka.add_kuka(rest_pos=KUKA_POS, rest_orn=KUKA_ORN, scaling=KUKA_SCALE)
        for i in range(8):
            p.add_mesh(os.path.join(self.meshes, f"link_{i}.obj"), KUKA_SCALE, 0, np.array(LINK_COLORS[i], np.float32), np.zeros(3, np.float32), np.array([0, 0, 0, 1], np.float32), False)
        self._ee(x, Y_CUP, z, 0.0)
        self.table = K.calc_table_shapes(TABLE_SIZE, BORDER, TABLE_H)
        for half, c, q in self.table:
            p.add_box(np.array(half, np.float32), np.array(c, np.float32), np.array(q, np.float32), 0, np.array(cfg["table_color"], np.float32))
        pour, hide_p = cup_boxes(cfg, x, Y_CUP, z, 0.0)
        self.catch, hide_c = catch_boxes()
        for half, c, q in pour + self.catch:
            p.add_box(np.array(half, np.float32), np.array(c, np.float32), np.array(q, np.float32), 0, np.array(cfg["frame_color"], np.float32))
        p.set_hideShapes(np.concatenate([np.zeros(8), np.zeros(len(self.table)), hide_p, hide_c]).astype(np.float32))
        p.set_camPos(CAM_POS)
        p.set_camAngle(np.array([0.0, math.radians(cfg["cam_pitch_deg"]), 0.0], np.float32))
        self.pose = (x, Y_CUP, z, 0.0)
        self.x, self.z = x, z
        self.n_water = int(len(self.p.get_positions()) // 4)
        for _ in range(int(cfg["settle"])):
            self.step(x, Y_CUP, z, 0.0)

    def _ee(self, x, y, z, angle):
        e, o = K.calc_kuka_ee_state(pos=np.array([x, y, z]), angle=angle, direction=Z_AXIS, size=cup_size(self.cfg), border=BORDER)
        self.kuka.set_ee_state(pos=e, orn=o)

    def step(self, x, y, z, angle):
        """one solver step; the cup goes from the last pose to (x, y, z, angle). Returns the rotation angle of the cup's bottom box as sent to the solver"""
        cfg = self.cfg
        self._ee(x, y, z, angle)
        st = [row for row in self.kuka.get_link_state()]
        for _, c, q in self.table:
            st.append(np.concatenate([c, c, q, q]))
        new = cup_boxes(cfg, x, y, z, angle)[0]
        for (_, c, q), (_, c0, q0) in zip(new, cup_boxes(cfg, *self.pose)[0]):
            st.append(np.concatenate([c, c0, q, q0]))
        for _, c, q in self.catch:
            st.append(np.concatenate([c, c, q, q]))
        self.p.set_shape_states(np.array(st, dtype=np.float32))
        self.p.step()
        self.pose = (x, y, z, angle)
        return quat_angle_z(new[0][2])

    def render(self):
        a = np.asarray(self.p.render(render_depth=True)).reshape(IMG, IMG, 5)
        img = np.clip(np.rint(a[..., :3]), 0, 255).astype(np.uint8)
        if self.cfg["bg"] == "depth":
            img[a[..., 4] > BG_DEPTH] = 255
        return img

    def positions(self):
        return np.array(self.p.get_positions(), dtype=np.float32).reshape(-1, 4)[:, :3]

    def frame0(self, rows, x, z):
        """settle only: (frame, counts, mask pixels, probe of the frame)"""
        self.reset(rows, x, z)
        img = self.render()
        pts = self.positions()
        return img, counts(self.cfg, pts, x, Y_CUP, z, 0.0), int(M.water_mask(img).sum())

    def episode(self, rows, x, z, actions, n_frames=None):
        """frames (n, IMG, IMG, 3) and a record: per-frame counts, water pixels, band pixels, the cup's angle as sent (deg); (None, {"fail": ...}) when the simulation breaks"""
        cfg, S = self.cfg, int(self.cfg["S"])
        n_frames = n_frames or N_FRAMES
        ys, angs, _, _ = pose_steps(actions, S, n_frames)
        self.reset(rows, x, z)
        frames, per, ang_sent = [], [], []
        last = 0.0
        for f in range(n_frames):
            if f:
                for s in range((f - 1) * S + 1, f * S + 1):
                    last = self.step(x, float(ys[s]), z, float(angs[s]))
            else:
                last = quat_angle_z(cup_boxes(cfg, x, Y_CUP, z, 0.0)[0][0][2])
            img = self.render()
            pts = self.positions()
            if invalid(pts):
                return None, {"fail": f"unstable at frame {f}"}
            m = M.water_mask(img)
            frames.append(img)
            per.append((*counts(cfg, pts, x, float(ys[f * S]), z, float(angs[f * S])), int(m.sum()), M.band_px(m)))
            ang_sent.append(math.degrees(last))
        per = np.array(per)
        rec = {"fail": "", "n_particles": int(len(pts)), "particles_in_cup": per[:, 0].tolist(), "particles_in_box": per[:, 1].tolist(), "particles_outside": per[:, 2].tolist(),
               "particles_lost": per[:, 3].tolist(), "water_px": per[:, 4].tolist(), "band_px": per[:, 5].tolist(), "cup_angle_deg": [round(v, 4) for v in ang_sent]}
        return np.stack(frames), rec
