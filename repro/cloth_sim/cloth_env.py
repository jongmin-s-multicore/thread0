"""PyFleX re-implementation of the ACWM-Phys "Cloth Move" scene (two gripper balls carry a cloth over a sphere).

The original simulator and its data generation code are not public. The scene below is rebuilt from the released
videos (`deformable/clothmove`, see results/cloth_sim/README.md for the measurements):

  camera    FleX camera at (1.5, 1.5, 1.5) looking at the sphere centre (yaw 45 deg, pitch -30.5 deg), 45 deg vertical fov, 512x512.
            Fitted to the checkerboard floor (1 world unit per tile) of the ACWM videos; floor brightness error 1 grey level.
  light     FleX default light direction (5, 15, 7.5), `set_light_fov(70)` (FleX clamps it to 65 deg).
  sphere    white, radius 0.25, centre (0, 0.25, 0), resting on the floor.
  cloth     vertical rectangle in the plane x = x0 (x0 uniform in a small range), bottom edge on the floor, front side orange,
            back side pink (FleX default cloth colours), particle spacing 0.00625 (SoftGym cloth radius).
  grippers  blue ball (z > 0 side) and red ball (z < 0 side), radius 0.04, centre 0.07 above the top cloth corner they hold.
  action    8 numbers [dx1, dy1, dz1, pick1, dx2, dy2, dz2, pick2] (ball 1 = red, ball 2 = blue). Ball displacement per
            step = ACTION_SCALE * (dx, dy, dz), applied as constant velocity over the SUBSTEPS physics steps of that step.
            The picked corner particle moves with the ball (its mass is set to 0), the rest of the cloth follows.

pyflex keeps one global simulator and renderer per process: ClothMoveEnv can be created once per process.
"""
import math
import os
import time

import numpy as np

os.environ.pop("DISPLAY", None)  # headless EGL goes through X11 when DISPLAY is set (EGL_GPU selects the GPU)
import pyflex  # noqa: E402

IMG = 512
FPS = 16
N_FRAMES = 65
CAM_POS = np.array([1.5, 1.5, 1.5], dtype=np.float32)
CAM_TARGET = np.array([0.0, 0.25, 0.0], dtype=np.float32)
CAM_YAW = math.pi / 4
CAM_PITCH = -math.atan2(CAM_POS[1] - CAM_TARGET[1], math.hypot(CAM_POS[0] - CAM_TARGET[0], CAM_POS[2] - CAM_TARGET[2]))
LIGHT_FOV = 70.0  # radians in FleX; values above 65 deg are clamped to 65 deg (SoftGym uses 70.0 as well)

SPHERE_R = 0.25
SPHERE_POS = np.array([0.0, 0.25, 0.0], dtype=np.float32)
SPHERE_COLOR = np.array([0.9, 0.9, 0.9], dtype=np.float32)
BALL_R = 0.04
BALL_DY = 0.03  # ball centre above the held cloth corner
BALL_DZ = 0.007  # ball centre outside the held corner, along z
RED_COLOR = np.array([0.90, 0.205, 0.205], dtype=np.float32)  # lit side (252, 126, 127) as in the ACWM videos
BLUE_COLOR = np.array([0.20, 0.39, 0.89], dtype=np.float32)  # lit side (128, 171, 248)
PARTICLE_R = 0.00625

# ACWM layouts (used to replay ACWM episodes and for the size check): width (z) of the cloth, height (y) of the ball centres, z of the cloth
# centre and x range of its plane, in world units (measured from the ACWM videos, see the README). The cloth height is ball_y - BALL_DY - y_bottom. compress: rest size / initial size of the cloth; the large cloth
# in the ACWM videos grows by 23 % in area between frame 0 and frame 3 (mid 1.4 %, small 5 %), so it starts compressed here (fitted so that
# the cloth pixels at frame 3 equal the ACWM mean: mid 14159, small 3632, large 35175 at 512x512; fitted with the physics settings below).
SIZES = {
    "mid": dict(width=0.609, ball_y=0.616, z_center=0.0, x0=(0.29, 0.44), compress=(1.0, 1.0)),
    "small": dict(width=0.316, ball_y=0.386, z_center=-0.111, x0=(0.26, 0.37), compress=(0.988, 0.988)),  # ACWM: 0.21-0.37; below 0.25 the cloth starts inside the sphere here
    "large": dict(width=0.923, ball_y=0.774, z_center=0.0, x0=(0.29, 0.44), compress=(1.0865, 1.0865)),
}
# Generated sizes (rule B: only the size changes). Every size uses the mid layout (cloth centre z = 0, plane x0 uniform in 0.29-0.44, bottom
# on the floor, balls BALL_DY above the top corners, no initial compression, mid aspect ratio); width = 0.609 * s, height = 0.582 * s.
# AREA: cloth pixels at frame 3 relative to mid (0.26 and 2.48 are the ACWM smaller / larger areas). FAMILY_SCALE: s fitted per size
# (calib/tune_family.py) so that the cloth pixels at frame 3 are AREA * 14159 (the ACWM mid mean).
AREA = {"a026": 0.26, "a040": 0.40, "a060": 0.60, "a080": 0.80, "ind": 1.0, "a125": 1.25, "a160": 1.60, "a200": 2.00, "a248": 2.48}
FAMILY_SCALE = {"a026": 0.5393, "a040": 0.6595, "a060": 0.7977, "a080": 0.9077, "ind": 1.0, "a125": 1.1006, "a160": 1.225, "a200": 1.3513, "a248": 1.4854}


def family_spec(s):
    return dict(width=0.609 * s, ball_y=0.582 * s + BALL_DY + 0.004, z_center=0.0, x0=(0.29, 0.44), compress=(1.0, 1.0))


SIZES.update({name: family_spec(sc) for name, sc in FAMILY_SCALE.items()})
STRETCH_MAX = 60.0  # an episode is rejected when a cloth edge gets longer than this times its rest length (a small cloth pulled apart by the balls reaches 20 in a normal episode; an explosion gives hundreds)
SPHERE_MARGIN = 0.07  # ... or a particle gets this far inside the sphere (the small cloth with x0 < 0.25 starts about 0.03 inside it; FleX pushes it out in a few steps)
ACTION_SCALE = 15.0  # world units per unit of action (fitted from the ball motion in the ACWM videos)
SUBSTEPS = 5  # pyflex.step() calls (1/60 s each) per environment step

FLAT_HEIGHT = 1.2  # height of the flat cloth while its normals are computed (well above the sphere)

_INITIALIZED = False
_TOPO = {}


def ball_start(size):
    """(height, z of the red ball, z of the blue ball) of the gripper ball centres at the start of an episode (used for the action limits)"""
    sp = SIZES[size]
    return sp["ball_y"], sp["z_center"] - sp["width"] / 2 - BALL_DZ, sp["z_center"] + sp["width"] / 2 + BALL_DZ


def _topology(ny, nz):
    """faces and spring lists of a ny x nz particle grid, particle index = j * ny + i (i along y, j along z)."""
    if (ny, nz) in _TOPO:
        return _TOPO[(ny, nz)]
    idx = np.arange(ny * nz).reshape(nz, ny)  # [j, i]
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]  # (i,j) (i+1,j) (i+1,j+1) (i,j+1)
    # front-face normal points to -x, so the +x side (the camera side) is the back face = FleX's orange
    faces = np.concatenate([np.stack([a, c, b], -1).reshape(-1, 3), np.stack([a, d, c], -1).reshape(-1, 3)]).astype(np.int32).ravel()

    def pairs(p, q):
        return np.stack([p.ravel(), q.ravel()], -1)

    stretch = np.concatenate([pairs(idx[:, :-1], idx[:, 1:]), pairs(idx[:-1, :], idx[1:, :])]).astype(np.int32).ravel()
    bend = np.concatenate([pairs(idx[:, :-2], idx[:, 2:]), pairs(idx[:-2, :], idx[2:, :])]).astype(np.int32).ravel()
    shear = np.concatenate([pairs(idx[:-1, :-1], idx[1:, 1:]), pairs(idx[:-1, 1:], idx[1:, :-1])]).astype(np.int32).ravel()
    _TOPO[(ny, nz)] = (faces, stretch, bend, shear)
    return _TOPO[(ny, nz)]


class ClothMoveEnv:
    def __init__(self, img=IMG, substeps=SUBSTEPS, action_scale=ACTION_SCALE, stiffness=(1.0, 1.0, 1.0), mass=0.5,
                 friction=(0.75, 1.0, 1.0), y_bottom=0.004, ball_dy=BALL_DY, scale=1.0, solver_substeps=6, solver_iters=40, damping=1.0):
        global _INITIALIZED
        self.img = img
        self.substeps = substeps
        self.action_scale = action_scale
        self.stiffness = stiffness
        self.mass = mass
        self.friction = friction  # dynamic, static, particle
        self.y_bottom = y_bottom
        self.ball_dy = ball_dy
        self.scale = scale  # multiplies the cloth width and height (tuning of the visible size)
        self.compress = None  # (c_w, c_h) overrides the per-size value
        self.solver = (solver_substeps, solver_iters, damping)  # FleX solver substeps per step, constraint iterations, particle damping
        if not _INITIALIZED:
            pyflex.set_screenWidth(img)
            pyflex.set_screenHeight(img)
            pyflex.set_light_fov(LIGHT_FOV)
            pyflex.init(True)  # headless; calling it a second time in one process crashes
            _INITIALIZED = True
        self.info = {}
        self.fail = ""

    # ------------------------------------------------------------------ scene
    def reset(self, seed=0, size="mid", x0=None, width=None, ball_y=None, z_center=None):
        spec = dict(SIZES[size])
        if width is not None:
            spec["width"] = width
        if ball_y is not None:
            spec["ball_y"] = ball_y
        if z_center is not None:
            spec["z_center"] = z_center
        rng = np.random.default_rng(seed)
        if x0 is None:
            x0 = float(rng.uniform(*spec["x0"]))
        r = PARTICLE_R
        height = (spec["ball_y"] - self.ball_dy - self.y_bottom) * self.scale
        spec["height"] = height
        spec["width"] = spec["width"] * self.scale
        nz = int(round(spec["width"] / r)) + 1  # particles across the width (z)
        ny = int(round(height / r)) + 1  # particles along the height (y)
        dz, dy = spec["width"] / (nz - 1), height / (ny - 1)  # spacing of the standing cloth (the particle counts are integers, the size is exact)
        z_start = spec["z_center"] - spec["width"] / 2
        jj, ii = np.meshgrid(np.arange(nz), np.arange(ny), indexing="ij")  # [j, i]
        verts = np.stack([np.full(jj.shape, x0), self.y_bottom + dy * ii, z_start + dz * jj], -1).reshape(-1, 3).astype(np.float32)
        c_w, c_h = self.compress if self.compress is not None else spec.get("compress", (1.0, 1.0))  # rest size / initial size of the cloth
        faces, stretch, bend, shear = _topology(ny, nz)
        sp = np.array([0, 0, 0, ny, nz, *self.stiffness, self.mass, r, 2, 0, *self.friction, *self.solver], dtype=np.float32)
        # The cloth is created lying flat (orange side up) and stood up after one solver step. FleX computes the vertex normals in the
        # solver step and `render` does not recompute them, so frame 0 is shaded like a flat cloth (bright orange) and frames 1+ like the
        # standing cloth. The ACWM videos show exactly this jump in brightness between frame 0 and frame 1.
        # The flat cloth is c_w, c_h times larger than the standing one: it starts compressed and buckles in the first step (the large cloth in the
        # ACWM videos grows by 23 % in area between frame 0 and frame 3).
        flat = np.stack([-verts[:, 1] * c_h, np.full(len(verts), FLAT_HEIGHT, dtype=np.float32) + (verts[:, 0] - x0),
                         spec["z_center"] + (verts[:, 2] - spec["z_center"]) * c_w], -1).astype(np.float32)
        pyflex.set_scene(29, sp, flat.ravel(), stretch, bend, shear, faces, 0)

        self.n_particles = ny * nz
        self._stretch = stretch.reshape(-1, 2)  # grid neighbours; rest length = PARTICLE_R
        self.t_sim = self.t_render = 0.0
        self.max_stretch, self.min_sphere_dist = 0.0, 9.0
        self.pick = [ny - 1, nz * ny - 1]  # top corners: ball 1 (red, z < 0) and ball 2 (blue, z > 0)
        h_top = self.y_bottom + (ny - 1) * r
        z_lo, z_hi = z_start, z_start + (nz - 1) * r
        self.ball_pos = np.array([[x0, h_top + self.ball_dy, z_lo - BALL_DZ], [x0, h_top + self.ball_dy, z_hi + BALL_DZ]], dtype=np.float64)
        quat = np.array([0, 0, 0, 1], dtype=np.float32)
        pyflex.add_sphere(SPHERE_R, SPHERE_POS, quat, SPHERE_COLOR)
        pyflex.add_sphere(BALL_R, self.ball_pos[0].astype(np.float32), quat, RED_COLOR, False)  # the grippers are drawn but do not collide with the cloth
        pyflex.add_sphere(BALL_R, self.ball_pos[1].astype(np.float32), quat, BLUE_COLOR, False)
        self._shape_states = np.array(pyflex.get_shape_states(), dtype=np.float32).reshape(-1, 14)
        pyflex.set_camPos(CAM_POS)
        pyflex.set_camAngle(np.array([CAM_YAW, CAM_PITCH, 0.0], dtype=np.float32))
        pyflex.step()  # solver step of the flat cloth: computes its vertex normals
        pos = pyflex.get_positions().reshape(-1, 4)
        pos[:, :3] = verts  # stand the cloth up (a rotation: the spring rest lengths stay valid)
        pos[self.pick, 3] = 0.0  # pick the two top corners (infinite mass) before the first real step
        pyflex.set_positions(pos)
        pyflex.set_velocities(np.zeros((self.n_particles, 3), dtype=np.float32))
        self.t = 0
        self.info = dict(seed=seed, size=size, x0=x0, cloth_dimx=nz, cloth_dimy=ny, n_particles=self.n_particles, **{k: v for k, v in spec.items() if k not in ("x0", "compress")})
        return self.render()

    # ------------------------------------------------------------------ dynamics
    def step(self, action):
        """action: 8 numbers, see the module docstring. Returns the new frame (uint8 (H, W, 3))."""
        a = np.asarray(action, dtype=np.float64).reshape(2, 4)
        delta = a[:, :3] * self.action_scale / self.substeps  # per physics step
        grip = a[:, 3] > 0.5
        t0 = time.time()
        for _ in range(self.substeps):
            pos = pyflex.get_positions().reshape(-1, 4)
            for b in range(2):
                if grip[b]:
                    pos[self.pick[b], :3] += delta[b]
                    pos[self.pick[b], 3] = 0.0
                    self.ball_pos[b] += delta[b]
            pyflex.set_positions(pos)
            st = self._shape_states
            st[1:3, 3:6] = st[1:3, 0:3]
            st[1:3, 0:3] = self.ball_pos
            pyflex.set_shape_states(st)
            pyflex.step(draw_planes=0, draw_objects=0, draw_shadow=0)
        self.t_sim += time.time() - t0
        self.t += 1
        return self.render()

    def render(self):
        t0 = time.time()
        img = pyflex.render(render_depth=False).reshape(self.img, self.img, 4)[..., :3]
        out = np.clip(np.rint(img), 0, 255).astype(np.uint8)
        self.t_render += time.time() - t0
        return out

    def perf(self):
        return dict(t_phys=round(self.t_sim, 2), t_render=round(self.t_render, 2), max_stretch=round(self.max_stretch, 3), min_sphere_dist=round(self.min_sphere_dist, 3))

    def particles(self):
        return pyflex.get_positions().reshape(-1, 4)[:, :3]

    def healthy(self):
        """False when particles are NaN, fly away, sink through the floor or into the sphere, or a cloth edge is stretched over STRETCH_MAX.
        The reason of the last failure is in self.fail."""
        p = self.particles()
        if not np.isfinite(p).all():
            self.fail = "nan"
            return False
        if np.abs(p).max() >= 4.0 or p[:, 1].min() <= -0.05:
            self.fail = f"left the scene (max |p| {np.abs(p).max():.2f}, min y {p[:, 1].min():.3f})"
            return False
        stretch = float((np.linalg.norm(p[self._stretch[:, 0]] - p[self._stretch[:, 1]], axis=1) / PARTICLE_R).max())
        dist = float(np.linalg.norm(p - SPHERE_POS, axis=1).min())
        self.max_stretch, self.min_sphere_dist = max(self.max_stretch, stretch), min(self.min_sphere_dist, dist)
        if stretch >= STRETCH_MAX:
            self.fail = f"edge stretched {stretch:.1f}x"
            return False
        if dist <= SPHERE_R - SPHERE_MARGIN:
            self.fail = f"inside the sphere (centre distance {dist:.3f})"
            return False
        return True

    def rollout(self, actions):
        """actions (64, 8) -> frames (65, H, W, 3) uint8 and a flag that tells whether the particles stayed finite and inside the scene."""
        frames = [self.render()]
        ok = self.healthy()
        for t in range(len(actions)):
            frames.append(self.step(actions[t]))
            ok = ok and self.healthy()
            if not ok:
                break
        return np.stack(frames), ok
