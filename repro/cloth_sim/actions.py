"""Action sampler for the PyFleX Cloth Move re-implementation.

The statistics come from ACWM-Phys Cloth Move `ind_train/metadata.pt` (2000 episodes, actions (64, 8)):
  - action = [dx1, dy1, dz1, pick1, dx2, dy2, dz2, pick2]; pick is 1.0 in every step.
  - ball 1 is the red ball (right/back, z < 0), ball 2 is the blue ball (left/front, z > 0).
  - the first 3 actions are 0 (the cloth settles); after that every axis follows an AR(1) process around a drift,
    with a stationary autocorrelation of 0.81 per step (lag 1..5: 0.80 0.66 0.54 0.44 0.36) and a std that grows from 0.53 of its
    final value at the first moving step to 1.0 at about step 12 (an AR(1) that starts from 0 at step 2).
  - the two balls' noise is correlated on the same axis (x 0.21, y 0.20, z 0.37) and not across axes.
  - drift per step: x -4.8e-4 for both balls, y 1e-5, z +1.3e-4 (ball 1) and -1.3e-4 (ball 2): both balls move toward the sphere.
  - the balls stay inside a workspace. The summed action (times SCALE) piles up at fixed limits (counts over the 2100 mid episodes), and the
    stored actions are the executed ones, so the sampler clips the ball position and stores the clipped step. Limits found in the data:
      x:      +0.093 beyond the start (5.5 % of the episodes sit there), no lower limit
      height: +0.363 above the start (5 %); the lower limit depends on the cloth: mid 0.138 absolute (2.7 % of the episodes sit there),
              small 0.055, large 0.218 or lower; fitted y_lo = 0.361 * ball_y - 0.0844
      z:      outer limits 0.234 (red, towards -z) and 0.231 (blue, towards +z) beyond the start (11 % each); the small and large data
              reach exactly start - 0.234 / start + 0.231 as well. Inner limits are absolute: red z <= +0.355, blue z >= -0.373.
    The same rule is used for the three sizes, so their action statistics are the same.
  - the balls do not go through the sphere. In the ACWM videos of the small cloth the summed action would put a ball centre inside the sphere
    in 30 % (red) and 78 % (blue) of the episodes, but the ball is always seen riding on the sphere surface. The sampler therefore keeps each ball
    centre at least KEEP_OUT = 0.30 from the sphere centre (it slides along the surface) and stores the executed step.
"""
import numpy as np

N_STEPS = 64
N_ZERO = 3
SCALE = 15.0  # world units per unit of action, same as cloth_env.ACTION_SCALE
PHI = 0.81
# raw (before the limits) AR(1) parameters, fitted so that the executed (clipped) actions have the ACWM step mean and std
SIGMA = np.array([0.000686, 0.000672, 0.000890])  # stationary std per axis, same for both balls
RHO = np.array([0.21, 0.20, 0.37])  # correlation of the two balls' noise, per axis
MU = np.array([[-4.78e-4, 1.8e-5, 9.4e-5], [-4.79e-4, 1.4e-5, -9.9e-5]])  # drift per step (steps >= 3), ball 1 and ball 2
Z_INNER = (0.355, -0.373)  # absolute z limits of the red and blue ball towards the centre
Z_OUTER = (0.234, 0.231)  # how far the red (towards -z) and the blue ball (towards +z) may move away from their start z
X_UP, X_DOWN = 0.093, -1.3  # displacement limits in x
Y_UP = 0.363  # displacement limit upwards
SPHERE_CENTER = np.array([0.0, 0.25, 0.0])
KEEP_OUT = 0.30  # smallest distance of a ball centre from the sphere centre: in the mid ACWM episodes the closest approach piles up at 0.30-0.32 (sphere radius 0.25, ball radius 0.04)


def y_lower_limit(ball_y):
    """lowest height of a ball centre (world units) for a cloth whose ball centres start at ball_y"""
    return 0.361 * ball_y - 0.0844


def limits(ball_y, z_red, z_blue):
    """lower and upper limit of the summed displacement from the start (world units), shape (2 balls, 3 axes)"""
    y_lo = y_lower_limit(ball_y) - ball_y
    lo = np.array([[X_DOWN, y_lo, -Z_OUTER[0]], [X_DOWN, y_lo, Z_INNER[1] - z_blue]])
    hi = np.array([[X_UP, Y_UP, Z_INNER[0] - z_red], [X_UP, Y_UP, Z_OUTER[1]]])
    return lo, hi


def sample_actions(rng: np.random.Generator, ball_y: float = 0.616, z_red: float = -0.318, z_blue: float = 0.306, x0: float = 0.36, clip=True) -> np.ndarray:
    """(64, 8) float32 actions for one episode (the executed steps, after the workspace limits and the sphere).
    ball_y, z_red, z_blue, x0: start position of the ball centres (the defaults are the mid cloth)."""
    n = np.zeros((N_STEPS, 2, 3))  # AR(1) noise of ball 1 and ball 2
    sd_e = SIGMA * np.sqrt(1.0 - PHI**2)  # innovation std for a stationary std SIGMA
    for t in range(N_ZERO, N_STEPS):
        c = rng.standard_normal(3)
        u = rng.standard_normal((2, 3))
        e = np.sqrt(RHO) * c[None] + np.sqrt(1.0 - RHO)[None] * u  # unit variance, correlation RHO between the balls
        n[t] = PHI * n[t - 1] + sd_e[None] * e
    raw = n.copy()
    raw[N_ZERO:] += MU[None]
    if clip:
        lo, hi = limits(ball_y, z_red, z_blue)
        start = np.array([[x0, ball_y, z_red], [x0, ball_y, z_blue]])
        d = np.zeros((2, 3))
        for t in range(N_STEPS):
            new = np.clip(d + SCALE * raw[t], lo, hi)
            for b in range(2):  # keep the ball out of the sphere: slide it along the surface
                v = start[b] + new[b] - SPHERE_CENTER
                r = np.linalg.norm(v)
                if r < KEEP_OUT:
                    new[b] = SPHERE_CENTER + v * (KEEP_OUT / r) - start[b]
            raw[t] = (new - d) / SCALE
            d = new
    a = np.zeros((N_STEPS, 8), dtype=np.float32)
    a[:, [3, 7]] = 1.0
    a[:, 0:3] = raw[:, 0]
    a[:, 4:7] = raw[:, 1]
    return a
