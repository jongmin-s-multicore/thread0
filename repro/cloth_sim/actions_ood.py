"""Action sampler of the action-OOD test of the Cloth Move re-implementation (design results/lab/design/20261112_cloth_action_ood/design.md, 6; request CA1).

actions.py is not changed. This file imports its constants and `limits` and draws exactly the same random numbers in the same order as actions.sample_actions; the only difference is a
factor k on the stationary standard deviation of the AR(1) noise (SIGMA -> k * SIGMA). The drift MU, the workspace limits, the sphere rule (KEEP_OUT) and the clipping loop are the same,
and the stored action is still the step that was executed after the limits.

  k = 1      the same numbers as actions.sample_actions, bit for bit (the same operations: 1.0 * SIGMA is SIGMA).
  k > 1      the same random draws (x0 and the noise sequence come from the same generator state), the noise k times as large before the limits.

Pieces (shape (N_STEPS, 2, 3) = step, ball 1 (red) or ball 2 (blue), axis, in action units; the world distance of a step is SCALE times the action):
  noise      the AR(1) noise before the drift and the limits (float64); noise(k) = k * noise(1) up to rounding
  commanded  noise + drift (from step N_ZERO on): the step that was asked for before the workspace limits and the sphere rule
  executed   the step after the limits and the sphere rule = the stored action
`sample_actions_ood` returns the (64, 8) float32 action array of actions.sample_actions. `sample_parts` returns the same array and the pieces above.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from actions import KEEP_OUT, MU, N_STEPS, N_ZERO, PHI, RHO, SCALE, SIGMA, SPHERE_CENTER, limits  # noqa: E402


def draw_noise(rng: np.random.Generator, k: float = 1.0) -> np.ndarray:
    """(N_STEPS, 2, 3) float64 AR(1) noise of both balls with the stationary std k * SIGMA. The draws are those of actions.sample_actions."""
    n = np.zeros((N_STEPS, 2, 3))
    sd_e = (k * SIGMA) * np.sqrt(1.0 - PHI**2)  # innovation std for a stationary std k * SIGMA
    for t in range(N_ZERO, N_STEPS):
        c = rng.standard_normal(3)
        u = rng.standard_normal((2, 3))
        e = np.sqrt(RHO) * c[None] + np.sqrt(1.0 - RHO)[None] * u  # unit variance, correlation RHO between the balls
        n[t] = PHI * n[t - 1] + sd_e[None] * e
    return n


def _pack(step: np.ndarray) -> np.ndarray:
    """(N_STEPS, 2, 3) -> (N_STEPS, 8) float32 in the action layout [dx1, dy1, dz1, pick1, dx2, dy2, dz2, pick2], pick 1.0"""
    a = np.zeros((N_STEPS, 8), dtype=np.float32)
    a[:, [3, 7]] = 1.0
    a[:, 0:3] = step[:, 0]
    a[:, 4:7] = step[:, 1]
    return a


def sample_parts(rng: np.random.Generator, k: float = 1.0, ball_y: float = 0.616, z_red: float = -0.318, z_blue: float = 0.306, x0: float = 0.36, clip=True) -> dict:
    """one episode: {"actions": (64, 8) float32 executed steps (what actions.sample_actions returns for k = 1), "commanded": (64, 8) float32 steps before the limits,
    "noise": (64, 2, 3) float64, "commanded_f64", "executed_f64": (64, 2, 3) float64}. ball_y, z_red, z_blue, x0: start position of the ball centres."""
    noise = draw_noise(rng, k)
    commanded = noise.copy()
    commanded[N_ZERO:] += MU[None]
    raw = commanded.copy()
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
    return {"actions": _pack(raw), "commanded": _pack(commanded), "noise": noise, "commanded_f64": commanded, "executed_f64": raw}


def sample_actions_ood(rng: np.random.Generator, k: float = 1.0, ball_y: float = 0.616, z_red: float = -0.318, z_blue: float = 0.306, x0: float = 0.36, clip=True) -> np.ndarray:
    """(64, 8) float32 actions of one episode (the executed steps), noise k times as large as in actions.sample_actions. For k = 1 the array is that of sample_actions."""
    return sample_parts(rng, k, ball_y, z_red, z_blue, x0, clip)["actions"]


def clipped_steps(parts: dict, atol: float = 1e-12) -> np.ndarray:
    """(N_STEPS,) bool: the step was changed by the workspace limits or the sphere rule (any of the six numbers differs from the commanded step by more than atol).
    The executed step is computed as (new - d) / SCALE, which differs from the commanded step by rounding noise of about 1e-17 even when no limit applies; a real change is above 1e-6
    (the fraction of changed steps is the same for every atol between 1e-15 and 1e-6)."""
    return (np.abs(parts["executed_f64"] - parts["commanded_f64"]) > atol).reshape(N_STEPS, -1).any(1)


def k_name(k: float) -> str:
    """the k of a split name: 1 -> "1", 1.5 -> "1.5", 2.0 -> "2"  (<size>_n<k_name>_test)"""
    return format(float(k), "g")


def split_name(size: str, k: float) -> str:
    return f"{size}_n{k_name(k)}_test"
