"""Fit the linear scale s of every generated size (rule B, cloth_env.FAMILY_SCALE) so that the cloth pixels at frame 3 are AREA * the ACWM mid mean.
  python tune_family.py <calib dir with targets.json> [names]      (N episodes per evaluation, default 8; zero actions for the 3 settling steps)"""
import json
import os
import sys

import numpy as np

os.environ.pop("DISPLAY", None)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cloth_env  # noqa: E402
from cloth_env import AREA, FAMILY_SCALE, SIZES, ClothMoveEnv, family_spec  # noqa: E402
from measure import cloth_pixels  # noqa: E402

target_mid = json.load(open(f"{sys.argv[1]}/targets.json"))["mid"]
names = sys.argv[2].split(",") if len(sys.argv) > 2 else list(AREA)
N = int(os.environ.get("N", "8"))
env = ClothMoveEnv()


def area(name, s):
    SIZES[name] = family_spec(s)
    A = []
    for k in range(N):
        seed = 1_000_000 + k
        env.reset(seed=seed, size=name, x0=float(np.random.default_rng(seed).uniform(*SIZES[name]["x0"])))
        for _ in range(3):
            f = env.step(np.array([0, 0, 0, 1, 0, 0, 0, 1], np.float32))
        A.append(cloth_pixels(f))
    return float(np.mean(A)), float(np.std(A))


out = {}
for name in names:
    T = AREA[name] * target_mid
    s0 = FAMILY_SCALE[name]
    a0, sd = area(name, s0)
    print(f"{name}: s {s0:.4f} -> {a0:.0f} (std {sd:.0f}) target {T:.0f} ratio {a0 / T:.4f}", flush=True)
    s1 = s0 * np.sqrt(T / a0)
    for it in range(4):
        if abs(a0 / T - 1) < 0.003:
            break
        a1, sd = area(name, s1)
        print(f"{name}: s {s1:.4f} -> {a1:.0f} (std {sd:.0f}) ratio {a1 / T:.4f}", flush=True)
        s_new = s1 + (T - a1) * (s1 - s0) / (a1 - a0) if a1 != a0 else s1
        s0, a0, s1 = s1, a1, float(np.clip(s_new, 0.3, 2.0))
    out[name] = round(s0, 4)
    print(f"{name}: s = {out[name]}  particles {env.n_particles}  cloth {env.info['cloth_dimx']} x {env.info['cloth_dimy']}", flush=True)
print("FAMILY_SCALE", json.dumps(out))
