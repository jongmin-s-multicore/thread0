"""Per size: find the initial compression c (rest size / initial size of the cloth) so that the cloth pixels at frame 3 equal the ACWM mean.
The ACWM large cloth grows by 23 % in area between frame 0 and frame 3 (mid 1.4 %, small 5 %); a cloth that starts compressed by c and buckles open in the
first step reproduces that. targets.json comes from acwm_measure.py.
  python tune_compress.py <calib dir> mid,small,large       (needs the patched pyflex build)
Result used in cloth_env.SIZES: mid 1.0, small 1.0 (0.997 measured), large 1.0825."""
import json
import os
import sys

import numpy as np

os.environ.pop("DISPLAY", None)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cloth_env import SIZES, ClothMoveEnv  # noqa: E402
from measure import cloth_pixels  # noqa: E402

T = json.load(open(f"{sys.argv[1]}/targets.json"))
N = int(os.environ.get("N", "8"))
env = ClothMoveEnv()


def area(size, c):
    env.compress = (c, c)
    A = []
    for k in range(N):
        seed = 1_000_000 + k
        env.reset(seed=seed, size=size, x0=float(np.random.default_rng(seed).uniform(*SIZES[size]["x0"])))
        for _ in range(3):
            f = env.step(np.array([0, 0, 0, 1, 0, 0, 0, 1], np.float32))
        A.append(cloth_pixels(f))
    return float(np.mean(A))


out = {}
for size in sys.argv[2].split(","):
    c0, c1 = 1.0, 1.06
    a0, a1 = area(size, c0), area(size, c1)
    for it in range(4):  # secant steps
        c2 = float(np.clip(c1 + (T[size] - a1) * (c1 - c0) / (a1 - a0), 0.97, 1.2))
        a2 = area(size, c2)
        print(f"{size}: c {c2:.4f} -> {a2:.0f} (target {T[size]:.0f}, ratio {a2 / T[size]:.4f})", flush=True)
        c0, a0, c1, a1 = c1, a1, c2, a2
        if abs(a2 / T[size] - 1) < 0.004:
            break
    out[size] = round(c1, 4)
print("COMPRESS", json.dumps(out))
