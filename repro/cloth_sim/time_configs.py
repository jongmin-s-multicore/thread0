"""Cost of one episode for several physics settings (one process, pyflex initialised once).
  python time_configs.py '[{"substeps": 10, "solver_substeps": 8, "solver_iters": 50}, ...]' [episodes] [size]
Prints physics and render seconds per episode for each setting (the first episode of a process includes the GPU kernel JIT: it is skipped)."""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from actions import sample_actions  # noqa: E402
from cloth_env import SIZES, ClothMoveEnv, ball_start  # noqa: E402

cfgs = json.loads(sys.argv[1])
n = int(sys.argv[2]) if len(sys.argv) > 2 else 2
size = sys.argv[3] if len(sys.argv) > 3 else "mid"
for k, cfg in enumerate([{}] + cfgs):  # the empty setting warms up the GPU
    env = ClothMoveEnv(**cfg)
    rows = []
    for e in range(n):
        seed = 1_000_000 + e
        rng = np.random.default_rng(seed)
        x0 = float(rng.uniform(*SIZES[size]["x0"]))
        a = sample_actions(rng, *ball_start(size), x0=x0)
        t0 = time.time()
        env.reset(seed=seed, size=size, x0=x0)
        _, ok = env.rollout(a)
        rows.append((time.time() - t0, env.t_sim, env.t_render, env.max_stretch, ok))
    if k:
        r = np.array([x[:4] for x in rows]).mean(0)
        print(f"{json.dumps(cfg)}: {r[0]:.2f} s/episode (physics {r[1]:.2f}, render {r[2]:.2f}), max stretch {r[3]:.1f}, stable {all(x[4] for x in rows)}", flush=True)
