"""Compare the action sampler (actions.py) with the ACWM actions: step mean / std / autocorrelation, final displacement, how often the workspace limits
are touched, and the closest approach of the balls to the sphere.   python action_stats.py [ACWM clothmove dir]"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from actions import SCALE, sample_actions  # noqa: E402
from cloth_env import SIZES, ball_start  # noqa: E402

D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.environ.get("DATASET_DIR", "."), "acwm_phys/deformable/clothmove")
R = np.stack([e["actions"].numpy() for e in torch.load(f"{D}/ind_train/metadata.pt", weights_only=True)]).astype(float)
rng = np.random.default_rng(0)
S = []
for _ in range(2000):
    by, zr, zb = ball_start("mid")
    S.append(sample_actions(rng, by, zr, zb, x0=float(rng.uniform(*SIZES["mid"]["x0"]))))
S = np.stack(S).astype(float)
cols = [0, 1, 2, 4, 5, 6]
for name, A in (("ACWM", R), ("ours", S)):
    X = A[:, :, cols]
    mu, sd = X[:, 3:].mean((0, 1)), X[:, 20:].std((0, 1))
    z = (X[:, 20:] - mu) / sd
    acf = [np.mean([(z[:, :-l, d] * z[:, l:, d]).mean() for d in range(6)]) for l in (1, 2, 5)]
    d = np.cumsum(X, 1) * SCALE
    near = lambda v, b: float((np.abs(v - b) < 0.004).mean())
    print(f"{name}: step mean (1e-4) {np.round(mu * 1e4, 2).tolist()}, std (1e-4) {np.round(sd * 1e4, 2).tolist()}, acf lag 1/2/5 {np.round(acf, 3).tolist()}")
    print(f"   final displacement std {d[:, -1].std(0).round(3).tolist()}")
    print("   episodes at a limit: x up %.3f, y up %.3f, y low %.3f, z outer red %.3f, z outer blue %.3f" % (near(d[:, :, 0].max(1), 0.093), near(d[:, :, 1].max(1), 0.363), near(d[:, :, 1].min(1), -0.478),
                                                                                                near(d[:, :, 2].min(1), -0.234), near(d[:, :, 5].max(1), 0.231)))
