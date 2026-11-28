"""Probe-free one-step check of the LeWM and frozen-DINOv2 runs in their own latent (post hoc, not in PLAN2.md or PLAN3.md).

Per video (radius-ID, frames 3-12 with the ball inside at t-1 and t), with real embeddings e and one-step predictions p:
  fraction = sum (p_t - e_{t-1}) . (e_t - e_{t-1}) / sum |e_t - e_{t-1}|^2   (1 = moves as far as the real step)
  error    = sum |p_t - e_t|^2 / sum |e_t - e_{t-1}|^2                     (0 = exact)
usage (cwd = ROOT): le-wm/.venv/bin/python -I le-wm-phyworld/phyworld/latent_step.py <name>=<eval npz> ... > results/lewm_phyworld/runs/latent_step.md
"""
import os  # public release: $DINO_WORK
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.environ["DINO_WORK"], "le-wm-phyworld/phyworld"))
sys.path.insert(0, os.path.join(os.environ["DINO_WORK"], "results/phyworld"))
import make_report as MR  # noqa: E402
from eval_phyworld import inside  # noqa: E402

GROUPS = (("ID", "id"), ("slow", "slow"), ("fast", "fast"))
print("| run | group | videos | fraction one step | fraction linear | error one step | error linear |")
print("|---|---|---:|---:|---:|---:|---:|")
for arg in sys.argv[1:]:
    name, path = arg.split("=", 1)
    L = np.load(path)
    params, pos = L["params"], L["positions"]
    ins = inside(params, pos)
    both = ins.copy()
    both[:, 1:] &= ins[:, :-1]
    both[:, 0] = False
    rc, vc = MR.groups(params)
    E, P, Q = (L[k].astype(np.float64) for k in ("emb_real", "emb_onestep", "emb_lin_one"))
    for gname, b in GROUPS:
        fr, fl, er, el = [], [], [], []
        for n in np.where((rc == "id") & (vc == b))[0]:
            ts = [t for t in range(3, 13) if both[n, t]]
            if not ts:
                continue
            prev = [t - 1 for t in ts]
            d = E[n, ts] - E[n, prev]
            dd = (d * d).sum()
            fr.append(((P[n, ts] - E[n, prev]) * d).sum() / dd)
            fl.append(((Q[n, ts] - E[n, prev]) * d).sum() / dd)
            er.append(((P[n, ts] - E[n, ts]) ** 2).sum() / dd)
            el.append(((Q[n, ts] - E[n, ts]) ** 2).sum() / dd)
        print(f"| {name} | {gname} | {len(fr)} | {np.mean(fr):.2f} | {np.mean(fl):.2f} | {np.mean(er):.2f} | {np.mean(el):.2f} |")
