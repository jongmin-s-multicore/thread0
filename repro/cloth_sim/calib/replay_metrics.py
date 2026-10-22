"""Replay ACWM episodes (same actions, same cloth plane x0) in the PyFleX environment and compare them with the ACWM videos.
  python replay_metrics.py <calib dir> <ind|small|large> <first> <count> [substeps=10 solver_substeps=8 solver_iters=50 stiff=1,1,1 fric=0.75,1,1 dy=0.03 damp=1]
Per episode: IoU of the cloth masks (mean over frames 1..64; frames 1-3; frames 31..64), cloth pixels ours / ACWM at frames 0, 1, 2, 3, 10, 30,
tracking error of the two balls in pixels. Used to choose the solver settings (README, 'Physics settings')."""
import json
import os
import sys

import cv2
import numpy as np
import torch

os.environ.pop("DISPLAY", None)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from acwm_measure import ball_masks, centroid  # noqa: E402
from cloth_env import ClothMoveEnv  # noqa: E402

D = os.path.join(os.environ.get("DATASET_DIR", "."), "acwm_phys/deformable/clothmove")


def cloth_mask(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s = hsv[..., 0], hsv[..., 1]
    return ((h >= 8) & (h <= 20) & (s > 120)) | ((h >= 150) & (h <= 172) & (s > 40) & (hsv[..., 2] > 150))


def track(frames):
    out, pb, pr = [], None, None
    for f in frames:
        mb, mr = ball_masks(f)
        pb, pr = centroid(mb, pb), centroid(mr, pr)
        out.append([*pb[:2], *pr[:2]])
    return np.array(out)


def main():
    calib, split, first, count = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    opts = dict(a.split("=") for a in sys.argv[5:])
    kw = {}
    for k, name, f in (("substeps", "substeps", int), ("solver_substeps", "solver_substeps", int), ("solver_iters", "solver_iters", int), ("dy", "ball_dy", float), ("damp", "damping", float)):
        if k in opts:
            kw[name] = f(opts[k])
    if "stiff" in opts:
        kw["stiffness"] = tuple(float(v) for v in opts["stiff"].split(","))
    if "fric" in opts:
        kw["friction"] = tuple(float(v) for v in opts["fric"].split(","))
    size, sdir, prefix = {"ind": ("mid", "ind_train", ""), "small": ("small", "ood_test", "smaller_"), "large": ("large", "ood_test", "larger_")}[split]
    meta = [m for m in torch.load(f"{D}/{sdir}/metadata.pt", weights_only=True) if m["video_path"].startswith(prefix) and (prefix or not m["video_path"].startswith(("smaller", "larger")))]
    G = np.load(f"{calib}/geom_{split}.npy")
    env = ClothMoveEnv(**kw)
    rows = []
    for ep in range(first, first + count):
        actions = meta[ep]["actions"].numpy()
        cap = cv2.VideoCapture(f"{D}/{sdir}/{prefix}episode_{ep:05d}.mp4")
        ref = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            ref.append(f)
        ours = [env.reset(seed=ep, size=size, x0=float(G[ep, 5]))] + [env.step(actions[t]) for t in range(64)]
        ours = [f[..., ::-1] for f in ours]
        A_o, A_r = np.array([cloth_mask(f).sum() for f in ours]), np.array([cloth_mask(f).sum() for f in ref])
        iou = [(cloth_mask(ours[k]) & cloth_mask(ref[k])).sum() / max((cloth_mask(ours[k]) | cloth_mask(ref[k])).sum(), 1) for k in range(1, 65)]
        to, tr = track(ours), track(ref)
        e = [float(np.nanmean(np.hypot(*(to[:, c] - tr[:, c]).T))) for c in ([0, 1], [2, 3])]
        rows.append(dict(ep=ep, iou=np.mean(iou), iou13=np.mean(iou[:3]), iou_late=np.mean(iou[30:]), a0=A_o[0] / A_r[0], a1=A_o[1] / A_r[1], a2=A_o[2] / A_r[2], a3=A_o[3] / A_r[3], a10=A_o[10] / A_r[10],
                         a30=A_o[30] / A_r[30], err_blue=e[0], err_red=e[1]))
        print(" ".join(f"{k} {v:.3f}" for k, v in rows[-1].items()), flush=True)
    print("MEAN", json.dumps({k: round(float(np.mean([r[k] for r in rows])), 3) for k in rows[0] if k != "ep"}), opts)


if __name__ == "__main__":
    main()
