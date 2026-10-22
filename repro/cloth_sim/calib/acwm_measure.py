"""Measurements on the ACWM-Phys Cloth Move videos that the PyFleX scene is built from (see results/cloth_sim/README.md).

  python acwm_measure.py <out dir> [--acwm <deformable/clothmove dir>]

writes into <out dir>:
  <split>_f0_median.png, <split>_f0_std.png   median and std of frame 0 over the episodes (background: floor + sphere; std: cloth and balls)
  tracks_<ind|small|large>.npy                blue / red ball centroids per frame, (N, 65, 6) = (u, v, pixels) blue, (u, v, pixels) red
  geom_<ind|small|large>.npy                  per episode: cloth pixels at frame 0, bottom corners (x, z) left / right, plane x0, centre z, width
  targets.json                                mean cloth pixels at frame 3 (mid, small, large)
and prints the measured world geometry (cloth height and ball height above the floor, z extents) and the world displacement per unit of action.

The camera is the one fitted by camera_fit.py (pos (1.5, 1.5, 1.5), yaw 45 deg, pitch -30.5 deg, 45 deg vertical fov); the cloth bottom corners are
back-projected onto the floor (y = 0), the top corners and the balls onto the cloth plane x = x0.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from measure import cloth_pixels  # noqa: E402

CAM = np.array([1.5, 1.5, 1.5])
YAW, PITCH = np.radians(45.0), -np.arctan2(1.25, 1.5 * np.sqrt(2))
F = 2.4142135 * 256  # focal length in pixels: 512 px image, 45 deg vertical fov
SPLITS = {"ind": ("ind_train", "", 200), "small": ("ood_test", "smaller_", 50), "large": ("ood_test", "larger_", 50)}


def rot(angle, axis):
    u = np.asarray(axis, float)
    u = u / np.linalg.norm(u)
    c, s = np.cos(angle), np.sin(angle)
    x, y, z = u
    return np.array([[x*x*(1-c)+c, x*y*(1-c)-z*s, x*z*(1-c)+y*s], [x*y*(1-c)+z*s, y*y*(1-c)+c, y*z*(1-c)-x*s], [x*z*(1-c)-y*s, y*z*(1-c)+x*s, z*z*(1-c)+c]])


R = rot(-YAW, [0, 1, 0]) @ rot(-PITCH, [np.cos(-YAW), 0, np.sin(-YAW)])  # rotation part of FleX's view matrix


def ray(u, v):
    return np.array([(u - 256) / F, -(v - 256) / F, -1.0]) @ R


def on_plane(u, v, axis, value):
    d = ray(u, v)
    return CAM + (value - CAM[axis]) / d[axis] * d


def project(P):
    pc = R @ (np.asarray(P) - CAM)
    return np.array([256 + F * pc[0] / -pc[2], 256 - F * pc[1] / -pc[2]])


def read_frames(path, upto=None):
    cap = cv2.VideoCapture(path)
    out = []
    while upto is None or len(out) <= upto:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f)
    return out


def ball_masks(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = [hsv[..., i].astype(int) for i in range(3)]
    return ((h >= 100) & (h <= 118) & (s >= 70) & (v >= 170)).astype(np.uint8), (((h <= 4) | (h >= 176)) & (s >= 80) & (s <= 175) & (v >= 190)).astype(np.uint8)


def centroid(mask, prev):
    n, _, st, cen = cv2.connectedComponentsWithStats(mask, connectivity=8)
    best = None
    for i in range(1, n):
        a = st[i, cv2.CC_STAT_AREA]
        if a < 25:
            continue
        sc = -np.hypot(*(cen[i] - prev[:2])) if prev is not None and np.isfinite(prev[0]) else a
        if best is None or sc > best[0]:
            best = (sc, i)
    if best is None:
        return (np.nan, np.nan, 0)
    return (cen[best[1]][0], cen[best[1]][1], st[best[1], cv2.CC_STAT_AREA])


def track(frames):
    out, pb, pr = [], None, None
    for f in frames:
        mb, mr = ball_masks(f)
        pb, pr = centroid(mb, pb), centroid(mr, pr)
        out.append([*pb, *pr])
    return np.array(out)


def cloth_corners(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 0] >= 8) & (hsv[..., 0] <= 20) & (hsv[..., 1] > 200) & (hsv[..., 2] > 120)).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
    ap = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True)[:, 0, :]
    return int(m.sum()), ap.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--acwm", default=os.path.join(os.environ.get("DATASET_DIR", "."), "acwm_phys/deformable/clothmove"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    summary = {}
    for name, (sdir, prefix, n) in SPLITS.items():
        paths = [f"{args.acwm}/{sdir}/{prefix}episode_{i:05d}.mp4" for i in range(n)]
        vids = [read_frames(p) for p in paths]
        f0 = np.stack([v[0] for v in vids])
        cv2.imwrite(f"{args.out}/{name}_f0_median.png", np.median(f0, 0).astype(np.uint8))
        cv2.imwrite(f"{args.out}/{name}_f0_std.png", np.clip(f0.astype(float).std(0).mean(-1) * 4, 0, 255).astype(np.uint8))
        np.save(f"{args.out}/tracks_{name}.npy", np.stack([track(v) for v in vids]))
        rows, tops = [], []
        for v in vids:
            area, ap_ = cloth_corners(v[0])
            if len(ap_) != 4:
                rows.append([np.nan] * 8)
                tops.append([np.nan] * 4)
                continue
            srt = sorted(ap_, key=lambda p: p[1])
            top, bot = sorted(srt[:2], key=lambda p: p[0]), sorted(srt[2:], key=lambda p: p[0])
            pl, pr = on_plane(*bot[0], 1, 0.0), on_plane(*bot[1], 1, 0.0)  # bottom corners on the floor
            x0 = 0.5 * (pl[0] + pr[0])
            rows.append([area, pl[0], pl[2], pr[0], pr[2], x0, 0.5 * (pl[2] + pr[2]), np.hypot(pl[0] - pr[0], pl[2] - pr[2])])
            tl, tr = on_plane(*top[0], 0, x0), on_plane(*top[1], 0, x0)  # top corners on the cloth plane
            tops.append([tl[1], tr[1], tl[2], tr[2]])
        G = np.array(rows)
        np.save(f"{args.out}/geom_{name}.npy", G)
        T = np.load(f"{args.out}/tracks_{name}.npy")
        tops = np.array(tops)
        ball_y = []
        for i in range(len(G)):  # balls on the cloth plane of their episode
            if np.isfinite(G[i, 5]):
                ball_y.append([on_plane(T[i, 0, 0], T[i, 0, 1], 0, G[i, 5])[1], on_plane(T[i, 0, 3], T[i, 0, 4], 0, G[i, 5])[1]])
        by = np.nanmean(np.array(ball_y), 0)
        summary[name] = dict(width=float(np.nanmean(G[:, 7])), z_center=float(np.nanmean(G[:, 6])), x0_min=float(np.nanmin(G[:, 5])), x0_max=float(np.nanmax(G[:, 5])),
                             x0_mean=float(np.nanmean(G[:, 5])), top_corner_y=float(np.nanmean(tops[:, :2])), ball_y_blue=float(by[0]), ball_y_red=float(by[1]))
        print(name, json.dumps({k: round(v, 3) for k, v in summary[name].items()}))
    # world displacement of a ball per unit of action: pixel velocity regression, then the model Jacobian at the start position of each ball
    m = torch.load(f"{args.acwm}/ind_train/metadata.pt", weights_only=True)[:200]
    A = np.stack([e["actions"].numpy() for e in m]).astype(float)
    T = np.load(f"{args.out}/tracks_ind.npy")
    G = np.load(f"{args.out}/geom_ind.npy")
    for bname, pc, ac, key in (("blue", [0, 1], [4, 5, 6], "ball_y_blue"), ("red", [3, 4], [0, 1, 2], "ball_y_red")):
        dP = T[:, 1:, pc] - T[:, :-1, pc]
        ok = np.isfinite(dP).all(-1) & (np.arange(64)[None] >= 3)
        X, Y = A[:, :, ac][ok], dP[ok]
        W = np.linalg.lstsq(np.c_[X, np.ones(len(X))], Y, rcond=None)[0]
        J = W[:3].T  # pixels per unit of action, (2, 3)
        z = summary["ind"]["z_center"] + (0.31 if bname == "blue" else -0.31)
        P = np.array([np.nanmean(G[:, 5]), summary["ind"][key], z])
        M = np.stack([(project(P + 1e-5 * e) - project(P - 1e-5 * e)) / 2e-5 for e in np.eye(3)], 1)
        print(f"{bname}: pixel Jacobian per unit of action\n{J.round(0)}\n  world units per unit of action (least squares fit to the model Jacobian at the start position): {(J * M).sum() / (M * M).sum():.2f}")
    targets = {}
    for name, (sdir, prefix, n) in SPLITS.items():
        areas = [cloth_pixels(cv2.cvtColor(read_frames(f"{args.acwm}/{sdir}/{prefix}episode_{i:05d}.mp4", 3)[3], cv2.COLOR_BGR2RGB)) for i in range(n)]
        targets[{"ind": "mid"}.get(name, name)] = float(np.mean(areas))
    json.dump(targets, open(f"{args.out}/targets.json", "w"), indent=1)
    print("cloth pixels at frame 3 (512x512):", json.dumps({k: round(v) for k, v in targets.items()}), " small/mid %.4f large/mid %.4f" % (targets["small"] / targets["mid"], targets["large"] / targets["mid"]))


if __name__ == "__main__":
    main()
