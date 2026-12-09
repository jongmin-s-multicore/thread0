"""water_sim, design 36.3 (narrative): per test amount the share of the screen's water pixels that is water fallen off the table. Coder1 2026-12-09.
usage: python ma_water_spill.py <water data root> <out spill.json>     (dino_wm env: numpy, decord; the data's particles/ folders; never overwritten)
Particle positions are saved for the first 20 episodes of a split only: the share is computed on those (their number is written).
At the model frames (raw 0, 5, .., 270): fallen = particles below the table top; their screen places by the generator's camera; a fallen-water pixel is a pixel
of the water colour rule within DISK_PX of such a place (water hidden by the table is not drawn, so it is not counted). share = sum of fallen-water pixels /
sum of all water-colour pixels over those frames and episodes (512 x 512 video frames)."""
import argparse
import glob
import json
import math
import os
from pathlib import Path

import numpy as np

# the generator's camera and table (results/water_sim/gen_v5/water_env.py; the test compares them)
IMG, TABLE_H = 512, 1.2
CAM_POS, CAM_FOV = np.array([-0.5, 1.5 + TABLE_H, 5.0]), math.pi / 4
LOW = TABLE_H - 0.05
DISK_PX = 6  # about the drawn radius of one particle (0.055 apart) at the camera's distance, with a margin
FRAMES = list(range(0, 271, 5))


def water_mask(img):
    a = img.astype(np.int16)
    return (a[..., 2] - a[..., 0] > 40) & (a[..., 2] - a[..., 1] > 5)


def project(pts):
    f = (IMG / 2) / math.tan(CAM_FOV / 2)
    d = CAM_POS[2] - pts[:, 2]
    return np.stack([IMG / 2 + f * (pts[:, 0] - CAM_POS[0]) / d, IMG / 2 - f * (pts[:, 1] - CAM_POS[1]) / d], 1)


def disks(uv):
    """bool (IMG, IMG): pixels within DISK_PX of any of the places"""
    m = np.zeros((IMG, IMG), bool)
    r = DISK_PX
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    inside = xx * xx + yy * yy <= r * r
    offs = np.stack([xx[inside], yy[inside]], 1)
    keep = (uv[:, 0] > -r) & (uv[:, 0] < IMG + r) & (uv[:, 1] > -r) & (uv[:, 1] < IMG + r)
    if keep.any():
        p = (np.floor(uv[keep]).astype(np.int64)[:, None] + offs[None]).reshape(-1, 2)
        p = p[(p >= 0).all(1) & (p < IMG).all(1)]
        m[p[:, 1], p[:, 0]] = True
    return m


def fallen_pixels(frames, positions):
    """frames (k, IMG, IMG, 3) and positions (k, N, 3) at the same instants -> (fallen-water pixels, all water pixels)"""
    got = total = 0
    for img, q in zip(frames, positions):
        water = water_mask(img)
        total += int(water.sum())
        q = q[(q[:, 1] < LOW) & (CAM_POS[2] - q[:, 2] > 0.1)]
        if len(q):
            got += int((water & disks(project(q))).sum())
    return got, total


def read_video(path):
    import decord
    return decord.VideoReader(str(path), num_threads=1).get_batch(FRAMES).asnumpy()


def split_share(split_dir):
    got = total = n = 0
    for p in sorted(glob.glob(os.path.join(split_dir, "particles", "episode_*.npz"))):
        name = Path(p).stem
        pos = np.load(p)["positions"][FRAMES].astype(np.float32)
        g, t = fallen_pixels(read_video(os.path.join(split_dir, name + ".mp4")), pos)
        got, total, n = got + g, total + t, n + 1
    return {"episodes": n, "fallen_px": got, "water_px": total, "share": got / total if total else None}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("out")
    args = ap.parse_args(argv)
    if os.path.exists(args.out):
        raise SystemExit(f"{args.out} exists: never overwritten")
    res = {}
    for d in sorted(glob.glob(os.path.join(args.data, "a*_test"))):
        a = os.path.basename(d).split("_")[0]
        res[a] = split_share(d)
        print(f"{a}: {res[a]}", flush=True)
    if not res:
        raise SystemExit(f"no test split under {args.data}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"disk_px": DISK_PX, "frames": [FRAMES[0], FRAMES[-1], 5], "per_amount": res}, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
