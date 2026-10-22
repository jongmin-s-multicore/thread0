"""Figure that puts frames of our PyFleX Cloth Move videos next to the ACWM-Phys Cloth Move videos (rows: ACWM / ours, columns: frames).

  replay mode (needs pyflex): for every size the ACWM episode's actions (and the cloth plane x0 measured from its first frame) are replayed in
    our simulator, so both rows show the same action sequence:
      python compare_figure.py replay <out.png> --acwm <ACWM clothmove dir> --geom <geom_{ind,small,large}.npy prefix> --episodes 0,1
  videos mode: our own generated videos (<root>/<split>/episode_*.mp4) against ACWM episodes with the same index:
      python compare_figure.py videos <out.png> --acwm <ACWM clothmove dir> --ours <cloth_sim root> --episodes 0,1,2

Panels are butted together and carry no title; the row names and the frame numbers are the only text.
"""
import argparse
import os
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True})
SIZES = [("mid", "ind_train", "", "ind"), ("small", "ood_test", "smaller_", "small"), ("large", "ood_test", "larger_", "large")]
OURS_SPLIT = {"mid": "ind_{}", "small": "small_{}", "large": "large_{}"}  # filled with --kind (train or test)


def read_video(path):
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    return out


def draw(rows, frames, out, crop=None, px=200):
    """rows: list of (label, list of frames); one image row per entry"""
    r, c = len(rows), len(frames)
    fig = plt.figure(figsize=(c * px / 100 + 0.5, r * px / 100 + 0.25), dpi=100)
    gs = fig.add_gridspec(r, c, left=0.5 / (c * px / 100 + 0.5), right=1, top=1 - 0.25 / (r * px / 100 + 0.25), bottom=0, wspace=0, hspace=0)
    for i, (label, fr) in enumerate(rows):
        for j, k in enumerate(frames):
            ax = fig.add_subplot(gs[i, j])
            img = fr[k]
            if crop is not None:
                img = img[crop[0]:crop[1], crop[2]:crop[3]]
            ax.imshow(img, interpolation="antialiased")
            ax.axis("off")
            if j == 0:
                ax.text(-0.04, 0.5, label, transform=ax.transAxes, ha="right", va="center", fontsize=7, rotation=90)
            if i == 0:
                ax.text(0.5, 1.02, str(k), transform=ax.transAxes, ha="center", va="bottom", fontsize=7)
    fig.savefig(out, dpi=100)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["replay", "videos"])
    ap.add_argument("out")
    ap.add_argument("--acwm", required=True)
    ap.add_argument("--geom", default="", help="prefix of geom_<ind|small|large>.npy (cloth plane x0 per ACWM episode), replay mode")
    ap.add_argument("--ours", default="", help="generated dataset root, videos mode")
    ap.add_argument("--kind", default="test", help="videos mode: which of our splits (<size>_train or <size>_test)")
    ap.add_argument("--episodes", default="0")
    ap.add_argument("--frames", default="0,2,4,8,16,32,48,64")
    ap.add_argument("--sizes", default="mid,small,large")
    ap.add_argument("--env", default="", help="replay mode: python dict of ClothMoveEnv keyword arguments")
    args = ap.parse_args()
    frames = [int(v) for v in args.frames.split(",")]
    eps = [int(v) for v in args.episodes.split(",")]
    rows = []
    env = None
    if args.mode == "replay":
        import torch

        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from cloth_env import ClothMoveEnv

        env = ClothMoveEnv(**(eval(args.env) if args.env else {}))
    for size, sdir, prefix, gname in SIZES:
        if size not in args.sizes.split(","):
            continue
        for ep in eps:
            ref = read_video(os.path.join(args.acwm, sdir, f"{prefix}episode_{ep:05d}.mp4"))
            rows.append((f"ACWM {size}", ref))
            if args.mode == "replay":
                meta = torch.load(os.path.join(args.acwm, sdir, "metadata.pt"), weights_only=True)
                meta = [m for m in meta if m["video_path"].startswith(prefix)]
                actions = meta[ep]["actions"].numpy()
                x0 = float(np.load(f"{args.geom}geom_{gname}.npy")[ep, 5])
                fr = [env.reset(seed=ep, size=size, x0=x0)] + [env.step(actions[t]) for t in range(64)]
            else:
                fr = read_video(os.path.join(args.ours, OURS_SPLIT[size].format(args.kind), f"episode_{ep:05d}.mp4"))
            rows.append((f"ours {size}", fr))
    draw(rows, frames, args.out)
    print("saved", args.out, f"{len(rows)} rows x {len(frames)} columns")


if __name__ == "__main__":
    main()
