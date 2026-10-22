"""Check a generated Cloth Move dataset (ACWM-Phys layout) and measure the cloth size in every episode.

  python verify_dataset.py <root> [--splits ind_train,...] [--workers 8] [--out summary.json] [--ref ind_train]

For every split: metadata.pt loads with weights_only=True; every entry has video_path, actions (64, 8) float32, length 65, seed, cloth_dimx, cloth_dimy;
pick flags are 1, the first 3 actions are 0, no NaN; every video decodes to 65 frames of 512x512; the cloth pixels (same HSV rule as the evaluation) are
counted in frame 3 (and frame 0) of every episode. The size ratios are taken against the mean of --ref (default ind_train, falls back to the first split).
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from measure import cloth_pixels  # noqa: E402

KEYS = ("video_path", "actions", "length", "seed", "cloth_dimx", "cloth_dimy")
SIZES = ["a026", "a040", "a060", "a080", "ind", "a125", "a160", "a200", "a248"]
ALL = [f"{size}_{kind}" for size in SIZES for kind in ("train", "test")] + ["small_train", "small_test", "large_train", "large_test"]
EXPECTED = {f"{size}_{kind}": n for size in SIZES for kind, n in (("train", 2000), ("test", 100))}


def check_video(path):
    cap = cv2.VideoCapture(path)
    n, a0, a3, shape = 0, None, None, None
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if n in (0, 3):
            px = cloth_pixels(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
            a0, a3 = (px, a3) if n == 0 else (a0, px)
        shape = f.shape
        n += 1
    fps = cap.get(cv2.CAP_PROP_FPS)
    return dict(frames=n, shape=shape, fps=fps, f0=a0, f3=a3, bytes=os.path.getsize(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--splits", default="")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="")
    ap.add_argument("--ref", default="ind_train")
    ap.add_argument("--strict", action="store_true", help="require the full episode counts (2000 / 100)")
    args = ap.parse_args()
    splits = args.splits.split(",") if args.splits else [s for s in ALL if os.path.isdir(os.path.join(args.root, s))]
    summary, problems = {}, []
    with Pool(args.workers) as pool:
        for sp in splits:
            d = os.path.join(args.root, sp)
            meta = torch.load(os.path.join(d, "metadata.pt"), map_location="cpu", weights_only=True)
            n = len(meta)
            if args.strict and n != EXPECTED[sp]:
                problems.append(f"{sp}: {n} episodes, expected {EXPECTED[sp]}")
            for i, e in enumerate(meta):
                miss = [k for k in KEYS if k not in e]
                a = e["actions"]
                if miss or a.shape != (64, 8) or a.dtype != torch.float32 or e["length"] != 65 or not torch.isfinite(a).all() or not (a[:, [3, 7]] == 1).all() or a[:3][:, [0, 1, 2, 4, 5, 6]].abs().max() > 0 or e["video_path"] != f"episode_{i:05d}.mp4":
                    problems.append(f"{sp} entry {i}: missing {miss} / shape {tuple(a.shape)} / dtype {a.dtype} / length {e.get('length')}")
            vids = pool.map(check_video, [os.path.join(d, e["video_path"]) for e in meta], chunksize=8)
            bad = [i for i, v in enumerate(vids) if v["frames"] != 65 or v["shape"] != (512, 512, 3) or abs(v["fps"] - 16) > 1e-3]
            problems += [f"{sp} episode {i}: {vids[i]['frames']} frames, shape {vids[i]['shape']}, fps {vids[i]['fps']}" for i in bad[:10]]
            f3, f0 = np.array([v["f3"] for v in vids], float), np.array([v["f0"] for v in vids], float)
            summary[sp] = dict(episodes=n, f3_mean=float(f3.mean()), f3_std=float(f3.std()), f3_min=float(f3.min()), f3_max=float(f3.max()), f0_mean=float(f0.mean()),
                               kb_per_video=float(np.mean([v["bytes"] for v in vids]) / 1024), dimx=sorted({int(e["cloth_dimx"]) for e in meta})[:3] + ["..."], seeds_unique=len({int(e["seed"]) for e in meta}) == n,
                               attempts_mean=float(np.mean([e.get("n_attempts", 1) for e in meta])))
            print(sp, json.dumps({k: (round(v, 1) if isinstance(v, float) else v) for k, v in summary[sp].items()}), flush=True)
    ref = summary.get(args.ref) or summary[splits[0]]
    for sp, s in summary.items():
        s["ratio_to_ref"] = s["f3_mean"] / ref["f3_mean"]
    print("size ratio (cloth pixels at frame 3, mean over episodes, relative to %s):" % args.ref, {sp: round(s["ratio_to_ref"], 4) for sp, s in summary.items()})
    print("problems:", problems if problems else "none")
    if args.out:
        json.dump(dict(summary=summary, problems=problems), open(args.out, "w"), indent=1)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
