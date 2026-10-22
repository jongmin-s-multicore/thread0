"""Merge the per-episode json files <split>/.meta/episode_*.json written by gen_dataset.py into <split>/metadata.pt
(a pickled list of dicts like ACWM-Phys: video_path, actions (64, 8) float32 tensor, length, seed, cloth_dimx, cloth_dimy; plus x0, n_attempts).
usage: python merge_meta.py <out dir> [split ...]   (needs torch; default: every split directory that has a .meta folder)"""
import glob
import json
import os
import sys

import torch

EXPECTED = {f"{size}_{kind}": n for size in ["a026", "a040", "a060", "a080", "ind", "a125", "a160", "a200", "a248"] for kind, n in (("train", 2000), ("test", 100))}


def merge(split_dir, expected=None):
    files = sorted(glob.glob(os.path.join(split_dir, ".meta", "episode_*.json")))
    recs = []
    for f in files:
        r = json.load(open(f))
        r["actions"] = torch.tensor(r["actions"], dtype=torch.float32)
        assert r["actions"].shape == (64, 8) and r["length"] == 65, f
        recs.append(r)
    idx = [int(r["video_path"][len("episode_"):-len(".mp4")]) for r in recs]
    assert idx == list(range(len(idx))), f"{split_dir}: episode indices are not 0..{len(idx) - 1} (missing episodes)"
    if expected is not None:
        assert len(recs) == expected, f"{split_dir}: {len(recs)} episodes, expected {expected}"
    for r in recs:
        assert os.path.getsize(os.path.join(split_dir, r["video_path"])) > 0, r["video_path"]
    torch.save(recs, os.path.join(split_dir, "metadata.pt"))
    return len(recs)


if __name__ == "__main__":
    root = sys.argv[1]
    splits = sys.argv[2:] or [d for d in sorted(os.listdir(root)) if os.path.isdir(os.path.join(root, d, ".meta"))]
    for sp in splits:
        n = merge(os.path.join(root, sp), EXPECTED.get(sp) if os.environ.get("CLOTHSIM_STRICT") else None)
        print(f"{sp}: {n} episodes -> metadata.pt")
