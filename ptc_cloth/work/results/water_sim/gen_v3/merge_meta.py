"""Merge <split>/.meta/episode_*.json into <split>/metadata.pt (a list of dicts; actions float32 tensor), as repro/cloth_sim/merge_meta.py.
usage: python merge_meta.py <out dir> [split ...]   (needs torch; refuses a split with a missing episode number)"""
import glob
import json
import os
import sys

import torch


def merge(split_dir):
    files = sorted(glob.glob(os.path.join(split_dir, ".meta", "episode_*.json")))
    recs = []
    for f in files:
        r = json.load(open(f))
        r["actions"] = torch.tensor(r["actions"], dtype=torch.float32)
        assert r["actions"].shape == (r["length"] - 1, 3), f
        recs.append(r)
    idx = [int(r["video_path"][len("episode_"):-len(".mp4")]) for r in recs]
    assert recs and idx == list(range(len(idx))), f"{split_dir}: episode numbers are not 0..{len(idx) - 1}"
    for r in recs:
        assert os.path.getsize(os.path.join(split_dir, r["video_path"])) > 0, r["video_path"]
    torch.save(recs, os.path.join(split_dir, "metadata.pt"))
    return len(recs)


if __name__ == "__main__":
    root = sys.argv[1]
    for sp in sys.argv[2:] or [d for d in sorted(os.listdir(root)) if os.path.isdir(os.path.join(root, d, ".meta"))]:
        print(f"{sp}: {merge(os.path.join(root, sp))} episodes -> metadata.pt")
