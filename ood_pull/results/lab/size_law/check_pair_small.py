"""CC1 small check, part 2: the pairs of a small gen_ladder.py run. Reads <root> (the output of `gen_ladder.py <root> --units <size>:pilot:<n>:1+3` after `--merge`) and compares the n1 and n3 episode of every index:
  the raw frame 0 of the simulator (<split>/.frame0/episode_%05d.png, lossless) is the same pixel for pixel (max abs difference 0), the raw cloth pixel counts at frame 3 are the same (px3_raw; the first
  three actions are zero, so the state at frame 3 is the same too), x0, reset seed, cloth size and n_attempts are the same, the action seeds and the noise scales differ (1 and 3), the actions differ,
  65 frames of 512x512 in both videos. The decoded mp4 frames are compared and written (frame0_mp4_max_abs_diff, no condition): x264 looks ahead, so the decoded frame 0 of two videos that have the same
  raw frame 0 and other later frames differs by compression noise (gen_ladder.py docstring).
usage: python check_pair_small.py <root> <size> <out.json>      (python with cv2, numpy, torch: the env of thread0)
rc 0 when every condition holds for every episode."""
import json
import os
import sys

import cv2
import numpy as np
import torch

root, size, out = sys.argv[1:4]


def frames(path):
    cap = cv2.VideoCapture(path)
    f = []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        f.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    return np.stack(f)


m1 = torch.load(os.path.join(root, f"{size}_pilot_n1", "metadata.pt"), map_location="cpu", weights_only=True)
m3 = torch.load(os.path.join(root, f"{size}_pilot_n3", "metadata.pt"), map_location="cpu", weights_only=True)
rows, ok_all = [], len(m1) == len(m3) and len(m1) > 0
for i, (a, b) in enumerate(zip(m1, m3)):
    f1, f3 = frames(os.path.join(root, f"{size}_pilot_n1", a["video_path"])), frames(os.path.join(root, f"{size}_pilot_n3", b["video_path"]))
    p1, p3 = (cv2.imread(os.path.join(root, f"{size}_pilot_{n}", ".frame0", f"episode_{i:05d}.png"), cv2.IMREAD_COLOR) for n in ("n1", "n3"))
    d_raw = int(np.abs(p1.astype(int) - p3.astype(int)).max()) if (p1 is not None and p3 is not None and p1.shape == p3.shape) else -1
    d_mp4 = int(np.abs(f1[0].astype(int) - f3[0].astype(int)).max())
    r = {"episode": i, "frame0_raw_max_abs_diff": d_raw, "frame0_raw_shape": [None if p1 is None else list(p1.shape), None if p3 is None else list(p3.shape)], "frame0_mp4_max_abs_diff": d_mp4,
         "frame0_mp4_mean_abs_diff": float(np.abs(f1[0].astype(int) - f3[0].astype(int)).mean()), "frames": [int(len(f1)), int(len(f3))], "shape": [list(f1.shape[1:]), list(f3.shape[1:])],
         "x0": [a["x0"], b["x0"]], "seed": [a["seed"], b["seed"]], "cloth_dim": [[a["cloth_dimx"], a["cloth_dimy"]], [b["cloth_dimx"], b["cloth_dimy"]]], "n_attempts": [a["n_attempts"], b["n_attempts"]],
         "noise_scale": [a["noise_scale"], b["noise_scale"]], "action_seed": [a["action_seed"], b["action_seed"]], "actions_max_abs_diff": float((a["actions"] - b["actions"]).abs().max()),
         "px3_raw": [a["px3_raw"], b["px3_raw"]], "last_frame_mp4_max_abs_diff": int(np.abs(f1[-1].astype(int) - f3[-1].astype(int)).max()),
         "held_by_structure": [a["held_by_structure"], b["held_by_structure"]], "held_dist_max": [a["held_dist_max"], b["held_dist_max"]]}
    r["pass"] = bool(d_raw == 0 and r["px3_raw"][0] == r["px3_raw"][1] and r["frames"] == [65, 65] and r["shape"][0] == [512, 512, 3] == r["shape"][1] and a["x0"] == b["x0"] and a["seed"] == b["seed"]
                     and r["cloth_dim"][0] == r["cloth_dim"][1] and r["n_attempts"][0] == r["n_attempts"][1] and r["noise_scale"] == [1.0, 3.0] and a["action_seed"] != b["action_seed"]
                     and r["actions_max_abs_diff"] > 0)
    ok_all &= r["pass"]
    rows.append(r)
    print(f"episode {i}: raw frame 0 max abs diff {d_raw}, px3_raw {a['px3_raw']} / {b['px3_raw']}, x0 {a['x0']} / {b['x0']}, seed {a['seed']} / {b['seed']}, noise {a['noise_scale']} / {b['noise_scale']}, "
          f"actions differ by up to {r['actions_max_abs_diff']:.4f}; decoded mp4 frame 0 differs by {d_mp4} (mean {r['frame0_mp4_mean_abs_diff']:.3f}, codec), pass {r['pass']}", flush=True)
json.dump({"made_by": "check_pair_small.py", "root": root, "size": size, "episodes": rows, "pass": bool(ok_all)}, open(out, "w"), indent=1)
print("pairs:", "PASS" if ok_all else "FAIL", "->", out)
sys.exit(0 if ok_all else 1)
