"""Generate the PyFleX Cloth Move dataset in the ACWM-Phys layout (one worker process).

<out>/<split>/episode_%05d.mp4          512x512, 16 fps, 65 frames, h264 yuv420p
<out>/<split>/.meta/episode_%05d.json    seed, actions, cloth size ... of that episode (merged into metadata.pt by merge_meta.py)

Splits (cloth size, episodes, seed offset): ind_train / ind_test = mid, small_train / small_test = small, large_train / large_test = large.
Episode i of a split is tried with seed = offset + 10000 * attempt + i; the first attempt that stays stable is kept (the seed that is
kept is stored), so every split has exactly its number of episodes. An episode is unstable when a particle is NaN or leaves the scene,
a cloth edge is stretched to more than STRETCH_MAX times its rest length, or the cloth sinks into the sphere.

usage:  python gen_dataset.py <out dir> --splits ind_train,small_train --worker 0 --workers 8 [--n 2000] [--first 0]
A finished episode (mp4 and json present) is skipped, so a run can be restarted. Workers w of K take the episodes i with i % K == w.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from actions import sample_actions  # noqa: E402
from cloth_env import FPS, IMG, SIZES, ClothMoveEnv, ball_start  # noqa: E402

SPLITS = {  # name: (size, episodes, seed offset)
    "ind_train": ("mid", 2000, 1_000_000),
    "ind_test": ("mid", 100, 2_000_000),
    "small_train": ("small", 2000, 3_000_000),
    "small_test": ("small", 100, 4_000_000),
    "large_train": ("large", 2000, 5_000_000),
    "large_test": ("large", 100, 6_000_000),
}
MAX_ATTEMPTS = 10


def write_video(path, frames, crf=23):
    tmp = path + ".part.mp4"
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{IMG}x{IMG}", "-r", str(FPS), "-i", "-", "-an",
           "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p", "-threads", "2", tmp]
    p = subprocess.run(cmd, input=np.ascontiguousarray(frames).tobytes(), capture_output=True)
    if p.returncode != 0:
        raise RuntimeError("ffmpeg failed: " + p.stderr.decode()[-500:])
    os.replace(tmp, path)


def make_episode(env, size, seed):
    """one attempt: returns (frames (65, H, W, 3) uint8, actions (64, 8) float32, ok, info)"""
    rng = np.random.default_rng(seed)
    x0 = float(rng.uniform(*SIZES[size]["x0"]))
    actions = sample_actions(rng, *ball_start(size), x0=x0)
    env.reset(seed=seed, size=size, x0=x0)
    frames, ok = env.rollout(actions)
    info = dict(env.info)
    info["fail"] = "" if ok else env.fail
    return frames, actions, ok, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--splits", default=",".join(SPLITS))
    ap.add_argument("--n", type=int, default=0, help="episodes per split (default: the split's own count)")
    ap.add_argument("--first", type=int, default=0, help="first episode index")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--substeps", type=int, default=0)
    ap.add_argument("--no_video", action="store_true", help="benchmark: simulate and render but do not encode or write")
    ap.add_argument("--log", default="", help="jsonl file with one line per finished episode (default <out>/gen_log_<worker>.jsonl)")
    args = ap.parse_args()
    kw = {"substeps": args.substeps} if args.substeps else {}
    env = ClothMoveEnv(**kw)
    log_path = args.log or os.path.join(args.out, f"gen_log_{args.worker}.jsonl")
    os.makedirs(args.out, exist_ok=True)
    logf = open(log_path, "a")
    t_start = time.time()
    n_done = n_fail = 0
    for split in args.splits.split(","):
        size, n_split, offset = SPLITS[split]
        n = args.n or n_split
        d = os.path.join(args.out, split)
        os.makedirs(os.path.join(d, ".meta"), exist_ok=True)
        for i in range(args.first + args.worker, args.first + n, args.workers):
            mp4, meta = os.path.join(d, f"episode_{i:05d}.mp4"), os.path.join(d, ".meta", f"episode_{i:05d}.json")
            if not args.no_video and os.path.exists(mp4) and os.path.exists(meta):
                continue
            for attempt in range(MAX_ATTEMPTS):
                seed = offset + 10000 * attempt + i
                t0 = time.time()
                frames, actions, ok, info = make_episode(env, size, seed)
                t_sim = time.time() - t0
                if ok:
                    break
                n_fail += 1
                logf.write(json.dumps(dict(split=split, i=i, seed=seed, attempt=attempt, failed=True, reason=info["fail"], x0=round(info["x0"], 3), t=round(t_sim, 2), frames=len(frames))) + "\n")
                logf.flush()
            else:
                raise RuntimeError(f"{split} episode {i}: {MAX_ATTEMPTS} unstable attempts")
            t1 = time.time()
            if not args.no_video:
                write_video(mp4, frames)
                rec = dict(video_path=f"episode_{i:05d}.mp4", actions=actions.tolist(), length=int(len(frames)), seed=int(seed), cloth_dimx=int(info["cloth_dimx"]),
                           cloth_dimy=int(info["cloth_dimy"]), x0=round(info["x0"], 5), n_attempts=attempt + 1)
                with open(meta + ".tmp", "w") as f:
                    json.dump(rec, f)
                os.replace(meta + ".tmp", meta)
            n_done += 1
            logf.write(json.dumps(dict(split=split, i=i, seed=seed, attempt=attempt, failed=False, t_sim=round(t_sim, 2), t_enc=round(time.time() - t1, 2), t_end=round(time.time(), 2), **env.perf())) + "\n")
            logf.flush()
            if n_done % 20 == 0:
                print(f"[worker {args.worker}] {n_done} episodes, {n_fail} unstable attempts, {(time.time() - t_start) / n_done:.2f} s/episode", flush=True)
    print(f"[worker {args.worker}] done: {n_done} episodes, {n_fail} unstable attempts, {time.time() - t_start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
