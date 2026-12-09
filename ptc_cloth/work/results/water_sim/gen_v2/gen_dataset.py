"""Generate water_sim (one worker process). Design results/lab/design/20261209_multi_amount, 1.4 and 12; format agreed with Coder0 (sand_sim).

<out>/<split>/episode_%05d.mp4          512x512, 16 fps, h264 yuv420p; 65 frames (train, dec) or 276 frames (test)
<out>/<split>/.meta/episode_%05d.json    video_path, actions (frames - 1, 3), length, seed, amount, n_particles, n_pour, per-frame counts (merge_meta.py)
<out>/<split>/particles/episode_%05d.npz positions float16 (frames, N, 3), for the episodes 0-19 of every split (checks)

Splits: a<amount>_{train,test,dec}. Version S (design 1.4, the default of --version): train a075 300, a100 900 (multi uses its first 300), a150 300;
test every amount 50; dec every amount 150. Full: twice these. Episode i of a split has seed offset + i (a failed episode is retried with
offset + 100000 * attempt + i); the first attempt without NaN is kept.
usage: python gen_dataset.py <out> [--splits a,b] [--n N] [--worker w --workers K] [--version S|full]
A finished episode (mp4 and json) is skipped, so a run can be restarted; worker w of K takes the episodes with i % K == w, split by split in turn."""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import water_env as W  # noqa: E402

AMOUNTS = list(W.AMOUNT_LAYERS)
SIZES_S = {**{f"{a}_train": n for a, n in (("a075", 300), ("a100", 900), ("a150", 300))}, **{f"{a}_test": 50 for a in AMOUNTS}, **{f"{a}_dec": 150 for a in AMOUNTS}}
KINDS = {"train": 0, "test": 400_000, "dec": 700_000}
N_PARTICLE_SPLIT = 20  # particles.npz for the first episodes of every split


def split_info(split):
    amount, kind = split.split("_")
    return amount, kind, 20_000_000 + 1_000_000 * AMOUNTS.index(amount) + KINDS[kind], W.N_FRAMES_LONG if kind == "test" else W.N_FRAMES


def write_video(path, frames):
    tmp = path + ".part.mp4"
    cmd = [os.environ.get("FFMPEG", "ffmpeg"), "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W.IMG}x{W.IMG}", "-r", str(W.FPS), "-i", "-",
           "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "23", "-pix_fmt", "yuv420p", "-threads", "2", tmp]
    p = subprocess.run(cmd, input=np.ascontiguousarray(frames).tobytes(), capture_output=True)
    if p.returncode != 0:
        raise RuntimeError("ffmpeg failed: " + p.stderr.decode()[-500:])
    os.replace(tmp, path)


def tasks_of(splits, n_of, worker, workers):
    """episode index first, so that every split grows at the same pace"""
    n_max = max(n_of[s] for s in splits)
    return [(s, i) for i in range(n_max) for s in splits if i < n_of[s] and i % workers == worker]


def make_one(env, out, split, i, logf):
    amount, kind, offset, n_frames = split_info(split)
    d = os.path.join(out, split)
    os.makedirs(os.path.join(d, ".meta"), exist_ok=True)
    mp4, meta = os.path.join(d, f"episode_{i:05d}.mp4"), os.path.join(d, ".meta", f"episode_{i:05d}.json")
    if os.path.exists(mp4) and os.path.exists(meta):
        return False
    for attempt in range(5):
        seed = offset + 100_000 * attempt + i
        t0 = time.time()
        frames, actions, info, pos = env.episode(amount, seed, n_frames, keep_positions=i < N_PARTICLE_SPLIT)
        t_sim = time.time() - t0
        if not info["fail"]:
            break
        logf.write(json.dumps(dict(split=split, i=i, seed=seed, failed=True, reason=info["fail"])) + "\n")
        logf.flush()
    else:
        raise RuntimeError(f"{split} episode {i}: 5 unstable attempts")
    t1 = time.time()
    write_video(mp4, frames)
    if pos is not None:
        os.makedirs(os.path.join(d, "particles"), exist_ok=True)
        np.savez_compressed(os.path.join(d, "particles", f"episode_{i:05d}.npz"), positions=pos)
    rec = dict(video_path=f"episode_{i:05d}.mp4", actions=actions.tolist(), length=int(len(frames)), seed=int(seed), amount=int(amount[1:]) / 100,
               n_particles=info["n_particles"], n_pour=info["n_pour"], n_attempts=attempt + 1, draw_mesh=W.DRAW_MESH,
               **{k: info[k] for k in ("in_cup", "poured", "spilled", "in_air", "box_out", "water_px", "box_px", "cup_px")})
    with open(meta + ".tmp", "w") as f:
        json.dump(rec, f)
    os.replace(meta + ".tmp", meta)
    logf.write(json.dumps(dict(split=split, i=i, seed=seed, failed=False, t_sim=round(t_sim, 2), t_enc=round(time.time() - t1, 2), t_end=round(time.time(), 1))) + "\n")
    logf.flush()
    return True


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--splits", default="")
    ap.add_argument("--n", type=int, default=0, help="episodes per split (default: the split's count)")
    ap.add_argument("--version", choices=["S", "full"], default="S")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args(argv)
    splits = args.splits.split(",") if args.splits else list(SIZES_S)
    mult = 1 if args.version == "S" else 2
    n_of = {s: args.n or mult * SIZES_S.get(s, 0) for s in splits}
    assert all(n_of.values()), f"no episode count for {[s for s in splits if not n_of[s]]}: pass --n"
    os.makedirs(args.out, exist_ok=True)
    env = W.WaterPourEnv()
    done, t0 = 0, time.time()
    with open(os.path.join(args.out, f"gen_log_{args.worker}.jsonl"), "a") as logf:
        for split, i in tasks_of(splits, n_of, args.worker, args.workers):
            done += make_one(env, args.out, split, i, logf)
            if done and done % 20 == 0:
                print(f"[worker {args.worker}] {done} episodes, {(time.time() - t0) / done:.2f} s/episode", flush=True)
    print(f"[worker {args.worker}] done: {done} episodes, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
