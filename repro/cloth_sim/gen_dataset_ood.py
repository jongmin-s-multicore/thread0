"""Generate the test splits of the action-OOD experiment (design results/lab/design/20261112_cloth_action_ood/design.md, 6; request CA1). One worker process.

Splits <size>_n<k>_test (default sizes ind and a125, noise scales k 1, 2, 3, 100 episodes each; --counts gives other numbers of episodes, e.g. ind_n1:100,ind_n3:200,a125_n1:100,a125_n3:300),
in the ACWM-Phys layout of gen_dataset.py, in their own folder (default $DATASET_DIR/cloth_sim_action_ood; the files of cloth_sim are not touched):
  <out>/<split>/episode_%05d.mp4          512x512, 16 fps, 65 frames, h264 yuv420p
  <out>/<split>/.meta/episode_%05d.json    one episode: the keys of gen_dataset.py (video_path, actions = the executed steps, length, seed, cloth_dimx, cloth_dimy, x0, n_attempts) and
                                           commanded_actions (64, 8) the steps that were asked for before the workspace limits and the sphere rule, size, noise_scale k,
                                           n_clipped_steps (steps where the executed step differs from the commanded one)
merge_meta.py (unchanged) turns the json files of a split into <split>/metadata.pt; verify_dataset.py (unchanged) checks the videos and the keys it knows.

The noise scale k only multiplies the stationary std of the AR(1) noise (actions_ood.py). The drift, the workspace limits and the sphere rule are those of actions.py.
Same seeds for all k of a size: episode i of a size uses seed = offset(size) + 10000 * attempt + i for every k that has an episode i (a split with fewer episodes than another one stops earlier:
with --counts ind_n1:100,ind_n3:200 the episodes 0-99 of ind_n1 and ind_n3 share their seeds and x0, the episodes 100-199 exist only in ind_n3). attempt is the first attempt in which the episode is stable
for ALL k that have the episode (an unstable episode at one k sends all of them to the next attempt, so n_attempts is the same for every k of an episode and the x0 of the episode is the same).
offset(size) = SEED_BASE + 1,000,000 * (index of the size in gen_dataset.SIZE_ORDER); SEED_BASE 30,000,000 is outside the seeds of cloth_sim (10,000,000 - 18,599,999 incl. the attempts).
At the start of a run the seeds an episode can use (all attempts, all episodes of the size) are compared with the seeds stored in the existing splits (--existing); an overlap stops the run.

usage:  python gen_dataset_ood.py <out dir> --worker 0 --workers 3 [--sizes ind,a125] [--ks 1,3] [--n 100] [--counts ind_n1:100,ind_n3:200,a125_n1:100,a125_n3:300] [--first 0]
        python gen_dataset_ood.py <out dir> --claim --name aog0w1 ...     (any number of workers share the work through claim files <out>/.claim/<size>_episode_%05d)
        python gen_dataset_ood.py <out dir> --check_seeds [--existing <cloth_sim>] ...     seed overlap of the planned and the stored seeds with the existing splits; prints a json
        python gen_dataset_ood.py <out dir> --clean_claims ...             remove the claim files of unfinished episodes (no worker may be running)
A finished episode (mp4 and json of every k that has the episode present) is skipped, so a run can be restarted. With --worker/--workers, worker w of K takes the episodes i with i % K == w.
With --claim a worker takes the next (episode index, size) whose claim file it can create. Needs pyflex and a GPU for rendering (CUDA_VISIBLE_DEVICES and EGL_GPU choose it, as for gen_dataset.py).
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from actions_ood import clipped_steps, k_name, sample_parts, split_name  # noqa: E402
from cloth_env import SIZES, ClothMoveEnv, ball_start  # noqa: E402
from gen_dataset import MAX_ATTEMPTS, SIZE_ORDER, write_video  # noqa: E402

SEED_BASE = 30_000_000
N_EPISODES = 100
DEFAULT_SIZES = ("ind", "a125")
DEFAULT_KS = (1.0, 2.0, 3.0)
EXISTING = os.path.join(os.environ.get("DATASET_DIR", "data"), "cloth_sim")


def seed_offset(size, seed_base=SEED_BASE):
    return seed_base + 1_000_000 * SIZE_ORDER.index(size)


def episode_seed(size, i, attempt, seed_base=SEED_BASE):
    return seed_offset(size, seed_base) + 10000 * attempt + i


def parse_counts(spec, sizes, ks, n_default=N_EPISODES):
    """{(size, k): number of episodes}: n_default for every split, --counts "ind_n1:100,ind_n3:200" overrides single splits"""
    counts = {(size, k): n_default for size in sizes for k in ks}
    for item in [x for x in (spec or "").split(",") if x.strip()]:
        name, _, n = item.partition(":")
        size, _, kk = name.strip().partition("_n")
        key = (size, float(kk))
        assert key in counts and n.isdigit(), f"--counts: {item!r} names no split of --sizes and --ks (e.g. ind_n3:200)"
        counts[key] = int(n)
    return counts


def n_max_of(counts, size):
    return max(n for (s, _), n in counts.items() if s == size)


def ks_of_episode(counts, size, i):
    """the scales that have an episode i of this size"""
    return sorted(k for (s, k), n in counts.items() if s == size and i < n)


def candidate_seeds(sizes, n, seed_base=SEED_BASE):
    """every seed an episode of these sizes can use (all attempts). n: episodes per size (an int, or {size: number})"""
    return {episode_seed(size, i, a, seed_base) for size in sizes for a in range(MAX_ATTEMPTS) for i in range(n[size] if isinstance(n, dict) else n)}


def stored_seeds(root):
    """{split: [seed, ...]} of the splits below root: from metadata.pt (needs torch) or, when a split has none, from its .meta/*.json files"""
    out = {}
    for d in sorted(glob.glob(os.path.join(root, "*", ""))):
        split = os.path.basename(os.path.dirname(d))
        mp = os.path.join(d, "metadata.pt")
        if os.path.exists(mp):
            import torch
            out[split] = [int(e["seed"]) for e in torch.load(mp, map_location="cpu", weights_only=True)]
        elif os.path.isdir(os.path.join(d, ".meta")):
            out[split] = [int(json.load(open(f))["seed"]) for f in sorted(glob.glob(os.path.join(d, ".meta", "episode_*.json")))]
    return out


def check_seeds(out, existing=EXISTING, sizes=DEFAULT_SIZES, n=N_EPISODES, seed_base=SEED_BASE):
    """overlap of (a) the seeds the new splits can use and (b) the seeds stored in the new splits with the seeds stored in the existing splits. n: an int or {size: episodes}"""
    old = stored_seeds(existing) if os.path.isdir(existing) else {}
    old_all = {s for v in old.values() for s in v}
    cand = candidate_seeds(sizes, n, seed_base)
    new = stored_seeds(out) if os.path.isdir(out) else {}
    new_all = {s for v in new.values() for s in v}
    return {"existing_root": existing, "existing_splits": len(old), "existing_seeds": len(old_all), "candidate_seeds": len(cand), "candidate_overlap_with_existing": len(cand & old_all),
            "new_root": out, "new_splits": len(new), "new_seeds_stored": len(new_all), "stored_overlap_with_existing": len(new_all & old_all), "seed_base": seed_base,
            "offsets": {s: seed_offset(s, seed_base) for s in sizes}, "episodes_per_size": n if isinstance(n, dict) else {s: n for s in sizes}}


def paths(out, size, k, i):
    d = os.path.join(out, split_name(size, k))
    return d, os.path.join(d, f"episode_{i:05d}.mp4"), os.path.join(d, ".meta", f"episode_{i:05d}.json")


def is_done(out, size, ks, i):
    """every k in ks has the files of episode i (ks: the scales that have this episode)"""
    return bool(ks) and all(os.path.exists(p[1]) and os.path.exists(p[2]) for p in (paths(out, size, k, i) for k in ks))


def make_episode(env, size, seed, k):
    """one attempt: returns (frames (65, H, W, 3) uint8, parts of actions_ood.sample_parts, ok, info). x0 and the noise come from the generator of the seed, in the order of gen_dataset.make_episode"""
    rng = np.random.default_rng(seed)
    x0 = float(rng.uniform(*SIZES[size]["x0"]))
    parts = sample_parts(rng, k, *ball_start(size), x0=x0)
    env.reset(seed=seed, size=size, x0=x0)
    frames, ok = env.rollout(parts["actions"])
    info = dict(env.info)
    info["fail"] = "" if ok else env.fail
    return frames, parts, ok, info


def record(size, k, i, seed, attempt, frames, parts, info):
    return dict(video_path=f"episode_{i:05d}.mp4", actions=parts["actions"].tolist(), length=int(len(frames)), seed=int(seed), cloth_dimx=int(info["cloth_dimx"]),
                cloth_dimy=int(info["cloth_dimy"]), x0=round(info["x0"], 5), n_attempts=attempt + 1, commanded_actions=parts["commanded"].tolist(), size=size,
                noise_scale=float(k), n_clipped_steps=int(clipped_steps(parts).sum()))


def tasks_of(counts, sizes, first):
    """(episode index, size) in the order episode index first, so that every size grows at the same pace; an episode exists when at least one k has it"""
    return [(i, size) for i in range(first, max(n_max_of(counts, s) for s in sizes)) for size in sizes if i < n_max_of(counts, size)]


def clean_claims(out, sizes, ks, counts=None):
    """remove the claim files of the episodes whose files are not all there (no worker may be running); returns the number removed"""
    counts = counts or {(size, k): N_EPISODES for size in sizes for k in ks}
    n, claim_dir = 0, os.path.join(out, ".claim")
    if not os.path.isdir(claim_dir):
        return 0
    for f in sorted(os.listdir(claim_dir)):
        size, _, rest = f.partition("_episode_")
        if size not in sizes or not is_done(out, size, ks_of_episode(counts, size, int(rest)), int(rest)):
            os.remove(os.path.join(claim_dir, f))
            n += 1
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out")
    ap.add_argument("--sizes", default=",".join(DEFAULT_SIZES))
    ap.add_argument("--ks", default=",".join(k_name(k) for k in DEFAULT_KS), help="noise scales, e.g. 1,3 or 1,1.5,2,2.5,3,4")
    ap.add_argument("--n", type=int, default=N_EPISODES, help="episodes per split (the default of --counts)")
    ap.add_argument("--counts", default="", help="episodes of single splits, e.g. ind_n1:100,ind_n3:200,a125_n1:100,a125_n3:300 (the other splits have --n)")
    ap.add_argument("--first", type=int, default=0, help="first episode index")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--substeps", type=int, default=0)
    ap.add_argument("--no_video", action="store_true", help="benchmark: simulate and render but do not encode or write")
    ap.add_argument("--log", default="", help="jsonl file with one line per finished episode (default <out>/gen_log_<worker or name>.jsonl)")
    ap.add_argument("--claim", action="store_true", help="share the episodes with other workers through claim files")
    ap.add_argument("--name", default="", help="worker name for the log file (with --claim)")
    ap.add_argument("--seed_base", type=int, default=SEED_BASE)
    ap.add_argument("--existing", default=EXISTING, help="folder of the existing splits whose seeds must not be used")
    ap.add_argument("--check_seeds", action="store_true")
    ap.add_argument("--clean_claims", action="store_true")
    args = ap.parse_args(argv)
    sizes = args.sizes.split(",")
    ks = sorted({float(k) for k in args.ks.split(",") if k})
    assert all(s in SIZE_ORDER for s in sizes), f"sizes from {SIZE_ORDER}"
    assert 1.0 in ks, "k = 1 (the split of the training distribution) must be one of the scales"
    counts = parse_counts(args.counts, sizes, ks, args.n)
    n_size = {s: n_max_of(counts, s) for s in sizes}
    if args.check_seeds:
        res = check_seeds(args.out, args.existing, sizes, n_size, args.seed_base)
        res["counts"] = {split_name(s, k): n for (s, k), n in counts.items()}
        print(json.dumps(res, indent=1))
        return 1 if res["candidate_overlap_with_existing"] or res["stored_overlap_with_existing"] else 0
    if args.clean_claims:
        print(f"removed {clean_claims(args.out, sizes, ks, counts)} stale claim files")
        return 0
    res = check_seeds(args.out, args.existing, sizes, n_size, args.seed_base)
    if res["candidate_overlap_with_existing"]:
        raise SystemExit(f"seed overlap with {args.existing}: {res['candidate_overlap_with_existing']} of {res['candidate_seeds']} candidate seeds; change --seed_base")
    kw = {"substeps": args.substeps} if args.substeps else {}
    env = ClothMoveEnv(**kw)
    os.makedirs(args.out, exist_ok=True)
    log_path = args.log or os.path.join(args.out, f"gen_log_{args.name or args.worker}.jsonl")
    logf = open(log_path, "a")
    t_start = time.time()
    n_done = n_fail = 0
    if args.claim:
        todo = tasks_of(counts, sizes, args.first)
    else:
        todo = [(i, size) for i in range(args.first + args.worker, max(n_size.values()), args.workers) for size in sizes if i < n_size[size]]
    label = args.name or args.worker
    for i, size in todo:
        ks_i = ks_of_episode(counts, size, i)
        if not args.no_video and is_done(args.out, size, ks_i, i):
            continue
        if args.claim:
            os.makedirs(os.path.join(args.out, ".claim"), exist_ok=True)
            try:
                os.close(os.open(os.path.join(args.out, ".claim", f"{size}_episode_{i:05d}"), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            except FileExistsError:
                continue
        for attempt in range(MAX_ATTEMPTS):
            seed = episode_seed(size, i, attempt, args.seed_base)
            made, failed, t0 = {}, None, time.time()
            for k in sorted(ks_i, reverse=True):  # the largest k is the one that fails first
                frames, parts, ok, info = make_episode(env, size, seed, k)
                if not ok:
                    failed = (k, info, len(frames))
                    break
                made[k] = (frames, parts, info)
            t_sim = time.time() - t0
            if failed is None:
                break
            n_fail += 1
            logf.write(json.dumps(dict(size=size, i=i, seed=seed, attempt=attempt, k=failed[0], failed=True, reason=failed[1]["fail"], x0=round(failed[1]["x0"], 3), t=round(t_sim, 2),
                                       frames=failed[2])) + "\n")
            logf.flush()
        else:
            raise RuntimeError(f"{size} episode {i}: {MAX_ATTEMPTS} attempts, none stable for all of k = {ks_i}")
        t1 = time.time()
        if not args.no_video:
            for k, (frames, parts, info) in made.items():
                d, mp4, meta = paths(args.out, size, k, i)
                os.makedirs(os.path.join(d, ".meta"), exist_ok=True)
                write_video(mp4, frames)
                with open(meta + ".tmp", "w") as f:
                    json.dump(record(size, k, i, seed, attempt, frames, parts, info), f)
                os.replace(meta + ".tmp", meta)
        n_done += 1
        logf.write(json.dumps(dict(size=size, i=i, seed=seed, attempt=attempt, ks=ks_i, failed=False, t_sim=round(t_sim, 2), t_enc=round(time.time() - t1, 2), t_end=round(time.time(), 2),
                                   n_clipped_steps={k_name(k): int(clipped_steps(v[1]).sum()) for k, v in made.items()})) + "\n")
        logf.flush()
        if n_done % 10 == 0:
            print(f"[worker {label}] {n_done} episodes (all k), {n_fail} unstable attempts, {(time.time() - t_start) / n_done:.2f} s/episode", flush=True)
    print(f"[worker {label}] done: {n_done} episodes, {n_fail} unstable attempts, {time.time() - t_start:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
