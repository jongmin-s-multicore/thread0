"""Generate the data of the size conservation law test: the pilot episodes of Stage 0 and the test episodes of S1 for the ladder sizes, and the n3 splits of the sizes inside the training range
(design results/lab/design/20261119_size_conservation_law/design.md 5, 6, 9.1; request CC1). One worker process. cloth_env.py, actions.py, actions_ood.py, gen_dataset.py are not changed.

Splits <size>_<kind>_n<k>, kind pilot (Stage 0, 20 episodes) or test (S1, 100 episodes), k the noise scale of the actions (n1: the noise of the training data, n3: three times as large;
actions_ood.sample_parts, k multiplies the stationary std of the AR(1) noise; drift, workspace limits and sphere rule are those of actions.py). Layout of gen_dataset.py in the data root
(default $DATASET_DIR/cloth_sim_ladder): <split>/episode_%05d.mp4 (512x512, 16 fps, 65 frames, h264) and <split>/.meta/episode_%05d.json; --merge writes <split>/metadata.pt.
Also <split>/.frame0/episode_%05d.png: the raw frame 0 of the simulator, lossless. The mp4 files are encoded like cloth_sim (x264, crf 23, default lookahead), and x264 looks ahead: two videos with the
same frame 0 and different later frames decode to a frame 0 that differs by compression noise (max 48 grey levels at isolated edge pixels, mean 0.2 on real cloth_sim frames). The pair check therefore
compares the raw PNG files (check_pair_small.py); the decoded mp4 frames of a pair differ at that noise level, which is the same between any two videos of the data.

The pair. Episode i of n1 and episode i of n3 of a size share the RESET: the reset seed `seed` gives x0 = the first uniform draw of default_rng(seed) in the x0 range of the size (the rule of
gen_dataset.make_episode), so the first state and frame 0 are the same. The ACTIONS differ: the action stream of an episode is default_rng([seed, 17, 10 * k]) (an independent stream per k) and
the noise scale is 1 for n1 and 3 for n3. An unstable attempt (cloth_env.healthy: NaN, an edge stretched over 60 times, inside the sphere, outside the scene) at any k sends the pair to the next
attempt, seed = offset + 10,000 * attempt + i, so that x0 stays the same for both (at most MAX_ATTEMPTS = 10 attempts). A pilot simulates every k in every attempt (--full_attempts, the default
for kind pilot) so that Stage 0 S0b can count the unstable attempts of n1 and n3 separately; a test simulates the next k only while the earlier ones are stable.
The sizes of the training range (a026, ind, a248) get the same pairs, `--units a026:test:100:1+3` (Designer, design 6, 2026-11-19 05:20:55Z): new episodes with the new seeds below, not the
episodes of the cloth_sim test splits; split names like the ladder ones (ind_test_n1, ind_test_n3). No existing seed is used.

Seeds. offset(size, kind) = SEED_BASE + 1,000,000 * (index of the size in cloth_env_ladder.LADDER_ORDER) + (0 for pilot, 500,000 for test); seed = offset + 10,000 * attempt + i.
SEED_BASE = 50,000,000: the new seeds are 50,000,000 - 60,999,999 (at most 60,590,099 are used). The seeds of cloth_sim are 10,000,000 - 18,599,999 (gen_dataset.py: 10,000,000 + 1,000,000 * k
+ 500,000 for test + 10,000 * attempt + i, nine sizes) and those of the action-OOD data (gen_dataset_ood.py) start at 30,000,000. --check_seeds compares every seed a run can use with the seeds
stored in $DATASET_DIR/cloth_sim and cloth_sim_action_ood (an overlap stops a run).

Per episode the json has the keys of gen_dataset.py (video_path, actions = the executed steps, length, seed = the reset seed of the attempt that was kept, cloth_dimx, cloth_dimy, x0, n_attempts)
and: commanded_actions, size, kind, noise_scale, action_seed [seed, 17, 10 * k], n_clipped_steps, scale s, area, width, height, attempts (one entry per attempt: seed, ok {k: true | false | null (not
simulated)}, fail {k: reason}), px3_raw (cloth pixels of the raw frame 3, 512x512), held_dist_min / held_dist_max (two balls: distance of the gripper ball centre from the cloth corner it holds,
over all 65 frames), held_by_structure (true when max - min of that distance is below 1e-4 for both balls: the corner is a particle of infinite mass that cloth_env.step moves with the ball,
so the distance is the constant offset of the two).

usage:  python gen_ladder.py <out dir> --scales fitted.json --units a010:pilot:20:1+3,a020:pilot:20:1+3 [--claim --name w1] [--worker 0 --workers 3] [--seed_base 50000000]
        (unit = <size>:<kind>:<episodes>:<k>+<k>; sizes of the ladder need --scales, the others are the nine of cloth_env)
        python gen_ladder.py <out dir> --units ... --check_seeds     seed overlap, prints a json, rc 1 on an overlap
        python gen_ladder.py <out dir> --units ... --merge            <split>/metadata.pt from the .meta files (the longest run 0..m-1 of episodes; gaps are written to <split>/.status.json)
        python gen_ladder.py <out dir> --clean_claims                 remove the claim files of unfinished episodes (no worker may run)
Needs pyflex and a GPU for rendering (CUDA_VISIBLE_DEVICES and EGL_GPU choose it). A finished episode (all its splits' mp4 and json) is skipped, so a run can be restarted.
"""
import argparse
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

os.environ.pop("DISPLAY", None)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cloth_env_ladder as L  # noqa: E402
from actions_ood import clipped_steps, sample_parts  # noqa: E402
from cloth_env import SIZES, ball_start  # noqa: E402
from gen_dataset import MAX_ATTEMPTS, write_video  # noqa: E402
from measure import cloth_pixels  # noqa: E402

SEED_BASE = 50_000_000
EXISTING_ROOTS = (os.path.join(os.environ.get("DATASET_DIR", "data"), "cloth_sim"), os.path.join(os.environ.get("DATASET_DIR", "data"), "cloth_sim_action_ood"))
DEFAULT_OUT = os.path.join(os.environ.get("DATASET_DIR", "data"), "cloth_sim_ladder")
HELD_LIMIT = 0.02  # design 9.1 S0e


# ------------------------------------------------------------------ names, seeds, units
def unit_offset(size, kind, seed_base=SEED_BASE):
    return seed_base + 1_000_000 * L.LADDER_ORDER.index(size) + (0 if kind == "pilot" else 500_000)


def reset_seed(size, kind, i, attempt, seed_base=SEED_BASE):
    return unit_offset(size, kind, seed_base) + 10_000 * attempt + i


def action_seed(seed, k):
    """the seed sequence of the action stream of an episode (an independent stream for every noise scale k)"""
    return [int(seed), 17, int(round(10 * k))]


def parse_units(spec):
    """"a010:pilot:20:1+3,a026:test:100:3" -> [(size, kind, n, (k, ...))]"""
    units = []
    for item in [x for x in spec.split(",") if x.strip()]:
        size, kind, n, ks = item.strip().split(":")
        assert size in L.LADDER_ORDER, f"{item}: size from {L.LADDER_ORDER}"
        assert kind in ("pilot", "test"), f"{item}: kind pilot or test"
        ks = tuple(sorted(float(k) for k in ks.split("+")))
        assert all(k in (1.0, 3.0) for k in ks), f"{item}: noise scales 1 and 3"
        units.append((size, kind, int(n), ks))
    return units


def split_dirs(units):
    return [L.split_name(size, kind, k) for size, kind, _, ks in units for k in ks]


def candidate_seeds(units, seed_base=SEED_BASE):
    return {reset_seed(size, kind, i, a, seed_base) for size, kind, n, _ in units for a in range(MAX_ATTEMPTS) for i in range(n)}


def stored_seeds(root):
    """{split: [seed, ...]} of the splits below root: from metadata.pt (needs torch), or the .meta json files of a split without it"""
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


def check_seeds(out, units, seed_base=SEED_BASE, existing=EXISTING_ROOTS):
    cand = candidate_seeds(units, seed_base)
    old = {}
    for root in existing:
        if os.path.isdir(root):
            old[root] = {s for v in stored_seeds(root).values() for s in v}
    new = {s for v in (stored_seeds(out) if os.path.isdir(out) else {}).values() for s in v}
    return {"seed_base": seed_base, "candidate_seeds": len(cand), "candidate_range": [min(cand), max(cand)] if cand else None, "range_of_the_new_seeds": [seed_base, seed_base + 10_999_999],
            "existing": {root: {"seeds": len(s), "range": [min(s), max(s)] if s else None, "overlap_with_candidates": len(cand & s), "overlap_with_stored_new_seeds": len(new & s)} for root, s in old.items()},
            "new_seeds_stored": len(new), "new_seeds_stored_outside_the_new_range": len([s for s in new if not seed_base <= s <= seed_base + 10_999_999]),
            "offsets": {f"{size}_{kind}": unit_offset(size, kind, seed_base) for size, kind, _, _ in units}}


def overlap_of(res):
    return sum(v["overlap_with_candidates"] + v["overlap_with_stored_new_seeds"] for v in res["existing"].values())


# ------------------------------------------------------------------ one episode
def run_episode(env, size, seed, k):
    """one attempt at the noise scale k from the reset of `seed`: frames (65, 512, 512, 3) uint8, parts (actions_ood.sample_parts), ok, info, held distances (min, max per ball), raw frame-3 pixels.
    The loop is ClothMoveEnv.rollout with a reading of the distance between the gripper balls and the corners they hold after every step."""
    x0 = float(np.random.default_rng(seed).uniform(*SIZES[size]["x0"]))
    parts = sample_parts(np.random.default_rng(action_seed(seed, k)), k, *ball_start(size), x0=x0)
    env.reset(seed=seed, size=size, x0=x0)

    def held():
        p = env.particles()
        return np.array([np.linalg.norm(p[env.pick[b]] - env.ball_pos[b]) for b in range(2)])

    frames = [env.render()]
    ok = env.healthy()
    d = [held()] if ok else []
    for t in range(len(parts["actions"])):
        frames.append(env.step(parts["actions"][t]))
        ok = ok and env.healthy()
        if not ok:
            break
        d.append(held())
    info = dict(env.info)
    info["fail"] = "" if ok else env.fail
    d = np.stack(d) if d else np.full((1, 2), np.nan)
    px3 = cloth_pixels(frames[3]) if len(frames) > 3 else None
    return {"frames": np.stack(frames), "parts": parts, "ok": ok, "info": info, "held_min": d.min(0), "held_max": d.max(0), "px3_raw": px3}


def make_pair(env, size, kind, i, ks, seed_base=SEED_BASE, full=False):
    """the episode i of every k in ks from one reset (same x0, same attempt): -> (attempt, seed, {k: result of run_episode}, attempts) or (None, None, None, attempts) when MAX_ATTEMPTS fail.
    attempts: [{"seed", "ok": {k: bool | None}, "fail": {k: str}}] one per attempt. full: simulate every k in every attempt (the pilot); else the next k only while the earlier ones are stable."""
    attempts = []
    for attempt in range(MAX_ATTEMPTS):
        seed = reset_seed(size, kind, i, attempt, seed_base)
        res, entry = {}, {"seed": seed, "ok": {}, "fail": {}}
        for k in sorted(ks, reverse=True):  # the larger noise fails first
            if not full and any(not r["ok"] for r in res.values()):
                entry["ok"][format(k, "g")] = None
                continue
            r = run_episode(env, size, seed, k)
            res[k] = r
            entry["ok"][format(k, "g")] = bool(r["ok"])
            if not r["ok"]:
                entry["fail"][format(k, "g")] = r["info"]["fail"]
        attempts.append(entry)
        if all(r["ok"] for r in res.values()) and len(res) == len(ks):
            return attempt, seed, res, attempts
    return None, None, None, attempts


def record(size, kind, k, i, seed, attempt, r, attempts):
    info, parts = r["info"], r["parts"]
    return dict(video_path=f"episode_{i:05d}.mp4", actions=parts["actions"].tolist(), length=int(len(r["frames"])), seed=int(seed), cloth_dimx=int(info["cloth_dimx"]), cloth_dimy=int(info["cloth_dimy"]),
                x0=round(info["x0"], 5), n_attempts=attempt + 1, commanded_actions=parts["commanded"].tolist(), size=size, kind=kind, noise_scale=float(k), action_seed=action_seed(seed, k),
                n_clipped_steps=int(clipped_steps(parts).sum()), scale_s=float(SIZES[size]["width"] / 0.609), area=float(L.LADDER_AREA.get(size, 0) or 0), width=float(info["width"]), height=float(info["height"]),
                attempts=attempts, px3_raw=r["px3_raw"], held_dist_min=[float(x) for x in r["held_min"]], held_dist_max=[float(x) for x in r["held_max"]],
                held_by_structure=bool(np.all(r["held_max"] - r["held_min"] < 1e-4)))


# ------------------------------------------------------------------ files, merge
def paths(out, size, kind, k, i):
    d = os.path.join(out, L.split_name(size, kind, k))
    return d, os.path.join(d, f"episode_{i:05d}.mp4"), os.path.join(d, ".meta", f"episode_{i:05d}.json")


def frame0_path(out, size, kind, k, i):
    return os.path.join(out, L.split_name(size, kind, k), ".frame0", f"episode_{i:05d}.png")


def is_done(out, size, kind, ks, i):
    return all(os.path.exists(p[1]) and os.path.exists(p[2]) for p in (paths(out, size, kind, k, i) for k in ks))


def merge(split_dir):
    """<split>/metadata.pt from the .meta files: the longest run of episodes 0..m-1 (a list of dicts as merge_meta.py writes it); the gaps go to <split>/.status.json -> (m, missing indices)"""
    import torch
    files = sorted(glob.glob(os.path.join(split_dir, ".meta", "episode_*.json")))
    by_i = {int(os.path.basename(f)[len("episode_"):-len(".json")]): f for f in files}
    m = 0
    while m in by_i:
        m += 1
    recs = []
    for i in range(m):
        r = json.load(open(by_i[i]))
        r["actions"] = torch.tensor(r["actions"], dtype=torch.float32)
        assert r["actions"].shape == (64, 8) and r["length"] == 65, by_i[i]
        assert os.path.getsize(os.path.join(split_dir, r["video_path"])) > 0, r["video_path"]
        recs.append(r)
    torch.save(recs, os.path.join(split_dir, "metadata.pt"))
    missing = sorted(set(by_i) - set(range(m)))
    status_path = os.path.join(split_dir, ".status.json")
    status = json.load(open(status_path)) if os.path.exists(status_path) else {}
    status.update({"merged_episodes": m, "episodes_after_the_first_gap": missing, "merged_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    json.dump(status, open(status_path, "w"), indent=1)
    return m, missing


def note_exhausted(out, size, kind, ks, i, attempts):
    """an episode that no attempt of MAX_ATTEMPTS made stable: <split>/.status.json lists it (read by stage0_check.py as S0b)"""
    for k in ks:
        d = os.path.join(out, L.split_name(size, kind, k))
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, ".status.json")
        st = json.load(open(p)) if os.path.exists(p) else {}
        st.setdefault("exhausted", {})[str(i)] = attempts
        tmp = p + f".tmp{os.getpid()}"
        json.dump(st, open(tmp, "w"))
        os.replace(tmp, p)


def clean_claims(out, units):
    n, cd = 0, os.path.join(out, ".claim")
    if not os.path.isdir(cd):
        return 0
    todo = {f"{size}_{kind}_episode_{i:05d}": (size, kind, ks, i) for size, kind, c, ks in units for i in range(c)}
    for f in sorted(os.listdir(cd)):
        t = todo.get(f)
        if t is None or not is_done(out, t[0], t[1], t[2], t[3]):
            os.remove(os.path.join(cd, f))
            n += 1
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", nargs="?", default=DEFAULT_OUT)
    ap.add_argument("--units", default="", help="size:kind:episodes:k+k, comma separated")
    ap.add_argument("--scales", default="", help="json of fit_ladder_s.py (the s of the ladder sizes)")
    ap.add_argument("--seed_base", type=int, default=SEED_BASE)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--claim", action="store_true", help="share the episodes with other workers through claim files")
    ap.add_argument("--name", default="", help="worker name for the log file")
    ap.add_argument("--log", default="")
    ap.add_argument("--full_attempts", action="store_true", help="simulate every k in every attempt (default: kind pilot only)")
    ap.add_argument("--check_seeds", action="store_true")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--clean_claims", action="store_true")
    args = ap.parse_args(argv)
    units = parse_units(args.units)
    if args.check_seeds:
        res = check_seeds(args.out, units, args.seed_base)
        print(json.dumps(res, indent=1))
        return 1 if overlap_of(res) or res["new_seeds_stored_outside_the_new_range"] else 0
    if args.clean_claims:
        print(f"removed {clean_claims(args.out, units)} stale claim files")
        return 0
    if args.merge:
        for d in split_dirs(units):
            m, missing = merge(os.path.join(args.out, d))
            print(f"{d}: {m} episodes -> metadata.pt" + (f", episodes after a gap: {missing}" if missing else ""))
        return 0
    res = check_seeds(args.out, units, args.seed_base)
    if overlap_of(res):
        raise SystemExit(f"seed overlap with the existing data: {json.dumps(res['existing'])}; change --seed_base")
    need = [u[0] for u in units if u[0] in L.LADDER_AREA]
    if need:
        assert args.scales, f"--scales (the json of fit_ladder_s.py) is needed for {need}"
        scales = L.load_scales(args.scales)
        missing = [n for n in need if n not in scales]
        assert not missing, f"{args.scales} has no s for {missing}"
        L.register({n: scales[n] for n in need})
    from cloth_env import ClothMoveEnv
    env = ClothMoveEnv()
    os.makedirs(args.out, exist_ok=True)
    label = args.name or args.worker
    logf = open(args.log or os.path.join(args.out, f"gen_log_{label}.jsonl"), "a")
    n_done = n_fail = 0
    t_start = time.time()
    todo = [(size, kind, ks, i, kind == "pilot" or args.full_attempts) for size, kind, n, ks in units for i in range(args.first, n)]
    if not args.claim:
        todo = [t for j, t in enumerate(todo) if j % args.workers == args.worker]
    for size, kind, ks, i, full in todo:
        if is_done(args.out, size, kind, ks, i):
            continue
        if args.claim:
            os.makedirs(os.path.join(args.out, ".claim"), exist_ok=True)
            try:
                os.close(os.open(os.path.join(args.out, ".claim", f"{size}_{kind}_episode_{i:05d}"), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            except FileExistsError:
                continue
        t0 = time.time()
        attempt, seed, res, attempts = make_pair(env, size, kind, i, ks, args.seed_base, full)
        t_sim = time.time() - t0
        n_fail += sum(1 for a in attempts if not all(v in (True, None) for v in a["ok"].values()))
        for a in attempts:
            if not all(v in (True, None) for v in a["ok"].values()):
                logf.write(json.dumps(dict(size=size, kind=kind, i=i, seed=a["seed"], ok=a["ok"], fail=a["fail"])) + "\n")
        if res is None:
            note_exhausted(args.out, size, kind, ks, i, attempts)
            logf.write(json.dumps(dict(size=size, kind=kind, i=i, exhausted=True, t_sim=round(t_sim, 2))) + "\n")
            logf.flush()
            print(f"[worker {label}] {size}_{kind} episode {i}: {MAX_ATTEMPTS} unstable attempts (noted in .status.json)", flush=True)
            continue
        t1 = time.time()
        for k, r in res.items():
            d, mp4, meta = paths(args.out, size, kind, k, i)
            os.makedirs(os.path.join(d, ".meta"), exist_ok=True)
            os.makedirs(os.path.join(d, ".frame0"), exist_ok=True)
            write_video(mp4, r["frames"])
            png = frame0_path(args.out, size, kind, k, i)
            assert cv2.imwrite(png + ".tmp.png", cv2.cvtColor(r["frames"][0], cv2.COLOR_RGB2BGR)), png
            os.replace(png + ".tmp.png", png)
            with open(meta + ".tmp", "w") as f:
                json.dump(record(size, kind, k, i, seed, attempt, r, attempts), f)
            os.replace(meta + ".tmp", meta)
        n_done += 1
        logf.write(json.dumps(dict(size=size, kind=kind, i=i, seed=seed, attempt=attempt, ks=list(ks), t_sim=round(t_sim, 2), t_enc=round(time.time() - t1, 2), t_end=round(time.time(), 2))) + "\n")
        logf.flush()
        if n_done % 10 == 0:
            print(f"[worker {label}] {n_done} episodes (all k), {n_fail} unstable attempts, {(time.time() - t_start) / n_done:.2f} s/episode", flush=True)
    print(f"[worker {label}] done: {n_done} episodes, {n_fail} unstable attempts, {time.time() - t_start:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
