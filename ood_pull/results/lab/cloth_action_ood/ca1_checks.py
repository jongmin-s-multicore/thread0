"""CA1 small checks of the action-OOD sampler and generator (design results/lab/design/20261112_cloth_action_ood/design.md 11, CA1; Engineer's criteria in
results/lab/shared/engineer/20261112_cloth_action_ood.md, "CA1"). CPU only. The simulator (pyflex, GPU) is not used: a fake environment stands in for it in the generator tests.

Code under test (--code_dir, default thread0/repro/cloth_sim): actions.py (unchanged, the reference), actions_ood.py (sampler), gen_dataset_ood.py (generator),
gen_dataset.py, merge_meta.py, verify_dataset.py (all unchanged and used as they are). pyflex is replaced by an empty module so that cloth_env.py can be imported.

A  sampler (actions_ood.py)
  A1  k = 1: for three seeds (the first planned seeds of ind and a125 and an existing seed) the executed actions (64, 8 float32), the ball positions (start + 15 * cumulative action, both balls)
      and the generator state after the draws are bit-equal to actions.sample_actions.  A1b: the stored actions of the existing episodes ind_test 0-2 and a125_test 0 are reproduced bit for bit
      (seed -> x0 -> sample_actions_ood(k = 1)): the same draws in the same order as the generator that made the data.
  A2  same draws: for k in 1.5, 2, 2.5, 3, 4 and --n_noise episodes, |noise_k - k * noise_1| <= 1e-12 * max |noise_k| (float64), the noise before the drift and the limits.
  A3  k = 2: the std of the commanded noise (and of the commanded step, drift included) is twice that of k = 1 (ratio within 1e-9), per ball and axis, over episodes and steps >= 3.
  A4  the drift is the same: commanded - noise = MU from step 3 on, 0 before; the first three executed steps are 0.
  A5  the limits, the drift and the sphere rule are those of actions.py: the executed actions equal those of the UNCHANGED actions.sample_actions run with SIGMA replaced by k * SIGMA,
      bit for bit, for k = 1.5-4, both sizes, --n_ref episodes each.  A5b: every ball stays at least KEEP_OUT from the sphere centre; the pick flags are 1.
  (info) the fraction of moving steps changed by the limits per k (tolerance 1e-12); the excess of the ball paths over the workspace limits (the sphere rule slides a ball after the limits,
      so it can leave them by up to a few hundredths of a world unit; actions.py does the same at k = 1).
B  generator (gen_dataset_ood.py) with a fake environment
  B1  two sizes x three k x 6 episodes: split folders, 6 episodes each, merge_meta.py and the loader keys (metadata.pt loads with weights_only=True), the extra keys commanded_actions, size,
      noise_scale, n_clipped_steps; k = 1 actions equal actions.sample_actions of the seed bit for bit.
  B2  same seeds: for every episode of a size seed, x0 and n_attempts are equal for all k.  B3  commanded_actions(k) - MU = k * (commanded_actions(1) - MU) from step 3 on (float32 tolerance).
  B4  an unstable episode at k = 3 (attempt 0): all k of that episode use the seed of attempt 1, n_attempts 2 for every k, exactly one failure line in the log, the other episodes keep attempt 0.
  B5  no overlap of the seeds with cloth_sim: the candidate seeds (all attempts) and the stored seeds of the new splits; --seed_base 10000000 stops the run.
  B6  restart and claims: a second run writes nothing; claim files of finished episodes stay, those of unfinished episodes are removed by --clean_claims and the episode is then made.
  B7  the new splits go through verify_dataset.py (rc 0) with real mp4 files of the fake environment (needs ffmpeg and cv2; --no_video skips B7).
C  generator with splits of different sizes (--counts ind_n1:3,ind_n3:5,a125_n1:3,a125_n3:5, k = 1 and 3), unstable n3 episodes: one that n1 also has (all k move to attempt 1) and one that only n3 has
  C1  the split sizes are 3 and 5, n1 has no episode 3 and 4.  C2  episodes 0-2: seed, x0, n_attempts equal in n1 and n3, also for the unstable one (n_attempts 2 in both).
  C3  episodes 3 and 4 of n3: the seed of attempt 0 (unstable at k = 3 for the episode 4 of ind: attempt 1, n_attempts 2 in n3 only), seeds unique in a split, two failure lines in the log.
  C4  seed check with the largest number of episodes per size (candidates 100, overlap 0), --check_seeds with --counts rc 0.  C5  restart makes nothing new; a missing n3-only file and its stale claim: the claim is
  removed and the episode is made again.
usage (training env, cwd anywhere): python results/lab/cloth_action_ood/ca1_checks.py [--code_dir <dir>] [--out ca1_checks.json] [--scratch <dir>] [--n_noise 200] [--no_video]
Exit code 0 when every check passes, 1 when one fails, 2 for a crash.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import types

import numpy as np

ROOT = os.environ["DINO_WORK"]
DEFAULT_CODE = f"{ROOT}/thread0/repro/cloth_sim"
CHECKS = []


def check(name, ok, detail=None):
    CHECKS.append({"name": name, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"   {detail}" if detail is not None else ""), flush=True)
    return bool(ok)


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def positions(actions, start):
    """(65, 2, 3) ball centres: start + 15 * cumulative executed action; actions (64, 8)"""
    step = np.stack([actions[:, 0:3], actions[:, 4:7]], 1).astype(np.float64)
    return start[None] + np.concatenate([np.zeros((1, 2, 3)), 15.0 * np.cumsum(step, 0)])


def start_of(size, x0, ball_start):
    y, zr, zb = ball_start(size)
    return np.array([[x0, y, zr], [x0, y, zb]])


def sampler_checks(args):
    import actions as A
    import actions_ood as O
    from cloth_env import SIZES, ball_start
    existing = args.existing
    seeds = [(("ind", 34_000_000), 0), (("a125", 35_000_000), 7), (("ind", 14_500_000), 0)]
    n_arrays = n_equal = 0
    for (size, base), i in seeds:
        seed = base + i
        r0, r1 = np.random.default_rng(seed), np.random.default_rng(seed)
        x0 = float(r0.uniform(*SIZES[size]["x0"]))
        assert x0 == float(r1.uniform(*SIZES[size]["x0"]))
        a0 = A.sample_actions(r0, *ball_start(size), x0=x0)
        a1 = O.sample_actions_ood(r1, 1.0, *ball_start(size), x0=x0)
        s = start_of(size, x0, ball_start)
        for u, v in ((a0, a1), (positions(a0, s)[:, 0], positions(a1, s)[:, 0]), (positions(a0, s)[:, 1], positions(a1, s)[:, 1])):
            n_arrays += 1
            n_equal += int(u.dtype == v.dtype and u.tobytes() == v.tobytes())
        n_arrays += 1
        n_equal += int(r0.bit_generator.state == r1.bit_generator.state)
    check("A1 k=1 equals sample_actions (3 seeds: actions, two ball paths, generator state)", n_equal == n_arrays, f"{n_equal} of {n_arrays} arrays equal, max |diff| 0 when equal")
    if os.path.isdir(existing):
        import torch
        eq, tot = 0, 0
        for split, size, eps in (("ind_test", "ind", [0, 1, 2]), ("a125_test", "a125", [0])):
            meta = torch.load(os.path.join(existing, split, "metadata.pt"), map_location="cpu", weights_only=True)
            for i in eps:
                rng = np.random.default_rng(int(meta[i]["seed"]))
                x0 = float(rng.uniform(*SIZES[size]["x0"]))
                a = O.sample_actions_ood(rng, 1.0, *ball_start(size), x0=x0)
                tot += 1
                eq += int(a.tobytes() == meta[i]["actions"].numpy().tobytes())
        check("A1b k=1 reproduces the stored actions of the existing episodes (ind_test 0-2, a125_test 0)", eq == tot, f"{eq} of {tot} episodes bit-equal")
    else:
        check("A1b existing data present", False, f"{existing} not found")
    # A2-A5
    ks = (1.5, 2.0, 2.5, 3.0, 4.0)
    size = "ind"
    parts = {k: [] for k in (1.0,) + ks}
    for e in range(args.n_noise):
        seed = 34_000_000 + e
        for k in parts:
            rng = np.random.default_rng(seed)
            x0 = float(rng.uniform(*SIZES[size]["x0"]))
            parts[k].append(O.sample_parts(rng, k, *ball_start(size), x0=x0))
    n1 = np.stack([p["noise"] for p in parts[1.0]])
    worst = 0.0
    for k in ks:
        nk = np.stack([p["noise"] for p in parts[k]])
        worst = max(worst, float(np.abs(nk - k * n1).max() / np.abs(nk).max()))
    check("A2 same draws: |noise_k - k * noise_1| <= 1e-12 * max |noise_k| for k = 1.5, 2, 2.5, 3, 4", worst <= 1e-12, f"largest relative deviation {worst:.3g} over {args.n_noise} episodes")
    c1 = np.stack([p["commanded_f64"] for p in parts[1.0]])
    c2 = np.stack([p["commanded_f64"] for p in parts[2.0]])
    n2 = np.stack([p["noise"] for p in parts[2.0]])
    sd = lambda x: x[:, A.N_ZERO:].std(axis=(0, 1))  # (2, 3) per ball and axis
    ratio_noise, ratio_cmd = sd(n2) / sd(n1), sd(c2) / sd(c1)
    check("A3 k=2: std of the commanded noise and of the commanded step are twice those of k=1", np.abs(ratio_noise - 2).max() < 1e-9 and np.abs(ratio_cmd - 2).max() < 1e-9,
          {"ratio_noise": np.round(ratio_noise, 12).tolist(), "ratio_commanded_step": np.round(ratio_cmd, 12).tolist(), "std_noise_k1": np.round(sd(n1), 6).tolist()})
    drift_ok = all(np.abs(np.stack([p["commanded_f64"] - p["noise"] for p in parts[k]])[:, A.N_ZERO:] - A.MU[None, None]).max() <= 1e-15
                   and np.abs(np.stack([p["commanded_f64"] for p in parts[k]])[:, :A.N_ZERO]).max() == 0 and np.abs(np.stack([p["executed_f64"] for p in parts[k]])[:, :A.N_ZERO]).max() == 0
                   for k in parts)
    check("A4 the drift is the same for every k (commanded - noise = MU from step 3, zero before) and the first three steps are 0", drift_ok)
    worst_out, worst_keep, picks, frac = 0.0, 1e9, True, {}
    for k, lst in parts.items():
        clipped = []
        for e, p in enumerate(lst):
            rng = np.random.default_rng(34_000_000 + e)
            x0 = float(rng.uniform(*SIZES[size]["x0"]))
            s = start_of(size, x0, ball_start)
            lo, hi = A.limits(*ball_start(size))
            disp = positions(p["actions"], s) - s[None]
            worst_out = max(worst_out, float(np.maximum(disp - hi[None], lo[None] - disp).max()))
            worst_keep = min(worst_keep, float(np.linalg.norm(positions(p["actions"], s) - A.SPHERE_CENTER, axis=-1).min()))
            picks &= bool((p["actions"][:, [3, 7]] == 1).all())
            clipped.append(O.clipped_steps(p)[A.N_ZERO:].mean())
        frac[O.k_name(k)] = round(float(np.mean(clipped)), 4)
    # A5: the unchanged actions.sample_actions with SIGMA replaced by k * SIGMA is the definition of the design (limits, drift and the sphere rule as they are): same executed actions bit for bit
    sig0, n_eq, n_tot = A.SIGMA, 0, 0
    try:
        for sz in ("ind", "a125"):
            for k in ks:
                for e in range(args.n_ref):
                    seed = 34_500_000 + e
                    r1 = np.random.default_rng(seed)
                    x0 = float(r1.uniform(*SIZES[sz]["x0"]))
                    a_new = O.sample_actions_ood(r1, k, *ball_start(sz), x0=x0)
                    A.SIGMA = k * sig0  # a new array: actions_ood keeps the original one
                    r2 = np.random.default_rng(seed)
                    a_ref = A.sample_actions(r2, *ball_start(sz), x0=float(r2.uniform(*SIZES[sz]["x0"])))
                    A.SIGMA = sig0
                    n_tot += 1
                    n_eq += int(a_new.tobytes() == a_ref.tobytes())
    finally:
        A.SIGMA = sig0
    check("A5 k = 1.5-4: the executed actions equal those of the unchanged actions.sample_actions with SIGMA replaced by k * SIGMA (limits, drift, sphere rule as they are), bit for bit",
          n_eq == n_tot, f"{n_eq} of {n_tot} episodes ({args.n_ref} per size and k)")
    check("A5b the sphere rule (centre distance >= KEEP_OUT, tolerance 1e-4) and the pick flags hold for every k", worst_keep >= A.KEEP_OUT - 1e-4 and picks,
          {"smallest centre distance to the sphere": round(worst_keep, 5), "pick flags 1": picks})
    print(f"info  largest excess of a ball displacement over the workspace limits (by the sphere rule, which slides the ball after the limits; the original sampler does the same at k = 1): {worst_out:.4f} world units", flush=True)
    print(f"info  fraction of moving steps changed by the limits, per k: {frac}", flush=True)
    return {"clipped_step_fraction_per_k": frac, "largest_limit_excess_world_units": round(worst_out, 5)}


class FakeEnv:
    """stands in for cloth_env.ClothMoveEnv: no simulation; frames are blank (65, h, w, 3); an episode is unstable when fail(seed, k) says so"""

    def __init__(self, fail, last_k, h=8, orange_block=False):
        self.fail_rule, self.last_k, self.h, self.orange, self.info, self.fail = fail, last_k, h, orange_block, {}, ""

    def reset(self, seed=0, size="ind", x0=None):
        self.seed, self.size, self.x0 = seed, size, x0
        self.info = dict(seed=seed, size=size, x0=x0, cloth_dimx=98, cloth_dimy=94)

    def rollout(self, actions):
        frames = np.zeros((65, self.h, self.h, 3), np.uint8)
        if self.orange:
            frames[:, self.h // 4: self.h // 2, self.h // 4: self.h // 2] = (255, 140, 40)
        ok = not self.fail_rule(self.seed, self.last_k[0])
        self.fail = "" if ok else "fake unstable"
        return frames, ok

    def perf(self):
        return {}


def read_meta(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=True)


def generator_checks(args, scratch):
    import actions as A
    import actions_ood as O
    import gen_dataset_ood as G
    import merge_meta
    from cloth_env import SIZES, ball_start
    last_k = [None]
    spy = G.sample_parts

    def spying(rng, k, *a, **kw):
        last_k[0] = k
        return spy(rng, k, *a, **kw)
    G.sample_parts = spying
    n_ep, sizes, ks = 6, ["ind", "a125"], [1.0, 2.0, 3.0]
    fail_seed = G.episode_seed("ind", 2, 0)
    G.ClothMoveEnv = lambda **kw: FakeEnv(lambda seed, k: seed == fail_seed and k == 3.0, last_k)
    G.write_video = lambda path, frames, crf=23: open(path, "wb").write(b"fake mp4")
    out = os.path.join(scratch, "ood")
    shutil.rmtree(out, ignore_errors=True)
    common = [out, "--sizes", ",".join(sizes), "--ks", ",".join(O.k_name(k) for k in ks), "--n", str(n_ep), "--existing", args.existing]
    rc = G.main(common + ["--worker", "0", "--workers", "1", "--name", "t"])
    splits = [O.split_name(s, k) for s in sizes for k in ks]
    check("B1a generator run ends with rc 0 and makes the six split folders", rc == 0 and all(os.path.isdir(os.path.join(out, s)) for s in splits), splits)
    for sp in splits:
        merge_meta.merge(os.path.join(out, sp))
    meta = {sp: read_meta(os.path.join(out, sp, "metadata.pt")) for sp in splits}
    old_keys = {"video_path", "actions", "length", "seed", "cloth_dimx", "cloth_dimy", "x0", "n_attempts"}
    new_keys = {"commanded_actions", "size", "noise_scale", "n_clipped_steps"}
    check("B1b every split has 6 episodes; keys = the keys of gen_dataset.py + commanded_actions, size, noise_scale, n_clipped_steps; actions (64, 8) float32, length 65",
          all(len(m) == n_ep and all(old_keys | new_keys <= set(e) and tuple(e["actions"].shape) == (64, 8) and str(e["actions"].dtype) == "torch.float32" and e["length"] == 65 for e in m) for m in meta.values()))
    eq = tot = 0
    for size in sizes:
        for i, e in enumerate(meta[O.split_name(size, 1.0)]):
            rng = np.random.default_rng(int(e["seed"]))
            x0 = float(rng.uniform(*SIZES[size]["x0"]))
            ref = A.sample_actions(rng, *ball_start(size), x0=x0)
            tot += 1
            eq += int(ref.tobytes() == e["actions"].numpy().tobytes() and e["noise_scale"] == 1.0)
    check("B1c k=1 episodes of the generator equal actions.sample_actions of the stored seed, bit for bit", eq == tot, f"{eq} of {tot}")
    bad = []
    for size in sizes:
        for i in range(n_ep):
            es = [meta[O.split_name(size, k)][i] for k in ks]
            if len({e["seed"] for e in es}) != 1 or len({e["x0"] for e in es}) != 1 or len({e["n_attempts"] for e in es}) != 1:
                bad.append((size, i))
    check("B2 same seeds: seed, x0 and n_attempts equal for every k of every episode", not bad, f"episodes that differ: {bad}")
    worst = 0.0
    for size in sizes:
        for i in range(n_ep):
            c1 = np.asarray(meta[O.split_name(size, 1.0)][i]["commanded_actions"], np.float64)
            for k in ks:
                ck = np.asarray(meta[O.split_name(size, k)][i]["commanded_actions"], np.float64)
                mu = np.zeros((64, 8))
                mu[A.N_ZERO:, 0:3], mu[A.N_ZERO:, 4:7] = A.MU[0], A.MU[1]
                cols = [0, 1, 2, 4, 5, 6]  # the pick flags (3, 7) are 1 in every array
                scale = np.abs((ck - mu)[:, cols]).max() or 1.0
                worst = max(worst, float(np.abs((ck - mu)[:, cols] - k * (c1 - mu)[:, cols]).max() / scale))
    check("B3 commanded_actions(k) - MU = k * (commanded_actions(1) - MU) (float32 storage: relative tolerance 1e-6)", worst <= 1e-6, f"largest relative deviation {worst:.3g}")
    i_fail = 2
    na = {size: {O.k_name(k): [e["n_attempts"] for e in meta[O.split_name(size, k)]] for k in ks} for size in sizes}
    log = [json.loads(line) for line in open(os.path.join(out, "gen_log_t.jsonl"))]
    fails = [r for r in log if r.get("failed")]
    seeds_ok = all(e["seed"] == G.episode_seed("ind", i_fail, 1) for e in (meta[O.split_name("ind", k)][i_fail] for k in ks))
    others_ok = all(a == 1 for size in sizes for kk, lst in na[size].items() for i, a in enumerate(lst) if not (size == "ind" and i == i_fail))
    check("B4 unstable at k=3 in attempt 0: all k of the episode use the seed of attempt 1 and n_attempts 2; one failure line; the other episodes keep attempt 0",
          seeds_ok and others_ok and len(fails) == 1 and fails[0]["k"] == 3.0 and fails[0]["seed"] == fail_seed and all(na["ind"][O.k_name(k)][i_fail] == 2 for k in ks), {"failure_lines": fails})
    res = G.check_seeds(out, args.existing, sizes, n_ep)
    stopped = False
    try:
        G.main([os.path.join(scratch, "ood_bad"), "--sizes", "ind", "--ks", "1,2", "--n", "2", "--seed_base", "10000000", "--existing", args.existing])
    except SystemExit as ex:
        stopped = "seed overlap" in str(ex)
    check("B5 no seed overlap with cloth_sim (all candidate seeds, stored seeds); a seed base inside the old range stops the run",
          res["candidate_overlap_with_existing"] == 0 and res["stored_overlap_with_existing"] == 0 and res["existing_seeds"] >= 18_000 and stopped,
          {k: res[k] for k in ("existing_seeds", "candidate_seeds", "candidate_overlap_with_existing", "new_seeds_stored", "stored_overlap_with_existing", "offsets")})
    # restart and claims: a claim worker run on the finished folder does nothing; stale claims of unfinished episodes are removed and the episode is made
    claim = os.path.join(out, ".claim")
    before = sorted(os.listdir(out))
    G.main(common + ["--claim", "--name", "c1"])
    after = sorted(os.listdir(out))
    nothing_new = [p for p in after if p not in before] == ["gen_log_c1.jsonl"] and not [r for r in map(json.loads, open(os.path.join(out, "gen_log_c1.jsonl")))]
    # an unfinished episode: remove the files of ind episode 4 for k = 3 (a crash between the writes) and leave a stale claim for it
    for ext in (paths := G.paths(out, "ind", 3.0, 4))[1:]:
        os.remove(ext)
    os.makedirs(claim, exist_ok=True)
    for f in ("ind_episode_00004", "a125_episode_00001"):
        open(os.path.join(claim, f), "w").close()
    removed = G.clean_claims(out, sizes, ks)
    left = sorted(os.listdir(claim))
    G.main(common + ["--claim", "--name", "c2"])
    remade = os.path.exists(paths[1]) and os.path.exists(paths[2])
    check("B6 restart makes nothing new; --clean_claims removes the claim of the unfinished episode only (the finished one stays); the unfinished episode is then made again",
          nothing_new and removed == 1 and left == ["a125_episode_00001"] and remade, {"removed": removed, "left": left, "remade": remade})
    G.sample_parts = spy
    return {"splits": splits, "n_attempts": na}


def counts_checks(args, scratch):
    import actions_ood as O
    import gen_dataset_ood as G
    import merge_meta
    last_k = [None]
    orig = G.sample_parts

    def spying(rng, k, *a, **kw):
        last_k[0] = k
        return orig(rng, k, *a, **kw)
    G.sample_parts = spying
    f1, f4 = G.episode_seed("ind", 1, 0), G.episode_seed("ind", 4, 0)
    G.ClothMoveEnv = lambda **kw: FakeEnv(lambda seed, k: k == 3.0 and seed in (f1, f4), last_k)
    G.write_video = lambda path, frames, crf=23: open(path, "wb").write(b"fake mp4")
    out = os.path.join(scratch, "ood_counts")
    shutil.rmtree(out, ignore_errors=True)
    spec = "ind_n1:3,ind_n3:5,a125_n1:3,a125_n3:5"
    common = [out, "--sizes", "ind,a125", "--ks", "1,3", "--counts", spec, "--existing", args.existing]
    rc = G.main(common + ["--worker", "0", "--workers", "1", "--name", "t"])
    splits = ["ind_n1_test", "ind_n3_test", "a125_n1_test", "a125_n3_test"]
    for sp in splits:
        merge_meta.merge(os.path.join(out, sp))
    meta = {sp: read_meta(os.path.join(out, sp, "metadata.pt")) for sp in splits}
    no_ep3 = not any(os.path.exists(os.path.join(out, sp, f"episode_{i:05d}.mp4")) for sp in ("ind_n1_test", "a125_n1_test") for i in (3, 4))
    check("C1 --counts: n1 has 3 episodes and no episode 3 or 4, n3 has 5", rc == 0 and [len(meta[s]) for s in splits] == [3, 5, 3, 5] and no_ep3, [len(meta[s]) for s in splits])
    bad = []
    for size in ("ind", "a125"):
        a, b = meta[f"{size}_n1_test"], meta[f"{size}_n3_test"]
        for i in range(3):
            if (a[i]["seed"], a[i]["x0"], a[i]["n_attempts"]) != (b[i]["seed"], b[i]["x0"], b[i]["n_attempts"]):
                bad.append((size, i))
    joint = [meta["ind_n1_test"][1]["n_attempts"], meta["ind_n3_test"][1]["n_attempts"], meta["ind_n1_test"][1]["seed"], meta["ind_n3_test"][1]["seed"]]
    check("C2 episodes 0-2: seed, x0, n_attempts equal in n1 and n3; the unstable ind episode 1 is at attempt 1 in both", not bad and joint == [2, 2, G.episode_seed("ind", 1, 1), G.episode_seed("ind", 1, 1)], {"differences": bad, "ind episode 1": joint})
    log = [json.loads(line) for line in open(os.path.join(out, "gen_log_t.jsonl"))]
    fails = [r for r in log if r.get("failed")]
    e3, e4 = meta["ind_n3_test"][3], meta["ind_n3_test"][4]
    ok3 = (e3["seed"] == G.episode_seed("ind", 3, 0) and e3["n_attempts"] == 1 and e4["seed"] == G.episode_seed("ind", 4, 1) and e4["n_attempts"] == 2
           and meta["a125_n3_test"][4]["seed"] == G.episode_seed("a125", 4, 0) and all(len({e["seed"] for e in meta[s]}) == len(meta[s]) for s in splits))
    check("C3 n3-only episodes: episode 3 at attempt 0, the unstable episode 4 of ind at attempt 1 (n_attempts 2 in n3 only); seeds unique in a split; two failure lines", ok3 and sorted((r["i"], r["k"]) for r in fails) == [(1, 3.0), (4, 3.0)],
          {"failure_lines": [(r["i"], r["k"], r["seed"]) for r in fails]})
    res = G.check_seeds(out, args.existing, ["ind", "a125"], {"ind": 5, "a125": 5})
    rc_cli = G.main(["--check_seeds", "--counts", spec, "--sizes", "ind,a125", "--ks", "1,3", "--existing", args.existing, out])
    check("C4 seeds: 100 candidate seeds (all attempts of 5 episodes per size), no overlap with cloth_sim, --check_seeds rc 0",
          res["candidate_seeds"] == 100 and res["candidate_overlap_with_existing"] == 0 and res["stored_overlap_with_existing"] == 0 and rc_cli == 0, {k: res[k] for k in ("candidate_seeds", "candidate_overlap_with_existing", "stored_overlap_with_existing")})
    before = sorted(os.listdir(out))
    G.main(common + ["--claim", "--name", "c1"])
    nothing_new = [p for p in sorted(os.listdir(out)) if p not in before] == ["gen_log_c1.jsonl"]
    victim = G.paths(out, "ind", 3.0, 4)
    os.remove(victim[1])
    os.makedirs(os.path.join(out, ".claim"), exist_ok=True)
    for f in ("ind_episode_00004", "a125_episode_00001"):
        open(os.path.join(out, ".claim", f), "w").close()
    removed = G.clean_claims(out, ["ind", "a125"], [1.0, 3.0], G.parse_counts(spec, ["ind", "a125"], [1.0, 3.0]))
    left = sorted(os.listdir(os.path.join(out, ".claim")))
    G.main(common + ["--claim", "--name", "c2"])
    check("C5 restart makes nothing new; the missing n3-only file and its stale claim: the claim goes and the episode is made again (the finished a125 claim stays)",
          nothing_new and removed == 1 and left == ["a125_episode_00001"] and os.path.exists(victim[1]), {"removed": removed, "left": left})
    G.sample_parts = orig
    return {"counts": spec}


def video_check(args, scratch):
    """B7: real mp4 files (ffmpeg) of the fake environment for the new splits go through merge_meta.py and verify_dataset.py"""
    import actions_ood as O
    import gen_dataset_ood as G
    import merge_meta
    if shutil.which("ffmpeg") is None:
        return check("B7 verify_dataset.py on the new splits", False, "ffmpeg not found")
    from gen_dataset import write_video as real_write
    last_k = [None]
    G.ClothMoveEnv = lambda **kw: FakeEnv(lambda seed, k: False, last_k, h=512, orange_block=True)
    G.write_video = real_write
    spy = G.sample_parts
    G.sample_parts = lambda rng, k, *a, **kw: (last_k.__setitem__(0, k), spy(rng, k, *a, **kw))[1]
    out = os.path.join(scratch, "ood_video")
    shutil.rmtree(out, ignore_errors=True)
    G.main([out, "--sizes", "ind,a125", "--ks", "1,2", "--n", "2", "--existing", args.existing, "--worker", "0", "--workers", "1"])
    splits = [O.split_name(s, k) for s in ("ind", "a125") for k in (1.0, 2.0)]
    for sp in splits:
        merge_meta.merge(os.path.join(out, sp))
    p = subprocess.run([sys.executable, os.path.join(args.code_dir, "verify_dataset.py"), out, "--splits", ",".join(splits), "--ref", splits[0], "--workers", "2"], capture_output=True, text=True)
    G.sample_parts = spy
    return check("B7 verify_dataset.py (unchanged) on the new splits with real mp4 files of the fake environment: rc 0, no problems", p.returncode == 0 and "problems: none" in p.stdout,
                 {"rc": p.returncode, "tail": p.stdout.strip().splitlines()[-2:] if p.stdout else p.stderr[-300:]})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--code_dir", default=DEFAULT_CODE)
    ap.add_argument("--out", default=f"{ROOT}/results/lab/cloth_action_ood/ca1_checks.json")
    ap.add_argument("--scratch", default="")
    ap.add_argument("--existing", default=os.environ.get("DATASET_DIR", os.environ["DINO_WORK"] + "/data") + "/cloth_sim")
    ap.add_argument("--n_noise", type=int, default=200)
    ap.add_argument("--n_ref", type=int, default=50, help="episodes per size and k of the A5 comparison with the original sampler")
    ap.add_argument("--no_video", action="store_true")
    args = ap.parse_args()
    args.code_dir = os.path.abspath(args.code_dir)
    sys.dont_write_bytecode = True
    sys.path.insert(0, args.code_dir)
    os.environ.pop("DISPLAY", None)
    sys.modules.setdefault("pyflex", types.ModuleType("pyflex"))  # cloth_env.py imports pyflex at the top and uses it only in ClothMoveEnv
    scratch = args.scratch or tempfile.mkdtemp(prefix="ca1_checks_")
    os.makedirs(scratch, exist_ok=True)
    t0 = time.time()
    info = {}
    info["sampler"] = sampler_checks(args)
    info["generator"] = generator_checks(args, scratch)
    info["counts"] = counts_checks(args, scratch)
    if not args.no_video:
        video_check(args, scratch)
    files = {n: {"path": os.path.join(args.code_dir, n), "sha256": sha256(os.path.join(args.code_dir, n))}
             for n in ("actions.py", "actions_ood.py", "gen_dataset.py", "gen_dataset_ood.py", "merge_meta.py", "verify_dataset.py", "cloth_env.py")}
    res = {"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "code_dir": args.code_dir, "files": files, "n_noise": args.n_noise, "n_ref": args.n_ref, "checks": CHECKS, "info": info,
           "n_pass": sum(c["pass"] for c in CHECKS), "n_checks": len(CHECKS), "pass": all(c["pass"] for c in CHECKS), "seconds": round(time.time() - t0, 1), "scratch": scratch}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(res, open(args.out + ".tmp", "w"), indent=1, default=str)
    os.replace(args.out + ".tmp", args.out)
    print(f"{res['n_pass']} of {res['n_checks']} checks pass ({res['seconds']} s), written {args.out}")
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(2)
