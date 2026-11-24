"""CP1 small checks of the generation of test A' (design 20261112_cloth_action_ood_prime 6 and 11, CP1). CPU only; the simulator (pyflex, GPU) is not used: a fake environment stands in for it.
The generator gen_dataset_ood.py and the sampler actions_ood.py are those of test A, not changed; this file checks them with the settings of A' (seed base 40,000,000, scales 1 and 3, episodes
ind_n1 100, ind_n3 500, a125_n1 100, a125_n3 450). ca1_checks.py (test A) is imported for its fake environment and helpers.

  S1  seed formula: seed = offset(size) + 10000 x attempt + i with offset 44,000,000 (ind) and 45,000,000 (a125); the seeds the planned episodes can use are ind 44,000,000-44,090,499 and
      a125 45,000,000-45,090,449 (design 6): 9,500 seeds, all different
  S2  no overlap: those seeds against the candidate seeds of test A (seed base 30,000,000, 200 and 300 episodes), against the seeds stored in cloth_sim and against the seeds stored in the data of
      test A (the check --check_seeds of the generator, once for each folder, and a direct comparison)
  S3  k = 1 equals the unchanged actions.sample_actions bit for bit for seeds of the new set (the first planned seeds of ind and of a125, and the last of each) and for an existing seed: the executed
      actions, the two ball paths and the state of the generator after the draws (the CA1 check A1 on the new seeds)
  S4  the planned tasks: 950 (size, episode) tasks, 1,150 episode files; the episodes 0-99 have the scales 1 and 3, the episodes 100-499 of ind and 100-449 of a125 only the scale 3
  S5  generator with a fake environment and the A' settings on a small scale (--seed_base 40000000 --ks 1,3 --counts ind_n1:3,ind_n3:5,a125_n1:3,a125_n3:5, one n3-only episode unstable at its first
      attempt): split folders and merge_meta.py, the seed of every episode is offset + 10000 x (n_attempts - 1) + i, episode 0 of ind_n1 has the seed 44,000,000 + 10,000 x attempt, seed, x0 and
      n_attempts of the episodes 0-2 are equal in n1 and n3, the unstable n3-only episode moves to attempt 1 alone, the seeds are unique and none of them is stored in cloth_sim or in the data of test A,
      k = 1 episodes equal actions.sample_actions of their seed bit for bit
usage: python results/lab/cloth_action_ood/ap1_checks.py [--out ap1_checks.json] [--scratch <dir>]
Exit code 0 when every check passes, 1 otherwise.
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ao_lib as L  # noqa: E402
import ca1_checks as C  # noqa: E402  (FakeEnv, positions, start_of)

CHECKS = []
SEED_BASE = 40_000_000
COUNTS = "ind_n1:100,ind_n3:500,a125_n1:100,a125_n3:450"


def check(name, ok, detail=None):
    CHECKS.append({"name": name, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"   {detail}" if detail is not None else ""), flush=True)
    return bool(ok)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=f"{HERE}/ap1_checks.json")
    ap.add_argument("--scratch", default="")
    a = ap.parse_args()
    actions, O, cloth_env = L.cloth_modules()
    import gen_dataset_ood as G
    import merge_meta
    from cloth_env import SIZES, ball_start
    t0 = time.time()
    sizes, ks = ["ind", "a125"], [1.0, 3.0]
    counts = G.parse_counts(COUNTS, sizes, ks)
    n_size = {s: G.n_max_of(counts, s) for s in sizes}
    # S1
    cand = G.candidate_seeds(sizes, n_size, SEED_BASE)
    per_size = {s: sorted({G.episode_seed(s, i, at, SEED_BASE) for at in range(G.MAX_ATTEMPTS) for i in range(n_size[s])}) for s in sizes}
    formula_ok = all(G.episode_seed(s, i, at, SEED_BASE) == {"ind": 44_000_000, "a125": 45_000_000}[s] + 10_000 * at + i for s in sizes for at in range(G.MAX_ATTEMPTS) for i in (0, 99, 100, 449, 499))
    check("S1 seed formula offset + 10000 x attempt + i with offsets 44,000,000 and 45,000,000; ranges ind 44,000,000-44,090,499, a125 45,000,000-45,090,449; 9,500 different seeds",
          formula_ok and (per_size["ind"][0], per_size["ind"][-1]) == (44_000_000, 44_090_499) and (per_size["a125"][0], per_size["a125"][-1]) == (45_000_000, 45_090_449) and len(cand) == 9500 and len(per_size["ind"]) + len(per_size["a125"]) == 9500,
          {"ind": (per_size["ind"][0], per_size["ind"][-1], len(per_size["ind"])), "a125": (per_size["a125"][0], per_size["a125"][-1], len(per_size["a125"])), "candidates": len(cand)})
    # S2
    cand_a = G.candidate_seeds(sizes, {"ind": 200, "a125": 300}, 30_000_000)
    stored = {root: {s for v in G.stored_seeds(root).values() for s in v} for root in (L.OLD_DATA, L.NEW_DATA)}
    direct = {"test_A_candidates": len(cand & cand_a), **{os.path.basename(r): len(cand & s) for r, s in stored.items()}}
    gen_check = {os.path.basename(r): G.check_seeds(os.path.join(tempfile.gettempdir(), "ap1_no_such_new_folder"), r, sizes, n_size, SEED_BASE) for r in (L.OLD_DATA, L.NEW_DATA)}
    check("S2 no overlap with the candidate seeds of test A, the seeds stored in cloth_sim and the seeds stored in the data of test A (direct comparison and G.check_seeds, which --check_seeds runs, per folder)",
          all(v == 0 for v in direct.values()) and all(v["candidate_overlap_with_existing"] == 0 and v["existing_seeds"] > 0 for v in gen_check.values()),
          {"direct overlaps": direct, "existing seeds read": {k: v["existing_seeds"] for k, v in gen_check.items()}, "candidate seeds": {k: v["candidate_seeds"] for k, v in gen_check.items()}})
    # S3
    seeds = [("ind", SEED_BASE + 4_000_000 + 0), ("a125", SEED_BASE + 5_000_000 + 7), ("ind", G.episode_seed("ind", 499, 9, SEED_BASE)), ("a125", G.episode_seed("a125", 449, 9, SEED_BASE)), ("ind", 14_500_000)]
    n_arrays = n_equal = 0
    for size, seed in seeds:
        r0, r1 = np.random.default_rng(seed), np.random.default_rng(seed)
        x0 = float(r0.uniform(*SIZES[size]["x0"]))
        assert x0 == float(r1.uniform(*SIZES[size]["x0"]))
        a0 = actions.sample_actions(r0, *ball_start(size), x0=x0)
        a1 = O.sample_actions_ood(r1, 1.0, *ball_start(size), x0=x0)
        s = C.start_of(size, x0, ball_start)
        for u, v in ((a0, a1), (C.positions(a0, s)[:, 0], C.positions(a1, s)[:, 0]), (C.positions(a0, s)[:, 1], C.positions(a1, s)[:, 1])):
            n_arrays += 1
            n_equal += int(u.dtype == v.dtype and u.tobytes() == v.tobytes())
        n_arrays += 1
        n_equal += int(r0.bit_generator.state == r1.bit_generator.state)
    check("S3 k=1 equals the unchanged actions.sample_actions for seeds of the new set (first and last planned seeds of ind and a125) and an existing seed: actions, two ball paths, generator state",
          n_equal == n_arrays, f"{n_equal} of {n_arrays} arrays equal; seeds {[s for _, s in seeds]}")
    # S4
    tasks = G.tasks_of(counts, sizes, 0)
    files = sum(len(G.ks_of_episode(counts, s, i)) for i, s in tasks)
    by_size = {s: sum(1 for i, z in tasks if z == s) for s in sizes}
    ks_ok = all(G.ks_of_episode(counts, "ind", i) == ([1.0, 3.0] if i < 100 else [3.0]) for i in range(500)) and all(G.ks_of_episode(counts, "a125", i) == ([1.0, 3.0] if i < 100 else [3.0]) for i in range(450)) \
        and G.ks_of_episode(counts, "a125", 450) == [] and G.ks_of_episode(counts, "ind", 500) == []
    check("S4 planned tasks: 950 (size, episode) tasks (ind 500, a125 450), 1,150 episode files; episodes 0-99 have k = 1 and 3, the later ones only k = 3", len(tasks) == 950 and files == 1150 and by_size == {"ind": 500, "a125": 450} and ks_ok,
          {"tasks": len(tasks), "files": files, "by size": by_size})
    # S5
    scratch = a.scratch or tempfile.mkdtemp(prefix="ap1_checks_")
    out = os.path.join(scratch, "prime")
    shutil.rmtree(out, ignore_errors=True)
    last_k = [None]
    spy = G.sample_parts

    def spying(rng, k, *args, **kw):
        last_k[0] = k
        return spy(rng, k, *args, **kw)
    G.sample_parts = spying
    fail_seed = G.episode_seed("ind", 4, 0, SEED_BASE)  # episode 4 of ind exists only in n3 and is unstable at k = 3 in attempt 0
    G.ClothMoveEnv = lambda **kw: C.FakeEnv(lambda seed, k: seed == fail_seed and k == 3.0, last_k)
    G.write_video = lambda path, frames, crf=23: open(path, "wb").write(b"fake mp4")
    small = "ind_n1:3,ind_n3:5,a125_n1:3,a125_n3:5"
    rc = G.main([out, "--sizes", "ind,a125", "--ks", "1,3", "--n", "3", "--counts", small, "--seed_base", str(SEED_BASE), "--existing", L.OLD_DATA, "--worker", "0", "--workers", "1", "--name", "t"])
    splits = [O.split_name(s, k) for s in sizes for k in ks]
    for sp in splits:
        merge_meta.merge(os.path.join(out, sp))
    meta = {sp: C.read_meta(os.path.join(out, sp, "metadata.pt")) for sp in splits}
    check("S5a generator rc 0; four splits with 3, 5, 3, 5 episodes", rc == 0 and [len(meta[sp]) for sp in splits] == [3, 5, 3, 5], {sp: len(m) for sp, m in meta.items()})
    bad = []
    for size in sizes:
        for sp in (O.split_name(size, 1.0), O.split_name(size, 3.0)):
            for i, e in enumerate(meta[sp]):
                if int(e["seed"]) != G.episode_seed(size, i, int(e["n_attempts"]) - 1, SEED_BASE):
                    bad.append((sp, i))
    e0 = meta["ind_n1_test"][0]
    check("S5b every episode has the seed offset + 10000 x (n_attempts - 1) + i; ind_n1 episode 0: seed 44,000,000 + 10,000 x attempt", not bad and int(e0["seed"]) == 44_000_000 + 10_000 * (int(e0["n_attempts"]) - 1), {"episodes that differ": bad, "ind_n1 episode 0": (int(e0["seed"]), int(e0["n_attempts"]))})
    shared = all(meta[O.split_name(s, 1.0)][i][key] == meta[O.split_name(s, 3.0)][i][key] for s in sizes for i in range(3) for key in ("seed", "x0", "n_attempts"))
    check("S5c episodes 0-2: seed, x0 and n_attempts are equal in n1 and n3", shared)
    ind3 = meta["ind_n3_test"]
    check("S5d the unstable n3-only episode (ind episode 4) moves to attempt 1 alone: n_attempts 2, seed of attempt 1; the other n3 episodes keep attempt 0", [e["n_attempts"] for e in ind3] == [1, 1, 1, 1, 2] and int(ind3[4]["seed"]) == G.episode_seed("ind", 4, 1, SEED_BASE),
          {"n_attempts": [e["n_attempts"] for e in ind3], "seed of episode 4": int(ind3[4]["seed"])})
    all_seeds = [int(e["seed"]) for sp in splits for e in meta[sp]]
    uniq_in_split = all(len({int(e["seed"]) for e in meta[sp]}) == len(meta[sp]) for sp in splits)
    overlap = {os.path.basename(r): len(set(all_seeds) & s) for r, s in stored.items()}
    check("S5e seeds are unique in every split and none is stored in cloth_sim or in the data of test A", uniq_in_split and all(v == 0 for v in overlap.values()), overlap)
    eq = tot = 0
    for size in sizes:
        for e in meta[O.split_name(size, 1.0)]:
            rng = np.random.default_rng(int(e["seed"]))
            x0 = float(rng.uniform(*SIZES[size]["x0"]))
            ref = actions.sample_actions(rng, *ball_start(size), x0=x0)
            tot += 1
            eq += int(ref.tobytes() == e["actions"].numpy().tobytes() and e["noise_scale"] == 1.0)
    check("S5f k = 1 episodes of the generator equal actions.sample_actions of the stored seed, bit for bit", eq == tot, f"{eq} of {tot}")
    n_pass = sum(c["pass"] for c in CHECKS)
    res = {"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "checks": CHECKS, "n_pass": n_pass, "n_checks": len(CHECKS), "pass": bool(n_pass == len(CHECKS)), "seconds": round(time.time() - t0, 1),
           "files": {f: L.sha256(f"{L.CLOTHSIM}/{f}") for f in ("actions.py", "actions_ood.py", "gen_dataset.py", "gen_dataset_ood.py", "merge_meta.py")}}
    L.jdump(res, a.out)
    if not a.scratch:
        shutil.rmtree(scratch, ignore_errors=True)
    print(f"{n_pass} of {len(CHECKS)} checks pass ({res['seconds']} s), written {a.out}")
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
