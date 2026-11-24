"""Checks of the data of test A' (design 20261112_cloth_action_ood_prime 6, 9.1 VA4 and VA6; request CP1; step 1f of run_ap1.sh). CPU. Numbers and pass flags, no verdict.
A copy of check_ood_data.py (test A) with these changes: several existing folders for the seed overlap (cloth_sim and the data of test A), the seed formula, VA6.

For the splits <size>_n<k>_test of --root (sizes --sizes, scales --ks; episodes per split --n, or --counts ind_n1:100,ind_n3:500,a125_n1:100,a125_n3:450):
  complete      every split has metadata.pt with its number of episodes, one mp4 per episode (size > 0), the keys of the existing test split ind_test of cloth_sim plus commanded_actions, size,
                noise_scale, n_clipped_steps; length 65, actions (64, 8) float32, the first three steps 0, pick flags 1, no NaN
  VA4           for every size and every episode index that two splits of the size both have (0-99 for n1 and n3) the seed, x0, n_attempts and the name are equal, noise_scale equals the k of the
                split name, size equals the size of the name; seeds are unique in a split; none of the seeds stored in the splits (all episodes, also those of n3 after the 100th) is a seed stored
                in a split of any --existing folder (cloth_sim and the data of test A): the count is 0 for each
  seed_formula  every episode has the seed offset(size) + 10000 x attempt + i (offset = --seed_base + 1,000,000 x the index of the size in gen_dataset.SIZE_ORDER, attempt = n_attempts - 1, i = the
                episode number); the seed of episode 0 of ind_n1 is reported
  noise         commanded_actions(k) - drift = k x (commanded_actions(1) - drift) from step 3 (float32 storage: relative 1e-6), drift = MU of actions.py
  VA6           (data counts, 9.1) the pairs with r_b > 1 and both balls inside the position box of the training arm ("blue M-out pairs", counted from metadata.pt with the ranges of a0.json) of the
                n3 split are at least 0.8 x the expected number: existing range on ind_n3 1,045 (design: 836), mid4 range on a125_n3 633 (506.4), mid4 range on ind_n3 650 (520); the expected number
                is that of the design's number of episodes (500, 450, 500) and scales with the number of episodes of the split when a split has another number (a smoke run)
  info          per split: mean fraction of moving steps changed by the limits; per range and split the pairs per group (blue M-in, M-hi, M-out, clipped, unclipped; cloth M-in, M-hi, M-out by r; Position-out)
usage: python results/lab/cloth_action_ood/check_ood_data_ap.py [--root $DATASET_DIR/cloth_sim_action_ood_prime] [--existing <folder> ...] [--sizes ind,a125] [--ks 1,3] [--counts ...]
       [--seed_base 40000000] [--a0 a0.json] [--out values/ap1_check.json] [--va6_enforce 1]
--va6_enforce 0 writes VA6 and leaves it out of the pass flags (a test of the chain with a few episodes). Exit code 0 when every flag is true, 1 otherwise.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ao_lib as L  # noqa: E402

NEW_ROOT = os.environ.get("DATASET_DIR", os.environ["DINO_WORK"] + "/data") + "/cloth_sim_action_ood_prime"
# (range arm, size, expected blue M-out pairs at the design's number of episodes = A's pairs per episode x A' episodes (Designer's numbers, design 9.1), design episodes of the n3 split)
VA6_CASES = [("existing", "ind", 1045.0, 500), ("mid4", "a125", 633.0, 450), ("mid4", "ind", 650.0, 500)]
VA6_FRACTION = 0.8


def stored_seeds_of(root, torch):
    out = set()
    for sp in sorted(os.listdir(root)):
        p = os.path.join(root, sp, "metadata.pt")
        if os.path.exists(p):
            out |= {int(e["seed"]) for e in torch.load(p, map_location="cpu", weights_only=True)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=NEW_ROOT)
    ap.add_argument("--existing", action="append", default=None, help="folders of existing splits whose seeds must not be used (default: cloth_sim and the data of test A)")
    ap.add_argument("--sizes", default="ind,a125")
    ap.add_argument("--ks", default="1,3")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--counts", default="ind_n1:100,ind_n3:500,a125_n1:100,a125_n3:450")
    ap.add_argument("--seed_base", type=int, default=40_000_000)
    ap.add_argument("--a0", default=f"{HERE}/a0.json")
    ap.add_argument("--out", default=f"{HERE}/values/ap1_check.json")
    ap.add_argument("--va6_enforce", type=int, default=1)
    a = ap.parse_args()
    import torch
    actions, O, cloth_env = L.cloth_modules()
    import gen_dataset_ood as G
    existing = a.existing or [L.OLD_DATA, L.NEW_DATA]
    sizes, ks = a.sizes.split(","), [float(k) for k in a.ks.split(",")]
    counts = L.parse_counts(a.counts, a.n)
    want_n = lambda sp: counts.get(sp[:-5], a.n)  # sp = <size>_n<k>_test
    ref_keys = set(torch.load(os.path.join(L.OLD_DATA, "ind_test", "metadata.pt"), map_location="cpu", weights_only=True)[0].keys())
    old_seeds = {}
    for root in existing:
        old_seeds[root] = stored_seeds_of(root, torch) if os.path.isdir(root) else set()
    res = {"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "root": a.root, "existing_roots": {r: len(s) for r, s in old_seeds.items()}, "seed_base": a.seed_base, "splits": {}, "va4": {}, "checks": {}}
    data = {}
    for size in sizes:
        for k in ks:
            sp = O.split_name(size, k)
            d = os.path.join(a.root, sp)
            info = {"exists": os.path.isdir(d) and os.path.exists(os.path.join(d, "metadata.pt"))}
            if info["exists"]:
                meta = torch.load(os.path.join(d, "metadata.pt"), map_location="cpu", weights_only=True)
                m = L.load_split(a.root, sp)
                data[sp] = (m, meta)
                acts = m["actions"]
                info.update({"n_episodes": len(meta), "keys_ok": bool(all(ref_keys | {"commanded_actions", "size", "noise_scale", "n_clipped_steps"} <= set(e) for e in meta)),
                             "mp4_ok": bool(all(os.path.exists(os.path.join(d, e["video_path"])) and os.path.getsize(os.path.join(d, e["video_path"])) > 0 for e in meta)),
                             "length_ok": bool(all(e["length"] == 65 for e in meta)), "shape_ok": bool(acts.shape[1:] == (64, 8)), "dtype_ok": bool(all(str(e["actions"].dtype) == "torch.float32" for e in meta)),
                             "first_three_steps_zero": bool(np.abs(acts[:, :3][..., [0, 1, 2, 4, 5, 6]]).max() == 0), "pick_flags_one": bool((acts[..., [3, 7]] == 1).all()), "finite": bool(np.isfinite(acts).all()),
                             "noise_scale_ok": bool(all(e["noise_scale"] == k and e["size"] == size for e in meta)),
                             "clipped_step_fraction_moving": float(np.mean([e["n_clipped_steps"] for e in meta]) / (acts.shape[1] - 3))})
                info["want_episodes"] = want_n(sp)
                info["complete"] = bool(info["n_episodes"] == info["want_episodes"] and all(info[x] for x in ("keys_ok", "mp4_ok", "length_ok", "shape_ok", "dtype_ok", "first_three_steps_zero", "pick_flags_one", "finite", "noise_scale_ok")))
            res["splits"][sp] = info
    res["checks"]["complete"] = bool(all(v.get("complete") for v in res["splits"].values()) and len(res["splits"]) == len(sizes) * len(ks))
    # VA4, the seed formula and the noise relation
    seed_formula = {}
    for size in sizes:
        sps = [O.split_name(size, k) for k in ks if O.split_name(size, k) in data]
        if not sps:
            continue
        ref = data[sps[0]][0]
        m = min(len(data[s][0]["names"]) for s in sps)  # the episodes that every split of the size has (0-99 for n1 and n3)
        all_seeds = set().union(*[set(data[s][0]["seed"].tolist()) for s in sps])
        v = {"splits": sps, "shared_episodes": m, "seed_equal": all(np.array_equal(data[s][0]["seed"][:m], ref["seed"][:m]) for s in sps), "x0_equal": all(np.array_equal(data[s][0]["x0"][:m], ref["x0"][:m]) for s in sps),
             "n_attempts_equal": all([e["n_attempts"] for e in data[s][1]][:m] == [e["n_attempts"] for e in data[sps[0]][1]][:m] for s in sps), "names_equal": all(data[s][0]["names"][:m] == ref["names"][:m] for s in sps),
             "seeds_unique": bool(all(len(set(data[s][0]["seed"].tolist())) == len(data[s][0]["seed"]) for s in sps)),
             "overlap_with_existing": {r: int(len(all_seeds & s)) for r, s in old_seeds.items()}, "existing_folders_read": {r: bool(len(s) > 0) for r, s in old_seeds.items()},
             "n_seeds_checked_against_existing": len(all_seeds), "attempts": {s: int(np.sum([e["n_attempts"] > 1 for e in data[s][1]])) for s in sps}}
        v["pass"] = bool(v["seed_equal"] and v["x0_equal"] and v["n_attempts_equal"] and v["names_equal"] and v["seeds_unique"] and all(x == 0 for x in v["overlap_with_existing"].values()) and all(v["existing_folders_read"].values()))
        res["va4"][size] = v
        bad = []
        for s in sps:
            for i, e in enumerate(data[s][1]):
                if L.episode_number(e["video_path"]) != i or int(e["seed"]) != G.episode_seed(size, i, int(e["n_attempts"]) - 1, a.seed_base):
                    bad.append((s, i))
        seed_formula[size] = {"offset": G.seed_offset(size, a.seed_base), "episodes_checked": int(sum(len(data[s][1]) for s in sps)), "episodes_that_differ": bad[:10], "n_differ": len(bad)}
        e0 = O.split_name(size, 1.0)
        if e0 in data:
            seed_formula[size]["episode_0_of_n1"] = {"seed": int(data[e0][0]["seed"][0]), "n_attempts": int(data[e0][1][0]["n_attempts"]), "equals_offset_plus_10000_x_attempt": bool(int(data[e0][0]["seed"][0]) == G.seed_offset(size, a.seed_base) + 10000 * (int(data[e0][1][0]["n_attempts"]) - 1))}
        if 1.0 in ks and O.split_name(size, 1.0) in data:
            c1 = data[O.split_name(size, 1.0)][0]["commanded"].astype(np.float64)
            m1 = len(c1)
            mu = np.zeros((64, 8))
            mu[actions.N_ZERO:, 0:3], mu[actions.N_ZERO:, 4:7] = actions.MU[0], actions.MU[1]
            cols, worst = [0, 1, 2, 4, 5, 6], {}
            for k in ks:
                s = O.split_name(size, k)
                if s in data:
                    m_ = min(m1, len(data[s][0]["commanded"]))
                    ck = data[s][0]["commanded"].astype(np.float64)[:m_]
                    worst[O.k_name(k)] = float(np.abs(((ck - mu) - k * (c1[:m_] - mu))[..., cols]).max() / max(np.abs((ck - mu)[..., cols]).max(), 1e-300))
            v["noise_relation_max_relative_deviation"] = worst
            v["noise_relation_pass"] = bool(all(x <= 1e-6 for x in worst.values()))
    res["seed_formula"] = seed_formula
    res["checks"]["VA4_and_seeds"] = bool(all(v["pass"] for v in res["va4"].values()) and res["va4"])
    res["checks"]["seed_formula"] = bool(seed_formula and all(v["n_differ"] == 0 and v.get("episode_0_of_n1", {}).get("equals_offset_plus_10000_x_attempt", True) for v in seed_formula.values()))
    res["checks"]["noise_relation"] = bool(all(v.get("noise_relation_pass", True) for v in res["va4"].values()))
    # the pairs per group with the ranges of a0.json, and VA6
    import analyze_a as A
    _, ranges = A.load_a0(a.a0)
    prev = {}
    for size in sizes:
        for rng_name in (("existing", "mid4") if size == "ind" else ("mid4",)):
            for k in ks:
                s = O.split_name(size, k)
                if s not in data:
                    continue
                g = L.pair_groups(data[s][0]["actions"], data[s][0]["x0"], size, ranges[rng_name], "A", commanded=data[s][0]["commanded"])
                prev[f"{rng_name}/{s}"] = {"b_in": int(g["b_in"].sum()), "b_hi": int(g["b_hi"].sum()), "b_out": int(g["b_out"].sum()), "b_out_clipped": int(g["b_out_clipped"].sum()), "b_out_unclipped": int(g["b_out_unclipped"].sum()),
                                           "c_in": int(g["c_in"].sum()), "c_hi": int(g["c_hi"].sum()), "c_out": int(g["c_out"].sum()), "position_out": int(g["pos_out"].sum()), "pairs": int(g["b_in"].size), "episodes": int(len(g["b_in"]))}
    va6 = {}
    for rng_name, size, expected, design_eps in VA6_CASES:
        sp = O.split_name(size, 3.0)
        key = f"{rng_name}/{sp}"
        if key not in prev:
            va6[key] = {"pass": False, "reason": f"split {sp} is missing"}
            continue
        n_ep = prev[key]["episodes"]
        exp_scaled = expected * n_ep / design_eps
        va6[key] = {"blue_M_out_pairs_in_the_box": prev[key]["b_out"], "expected_at_the_design_episodes": expected, "design_episodes": design_eps, "episodes": n_ep, "expected": exp_scaled, "fraction": VA6_FRACTION,
                    "threshold": VA6_FRACTION * exp_scaled, "pass": bool(prev[key]["b_out"] >= VA6_FRACTION * exp_scaled)}
    res["preview"] = {"groups_per_split": prev, "a0_json_sha256": L.sha256(a.a0)}
    res["VA6"] = {"enforced": bool(a.va6_enforce), "cases": va6, "definition": "pairs of the n3 split with r_b > 1 and both balls inside the position box (metadata.pt, ranges of a0.json), clipped pairs included; threshold 0.8 x expected"}
    if a.va6_enforce:
        res["checks"]["VA6"] = bool(all(v["pass"] for v in va6.values()))
    res["pass"] = bool(all(res["checks"].values()))
    L.jdump(res, a.out)
    for k, v in res["checks"].items():
        print(f"{'PASS' if v else 'FAIL'}  {k}")
    for k, v in va6.items():
        print(f"{'PASS' if v['pass'] else 'FAIL'}  VA6 {k}: blue M-out pairs {v.get('blue_M_out_pairs_in_the_box')} (threshold {v.get('threshold')}, expected {v.get('expected')})" + ("" if a.va6_enforce else "  [not enforced]"))
    print(f"written {a.out}; pass {res['pass']}")
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
