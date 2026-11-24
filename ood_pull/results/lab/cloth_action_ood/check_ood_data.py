"""Checks of the generated action-OOD data (Engineer's criteria "A1: generation", VA4; step 1g of run_a1.sh). CPU. Numbers and pass flags, no verdict.

For the splits <size>_n<k>_test of --root (sizes --sizes, scales --ks; episodes per split --n, or --counts ind_n1:100,ind_n3:200,a125_n1:100,a125_n3:300):
  complete      every split has metadata.pt with its number of episodes, one mp4 per episode (size > 0), the keys of the existing test split ind_test of --existing plus commanded_actions, size,
                noise_scale, n_clipped_steps; length 65, actions (64, 8) float32, the first three steps 0, pick flags 1, no NaN
  VA4           for every size and every episode index that two splits of the size both have (0-99 for n1 and n3) the seed, x0, n_attempts are equal, noise_scale equals the k of the split name, size equals
                the size of the name
  seeds         none of the seeds of the splits (all episodes, also those of n3 after the 100th) is a seed stored in a split of --existing (count 0), seeds unique within a split
  noise         commanded_actions(k) - drift = k x (commanded_actions(1) - drift) from step 3 (float32 storage: relative 1e-6), drift = MU of actions.py
  info          per split: mean fraction of moving steps changed by the limits; with --a0: the pairs per group (M-in, M-hi, M-out, Position-out) of the pairs k = 2..12 for the ranges of a0.json,
                the M-out pairs of every split with k > 1 split into clipped and unclipped pairs, and the preview of VA3 (M-out pairs in the box of a split with k > 1, clipped pairs included, minimum 300)
usage: python results/lab/cloth_action_ood/check_ood_data.py [--root $DATASET_DIR/cloth_sim_action_ood] [--sizes ind,a125] [--ks 1,2,3] [--out values/a1_check.json] [--a0 a0.json]
Exit code 0 when every flag is true, 1 otherwise.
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


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=L.NEW_DATA)
    ap.add_argument("--existing", default=L.OLD_DATA)
    ap.add_argument("--sizes", default="ind,a125")
    ap.add_argument("--ks", default="1,2,3")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--counts", default="", help="episodes of single splits, e.g. ind_n1:100,ind_n3:200,a125_n1:100,a125_n3:300")
    ap.add_argument("--a0", default=f"{HERE}/a0.json")
    ap.add_argument("--out", default=f"{HERE}/values/a1_check.json")
    a = ap.parse_args()
    import torch
    actions, O, cloth_env = L.cloth_modules()
    sizes, ks = a.sizes.split(","), [float(k) for k in a.ks.split(",")]
    counts = L.parse_counts(a.counts, a.n)
    want_n = lambda sp: counts.get(sp[:-5], a.n)  # sp = <size>_n<k>_test
    ref_keys = set(torch.load(os.path.join(a.existing, "ind_test", "metadata.pt"), map_location="cpu", weights_only=True)[0].keys())
    old_seeds = set()
    for sp in sorted(os.listdir(a.existing)):
        p = os.path.join(a.existing, sp, "metadata.pt")
        if os.path.exists(p):
            old_seeds |= {int(e["seed"]) for e in torch.load(p, map_location="cpu", weights_only=True)}
    res = {"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "root": a.root, "existing_root": a.existing, "existing_seeds": len(old_seeds), "splits": {}, "va4": {}, "checks": {}}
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
    res["checks"]["complete"] = bool(all(v.get("complete") for v in res["splits"].values()))
    for size in sizes:
        sps = [O.split_name(size, k) for k in ks if O.split_name(size, k) in data]
        if not sps:
            continue
        ref = data[sps[0]][0]
        m = min(len(data[s][0]["names"]) for s in sps)  # the episodes that every split of the size has (0-99 for n1 and n3)
        all_seeds = set().union(*[set(data[s][0]["seed"].tolist()) for s in sps])
        v = {"splits": sps, "shared_episodes": m, "seed_equal": all(np.array_equal(data[s][0]["seed"][:m], ref["seed"][:m]) for s in sps), "x0_equal": all(np.array_equal(data[s][0]["x0"][:m], ref["x0"][:m]) for s in sps),
             "n_attempts_equal": all([e["n_attempts"] for e in data[s][1]][:m] == [e["n_attempts"] for e in data[sps[0]][1]][:m] for s in sps), "names_equal": all(data[s][0]["names"][:m] == ref["names"][:m] for s in sps),
             "seeds_unique": bool(all(len(set(data[s][0]["seed"].tolist())) == len(data[s][0]["seed"]) for s in sps)), "overlap_with_existing": int(len(all_seeds & old_seeds)),
             "n_seeds_checked_against_existing": len(all_seeds), "attempts": {s: int(np.sum([e["n_attempts"] > 1 for e in data[s][1]])) for s in sps}}
        v["pass"] = bool(v["seed_equal"] and v["x0_equal"] and v["n_attempts_equal"] and v["names_equal"] and v["seeds_unique"] and v["overlap_with_existing"] == 0)
        res["va4"][size] = v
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
    res["va4"] = {k: v for k, v in res["va4"].items()}
    res["checks"]["VA4_and_seeds"] = bool(all(v["pass"] for v in res["va4"].values()) and res["va4"])
    res["checks"]["noise_relation"] = bool(all(v.get("noise_relation_pass", True) for v in res["va4"].values()))
    if os.path.exists(a.a0):
        import analyze_a as A
        _, ranges = A.load_a0(a.a0)
        prev, va3 = {}, {}
        for size in sizes:
            for rng_name in (("existing", "mid4") if size == "ind" else ("mid4",)):
                for k in ks:
                    s = O.split_name(size, k)
                    if s not in data:
                        continue
                    g = L.pair_groups(data[s][0]["actions"], data[s][0]["x0"], size, ranges[rng_name], "A", commanded=data[s][0]["commanded"])
                    prev[f"{rng_name}/{s}"] = {"b_in": int(g["b_in"].sum()), "b_hi": int(g["b_hi"].sum()), "b_out": int(g["b_out"].sum()), "b_out_clipped": int(g["b_out_clipped"].sum()),
                                               "b_out_unclipped": int(g["b_out_unclipped"].sum()), "position_out": int(g["pos_out"].sum()), "pairs": int(g["b_in"].size), "episodes": int(len(g["b_in"]))}
                    if k > 1:
                        va3[f"{rng_name}/{s}"] = {"m_out_pairs_in_box_clipped_included": prev[f"{rng_name}/{s}"]["b_out"], "minimum": 300, "pass": bool(prev[f"{rng_name}/{s}"]["b_out"] >= 300)}
        res["preview"] = {"groups_per_split": prev, "va3_m_out_pairs": va3, "a0_json_sha256": L.sha256(a.a0)}
    res["pass"] = bool(all(res["checks"].values()))
    L.jdump(res, a.out)
    for k, v in res["checks"].items():
        print(f"{'PASS' if v else 'FAIL'}  {k}")
    print(f"written {a.out}; pass {res['pass']}")
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
