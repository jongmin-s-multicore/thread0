"""A'0 (design 20261112_cloth_action_ood_prime 10, request CP1): checks of what gen_dataset_ood.py --check_seeds prints, one json per existing folder (cloth_sim and the data of test A). CPU.

The generator's own check says "overlap 0" also for an existing folder that does not exist (it then compares with no seeds). This script makes that visible: for every json
  existing_seeds > 0 (the folder was read), candidate_seeds = the number of seeds the planned episodes can use (largest number of episodes of each size x MAX_ATTEMPTS, summed over the sizes),
  offsets = seed_base + 1,000,000 x (index of the size in gen_dataset.SIZE_ORDER), candidate_overlap_with_existing = 0, stored_overlap_with_existing = 0 (the seeds already stored in the new folder),
  seed_base and the numbers of episodes of the json are those that were asked for.
usage: python ap_seed_expect.py <seeds.json> [<seeds.json> ...] [--sizes ind,a125] [--ks 1,3] [--counts ind_n1:100,ind_n3:500,a125_n1:100,a125_n3:450] [--seed_base 40000000] [--out <json>]
Exit code 0 when every flag is true.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ao_lib as L  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("jsons", nargs="+")
    ap.add_argument("--sizes", default="ind,a125")
    ap.add_argument("--ks", default="1,3")
    ap.add_argument("--counts", default="ind_n1:100,ind_n3:500,a125_n1:100,a125_n3:450")
    ap.add_argument("--seed_base", type=int, default=40_000_000)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    L.cloth_modules()
    import gen_dataset_ood as G
    sizes, ks = a.sizes.split(","), sorted({float(k) for k in a.ks.split(",") if k})
    counts = G.parse_counts(a.counts, sizes, ks)
    n_size = {s: G.n_max_of(counts, s) for s in sizes}
    want_candidates = len(G.candidate_seeds(sizes, n_size, a.seed_base))
    want_offsets = {s: G.seed_offset(s, a.seed_base) for s in sizes}
    res, ok = {"expected": {"candidate_seeds": want_candidates, "offsets": want_offsets, "episodes_per_size": n_size, "seed_base": a.seed_base}, "files": {}}, True
    for p in a.jsons:
        d = json.load(open(p))
        flags = {"existing_folder_has_seeds": d["existing_seeds"] > 0, "candidate_seeds_as_planned": d["candidate_seeds"] == want_candidates, "offsets_as_planned": d["offsets"] == want_offsets,
                 "seed_base_as_asked": d["seed_base"] == a.seed_base, "episodes_per_size_as_asked": d["episodes_per_size"] == n_size,
                 "candidate_overlap_zero": d["candidate_overlap_with_existing"] == 0, "stored_overlap_zero": d["stored_overlap_with_existing"] == 0}
        res["files"][p] = {"existing_root": d["existing_root"], "existing_splits": d["existing_splits"], "existing_seeds": d["existing_seeds"], "candidate_seeds": d["candidate_seeds"],
                           "candidate_overlap_with_existing": d["candidate_overlap_with_existing"], "stored_overlap_with_existing": d["stored_overlap_with_existing"], "offsets": d["offsets"], "flags": flags, "pass": all(flags.values())}
        ok &= all(flags.values())
        print(f"{'PASS' if all(flags.values()) else 'FAIL'}  {d['existing_root']}: existing seeds {d['existing_seeds']} in {d['existing_splits']} splits, candidate seeds {d['candidate_seeds']} (planned {want_candidates}), "
              f"overlap candidates {d['candidate_overlap_with_existing']}, stored {d['stored_overlap_with_existing']}, offsets {d['offsets']}" + ("" if all(flags.values()) else f"  false flags: {[k for k, v in flags.items() if not v]}"), flush=True)
    res["pass"] = bool(ok)
    if a.out:
        L.jdump(res, a.out)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
