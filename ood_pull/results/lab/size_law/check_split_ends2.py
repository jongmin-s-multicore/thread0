"""Check of the training-episode list of the ends2 runs (design results/lab/design/20261119_size_conservation_law/design.md 14.5 and 14.6 VE2; request CC6 "Small check"; Engineer's E-L0 "VE2 학습 목록").
CPU, standard library plus torch (to read the slim file and the metadata.pt files). Numbers and pass flags, no verdict. Written like check_split_l.py of the 30-epoch test (not changed), with the ends2 rule and
the overlap checks.
The list is the <model>_ends2_split.json that `repro/colab/predictor_multi.py ... --list_only` (or the training) writes. The expected list is made here from the files of the dataset, not with the code of
predictor_multi.py: for each of the two extra splits a026_train and a248_train the episode files <data root>/cloth_sim/<split>/episode_NNNNN.mp4 whose number N has N % 40 in 0..37 (38 of 40 residues:
1,900 of the 2,000 episodes, 50 per residue); the base split ind_train contributes nothing (--base_train none; its 200 validation episodes and the action statistics stay the base split's).
Checks:
  extra_split string "a026_train,a248_train"; per split: the names equal the expected names (set equality), 1,900 each (the design's count), every residue 0-37 has 50 episodes and the residues 38, 39 none; the base
  list is empty with the rule "none"; the remainders recorded in the summary are the rule's (modulus 40, 0..37); the summary total equals the lists (3,800 = the design's count);
  no overlap with the validation episodes: the 200 base validation episodes of the slim file (ind_train) and every episode of the validation splits (the --val_splits of the command: the nine test splits
  a026_test ... a248_test; the training uses --val_max 20 of each, this check takes all of them), by (split, name) and by the seed stored in metadata.pt (a training episode and a validation episode never share
  a seed, so that no episode is the same simulation); and the same for ind_train's own training episodes (none in the list). The seeds inside the list are unique.
usage: python check_split_ends2.py <split.json> [--params <params json of pair_command_ends2.py>] [--val_splits a026_test,...] [--out <json>] [--data_root $DATASET_DIR] [--slim <slim.pt>]
Exit code 0 when every check passes, 1 otherwise.
"""
import argparse
import json
import os
import re
import sys

ROOT = os.environ["DINO_WORK"]
EXTRA = ["a026_train", "a248_train"]
MODULUS, REMAINDERS = 40, list(range(38))
DESIGN_PER_SPLIT, DESIGN_TOTAL = 1900, 3800
NINE_TESTS = "a026_test,a040_test,a060_test,a080_test,ind_test,a125_test,a160_test,a200_test,a248_test"


def number(name):
    return int(re.search(r"(\d+)", name.split("episode")[-1]).group(1))


def seeds_of(data_root, split):
    """{episode file name: seed} of a split from its metadata.pt"""
    import torch
    mp = f"{data_root}/cloth_sim/{split}/metadata.pt"
    meta = torch.load(mp, map_location="cpu", weights_only=True)
    return {os.path.basename(str(e["video_path"])): int(e["seed"]) for e in meta}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("split_json")
    ap.add_argument("--params", default=None, help="params json of pair_command_ends2.py: the --val_splits of its command are used")
    ap.add_argument("--val_splits", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--data_root", default=os.environ.get("DATASET_DIR", os.environ["DINO_WORK"] + "/data"))
    ap.add_argument("--slim", default=f"{ROOT}/runs/cloth_size/slim/cloth_sim_slim.pt")
    a = ap.parse_args()
    val_splits = a.val_splits
    if not val_splits and a.params:
        words = json.load(open(a.params))["pair_cmd"].split()
        val_splits = words[words.index("--val_splits") + 1]
    val_splits = (val_splits or NINE_TESTS).split(",")
    sp = json.load(open(a.split_json))
    res = {"split_json": os.path.abspath(a.split_json), "tag": "ends2", "rule": {"modulus": MODULUS, "remainders": REMAINDERS, "base": None}, "val_splits": val_splits, "checks": {}, "per_split": {}}
    ok = []
    res["checks"]["extra_split_string"] = bool(sp["extra_split"] == ",".join(EXTRA))
    ok.append(res["checks"]["extra_split_string"])
    train_seeds, names_by_split = {}, {}
    for xs in EXTRA:
        d = f"{a.data_root}/cloth_sim/{xs}"
        names = sorted(f for f in os.listdir(d) if re.fullmatch(r"episode_\d+\.mp4", f))
        expected = sorted(n for n in names if number(n) % MODULUS in REMAINDERS)
        got = sorted(sp["splits"].get(xs, {}).get("train", []))  # a missing split is a failed check, not a crash
        same = got == expected
        per_res = {r: sum(1 for n in got if number(n) % MODULUS == r) for r in range(MODULUS)}
        res_ok = all(per_res[r] == len(names) // MODULUS for r in REMAINDERS) and all(per_res[r] == 0 for r in range(MODULUS) if r not in REMAINDERS)
        ok += [same, len(got) == DESIGN_PER_SPLIT, res_ok]
        res["per_split"][xs] = {"episodes_in_split": len(names), "expected": len(expected), "in_list": len(got), "same_names": bool(same), "design": DESIGN_PER_SPLIT, "matches_design": bool(len(got) == DESIGN_PER_SPLIT),
                                "episodes_per_residue_0_to_37": sorted({per_res[r] for r in REMAINDERS}), "episodes_with_residue_38_or_39": per_res[38] + per_res[39], "residues_as_designed": bool(res_ok),
                                "held_out_in_list": len(sp["splits"].get(xs, {}).get("held_out", {}))}
        names_by_split[xs] = got
    base = sp.get("base_train") or {}
    base_got = base.get("train", None)
    base_ok = bool(base.get("rule") == "none" and isinstance(base_got, list) and len(base_got) == 0)
    ok.append(base_ok)
    res["per_split"]["ind_train"] = {"rule": base.get("rule"), "in_list": len(base_got) if isinstance(base_got, list) else None, "n_train_before": base.get("n_train_before"), "design": 0, "matches_design": base_ok}
    res["checks"]["lists_equal_expected"] = bool(all(ok))
    summ = sp.get("summary", {})
    rem = summ.get("remainders", {})
    res["checks"]["summary_remainders_are_the_rule"] = bool(rem and set(rem) == set(EXTRA) and all(v.get("modulus") == MODULUS and v.get("remainders") == REMAINDERS for v in rem.values()))
    total = sum(v["in_list"] or 0 for v in res["per_split"].values())
    res["total"] = {"in_lists": int(total), "summary_train_episodes": summ.get("train_episodes"), "design": DESIGN_TOTAL, "matches_design": bool(total == DESIGN_TOTAL), "summary_equals_lists": bool(summ.get("train_episodes") == total)}
    res["checks"]["total_is_the_designs_3800"] = res["total"]["matches_design"]
    res["checks"]["summary_total_equals_lists"] = res["total"]["summary_equals_lists"]
    # the overlap with the validation episodes and the test episodes
    import torch
    S = torch.load(a.slim, map_location="cpu")
    base_val_names = list(S["val_names"])
    ind_seeds = seeds_of(a.data_root, "ind_train")
    val = {"ind_train (base validation set of the slim file)": {n: ind_seeds[n] for n in base_val_names}}
    for vs in val_splits:
        val[vs] = seeds_of(a.data_root, vs)
    train_pairs = {(xs, n) for xs, ns in names_by_split.items() for n in ns} | {("ind_train", n) for n in (base_got or [])}
    train_seed_map = {}
    for xs in EXTRA:
        sd = seeds_of(a.data_root, xs)
        for n in names_by_split[xs]:
            train_seed_map[(xs, n)] = sd[n]
    for n in (base_got or []):
        train_seed_map[("ind_train", n)] = ind_seeds[n]
    seed_list = list(train_seed_map.values())
    res["checks"]["training_seeds_unique"] = bool(len(set(seed_list)) == len(seed_list))
    overlaps = {}
    for name, m in val.items():
        key = name.split(" ")[0]
        by_name = sorted(f"{key}/{n}" for n in m if (key, n) in train_pairs)
        by_seed = sorted(f"{key}/{n}" for n, s in m.items() if s in set(seed_list))
        overlaps[name] = {"episodes": len(m), "names_in_the_training_list": len(by_name), "seeds_in_the_training_list": len(by_seed), "examples": (by_name + by_seed)[:3]}
    res["overlap_with_validation_and_test_episodes"] = overlaps
    res["checks"]["no_validation_or_test_episode_in_the_training_list_by_name"] = bool(all(v["names_in_the_training_list"] == 0 for v in overlaps.values()))
    res["checks"]["no_validation_or_test_episode_in_the_training_list_by_seed"] = bool(all(v["seeds_in_the_training_list"] == 0 for v in overlaps.values()))
    res["checks"]["no_base_validation_episode_in_the_training_list"] = bool(not (set(base_got or []) & set(base_val_names)))
    res["total"]["validation_episodes_compared"] = int(sum(v["episodes"] for v in overlaps.values()))
    res["pass"] = bool(all(res["checks"].values()))
    res["design_counts_met"] = bool(res["total"]["matches_design"] and all(v["matches_design"] for v in res["per_split"].values()))
    for k, v in res["checks"].items():
        print(f"{k}: {v}")
    for k, v in res["per_split"].items():
        print(f"  {k}: {v['in_list']} episodes (design {v['design']})" + (f", same names {v['same_names']}, per residue {v['episodes_per_residue_0_to_37']}, residue 38/39: {v['episodes_with_residue_38_or_39']}" if k != "ind_train" else f", rule {v['rule']}"))
    print(f"  overlap with {res['total']['validation_episodes_compared']} validation and test episodes ({len(overlaps)} splits): by name " + str(sum(v['names_in_the_training_list'] for v in overlaps.values())) + ", by seed " + str(sum(v['seeds_in_the_training_list'] for v in overlaps.values())))
    print(f"total {res['total']['in_lists']} (design {res['total']['design']}); lists equal expected: {res['checks']['lists_equal_expected']}; design counts met: {res['design_counts_met']}; pass: {res['pass']}")
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out + ".tmp", "w"), indent=1)
        os.replace(a.out + ".tmp", a.out)
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
