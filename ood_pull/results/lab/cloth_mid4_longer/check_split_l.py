"""Check of the training-episode list of a 30-epoch run (design 20261118_cloth_mid4_longer, request CL1 and CL1b small check; Engineer's check "학습 목록"). CPU, standard library plus torch (to read
the slim file's episode names). Numbers and pass flags, no verdict.
The list is the <model>_<tag>_split.json that `repro/colab/predictor_multi.py ... --list_only` (or the training) writes. The expected list is made here from the files of the dataset, not with the code of
predictor_multi.py: for every extra split the episode files <data root>/cloth_sim/<split>/episode_NNNNN.mp4 whose number N has N % M in the remainders; for the base split (ind_train) the training names of
the slim file (S["train_names"]: 1,800 of the 2,000 episodes; the other 200 are the base validation set S["val_names"], which never trains) that follow the rule, or none for --base_train none.
  mid4  tag mid4: a060, a080, a125, a160 (_train), rule mod40 = 0..18, base none. Design: 950 per size, 3,800.
  all9  tag all9: a026, a040, a060, a080, a125, a160, a200, a248 (_train), rule mod100 = 0..20; the base split ind_train with the rule mod100 = 0..22 (Designer's decision 2026-11-18 14:35:10 UTC: the rule 0..20
        gave 387 because 33 of its 420 episodes are in the base validation set). Design: 420 per extra split, ind 421, total 3,781.
Checks: extra_split string; per split the names equal the expected names (set equality, count); the base list equals the expected one; the training lists do not hold a base validation episode; the remainders
recorded in the summary are the rule's. Reported, not a condition: the counts against the design's (matches_design per split and in total) and why a count differs (how many episodes that follow the rule
are in the base validation set).
usage: python check_split_l.py <split.json> --tag mid4|all9 [--out <json>] [--data_root $DATASET_DIR] [--slim <slim.pt>]
Exit code 0 when every list equals the expected one, 1 otherwise.
"""
import argparse
import json
import os
import re
import sys

ROOT = os.environ["DINO_WORK"]
TAGS = {
    "mid4": {"extra": ["a060", "a080", "a125", "a160"], "modulus": 40, "remainders": list(range(19)), "base": None, "design_per_split": 950},
    "all9": {"extra": ["a026", "a040", "a060", "a080", "a125", "a160", "a200", "a248"], "modulus": 100, "remainders": list(range(21)), "base": "ind_train", "base_remainders": list(range(23)), "design_per_split": 420, "design_base": 421},
}


def number(name):
    return int(re.search(r"(\d+)", name.split("episode")[-1]).group(1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("split_json")
    ap.add_argument("--tag", required=True, choices=list(TAGS))
    ap.add_argument("--out", default=None)
    ap.add_argument("--data_root", default=os.environ.get("DATASET_DIR", os.environ["DINO_WORK"] + "/data"))
    ap.add_argument("--slim", default=f"{ROOT}/runs/cloth_size/slim/cloth_sim_slim.pt")
    a = ap.parse_args()
    T = TAGS[a.tag]
    sp = json.load(open(a.split_json))
    base_rem = T.get("base_remainders", T["remainders"])
    res = {"split_json": os.path.abspath(a.split_json), "tag": a.tag, "rule": {"modulus": T["modulus"], "remainders": T["remainders"], "base_remainders": base_rem if T["base"] else None}, "checks": {}, "per_split": {}}
    want_extra = ",".join(f"{s}_train" for s in T["extra"])
    res["checks"]["extra_split_string"] = bool(sp["extra_split"] == want_extra)
    ok = [res["checks"]["extra_split_string"]]
    for s in T["extra"]:
        xs = f"{s}_train"
        d = f"{a.data_root}/cloth_sim/{xs}"
        names = sorted(f for f in os.listdir(d) if re.fullmatch(r"episode_\d+\.mp4", f))
        expected = sorted(n for n in names if number(n) % T["modulus"] in T["remainders"])
        got = sorted(sp["splits"].get(xs, {}).get("train", []))  # a missing split is a failed check, not a crash
        same = got == expected
        ok.append(same)
        res["per_split"][xs] = {"episodes_in_split": len(names), "expected": len(expected), "in_list": len(got), "same_names": bool(same), "design": T["design_per_split"], "matches_design": bool(len(got) == T["design_per_split"])}
    import torch
    S = torch.load(a.slim, map_location="cpu")
    train_names, val_names = list(S["train_names"]), list(S["val_names"])
    in_rule = lambda n: number(n) % T["modulus"] in T["remainders"]
    in_base_rule = lambda n: number(n) % T["modulus"] in base_rem
    base_expected = sorted(n for n in train_names if in_base_rule(n)) if T["base"] else []
    base_got = sorted(sp["base_train"]["train"]) if sp.get("base_train") else []
    same_base = base_got == base_expected
    ok.append(same_base)
    ok.append(not (set(base_got) & set(val_names)))
    res["per_split"]["ind_train"] = {"episodes_in_split": len(train_names) + len(val_names), "training_names_of_the_slim_file": len(train_names), "base_validation_episodes": len(val_names), "expected": len(base_expected),
                                     "in_list": len(base_got), "same_names": bool(same_base), "design": T.get("design_base", T["design_per_split"]) if T["base"] else 0,
                                     "matches_design": bool(len(base_got) == (T.get("design_base", T["design_per_split"]) if T["base"] else 0)),
                                     "rule_episodes_in_the_base_validation_set": int(sum(in_base_rule(n) for n in val_names)) if T["base"] else None,
                                     "rule_episodes_in_the_base_training_names": int(sum(in_base_rule(n) for n in train_names)) if T["base"] else None,
                                     "extra_rule_episodes_in_the_base_validation_set": int(sum(in_rule(n) for n in val_names)) if T["base"] else None}
    res["checks"]["lists_equal_expected"] = bool(all(ok))
    res["checks"]["no_base_validation_episode_in_the_training_list"] = bool(not (set(base_got) & set(val_names)))
    summ = sp.get("summary", {})
    res["checks"]["summary_remainders_are_the_rule"] = bool(all(v.get("modulus") == T["modulus"] and v.get("remainders") == T["remainders"] for v in summ.get("remainders", {}).values()) and summ.get("remainders"))
    res["total"] = {"in_lists": int(sum(v["in_list"] for v in res["per_split"].values())), "summary_train_episodes": summ.get("train_episodes"),
                    "design": T["design_per_split"] * len(T["extra"]) + (T.get("design_base", T["design_per_split"]) if T["base"] else 0)}
    res["total"]["matches_design"] = bool(res["total"]["in_lists"] == res["total"]["design"])
    res["total"]["summary_equals_lists"] = bool(summ.get("train_episodes") == res["total"]["in_lists"])
    res["checks"]["summary_total_equals_lists"] = res["total"]["summary_equals_lists"]
    res["pass"] = bool(all(res["checks"].values()))
    res["design_counts_met"] = bool(res["total"]["matches_design"] and all(v["matches_design"] for v in res["per_split"].values()))
    for k, v in res["checks"].items():
        print(f"{k}: {v}")
    for k, v in res["per_split"].items():
        print(f"  {k}: {v['in_list']} episodes (design {v['design']}, same names {v['same_names']})" + (f"; {v['rule_episodes_in_the_base_validation_set']} rule episodes are base validation episodes" if k == "ind_train" and v["rule_episodes_in_the_base_validation_set"] is not None else ""))
    print(f"total {res['total']['in_lists']} (design {res['total']['design']}); lists equal expected: {res['checks']['lists_equal_expected']}; design counts met: {res['design_counts_met']}; pass: {res['pass']}")
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out + ".tmp", "w"), indent=1)
        os.replace(a.out + ".tmp", a.out)
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
