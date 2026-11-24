"""Evaluation of the action-OOD splits with the unchanged repro/eval/cloth_size_eval2.py (design 20261112_cloth_action_ood, request CA3). Run it as cloth_size_eval2.py is run.

cloth_size_eval2.py reads the test split <size>_test of every size in --sizes from the data path of the model's config ($DATASET_DIR/cloth_sim). The splits of this test live in
$DATASET_DIR/cloth_sim_action_ood and are named <size>_n<k>_test, so --sizes ind_n1,ind_n2,ind_n3 makes the old code ask for ind_n1_test, ... This wrapper imports the old
module, replaces the dataset class it uses by one that reads a split with such a name from --data_root (default the action-OOD folder) and calls its main(). Nothing else changes:
the action statistics still come from ind_train of the data path of the config (the training statistics), every key, every operation and the meta of the npz are those of cloth_size_eval2.py
(keys <size>/... with <size> = ind_n1, ind_n2, ...; meta script_sha256 is the hash of cloth_size_eval2.py). cloth_size_eval2.py and cloth_size_eval.py are not changed.
Next to the npz the wrapper writes <out>.wrapper.json: the hash of this file and of the two evaluation files, the data root, the splits that were redirected with the sha256 of their
metadata.pt, the arguments, the UTC time.

usage (cwd = any; the environment of thread0/repro/env.sh sourced, as for cloth_size_eval2.py):
  python results/lab/cloth_action_ood/eval_ood.py <out.npz> --models label=name:epoch,... --sizes ind_n1,ind_n2,ind_n3 [--data_root <folder>] [--max_eps N] [--no_ahead5] [--device cuda]
The arguments after <out.npz> are those of cloth_size_eval2.py plus --data_root. The old code can also read a new split without this wrapper: --sizes ../cloth_sim_action_ood/ind_n1 reaches
$DATASET_DIR/cloth_sim/../cloth_sim_action_ood/ind_n1_test (the keys then start with that string); ca3_check.py uses it for the comparison.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time

REPO = os.environ["DINO_WORK"] + "/thread0"
NEW_DATA = os.environ.get("DATASET_DIR", os.environ["DINO_WORK"] + "/data") + "/cloth_sim_action_ood"
NEW_SPLIT = re.compile(r"^(a\d{3}|ind)_n[0-9.]+_test$")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out")
    ap.add_argument("--data_root", default=NEW_DATA)
    known, rest = ap.parse_known_args()
    out = os.path.abspath(known.out)
    os.chdir(REPO)  # cloth_size_eval2.py puts the working directory on sys.path and reads the hydra configs relative to it
    sys.dont_write_bytecode = True
    sys.path[:0] = [REPO, os.path.join(REPO, "repro", "eval")]
    import cloth_size_eval2 as E
    orig, redirected = E.ACWMPhysDataset, []

    def reading_new_splits(data_path, split, *a, **kw):
        if NEW_SPLIT.match(split):
            redirected.append(split)
            data_path = known.data_root
        return orig(data_path, split, *a, **kw)
    E.ACWMPhysDataset = reading_new_splits
    t0 = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    sys.argv = [E.__file__, out] + rest
    E.main()
    me = os.path.abspath(__file__)
    side = {"made_utc": t0, "wrapper": {"path": me, "sha256": sha256(me)},
            "cloth_size_eval2": {"path": E.__file__, "sha256": sha256(E.__file__)}, "cloth_size_eval": {"path": os.path.join(REPO, "repro/eval/cloth_size_eval.py"), "sha256": sha256(os.path.join(REPO, "repro/eval/cloth_size_eval.py"))},
            "data_root": known.data_root, "redirected_splits": sorted(set(redirected)), "arguments": rest, "out": out,
            "metadata_sha256": {s: sha256(os.path.join(known.data_root, s, "metadata.pt")) for s in sorted(set(redirected))}}
    with open(out + ".wrapper.json.tmp", "w") as f:
        json.dump(side, f, indent=1)
    os.replace(out + ".wrapper.json.tmp", out + ".wrapper.json")
    print(f"wrapper: {len(set(redirected))} split(s) read from {known.data_root}: {sorted(set(redirected))}")


if __name__ == "__main__":
    main()
