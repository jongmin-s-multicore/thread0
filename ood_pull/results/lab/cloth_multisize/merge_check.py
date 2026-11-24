"""Check PC5 of results/lab/shared/engineer/20261112_cloth_multisize.md: the merged ep10 evaluation-format files of the six seed-1 and seed-2 mixed runs
(Stage 0b of design 20261112_cloth_multisize). Coder, 2026-11-12. CPU. Numbers and pass flags, no verdict.

The merge itself is `repro/colab/ckpt_tools.py merge` (unchanged; run by run_stage0.sh as post_seeds.sh does for epoch 15). This script compares, for every run,
  - the tensors of the merged ep10 file (modules predictor, action_encoder, proprio_encoder, decoder and encoder when present) with the tensors of the ep15 file of
    the same run (evaluation format, made by post_seeds.sh) and with the ep10 training state (runs/cloth_size/<job>_s12/out/<model>_ep10.pt, state dicts).
Fields per run (Engineer's list): tensors in the file, tensors of the trained modules, how many equal the ep10 training state bit by bit, tensors of the frozen
modules, how many equal the ep15 file bit by bit, tensors with the same name set as the ep15 file, predictor tensors that differ from ep15.
Pass: same names as ep15; every trained tensor equals the ep10 training state; every frozen tensor equals the ep15 file; at least one predictor tensor differs from ep15;
the epoch stored in the file is 10.

usage (cwd = thread0, env sourced; the work root is the parent of the cwd):
  python <path>/merge_check.py [--ckpt_base $DINO_TRAIN] [--runs_dir <work root>/runs/cloth_size] [--out <json>]
Exit code 0 when every run passes, 1 otherwise, 2 when a file is missing.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.getcwd())

BASE = "train_cloth_sim_h1f5"
SPECS = [(job, tag, seed) for job, tag in (("b", "a026"), ("c", "a248"), ("d", "a026a248")) for seed in (1, 2)]
TRAINED = ("predictor", "action_encoder", "proprio_encoder")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def module_states(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    out = {k: v.state_dict() for k, v in ck.items() if isinstance(v, torch.nn.Module)}
    return int(ck["epoch"]), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_base", default=os.environ.get("DINO_TRAIN"))
    ap.add_argument("--runs_dir", default=os.path.join(os.path.dirname(os.getcwd()), "runs", "cloth_size"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = {"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "script": os.path.basename(__file__), "script_sha256": sha256(os.path.abspath(__file__)), "ckpt_base": a.ckpt_base, "runs": {}}
    ok_all = True
    for job, tag, seed in SPECS:
        name = f"{BASE}_{tag}_s{seed}"
        f10, f15 = [os.path.join(a.ckpt_base, "outputs", name, "checkpoints", f"model_{e}.pth") for e in (10, 15)]
        st = os.path.join(a.runs_dir, f"{job}_s12", "out", f"{name}_ep10.pt")
        miss = [p for p in (f10, f15, st) if not os.path.exists(p)]
        if miss:
            print(f"merge_check: missing {miss}", file=sys.stderr)
            sys.exit(2)
        ep10, m10 = module_states(f10)
        ep15, m15 = module_states(f15)
        tr = torch.load(st, map_location="cpu")
        names_same = {g: sorted(m10[g]) == sorted(m15.get(g, {})) for g in m10} | {g: False for g in m15 if g not in m10}
        trained = [(g, k, v) for g in TRAINED for k, v in m10[g].items()]
        eq_train = sum(bool(torch.equal(v, tr[g][k])) for g, k, v in trained if k in tr[g])
        frozen = [(g, k, v) for g in m10 if g not in TRAINED for k, v in m10[g].items()]
        eq_frozen = sum(bool(torch.equal(v, m15[g][k])) for g, k, v in frozen if g in m15 and k in m15[g])
        pred_diff = sum(not torch.equal(v, m15["predictor"][k]) for k, v in m10["predictor"].items())
        r = {"model": name, "ep10_file": f10, "ep10_file_sha256": sha256(f10), "ep15_file": f15, "ep15_file_sha256": sha256(f15), "ep10_training_state": st, "ep10_training_state_sha256": sha256(st),
             "epoch_in_ep10_file": ep10, "epoch_in_ep15_file": ep15, "epoch_in_training_state": int(tr["epoch"]), "modules": sorted(m10), "tensors_in_file": sum(len(v) for v in m10.values()),
             "same_name_sets_as_ep15": names_same, "trained_tensors": len(trained), "trained_equal_to_ep10_training_state": eq_train, "frozen_tensors": len(frozen), "frozen_equal_to_ep15": eq_frozen,
             "predictor_tensors": len(m10["predictor"]), "predictor_tensors_different_from_ep15": pred_diff}
        r["pass"] = bool(all(names_same.values()) and eq_train == len(trained) and eq_frozen == len(frozen) and pred_diff >= 1 and ep10 == 10 and r["epoch_in_training_state"] == 10)
        res["runs"][name] = r
        ok_all &= r["pass"]
        print(f"{name}: tensors {r['tensors_in_file']}, trained equal {eq_train}/{len(trained)}, frozen equal {eq_frozen}/{len(frozen)}, predictor tensors different from ep15 {pred_diff}/{len(m10['predictor'])}, pass {r['pass']}", flush=True)
    res["pass"] = bool(ok_all)
    if a.out:
        with open(a.out + ".tmp", "w") as f:
            json.dump(res, f, indent=1)
        os.replace(a.out + ".tmp", a.out)
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
