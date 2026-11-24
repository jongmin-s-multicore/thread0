"""A FAKE trainer for the smoke test of run_train_ends2.sh (Coder 2026-11-19, CC6). It trains nothing and uses no GPU: it writes the files that a run of predictor_multi.py writes (the log, the weights files, the split
list), a fraction of a second per epoch, so that the steps of the chain (the watchers, verify_run_l.py, the markers) can be tried on the CPU. It takes the arguments of the real trainer and ignores the ones it does not need.
  --list_only        runs the REAL predictor_multi.py with the same arguments (the list of the training episodes is real; CPU, no tokens)
  FAKE_BAD_VL1=<seed>  the epoch-0 validation loss of that seed is 0.1 % above the one of the original run (the VL1 watcher of that seed has to stop the run). Several seeds: 1,2
  FAKE_SLEEP=<s>     seconds per epoch (default 0.3)
The epoch-0 record is the one of the original mid4 run of the seed (runs/lab/cloth_multisize/train/mid4_s12/out/train_cloth_sim_h1f5_mid4_s<seed>.jsonl: the VL1 reference of the chain), so that the watcher sees a loss
that is within 1e-4 relative. The run's list is a copy of the list that step 1c of the chain made (<out>/../split/<tag>_pair/<model>_<tag>_split.json).
"""
import argparse
import json
import os
import shutil
import sys
import time

import torch

ROOT = os.environ["DINO_WORK"]
REAL = f"{ROOT}/thread0/repro/colab/predictor_multi.py"
BASE = "train_cloth_sim_h1f5"
NINE = ["a026", "a040", "a060", "a080", "ind", "a125", "a160", "a200", "a248"]
ORIG_LOG = f"{ROOT}/runs/lab/cloth_multisize/train/mid4_s12/out"


def state(name, seed, epoch):
    v = 0.001 * (seed + 1) + 0.01 * epoch
    t = lambda x: {"w": torch.full((3, 3), x), "b": torch.full((3,), x * 2)}
    return {"model_name": name, "epoch": epoch, "predictor": t(v), "action_encoder": t(v + 1), "proprio_encoder": t(v + 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("slim", nargs="?")
    ap.add_argument("data_root", nargs="?")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--seeds", default="1")
    ap.add_argument("--tag", default="ends2")
    ap.add_argument("--epochs", default="5,10,15")
    ap.add_argument("--ref_epoch_steps", type=int, default=10)
    ap.add_argument("--list_only", action="store_true")
    args, _ = ap.parse_known_args()
    if args.list_only:
        os.execv(sys.executable, [sys.executable, REAL] + sys.argv[1:])
    seeds = [int(s) for s in args.seeds.split(",")]
    ms = sorted(int(e) for e in args.epochs.split(","))
    bad = {int(s) for s in os.environ.get("FAKE_BAD_VL1", "").split(",") if s}
    os.makedirs(args.out, exist_ok=True)
    sleep = float(os.environ.get("FAKE_SLEEP", "0.3"))
    split = os.path.join(os.path.dirname(args.out.rstrip("/")), "split", f"{args.tag}_pair", f"{BASE}_{args.tag}_split.json")
    shutil.copy(split, os.path.join(args.out, f"{BASE}_{args.tag}_split.json"))
    logs = {}
    for s in seeds:
        name = f"{BASE}_{args.tag}_s{s}"
        e0 = next(json.loads(l) for l in open(f"{ORIG_LOG}/{BASE}_mid4_s{s}.jsonl") if json.loads(l).get("epoch") == 0)
        e0["model"] = name
        if s in bad:
            e0["val_z_visual_loss"] = e0["val_z_visual_loss"] * 1.001
        logs[s] = open(f"{args.out}/{name}.jsonl", "a")
        logs[s].write(json.dumps(e0) + "\n")
        logs[s].flush()
    print("fake trainer: epoch 0 written", flush=True)
    for e in range(1, ms[-1] + 1):
        time.sleep(sleep)
        for s in seeds:
            name = f"{BASE}_{args.tag}_s{s}"
            rec = {"model": name, "epoch": e, "steps_total": e * args.ref_epoch_steps, "data_passes": round(e * args.ref_epoch_steps * 24 / 3800, 3), "train_z_visual_loss_sampled": 1.0 / (e + 1),
                   "it_per_s": 20.0, "epoch_it_per_s": 20.0, "minutes": e * 0.01}
            if e in ms or e % 5 == 0:
                rec.update({"val_z_visual_loss": 1.0 / (e + 2), "val_z_loss": 1.0 / (e + 3), **{f"val_{z}_test_z_visual_loss": 1.0 / (e + 4) for z in NINE}})
            logs[s].write(json.dumps(rec) + "\n")
            logs[s].flush()
            if e in ms:
                torch.save(state(name, s, e), f"{args.out}/{name}_ep{e}.pt")
            if e == ms[0]:
                torch.save(state(name, s, e), f"{args.out}/{name}_best.pt")
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
