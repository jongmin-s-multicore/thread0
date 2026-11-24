"""A FAKE trainer for the smoke test of run_train_lr.sh and run_train_lr_pair.sh (Coder 2026-11-19). It trains nothing and uses no GPU: it writes the files that a run of predictor_multi_lr.py writes (the log with the
learning rates, the weights files, the split list), in a second or so per epoch, so that the steps of the chains (watchers, verify_run_l.py, check_lr_run.py, the markers) can be tried on the CPU.
  --list_only        runs the REAL predictor_multi_lr.py (the list of the training episodes is real; CPU, no tokens)
  --make_ref <dir>   writes the fake training states of the 30-epoch run of the seeds 0-3 at the epochs 5, 10, 14, 15 into <dir>/out/ and copies the real list of the 30-epoch run to <dir>/split/mid4/
  FAKE_BAD_LR=1      the learning rate of the epoch --lr_drop_epoch is not dropped (the VS2 watcher must stop the run)
  FAKE_BREAK_VS1=1   the training state of epoch 10 differs from the 30-epoch run's (VS1 must fail, the run goes on)
  FAKE_SLEEP=<s>     seconds per epoch (default 0.4)
The weights are tiny tensors: the value of a tensor depends on the seed and on the epoch (up to epoch 15 only on those, after it on the learning-rate factor too).
"""
import argparse
import json
import os
import shutil
import sys
import time

import torch

ROOT = os.environ["DINO_WORK"]
REAL = f"{ROOT}/thread0/repro/colab/predictor_multi_lr.py"
BASE = "train_cloth_sim_h1f5"
NINE = ["a026", "a040", "a060", "a080", "ind", "a125", "a160", "a200", "a248"]
LR_P, LR_A = 5e-05, 0.0005
ORIG_LOG = {0: "runs/lab/cloth_mid4_seeds03/train/out", 3: "runs/lab/cloth_mid4_seeds03/train/out", 1: "runs/lab/cloth_multisize/train/mid4_s12/out", 2: "runs/lab/cloth_multisize/train/mid4_s12/out"}


def state(name, seed, epoch, factor, drop_epoch, broken=False):
    v = 0.001 * (seed + 1) + 0.01 * min(epoch, 15)
    if drop_epoch and epoch >= drop_epoch:
        v += 0.01 * (epoch - drop_epoch + 1) * factor
    if broken and epoch == 10:
        v += 1e-3
    t = lambda x: {"w": torch.full((3, 3), x), "b": torch.full((3,), x * 2)}
    return {"model_name": name, "epoch": epoch, "predictor": t(v), "action_encoder": t(v + 1), "proprio_encoder": t(v + 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("slim", nargs="?")
    ap.add_argument("data_root", nargs="?")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--tag", default="mid4")
    ap.add_argument("--epochs", default="5,10,15")
    ap.add_argument("--ref_epoch_steps", type=int, default=10)
    ap.add_argument("--lr_drop_epoch", type=int, default=0)
    ap.add_argument("--lr_drop_factor", type=float, default=1.0)
    ap.add_argument("--list_only", action="store_true")
    ap.add_argument("--make_ref", default=None)
    args, _ = ap.parse_known_args()
    if args.make_ref:
        os.makedirs(f"{args.make_ref}/out", exist_ok=True)
        for s in range(4):
            name = f"{BASE}_mid4_s{s}"
            for e in (5, 10, 14, 15):
                torch.save(state(name, s, e, 1.0, 0), f"{args.make_ref}/out/{name}_ep{e}.pt")
        os.makedirs(f"{args.make_ref}/split/mid4", exist_ok=True)
        shutil.copy(f"{ROOT}/runs/lab/cloth_mid4_longer/train/split/mid4/{BASE}_mid4_split.json", f"{args.make_ref}/split/mid4/")
        print("reference written to", args.make_ref)
        return 0
    if args.list_only:
        os.execv(sys.executable, [sys.executable, REAL] + sys.argv[1:])
    seeds = [int(s) for s in args.seeds.split(",")]
    ms = sorted(int(e) for e in args.epochs.split(","))
    os.makedirs(args.out, exist_ok=True)
    sleep = float(os.environ.get("FAKE_SLEEP", "0.4"))
    shutil.copy(f"{ROOT}/runs/lab/cloth_mid4_longer/train/split/mid4/{BASE}_mid4_split.json", f"{args.out}/{BASE}_{args.tag}_split.json")
    logs = {}
    for s in seeds:
        name = f"{BASE}_{args.tag}_s{s}"
        e0 = next(json.loads(l) for l in open(f"{ROOT}/{ORIG_LOG[s]}/{BASE}_mid4_s{s}.jsonl") if json.loads(l).get("epoch") == 0)
        e0["model"] = name
        logs[s] = open(f"{args.out}/{name}.jsonl", "a")
        logs[s].write(json.dumps(e0) + "\n"); logs[s].flush()
    print("fake trainer: epoch 0 written", flush=True)
    for e in range(1, ms[-1] + 1):
        time.sleep(sleep)
        drop = bool(args.lr_drop_epoch and e >= args.lr_drop_epoch)
        if drop and os.environ.get("FAKE_BAD_LR") == "1" and e == args.lr_drop_epoch:
            drop = False  # the learning rate is NOT dropped: the VS2 watcher has to see it
        f = args.lr_drop_factor if drop else 1.0
        for s in seeds:
            name = f"{BASE}_{args.tag}_s{s}"
            rec = {"model": name, "epoch": e, "steps_total": e * args.ref_epoch_steps, "lr_predictor": [LR_P * f] if drop else [LR_P], "lr_action_encoder": [LR_A * f] if drop else [LR_A],
                   "data_passes": round(e * args.ref_epoch_steps * 24 / 3800, 3), "train_z_visual_loss_sampled": 1.0 / (e + 1), "it_per_s": 20.0, "epoch_it_per_s": 20.0, "minutes": e * 0.01}
            if e in ms or e % 5 == 0:
                rec.update({"val_z_visual_loss": 1.0 / (e + 2), "val_z_loss": 1.0 / (e + 3), **{f"val_{z}_test_z_visual_loss": 1.0 / (e + 4) for z in NINE}})
            logs[s].write(json.dumps(rec) + "\n"); logs[s].flush()
            if e in ms:
                torch.save(state(name, s, e, args.lr_drop_factor, args.lr_drop_epoch, broken=(os.environ.get("FAKE_BREAK_VS1") == "1")), f"{args.out}/{name}_ep{e}.pt")
            if e == ms[0]:
                torch.save(state(name, s, e, 1.0, 0), f"{args.out}/{name}_best.pt")
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
