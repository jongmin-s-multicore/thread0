"""Finished state of one 30-epoch training run (design 20261118_cloth_mid4_longer, request CL1 / CL1b "Finished state"; Engineer's check "checkpoint 의 수와 sha256"). CPU, standard library only.
Called by run_train.sh after every training; can be run alone. Numbers and pass flags, no verdict.
For the run <model> (e.g. train_cloth_sim_h1f5_mid4_s0) in --out_dir:
  - the weights file <model>_ep<E>.pt exists for every epoch of --epochs (5, 10, 11, ..., 30: 22 files) with its size and sha256, and <model>_best.pt exists
  - the log <model>.jsonl has the epoch-0 record and an epoch record for every epoch 1..last, once each (a log that was appended to by a second start would show twice), and a validation loss
    (val_z_visual_loss and the nine val_<size>_test_z_visual_loss) at epoch 0 and at every milestone and every 5th epoch
  - the epoch of the last record is the last epoch of --epochs, steps_total = epoch x 4125
  - <model-without-seed>_split.json in --out_dir (the list the training used: <model prefix>_<tag>_split.json) equals --split_ref byte for byte when --split_ref is given
usage: python verify_run_l.py --out_dir <train/out> --model <model name with tag and seed> --split_json <name> [--epochs 5,10,...,30] [--split_ref <json>] [--out <json>] [--no_sha]
Exit code 0 when every check passes, 1 otherwise.
"""
import argparse
import hashlib
import json
import os
import sys
import time

NINE = ["a026", "a040", "a060", "a080", "ind", "a125", "a160", "a200", "a248"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--split_json", required=True, help="file name of the split list of the run in --out_dir")
    ap.add_argument("--epochs", default=",".join(str(e) for e in [5] + list(range(10, 31))))
    ap.add_argument("--split_ref", default=None)
    ap.add_argument("--steps_per_epoch", type=int, default=4125)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no_sha", action="store_true")
    a = ap.parse_args()
    epochs = sorted(int(e) for e in a.epochs.split(","))
    last = epochs[-1]
    res = {"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "model": a.model, "out_dir": a.out_dir, "epochs": epochs, "checks": {}}
    files = {}
    for e in epochs:
        p = os.path.join(a.out_dir, f"{a.model}_ep{e}.pt")
        files[f"ep{e}"] = {"path": p, "exists": os.path.exists(p), "bytes": os.path.getsize(p) if os.path.exists(p) else None, "sha256": (sha256(p) if os.path.exists(p) and not a.no_sha else None)}
    best = os.path.join(a.out_dir, f"{a.model}_best.pt")
    res["files"], res["best"] = files, {"path": best, "exists": os.path.exists(best), "sha256": sha256(best) if os.path.exists(best) and not a.no_sha else None}
    res["checks"]["checkpoints_present"] = bool(all(v["exists"] and v["bytes"] for v in files.values()))
    res["checks"]["n_checkpoints"] = int(sum(v["exists"] for v in files.values()))
    res["checks"]["best_present"] = bool(res["best"]["exists"])
    log = os.path.join(a.out_dir, f"{a.model}.jsonl")
    recs = []
    if os.path.exists(log):
        for line in open(log):
            try:
                recs.append(json.loads(line))
            except ValueError:
                pass
    res["log"] = {"path": log, "records": len(recs)}
    by = {}
    for r in recs:
        by.setdefault(r.get("epoch"), []).append(r)
    res["checks"]["each_epoch_once"] = bool(by and sorted(by) == list(range(0, last + 1)) and all(len(v) == 1 for v in by.values()))
    need_val = sorted(set(epochs) | {e for e in range(0, last + 1) if e % 5 == 0})
    keys = ["val_z_visual_loss", "val_z_loss"] + [f"val_{s}_test_z_visual_loss" for s in NINE]
    res["checks"]["validation_at_epoch0_milestones_and_every_5th"] = bool(all(e in by and all(k in by[e][0] for k in keys) for e in need_val))
    res["checks"]["no_validation_elsewhere"] = bool(not any(e not in need_val and "val_z_visual_loss" in by[e][0] for e in by))
    lr = by.get(last, [None])[0]
    res["checks"]["last_epoch_is_the_last_milestone"] = bool(lr and max(k for k in by if isinstance(k, int)) == last)
    res["checks"]["steps_total_at_the_last_epoch"] = bool(lr and lr.get("steps_total") == last * a.steps_per_epoch)
    res["last_record"] = {k: lr.get(k) for k in ("epoch", "steps_total", "data_passes", "train_z_visual_loss_sampled", "val_z_visual_loss", "minutes", "epoch_it_per_s")} if lr else None
    e0 = by.get(0, [None])[0]
    res["epoch0"] = {k: v for k, v in (e0 or {}).items() if k.startswith("val_")}
    if a.split_ref:
        mine = os.path.join(a.out_dir, a.split_json)
        res["split"] = {"in_out_dir": mine, "reference": a.split_ref, "sha256_in_out_dir": sha256(mine) if os.path.exists(mine) else None, "sha256_reference": sha256(a.split_ref) if os.path.exists(a.split_ref) else None}
        res["checks"]["split_equals_the_listed_one"] = bool(os.path.exists(mine) and os.path.exists(a.split_ref) and res["split"]["sha256_in_out_dir"] == res["split"]["sha256_reference"])
    bool_checks = {k: v for k, v in res["checks"].items() if isinstance(v, bool)}
    res["pass"] = bool(all(bool_checks.values()))
    for k, v in res["checks"].items():
        print(f"{k}: {v}")
    print(f"{a.model}: {res['checks']['n_checkpoints']} of {len(epochs)} checkpoints, {len(recs)} log records, last epoch {lr.get('epoch') if lr else None}; pass: {res['pass']}")
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out + ".tmp", "w"), indent=1)
        os.replace(a.out + ".tmp", a.out)
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
