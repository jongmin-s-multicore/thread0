"""Pair against single: the records of a two-seed run (one process, two GPUs: run_train_pair.sh) against the records of the same seeds trained alone with the same small arguments (pair_smoke.sh).
CPU, standard library only. Numbers and flags, no verdict. Request: Hardware 2026-11-18 ("seed 마다 epoch-0 loss 가 single 판과 같은지"); Coder.
For each seed name given with --single (e.g. mid4_s1=<out folder of the single run>) it reads <pair_out>/<model>.jsonl and <single folder>/<model>.jsonl (model = train_cloth_sim_h1f5_<seed name>) and compares, epoch by
epoch, every numeric field except the timing fields (it_per_s, epoch_it_per_s, minutes): equal bit for bit, and the relative difference. epoch 0 holds the validation losses of the initial weights (the same seed, the same
validation set), later epochs hold the training loss and the validation losses of the trained state (GPU training does not repeat bit for bit, so later differences are reported, not judged).
usage: python compare_pair_single.py --pair_out <out folder of the pair run> --single mid4_s1=<out folder> --single mid4_s2=<out folder> [--out <json>]
"""
import argparse
import json
import os
import sys
import time

TIMING = {"it_per_s", "epoch_it_per_s", "minutes"}
BASE = "train_cloth_sim_h1f5"


def records(path):
    out = {}
    for line in open(path):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        out.setdefault(r.get("epoch"), []).append(r)
    return out


def rel(a, b):
    return abs(a - b) / abs(b) if b else (0.0 if a == b else float("inf"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pair_out", required=True)
    ap.add_argument("--single", action="append", required=True, help="<seed name>=<out folder of the single run>")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = {"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "pair_out": a.pair_out, "seeds": {}}
    for item in a.single:
        name, folder = item.split("=", 1)
        model = f"{BASE}_{name}"
        rp, rs = records(os.path.join(a.pair_out, model + ".jsonl")), records(os.path.join(folder, model + ".jsonl"))
        per_epoch, first_diff, worst = {}, None, {"epoch": None, "key": None, "rel": 0.0}
        for e in sorted(k for k in rp if k in rs and isinstance(k, int)):
            a1, b1 = rp[e][0], rs[e][0]
            keys = sorted(k for k, v in a1.items() if isinstance(v, (int, float)) and not isinstance(v, bool) and k not in TIMING and k in b1)
            diffs = {k: rel(a1[k], b1[k]) for k in keys}
            n_equal = sum(1 for k in keys if a1[k] == b1[k])
            mx = max(diffs.values(), default=0.0)
            per_epoch[str(e)] = {"keys": len(keys), "equal_bit_for_bit": n_equal, "max_relative_difference": mx, "keys_only_in_one": sorted(set(k for k in a1 if k not in TIMING) ^ set(k for k in b1 if k not in TIMING))}
            if first_diff is None and n_equal < len(keys):
                first_diff = e
            for k, d in diffs.items():
                if d > worst["rel"]:
                    worst = {"epoch": e, "key": k, "rel": d}
        e0 = per_epoch.get("0")
        res["seeds"][name] = {"pair_records": sum(len(v) for v in rp.values()), "single_records": sum(len(v) for v in rs.values()), "epochs_compared": len(per_epoch),
                              "epoch0": e0, "epoch0_all_equal_bit_for_bit": bool(e0 and e0["equal_bit_for_bit"] == e0["keys"] and e0["keys"] > 0), "epoch0_max_relative_difference": e0["max_relative_difference"] if e0 else None,
                              "first_epoch_with_a_difference": first_diff, "largest_relative_difference": worst, "per_epoch": per_epoch}
        s = res["seeds"][name]
        print(f"{name}: epochs compared {s['epochs_compared']} (pair {s['pair_records']} records, single {s['single_records']}); epoch 0: {e0['equal_bit_for_bit'] if e0 else None} of {e0['keys'] if e0 else None} values equal bit for bit, "
              f"largest relative difference {s['epoch0_max_relative_difference']}; first epoch with a difference {first_diff}; largest difference over all epochs {worst}")
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out + ".tmp", "w"), indent=1)
        os.replace(a.out + ".tmp", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
