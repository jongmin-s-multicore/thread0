"""Check (d): first 50 steps against last 50 steps of a short run, from log.jsonl of train_lehami.py.

  python -I results/lehami_phyworld/summarize_smoke.py <run dir> [<run dir> ...] [--window 50]

Each train record of log.jsonl is the mean over its last --log-every steps. The first window is the records with step <= 50,
the last window the records with step > last - 50 (--log-every must divide 50, e.g. 25 or 50). Prints loss, the q term (pos),
the p term (mom), SIGReg and grad norm, whether every logged value is finite, and whether the loss and the q term fall.
Exit code 1 when a value is not finite or the loss or the q term does not fall.
"""
import argparse
import json
import math
import sys
from pathlib import Path

KEYS = ("loss", "pos_loss", "mom_loss", "sigreg_loss", "grad_norm")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--window", type=int, default=50)
    a = ap.parse_args()
    bad = False
    print("| run | steps | finite | " + " | ".join(KEYS) + " |")
    print("|---|---:|---|" + "---|" * len(KEYS))
    for run in a.runs:
        recs = [json.loads(line) for line in open(Path(run) / "log.jsonl")]
        tr = [r for r in recs if r["kind"] == "train"]
        last = tr[-1]["step"]
        first = [r for r in tr if r["step"] <= a.window]
        tail = [r for r in tr if r["step"] > last - a.window]
        finite = all(math.isfinite(r[k]) for r in tr for k in KEYS)
        mean = lambda rs, k: sum(r[k] for r in rs) / len(rs)  # noqa: E731
        cells = [f"{mean(first, k):.3f} -> {mean(tail, k):.3f}" for k in KEYS]
        falls = mean(tail, "loss") < mean(first, "loss") and mean(tail, "pos_loss") < mean(first, "pos_loss")
        bad |= not finite or not falls
        print(f"| {Path(run).name} | {last} | {finite} | " + " | ".join(cells) + f" |{'' if falls else ' NOT FALLING'}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
