"""Stop conditions of Stage 1 (design 20261112_cloth_multisize, section 10, table of stop conditions) for the mid4 training (Coder, 2026-11-12). Standard library only.
It reads the per-model logs <out_dir>/*.jsonl of repro/colab/predictor_multi.py while the training runs and stops the training process when
  V5     the epoch-0 validation loss (val_z_visual_loss) of a seed differs from the reference run of the same seed by more than 1e-4 relative
         (references: seed 1 2.964104, seed 2 2.958259 = the runs of the existing mixed arms; the log also holds the relative difference against 1e-5, which applies to the
         same GPU type as the reference run (note of the epoch-0 record: "seed 1 on cuda:0"); the stop uses 1e-4 so that a different GPU type does not stop a good run)
  speed  after --after_min minutes the latest epoch speed (epoch_it_per_s) of a seed is below --min_it_per_s (design: 8 step/s after 10 minutes)
On a violation: <stop_file> gets a json (reason, values, UTC time), the process gets SIGTERM and, after 30 s, SIGKILL; the exit code is 3.
The watcher ends with exit code 0 when the process ends by itself. It never touches another process.

usage: watch_train.py <out_dir> --pid <pid> [--expected 1:2.964104,2:2.958259] [--min_it_per_s 8] [--after_min 10] [--poll_s 30] [--stop_file <path>] [--once]
  --once   look at the logs once, print the summary and return 0 or 3 without stopping anything (a check of the rules on an existing log)
"""
import argparse
import glob
import json
import os
import re
import signal
import sys
import time


def records(out_dir):
    """{seed: [records]} of every <model>_s<seed>.jsonl in the folder (lines that are not complete json are skipped)"""
    out = {}
    for f in sorted(glob.glob(os.path.join(out_dir, "*.jsonl"))):
        m = re.search(r"_s(\d+)\.jsonl$", f)
        if not m:
            continue
        recs = []
        for line in open(f):
            try:
                recs.append(json.loads(line))
            except ValueError:
                pass
        out[int(m.group(1))] = recs
    return out


def evaluate(out_dir, expected, min_ips, after_s, started):
    """-> (violations, summary)"""
    viol, summary = [], {"seeds": {}}
    for seed, recs in records(out_dir).items():
        s = summary["seeds"][seed] = {"records": len(recs)}
        e0 = [r for r in recs if r.get("epoch") == 0 and "val_z_visual_loss" in r]
        if e0 and seed in expected:
            rel = abs(e0[0]["val_z_visual_loss"] - expected[seed]) / expected[seed]
            s["v5"] = {"val_z_visual_loss": e0[0]["val_z_visual_loss"], "expected": expected[seed], "relative_difference": rel, "within_1e-5": rel <= 1e-5, "within_1e-4": rel <= 1e-4, "note": e0[0].get("note")}
            if rel > 1e-4:
                viol.append({"rule": "V5", "seed": seed, **s["v5"]})
        sp = [r for r in recs if "epoch_it_per_s" in r]
        if sp:
            s["latest_epoch_it_per_s"] = sp[-1]["epoch_it_per_s"]
            s["latest_epoch"] = sp[-1]["epoch"]
            if time.time() - started >= after_s and sp[-1]["epoch_it_per_s"] < min_ips:
                viol.append({"rule": "speed", "seed": seed, "epoch_it_per_s": sp[-1]["epoch_it_per_s"], "minimum": min_ips, "after_s": after_s})
    summary["violations"] = viol
    return viol, summary


def alive(pid):
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
        return "Z" not in open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[0]
    except OSError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--pid", type=int, default=0)
    ap.add_argument("--expected", default="1:2.964104,2:2.958259")
    ap.add_argument("--min_it_per_s", type=float, default=8.0)
    ap.add_argument("--after_min", type=float, default=10.0)
    ap.add_argument("--poll_s", type=float, default=30.0)
    ap.add_argument("--stop_file", default=None)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    expected = {int(k): float(v) for k, v in (x.split(":") for x in a.expected.split(","))}
    started = time.time() if not a.once else 0.0
    if a.once:
        viol, summary = evaluate(a.out_dir, expected, a.min_it_per_s, a.after_min * 60, started)
        print(json.dumps(summary, indent=1))
        sys.exit(3 if viol else 0)
    while alive(a.pid):
        viol, summary = evaluate(a.out_dir, expected, a.min_it_per_s, a.after_min * 60, started)
        if viol:
            if a.stop_file:
                with open(a.stop_file, "w") as f:
                    json.dump({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "pid": a.pid, "violations": viol, "summary": summary}, f, indent=1)
            print(f"watch_train: stop condition {viol[0]['rule']} for seed {viol[0]['seed']}: {viol[0]}", flush=True)
            os.kill(a.pid, signal.SIGTERM)
            for _ in range(30):
                time.sleep(1)
                if not alive(a.pid):
                    break
            else:
                os.kill(a.pid, signal.SIGKILL)
            sys.exit(3)
        time.sleep(a.poll_s)
    sys.exit(0)


if __name__ == "__main__":
    main()
