"""Stop conditions and notes of the mid4 seed 0 and 3 training (design 20261112_cloth_mid4_seeds03, 9.1 and section 10; request CB1). Standard library only.
A new file: watch_train.py of the first mid4 training (Stage 1, seeds 1 and 2) is not changed. It reads the logs <out_dir>/*_s<seed>.jsonl of repro/colab/predictor_multi.py while the
training runs, for the seed given by --only_seed (the watcher of the second seed must not read the first seed's log).
  speed  STOP   after --after_min minutes the latest epoch speed (epoch_it_per_s) of the seed is below --min_it_per_s (design: 8 step/s after 10 minutes)
  VB3    STOP   (--vb3 <seed>:<v>,<v>,... --vb3_tol 1e-3 --vb3_mode abs|rel --vb3_action stop|note) the epoch-0 validation loss (val_z_visual_loss) of the seed is within vb3_tol of one of the
                listed losses (seeds that were trained before, 2.979112, 2.964104, 2.958259): then the seed was not applied. abs: |difference| <= tol, rel: |difference| / reference <= tol.
                The design text of 2026-11-12 17:20:34 UTC says the 1e-3 is a relative difference: the default is rel. --vb3_action note writes the result and the file NOTIFY_LAB_VB3 and does not stop.
  VB2b   NOTE   (--vb2b <seed>:<reference>) the relative difference of the epoch-0 loss of the seed from the reference (seed 0: 2.979112, the reference run was on a Colab L4);
                above --vb2b_tol (1e-4) the file NOTIFY_LAB_VB2b is written (once) and the training goes on: the design says "값만 적고 넘으면 Lab 에게 알린다".
On a stop: <stop_file> gets a json (reason, values, UTC time), the process gets SIGTERM and, after 30 s, SIGKILL; the exit code is 3. The watcher ends with exit code 0 when the process ends
by itself. It never touches another process. Every poll rewrites --summary_file (json): the epoch-0 loss, the VB2b and VB3 values, the latest speed.

usage: watch_train_b.py <out_dir> --only_seed S --pid <pid> [--vb2b 0:2.979112] [--vb3 3:2.979112,2.964104,2.958259] [--vb3_tol 1e-3] [--vb3_mode rel] [--vb3_action stop]
         [--vb2b_tol 1e-4] [--min_it_per_s 8] [--after_min 10] [--poll_s 30] [--stop_file <path>] [--notify_dir <dir>] [--summary_file <path>] [--once]
  --once   look at the logs once, print the summary (and write --summary_file) and return 0, or 3 when a stop rule is violated, without stopping anything
"""
import argparse
import glob
import json
import os
import re
import signal
import sys
import time


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def records(out_dir, seed):
    """[records] of <model>_s<seed>.jsonl in the folder (lines that are not complete json are skipped)"""
    out = []
    for f in sorted(glob.glob(os.path.join(out_dir, "*.jsonl"))):
        m = re.search(r"_s(\d+)\.jsonl$", f)
        if m and int(m.group(1)) == seed:
            for line in open(f):
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    return out


def refs(spec):
    """"3:2.979112,2.964104" -> {3: [2.979112, 2.964104]}; "0:2.979112" -> {0: [2.979112]}"""
    out = {}
    for part in [p for p in (spec or "").split(";") if p.strip()]:
        k, _, v = part.partition(":")
        out[int(k)] = [float(x) for x in v.split(",") if x.strip()]
    return out


def evaluate(a, vb2b, vb3, started):
    """-> (stop violations, summary)"""
    recs = records(a.out_dir, a.only_seed)
    s = {"seed": a.only_seed, "utc": utc(), "records": len(recs), "epoch0": None, "vb2b": None, "vb3": None, "speed": None}
    viol = []
    e0 = [r for r in recs if r.get("epoch") == 0 and "val_z_visual_loss" in r]
    if e0:
        v = e0[0]["val_z_visual_loss"]
        s["epoch0"] = {"val_z_visual_loss": v, "note": e0[0].get("note")}
        if a.only_seed in vb2b:
            ref = vb2b[a.only_seed][0]
            rel = abs(v - ref) / ref
            s["vb2b"] = {"reference": ref, "relative_difference": rel, "above_tolerance": rel > a.vb2b_tol, "tolerance": a.vb2b_tol, "note": "the reference run of seed 0 was trained on a Colab L4"}
        if a.only_seed in vb3:
            rows = [{"reference": r, "abs_difference": abs(v - r), "relative_difference": abs(v - r) / r} for r in vb3[a.only_seed]]
            close = [x for x in rows if (x["abs_difference"] if a.vb3_mode == "abs" else x["relative_difference"]) <= a.vb3_tol]
            s["vb3"] = {"compared_with": rows, "tolerance": a.vb3_tol, "mode": a.vb3_mode, "action": a.vb3_action, "within_tolerance_of": [x["reference"] for x in close], "seed_applied_by_this_check": not close}
            if close and a.vb3_action == "stop":
                viol.append({"rule": "VB3", "seed": a.only_seed, "val_z_visual_loss": v, "within_tolerance_of": [x["reference"] for x in close], "tolerance": a.vb3_tol, "mode": a.vb3_mode})
    sp = [r for r in recs if "epoch_it_per_s" in r]
    if sp:
        s["speed"] = {"latest_epoch": sp[-1]["epoch"], "latest_epoch_it_per_s": sp[-1]["epoch_it_per_s"], "minimum": a.min_it_per_s, "after_s": a.after_min * 60}
        if time.time() - started >= a.after_min * 60 and sp[-1]["epoch_it_per_s"] < a.min_it_per_s:
            viol.append({"rule": "speed", "seed": a.only_seed, "epoch_it_per_s": sp[-1]["epoch_it_per_s"], "minimum": a.min_it_per_s, "after_s": a.after_min * 60})
    s["stop_violations"] = viol
    return viol, s


def notify(a, s):
    """the files that tell Lab: NOTIFY_LAB_VB2b (the epoch-0 loss of seed 0 is off by more than the tolerance) and NOTIFY_LAB_VB3 (VB3 with the action note)"""
    nd = a.notify_dir or os.path.dirname(a.summary_file or a.stop_file or "") or "."
    if s.get("vb2b") and s["vb2b"]["above_tolerance"]:
        p = os.path.join(nd, "NOTIFY_LAB_VB2b")
        if not os.path.exists(p):
            json.dump({"utc": utc(), "seed": a.only_seed, **s["vb2b"], "epoch0": s["epoch0"], "text": "VB2b: the epoch-0 loss differs from the reference by more than the tolerance; the training goes on"}, open(p, "w"), indent=1)
    if s.get("vb3") and not s["vb3"]["seed_applied_by_this_check"] and a.vb3_action == "note":
        p = os.path.join(nd, "NOTIFY_LAB_VB3")
        if not os.path.exists(p):
            json.dump({"utc": utc(), "seed": a.only_seed, **s["vb3"], "epoch0": s["epoch0"], "text": "VB3: the epoch-0 loss is within the tolerance of an earlier seed (action note: the training goes on)"}, open(p, "w"), indent=1)


def write_summary(a, s):
    if a.summary_file:
        tmp = a.summary_file + ".tmp"
        json.dump(s, open(tmp, "w"), indent=1)
        os.replace(tmp, a.summary_file)


def alive(pid):
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
        return "Z" not in open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[0]
    except OSError:
        return False


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out_dir")
    ap.add_argument("--only_seed", type=int, required=True)
    ap.add_argument("--pid", type=int, default=0)
    ap.add_argument("--vb2b", default="", help="seed:reference, e.g. 0:2.979112")
    ap.add_argument("--vb2b_tol", type=float, default=1e-4)
    ap.add_argument("--vb3", default="", help="seed:v,v,..., e.g. 3:2.979112,2.964104,2.958259")
    ap.add_argument("--vb3_tol", type=float, default=1e-3)
    ap.add_argument("--vb3_mode", choices=("abs", "rel"), default="rel")
    ap.add_argument("--vb3_action", choices=("stop", "note"), default="stop")
    ap.add_argument("--min_it_per_s", type=float, default=8.0)
    ap.add_argument("--after_min", type=float, default=10.0)
    ap.add_argument("--poll_s", type=float, default=30.0)
    ap.add_argument("--stop_file", default=None)
    ap.add_argument("--notify_dir", default=None)
    ap.add_argument("--summary_file", default=None)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args(argv)
    vb2b, vb3 = refs(a.vb2b.replace(",", ";") if a.vb2b else ""), refs(a.vb3)
    started = time.time() if not a.once else 0.0
    if a.once:
        viol, s = evaluate(a, vb2b, vb3, started)
        notify(a, s)
        write_summary(a, s)
        print(json.dumps(s, indent=1))
        return 3 if viol else 0
    while alive(a.pid):
        viol, s = evaluate(a, vb2b, vb3, started)
        notify(a, s)
        write_summary(a, s)
        if viol:
            if a.stop_file:
                with open(a.stop_file, "w") as f:
                    json.dump({"utc": utc(), "pid": a.pid, "violations": viol, "summary": s}, f, indent=1)
            print(f"watch_train_b: stop condition {viol[0]['rule']} for seed {viol[0]['seed']}: {viol[0]}", flush=True)
            os.kill(a.pid, signal.SIGTERM)
            for _ in range(30):
                time.sleep(1)
                if not alive(a.pid):
                    break
            else:
                os.kill(a.pid, signal.SIGKILL)
            return 3
        time.sleep(a.poll_s)
    _, s = evaluate(a, vb2b, vb3, started)  # a last look when the process has ended: the summary of the finished training
    notify(a, s)
    write_summary(a, s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
