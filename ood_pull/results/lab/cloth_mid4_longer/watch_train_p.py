"""Stop conditions and notes of the 30-epoch trainings (design 20261118_cloth_mid4_longer, 9.1 VL1 and section 10; request CL1, CL1b). Standard library only.
watch_train_p.py is watch_train_l.py (not changed) with ONE addition for the two-seed training of run_train_pair.sh (Coder 2026-11-18, request of Hardware and Engineer): --gpu_file <json> (the file that the chain
writes before the start: cuda device, GPU index, name, uuid, memory, driver of the GPU of this seed). Its content is the "gpu" entry of every summary (--summary_file), so that the record of a seed says which
GPU kind trained it. One watcher per seed, both watch the same --pid; a stop rule of one seed stops the process (both seeds).
A new file: watch_train_b.py of test B is not changed (that one reads <out>/*_s<seed>.jsonl, which cannot tell mid4_s1 from all9_s1: this one reads the one log of the run, --log).
It reads the log <out>/<model>_<tag>_s<seed>.jsonl of repro/colab/predictor_multi.py while the training runs.
  VL1    (--vl1 <reference> --vl1_tol 1e-4 --vl1_action stop|note) the epoch-0 validation loss (val_z_visual_loss) of the run against the value of the original run of the same seed (relative
         difference). Above the tolerance: the file NOTIFY_LAB_VL1 is written (once), and with the action stop (the design: "그 seed 의 학습을 멈추고 Lab 에게 알린다", the default) the run is stopped.
         --vl1_ref_jsonl <log of the original run>: every validation loss of its epoch-0 record (val_z_loss and the nine val_<size>_test_z_visual_loss) against the same keys of this run: written to the
         summary as validation_losses_epoch0 (relative differences, the largest, and whether every one is within the tolerance). These are NOT stop conditions: they say whether the validation set
         (and the initial weights) are the ones of the original run (the same seed, the same nine test splits, --val_max 20, the base split's 200 validation episodes).
  speed  STOP   after --after_min minutes the latest epoch speed (epoch_it_per_s) is below --min_it_per_s (test B: 8 step/s after 10 minutes)
On a stop: <stop_file> gets a json (reason, values, UTC time), the process gets SIGTERM and, after 30 s, SIGKILL; the exit code is 3. The watcher ends with exit code 0 when the process ends by itself.
It never touches another process. Every poll rewrites --summary_file (json): run, epoch-0 loss, VL1 values, the validation-loss comparison, the latest speed and epoch.

usage: watch_train_l.py --log <jsonl> --run <name> --pid <pid> [--vl1 2.979112507906827] [--vl1_tol 1e-4] [--vl1_action stop] [--vl1_ref_jsonl <jsonl>] [--min_it_per_s 8] [--after_min 10]
         [--poll_s 30] [--stop_file <path>] [--notify_dir <dir>] [--summary_file <path>] [--gpu_file <json>] [--once]
  --once   look at the log once, print the summary (and write --summary_file) and return 0, or 3 when a stop rule is violated, without stopping anything
"""
import argparse
import json
import os
import signal
import sys
import time


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def gpu_info(path):
    """the content of --gpu_file (None when there is none or it cannot be read)"""
    try:
        return json.load(open(path)) if path else None
    except (OSError, ValueError):
        return None


def records(path):
    """[records] of a jsonl log (a missing file is an empty log; lines that are not complete json are skipped)"""
    out = []
    if path and os.path.exists(path):
        for line in open(path):
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def epoch0(recs):
    e0 = [r for r in recs if r.get("epoch") == 0 and "val_z_visual_loss" in r]
    return e0[0] if e0 else None


def val_keys(rec):
    return {k: v for k, v in rec.items() if k.startswith("val_") and isinstance(v, (int, float))}


def evaluate(a, started):
    """-> (stop violations, summary)"""
    recs = records(a.log)
    s = {"run": a.run, "log": a.log, "utc": utc(), "records": len(recs), "epoch0": None, "vl1": None, "validation_losses_epoch0": None, "speed": None, "latest_epoch": None, "gpu": gpu_info(a.gpu_file)}
    viol = []
    e0 = epoch0(recs)
    if e0:
        v = e0["val_z_visual_loss"]
        s["epoch0"] = {"val_z_visual_loss": v, "note": e0.get("note")}
        if a.vl1 is not None:
            rel = abs(v - a.vl1) / a.vl1
            s["vl1"] = {"reference": a.vl1, "relative_difference": rel, "above_tolerance": rel > a.vl1_tol, "tolerance": a.vl1_tol, "action": a.vl1_action}
            if rel > a.vl1_tol and a.vl1_action == "stop":
                viol.append({"rule": "VL1", "run": a.run, "val_z_visual_loss": v, "reference": a.vl1, "relative_difference": rel, "tolerance": a.vl1_tol})
        if a.vl1_ref_jsonl:
            ref = epoch0(records(a.vl1_ref_jsonl))
            if ref:
                mine, theirs = val_keys(e0), val_keys(ref)
                rows = {k: {"this_run": mine[k], "reference_run": theirs[k], "relative_difference": abs(mine[k] - theirs[k]) / abs(theirs[k])} for k in sorted(mine) if k in theirs}
                worst = max((r["relative_difference"] for r in rows.values()), default=None)
                s["validation_losses_epoch0"] = {"reference_log": a.vl1_ref_jsonl, "keys_compared": len(rows), "keys_only_in_one_log": sorted(set(mine) ^ set(theirs)), "largest_relative_difference": worst,
                                                 "all_within_tolerance": bool(rows and worst is not None and worst <= a.vl1_tol and set(mine) == set(theirs)), "tolerance": a.vl1_tol, "values": rows}
    sp = [r for r in recs if "epoch_it_per_s" in r]
    if recs:
        s["latest_epoch"] = max((r["epoch"] for r in recs if "epoch" in r), default=None)
    if sp:
        s["speed"] = {"latest_epoch": sp[-1]["epoch"], "latest_epoch_it_per_s": sp[-1]["epoch_it_per_s"], "minimum": a.min_it_per_s, "after_s": a.after_min * 60}
        if time.time() - started >= a.after_min * 60 and sp[-1]["epoch_it_per_s"] < a.min_it_per_s:
            viol.append({"rule": "speed", "run": a.run, "epoch_it_per_s": sp[-1]["epoch_it_per_s"], "minimum": a.min_it_per_s, "after_s": a.after_min * 60})
    s["stop_violations"] = viol
    return viol, s


def notify(a, s):
    """NOTIFY_LAB_VL1: the epoch-0 loss differs from the original run of the seed by more than the tolerance (written once, also with the action note)"""
    nd = a.notify_dir or os.path.dirname(a.summary_file or a.stop_file or "") or "."
    if s.get("vl1") and s["vl1"]["above_tolerance"]:
        p = os.path.join(nd, f"NOTIFY_LAB_VL1_{a.run}")
        if not os.path.exists(p):
            json.dump({"utc": utc(), "run": a.run, **s["vl1"], "epoch0": s["epoch0"], "validation_losses_epoch0": s["validation_losses_epoch0"],
                       "text": "VL1: the epoch-0 validation loss differs from the original run of the seed by more than the tolerance" + ("; the training was stopped" if a.vl1_action == "stop" else "; the training goes on")},
                      open(p, "w"), indent=1)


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
    ap.add_argument("--log", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--pid", type=int, default=0)
    ap.add_argument("--vl1", type=float, default=None, help="reference epoch-0 val_z_visual_loss of the original run of this seed")
    ap.add_argument("--vl1_tol", type=float, default=1e-4)
    ap.add_argument("--vl1_action", choices=("stop", "note"), default="stop")
    ap.add_argument("--vl1_ref_jsonl", default=None)
    ap.add_argument("--min_it_per_s", type=float, default=8.0)
    ap.add_argument("--after_min", type=float, default=10.0)
    ap.add_argument("--poll_s", type=float, default=30.0)
    ap.add_argument("--stop_file", default=None)
    ap.add_argument("--notify_dir", default=None)
    ap.add_argument("--summary_file", default=None)
    ap.add_argument("--gpu_file", default=None, help="json file with the GPU of this seed (written by run_train_pair.sh); copied into the summary as \"gpu\"")
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args(argv)
    started = time.time() if not a.once else 0.0
    if a.once:
        viol, s = evaluate(a, started)
        notify(a, s)
        write_summary(a, s)
        print(json.dumps(s, indent=1))
        return 3 if viol else 0
    while alive(a.pid):
        viol, s = evaluate(a, started)
        notify(a, s)
        write_summary(a, s)
        if viol:
            if a.stop_file:
                with open(a.stop_file, "w") as f:
                    json.dump({"utc": utc(), "pid": a.pid, "run": a.run, "violations": viol, "summary": s}, f, indent=1)
            print(f"watch_train_l: stop condition {viol[0]['rule']} for {a.run}: {viol[0]}", flush=True)
            os.kill(a.pid, signal.SIGTERM)
            for _ in range(30):
                time.sleep(1)
                if not alive(a.pid):
                    break
            else:
                os.kill(a.pid, signal.SIGKILL)
            return 3
        time.sleep(a.poll_s)
    _, s = evaluate(a, started)  # a last look when the process has ended: the summary of the finished training
    notify(a, s)
    write_summary(a, s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
