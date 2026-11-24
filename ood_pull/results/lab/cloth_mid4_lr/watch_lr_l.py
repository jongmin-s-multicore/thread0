"""Live check of VS2 (the learning rate) of a training run with the learning rate lowered (design 20261119_cloth_mid4_lr_schedule, 9.1 VS2; Coder 2026-11-19). Standard library only.
Every epoch record (epoch 1 and later) of the jsonl log of the run must have lr_predictor and lr_action_encoder: the config value for the epochs before --drop_epoch (--base_file: lr_base.json made by lr_base.py,
predictor_lr and action_encoder_lr) and the config value times --factor from --drop_epoch on, relative difference at most 1e-12, one param group each. The first record that does not is the finding: the watcher writes
--stop_file (json: the rule, the epoch, the values read and the values expected), stops the training process --pid (SIGTERM, SIGKILL after 20 s) and ends with rc 3 (design: "그 seed 의 학습을 멈추고 Lab 에게 알린다").
It polls every --poll_s seconds, looks once more when the process has ended, and writes --summary_file (the epochs checked and the first failure). rc 0 when every record it saw is right.
Two seeds in one process (run_train_lr_pair.sh) have one watcher each on the same --pid: a stop of one seed stops both.
usage: watch_lr_l.py --log <jsonl> --run <name> --pid <pid> --base_file <lr_base.json> --drop_epoch 16 --factor 0.1 [--poll_s 30] [--stop_file <path>] [--summary_file <json>] [--once]
"""
import argparse
import json
import os
import signal
import sys
import time

REL = 1e-12


def read_jsonl(path):
    out = []
    if path and os.path.exists(path):
        for line in open(path):
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def expected(base, epoch, drop_epoch, factor):
    f = factor if (drop_epoch and epoch >= drop_epoch) else None
    p, a = base["predictor_lr"], base["action_encoder_lr"]
    return ([p * f] if f is not None else [p]), ([a * f] if f is not None else [a])


def rel_ok(got, exp):
    return bool(isinstance(got, list) and len(got) == len(exp) and all(isinstance(g, (int, float)) and abs(g - e) <= REL * abs(e) for g, e in zip(got, exp)))


def alive(pid):
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def stop(pid):
    if pid <= 0:
        return
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    for _ in range(20):
        time.sleep(1)
        if not alive(pid):
            return
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--log", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--pid", type=int, default=0)
    ap.add_argument("--base_file", required=True)
    ap.add_argument("--drop_epoch", type=int, required=True)
    ap.add_argument("--factor", type=float, required=True)
    ap.add_argument("--poll_s", type=float, default=30.0)
    ap.add_argument("--stop_file", default=None)
    ap.add_argument("--summary_file", default=None)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    base = json.load(open(a.base_file))
    checked, bad = {}, None
    while True:
        gone = not alive(a.pid)  # read the process state first, then the log: a record written just before the end is still seen
        for r in read_jsonl(a.log):
            e = r.get("epoch")
            if not isinstance(e, int) or e < 1 or e in checked:
                continue
            ep, ea = expected(base, e, a.drop_epoch, a.factor)
            got_p, got_a = r.get("lr_predictor"), r.get("lr_action_encoder")
            ok = bool(rel_ok(got_p, ep) and rel_ok(got_a, ea))
            checked[e] = {"lr_predictor": got_p, "lr_action_encoder": got_a, "expected_predictor": ep, "expected_action_encoder": ea, "ok": ok}
            print(f"[{time.strftime('%FT%TZ', time.gmtime())}] {a.run} epoch {e}: lr_predictor {got_p} lr_action_encoder {got_a} {'ok' if ok else 'NOT AS EXPECTED ' + str((ep, ea))}", flush=True)
            if not ok:
                bad = {"epoch": e, **checked[e]}
                break
        if bad:
            rec = {"rule": "VS2 learning rate: lr_predictor and lr_action_encoder of an epoch record are the config values (epochs before the drop) or the config values times the factor (from the drop epoch on)", "run": a.run,
                   "drop_epoch": a.drop_epoch, "factor": a.factor, "base": base, "first_failure": bad, "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            if a.stop_file:
                json.dump(rec, open(a.stop_file, "w"), indent=1)
            stop(a.pid)
            break
        if gone or a.once:
            break
        time.sleep(a.poll_s)
    summ = {"run": a.run, "log": a.log, "epochs_checked": sorted(checked), "n_checked": len(checked), "all_ok": bool(checked and all(v["ok"] for v in checked.values()) and not bad), "first_failure": bad,
            "drop_epoch": a.drop_epoch, "factor": a.factor, "base_file": a.base_file, "ended_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if a.summary_file:
        json.dump(summ, open(a.summary_file + ".tmp", "w"), indent=1)
        os.replace(a.summary_file + ".tmp", a.summary_file)
    print(f"watch_lr_l: {a.run}: {len(checked)} epochs checked, {'a record is not as expected: stopped' if bad else 'all as expected'}", flush=True)
    return 3 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
