"""cloth mid4 follow-up, Part 1: PT-C mid4 with the seed as an argument (design results/lab/design/20261207_cloth_mid4_followup/design.md, 3, 8, 13.2;
Lab 2026-12-07; Coder). dino_wm env, GPU (CPU for tests).

Native train builds the original m4_train.py command line. Explicit --c4 opts into the isolated C4 adapter in lc6p_train.py:
  train     m4_train.main with run_m4_stage1.sh's native command, seed/folder changed; C4 uses the same input swap, a PTC_C4_s<S> default folder and
            forwards --c4 [--stop_after N] without changing the total --steps schedule.
  bench     lc6p_train.bench (the passed function) with the arm and kind of the training (the passed bench command has no --arm and ran arm A: Lab
            2026-12-07). AGENTS.md 3.4's three speeds and the peak memory, throwaway weights (lc6p_train's seed 12345).
  vseed     V-seed (design 8, 13.2): a run's config.json against seed 0's (train_runs/cloth_mid4/PTC_s0/config.json): only the keys that follow from the
            seed, the time or the card may differ (seed, shared_tensors_sha256, started_utc, device, host); mid4_inputs.json the same but its utc. Prints the
            names of the keys that differ, no value. Exit 0 passed, 3 failed, 2 not run.
  check200  design 8: seed 0 run again on this card for its first log record (step 200; the full 61,170-step schedule, stopped after that record) into a new
            folder, then its config.json and the step-200 record against the passed run's: config equal but started_utc and the device's
            cuda_visible_devices / utc; the record equal (every key but the time and memory keys). Prints flags only. Exit 0 equal, 3 not, 2 not run.
usage (cwd thread0-clothsize, env sourced):
  python results/cloth_mid4/m4_train_v2.py train --seed 1 [--resume]
  python results/cloth_mid4/m4_train_v2.py bench --kind PT --arm C --batch 8 --clip 13 --steps 500 --out runs/cloth_mid4/stage1_s1/bench.json
  python results/cloth_mid4/m4_train_v2.py vseed --run train_runs/cloth_mid4/PTC_s1 --out runs/cloth_mid4/stage1_s1/v_seed.json
  python results/cloth_mid4/m4_train_v2.py check200 --out runs/cloth_mid4/check200_s0/run --report runs/cloth_mid4/check200_s0/check200.json
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m4_train as MT  # noqa: E402

ROOT = MT.ROOT
TRAIN_ROOT = Path(os.environ.get("M4_TRAIN_ROOT") or ROOT / "train_runs" / "cloth_mid4")
REF0 = TRAIN_ROOT / "PTC_s0"
SEED_KEYS = {"seed", "shared_tensors_sha256", "started_utc", "device", "host"}
VOLATILE = {"sec_per_step", "mem_available_gib", "shmem_gib", "rss_shmem_gib", "gpu_peak_gib"}


def run_dir(seed, c4=False):
    return TRAIN_ROOT / f"PTC{'_C4' if c4 else ''}_s{seed}"


def train_argv(seed, out, resume=False, c4=False, stop_after=None):
    """The native command is unchanged; C4 is an explicit opt-in, never inferred from arm C."""
    argv = ["train", "--kind", "PT", "--arm", "C", "--seed", str(seed), "--batch", "8", "--clip", "13", "--out", str(out)]
    if c4:
        argv.append("--c4")
    if stop_after is not None:
        if not c4:
            raise SystemExit("--stop_after requires --c4")
        argv += ["--stop_after", str(stop_after)]
    return argv + (["--resume"] if resume else [])


def cmd_train(a):
    use_c4, stop_after = getattr(a, "c4", False), getattr(a, "stop_after", None)
    out = Path(a.out) if a.out else run_dir(a.seed, use_c4)
    if not out.name.endswith(f"_s{a.seed}"):
        raise SystemExit(f"--out {out} must end with _s{a.seed}")
    argv = train_argv(a.seed, out, a.resume, use_c4, stop_after)
    if a.resume:
        if not (out / "last.pt").is_file() or not (out / "config.json").is_file():
            raise SystemExit("--resume requires config.json and last.pt")
        cfg = _load(out / "config.json")
        if cfg.get("c4", False) != use_c4:
            raise SystemExit("--c4 differs from saved mode; historical C is not C4")
    if not use_c4:
        return MT.main(argv)
    P, LT = MT.swap()
    # Persist the input receipt after admission and before the first update.
    rec = out / "mid4_inputs.json"
    inputs = MT.inputs_record()
    if rec.exists():
        _, bad = config_diff(_load(rec), inputs, {"utc"})
        if bad:
            raise SystemExit(f"mid4 input mismatch: {', '.join(bad)}")
    def write_input_receipt():
        if not rec.exists():
            P.write_json(rec, inputs)

    return LT.main(argv, on_admitted=write_input_receipt)


def cmd_bench(a):
    import torch
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    P, LT = MT.swap()
    res = LT.bench(a.batch, a.clip, a.steps, torch.device(a.device), a.workers, kind=a.kind, arm=a.arm)
    res["bench_of"] = "m4_train_v2.py bench (lc6p_train.bench with the training's kind and arm)"
    P.write_json(out, res)
    print(json.dumps({k: res.get(k) for k in ("kind", "arm", "batch", "clip", "steps")}), flush=True)
    return 0


def _load(p):
    return json.load(open(p))


def config_diff(a, b, allowed):
    keys = sorted(set(a) | set(b))
    diff = [k for k in keys if a.get(k, "<missing>") != b.get(k, "<missing>")]
    return diff, [k for k in diff if k not in allowed]


def cmd_vseed(a):
    run, ref = Path(a.run), Path(a.ref)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    for p in (run / "config.json", ref / "config.json", run / "mid4_inputs.json", ref / "mid4_inputs.json"):
        if not p.exists():
            print(f"V-seed: missing {p}", file=sys.stderr)
            return 2
    c, c0 = _load(run / "config.json"), _load(ref / "config.json")
    diff, bad = config_diff(c, c0, SEED_KEYS)
    i, i0 = _load(run / "mid4_inputs.json"), _load(ref / "mid4_inputs.json")
    idiff, ibad = config_diff(i, i0, {"utc"})
    seed_ok = run.name.endswith(f"_s{c.get('seed')}") and c.get("seed") != c0.get("seed")
    rec = {"check": "V-seed (design 8, 13.2)", "run": str(run), "ref": str(ref), "config_keys_differing": diff, "config_keys_not_allowed": bad,
           "allowed": sorted(SEED_KEYS), "mid4_inputs_keys_differing": idiff, "mid4_inputs_keys_not_allowed": ibad,
           "seed_in_name_and_not_ref": seed_ok, "init_differs_from_ref": "shared_tensors_sha256" in diff,
           "passed": not bad and not ibad and seed_ok and "shared_tensors_sha256" in diff}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1))
    print(f"V-seed: passed {rec['passed']}; config keys differing {diff}; not allowed {bad + ibad}", flush=True)
    return 0 if rec["passed"] else 3


def first_record(log, kind="train"):
    if not Path(log).exists():
        return None
    for line in open(log):
        line = line.strip()
        if line:
            r = json.loads(line)
            if r.get("kind") == kind:
                return r
    return None


def run_until_first_record(cmd, log, step, timeout_s, env=None):
    """start cmd in its own session; when log has a train record at >= step, stop the session (SIGTERM, then SIGKILL); returns (record, rc, how)"""
    p = subprocess.Popen(cmd, start_new_session=True, env=env)
    t0, rec = time.time(), None
    try:
        while True:
            rec = first_record(log)
            if rec is not None and rec.get("step", 0) >= step:
                how = "stopped after the record"
                break
            if p.poll() is not None:
                how = "ended by itself"
                break
            if time.time() - t0 > timeout_s:
                how = "timeout"
                break
            time.sleep(1.0)
    finally:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(60)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
    return rec, p.returncode, how


def compare_200(new_dir, ref_dir):
    c, c0 = _load(new_dir / "config.json"), _load(ref_dir / "config.json")
    for d in (c, c0):
        d["device"] = {k: v for k, v in d["device"].items() if k not in ("cuda_visible_devices", "utc")}
    cdiff, cbad = config_diff(c, c0, {"started_utc"})
    i, i0 = _load(new_dir / "mid4_inputs.json"), _load(ref_dir / "mid4_inputs.json")
    idiff, ibad = config_diff(i, i0, {"utc"})
    r, r0 = first_record(new_dir / "log.jsonl"), first_record(ref_dir / "log.jsonl")
    if r is None or r0 is None:
        return {"record_found": False, "passed": False, "config_keys_not_allowed": cbad, "mid4_inputs_keys_not_allowed": ibad}
    keys = sorted((set(r) | set(r0)) - VOLATILE)
    rdiff = [k for k in keys if r.get(k) != r0.get(k)]
    return {"record_found": True, "record_step": r0.get("step"), "record_keys_compared": keys, "record_keys_differing": rdiff,
            "config_keys_differing": cdiff, "config_keys_not_allowed": cbad, "mid4_inputs_keys_not_allowed": ibad,
            "passed": not rdiff and not cbad and not ibad}


def cmd_check200(a):
    out, ref = Path(a.out), Path(a.ref)
    rep = Path(a.report)
    if rep.exists() or out.exists():
        raise SystemExit(f"{rep} or {out} exists: never overwritten")
    if not (ref / "log.jsonl").exists():
        print(f"check200: no {ref}/log.jsonl", file=sys.stderr)
        return 2
    cmd = [sys.executable, "-I", str(HERE / "m4_train.py")] + train_argv(0, out)
    rec, rc, how = run_until_first_record(cmd, out / "log.jsonl", a.step, a.timeout)
    res = {"check": "seed 0 again, first record (design 8)", "ref": str(ref), "run": str(out), "command": cmd[2:], "how": how, "rc": rc}
    if rec is None:
        res["passed"] = False
    else:
        res.update(compare_200(out, ref))
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text(json.dumps(res, indent=1))
    print(f"check200: {how}; passed {res['passed']}; record keys differing {res.get('record_keys_differing')}; "
          f"config keys not allowed {res.get('config_keys_not_allowed')}", flush=True)
    return 0 if res["passed"] else (2 if rec is None else 3)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--out", default=None)
    t.add_argument("--resume", action="store_true")
    t.add_argument("--c4", action="store_true", help="explicit C4 candidate, not historical native C")
    t.add_argument("--stop_after", type=int, default=None, help="C4 only: stop/checkpoint at update N without changing the full schedule")
    b = sub.add_parser("bench")
    b.add_argument("--kind", required=True, choices=("PT", "PV"))
    b.add_argument("--arm", required=True, choices=("A", "B", "C"))
    b.add_argument("--batch", type=int, required=True)
    b.add_argument("--clip", type=int, required=True, choices=(13, 10))
    b.add_argument("--steps", type=int, default=500)
    b.add_argument("--out", required=True)
    b.add_argument("--device", default="cuda")
    b.add_argument("--workers", type=int, default=6)
    v = sub.add_parser("vseed")
    v.add_argument("--run", required=True)
    v.add_argument("--ref", default=str(REF0))
    v.add_argument("--out", required=True)
    c = sub.add_parser("check200")
    c.add_argument("--out", required=True)
    c.add_argument("--report", required=True)
    c.add_argument("--ref", default=str(REF0))
    c.add_argument("--step", type=int, default=200)
    c.add_argument("--timeout", type=float, default=3600)
    a = ap.parse_args(argv)
    return {"train": cmd_train, "bench": cmd_bench, "vseed": cmd_vseed, "check200": cmd_check200}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
