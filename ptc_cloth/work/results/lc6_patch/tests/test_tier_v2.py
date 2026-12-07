"""Tests of lc6p_tier_v2.py and run_stage1_v2.sh (design 15, design.md 24e0de738d4ba95c; Coder 2026-12-01). dino_wm env, CPU; a made-up bench (it calls
lc6p_train.step_fn like the real bench and returns made-up speeds) and a made-up nvidia-smi query (scripted free values and processes); no value of a run is read.
  1. FreeSampler: samples before mark() are outside the step window; min_free_mib_steps is the window's smallest, min_free_mib_bench the whole call's; below() turns
     True once a window sample is under 2,048; this process's pid is not in other_processes, another pid is, with its largest used MiB.
  2. tier: tier 1 free 1,900 in the steps (2,500 before them) -> the bench stops early ("free below the floor", fewer step calls than asked), not fitting; tier 2 free
     2,100, peak and hours fine -> chosen; tier.json has the rule, both tiers, gpu_free with other_processes; the partial file is gone; lc6p_train.step_fn is restored.
  3. fits: free 2,100 but peak 23 GiB -> not; free 2,048 exactly -> fits; no step-window sample -> not; a gap of 5 s -> not.
  4. a bench left unfinished (partial file with "started" tier 1) -> exit 2 without --guard_stopped; with --guard_stopped 1 --guard_record FILE -> tier 1 written as
     stopped_by_guard with the file's sha256, tier 2 benched and chosen; --guard_stopped without an unfinished bench -> exit 2; an existing --out -> stop.
  5. a real OOM-like failure: the made-up bench raises torch.cuda.OutOfMemoryError in tier 1 -> "CUDA out of memory", not fitting, tier 2 chosen.
  6. run_stage1_v2.sh differs from run_stage1.sh only in the header lines, the start line and the tier call; run with a stand-in python (seed 1, tier.json, PLAN_OK and
     every arm's TRAIN_DONE in place, no tier_seed1.json): lc6p_tier_v2.py is called once with --out tier_seed1.json, lc6p_train.py tier never; the chain ends.
  7. with CUDA only (skipped on the CPU): find_gpu finds this process's GPU by its pid and smi_query reads it (free <= total, this pid listed).
  CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python -I results/lc6_patch/tests/test_tier_v2.py
"""
import difflib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[2])
TD = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR") or str(ROOT / "runs")))
os.environ["LC6P_CACHE"], os.environ["LC6P_STATS"] = str(TD / "cache"), str(TD / "stats.npz")
sys.path.insert(0, str(HERE.parent))
import torch  # noqa: E402

import lc6p_tier_v2 as V  # noqa: E402

LT = V.LT
FAILS, N = [], [0]
V.FREE_INTERVAL_S = 0.05
V.MAX_GAP_S = 0.5


def check(name, cond, detail=""):
    N[0] += 1
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)
    if not cond:
        FAILS.append(name)


class Script:
    """made-up nvidia-smi: free before the first step and during the steps, per tier (set by the made-up bench)"""

    def __init__(self):
        self.free = 30000
        self.procs = [(os.getpid(), "python", 9000), (4242, "other_user_job", 1500)]

    def query(self):
        return self.free, 24576 - self.free, 24576, list(self.procs)


SC = Script()
CALLS = []


def make_bench(plan):
    """plan: tier batch -> (free before steps, free in steps, peak GiB, real step/s, raise OOM); the bench calls step_fn n times with short sleeps"""
    def bench(b, T, n, dev, workers, kind="PT", arm="A"):
        pre, during, peak, sps, oom = plan[b]
        SC.free = pre
        time.sleep(0.25)
        calls = 0
        if oom:
            raise torch.cuda.OutOfMemoryError("made-up OOM")
        SC.free = during
        for _ in range(n):
            LT.step_fn(None, None, None, None)
            calls += 1
            time.sleep(0.02)
        CALLS.append((b, calls))
        return {"kind": kind, "arm": arm, "batch": b, "clip": T, "steps": n, "peak_gib": peak, "real_step_s": sps, "cached_step_s": sps, "loader_batch_s": 99.0,
                "finite": True, "projected_hours": LT.STEPS / sps / 3600}
    return bench


def qfor(dev):
    return {"uuid": "GPU-made-up", "found_by": "test"}, SC.query


def run_main(argv, plan):
    try:
        return V.main(argv, query_for=qfor, bench=make_bench(plan))
    except SystemExit as e:
        return e.code


def run():
    orig_step = LT.step_fn
    LT.step_fn = lambda *a, **k: None          # the made-up bench's steps do nothing
    base_step = LT.step_fn
    # 1. the sampler
    SC.free = 2500
    s = V.FreeSampler(SC.query, interval=0.05).start()
    time.sleep(0.3)
    b0 = s.below()
    s.mark()
    SC.free = 2300
    time.sleep(0.3)
    b1 = s.below()
    SC.free = 2000
    time.sleep(0.3)
    b2 = s.below()
    s.stop()
    r = s.record(time.time())
    check("FreeSampler: window starts at mark, min in steps / in the call, below() after a window sample < 2048, own pid left out",
          not b0 and not b1 and b2 and r["min_free_mib_steps"] == 2000 and r["min_free_mib_bench"] == 2000 and r["samples_steps"] < r["samples_bench"]
          and [p["pid"] for p in r["other_processes"]] == [4242] and r["other_processes"][0]["max_used_mib"] == 1500 and r["used_mib_this_process_max"] == 9000,
          f"{r['samples_steps']}/{r['samples_bench']} samples")
    # 2. tier 1 below the floor, tier 2 chosen
    out = TD / "t2" / "tier_seed0.json"
    plan = {24: (2500, 1900, 20.0, 2.0, False), 12: (2500, 2100, 15.0, 2.0, False), 8: (30000, 30000, 10.0, 2.0, False)}
    CALLS.clear()
    rc = run_main(["--out", str(out), "--steps", "40", "--device", "cpu"], plan)
    d = json.load(open(out)) if out.exists() else {}
    t = d.get("tiers", [])
    ok = rc == 0 and d.get("chosen") == {"tier": 2, "batch": 12, "clip": 13, "self_fed": 7} and len(t) == 2 and t[0].get("error") == "free below the floor"
    ok &= not t[0]["fits"] and t[1]["fits"] and t[1]["gpu_free"]["min_free_mib_steps"] == 2100 and t[1]["gpu_free"]["other_processes"][0]["pid"] == 4242
    ok &= "2048 MiB" in d.get("rule", "") and not (out.parent / (out.name + ".partial.json")).exists() and LT.step_fn is base_step
    ok &= CALLS == [(12, 40)]                  # tier 1 never finished its steps
    check("tier: tier 1 free 1,900 in the steps stops early and does not fit; tier 2 (2,100) chosen; record complete; partial gone; step_fn restored", ok,
          f"rc {rc}, calls {CALLS}")
    # 3. fits parts
    g = lambda m, n=5, gap=0.1: {"min_free_mib_steps": m, "samples_steps": n, "max_gap_s_steps": gap}  # noqa: E731
    base = {"peak_gib": 15.0, "projected_hours": 10.0}
    f1, _ = V.fits({**base, "peak_gib": 23.0, "gpu_free": g(2100)}, 24)
    f2, _ = V.fits({**base, "gpu_free": g(2048)}, 24)
    f3, _ = V.fits({**base, "gpu_free": g(None, 0, None)}, 24)
    f4, _ = V.fits({**base, "gpu_free": g(5000, 5, 5.0)}, 24)
    f5, _ = V.fits({**base, "projected_hours": 25.0, "gpu_free": g(5000)}, 24)
    check("fits: peak 23 -> no; free 2,048 -> yes; no window sample -> no; 5 s gap -> no; 25 h -> no", not f1 and f2 and not f3 and not f4 and not f5)
    # 4. an unfinished bench and the guard's stop
    out4 = TD / "t4" / "tier_seed1.json"
    part = out4.parent / (out4.name + ".partial.json")
    rule = (f"first tier with no error, peak <= {LT.MEM_MAX_GIB} GiB, PT-A projected hours <= 24.0 (design 9) and the smallest nvidia-smi free of this GPU, "
            f"read every {V.FREE_INTERVAL_S:g} s during the bench's steps, >= {V.FLOOR_MIB} MiB with no gap over {V.MAX_GAP_S:g} s (design 15)")
    LT.P.write_json(part, {"rule": rule, "tiers": [], "started": {"tier": 1, "utc": "2026-12-01T06:00:00Z"}})
    stopped = TD / "STOPPED_gpu0"
    stopped.write_text("made-up guard entry\n")
    plan4 = {12: (30000, 30000, 15.0, 2.0, False)}
    rc_a = run_main(["--out", str(out4), "--steps", "10", "--device", "cpu"], plan4)
    rc_b = run_main(["--out", str(out4), "--steps", "10", "--device", "cpu", "--guard_stopped", "1"], plan4)
    rc_c = run_main(["--out", str(out4), "--steps", "10", "--device", "cpu", "--guard_stopped", "1", "--guard_record", str(stopped)], plan4)
    d4 = json.load(open(out4)) if out4.exists() else {}
    t4 = d4.get("tiers", [])
    ok = rc_a == 2 and rc_b == 2 and rc_c == 0 and len(t4) == 2 and t4[0].get("stopped_by_guard") and t4[0]["guard_record_sha256"] == V.sha256(stopped)
    ok &= not t4[0]["fits"] and d4["chosen"]["tier"] == 2 and not part.exists()
    out5 = TD / "t5" / "tier.json"
    rc_d = run_main(["--out", str(out5), "--steps", "10", "--device", "cpu", "--guard_stopped", "1", "--guard_record", str(stopped)], plan4)
    rc_e = run_main(["--out", str(out4), "--steps", "10", "--device", "cpu"], plan4)
    check("unfinished bench: exit 2 alone; --guard_stopped needs --guard_record; with both tier 1 is stopped_by_guard (sha256) and tier 2 chosen; flag without an "
          "unfinished bench -> exit 2; existing --out -> stop", ok and rc_d == 2 and rc_e not in (0, None), f"{rc_a} {rc_b} {rc_c} {rc_d} {rc_e}")
    # 5. OOM in tier 1
    out6 = TD / "t6" / "tier.json"
    rc6 = run_main(["--out", str(out6), "--steps", "10", "--device", "cpu"], {24: (30000, 30000, 0, 1, True), 12: (30000, 30000, 15.0, 2.0, False)})
    d6 = json.load(open(out6)) if out6.exists() else {}
    check("OOM in tier 1: 'CUDA out of memory', not fitting, tier 2 chosen", rc6 == 0 and d6["tiers"][0].get("error") == "CUDA out of memory"
          and not d6["tiers"][0]["fits"] and d6["chosen"]["tier"] == 2)
    LT.step_fn = orig_step
    shell()
    # 7. on a GPU only (Hardware's card test): find_gpu finds this process's uuid and smi_query reads that GPU with this pid among its processes
    if torch.cuda.is_available():
        gpu = V.find_gpu(torch.device("cuda"))
        free, used, total, procs = V.smi_query(gpu["uuid"])
        check("GPU: find_gpu by this pid; smi_query gives free <= total and lists this pid", gpu["found_by"].startswith("this pid") and 0 <= free <= total
              and os.getpid() in [p[0] for p in procs], gpu["found_by"])
    else:
        print("skip GPU part (no CUDA)", flush=True)


def shell():
    a = (HERE.parent / "run_stage1.sh").read_text().splitlines()
    b = (HERE.parent / "run_stage1_v2.sh").read_text().splitlines()
    diff = [l for l in difflib.unified_diff(a, b, lineterm="", n=0) if l[:1] in "+-" and l[:3] not in ("+++", "---")]
    removed = [l[1:] for l in diff if l.startswith("-")]
    added = [l[1:] for l in diff if l.startswith("+")]
    ok = len(removed) == 4 and sum("lc6p_train.py tier" in l for l in removed) == 1 and sum("lc6p_tier_v2.py --out" in l for l in added) == 1
    ok &= all(l.startswith("#") or "lc6p_tier_v2.py" in l or l.startswith('echo "lc6p stage1 (v2)') for l in added)
    check("run_stage1_v2.sh differs from run_stage1.sh only in header lines, the start line and the tier call", ok, f"-{len(removed)} +{len(added)}")
    R = TD / "root"
    S1, TRD = R / "runs" / "lc6_patch" / "stage1", R / "train_runs" / "lc6_patch"
    for d in (S1, R / "runs" / "lc6_patch" / "stage0", R / "thread0-clothsize" / "repro", R / "bin"):
        d.mkdir(parents=True, exist_ok=True)
    (R / "runs" / "lc6_patch" / "stage0" / "STAGE0_DONE").write_text("x")
    (R / "thread0-clothsize" / "repro" / "env.sh").write_text("")
    LT.P.write_json(S1 / "tier.json", {"chosen": {"tier": 2, "batch": 12, "clip": 13, "self_fed": 7}})
    (S1 / "PLAN_OK").write_text("x")
    for k in ("PVA", "PVB", "PVC", "PTC", "PTA", "PTB"):
        (TRD / f"{k}_s1").mkdir(parents=True)
        (TRD / f"{k}_s1" / "TRAIN_DONE").write_text("x")
    log = TD / "calls.txt"
    py = R / "bin" / "python"
    py.write_text(f"""#!/bin/bash
[ "$1" = "-c" ] || [ "$1" = "-" ] && exec python3 "$@"
echo "$@" >> {log}
case "$1" in *lc6p_tier_v2.py) echo '{{"chosen": {{"tier": 2}}}}' > "$3" ;; esac
""")
    py.chmod(0o755)
    env = dict(os.environ, LP_ROOT=str(R), CUDA_VISIBLE_DEVICES="", PATH=f"{R / 'bin'}:{os.environ['PATH']}")
    r = subprocess.run(["bash", str(HERE.parent / "run_stage1_v2.sh"), "1"], env=env, capture_output=True, text=True, timeout=120)
    calls = log.read_text().splitlines() if log.exists() else []
    ok = r.returncode == 0 and len(calls) == 1 and "lc6p_tier_v2.py --out " + str(S1 / "tier_seed1.json") in calls[0] and (S1 / "ARMS_DONE_seed1").exists()
    ok &= not any("lc6p_train.py tier" in c for c in calls)
    check("run_stage1_v2.sh seed 1: lc6p_tier_v2.py called once for tier_seed1.json, lc6p_train.py tier never, the chain ends", ok,
          f"rc {r.returncode}, {len(calls)} calls" + ("" if ok else (r.stdout + r.stderr)[-600:]))


def main():
    try:
        run()
    finally:
        shutil.rmtree(TD, ignore_errors=True)
    print(f"{N[0] - len(FAILS)}/{N[0]} ok" + (f"; FAILED: {FAILS}" if FAILS else ""), flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
