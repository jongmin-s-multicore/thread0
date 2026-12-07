"""Tests of lc6p_tier_v3.py and run_stage1_v3.sh (design 15; Engineer T1-T7 and the T3 note on v2; Lab's not-judged rule; Coder 2026-12-01). dino_wm env, CPU.
Made-up children (a small script that sets the made-up nvidia-smi values, then writes the child json, an OOM json, or kills itself) and a made-up nvidia-smi query;
no value of a run is read.
  1. child_main (bench1) with a made-up bench that calls lc6p_train.step_fn: the json has the bench, first_step_t inside the call, end_t, the uuid; step_fn restored;
     a made-up CUDA OOM -> error "oom".
  2. T7 (a): tier 1 free 1,900 in the steps (2,500 before) with peak and hours fine -> not fitting, reasons [free]; tier 2 (2,100) chosen; tiers 3, 4 not benched;
     the samples (epoch s, free, used) are kept; the step-window minimum recomputed from them = min_free_mib_steps (Engineer's T3 note); the child's own pid is not
     in other_processes.
  3. T7 (b): tier 1 OOM -> reasons [oom], tier 2 benched and chosen; a child killed from outside (SIGKILL, no other process) -> "child ended", not fitting, tier 2 chosen.
  4. T7 (c): no free sample (every query fails) -> free_record for all four tiers, nothing chosen, exit 3, the file written with chosen null.
  5. peak 23 GiB -> [mem]; 25 h -> [hours]; free exactly 2,048 -> fits.
  6. another process on the card while a tier does not fit -> exit 4, no tier file, a not_judged record; another process while the tier fits -> chosen, listed.
  7. --all_tiers benches all four and chooses the lowest-numbered fitting tier; --start_tier 2 without --earlier -> exit 2; with it -> tier 2 first, earlier sha256.
  8. a child whose uuid is not the card's -> exit 2, nothing written; on_term kills the running child's process group.
  9. run_stage1_v3.sh differs from run_stage1.sh only in header lines, the start line, the tier call and the LC6P_TIER_ONLY line; with a stand-in python:
     seed 0 with LC6P_TIER_ONLY=1 calls lc6p_tier_v3.py once and ends (exit 0, nothing else called); seed 1 with the tier and arms in place ends with ARMS_DONE.
 10. with CUDA only: card_uuid() (CUDA_VISIBLE_DEVICES through nvidia-smi -i) = this process's uuid by pid after CUDA starts.
  CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python -I results/lc6_patch/tests/test_tier_v3.py
"""
import difflib
import json
import os
import shutil
import signal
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

import lc6p_tier_v3 as V  # noqa: E402

LT = V.LT
V.FREE_INTERVAL_S = 0.05
V.MAX_GAP_S = 0.5
FAILS, N = [], [0]
UUID = "GPU-made-up"
CTRL = TD / "ctrl.json"
IDLE = {"free": 30000, "procs": []}

FAKE_CHILD = r'''
import json, os, signal, sys, time
spec, out, ctrl = json.loads(sys.argv[1]), sys.argv[2], sys.argv[3]
def put(free, procs):
    open(ctrl + ".tmp", "w").write(json.dumps({"free": free, "procs": procs})); os.replace(ctrl + ".tmp", ctrl)
put(spec["pre"], spec.get("procs", []))
time.sleep(0.3)
t1 = time.time()
put(spec["during"], spec.get("procs", []) + [[os.getpid(), "python", 9000]])
time.sleep(0.6)
if spec["mode"] == "kill":
    os.kill(os.getpid(), signal.SIGKILL)
t2 = time.time()
put(30000, [])
if spec["mode"] == "oom":
    rec = {"pid": os.getpid(), "child_uuid": spec["uuid"], "error": "oom", "detail": "made-up", "first_step_t": t1, "end_t": t2}
else:
    rec = {"pid": os.getpid(), "child_uuid": spec["uuid"], "first_step_t": t1, "end_t": t2,
           "bench": {"peak_gib": spec["peak"], "real_step_s": spec["sps"], "cached_step_s": spec["sps"], "loader_batch_s": 99.0, "finite": True, "steps": 100,
                     "projected_hours": 61170 / spec["sps"] / 3600}}
json.dump(rec, open(out, "w"))
'''
(TD / "fake_child.py").write_text(FAKE_CHILD)


def check(name, cond, detail=""):
    N[0] += 1
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)
    if not cond:
        FAILS.append(name)


def query():
    d = json.load(open(CTRL))
    return d["free"], 24576 - d["free"], 24576, [tuple(p) for p in d["procs"]]


def failing_query():
    raise RuntimeError("made-up nvidia-smi failure")


def spec(pre=30000, during=30000, peak=15.0, sps=2.0, mode="ok", procs=(), uuid=UUID):
    return {"pre": pre, "during": during, "peak": peak, "sps": sps, "mode": mode, "procs": [list(p) for p in procs], "uuid": uuid}


def run_main(argv, plan, q=query):
    """plan: batch -> spec (tiers by batch and clip: (24,13) (12,13) (8,13) (8,10) -> keys 24, 12, 8, 'b8c10')"""
    LT.P.write_json(CTRL, IDLE)

    def child_cmd(b, T, a, out):
        key = "b8c10" if T == 10 else b
        return [sys.executable, "-I", str(TD / "fake_child.py"), json.dumps(plan.get(key, spec())), str(out), str(CTRL)]
    try:
        return V.main(argv, gpu_query=lambda: ({"uuid": UUID, "found_by": "test"}, q), child_cmd=child_cmd)
    except SystemExit as e:
        return e.code


def load(p):
    return json.load(open(p)) if Path(p).exists() else {}


def run():
    # 1. the child
    orig = LT.step_fn
    LT.step_fn = lambda *a, **k: None

    def fb(b, T, n, dev, w):
        time.sleep(0.05)
        for _ in range(3):
            LT.step_fn(None)
        return {"peak_gib": 1.0, "real_step_s": 3.0, "projected_hours": 5.0}

    def oom(b, T, n, dev, w):
        LT.step_fn(None)
        raise torch.cuda.OutOfMemoryError("made-up")
    base = LT.step_fn
    t0 = time.time()
    V.child_main(["--batch", "24", "--clip", "13", "--device", "cpu", "--out", str(TD / "c1.json")], bench=fb, own_uuid=UUID)
    t1 = time.time()
    V.child_main(["--batch", "24", "--clip", "13", "--device", "cpu", "--out", str(TD / "c2.json")], bench=oom, own_uuid=UUID)
    c1, c2 = load(TD / "c1.json"), load(TD / "c2.json")
    check("child: bench, first step inside the call, end, uuid; step_fn restored; OOM -> error oom",
          c1["bench"]["peak_gib"] == 1.0 and t0 + 0.04 < c1["first_step_t"] <= c1["end_t"] <= t1 and c1["child_uuid"] == UUID and LT.step_fn is base
          and c2.get("error") == "oom" and "bench" not in c2)
    LT.step_fn = orig
    # 2. free only
    out = TD / "t2" / "tier_seed0.json"
    rc = run_main(["--out", str(out)], {24: spec(2500, 1900), 12: spec(2500, 2100)})
    d = load(out)
    t = d.get("tiers", [])
    ok = rc == 0 and d["chosen"] == {"tier": 2, "batch": 12, "clip": 13, "self_fed": 7} and [x["tier"] for x in t] == [1, 2]
    ok &= t[0]["reasons"] == ["free"] and not t[0]["fits"] and t[1]["fits"] and t[1]["reasons"] == [] and t[1]["gpu_free"]["min_free_mib_steps"] == 2100
    rec_ok = True
    for x in t:
        g = x["gpu_free"]
        w0, w1 = g["step_window_t"]
        mins = min(f for s, f, u in g["samples"] if w0 <= s <= w1)
        rec_ok &= mins == g["min_free_mib_steps"] and g["samples_fields"] == ["epoch_s", "free_mib", "used_mib"] and all(u == 24576 - f for s, f, u in g["samples"])
        rec_ok &= g["other_processes"] == [] and g["min_free_mib_tier"] <= g["min_free_mib_steps"] and g["samples"][0][0] < w0 and g["samples"][-1][0] > w1
    check("T7 (a): free-only tier 1 not fitting [free], tier 2 chosen, 3-4 not benched; min recomputed from the samples = min_free_mib_steps; child pid left out",
          ok and rec_ok, f"rc {rc}")
    # 3. OOM, then a killed child
    o3 = TD / "t3a" / "t.json"
    rc3 = run_main(["--out", str(o3)], {24: spec(mode="oom"), 12: spec()})
    d3 = load(o3)
    o3b = TD / "t3b" / "t.json"
    rc3b = run_main(["--out", str(o3b)], {24: spec(mode="kill"), 12: spec()})
    d3b = load(o3b)
    check("T7 (b): OOM tier 1 [oom] then tier 2 chosen; a killed child -> 'child ended', not fitting, tier 2 chosen",
          rc3 == 0 and d3["tiers"][0]["reasons"][:1] == ["oom"] and d3["chosen"]["tier"] == 2 and rc3b == 0 and d3b["tiers"][0]["error"].startswith("child ended")
          and d3b["tiers"][0]["child_returncode"] == -9 and not d3b["tiers"][0]["fits"] and d3b["chosen"]["tier"] == 2)
    # 4. no free record
    o4 = TD / "t4" / "t.json"
    rc4 = run_main(["--out", str(o4)], {}, q=failing_query)
    d4 = load(o4)
    check("T7 (c): no free sample -> free_record in all four, nothing chosen, exit 3, file with chosen null",
          rc4 == 3 and d4.get("chosen", "x") is None and len(d4["tiers"]) == 4 and all(x["reasons"] == ["free_record"] for x in d4["tiers"]))
    # 5. mem, hours, the exact floor
    o5 = TD / "t5" / "t.json"
    rc5 = run_main(["--out", str(o5), "--all_tiers"], {24: spec(peak=23.0), 12: spec(sps=0.5), 8: spec(2048, 2048), "b8c10": spec(1000, 1000)})
    d5 = load(o5)
    r5 = [x["reasons"] for x in d5.get("tiers", [])]
    check("peak 23 -> [mem]; 34 h -> [hours]; free 2,048 -> fits (tier 3 chosen); --all_tiers benched tier 4 too ([free])",
          rc5 == 0 and r5 == [["mem"], ["hours"], [], ["free"]] and d5["chosen"]["tier"] == 3, str(r5))
    # 6. another process
    o6 = TD / "t6" / "t.json"
    rc6 = run_main(["--out", str(o6)], {24: spec(2500, 1900, procs=[(4242, "user_job", 3000)])})
    nj = list(o6.parent.glob("t.json.not_judged_*.json"))
    o6b = TD / "t6b" / "t.json"
    rc6b = run_main(["--out", str(o6b)], {24: spec(procs=[(4242, "user_job", 3000)])})
    d6b = load(o6b)
    check("another process while not fitting -> exit 4, no tier file, not_judged record; while fitting -> chosen with the process listed",
          rc6 == 4 and not o6.exists() and len(nj) == 1 and load(nj[0])["tiers"][0]["status"].startswith("not judged") and rc6b == 0 and d6b["chosen"]["tier"] == 1
          and d6b["tiers"][0]["gpu_free"]["other_processes"] == [{"pid": 4242, "name": "user_job", "max_used_mib": 3000}])
    # 7. start tier
    o7 = TD / "t7" / "t.json"
    rc7a = run_main(["--out", str(o7), "--start_tier", "2"], {})
    rc7b = run_main(["--out", str(o7), "--start_tier", "2", "--earlier", str(o5)], {})
    d7 = load(o7)
    check("--start_tier 2 needs --earlier (exit 2); with it tier 2 first, earlier sha256 recorded", rc7a == 2 and rc7b == 0 and d7["tiers"][0]["tier"] == 2
          and d7["start_tier"] == 2 and d7["earlier"]["sha256"] == V.sha256(o5) and d7["chosen"]["tier"] == 2)
    # 8. uuid mismatch, on_term
    o8 = TD / "t8" / "t.json"
    rc8 = run_main(["--out", str(o8)], {24: spec(uuid="GPU-other")})
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    V.RUNNING[0] = p
    try:
        V.on_term(signal.SIGTERM, None)
        ex = None
    except SystemExit as e:
        ex = e.code
    time.sleep(0.3)
    V.RUNNING[0] = None
    check("child uuid not the card's -> exit 2, nothing written; on_term kills the child's group (exit 143)", rc8 == 2 and not o8.exists() and p.poll() is not None
          and ex == 143)
    shell()
    # 10. GPU
    if torch.cuda.is_available():
        g = V.card_uuid()
        torch.zeros(1, device="cuda")
        own = V.find_own_uuid()
        check("GPU: card_uuid (CUDA_VISIBLE_DEVICES via nvidia-smi -i) = this pid's uuid after CUDA starts; smi_query lists this pid", g["uuid"] == own
              and os.getpid() in [x[0] for x in V.smi_query(own)[3]], f"{g['cuda_visible_devices']} {g['cuda_device_order']}")
    else:
        print("skip GPU part (no CUDA)", flush=True)


def shell():
    a = (HERE.parent / "run_stage1.sh").read_text().splitlines()
    b = (HERE.parent / "run_stage1_v3.sh").read_text().splitlines()
    diff = [l for l in difflib.unified_diff(a, b, lineterm="", n=0) if l[:1] in "+-" and l[:3] not in ("+++", "---")]
    removed = [l[1:] for l in diff if l.startswith("-")]
    added = [l[1:] for l in diff if l.startswith("+")]
    ok = len(removed) == 4 and sum("lc6p_train.py tier" in l for l in removed) == 1 and sum("lc6p_tier_v3.py --out" in l for l in added) == 1
    ok &= all(l.startswith("#") or "lc6p_tier_v3.py --out" in l or l.startswith('echo "lc6p stage1 (v3)') or l.startswith('if [ "${LC6P_TIER_ONLY:-0}" = 1 ]')
              for l in added) and len(added) == 9
    check("run_stage1_v3.sh differs from run_stage1.sh only in header lines, the start line, the tier call and the LC6P_TIER_ONLY line", ok,
          f"-{len(removed)} +{len(added)}")
    R = TD / "root"
    S1, TRD = R / "runs" / "lc6_patch" / "stage1", R / "train_runs" / "lc6_patch"
    for d in (S1, R / "runs" / "lc6_patch" / "stage0", R / "thread0-clothsize" / "repro", R / "bin"):
        d.mkdir(parents=True, exist_ok=True)
    (R / "runs" / "lc6_patch" / "stage0" / "STAGE0_DONE").write_text("x")
    (R / "thread0-clothsize" / "repro" / "env.sh").write_text("")
    log = TD / "calls.txt"
    py = R / "bin" / "python"
    py.write_text(f"""#!/bin/bash
[ "$1" = "-c" ] || [ "$1" = "-" ] && exec python3 "$@"
echo "$@" >> {log}
case "$1" in *lc6p_tier_v3.py) echo '{{"chosen": {{"tier": 2}}}}' > "$3" ;; esac
""")
    py.chmod(0o755)
    env = dict(os.environ, LP_ROOT=str(R), CUDA_VISIBLE_DEVICES="", PATH=f"{R / 'bin'}:{os.environ['PATH']}")
    r0 = subprocess.run(["bash", str(HERE.parent / "run_stage1_v3.sh"), "0"], env=dict(env, LC6P_TIER_ONLY="1"), capture_output=True, text=True, timeout=120)
    calls0 = log.read_text().splitlines() if log.exists() else []
    ok0 = r0.returncode == 0 and len(calls0) == 1 and f"lc6p_tier_v3.py --out {S1 / 'tier_seed0.json'}" in calls0[0] and not (S1 / "tier.json").exists()
    LT.P.write_json(S1 / "tier.json", {"chosen": {"tier": 2, "batch": 12, "clip": 13, "self_fed": 7}})
    (S1 / "PLAN_OK").write_text("x")
    for k in ("PVA", "PVB", "PVC", "PTC", "PTA", "PTB"):
        (TRD / f"{k}_s1").mkdir(parents=True)
        (TRD / f"{k}_s1" / "TRAIN_DONE").write_text("x")
    r1 = subprocess.run(["bash", str(HERE.parent / "run_stage1_v3.sh"), "1"], env=env, capture_output=True, text=True, timeout=120)
    calls1 = log.read_text().splitlines()[len(calls0):]
    ok1 = r1.returncode == 0 and len(calls1) == 1 and f"lc6p_tier_v3.py --out {S1 / 'tier_seed1.json'}" in calls1[0] and (S1 / "ARMS_DONE_seed1").exists()
    check("run_stage1_v3.sh: seed 0 with LC6P_TIER_ONLY=1 runs only the tier step and ends; seed 1 runs the tier step and ends with ARMS_DONE", ok0 and ok1,
          f"rc {r0.returncode} {r1.returncode}, calls {len(calls0)} {len(calls1)}" + ("" if ok0 and ok1 else (r0.stdout + r0.stderr + r1.stdout + r1.stderr)[-600:]))


def main():
    try:
        run()
    finally:
        shutil.rmtree(TD, ignore_errors=True)
    print(f"{N[0] - len(FAILS)}/{N[0]} ok" + (f"; FAILED: {FAILS}" if FAILS else ""), flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
