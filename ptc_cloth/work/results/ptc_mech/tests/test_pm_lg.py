"""Test of row LG (pm_lg.py, run_pm_lg.sh; design results/lab/design/20261208_ptc_mechanism/design.md 34, 35; Coder 2026-12-08). CPU, small (batch 2, 2 steps,
no DataLoader workers, four torch threads); the real mid4 cache. Outputs go to a temporary folder. No result value is read.
  1 the passed files used are unchanged (SHA256SUMS_pm_f2; lehami_diss dh_models.py; cloth_mid4 SHA256SUMS_m4_stage1; lc6_patch stage0 / stage1);
    SHA256SUMS_pm_lg holds the new files; bash -n run_pm_lg.sh
  2 info: parameters of r = 16, 4, 0 and PT-B; the PT-B part bit-equal; the initial values (d's softplus 1, g 0, gamma 0.01, U's bias 0)
  3 V-EL (both hand-written Lagrangians, float64) passes
  4 V-reduce-LG passes at r = 16 and r = 0
  5 V-spd of the initial model passes (4 frames)
  6 U learns: one step's gradient reaches U's weight (small start); with U's weight 0 the gradient is exactly 0 (why U does not start at 0)
  7 training (r = 4) for 2 steps: config.json has r, mass, tau, integration, the sha256 of pm_lg.py, pm_f2.py, dh_models.py; V-pair-LG against C mid4 seed 0
    differs only in the test's arguments
  8 run_pm_lg.sh with a fake python for bench, train, vspd and vpair: r 16 over 48 h and r 4 within -> r.json r 4, V-pair during training, V-spd x 5, LG_DONE;
    all over 48 h -> r.json skipped, LG_SKIPPED, nothing trained; V-pair fails -> training stopped, LG_VPAIR_FAILED; non-finite -> status.json, LG_DIVERGED;
    another card stops
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -p MemoryMax=8G python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python \
         results/ptc_mech/tests/test_pm_lg.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PM = HERE.parent
ROOT = PM.parents[1]
PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
REPO = ROOT / "thread0-clothsize"
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="pm_lg_", dir=base))
FAILS, N = [], [0]


def sourced_env():
    p = subprocess.run(["bash", "-c", "source repro/env.sh >/dev/null 2>&1; env -0"], cwd=REPO, capture_output=True)
    env = dict(kv.split("=", 1) for kv in p.stdout.decode().split("\0") if "=" in kv)
    env.update(CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), OMP_NUM_THREADS="4")
    return env


ENV = sourced_env()


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-600:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def run(args, env=None):
    p = subprocess.run([str(PY)] + [str(x) for x in args], cwd=REPO, capture_output=True, text=True, env=env or ENV)
    return p.returncode, p.stdout + p.stderr


def load(p):
    return json.load(open(p))


def t1():
    for d, files in ((PM, ["SHA256SUMS_pm_f2", "SHA256SUMS_pm_lg"]), (ROOT / "results/cloth_mid4", ["SHA256SUMS_m4_stage1"]),
                     (ROOT / "results/lc6_patch", ["SHA256SUMS_stage0", "SHA256SUMS_stage1"])):
        p = subprocess.run(["sha256sum", "-c"] + files, cwd=d, capture_output=True, text=True)
        check(f"1 {d.name} {' '.join(files)}", p.returncode == 0, p.stdout + p.stderr)
    line = [l for l in open(ROOT / "results/lehami_diss/SHA256SUMS") if l.strip().endswith(" dh_models.py")]
    p = subprocess.run(["sha256sum", "-c", "-"], cwd=ROOT / "results/lehami_diss", input="".join(line), capture_output=True, text=True)
    check("1 dh_models.py unchanged", len(line) == 1 and p.returncode == 0)
    names = {l.split()[1] for l in open(PM / "SHA256SUMS_pm_lg") if l.strip()}
    check("1 SHA256SUMS_pm_lg files", names == {"pm_lg.py", "run_pm_lg.sh", "tests/test_pm_lg.py", "README_pm_lg.md"}, names)
    check("1 bash -n run_pm_lg.sh", subprocess.run(["bash", "-n", str(PM / "run_pm_lg.sh")]).returncode == 0)


def t2_5():
    rc, out = run([PM / "pm_lg.py", "info", "--out", TD / "info.json"])
    r = load(TD / "info.json") if (TD / "info.json").exists() else {}
    ok = rc == 0 and r.get("passed") and r["r16"]["parameters"] > r["r4"]["parameters"] > r["r0"]["parameters"] > r["PT-B"]["parameters"]
    ok = ok and r["r0"]["parameters"] - r["PT-B"]["parameters"] == 2 * (394 * 384 + 384) + 384
    ok = ok and r["r16"]["parameters"] - r["r0"]["parameters"] == 394 * 384 * 16 + 384 * 16
    check("2 info", bool(ok), out[-300:])
    rc, out = run([PM / "pm_lg.py", "vel", "--out", TD / "vel.json"])
    check("3 V-EL", rc == 0 and load(TD / "vel.json")["passed"], out[-300:])
    for rr in (16, 0):
        rc, out = run([PM / "pm_lg.py", "vreduce", "--r", str(rr), "--out", TD / f"vred{rr}.json"])
        check(f"4 V-reduce-LG r {rr}", rc == 0 and load(TD / f"vred{rr}.json")["passed"], out[-300:])
    rc, out = run([PM / "pm_lg.py", "vspd", "--init", "--r", "16", "--frames", "4", "--bs", "2", "--device", "cpu", "--out", TD / "vspd.json"])
    v = load(TD / "vspd.json") if (TD / "vspd.json").exists() else {}
    check("5 V-spd of the initial model", rc == 0 and v.get("passed") and v["frames"] == 4 and v["min_eigenvalue"] >= 1e-3 - 1e-12, out[-300:])


GRAD = r'''
import json, sys, torch
torch.set_num_threads(4)
sys.path.insert(0, sys.argv[1])
import pm_lg, pm_f2
P, LT = pm_lg.setup()
x, act = pm_f2.real_batch(LT)
res = {}
for zero in (False, True):
    m = pm_lg.build("PT", "LG", 0, r=4)
    if zero:
        with torch.no_grad():
            m.predictor.lg_U.weight.zero_()
    xin, e = pm_f2.phase_in(LT, x, act, m)
    y = m.predictor(xin, e, None)
    (y - xin).pow(2).mean().backward()
    g = m.predictor.lg_U.weight.grad
    res["zero" if zero else "small"] = 0.0 if g is None else float(g.abs().max())
print("RESULT " + json.dumps(res))
'''


def t6():
    (TD / "grad.py").write_text(GRAD)
    rc, out = run([TD / "grad.py", PM])
    line = [l for l in out.split("\n") if l.startswith("RESULT ")]
    r = json.loads(line[-1][7:]) if line else {}
    check("6 U gets a gradient from its small start; none at 0", rc == 0 and r.get("small", 0) > 0 and r.get("zero") == 0.0, (r, out[-300:]))


TRAIN = r'''
import json, os, sys
from pathlib import Path
import torch
torch.set_num_threads(4)
sys.path.insert(0, sys.argv[1])
os.environ["PM_LG_R"] = sys.argv[3]
import pm_lg, pm_f2
P, LT = pm_lg.setup()
out = Path(sys.argv[2])
P.write_json(out / "mid4_inputs.json", pm_f2.MT.inputs_record())
rc = LT.main(pm_lg.train_argv(0, out) + ["--batch", "2", "--steps", "2", "--ckpt_steps", "2", "--device", "cpu", "--workers", "0", "--max_clips", "8", "--log_every", "1",
                                         "--val_every", "1000", "--val_batches", "1", "--save_every", "1000"])
print(json.dumps({"rc": rc}))
'''


def t7():
    (TD / "train.py").write_text(TRAIN)
    d = TD / "LG_s0"
    d.mkdir()
    rc, out = run([TD / "train.py", PM, d, "4"])
    if not (d / "config.json").exists():
        check("7 train", False, out[-500:])
        return
    c = load(d / "config.json")
    check("7 train 2 steps, config", rc == 0 and (d / "weights_step2.pt").exists() and c["r"] == 4 and c["arm"] == "LG" and all(k in c for k in ("mass", "tau", "integration"))
          and {"pm_lg.py", "pm_f2.py", "dh_models.py"} <= set(c["code_sha256"]), out[-400:])
    rc, out = run([PM / "pm_lg.py", "vpair", "--run", d, "--out", TD / "vpair.json"])
    v = load(TD / "vpair.json")
    check("7 V-pair-LG: only the test's arguments", set(v["config_keys_not_allowed"]) <= {"batch", "steps", "ckpt_steps", "max_clips", "train_clips", "val_clips"}
          and v["shared_tensors_equal"] and v["seed_equal"] and not v["code_files_changed_from_C"] and not v["mid4_inputs_keys_not_allowed"], v)


FAKE = r'''#!/usr/bin/env bash
if [ "$1" = "-c" ]; then case "$2" in *get_device_name*) echo "${FAKE_GPU:-NVIDIA GeForce RTX 3090 Ti}"; exit 0 ;; esac; fi
if [ "$1" = "-I" ] && [ "${2##*/}" = pm_lg.py ]; then
  cmd=$3; shift 3
  declare -A A; while [ $# -gt 0 ]; do case "$1" in --init|--resume) shift ;; --*) A[${1#--}]=$2; shift 2 ;; *) shift ;; esac; done
  case "$cmd" in
    bench) var=FAKE_H_R$PM_LG_R; echo "{\"projected_hours\": ${!var:-10}, \"r\": $PM_LG_R}" > "${A[out]}"; echo "bench $PM_LG_R" >> "$DINO_WORK/calls.log"; exit 0 ;;
    vspd) echo '{"passed": true}' > "${A[out]}"; echo vspd >> "$DINO_WORK/calls.log"; exit 0 ;;
    train) run=$DINO_WORK/train_runs/ptc_mech/LG_s${A[seed]}; mkdir -p "$run"; echo "{\"r\": $PM_LG_R}" > "$run/config.json"
           echo "train $PM_LG_R" >> "$DINO_WORK/calls.log"
           if [ -n "${FAKE_NONFINITE:-}" ]; then echo "non-finite at step 5" > "$run/NONFINITE"; exit 2; fi
           sleep "${FAKE_TRAIN_SEC:-12}"; date > "$run/TRAIN_DONE"; exit 0 ;;
    vpair) td=false; [ -e "${A[run]}/TRAIN_DONE" ] && td=true
           echo "{\"passed\": ${FAKE_VPAIR:-true}, \"train_done_at_check\": $td}" > "${A[out]}"; echo vpair >> "$DINO_WORK/calls.log"
           [ "${FAKE_VPAIR:-true}" = true ] && exit 0 || exit 3 ;;
  esac
fi
exec __PY__ "$@"
'''


def space(name):
    w = TD / name
    for sub in ("results", "runs/cloth_mid4/stage1", "runs/ptc_mech/lg", "train_runs/ptc_mech"):
        (w / sub).mkdir(parents=True, exist_ok=True)
    for r in ("ptc_mech", "cloth_mid4", "lc6_patch", "lehami_diss"):
        os.symlink(ROOT / "results" / r, w / "results" / r)
    os.symlink(REPO, w / "thread0-clothsize")
    (w / "runs/cloth_mid4/stage1/STAGE1_DONE").write_text("x\n")
    for c in ("info", "v_reduce", "v_el"):
        (w / "runs/ptc_mech/lg" / f"{c}.json").write_text(json.dumps({"passed": True}))
    fake = w / "fakepy"
    fake.write_text(FAKE.replace("__PY__", str(PY)))
    fake.chmod(0o755)
    return w, dict(ENV, DINO_WORK=str(w), PM_PY=str(fake))


def go(env, **extra):
    p = subprocess.run(["bash", str(PM / "run_pm_lg.sh"), "0"], capture_output=True, text=True, env=dict(env, **extra))
    return p.returncode, p.stdout + p.stderr


def calls(w):
    f = w / "calls.log"
    return f.read_text().split("\n")[:-1] if f.exists() else []


def t8():
    w, env = space("pass")
    rc, out = go(env, FAKE_H_R16="60", FAKE_H_R4="40")
    o = w / "runs/ptc_mech/lg_s0"
    rj = load(o / "r.json") if (o / "r.json").exists() else {}
    vp = load(o / "v_pair.json") if (o / "v_pair.json").exists() else {}
    check("8 r 4 chosen, V-pair during training, V-spd x 5, LG_DONE", rc == 0 and rj.get("r") == 4 and rj.get("skipped") is False and (o / "LG_DONE").exists()
          and vp.get("train_done_at_check") is False and calls(w) == ["bench 16", "bench 4", "vspd", "train 4", "vpair"] + ["vspd"] * 5, (rc, calls(w), out[-400:]))
    w, env = space("skip")
    rc, out = go(env, FAKE_H_R16="90", FAKE_H_R4="70", FAKE_H_R0="50")
    o = w / "runs/ptc_mech/lg_s0"
    check("8 all over 48 h -> skipped", rc == 3 and load(o / "r.json") == {"r": None, "skipped": True, "limit_hours": 48, "rule": "design 34.4"}
          and (o / "LG_SKIPPED").exists() and not any(c.startswith("train") for c in calls(w)), (rc, calls(w), out[-300:]))
    w, env = space("vpair")
    rc, out = go(env, FAKE_VPAIR="false", FAKE_TRAIN_SEC="20")
    o = w / "runs/ptc_mech/lg_s0"
    check("8 V-pair fails -> training stopped", rc == 1 and (o / "LG_VPAIR_FAILED").exists() and not (w / "train_runs/ptc_mech/LG_s0/TRAIN_DONE").exists()
          and not (o / "LG_DONE").exists(), (rc, calls(w), out[-300:]))
    w, env = space("nonfinite")
    rc, out = go(env, FAKE_NONFINITE="1")
    o = w / "runs/ptc_mech/lg_s0"
    check("8 non-finite -> LG_DIVERGED", rc == 2 and (o / "LG_DIVERGED").exists() and load(o / "status.json")["diverged"] == ["LG_s0"], (rc, out[-300:]))
    w, env = space("card")
    rc, out = go(env, FAKE_GPU="NVIDIA GeForce RTX 3090")
    o = w / "runs/ptc_mech/lg_s0"
    check("8 another card stops", rc == 1 and "3090 Ti" in (o / "LG_FAILED").read_text() and calls(w) == [], (rc, out[-200:]))


try:
    for t in (t1, t2_5, t6, t7, t8):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
