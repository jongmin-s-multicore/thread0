"""Test of row F2c (pm_f2c.py, run_pm_f2c.sh; design results/lab/design/20261208_ptc_mechanism/design.md 37, 39; Coder 2026-12-08). CPU, small (batch 2, few
steps, no DataLoader workers, four torch threads); the real mid4 cache and evaluation tokens. Outputs go to a temporary folder. No result value is read.
  1 the passed files used are unchanged (SHA256SUMS_pm_f2; lehami_diss dh_models.py; cloth_mid4 SHA256SUMS_m4_stage1; lc6_patch stage0 / stage1);
    SHA256SUMS_pm_f2c holds the new files; bash -n run_pm_f2c.sh
  2 info: F2c's parameters equal F2b's, its weights bit-equal to F2b's of the seed (devices 1,2 and 1,2,3; device 3 adds buffers only)
  3 V-reduce-F2c, V-ramp, V-cap pass
  4 c on 16 clips: passed, the clips from training splits; V-c on that file: the list sha and the training clips agree (the count is not 2,000, so it does not pass)
  5 training (devices 1,2) for 2 steps: config.json has devices, lambda, c_file, the sha256 of pm_f2c.py; the step counter f2c_t is 2 in weights_step2.pt;
    resumed to 3 steps it is 3; V-pair-F2c against the real F2b seed 0 config differs only in the test's arguments and the initial weights are equal;
    devices 1,2,3 train 2 steps with finite losses
  6 gstats of the 2-step run (1 episode per set): the groups' keys
  7 run_pm_f2c.sh with a fake python for bench, train, vpair and gstats: a finite bench -> devices.json the argument, training, gstats x 5, F2C_DONE;
    not finite with 1,2 and finite with 1,2,3 -> devices [1, 2, 3]; not finite with both -> F2C_SKIPPED, nothing trained; V-pair fails -> training stopped;
    non-finite -> F2C_DIVERGED; another card stops
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -p MemoryMax=8G python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python \
         results/ptc_mech/tests/test_pm_f2c.py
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
TD = Path(tempfile.mkdtemp(prefix="pm_f2c_", dir=base))
FAILS, N = [], [0]


def sourced_env():
    p = subprocess.run(["bash", "-c", "source repro/env.sh >/dev/null 2>&1; env -0"], cwd=REPO, capture_output=True)
    env = dict(kv.split("=", 1) for kv in p.stdout.decode().split("\0") if "=" in kv)
    env.update(CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), OMP_NUM_THREADS="4", PM_F2C_C_FILE=str(TD / "c.json"))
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
    for d, files in ((PM, ["SHA256SUMS_pm_f2", "SHA256SUMS_pm_f2c"]), (ROOT / "results/cloth_mid4", ["SHA256SUMS_m4_stage1"]),
                     (ROOT / "results/lc6_patch", ["SHA256SUMS_stage0", "SHA256SUMS_stage1"])):
        p = subprocess.run(["sha256sum", "-c"] + files, cwd=d, capture_output=True, text=True)
        check(f"1 {d.name} {' '.join(files)}", p.returncode == 0, p.stdout + p.stderr)
    line = [l for l in open(ROOT / "results/lehami_diss/SHA256SUMS") if l.strip().endswith(" dh_models.py")]
    p = subprocess.run(["sha256sum", "-c", "-"], cwd=ROOT / "results/lehami_diss", input="".join(line), capture_output=True, text=True)
    check("1 dh_models.py unchanged", len(line) == 1 and p.returncode == 0)
    names = {l.split()[1] for l in open(PM / "SHA256SUMS_pm_f2c") if l.strip()}
    check("1 SHA256SUMS_pm_f2c files", names == {"pm_f2c.py", "run_pm_f2c.sh", "tests/test_pm_f2c.py", "README_pm_f2c.md"}, names)
    check("1 bash -n run_pm_f2c.sh", subprocess.run(["bash", "-n", str(PM / "run_pm_f2c.sh")]).returncode == 0)


def t2_4():
    rc, out = run([PM / "pm_f2c.py", "info", "--out", TD / "info.json"])
    r = load(TD / "info.json") if (TD / "info.json").exists() else {}
    ok = rc == 0 and r.get("passed") and all(r[k]["parameters"] == r["F2b"] for k in r if k.startswith("F2c"))
    check("2 info", bool(ok), out[-300:])
    for c, f in (("vreduce", "vred"), ("vramp", "vramp"), ("vcap", "vcap")):
        rc, out = run([PM / "pm_f2c.py", c, "--out", TD / f"{f}.json"])
        check(f"3 {c}", rc == 0 and load(TD / f"{f}.json")["passed"], out[-300:])
    rc, out = run([PM / "pm_f2c.py", "c", "--out", TD / "c.json", "--clips", "16"])
    cj = load(TD / "c.json") if (TD / "c.json").exists() else {}
    check("4 c on 16 clips", rc == 0 and cj.get("passed") and cj["clips"] == 16 and cj["eval_overlap"]["overlap"] == 0 and len(cj["sigma_v"]) == 384
          and cj["c"] > 0, out[-300:])
    rc, out = run([PM / "pm_f2c.py", "vc", "--out", TD / "vc.json"])
    v = load(TD / "vc.json") if (TD / "vc.json").exists() else {}
    check("4 V-c: list sha and training clips agree; 16 is not 2,000", rc == 3 and v.get("list_sha_matches") and v.get("all_in_training_clips")
          and v.get("eval_overlap") == 0 and v.get("passed") is False, (v, out[-200:]))


TRAIN = r'''
import json, os, sys
from pathlib import Path
import torch
torch.set_num_threads(4)
sys.path.insert(0, sys.argv[1])
os.environ["PM_F2C_DEVICES"] = sys.argv[3]
import pm_f2c, pm_f2
P, LT = pm_f2c.setup()
out = Path(sys.argv[2])
steps = sys.argv[4]
if not (out / "mid4_inputs.json").exists():
    P.write_json(out / "mid4_inputs.json", pm_f2.MT.inputs_record())
argv = ["train", "--kind", "PT", "--arm", "F2c", "--seed", "0", "--batch", "2", "--clip", "13", "--out", str(out), "--steps", steps, "--ckpt_steps", steps,
        "--device", "cpu", "--workers", "0", "--max_clips", "8", "--log_every", "1", "--val_every", "1000", "--val_batches", "1", "--save_every", sys.argv[5]]
if len(sys.argv) > 6:
    argv.append("--resume")
rc = LT.main(argv)
print(json.dumps({"rc": rc}))
'''


def t5_6():
    import torch
    (TD / "train.py").write_text(TRAIN)
    d = TD / "F2c_s0"
    d.mkdir()
    rc, out = run([TD / "train.py", PM, d, "1,2", "2", "2"])
    if not (d / "config.json").exists():
        check("5 train", False, out[-500:])
        return
    c = load(d / "config.json")
    w2 = torch.load(d / "weights_step2.pt", map_location="cpu", weights_only=True)
    check("5 train 2 steps: config and the step counter", rc == 0 and c["devices"] == [1, 2] and "c_file" in c and "lambda" in c and "pm_f2c.py" in c["code_sha256"]
          and int(w2["predictor.f2c_t"]) == 2, out[-400:])
    (d / "TRAIN_DONE").unlink()
    rc, out = run([TD / "train.py", PM, d, "1,2", "3", "2", "resume"])
    w3 = torch.load(d / "weights_step3.pt", map_location="cpu", weights_only=True) if (d / "weights_step3.pt").exists() else {}
    check("5 resumed to 3 steps: f2c_t 3", rc == 0 and int(w3.get("predictor.f2c_t", -1)) == 3, out[-400:])
    rc, out = run([PM / "pm_f2c.py", "vpair", "--run", d, "--out", TD / "vpair.json"])
    v = load(TD / "vpair.json")
    check("5 V-pair-F2c: only the test's arguments, initial weights equal", set(v["config_keys_not_allowed"]) <= {"batch", "steps", "ckpt_steps", "max_clips",
          "train_clips", "val_clips"} and not v["initial_weights_unequal_keys"] and not v["code_files_changed_from_F2b"], v)
    d3 = TD / "F2c3_s0"
    d3.mkdir()
    rc, out = run([TD / "train.py", PM, d3, "1,2,3", "2", "2"])
    log = [json.loads(l) for l in open(d3 / "log.jsonl") if '"train"' in l] if (d3 / "log.jsonl").exists() else []
    check("5 devices 1,2,3 train 2 steps, finite", rc == 0 and len(log) == 2 and all(isinstance(r[k], float) and r[k] == r[k] for r in log for k in ("loss", "grad_norm")), out[-400:])
    rc, out = run([PM / "pm_f2c.py", "gstats", "--run", d, "--step", "2", "--out", TD / "gstats.json", "--eps", "1", "--device", "cpu"])
    g = load(TD / "gstats.json") if (TD / "gstats.json").exists() else {}
    ok = rc == 0 and set(g.get("groups", {})) == {"in_range", "x4.2"} and all(set(x) >= {"ratio_median", "ratio_q99", "s_over_2c", "gamma_share_of_force_median"}
                                                                               for x in g["groups"].values())
    check("6 gstats keys", bool(ok), out[-400:])


FAKE = r'''#!/usr/bin/env bash
if [ "$1" = "-c" ]; then case "$2" in *get_device_name*) echo "${FAKE_GPU:-NVIDIA GeForce RTX 3090 Ti}"; exit 0 ;; esac; fi
if [ "$1" = "-I" ] && [ "${2##*/}" = pm_f2c.py ]; then
  cmd=$3; shift 3
  declare -A A; while [ $# -gt 0 ]; do case "$1" in --resume) shift ;; --*) A[${1#--}]=$2; shift 2 ;; *) shift ;; esac; done
  case "$cmd" in
    bench) var=FAKE_FINITE_${PM_F2C_DEVICES//,/}; echo "{\"finite\": ${!var:-true}}" > "${A[out]}"; echo "bench $PM_F2C_DEVICES" >> "$DINO_WORK/calls.log"; exit 0 ;;
    gstats) echo '{}' > "${A[out]}"; echo gstats >> "$DINO_WORK/calls.log"; exit 0 ;;
    train) run=$DINO_WORK/train_runs/ptc_mech/F2c_s${A[seed]}; mkdir -p "$run"; echo "{}" > "$run/config.json"; echo "train $PM_F2C_DEVICES" >> "$DINO_WORK/calls.log"
           if [ -n "${FAKE_NONFINITE:-}" ]; then echo "x" > "$run/NONFINITE"; exit 2; fi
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
    for sub in ("results", "runs/cloth_mid4/stage1", "runs/ptc_mech/f2c", "runs/ptc_mech/f2c_s0", "train_runs/ptc_mech/F2b_s0"):
        (w / sub).mkdir(parents=True, exist_ok=True)
    for r in ("ptc_mech", "cloth_mid4", "lc6_patch", "lehami_diss"):
        os.symlink(ROOT / "results" / r, w / "results" / r)
    os.symlink(REPO, w / "thread0-clothsize")
    (w / "runs/cloth_mid4/stage1/STAGE1_DONE").write_text("x\n")
    (w / "train_runs/ptc_mech/F2b_s0/config.json").write_text("{}")
    for c in ("info", "v_reduce", "v_ramp", "v_cap"):
        (w / "runs/ptc_mech/f2c" / f"{c}.json").write_text(json.dumps({"passed": True}))
    for c in ("c", "v_c"):
        (w / "runs/ptc_mech/f2c_s0" / f"{c}.json").write_text(json.dumps({"passed": True}))
    fake = w / "fakepy"
    fake.write_text(FAKE.replace("__PY__", str(PY)))
    fake.chmod(0o755)
    return w, dict(ENV, DINO_WORK=str(w), PM_PY=str(fake))


def go(env, *args, **extra):
    p = subprocess.run(["bash", str(PM / "run_pm_f2c.sh"), "0"] + list(args), capture_output=True, text=True, env=dict(env, **extra))
    return p.returncode, p.stdout + p.stderr


def calls(w):
    f = w / "calls.log"
    return f.read_text().split("\n")[:-1] if f.exists() else []


def t7():
    w, env = space("pass")
    rc, out = go(env, "1,2")
    o = w / "runs/ptc_mech/f2c_s0"
    dj = load(o / "devices.json") if (o / "devices.json").exists() else {}
    vp = load(o / "v_pair.json") if (o / "v_pair.json").exists() else {}
    check("7 finite bench -> the argument, training, gstats x 5, F2C_DONE", rc == 0 and dj.get("devices") == [1, 2] and (o / "F2C_DONE").exists()
          and vp.get("train_done_at_check") is False and calls(w) == ["bench 1,2", "train 1,2", "vpair"] + ["gstats"] * 5, (rc, calls(w), out[-400:]))
    w, env = space("add3")
    rc, out = go(env, "1,2", FAKE_FINITE_12="false", FAKE_TRAIN_SEC="1")
    o = w / "runs/ptc_mech/f2c_s0"
    check("7 not finite with 1,2, finite with 1,2,3 -> devices [1, 2, 3]", rc == 0 and load(o / "devices.json")["devices"] == [1, 2, 3]
          and calls(w)[:3] == ["bench 1,2", "bench 1,2,3", "train 1,2,3"], (rc, calls(w), out[-300:]))
    w, env = space("skip")
    rc, out = go(env, "1,2", FAKE_FINITE_12="false", FAKE_FINITE_123="false")
    o = w / "runs/ptc_mech/f2c_s0"
    check("7 not finite with both -> F2C_SKIPPED, nothing trained", rc == 3 and (o / "F2C_SKIPPED").exists() and load(o / "devices.json")["skipped"] is True
          and not any(c.startswith("train") for c in calls(w)), (rc, calls(w), out[-300:]))
    w, env = space("vpair")
    rc, out = go(env, "1,2", FAKE_VPAIR="false", FAKE_TRAIN_SEC="20")
    o = w / "runs/ptc_mech/f2c_s0"
    check("7 V-pair fails -> training stopped", rc == 1 and (o / "F2C_VPAIR_FAILED").exists() and not (w / "train_runs/ptc_mech/F2c_s0/TRAIN_DONE").exists(),
          (rc, calls(w), out[-300:]))
    w, env = space("nonfinite")
    rc, out = go(env, "1,2", FAKE_NONFINITE="1")
    o = w / "runs/ptc_mech/f2c_s0"
    check("7 non-finite -> F2C_DIVERGED", rc == 2 and (o / "F2C_DIVERGED").exists() and load(o / "status.json")["diverged"] == ["F2c_s0"], (rc, out[-300:]))
    w, env = space("card")
    rc, out = go(env, "1,2", FAKE_GPU="NVIDIA GeForce RTX 3090")
    check("7 another card stops", rc == 1 and "3090 Ti" in (w / "runs/ptc_mech/f2c_s0/F2C_FAILED").read_text() and calls(w) == [], (rc, out[-200:]))


try:
    for t in (t1, t2_4, t5_6, t7):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
