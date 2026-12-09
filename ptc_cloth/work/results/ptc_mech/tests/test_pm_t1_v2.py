"""Test of run_pm_t1_v2.sh (second version of the T1 runner; Engineer 2026-12-08, record 27; Coder 2026-12-08). CPU, no torch training: a fake python stands in
for pm_t1.py bench, train and vpair (the card name too), so only the runner's order and markers are tested. Outputs go to a temporary folder.
  1 SHA256SUMS_pm_t1_v2 holds the new files; the first version's files are unchanged; bash -n
  2 T1q8 with the pair's config.json there and V-pair passing: V-pair runs while the training runs (before TRAIN_DONE); v_pair.json, T1_DONE, no T1_VPAIR_PENDING
  3 T1q8 with V-pair failing: the training is stopped (no TRAIN_DONE), T1_VPAIR_FAILED and T1_FAILED, no T1_DONE, exit 1; started again: exit 1, not trained
  4 T1p8 without F2a's config.json: a log line and T1_VPAIR_PENDING, T1_DONE; started again with F2a's config.json: V-pair runs, T1_VPAIR_PENDING removed
  5 the same with a failing V-pair on the second start: T1_VPAIR_FAILED, exit 1
  6 T1q1 has no pair: T1_DONE, no V-pair file
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -p MemoryMax=8G python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python \
         results/ptc_mech/tests/test_pm_t1_v2.py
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
TD = Path(tempfile.mkdtemp(prefix="pm_t1_v2_", dir=base))
FAILS, N = [], [0]

FAKE = r'''#!/usr/bin/env bash
if [ "$1" = "-c" ]; then case "$2" in *get_device_name*) echo "${FAKE_GPU:-NVIDIA GeForce RTX 3090}"; exit 0 ;; esac; fi
if [ "$1" = "-I" ] && [ "${2##*/}" = pm_t1.py ]; then
  cmd=$3; shift 3
  declare -A A; while [ $# -gt 0 ]; do case "$1" in --ckpt) shift ;; --*) A[${1#--}]=$2; shift 2 ;; *) shift ;; esac; done
  case "$cmd" in
    bench) echo '{"projected_hours": 10, "passed": true}' > "${A[out]}"; exit 0 ;;
    train) run=$DINO_WORK/train_runs/ptc_mech/${A[row]}_s${A[seed]}; mkdir -p "$run"; echo '{"row": "'${A[row]}'"}' > "$run/config.json"
           echo train >> "$DINO_WORK/calls.log"; sleep "${FAKE_TRAIN_SEC:-12}"; date > "$run/TRAIN_DONE"; exit 0 ;;
    vpair) td=false; [ -e "${A[b]}/TRAIN_DONE" ] && td=true
           echo "{\"passed\": ${FAKE_VPAIR:-true}, \"train_done_at_check\": $td, \"a\": \"${A[a]}\"}" > "${A[out]}"; echo vpair >> "$DINO_WORK/calls.log"
           [ "${FAKE_VPAIR:-true}" = true ] && exit 0 || exit 3 ;;
  esac
fi
exec __PY__ "$@"
'''


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-600:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def space(name):
    w = TD / name
    for sub in ("results", "runs/cloth_mid4/stage1", "runs/ptc_mech/t1", "train_runs/ptc_mech"):
        (w / sub).mkdir(parents=True, exist_ok=True)
    for r in ("ptc_mech", "cloth_mid4", "lc6_patch", "lehami_diss"):
        os.symlink(ROOT / "results" / r, w / "results" / r)
    os.symlink(REPO, w / "thread0-clothsize")
    (w / "runs/cloth_mid4/stage1/STAGE1_DONE").write_text("x\n")
    for c in ("info", "v_sub"):
        (w / "runs/ptc_mech/t1" / f"{c}.json").write_text(json.dumps({"passed": True}))
    fake = w / "fakepy"
    fake.write_text(FAKE.replace("__PY__", str(PY)))
    fake.chmod(0o755)
    return w, dict(os.environ, CUDA_VISIBLE_DEVICES="", DINO_WORK=str(w), PM_PY=str(fake), OMP_NUM_THREADS="2")


def go(w, env, row, **extra):
    p = subprocess.run(["bash", str(PM / "run_pm_t1_v2.sh"), row, "0"], capture_output=True, text=True, env=dict(env, **extra))
    return p.returncode, p.stdout + p.stderr


def calls(w):
    f = w / "calls.log"
    return f.read_text().split() if f.exists() else []


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_pm_t1", "SHA256SUMS_pm_t1_v2", "SHA256SUMS_pm_f2"], cwd=PM, capture_output=True, text=True)
    check("1 SHA256SUMS_pm_t1, _v2, pm_f2", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(PM / "SHA256SUMS_pm_t1_v2") if l.strip()}
    check("1 SHA256SUMS_pm_t1_v2 files", names == {"run_pm_t1_v2.sh", "tests/test_pm_t1_v2.py", "README_pm_t1_v2.md"}, names)
    check("1 bash -n run_pm_t1_v2.sh", subprocess.run(["bash", "-n", str(PM / "run_pm_t1_v2.sh")]).returncode == 0)


def t2():
    w, env = space("pass")
    pair = w / "train_runs/ptc_mech/T1q1_s0"
    pair.mkdir(parents=True)
    (pair / "config.json").write_text("{}")
    rc, out = go(w, env, "T1q8")
    o = w / "runs/ptc_mech/t1q8_s0"
    v = json.load(open(o / "v_pair.json")) if (o / "v_pair.json").exists() else {}
    check("2 T1q8 pass: rc 0, T1_DONE, no PENDING", rc == 0 and (o / "T1_DONE").exists() and not (o / "T1_VPAIR_PENDING").exists(), out[-500:])
    check("2 V-pair ran during the training", v.get("passed") is True and v.get("train_done_at_check") is False and calls(w) == ["train", "vpair"], (v, calls(w)))


def t3():
    w, env = space("fail")
    pair = w / "train_runs/ptc_mech/T1q1_s0"
    pair.mkdir(parents=True)
    (pair / "config.json").write_text("{}")
    rc, out = go(w, env, "T1q8", FAKE_VPAIR="false")
    o = w / "runs/ptc_mech/t1q8_s0"
    run = w / "train_runs/ptc_mech/T1q8_s0"
    check("3 V-pair fails: training stopped", rc == 1 and not (run / "TRAIN_DONE").exists() and (o / "T1_VPAIR_FAILED").exists()
          and "V-pair" in (o / "T1_FAILED").read_text() and not (o / "T1_DONE").exists(), out[-500:])
    rc, out = go(w, env, "T1q8", FAKE_VPAIR="true")
    check("3 started again: exit 1, not trained", rc == 1 and calls(w) == ["train", "vpair"] and "T1_VPAIR_FAILED" in out, (rc, calls(w), out[-300:]))


def t4_5():
    for name, second in (("pending", "true"), ("pending_fail", "false")):
        w, env = space(name)
        (w / "runs/ptc_mech/t1q8_s0").mkdir(parents=True)
        (w / "runs/ptc_mech/t1q8_s0/m.json").write_text(json.dumps({"m": 8}))
        rc, out = go(w, env, "T1p8")
        o = w / "runs/ptc_mech/t1p8_s0"
        if name == "pending":
            check("4 T1p8 without F2a: PENDING, T1_DONE", rc == 0 and (o / "T1_VPAIR_PENDING").exists() and (o / "T1_DONE").exists()
                  and "V-pair waits" in out and calls(w) == ["train"], out[-500:])
        f2a = w / "train_runs/ptc_mech/F2a_s0"
        f2a.mkdir(parents=True)
        (f2a / "config.json").write_text("{}")
        rc, out = go(w, env, "T1p8", FAKE_VPAIR=second)
        v = json.load(open(o / "v_pair.json")) if (o / "v_pair.json").exists() else {}
        if name == "pending":
            check("4 started again with F2a: V-pair passes, PENDING removed", rc == 0 and v.get("passed") is True and v.get("a", "").endswith("F2a_s0")
                  and not (o / "T1_VPAIR_PENDING").exists() and calls(w) == ["train", "vpair"], (rc, v, calls(w), out[-300:]))
        else:
            check("5 started again with a failing V-pair: T1_VPAIR_FAILED, exit 1", rc == 1 and (o / "T1_VPAIR_FAILED").exists() and calls(w) == ["train", "vpair"],
                  (rc, calls(w), out[-300:]))


def t6():
    w, env = space("q1")
    rc, out = go(w, env, "T1q1", FAKE_TRAIN_SEC="1")
    o = w / "runs/ptc_mech/t1q1_s0"
    check("6 T1q1: T1_DONE, no V-pair", rc == 0 and (o / "T1_DONE").exists() and not (o / "v_pair.json").exists() and calls(w) == ["train"], out[-500:])


try:
    for t in (t1, t2, t3, t4_5, t6):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
