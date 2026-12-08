"""Test of the outside runner v2 (pm_outside_v2.py, pm_f2c_v2.py, run_pm_outside_v2.sh; Engineer V of 46e27070, Analyst and Designer (design 47),
2026-12-08; Coder). CPU. No result value is printed (keys, flags and shapes only).
  1 SHA256SUMS_pm_outside_v2 holds the new files; the passed sets unchanged; bash -n
  2 csha: the shipped f2c_c.json passes; a changed copy fails; a name missing from inputs.json fails
  3 f2cdev: finite at the diagnosis devices -> those devices; not finite at 1,2 and finite at 1,2,3 -> devices 1,2,3, added_device 3; both not finite ->
    skipped; diagnosis 1,2,3 not finite -> skipped with one attempt; f2c_vbench.json keys, the 37.2 rule line, devices.json's why names f2c_vbench.json;
    a bench out of order is refused
  4 vback F2c: a returned config equal to F2b s0 but for F2c's allowed keys, c_file.sha256 = this machine's c.json, passes; another c_file sha256 fails
    (c_file_sha256_equal false); E3 keeps pm_outside.py's record (no c_file keys)
  5 pm_f2c_v2.py bench: (a) the wrapper with a stand-in bench: last_step holds the LOG_KEYS and grad_norm of the last step_fn call, non-finite values as
    strings, step_fn restored; (b) a real CPU bench of 2 steps (batch 2, workers 0) on the mid4 data: the record has finite, devices, lambda_held,
    last_step with LOG_KEYS + grad_norm
  6 run_pm_outside_v2.sh with a fake python for the row modules: F2c not finite at 1,2 -> devices 1,2,3 through pm_f2c_v2.py bench, devices.json attempts
    (2) and f2c_vbench.json (added_device 3); F2c finite at 1,2 -> one attempt; a changed c.json stops the row (OUT_FAILED step 2); E3 end to end
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_outside_v2.py
"""
import hashlib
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
TD = Path(tempfile.mkdtemp(prefix="pm_outside_v2_", dir=base))
FAILS, N = [], [0]
C_REF = ROOT / "runs/ptc_mech/f2c_s0/c.json"


def sourced_env():
    p = subprocess.run(["bash", "-c", "source repro/env.sh >/dev/null 2>&1; env -0"], cwd=REPO, capture_output=True)
    env = dict(kv.split("=", 1) for kv in p.stdout.decode().split("\0") if "=" in kv)
    env.update(CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), OMP_NUM_THREADS="4")
    return env


ENV = sourced_env()


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-500:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def run(args, env=None):
    p = subprocess.run([str(PY)] + [str(x) for x in args], cwd=REPO, capture_output=True, text=True, env=env or ENV)
    return p.returncode, p.stdout + p.stderr


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(p):
    return json.load(open(p))


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_pm_outside_v2", "SHA256SUMS_pm_outside", "SHA256SUMS_pm_f2c", "SHA256SUMS_pm_lg", "SHA256SUMS_pm_t1",
                        "SHA256SUMS_pm_train1", "SHA256SUMS_pm_e6", "SHA256SUMS_pm_f2"], cwd=PM, capture_output=True, text=True)
    check("1 sha256 of the v2 set and the passed sets", p.returncode == 0, p.stdout[-300:] + p.stderr)
    names = {l.split()[1] for l in open(PM / "SHA256SUMS_pm_outside_v2") if l.strip()}
    check("1 SHA256SUMS_pm_outside_v2 files", names == {"pm_outside_v2.py", "pm_f2c_v2.py", "run_pm_outside_v2.sh", "tests/test_pm_outside_v2.py",
                                                         "README_pm_outside_v2.md"}, names)
    check("1 bash -n", subprocess.run(["bash", "-n", str(PM / "run_pm_outside_v2.sh")]).returncode == 0)


def t2():
    rc, out = run([PM / "pm_outside.py", "refs", "--out", TD / "refs"])
    check("2 refs made", rc == 0 and (TD / "refs/inputs.json").exists(), out[-300:])
    rc, out = run([PM / "pm_outside_v2.py", "csha", "--refdir", TD / "refs", "--name", "f2c_c.json", "--file", C_REF])
    check("2 csha: the shipped c.json passes", rc == 0, out[-200:])
    bad = TD / "c_bad.json"
    bad.write_bytes(C_REF.read_bytes() + b" ")
    rc, out = run([PM / "pm_outside_v2.py", "csha", "--refdir", TD / "refs", "--name", "f2c_c.json", "--file", bad])
    check("2 csha: a changed c.json fails", rc == 3, out[-200:])
    rc, out = run([PM / "pm_outside_v2.py", "csha", "--refdir", TD / "refs", "--name", "nothing.json", "--file", C_REF])
    check("2 csha: a name not in inputs.json fails", rc == 3, out[-200:])


def bench_json(p, devices, finite):
    p.write_text(json.dumps({"devices": devices, "finite": finite, "lambda_held": 1.0, "steps": 500,
                             "last_step": {"loss": 1.0 if finite else "nan", "grad_norm": 1.0}}))
    return p


def t3():
    cases = [("a", "1,2", [([1, 2], True)], [1, 2], None),
             ("b", "1,2", [([1, 2], False), ([1, 2, 3], True)], [1, 2, 3], 3),
             ("c", "1,2", [([1, 2], False), ([1, 2, 3], False)], None, 3),
             ("d", "1,2,3", [([1, 2, 3], False)], None, None)]
    for name, diag, benches, want, added in cases:
        d = TD / f"dev_{name}"
        d.mkdir()
        bs = [bench_json(d / f"bench_d{''.join(map(str, dv))}.json", dv, fin) for dv, fin in benches]
        rc, out = run([PM / "pm_outside_v2.py", "f2cdev", "--dir", d, "--diag", diag] + bs)
        dj, vb = (load(d / "devices.json"), load(d / "f2c_vbench.json")) if rc == 0 else ({}, {})
        ok = (rc == 0 and dj.get("devices") == want and bool(dj.get("skipped")) == (want is None) and "f2c_vbench.json" in dj.get("why", "")
              and dj.get("record") == "f2c_vbench.json" and [a["devices"] for a in dj.get("attempts", [])] == [b[0] for b in benches]
              and [a["finite"] for a in dj["attempts"]] == [b[1] for b in benches]
              and vb.get("added_device") == added and vb.get("diagnosis_devices") == [int(x) for x in diag.split(",")]
              and vb["diagnosis_bench"]["finite"] == benches[0][1] and "last_step" in vb["diagnosis_bench"]
              and (vb["added_bench"] is None) == (len(benches) == 1) and vb.get("devices") == want and vb.get("skipped") == (want is None)
              and "V-bench-F2c (학습 전)" in vb.get("rule_line_37_2", ""))
        check(f"3 f2cdev case {name}: devices {want}, added {added}", ok, (rc, sorted(dj), sorted(vb), out[-300:]))
    d = TD / "dev_e"
    d.mkdir()
    bs = [bench_json(d / "bench_d123.json", [1, 2, 3], True), bench_json(d / "bench_d12.json", [1, 2], False)]
    rc, out = run([PM / "pm_outside_v2.py", "f2cdev", "--dir", d, "--diag", "1,2"] + bs)
    check("3 f2cdev: benches out of order refused", rc != 0 and not (d / "devices.json").exists(), out[-200:])
    d = TD / "dev_f"
    d.mkdir()
    bs = [bench_json(d / "bench_d12.json", [1, 2], True), bench_json(d / "bench_d123.json", [1, 2, 3], True)]
    rc, out = run([PM / "pm_outside_v2.py", "f2cdev", "--dir", d, "--diag", "1,2"] + bs)
    check("3 f2cdev: a second bench after a finite first refused", rc != 0 and not (d / "devices.json").exists(), out[-200:])


def t4():
    back = TD / "back_f2c"
    shutil.copytree(ROOT / "train_runs/ptc_mech/F2b_s0", back, ignore=shutil.ignore_patterns("*.pt", "log.jsonl", "NONFINITE"))
    cb = load(back / "config.json")
    cb.update(arm="F2c", row="F2c: x", head="h", devices=[1, 2], device={"gpu": "other"}, host="h", c_file={"path": "/elsewhere/c.json", "sha256": sha(C_REF)},
              code_sha256=dict(cb["code_sha256"], **{"pm_f2c.py": "x"}), started_utc="t")
    (back / "config.json").write_text(json.dumps(cb))
    ib = load(back / "mid4_inputs.json")
    ib.update(cache="/elsewhere/cache", stats="/elsewhere/s.npz", actions_h5="/elsewhere/a.h5", utc="t")
    (back / "mid4_inputs.json").write_text(json.dumps(ib))
    rc, out = run([PM / "pm_outside_v2.py", "vback", "--row", "F2c", "--seed", 0, "--run", back, "--out", TD / "vb1.json"])
    r = load(TD / "vb1.json") if (TD / "vb1.json").exists() else {}
    check("4 vback F2c: allowed keys and this machine's c.json pass", rc == 0 and r.get("passed") and r.get("c_file_sha256_equal"), (rc, out[-300:]))
    cb["c_file"]["sha256"] = "0" * 64
    (back / "config.json").write_text(json.dumps(cb))
    rc, out = run([PM / "pm_outside_v2.py", "vback", "--row", "F2c", "--seed", 0, "--run", back, "--out", TD / "vb2.json"])
    r = load(TD / "vb2.json") if (TD / "vb2.json").exists() else {}
    check("4 vback F2c: another c.json fails", rc == 3 and r.get("passed") is False and r.get("c_file_sha256_equal") is False, (rc, out[-300:]))
    back = TD / "back_e3"
    shutil.copytree(ROOT / "train_runs/cloth_mid4/PTC_s1", back, ignore=shutil.ignore_patterns("*.pt", "log.jsonl"))
    cb = load(back / "config.json")
    cb.update(arm="E3", parameters=cb["parameters"] - 1, row="E3", device={"gpu": "other"}, host="h")
    (back / "config.json").write_text(json.dumps(cb))
    rc, out = run([PM / "pm_outside_v2.py", "vback", "--row", "E3", "--seed", 1, "--run", back, "--out", TD / "vb3.json"])
    r = load(TD / "vb3.json") if (TD / "vb3.json").exists() else {}
    check("4 vback E3: pm_outside.py's record, no c_file keys", rc == 0 and r.get("passed") and "c_file_sha256_equal" not in r, (rc, out[-300:]))


STANDIN = r'''
import json, sys, types, importlib.util
from pathlib import Path
import torch
spec = importlib.util.spec_from_file_location("pm_f2c_v2", sys.argv[1]); V = importlib.util.module_from_spec(spec); spec.loader.exec_module(V)
LT = types.SimpleNamespace(C=types.SimpleNamespace(LOG_KEYS=("a", "b")))
orig = lambda model, opt, x, act: torch.tensor([1.0, 2.0, 3.0]) if x == 0 else torch.tensor([float("nan"), float("inf"), 4.0])
LT.step_fn = orig
P = types.SimpleNamespace(write_json=lambda p, o: Path(p).write_text(json.dumps(o)))
V.F.setup = lambda: (P, LT)
def fake_bench(a):
    LT.step_fn(None, None, 0, None); v = LT.step_fn(None, None, 1, None)
    Path(a.out).write_text(json.dumps({"finite": bool(torch.isfinite(v).all()), "code_sha256": {"pm_f2c.py": "x"}})); return 0
V.F.cmd_bench = fake_bench
rc = V.main(["bench", "--out", sys.argv[2], "--device", "cpu"])
r = json.load(open(sys.argv[2]))
ls = r["last_step"]
print(json.dumps({"rc": rc, "keys": list(ls), "nan_str": ls["a"] == "nan", "inf_str": ls["b"] == "inf", "num": isinstance(ls["grad_norm"], float),
                  "restored": LT.step_fn is orig, "sha": "pm_f2c_v2.py" in r["code_sha256"] and "pm_f2c.py" in r["code_sha256"], "finite": r["finite"]}))
'''


def t5():
    (TD / "standin.py").write_text(STANDIN)
    rc, out = run([TD / "standin.py", PM / "pm_f2c_v2.py", TD / "b_standin.json"])
    try:
        r = json.loads(out.strip().split("\n")[-1])
    except (ValueError, IndexError):
        r = {}
    check("5a pm_f2c_v2 wrapper: last step kept, strings for nan/inf, step_fn restored",
          rc == 0 and r.get("keys") == ["a", "b", "grad_norm"] and r.get("nan_str") and r.get("inf_str") and r.get("num") and r.get("restored")
          and r.get("sha") and r.get("finite") is False, out[-400:])
    out_j = TD / "b_real.json"
    env = dict(ENV, PM_F2C_DEVICES="1,2", PM_F2C_C_FILE=str(C_REF), FT_DATA="/data/dinowm/data", PM_DATA="/data/dinowm/data")
    rc, out = run([PM / "pm_outside.py", "run", "--", PM / "pm_f2c_v2.py", "bench", "--steps", 2, "--batch", 2, "--workers", 0, "--device", "cpu",
                   "--out", out_j], env=env)
    r = load(out_j) if out_j.exists() else {}
    keys = list(r.get("last_step", {}))
    check("5b real CPU bench (2 steps): record keys", rc == 0 and isinstance(r.get("finite"), bool) and r.get("devices") == [1, 2] and r.get("lambda_held") == 1.0
          and len(keys) >= 2 and keys[-1] == "grad_norm", (rc, sorted(r), keys, out[-400:]))


FAKE = r'''#!/usr/bin/env bash
if [ "$1" = "-c" ]; then
  case "$2" in
    *get_device_properties*) echo "1|NVIDIA RTX PRO 6000 Blackwell|95|2.7.1+cu128"; exit 0 ;;
    *driver_version*) shift 2; out=${@: -1}; echo '{"card": "fake"}' > "$out"; exit 0 ;;
  esac
  exec __PY__ "$@"
fi
if [ "$1" = "-I" ] && [ "${2##*/}" = pm_outside.py ] && [ "$3" = run ]; then
  shift 3; [ "$1" = --record ] && shift 2; [ "$1" = -- ] && shift
  mod=${1##*/}; cmd=$2; shift 2
  declare -A A; while [ $# -gt 0 ]; do case "$1" in --init|--resume|--ckpt) A[${1#--}]=1; shift ;; --*) A[${1#--}]=$2; shift 2 ;; *) shift ;; esac; done
  echo "$mod $cmd ${A[m]:-}${PM_LG_R:-}${PM_F2C_DEVICES:-}" >> "$DINO_WORK/calls.log"
  case "$cmd" in
    train) row=${A[row]:-}; case "$mod" in pm_f2c.py) row=F2c ;; pm_lg.py) row=LG ;; pm_e3.py) row=E3 ;; pm_e6.py) row=E6 ;; esac
           run=$DINO_WORK/train_runs/ptc_mech/${row}_s${A[seed]}; mkdir -p "$run"; echo '{}' > "$run/config.json"; echo '{}' > "$run/log.jsonl"; echo '{}' > "$run/mid4_inputs.json"
           sleep "${FAKE_TRAIN_SEC:-6}"; for s in 53014 55053 57092 59131 61170; do echo w > "$run/weights_step$s.pt"; done; date > "$run/TRAIN_DONE"; exit 0 ;;
    bench) h=10; fin=true
           [ "$mod" = pm_f2c_v2.py ] && [ "$PM_F2C_DEVICES" = 1,2 ] && [ -z "${FAKE_FINITE12:-}" ] && fin=false
           dv=null; [ -n "${PM_F2C_DEVICES:-}" ] && dv="[${PM_F2C_DEVICES}]"
           echo "{\"projected_hours\": $h, \"finite\": $fin, \"devices\": $dv, \"lambda_held\": 1.0, \"steps\": 500, \"last_step\": {\"loss\": 1.0}}" > "${A[out]}"; exit 0 ;;
    *) echo '{"passed": true}' > "${A[out]}"; exit 0 ;;
  esac
fi
if [ "$1" = "-I" ] && [ "${2##*/}" = pm_outside.py ] && [ "$3" = early ]; then
  shift 3; declare -A A; while [ $# -gt 0 ]; do case "$1" in --*) A[${1#--}]=$2; shift 2 ;; *) shift ;; esac; done
  echo "early" >> "$DINO_WORK/calls.log"; echo '{"passed": true}' > "${A[out]}"; exit 0
fi
if [ "$1" = "-I" ] && [ "${2##*/}" = pm_outside.py ] && [ "$3" = pack ]; then
  shift 3; declare -A A; while [ $# -gt 0 ]; do case "$1" in --*) A[${1#--}]=$2; shift 2 ;; *) shift ;; esac; done
  mkdir -p "${A[out]}"; echo x > "${A[out]}/SHA256SUMS"; echo "pack" >> "$DINO_WORK/calls.log"; exit 0
fi
exec __PY__ "$@"
'''


def space(name, c_bytes=None):
    w = TD / name
    (w / "results").mkdir(parents=True)
    for r in ("ptc_mech", "cloth_mid4", "lc6_patch", "lehami_diss", "ptc_split"):
        os.symlink(ROOT / "results" / r, w / "results" / r)
    os.symlink(REPO, w / "thread0-clothsize")
    refs = w / "outside_refs"
    refs.mkdir()
    shutil.copyfile(C_REF, refs / "f2c_c.json")
    (refs / "inputs.json").write_text(json.dumps({"sha256": {"f2c_c.json": sha(C_REF)}}))
    if c_bytes is not None:
        (w / "runs/ptc_mech/f2c_s0").mkdir(parents=True)
        (w / "runs/ptc_mech/f2c_s0/c.json").write_bytes(c_bytes)
    (w / "data_ssd/cloth_mid4/cache").mkdir(parents=True)
    (w / "data_ssd/cloth_mid4/cache/CACHE_DONE").write_text("x")
    fake = w / "fakepy"
    fake.write_text(FAKE.replace("__PY__", str(PY)))
    fake.chmod(0o755)
    return w, dict(ENV, DINO_WORK=str(w), DATASET_DIR="/data/dinowm/data", PM_PY=str(fake), RUN_ID="t1", CUDA_VISIBLE_DEVICES="0")


def go(env, *args, **extra):
    p = subprocess.run(["bash", str(PM / "run_pm_outside_v2.sh")] + list(args), capture_output=True, text=True, env=dict(env, **extra))
    return p.returncode, p.stdout + p.stderr


def calls(w):
    f = w / "calls.log"
    return f.read_text().split("\n")[:-1] if f.exists() else []


def t6():
    w, env = space("f2c")
    rc, out = go(env, "F2c", "1,2", FAKE_TRAIN_SEC="1")
    o = w / "runs/ptc_mech/f2c_s0"
    dj = load(o / "devices.json") if (o / "devices.json").exists() else {}
    vb = load(o / "f2c_vbench.json") if (o / "f2c_vbench.json").exists() else {}
    check("6 F2c: not finite at 1,2 -> devices 1,2,3, attempts 2, f2c_vbench added 3",
          rc == 0 and dj.get("devices") == [1, 2, 3] and len(dj.get("attempts", [])) == 2 and vb.get("added_device") == 3
          and "pm_f2c_v2.py bench 1,2" in calls(w) and "pm_f2c_v2.py bench 1,2,3" in calls(w) and "pm_f2c.py train 1,2,3" in calls(w)
          and (w / "runs/ptc_mech/f2c_s0/OUT_DONE").exists(), (rc, calls(w), out[-400:]))
    w, env = space("f2c_fin")
    rc, out = go(env, "F2c", "1,2", FAKE_TRAIN_SEC="1", FAKE_FINITE12="1")
    o = w / "runs/ptc_mech/f2c_s0"
    dj = load(o / "devices.json") if (o / "devices.json").exists() else {}
    vb = load(o / "f2c_vbench.json") if (o / "f2c_vbench.json").exists() else {}
    check("6 F2c: finite at 1,2 -> one attempt, no added device", rc == 0 and dj.get("devices") == [1, 2] and len(dj.get("attempts", [])) == 1
          and vb.get("added_device") is None and "pm_f2c.py train 1,2" in calls(w), (rc, calls(w), out[-400:]))
    w, env = space("f2c_badc", c_bytes=C_REF.read_bytes() + b" ")
    rc, out = go(env, "F2c", "1,2", FAKE_TRAIN_SEC="1")
    f = w / "runs/ptc_mech/f2c_s0/OUT_FAILED"
    check("6 F2c: a changed c.json stops the row before the checks", rc == 1 and f.exists() and f.read_text().startswith("2 c.json")
          and not any(c.startswith("pm_f2c") for c in calls(w)), (rc, calls(w), out[-300:]))
    w, env = space("e3")
    rc, out = go(env, "E3")
    check("6 E3 end to end", rc == 0 and (w / "runs/ptc_mech/e3_s1/OUT_DONE").exists() and calls(w) == ["pm_e3.py info ", "pm_e3.py vnop ", "pm_e3.py bench ",
          "pm_e3.py train ", "early", "pack"], (rc, calls(w), out[-400:]))


try:
    for t in (t1, t2, t3, t4, t5, t6):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
