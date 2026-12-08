"""Test of the outside runner (pm_outside.py, run_pm_outside.sh; design 20, 44, 45; Coder 2026-12-08). CPU. No result value is printed.
  1 SHA256SUMS_pm_outside holds the new files; the row code's SHA256SUMS unchanged; bash -n
  2 refs (this machine): the shipped folder has the mid4 inputs, f2c_c.json, the reference configs of F2c, LG, T1p8, E3, E6 (no device, host) and inputs.json
    with every file's sha256
  3 prep (2 episodes, CPU): the copied files are bit-equal to this machine's; the encoded tokens of the 2 episodes are within relative 1e-2 of this machine's
    cache rows per frame (V-out-token's tolerance; this machine's rows were made on another card); outside_cache.json and token_sample.npz; a changed shipped
    file stops prep
  4 run: TF32 off in the called module, its argv passed, precision.json written, the module's exit code returned
  5 early: a config equal to the reference but for device, host and time passes; a changed batch fails; T1q8 is skipped (pass)
  6 vback: a run equal to this machine's reference but for the outside paths passes; another cache index sha256 fails
  7 pack: the upload folder holds the five checkpoints, config, log, inputs, the row's records under runs/, env.txt, SHA256SUMS; no DINO_WORK path in the text
  8 run_pm_outside.sh with a fake python for the row modules: E3 end to end (OUT_DONE, the upload folder); F2c with a bench not finite at 1,2 -> devices 1,2,3;
    LG r 16 over 48 h -> r 4; T1q8 m 8 over -> m 4 and m.json; a failing early check stops the training; a non-finite loss -> OUT_DIVERGED and status.json
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -p MemoryMax=8G python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python \
         results/ptc_mech/tests/test_pm_outside.py
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PM = HERE.parent
ROOT = PM.parents[1]
PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
REPO = ROOT / "thread0-clothsize"
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="pm_outside_", dir=base))
FAILS, N = [], [0]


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
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_pm_outside", "SHA256SUMS_pm_f2c", "SHA256SUMS_pm_lg", "SHA256SUMS_pm_t1", "SHA256SUMS_pm_train1",
                        "SHA256SUMS_pm_e6", "SHA256SUMS_pm_f2"], cwd=PM, capture_output=True, text=True)
    check("1 sha256 of the row code and pm_outside", p.returncode == 0, p.stdout[-300:] + p.stderr)
    names = {l.split()[1] for l in open(PM / "SHA256SUMS_pm_outside") if l.strip()}
    check("1 SHA256SUMS_pm_outside files", names == {"pm_outside.py", "run_pm_outside.sh", "tests/test_pm_outside.py", "README_pm_outside.md"}, names)
    check("1 bash -n", subprocess.run(["bash", "-n", str(PM / "run_pm_outside.sh")]).returncode == 0)


def t2():
    rc, out = run([PM / "pm_outside.py", "refs", "--out", TD / "refs"])
    m = load(TD / "refs" / "inputs.json") if (TD / "refs" / "inputs.json").exists() else {"sha256": {}}
    want = {"index.json", "train_actions.npy", "mid4_actions.h5", "mid4_actions.json", "token_stats.npz", "token_stats.npz.json", "f2c_c.json",
            "F2c_s0_ref_config.json", "LG_s0_ref_config.json", "T1p8_s0_ref_config.json", "E3_s1_ref_config.json", "E6_s1_ref_config.json"}
    ok = rc == 0 and set(m["sha256"]) == want and all(sha(TD / "refs" / f) == h for f, h in m["sha256"].items())
    ok = ok and all("device" not in load(TD / "refs" / f) and "host" not in load(TD / "refs" / f) for f in want if f.endswith("_ref_config.json"))
    ok = ok and sha(TD / "refs" / "index.json") == sha(ROOT / "data_ssd/cloth_mid4/cache/index.json")
    check("2 refs", ok, (sorted(set(m["sha256"]) ^ want), out[-300:]))


VTOK = r'''
import json, sys, numpy as np
a = np.load(sys.argv[1], mmap_mode="r"); b = np.load(sys.argv[2], mmap_mode="r")
idx = json.load(open(sys.argv[3]))["sets"]["train"]["episodes"][:2]
worst = 0.0
for e in idx:
    for f in range(e["n_obs"]):
        x = a[e["offset"] + f].astype(np.float32); y = b[e["offset"] + f].astype(np.float32)
        worst = max(worst, float(np.linalg.norm(x - y) / np.linalg.norm(y)))
print("RESULT " + json.dumps({"within_1e-2": worst <= 1e-2}))
'''


def t3():
    m4 = TD / "m4"
    env = dict(ENV, M4_DATA=str(m4), FT_DATA="/data/dinowm/data")
    rc, out = run([PM / "pm_outside.py", "prep", "--refdir", TD / "refs", "--device", "cpu", "--workers", "0", "--max_episodes", "2"], env=env)
    ok = rc == 0 and (m4 / "cache/CACHE_DONE").exists() and (m4 / "outside_cache.json").exists() and (m4 / "token_sample.npz").exists()
    ok = ok and all(sha(m4 / rel) == sha(ROOT / "data_ssd/cloth_mid4" / rel) for rel in ("cache/index.json", "cache/train_actions.npy", "mid4_actions.h5",
                                                                                    "token_stats.npz"))
    check("3 prep: files and copies", ok, out[-500:])
    (TD / "vtok.py").write_text(VTOK)
    rc, o2 = run([TD / "vtok.py", m4 / "cache/train_tokens.npy", ROOT / "data_ssd/cloth_mid4/cache/train_tokens.npy", m4 / "cache/index.json"])
    line = [l for l in o2.split("\n") if l.startswith("RESULT ")]
    r = json.loads(line[-1][7:]) if line else {}
    check("3 prep: encoded tokens within relative 1e-2 of this machine's rows", r.get("within_1e-2") is True, o2[-300:])
    bad = TD / "refs_bad"
    shutil.copytree(TD / "refs", bad)
    (bad / "token_stats.npz").write_bytes(b"changed")
    rc, out = run([PM / "pm_outside.py", "prep", "--refdir", bad, "--device", "cpu", "--workers", "0", "--max_episodes", "1"], env=dict(env, M4_DATA=str(TD / "m4b")))
    check("3 prep: a changed shipped file stops", rc != 0 and "sha256 differs" in out, out[-200:])


MOD = r'''
import json, sys, torch
json.dump({"matmul": torch.backends.cuda.matmul.allow_tf32, "cudnn": torch.backends.cudnn.allow_tf32, "argv": sys.argv[1:]}, open(sys.argv[1], "w"))
sys.exit(int(sys.argv[2]))
'''


def t4():
    (TD / "mod.py").write_text(MOD)
    rc, out = run([PM / "pm_outside.py", "run", "--record", TD / "rec", "--", TD / "mod.py", TD / "seen.json", "0", "--x", "y"])
    s = load(TD / "seen.json") if (TD / "seen.json").exists() else {}
    p = load(TD / "rec" / "precision.json") if (TD / "rec" / "precision.json").exists() else {}
    check("4 run: TF32 off, argv passed, precision.json", rc == 0 and s.get("matmul") is False and s.get("cudnn") is False and s.get("argv")[-2:] == ["--x", "y"]
          and p.get("matmul_allow_tf32") is False and p.get("cudnn_allow_tf32") is False, (s, p, out[-200:]))
    rc, out = run([PM / "pm_outside.py", "run", "--", TD / "mod.py", TD / "seen2.json", "3"])
    check("4 run: exit code returned", rc == 3, out[-200:])


def fake_root(name):
    w = TD / name
    (w / "results").mkdir(parents=True)
    for r in ("ptc_mech", "cloth_mid4", "lc6_patch", "lehami_diss", "ptc_split"):
        os.symlink(ROOT / "results" / r, w / "results" / r)
    os.symlink(REPO, w / "thread0-clothsize")
    return w


def t5_6():
    w = fake_root("early")
    env = dict(ENV, DINO_WORK=str(w))
    run_dir = w / "train_runs/ptc_mech/E3_s1"
    run_dir.mkdir(parents=True)
    ref = load(TD / "refs" / "E3_s1_ref_config.json")
    c = dict(ref, device={"gpu": "other"}, host="x", started_utc="t", arm="E3", parameters=ref["parameters"] - 1, row="E3", code_sha256={"x": 1})
    (run_dir / "config.json").write_text(json.dumps(c))
    rc, out = run([PM / "pm_outside.py", "early", "--row", "E3", "--seed", 1, "--refdir", TD / "refs", "--out", TD / "early.json"], env=env)
    check("5 early: allowed differences pass", rc == 0 and load(TD / "early.json")["passed"], out[-300:])
    (run_dir / "config.json").write_text(json.dumps(dict(c, batch=4)))
    rc, out = run([PM / "pm_outside.py", "early", "--row", "E3", "--seed", 1, "--refdir", TD / "refs", "--out", TD / "early2.json"], env=env)
    check("5 early: another batch fails", rc == 3 and load(TD / "early2.json")["not_allowed"] == ["batch"], out[-300:])
    rc, out = run([PM / "pm_outside.py", "early", "--row", "T1q8", "--seed", 0, "--refdir", TD / "refs", "--out", TD / "early3.json"], env=env)
    check("5 early: T1q8 skipped", rc == 0 and "skipped" in load(TD / "early3.json"), out[-200:])
    back = TD / "back"
    shutil.copytree(ROOT / "train_runs/cloth_mid4/PTC_s1", back, ignore=shutil.ignore_patterns("*.pt", "log.jsonl"))
    cb = load(back / "config.json")
    cb.update(arm="E3", parameters=cb["parameters"] - 1, row="E3", device={"gpu": "other"}, host="h")
    (back / "config.json").write_text(json.dumps(cb))
    ib = load(back / "mid4_inputs.json")
    ib.update(cache="/elsewhere/cache", stats="/elsewhere/s.npz", actions_h5="/elsewhere/a.h5", utc="t")
    (back / "mid4_inputs.json").write_text(json.dumps(ib))
    rc, out = run([PM / "pm_outside.py", "vback", "--row", "E3", "--seed", 1, "--run", back, "--out", TD / "vback.json"])
    check("6 vback: outside paths allowed", rc == 0 and load(TD / "vback.json")["passed"], (load(TD / "vback.json"), out[-200:]))
    ib["cache_index_sha256"] = "0" * 64
    (back / "mid4_inputs.json").write_text(json.dumps(ib))
    rc, out = run([PM / "pm_outside.py", "vback", "--row", "E3", "--seed", 1, "--run", back, "--out", TD / "vback2.json"])
    check("6 vback: another cache index fails", rc == 3 and load(TD / "vback2.json")["cache_index_equal"] is False, out[-200:])


def t7():
    w = fake_root("pack")
    run_dir = w / "train_runs/ptc_mech/E6_s1"
    rdir = w / "runs/ptc_mech/e6_s1"
    m4 = w / "data_ssd/cloth_mid4"
    for d in (run_dir, rdir, m4):
        d.mkdir(parents=True)
    for s in (53014, 55053, 57092, 59131, 61170):
        (run_dir / f"weights_step{s}.pt").write_bytes(b"w")
    (run_dir / "config.json").write_text(json.dumps({"path": str(w / "x")}))
    (run_dir / "log.jsonl").write_text("{}\n")
    (run_dir / "mid4_inputs.json").write_text(json.dumps({"cache": str(w / "data_ssd/cloth_mid4/cache")}))
    (rdir / "run.json").write_text("{}")
    (rdir / "bench.json").write_text(json.dumps({"p": str(w)}))
    (m4 / "outside_cache.json").write_text("{}")
    np.savez(m4 / "token_sample.npz", tokens=np.zeros(1))
    env = dict(ENV, DINO_WORK=str(w), M4_DATA=str(m4))
    up = w / "upload/runs/E6_s1_card_id"
    rc, out = run([PM / "pm_outside.py", "pack", "--row", "E6", "--seed", 1, "--out", up], env=env)
    files = {str(p.relative_to(up)) for p in up.rglob("*") if p.is_file()} if up.exists() else set()
    want = {f"weights_step{s}.pt" for s in (53014, 55053, 57092, 59131, 61170)} | {"config.json", "log.jsonl", "mid4_inputs.json", "outside_cache.json",
                                                                                     "token_sample.npz", "runs/run.json", "runs/bench.json", "env.txt", "SHA256SUMS"}
    text = "".join((up / f).read_text() for f in files if f.endswith((".json", ".jsonl", ".txt")))
    check("7 pack: files", rc == 0 and files == want, (sorted(files ^ want), out[-300:]))
    check("7 pack: no DINO_WORK path in the text", str(w) not in text and "$DINO_WORK" in text)
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=up, capture_output=True, text=True)
    check("7 pack: SHA256SUMS", p.returncode == 0, p.stdout[-200:])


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
           if [ -n "${FAKE_NONFINITE:-}" ]; then echo x > "$run/NONFINITE"; exit 1; fi
           sleep "${FAKE_TRAIN_SEC:-6}"; for s in 53014 55053 57092 59131 61170; do echo w > "$run/weights_step$s.pt"; done; date > "$run/TRAIN_DONE"; exit 0 ;;
    bench) h=10; fin=true
           [ "$mod" = pm_lg.py ] && [ "$PM_LG_R" = 16 ] && h=60
           [ "$mod" = pm_t1.py ] && [ "${A[m]}" = 8 ] && h=60
           [ "$mod" = pm_f2c.py ] && [ "$PM_F2C_DEVICES" = 1,2 ] && fin=false
           echo "{\"projected_hours\": $h, \"finite\": $fin}" > "${A[out]}"; exit 0 ;;
    *) echo '{"passed": true}' > "${A[out]}"; exit 0 ;;
  esac
fi
if [ "$1" = "-I" ] && [ "${2##*/}" = pm_outside.py ] && [ "$3" = early ]; then
  shift 3; declare -A A; while [ $# -gt 0 ]; do case "$1" in --*) A[${1#--}]=$2; shift 2 ;; *) shift ;; esac; done
  echo "early" >> "$DINO_WORK/calls.log"; ok=${FAKE_EARLY:-true}; echo "{\"passed\": $ok}" > "${A[out]}"; [ "$ok" = true ] && exit 0 || exit 3
fi
if [ "$1" = "-I" ] && [ "${2##*/}" = pm_outside.py ] && [ "$3" = pack ]; then
  shift 3; declare -A A; while [ $# -gt 0 ]; do case "$1" in --*) A[${1#--}]=$2; shift 2 ;; *) shift ;; esac; done
  mkdir -p "${A[out]}"; echo x > "${A[out]}/SHA256SUMS"; echo "pack" >> "$DINO_WORK/calls.log"; exit 0
fi
exec __PY__ "$@"
'''


def space(name):
    w = fake_root(name)
    (w / "outside_refs").mkdir()
    (w / "outside_refs/inputs.json").write_text("{}")
    (w / "outside_refs/f2c_c.json").write_text("{}")
    (w / "data_ssd/cloth_mid4/cache").mkdir(parents=True)
    (w / "data_ssd/cloth_mid4/cache/CACHE_DONE").write_text("x")
    fake = w / "fakepy"
    fake.write_text(FAKE.replace("__PY__", str(PY)))
    fake.chmod(0o755)
    return w, dict(ENV, DINO_WORK=str(w), DATASET_DIR="/data/dinowm/data", PM_PY=str(fake), RUN_ID="t1", CUDA_VISIBLE_DEVICES="0")


def go(env, *args, **extra):
    p = subprocess.run(["bash", str(PM / "run_pm_outside.sh")] + list(args), capture_output=True, text=True, env=dict(env, **extra))
    return p.returncode, p.stdout + p.stderr


def calls(w):
    f = w / "calls.log"
    return f.read_text().split("\n")[:-1] if f.exists() else []


def t8():
    w, env = space("e3")
    rc, out = go(env, "E3")
    o = w / "runs/ptc_mech/e3_s1"
    up = list((w / "upload/runs").glob("E3_s1_*_t1")) if (w / "upload/runs").exists() else []
    check("8 E3 end to end", rc == 0 and (o / "OUT_DONE").exists() and len(up) == 1 and calls(w) == ["pm_e3.py info ", "pm_e3.py vnop ", "pm_e3.py bench ",
          "pm_e3.py train ", "early", "pack"], (rc, calls(w), out[-400:]))
    w, env = space("f2c")
    rc, out = go(env, "F2c", "1,2", FAKE_TRAIN_SEC="1")
    o = w / "runs/ptc_mech/f2c_s0"
    check("8 F2c: not finite at 1,2 -> devices 1,2,3", rc == 0 and load(o / "devices.json")["devices"] == [1, 2, 3] and "pm_f2c.py train 1,2,3" in calls(w),
          (rc, calls(w), out[-300:]))
    w, env = space("lg")
    rc, out = go(env, "LG", FAKE_TRAIN_SEC="1")
    o = w / "runs/ptc_mech/lg_s0"
    check("8 LG: r 16 over -> r 4, V-spd x 5", rc == 0 and load(o / "r.json")["r"] == 4 and "pm_lg.py train 4" in calls(w)
          and sum(1 for c in calls(w) if c.startswith("pm_lg.py vspd")) == 6, (rc, calls(w), out[-300:]))
    w, env = space("t1")
    rc, out = go(env, "T1q8", FAKE_TRAIN_SEC="1")
    mj = w / "runs/ptc_mech/t1q8_s0/m.json"
    check("8 T1q8: m 8 over -> m 4, m.json", rc == 0 and mj.exists() and load(mj)["m"] == 4 and "pm_t1.py train 4" in calls(w), (rc, calls(w), out[-300:]))
    w, env = space("early_fail")
    rc, out = go(env, "E6", FAKE_EARLY="false", FAKE_TRAIN_SEC="20")
    check("8 a failing early check stops the training", rc == 1 and "V-recipe at the start" in (w / "runs/ptc_mech/e6_s1/OUT_FAILED").read_text()
          and not (w / "train_runs/ptc_mech/E6_s1/TRAIN_DONE").exists(), (rc, out[-300:]))
    w, env = space("div")
    rc, out = go(env, "E3", FAKE_NONFINITE="1")
    o = w / "runs/ptc_mech/e3_s1"
    check("8 non-finite -> OUT_DIVERGED, status.json, packed", rc == 2 and (o / "OUT_DIVERGED").exists() and load(o / "status.json")["diverged"] == ["E3_s1"]
          and "pack" in calls(w), (rc, calls(w), out[-300:]))


try:
    for t in (t1, t2, t3, t4, t5_6, t7, t8):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
