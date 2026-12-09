"""Test of the rows R1 and R1b of the PT-C mechanism design (pm_r1.py, run_pm_r1.sh; design results/lab/design/20261208_ptc_mechanism/design.md 27.1, 27.6;
Coder 2026-12-08). CPU, small (8 clips, 3 steps, no DataLoader workers, four torch threads); the real mid4 cache, C's config and E3's config. Outputs go to a
temporary folder (run_test_clean.py, disk). No result value is read or printed.
  1 the passed files used are unchanged (ptc_split rs_train.py and rs_models.py; cloth_mid4 SHA256SUMS_m4_stage1; lc6_patch stage0 / stage1);
    SHA256SUMS_pm_r1 holds the new files; run_pm_r1.sh passes bash -n
  2 info: R1's weights equal C's (PT-C) and R1b's equal E3's (QModel) of seed 0, every tensor
  3 V-tf passes (frame 4's input equals the self-fed one; later inputs are real frames; R1b has no p term)
  4 training each row for 3 steps (CPU): config.json with the arm (TF / TFQ), the row and the code sha256 of m4_train.py and pm_r1.py (and rs_train's own);
    the log is finite; V-pair of R1 against C mid4 seed 0 and of R1b against E3 seed 0 differs only in the allowed and the test-only keys, shared tensors equal
  5 run_pm_r1.sh stops on another card and without the V-pair reference; trains nothing
usage: CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_r1.py
"""
import json
import math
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
TD = Path(tempfile.mkdtemp(prefix="pm_r1_", dir=base))
FAILS, N = [], [0]
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), OMP_NUM_THREADS="4")


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-600:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def run(args, cwd=REPO, env=None):
    p = subprocess.run([str(PY)] + [str(x) for x in args], cwd=cwd, capture_output=True, text=True, env=env or ENV)
    return p.returncode, p.stdout + p.stderr


def load(p):
    return json.load(open(p))


def t1():
    line = [l for l in open(ROOT / "results/ptc_split/SHA256SUMS") if l.strip().endswith((" rs_train.py", " rs_models.py"))]
    p = subprocess.run(["sha256sum", "-c", "-"], cwd=ROOT / "results/ptc_split", input="".join(line), capture_output=True, text=True)
    check("1 rs_train.py, rs_models.py unchanged", len(line) == 2 and p.returncode == 0)
    for d, files in ((ROOT / "results/cloth_mid4", ["SHA256SUMS_m4_stage1"]), (ROOT / "results/lc6_patch", ["SHA256SUMS_stage0", "SHA256SUMS_stage1"]),
                     (PM, ["SHA256SUMS_pm_r1"])):
        p = subprocess.run(["sha256sum", "-c"] + files, cwd=d, capture_output=True, text=True)
        check(f"1 {d.name} {' '.join(files)}", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(PM / "SHA256SUMS_pm_r1") if l.strip()}
    check("1 SHA256SUMS_pm_r1 files", names == {"pm_r1.py", "run_pm_r1.sh", "tests/test_pm_r1.py", "README_pm_r1.md"}, names)
    check("1 bash -n run_pm_r1.sh", subprocess.run(["bash", "-n", str(PM / "run_pm_r1.sh")]).returncode == 0)


def t2_3():
    rc, out = run([PM / "pm_r1.py", "info", "--out", TD / "info.json"])
    r = load(TD / "info.json")
    check("2 info", rc == 0 and r["passed"] and r["R1"]["arm"] == "TF" and r["R1b"]["arm"] == "TFQ", out[-300:])
    rc, out = run([PM / "pm_r1.py", "vtf", "--out", TD / "v_tf.json"])
    check("3 V-tf", rc == 0 and load(TD / "v_tf.json")["passed"], out[-300:])


TRAIN = r'''
import json, sys
from pathlib import Path
import torch
torch.set_num_threads(4)
sys.path.insert(0, sys.argv[1])
import pm_r1
P, LT, RT = pm_r1.setup()
row, out = sys.argv[2], Path(sys.argv[3])
P.write_json(out / "mid4_inputs.json", pm_r1.MT.inputs_record())
rc = LT.main(pm_r1.train_argv(row, 0, out) + ["--steps", "3", "--ckpt_steps", "3", "--device", "cpu", "--workers", "0", "--max_clips", "8", "--log_every", "1",
                                             "--val_every", "1000", "--val_batches", "1", "--save_every", "1000"])
print(json.dumps({"rc": rc}))
'''


def t4():
    (TD / "train.py").write_text(TRAIN)
    test_only = {"steps", "ckpt_steps", "max_clips", "train_clips", "val_clips"}
    for row, arm, ref in (("R1", "TF", ROOT / "train_runs/cloth_mid4/PTC_s0"), ("R1b", "TFQ", ROOT / "train_runs/ptc_mech/E3_s0")):
        d = TD / "train" / f"{row}_s0"
        d.mkdir(parents=True)
        rc, out = run([TD / "train.py", PM, row, d])
        check(f"4 {row} train ran", rc == 0 and (d / "config.json").exists(), out[-400:])
        if not (d / "config.json").exists():
            continue
        c = load(d / "config.json")
        check(f"4 {row} config", c["arm"] == arm and row in c["row"] and {"m4_train.py", "pm_r1.py", "rs_train.py", "rs_models.py"} <= set(c["code_sha256"]), c.get("arm"))
        recs = [json.loads(l) for l in open(d / "log.jsonl") if l.strip()]
        tr = [r for r in recs if "loss" in r]
        check(f"4 {row} log finite", tr and all(math.isfinite(r["loss"]) for r in tr), tr[:1])
        if not (ref / "config.json").exists():
            check(f"4 {row} V-pair reference exists", False, str(ref))
            continue
        rc, out = run([PM / "pm_r1.py", "vpair", "--run", d, "--ref", ref, "--out", TD / f"v_pair_{row}.json"])
        v = load(TD / f"v_pair_{row}.json")
        check(f"4 {row} V-pair", set(v["config_keys_not_allowed"]) <= test_only and v["shared_tensors_equal"] and v["seed_equal"] and not v["mid4_inputs_keys_not_allowed"]
              and v["parameters"][0] == v["parameters"][1], v)


FAKE = '''#!/usr/bin/env bash
if [ "$1" = "-c" ]; then case "$2" in *get_device_name*) echo "NVIDIA GeForce RTX 3060"; exit 0 ;; esac; fi
exec __PY__ "$@"
'''


def t5():
    fake = TD / "fakepy"
    fake.write_text(FAKE.replace("__PY__", str(PY)))
    fake.chmod(0o755)
    w = TD / "w"
    for sub in ("results", "runs/cloth_mid4/stage1", "train_runs/cloth_mid4"):
        (w / sub).mkdir(parents=True, exist_ok=True)
    for name in ("ptc_mech", "cloth_mid4", "lc6_patch", "ptc_split"):
        os.symlink(ROOT / "results" / name, w / "results" / name)
    os.symlink(REPO, w / "thread0-clothsize")
    (w / "runs/cloth_mid4/stage1/STAGE1_DONE").write_text("x\n")
    env = dict(ENV, DINO_WORK=str(w), PM_PY=str(fake))
    p = subprocess.run(["bash", str(PM / "run_pm_r1.sh"), "R1", "0"], capture_output=True, text=True, env=env)
    msg = (w / "runs/ptc_mech/r1_s0/R1_FAILED").read_text() if (w / "runs/ptc_mech/r1_s0/R1_FAILED").exists() else ""
    check("5 stops without the V-pair reference", p.returncode != 0 and "V-pair's reference" in msg, msg)
    os.symlink(ROOT / "train_runs/cloth_mid4/PTC_s0", w / "train_runs/cloth_mid4/PTC_s0")
    p = subprocess.run(["bash", str(PM / "run_pm_r1.sh"), "R1", "0"], capture_output=True, text=True, env=env)
    msg = (w / "runs/ptc_mech/r1_s0/R1_FAILED").read_text() if (w / "runs/ptc_mech/r1_s0/R1_FAILED").exists() else ""
    check("5 stops on another card", p.returncode != 0 and "training card must be" in msg, msg)
    check("5 nothing trained", not (w / "train_runs/ptc_mech").exists())


try:
    for t in (t1, t2_3, t4, t5):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
