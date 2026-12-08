"""Test of the row E6 of the PT-C mechanism design (pm_e6.py, run_pm_e6.sh; design results/lab/design/20261208_ptc_mechanism/design.md 3.2, 6.1, 7, 9e5a33c5;
Coder 2026-12-08). CPU, small (8 training clips, no DataLoader workers, four torch threads), dino_wm env, the real mid4 cache and M's config. Outputs go to
a temporary folder (run_test_clean.py, disk). No result value is read or printed.
  1 the passed files used are unchanged (cloth_mid4 SHA256SUMS_m4_m_v2, SHA256SUMS_m4_m, SHA256SUMS_m4_stage1; lc6_patch stage0 / stage1); SHA256SUMS_pm_e6
    holds the new files; run_pm_e6.sh passes bash -n
  2 info: E6 has M's parameters plus the head (404 x 404 + 404); the shared tensors of E6 and M (seed 0) are equal and equal M mid4 seed 0's config value
  3 V-delta passes
  4 training: lc6p_train train through pm_e6.setup for 3 steps on 8 clips (CPU) writes config.json with arm E6, the row and the added code sha256 and
    e6_inputs.json; the log is finite; the head is no longer 0 at step 3; V-one-change against M mid4 seed 0 differs only in the allowed keys and the
    test-only ones (steps, ckpt_steps, max_clips, train_clips, val_clips), with the shared tensors and the first three batches equal; arm M still builds M
  5 m4_mmodel_v2.run_batch (the evaluation path) runs on E6; with the head 0 every rollout step and one step is the copy of its input frame (bit-equal)
  6 run_pm_e6.sh stops on another card and trains nothing
usage: CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_e6.py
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
TD = Path(tempfile.mkdtemp(prefix="pm_e6_", dir=base))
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
    for d, files in ((ROOT / "results/cloth_mid4", ["SHA256SUMS_m4_m_v2", "SHA256SUMS_m4_m", "SHA256SUMS_m4_stage1"]),
                     (ROOT / "results/lc6_patch", ["SHA256SUMS_stage0", "SHA256SUMS_stage1"]), (PM, ["SHA256SUMS_pm_e6"])):
        p = subprocess.run(["sha256sum", "-c"] + files, cwd=d, capture_output=True, text=True)
        check(f"1 {d.name} {' '.join(files)}", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(PM / "SHA256SUMS_pm_e6") if l.strip()}
    check("1 SHA256SUMS_pm_e6 files", names == {"pm_e6.py", "run_pm_e6.sh", "tests/test_pm_e6.py", "README_pm_e6.md"}, names)
    check("1 bash -n run_pm_e6.sh", subprocess.run(["bash", "-n", str(PM / "run_pm_e6.sh")]).returncode == 0)


def t2():
    rc, out = run([PM / "pm_e6.py", "info", "--seed", "0", "--out", TD / "info.json"])
    r = load(TD / "info.json")
    c0 = load(ROOT / "train_runs/cloth_mid4/M_s0/config.json")
    check("2 info: shared equal", rc == 0 and r["passed"], out)
    check("2 info: parameters", r["M_parameters"] == c0["parameters"] and r["E6_parameters"] == c0["parameters"] + 404 * 404 + 404, r)


def t3():
    rc, out = run([PM / "pm_e6.py", "vdelta", "--out", TD / "v_delta.json"])
    check("3 V-delta", rc == 0 and load(TD / "v_delta.json")["passed"], out)


TRAIN = r'''
import json, sys
from pathlib import Path
import torch
torch.set_num_threads(4)
sys.path.insert(0, sys.argv[1])
import pm_e6
P, LT, MM = pm_e6.setup()
out = Path(sys.argv[2])
P.write_json(out / "mid4_inputs.json", pm_e6.MT.inputs_record())
m0 = pm_e6.emodel_class(MM)(0)
P.write_json(out / "e6_inputs.json", {"row": "E6", "seed": 0, "first_batches": pm_e6.T1.first_batches(LT, 0)})
rc = LT.main(pm_e6.train_argv(0, out) + ["--steps", "3", "--ckpt_steps", "3", "--device", "cpu", "--workers", "0", "--max_clips", "8", "--log_every", "1",
                                        "--val_every", "1000", "--val_batches", "1", "--save_every", "1000"])
sd = torch.load(out / "weights_step3.pt", map_location="cpu", weights_only=False)
moved = bool((sd["delta_head.weight"] != 0).any())
m = LT.M.build("PT", "M", 0)
# the evaluation path with the head 0
e = LT.M.build("PT", "E6", 0)
ds = LT.Clips(13)
tr, _ = LT.C.split_clips(len(ds), 0)
batch = torch.utils.data.default_collate([ds[i] for i in tr[:2]])
x, act = LT.prepare(batch, torch.device("cpu"), LT.Standardize("PT", torch.device("cpu")))
b = x.shape[0]
Z = x.reshape(b, 13, -1)
with torch.no_grad():
    A = torch.stack([e.action_encoder(act[:, t:t + 1]).reshape(b, -1) for t in range(13)], 1)
    roll, one = MM.run_batch(e, Z, A)
copy_roll = all(bool(torch.equal(roll[:, k], Z[:, 3])) for k in range(9))
copy_one = all(bool(torch.equal(one[:, k - 4], Z[:, k - 1])) for k in range(4, 13))
print(json.dumps({"rc": rc, "moved": moved, "m_type": type(m).__name__, "copy_roll": copy_roll, "copy_one": copy_one}))
'''


def t4_5():
    run_dir = TD / "train" / "E6_s0"
    run_dir.mkdir(parents=True)
    (TD / "train.py").write_text(TRAIN)
    rc, out = run([TD / "train.py", PM, run_dir])
    last = [l for l in out.strip().split("\n") if l.startswith("{\"rc\"")]
    info = json.loads(last[-1]) if last else {}
    check("4 train ran", rc == 0 and (run_dir / "config.json").exists() and info, out)
    if not info:
        return
    c = load(run_dir / "config.json")
    check("4 config: arm, row, code sha256", c["arm"] == "E6" and "delta" in c["row"] and {"m4_mmodel_v2.py", "m4_mtrain_v2.py", "pm_e6.py"} <= set(c["code_sha256"]), c.get("arm"))
    recs = [json.loads(l) for l in open(run_dir / "log.jsonl") if l.strip()]
    tr = [r for r in recs if "loss" in r]
    check("4 log finite", tr and all(math.isfinite(r["loss"]) for r in tr), tr[:1])
    check("4 head moved from 0", info["moved"], info)
    rc, out = run([PM / "pm_e6.py", "vone", "--run", run_dir, "--out", TD / "v_one.json"])
    v = load(TD / "v_one.json")
    test_only = {"steps", "ckpt_steps", "max_clips", "train_clips", "val_clips"}
    check("4 V-one-change", set(v["config_keys_not_allowed"]) <= test_only and v["shared_tensors_equal"] and v["seed_equal"] and v["first_three_batches_equal"]
          and not v["mid4_inputs_keys_not_allowed"] and v["code_files_changed_from_M"] == [], v)
    check("4 arm M still M", info["m_type"] == "MModel", info)
    check("5 run_batch: head 0 gives the copy", info["copy_roll"] and info["copy_one"], info)


FAKE = '''#!/usr/bin/env bash
if [ "$1" = "-c" ]; then case "$2" in *get_device_name*) echo "NVIDIA GeForce RTX 3060"; exit 0 ;; esac; fi
exec __PY__ "$@"
'''


def t6():
    fake = TD / "fakepy"
    fake.write_text(FAKE.replace("__PY__", str(PY)))
    fake.chmod(0o755)
    w = TD / "w"
    for sub in ("results", "train_runs/cloth_mid4", "runs/cloth_mid4/stage1"):
        (w / sub).mkdir(parents=True, exist_ok=True)
    for name in ("ptc_mech", "cloth_mid4", "lc6_patch"):
        os.symlink(ROOT / "results" / name, w / "results" / name)
    os.symlink(REPO, w / "thread0-clothsize")
    os.symlink(ROOT / "train_runs/cloth_mid4/M_s0", w / "train_runs/cloth_mid4/M_s0")
    (w / "runs/cloth_mid4/stage1/STAGE1_DONE").write_text("x\n")
    p = subprocess.run(["bash", str(PM / "run_pm_e6.sh"), "0"], capture_output=True, text=True, env=dict(ENV, DINO_WORK=str(w), PM_PY=str(fake)))
    msg = (w / "runs/ptc_mech/e6_s0/E6_FAILED").read_text() if (w / "runs/ptc_mech/e6_s0/E6_FAILED").exists() else ""
    check("6 stops on another card", p.returncode != 0 and "training card must be" in msg, p.stdout[-300:] + p.stderr[-300:] + msg)
    check("6 trained nothing", not (w / "train_runs/ptc_mech").exists())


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
