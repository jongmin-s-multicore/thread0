"""Test of the F2 rows of the PT-C mechanism design (pm_f2.py, run_pm_f2.sh; design results/lab/design/20261208_ptc_mechanism/design.md 14.3, 14.5, 14.6,
9e5a33c5; Coder 2026-12-08). CPU, dino_wm env, the real mid4 cache and C's config. Outputs go to a temporary folder (run_test_clean.py removes it). No result
value is read or printed.
  1 the passed files used are unchanged (cloth_mid4 SHA256SUMS_m4_stage1, lehami_diss dh_models.py, lc6_patch stage0 / stage1); SHA256SUMS_pm_f2 holds the new
    files; run_pm_f2.sh passes bash -n
  2 info: the PT-B part of F2a and F2b is bit-equal to PT-B's of the seed; the heads are 0 (but F2a's first Linear and F2b's W); the added parameter counts are
    F2a 778 x 1024 + 1024 + 1024 x 384 + 384 and F2b 394 x 384 + 384 + 394 x 24576 + 24576 + 64 x 384
  3 V-reduce-F2 passes (head 0: bit-equal to PT-B and to dh_models.step without force; random head: differs)
  4 V-gamma passes
  5 training, each arm: lc6p_train train through pm_f2.setup for 3 steps on 16 clips (CPU) writes config.json with the arm, row, head and the added code sha256;
    the log is finite; the head's zero tensors are no longer 0 at step 3 (the gradient reaches them); V-one-change against C mid4 seed 0 differs only in the
    allowed keys and the test-only ones; the shared tensors equal C's
  6 under torch.no_grad (the evaluation's mode) the F2 step runs and gives the same output as with gradients enabled
  7 run_pm_f2.sh: stops on another card; F2a refuses the 3090 Ti and F2b the 3090; a bench of more than 24 projected hours writes F2_OVERTIME and trains nothing
usage: CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_f2.py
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
TD = Path(tempfile.mkdtemp(prefix="pm_f2_", dir=base))
FAILS, N = [], [0]
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT))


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
    for d, files in ((ROOT / "results/cloth_mid4", ["SHA256SUMS_m4_stage1"]), (ROOT / "results/lc6_patch", ["SHA256SUMS_stage0", "SHA256SUMS_stage1"]),
                     (PM, ["SHA256SUMS_pm_f2"])):
        p = subprocess.run(["sha256sum", "-c"] + files, cwd=d, capture_output=True, text=True)
        check(f"1 {d.name} {' '.join(files)}", p.returncode == 0, p.stdout + p.stderr)
    line = [l for l in open(ROOT / "results/lehami_diss/SHA256SUMS") if l.strip().endswith(" dh_models.py")]
    p = subprocess.run(["sha256sum", "-c", "-"], cwd=ROOT / "results/lehami_diss", input="".join(line), capture_output=True, text=True)
    check("1 dh_models.py unchanged", len(line) == 1 and p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(PM / "SHA256SUMS_pm_f2") if l.strip()}
    check("1 SHA256SUMS_pm_f2 files", names == {"pm_f2.py", "run_pm_f2.sh", "tests/test_pm_f2.py", "README_pm_f2.md"}, names)
    check("1 bash -n run_pm_f2.sh", subprocess.run(["bash", "-n", str(PM / "run_pm_f2.sh")]).returncode == 0)


def t2():
    rc, out = run([PM / "pm_f2.py", "info", "--seed", "0", "--out", TD / "info.json"])
    r = load(TD / "info.json")
    check("2 info passed", rc == 0 and r["passed"] and r["F2a"]["pt_b_part_bit_equal"] and r["F2b"]["pt_b_part_bit_equal"], out)
    check("2 added F2a", r["F2a"]["added_parameters"] == 778 * 1024 + 1024 + 1024 * 384 + 384, r["F2a"]["added_parameters"])
    check("2 added F2b", r["F2b"]["added_parameters"] == 394 * 384 + 384 + 394 * 24576 + 24576 + 64 * 384, r["F2b"]["added_parameters"])


def t3():
    rc, out = run([PM / "pm_f2.py", "vreduce", "--out", TD / "v_reduce.json"])
    check("3 V-reduce-F2", rc == 0 and load(TD / "v_reduce.json")["passed"], out)


def t4():
    rc, out = run([PM / "pm_f2.py", "vgamma", "--out", TD / "v_gamma.json"])
    check("4 V-gamma", rc == 0 and load(TD / "v_gamma.json")["passed"], out)


TRAIN = r'''
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import pm_f2
P, LT = pm_f2.setup()
arm, out = sys.argv[2], Path(sys.argv[3])
P.write_json(out / "mid4_inputs.json", pm_f2.MT.inputs_record())
rc = LT.main(pm_f2.train_argv(arm, 0, out) + ["--steps", "3", "--ckpt_steps", "3", "--device", "cpu", "--workers", "0", "--max_clips", "16", "--log_every", "1",
                                             "--val_every", "1000", "--save_every", "1000"])
import torch
sd = torch.load(out / "weights_step3.pt", map_location="cpu", weights_only=False)
sd = sd.get("model", sd) if isinstance(sd, dict) else sd
zero_keys = [k for k in sd if k.startswith("predictor.f2_") and not k.endswith(("f2_mlp.0.weight", "f2_mlp.0.bias", "f2_W.weight"))]
moved = {k: bool((sd[k] != 0).any()) for k in zero_keys}
# torch.no_grad against grad-enabled forward on one batch
m = LT.M.build("PT", arm, 0)
m.load_state_dict(sd)
x, act = pm_f2.real_batch(LT)
xin, e = pm_f2.phase_in(LT, x, act, m)
with torch.no_grad():
    y0 = m.predictor(xin, e, None)
y1 = m.predictor(xin, e, None).detach()
print(json.dumps({"rc": rc, "moved": moved, "no_grad_equal": bool(torch.equal(y0, y1)), "finite": bool(torch.isfinite(y0).all())}))
'''


def t5_6():
    (TD / "train.py").write_text(TRAIN)
    for arm in ("F2a", "F2b"):
        run_dir = TD / "train" / f"{arm}_s0"
        run_dir.mkdir(parents=True)
        rc, out = run([TD / "train.py", PM, arm, run_dir])
        last = [l for l in out.strip().split("\n") if l.startswith("{\"rc\"")]
        info = json.loads(last[-1]) if last else {}
        check(f"5 {arm} train ran", rc == 0 and (run_dir / "config.json").exists() and info, out)
        if not info:
            continue
        c = load(run_dir / "config.json")
        check(f"5 {arm} config", c["arm"] == arm and arm in c["row"] and "head" in c and {"dh_models.py", "m4_train.py", "pm_f2.py"} <= set(c["code_sha256"]), c.get("arm"))
        recs = [json.loads(l) for l in open(run_dir / "log.jsonl") if l.strip()]
        tr = [r for r in recs if "loss" in r]
        check(f"5 {arm} log finite", tr and all(math.isfinite(r["loss"]) for r in tr), tr[:1])
        check(f"5 {arm} head tensors moved from 0", info["moved"] and all(info["moved"].values()), info["moved"])
        rc, out = run([PM / "pm_f2.py", "vone", "--run", run_dir, "--out", TD / f"v_one_{arm}.json"])
        v = load(TD / f"v_one_{arm}.json")
        test_only = {"steps", "ckpt_steps", "max_clips", "train_clips", "val_clips"}
        check(f"5 {arm} V-one-change", set(v["config_keys_not_allowed"]) <= test_only and v["shared_tensors_equal"] and v["seed_equal"]
              and not v["mid4_inputs_keys_not_allowed"] and v["code_files_changed_from_C"] == [], v)
        check(f"6 {arm} no_grad = grad-enabled step", info["no_grad_equal"] and info["finite"], info)


FAKE = '''#!/usr/bin/env bash
if [ "$1" = "-c" ]; then case "$2" in *get_device_name*) echo "${FAKE_GPU:-NVIDIA GeForce RTX 3060}"; exit 0 ;; esac; fi
exec __PY__ "$@"
'''


def t7():
    fake = TD / "fakepy"
    fake.write_text(FAKE.replace("__PY__", str(PY)))
    fake.chmod(0o755)
    w = TD / "w"
    for sub in ("results", "train_runs/cloth_mid4", "runs/cloth_mid4/stage1", "runs/ptc_mech/f2"):
        (w / sub).mkdir(parents=True, exist_ok=True)
    for name in ("ptc_mech", "cloth_mid4", "lc6_patch", "lehami_diss"):
        os.symlink(ROOT / "results" / name, w / "results" / name)
    os.symlink(REPO, w / "thread0-clothsize")
    os.symlink(ROOT / "train_runs/cloth_mid4/PTC_s0", w / "train_runs/cloth_mid4/PTC_s0")
    (w / "runs/cloth_mid4/stage1/STAGE1_DONE").write_text("x\n")
    env = dict(ENV, DINO_WORK=str(w), PM_PY=str(fake))
    cases = (("F2a", "NVIDIA GeForce RTX 3060"), ("F2a", "NVIDIA GeForce RTX 3090 Ti"), ("F2b", "NVIDIA GeForce RTX 3090"))
    for arm, gpu in cases:
        out = w / "runs/ptc_mech" / f"{arm.lower()}_s0"
        if (out / "F2_FAILED").exists():
            (out / "F2_FAILED").unlink()
        p = subprocess.run(["bash", str(PM / "run_pm_f2.sh"), arm, "0"], capture_output=True, text=True, env=dict(env, FAKE_GPU=gpu))
        msg = (out / "F2_FAILED").read_text() if (out / "F2_FAILED").exists() else ""
        check(f"7 {arm} stops on {gpu}", p.returncode != 0 and "training card of" in msg, p.stdout[-300:] + p.stderr[-300:] + msg)
    for c in ("info", "vreduce", "vgamma"):
        (w / "runs/ptc_mech/f2" / f"{c}.json").write_text(json.dumps({"passed": True}))
    out = w / "runs/ptc_mech/f2a_s0"
    if (out / "F2_FAILED").exists():
        (out / "F2_FAILED").unlink()
    (out / "bench.json").write_text(json.dumps({"projected_hours": 30.5}))
    p = subprocess.run(["bash", str(PM / "run_pm_f2.sh"), "F2a", "0"], capture_output=True, text=True, env=dict(env, FAKE_GPU="NVIDIA GeForce RTX 3090"))
    check("7 over 24 h: F2_OVERTIME, exit 3", p.returncode == 3 and (out / "F2_OVERTIME").exists(), p.stdout[-400:] + p.stderr[-400:])
    check("7 over 24 h: nothing trained", not (w / "train_runs/ptc_mech").exists())
    p = subprocess.run(["bash", str(PM / "run_pm_f2.sh"), "F2a", "0"], capture_output=True, text=True, env=dict(env, FAKE_GPU="NVIDIA GeForce RTX 3090"))
    check("7 over 24 h: a restart waits for Lab", p.returncode == 3 and "waits for Lab" in p.stdout, p.stdout[-300:])


try:
    for t in (t1, t2, t3, t4, t5_6, t7):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
