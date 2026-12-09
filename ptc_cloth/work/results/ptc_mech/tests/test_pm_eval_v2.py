"""Test of the evaluation version 2 (pm_eval_v2.py, run_pm_eval_v2.sh; design results/lab/design/20261208_ptc_mechanism/design.md 27.1; Coder 2026-12-08). CPU,
small (2 episodes per set, four torch threads). Made-up R1 / R1b runs hold the seed-0 initial weights (no training). Outputs go to a temporary folder
(run_test_clean.py, disk). No result value of a trained run is read.
  1 the passed files used are unchanged (SHA256SUMS_pm_eval, _pm_r1, _pm_train1, _pm_f2, _pm_e6; ptc_split rs_train.py and rs_models.py); SHA256SUMS_pm_eval_v2
    holds the new files; run_pm_eval_v2.sh passes bash -n
  2 eval of R1 and R1b (--max_eps 2): the keys of the mid4 PT-C file (but the row-50 video keys), meta arm TF / TFQ; z1/copy equals C mid4 seed 0's file within
    1e-4 relative (that file was made on the GPU)
  3 vframe of R1 (--max_eps 2) writes its files and PNGs
  4 vcheck: with the eye counts of A and B equal to the code's and no C, --need_c false passes and the default does not
  5 run_pm_eval_v2.sh: an unknown row stops; another card stops
usage: CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_eval_v2.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PM = HERE.parent
ROOT = PM.parents[1]
PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
REPO = ROOT / "thread0-clothsize"
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="pm_eval_v2_", dir=base))
FAILS, N = [], [0]
REF_C = ROOT / "runs/cloth_mid4/eval/PTC_s0_e30.npz"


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


def run(args, cwd=REPO, env=None):
    p = subprocess.run([str(PY)] + [str(x) for x in args], cwd=cwd, capture_output=True, text=True, env=env or ENV)
    return p.returncode, p.stdout + p.stderr


def t1():
    for d, files in ((PM, ["SHA256SUMS_pm_eval", "SHA256SUMS_pm_r1", "SHA256SUMS_pm_train1", "SHA256SUMS_pm_f2", "SHA256SUMS_pm_e6", "SHA256SUMS_pm_eval_v2"]),):
        p = subprocess.run(["sha256sum", "-c"] + files, cwd=d, capture_output=True, text=True)
        check(f"1 {d.name} {' '.join(files)}", p.returncode == 0, p.stdout + p.stderr)
    line = [l for l in open(ROOT / "results/ptc_split/SHA256SUMS") if l.strip().endswith((" rs_train.py", " rs_models.py"))]
    p = subprocess.run(["sha256sum", "-c", "-"], cwd=ROOT / "results/ptc_split", input="".join(line), capture_output=True, text=True)
    check("1 rs_train.py, rs_models.py unchanged", len(line) == 2 and p.returncode == 0)
    names = {l.split()[1] for l in open(PM / "SHA256SUMS_pm_eval_v2") if l.strip()}
    check("1 SHA256SUMS_pm_eval_v2 files", names == {"pm_eval_v2.py", "run_pm_eval_v2.sh", "tests/test_pm_eval_v2.py", "README_pm_eval_v2.md"}, names)
    check("1 bash -n run_pm_eval_v2.sh", subprocess.run(["bash", "-n", str(PM / "run_pm_eval_v2.sh")]).returncode == 0)


FAKE_RUN = r'''
import json, sys, torch
sys.path.insert(0, sys.argv[1])
row, run, cfg_src = sys.argv[2], sys.argv[3], sys.argv[4]
import pm_r1
P, LT, RT = pm_r1.setup()
from pathlib import Path
run = Path(run); run.mkdir(parents=True, exist_ok=True)
c = json.load(open(cfg_src)); c["arm"] = pm_r1.ARM[row]
(run / "config.json").write_text(json.dumps(c))
torch.save(LT.M.build("PT", pm_r1.ARM[row], 0).state_dict(), run / "weights_step61170.pt")
(run / "TRAIN_DONE").write_text("x\n")
print("made")
'''


def keys(p):
    return {x[:-4] for x in zipfile.ZipFile(p).namelist()}


def t2_3():
    import numpy as np
    (TD / "fake_run.py").write_text(FAKE_RUN)
    ref = keys(REF_C) - {k for k in keys(REF_C) if k.startswith("video_tokens/") and k.endswith("/50")}
    zc = np.load(REF_C)
    for row, arm in (("R1", "TF"), ("R1b", "TFQ")):
        run_dir = TD / "train_runs/ptc_mech" / f"{row}_s0"
        rc, out = run([TD / "fake_run.py", PM, row, run_dir, ROOT / "train_runs/cloth_mid4/PTC_s0/config.json"])
        check(f"2 {row} made-up run", rc == 0, out[-300:])
        o = TD / "eval" / f"{row}_s0_e30.npz"
        rc, out = run([PM / "pm_eval_v2.py", "eval", "--row", row, "--run", run_dir, "--step", "61170", "--out", o, "--device", "cpu", "--max_eps", "2"])
        check(f"2 {row} eval ran", rc == 0 and o.exists(), out[-500:])
        if not o.exists():
            continue
        check(f"2 {row} keys", keys(o) == ref, sorted(keys(o) ^ ref)[:6])
        z = np.load(o)
        check(f"2 {row} meta arm", json.loads(str(z["meta"]))["arm"] == arm)
        sets = [x[len("z1/copy/"):] for x in ref if x.startswith("z1/copy/")]
        worst = max(float(np.nanmax(np.abs(z[f"z1/copy/{s}"][:2] - zc[f"z1/copy/{s}"][:2]) / np.abs(zc[f"z1/copy/{s}"][:2]))) for s in sets)
        check(f"2 {row} z1/copy within 1e-4 of C's file", worst <= 1e-4, worst)
    rc, out = run([PM / "pm_eval_v2.py", "vframe", "--row", "R1", "--run", TD / "train_runs/ptc_mech/R1_s0", "--step", "61170", "--out_dir", TD / "vframe",
                   "--png", TD / "vframe_png/R1_s0_e30", "--device", "cpu", "--max_eps", "2"])
    check("3 vframe R1", rc == 0 and (TD / "vframe/R1_s0_e30.npz").exists() and len(list((TD / "vframe_png/R1_s0_e30").glob("*.png"))) == 9, out[-400:])


PROBE = r'''
import json, sys
import numpy as np
from pathlib import Path
from PIL import Image
sys.path.insert(0, sys.argv[1])
import pm_eval as X
sd = Path(sys.argv[2])
out = {}
for smp, steps in X.SAMPLES.items():
    out[smp] = [[i, s, X.components(X.masks(np.asarray(Image.open(sd / smp / f"row{i}_step{s:02d}.png").convert("RGB"))[None])[0])] for i in range(10) for s in steps]
print("RESULT " + json.dumps(out))
'''


def t4():
    fr = TD / "frames"
    rc, out = run([PM / "pm_eval_v2.py", "vsample", "--out", fr, "--device", "cpu"])
    check("4 vsample", rc == 0 and (fr / "vsample.json").exists(), out[-300:])
    (TD / "probe.py").write_text(PROBE)
    rc, out = run([TD / "probe.py", PM, fr])
    line = [l for l in out.split("\n") if l.startswith("RESULT ")]
    code = json.loads(line[-1][7:]) if line else {}
    if not code:
        check("4 probe", False, out[-300:])
        return
    for smp in ("A", "B"):
        (TD / f"eye_{smp}.json").write_text(json.dumps({"counts": [{"row": r, "step": s, "pieces_by_eye": n} for r, s, n in code[smp]]}))
    rc, out = run([PM / "pm_eval_v2.py", "vcheck", "--sample_dir", fr, "--human_a", TD / "eye_A.json", "--human_b", TD / "eye_B.json", "--need_c", "false",
                   "--out", TD / "v1.json"])
    check("4 --need_c false passes without C", rc == 0 and json.load(open(TD / "v1.json"))["passed"] is True, out[-200:])
    rc, out = run([PM / "pm_eval_v2.py", "vcheck", "--sample_dir", fr, "--human_a", TD / "eye_A.json", "--human_b", TD / "eye_B.json", "--out", TD / "v2.json"])
    check("4 the default needs C", rc == 3 and json.load(open(TD / "v2.json"))["passed"] is False, out[-200:])


FAKE = '''#!/usr/bin/env bash
if [ "$1" = "-c" ]; then case "$2" in *get_device_name*) echo "${FAKE_GPU:-NVIDIA GeForce RTX 3060}"; exit 0 ;; esac; fi
exec __PY__ "$@"
'''


def t5():
    fake = TD / "fakepy"
    fake.write_text(FAKE.replace("__PY__", str(PY)))
    fake.chmod(0o755)
    w = TD / "w"
    (w / "results").mkdir(parents=True)
    for name in ("ptc_mech", "cloth_mid4", "lc6_patch", "ptc_split"):
        os.symlink(ROOT / "results" / name, w / "results" / name)
    os.symlink(REPO, w / "thread0-clothsize")
    env = dict(ENV, DINO_WORK=str(w), PM_PY=str(fake))
    sh = str(PM / "run_pm_eval_v2.sh")
    msg = lambda: (w / "runs/ptc_mech/EVAL_FAILED").read_text() if (w / "runs/ptc_mech/EVAL_FAILED").exists() else ""
    p = subprocess.run(["bash", sh, "eval", "R9", "0"], capture_output=True, text=True, env=dict(env, FAKE_GPU="NVIDIA GeForce RTX 3090 Ti"))
    check("5 unknown row stops", p.returncode != 0 and "unknown row" in msg(), msg())
    p = subprocess.run(["bash", sh, "eval", "R1", "0"], capture_output=True, text=True, env=env)
    check("5 another card stops", p.returncode != 0 and "3090 Ti" in msg(), msg())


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
