"""Test of the T1 rows of the PT-C mechanism design (pm_t1.py, run_pm_t1.sh; design results/lab/design/20261208_ptc_mechanism/design.md 16.1, 16.3, 16.6; Coder
2026-12-08). CPU, small (8 clips, batch 2, 2 steps, no DataLoader workers, four torch threads); the real mid4 cache. Outputs go to a temporary folder (run_test_clean.py,
disk). No result value is read or printed.
  1 the passed files used are unchanged (SHA256SUMS_pm_f2; lehami_diss dh_models.py; cloth_mid4 SHA256SUMS_m4_stage1; lc6_patch stage0 / stage1);
    SHA256SUMS_pm_t1 holds the new files; run_pm_t1.sh passes bash -n
  2 info: T1q1 and T1q8 start from dh_models' F of the seed, T1p8 from pm_f2's F2a (every tensor equal); the substeps 1, 8, 8 (no m.json)
  3 V-substep passes (second order on the smooth H; m = 1 bit-equal to dh_models.step and pm_f2.step)
  4 gradient checkpointing: T1q8 with m = 2 trained 2 steps with and without --ckpt gives equal weights at step 2 (every tensor bit-equal) and equal log records
  5 config.json of the T1q8 run: substeps 2, substep_dt 0.5, checkpointing, the row, the code sha256; V-pair of T1q1 (m = 1) and T1q8 (m = 2) of the same seed
    passes (only arm, row, substeps, dt, checkpointing, time, card and code differ; the initial weights equal)
  6 run_pm_t1.sh: T1q1 refuses an RTX 3090 Ti and another card; T1p8 stops without m.json; nothing is trained
usage: CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_t1.py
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
TD = Path(tempfile.mkdtemp(prefix="pm_t1_", dir=base))
FAILS, N = [], [0]
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), OMP_NUM_THREADS="4", PM_T1_M_FILE=str(TD / "no_m.json"))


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
    for d, files in ((PM, ["SHA256SUMS_pm_f2", "SHA256SUMS_pm_t1"]), (ROOT / "results/cloth_mid4", ["SHA256SUMS_m4_stage1"]),
                     (ROOT / "results/lc6_patch", ["SHA256SUMS_stage0", "SHA256SUMS_stage1"])):
        p = subprocess.run(["sha256sum", "-c"] + files, cwd=d, capture_output=True, text=True)
        check(f"1 {d.name} {' '.join(files)}", p.returncode == 0, p.stdout + p.stderr)
    line = [l for l in open(ROOT / "results/lehami_diss/SHA256SUMS") if l.strip().endswith(" dh_models.py")]
    p = subprocess.run(["sha256sum", "-c", "-"], cwd=ROOT / "results/lehami_diss", input="".join(line), capture_output=True, text=True)
    check("1 dh_models.py unchanged", len(line) == 1 and p.returncode == 0)
    names = {l.split()[1] for l in open(PM / "SHA256SUMS_pm_t1") if l.strip()}
    check("1 SHA256SUMS_pm_t1 files", names == {"pm_t1.py", "run_pm_t1.sh", "tests/test_pm_t1.py", "README_pm_t1.md"}, names)
    check("1 bash -n run_pm_t1.sh", subprocess.run(["bash", "-n", str(PM / "run_pm_t1.sh")]).returncode == 0)


def t2_3():
    rc, out = run([PM / "pm_t1.py", "info", "--out", TD / "info.json"])
    r = load(TD / "info.json")
    check("2 info", rc == 0 and r["passed"] and [r[x]["substeps"] for x in ("T1q1", "T1q8", "T1p8")] == [1, 8, 8]
          and r["T1q1"]["base"] == "F" and r["T1p8"]["base"] == "F2a", out[-300:])
    rc, out = run([PM / "pm_t1.py", "vsub", "--out", TD / "v_sub.json"])
    check("3 V-substep", rc == 0 and load(TD / "v_sub.json")["passed"], out[-300:])


TRAIN = r'''
import json, os, sys
from pathlib import Path
import torch
torch.set_num_threads(4)
sys.path.insert(0, sys.argv[1])
row, m, ckpt, out = sys.argv[2], sys.argv[3], sys.argv[4] == "1", Path(sys.argv[5])
os.environ["PM_T1_M"] = m
import pm_t1
P, LT = pm_t1.setup(ckpt)
import pm_f2
P.write_json(out / "mid4_inputs.json", pm_f2.MT.inputs_record())
rc = LT.main(pm_t1.train_argv(row, 0, out) + ["--batch", "2", "--steps", "2", "--ckpt_steps", "2", "--device", "cpu", "--workers", "0", "--max_clips", "8", "--log_every", "1",
                                             "--val_every", "1000", "--val_batches", "1", "--save_every", "1000"])
print(json.dumps({"rc": rc}))
'''


def t4_5():
    (TD / "train.py").write_text(TRAIN)
    runs = {}
    for name, row, m, ck in (("plain", "T1q8", "2", "0"), ("ckpt", "T1q8", "2", "1"), ("q1", "T1q1", "1", "0")):
        d = TD / name / f"{row}_s0"
        d.mkdir(parents=True)
        rc, out = run([TD / "train.py", PM, row, m, ck, d])
        check(f"4 train {name}", rc == 0 and (d / "weights_step2.pt").exists(), out[-500:])
        runs[name] = d
    import torch
    if all((runs[n] / "weights_step2.pt").exists() for n in ("plain", "ckpt")):
        a = torch.load(runs["plain"] / "weights_step2.pt", map_location="cpu", weights_only=True)
        b = torch.load(runs["ckpt"] / "weights_step2.pt", map_location="cpu", weights_only=True)
        diff = [k for k in a if not torch.equal(a[k], b[k])]
        check("4 checkpointing: equal weights at step 2", sorted(a) == sorted(b) and not diff, diff[:5])
        la = [json.loads(l) for l in open(runs["plain"] / "log.jsonl") if l.strip()]
        lb = [json.loads(l) for l in open(runs["ckpt"] / "log.jsonl") if l.strip()]
        drop = {"sec_per_step", "mem_available_gib", "shmem_gib", "rss_shmem_gib", "gpu_peak_gib", "utc"}
        strip = lambda r: {k: v for k, v in r.items() if k not in drop}
        check("4 checkpointing: equal log records", [strip(r) for r in la if "loss" in r] == [strip(r) for r in lb if "loss" in r], (la[:1], lb[:1]))
    c = load(runs["ckpt"] / "config.json")
    check("5 config", c["substeps"] == 2 and c["substep_dt"] == 0.5 and c["checkpointing"] is True and "2 substep" in c["row"]
          and {"pm_t1.py", "pm_f2.py", "dh_models.py"} <= set(c["code_sha256"]), {k: c.get(k) for k in ("substeps", "substep_dt", "checkpointing", "row")})
    rc, out = run([PM / "pm_t1.py", "vpair", "--a", runs["q1"], "--b", runs["plain"], "--out", TD / "v_pair.json"])
    v = load(TD / "v_pair.json")
    check("5 V-pair T1q1 / T1q8", rc == 0 and v["passed"] and set(v["config_keys_differing"]) <= {"arm", "row", "substeps", "substep_dt", "started_utc", "device",
                                                                                                  "code_sha256", "checkpointing"}, v)


FAKE = '''#!/usr/bin/env bash
if [ "$1" = "-c" ]; then case "$2" in *get_device_name*) echo "${FAKE_GPU:-NVIDIA GeForce RTX 3060}"; exit 0 ;; esac; fi
exec __PY__ "$@"
'''


def t6():
    fake = TD / "fakepy"
    fake.write_text(FAKE.replace("__PY__", str(PY)))
    fake.chmod(0o755)
    w = TD / "w"
    for sub in ("results", "runs/cloth_mid4/stage1", "runs/ptc_mech/t1"):
        (w / sub).mkdir(parents=True, exist_ok=True)
    for name in ("ptc_mech", "cloth_mid4", "lc6_patch", "lehami_diss"):
        os.symlink(ROOT / "results" / name, w / "results" / name)
    os.symlink(REPO, w / "thread0-clothsize")
    (w / "runs/cloth_mid4/stage1/STAGE1_DONE").write_text("x\n")
    for c in ("info", "v_sub"):
        (w / "runs/ptc_mech/t1" / f"{c}.json").write_text(json.dumps({"passed": True}))
    env = dict(ENV, DINO_WORK=str(w), PM_PY=str(fake))
    sh = str(PM / "run_pm_t1.sh")
    for gpu in ("NVIDIA GeForce RTX 3060", "NVIDIA GeForce RTX 3090 Ti"):
        p = subprocess.run(["bash", sh, "T1q1", "0"], capture_output=True, text=True, env=dict(env, FAKE_GPU=gpu))
        msg = (w / "runs/ptc_mech/t1q1_s0/T1_FAILED").read_text() if (w / "runs/ptc_mech/t1q1_s0/T1_FAILED").exists() else ""
        check(f"6 T1q1 refuses {gpu}", p.returncode != 0 and "training card of T1q1" in msg, p.stdout[-300:] + msg)
    p = subprocess.run(["bash", sh, "T1p8", "0"], capture_output=True, text=True, env=dict(env, FAKE_GPU="NVIDIA GeForce RTX 3090 Ti"))
    msg = (w / "runs/ptc_mech/t1p8_s0/T1_FAILED").read_text() if (w / "runs/ptc_mech/t1p8_s0/T1_FAILED").exists() else ""
    check("6 T1p8 waits for m.json", p.returncode != 0 and "waits for T1q8" in msg, p.stdout[-300:] + msg)
    check("6 nothing trained", not (w / "train_runs").exists())


try:
    for t in (t1, t2_3, t4_5, t6):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
