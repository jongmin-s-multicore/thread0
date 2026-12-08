"""Test of E5 version 2 (pm_e5_mm.py, run_pm_e5_mm.sh; Lab 2026-12-08; Coder). CPU, small: two real a060_train episodes (128 frames) and the real DINOv2 encoder
of B's slim config on the CPU. The token file goes to a temporary folder under runs/_test_tmp (run_test_clean.py, disk). No result value is read or printed.
  1 the passed files used are unchanged (SHA256SUMS_pm_train1, cloth_mid2 SHA256SUMS_m2_train, predictor_multi.py / predictor_long.py as recorded by
    pm_e5.py cmd's trainer record); SHA256SUMS_pm_e5_mm holds the new files; the runner passes bash -n
  2 disk_encode_split writes a float16 file whose rows are bit-equal to predictor_multi.encode_split's tokens of the same episodes (one device, CPU); offsets
    equal; tokens.json complete; V-mm passes and its json says so
  3 predictor_multi.gather from the disk part equals gather from encode_split's parts (every frame of both episodes, bit-equal)
  4 a second call reuses the file (no encoding: the file's mtime does not change) and V-mm passes again
  5 a changed episode list is not reused (the file is written again)
  6 one changed value in the file: V-mm fails, V_MM_FAILED is written and the call stops
  7 pm_e5_mm.py train refuses a cmd.json whose V-hist part 2 did not pass
  8 run_pm_e5_mm.sh stops on another card and trains nothing
usage: CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_e5_mm.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PM_DIR = HERE.parent
ROOT = PM_DIR.parents[1]
PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
REPO = ROOT / "thread0-clothsize"
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="pm_e5_mm_", dir=base))
FAILS, N = [], [0]
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), OMP_NUM_THREADS="4", TORCH_HOME=os.environ.get("DINO_TORCH_HOME") or str(ROOT / "torch_home"))


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-600:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def t1():
    for d, files in ((PM_DIR, ["SHA256SUMS_pm_train1", "SHA256SUMS_pm_e5_mm"]), (ROOT / "results/cloth_mid2", ["SHA256SUMS_m2_train"])):
        p = subprocess.run(["sha256sum", "-c"] + files, cwd=d, capture_output=True, text=True)
        check(f"1 {d.name} {' '.join(files)}", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(PM_DIR / "SHA256SUMS_pm_e5_mm") if l.strip()}
    check("1 SHA256SUMS_pm_e5_mm files", names == {"pm_e5_mm.py", "run_pm_e5_mm.sh", "tests/test_pm_e5_mm.py", "README_pm_e5_mm.md"}, names)
    check("1 bash -n run_pm_e5_mm.sh", subprocess.run(["bash", "-n", str(PM_DIR / "run_pm_e5_mm.sh")]).returncode == 0)


INNER = r'''
import json, os, sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import torch, hydra
from omegaconf import OmegaConf
from torchvision import transforms
torch.set_num_threads(4)
import pm_e5_mm as X
PM = X.trainer()
from datasets.acwm_phys_dset import ACWMPhysDataset
tok = Path(sys.argv[2])
S = torch.load(sys.argv[3], map_location="cpu", weights_only=False)
cfg = OmegaConf.create(S["cfg"])
ds = OmegaConf.create(OmegaConf.to_container(cfg.env.dataset))
ds.data_path = "/data/dinowm/data/cloth_sim"
tf = hydra.utils.instantiate(ds.transform)
d = ACWMPhysDataset(ds.data_path, "a060_train", transform=tf, normalize_action=cfg.normalize_action, action_dims=list(ds.action_dims),
                    action_format=ds.action_format, action_stats=(S["action_mean"], S["action_std"]))
eps = [(d, 0), (d, 1)]
enc = hydra.utils.instantiate(cfg.encoder).eval()
resize = transforms.Resize(cfg.img_size // 16 * enc.patch_size)
dev = torch.device("cpu")
out = {}
f = X.make_disk_encode_split(tok, "slimsha")
parts, offs = f(eps, enc, resize, dev, 0, ["cuda:0", "cpu"])
ref_parts, ref_offs = X._S["orig"](eps, enc, resize, dev, 0, [dev])
ref = torch.cat([t for _, t in ref_parts])
out["rows_equal"] = bool(torch.equal(parts[0][1][: ref.shape[0]], ref)) and parts[0][1].shape[0] == ref.shape[0]
out["offs_equal"] = bool(torch.equal(offs, ref_offs))
out["meta_complete"] = json.load(open(tok / "tokens.json"))["complete"]
out["vmm_passed"] = json.load(open(tok / "v_mm.json"))["passed"]
idx = torch.arange(ref.shape[0])
out["gather_equal"] = bool(torch.equal(PM.gather(parts, idx, dev), PM.gather(ref_parts, idx, dev)))
m0 = (tok / "train_tokens.f16").stat().st_mtime_ns
time.sleep(1.1)
parts2, _ = X.make_disk_encode_split(tok, "slimsha")(eps, enc, resize, dev, 0, ["cpu"])
out["reused"] = (tok / "train_tokens.f16").stat().st_mtime_ns == m0 and json.load(open(tok / "v_mm.json"))["passed"]
time.sleep(1.1)
X.make_disk_encode_split(tok, "slimsha", check=False)([(d, 1), (d, 0)], enc, resize, dev, 0, ["cpu"])
out["changed_list_rewritten"] = (tok / "train_tokens.f16").stat().st_mtime_ns != m0
X.make_disk_encode_split(tok, "slimsha", check=False)(eps, enc, resize, dev, 0, ["cpu"])
import numpy as np
mm = np.memmap(tok / "train_tokens.f16", dtype=np.float16, mode="r+", shape=tuple(json.load(open(tok / "tokens.json"))["shape"]))
mm[70, 5, 7] = np.float16(float(mm[70, 5, 7]) + 1.0)
mm.flush(); del mm
try:
    X.make_disk_encode_split(tok, "slimsha")(eps, enc, resize, dev, 0, ["cpu"])
    out["corrupt_stops"] = False
except SystemExit as e:
    out["corrupt_stops"] = "V-mm failed" in str(e) and (tok / "V_MM_FAILED").exists() and not json.load(open(tok / "v_mm.json"))["passed"]
print("RESULT " + json.dumps(out))
'''


def t2_6():
    (TD / "inner.py").write_text(INNER)
    slim = ROOT / "runs/cloth_size/slim/cloth_sim_slim.pt"
    p = subprocess.run([str(PY), str(TD / "inner.py"), str(PM_DIR), str(TD / "tokens"), str(slim)], cwd=REPO, capture_output=True, text=True, env=ENV)
    line = [l for l in p.stdout.split("\n") if l.startswith("RESULT ")]
    r = json.loads(line[-1][7:]) if line else {}
    check("2 run", p.returncode == 0 and r, p.stdout[-800:] + p.stderr[-800:])
    check("2 rows bit-equal to encode_split", r.get("rows_equal") and r.get("offs_equal"), r)
    check("2 tokens.json complete, V-mm passed", r.get("meta_complete") and r.get("vmm_passed"), r)
    check("3 gather equal", r.get("gather_equal"), r)
    check("4 reuse", r.get("reused"), r)
    check("5 changed list rewritten", r.get("changed_list_rewritten"), r)
    check("6 corrupted file stops", r.get("corrupt_stops"), r)


def t7():
    bad = TD / "cmd_bad.json"
    bad.write_text(json.dumps({"argv": ["python", "repro/colab/predictor_multi.py"], "V-hist part 2": {"passed": False}}))
    p = subprocess.run([str(PY), str(PM_DIR / "pm_e5_mm.py"), "train", "--cmd", str(bad), "--tokens", str(TD / "t7")], cwd=REPO, capture_output=True,
                       text=True, env=ENV)
    check("7 refuses a cmd.json without V-hist part 2", p.returncode != 0 and "not passed" in p.stderr and not (TD / "t7").exists(), p.stderr[-300:])


FAKE = '''#!/usr/bin/env bash
if [ "$1" = "-c" ]; then case "$2" in *get_device_name*) echo "NVIDIA GeForce RTX 3060"; exit 0 ;; esac; fi
exec __PY__ "$@"
'''


def t8():
    fake = TD / "fakepy"
    fake.write_text(FAKE.replace("__PY__", str(PY)))
    fake.chmod(0o755)
    w = TD / "w"
    (w / "results").mkdir(parents=True)
    for name in ("ptc_mech", "cloth_mid2"):
        os.symlink(ROOT / "results" / name, w / "results" / name)
    os.symlink(REPO, w / "thread0-clothsize")
    p = subprocess.run(["bash", str(PM_DIR / "run_pm_e5_mm.sh")], capture_output=True, text=True, env=dict(ENV, DINO_WORK=str(w), PM_PY=str(fake)))
    msg = (w / "runs/ptc_mech/e5_mm/E5_FAILED").read_text() if (w / "runs/ptc_mech/e5_mm/E5_FAILED").exists() else ""
    check("8 stops on another card", p.returncode != 0 and "training card must be" in msg, p.stdout[-300:] + p.stderr[-300:] + msg)
    check("8 nothing made", not (w / "runs/ptc_mech/e5_mm/tokens").exists() and not (w / "runs/ptc_mech/e5_mm/cmd.json").exists())


try:
    for t in (t1, t2_6, t7, t8):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
