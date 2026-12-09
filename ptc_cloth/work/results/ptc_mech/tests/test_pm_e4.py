"""Test of the row E4 of the PT-C mechanism design (pm_e4.py, run_pm_e4.sh, predfno_pred_variants.py; design results/lab/design/20261208_ptc_mechanism/design.md
3.2, 6.1, 7, 9e5a33c5; Coder 2026-12-08). CPU, small; the real B command log, slim and mid4 list. Outputs go to a temporary folder (run_test_clean.py, disk). No
result value is read or printed.
  1 the passed files used are unchanged (SHA256SUMS_pm_train1, SHA256SUMS_pm_e5_mm, cloth_mid2 SHA256SUMS_m2_train); SHA256SUMS_pm_e4 holds the new files;
    predfno_pred_variants.py is byte-equal to thread0-predfno/models/pred_variants.py; run_pm_e4.sh passes bash -n
  2 slim: only predictor._target_ differs from B's slim (B's NaN losses count as equal); the slim is never overwritten
  3 cmd: only the slim, the out folder and --tag differ from B's seed-0 command; --seeds 0
  4 params: E4's predictor is the OperatorPredictor (conv, width 96, kernel 3, 6 blocks); B's is the ViTPredictor; the counts as built by predictor_multi's
    hydra calls; one forward pass of a VWorldModel with E4's predictor on random tokens (CPU) gives a finite loss
  5 V-conv passes: one layer reads only its 3 x 3 neighbourhood; the receptive field of the 6 blocks is 13 x 13 of the 14 x 14 grid
  6 predictor_multi.py --list_only with E4's command writes the list; pm_e5.py vlist passes on it
  7 pm_e4.py train refuses a cmd.json whose command check did not pass
  8 run_pm_e4.sh stops on another card and on a PM_E4_TOKENS other than disk or b, and trains nothing
usage: CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_e4.py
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
TD = Path(tempfile.mkdtemp(prefix="pm_e4_", dir=base))
FAILS, N = [], [0]
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), OMP_NUM_THREADS="4")
E4 = TD / "e4"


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
    for d, files in ((PM, ["SHA256SUMS_pm_train1", "SHA256SUMS_pm_e5_mm", "SHA256SUMS_pm_e4"]), (ROOT / "results/cloth_mid2", ["SHA256SUMS_m2_train"])):
        p = subprocess.run(["sha256sum", "-c"] + files, cwd=d, capture_output=True, text=True)
        check(f"1 {d.name} {' '.join(files)}", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(PM / "SHA256SUMS_pm_e4") if l.strip()}
    check("1 SHA256SUMS_pm_e4 files", names == {"pm_e4.py", "run_pm_e4.sh", "predfno_pred_variants.py", "tests/test_pm_e4.py", "README_pm_e4.md"}, names)
    src = ROOT / "thread0-predfno/models/pred_variants.py"
    check("1 predfno copy byte-equal", src.exists() and src.read_bytes() == (PM / "predfno_pred_variants.py").read_bytes())
    check("1 bash -n run_pm_e4.sh", subprocess.run(["bash", "-n", str(PM / "run_pm_e4.sh")]).returncode == 0)


def t2():
    rc, out = run([PM / "pm_e4.py", "slim", "--out", E4])
    r = load(E4 / "slim_conv.json")
    check("2 slim: only predictor._target_", rc == 0 and r["passed"] and r["cfg_keys_differing"] == ["predictor._target_"], out)
    rc, out = run([PM / "pm_e4.py", "slim", "--out", E4])
    check("2 slim never overwritten", rc != 0 and "never overwritten" in out, out)


def t3():
    rc, out = run([PM / "pm_e4.py", "cmd", "--out", E4])
    r = load(E4 / "cmd.json")
    check("3 cmd", rc == 0 and r["V-one-change command"]["passed"] and r["positionals_differing"] == [0, 2] and r["options_differing"] == ["--tag"], out)


FWD = r'''
import json, sys
import torch
torch.set_num_threads(4)
sys.path.insert(0, sys.argv[1])
import pm_e4
from omegaconf import OmegaConf
S = torch.load(sys.argv[2], map_location="cpu", weights_only=False)
cfg = OmegaConf.create(S["cfg"])
torch.manual_seed(0)
pr, ae, pe = pm_e4.build_cpu(cfg, 30)
from models.visual_world_model import VWorldModel
from predictor_long import CachedTokens
m = VWorldModel(image_size=cfg.img_size, num_hist=1, num_pred=1, encoder=CachedTokens(384, 14), proprio_encoder=pe, action_encoder=ae, decoder=None,
                predictor=pr, proprio_dim=cfg.proprio_emb_dim, action_dim=cfg.action_emb_dim, concat_dim=cfg.concat_dim, num_action_repeat=cfg.num_action_repeat,
                num_proprio_repeat=cfg.num_proprio_repeat, train_encoder=False, train_predictor=True, train_decoder=False)
z, _, _, loss, comp = m({"visual": torch.randn(2, 2, 196, 384), "proprio": torch.zeros(2, 2, 1)}, torch.randn(2, 2, 30))
blk = pr.blocks[0]
print("RESULT " + json.dumps({"loss_finite": bool(torch.isfinite(loss)), "blocks": len(pr.blocks), "width": blk.down.out_features,
                              "mix": type(blk.mix).__name__, "kernel_shifts": len(blk.mix.shifts)}))
'''


def t4():
    rc, out = run([PM / "pm_e4.py", "params", "--slim", E4 / "cloth_sim_slim_conv.pt", "--out", E4 / "params.json"])
    r = load(E4 / "params.json")
    check("4 params", rc == 0 and r["passed"] and r["rows"]["E4"]["predictor_class"] == "OperatorPredictor" and r["rows"]["B"]["predictor_class"] == "ViTPredictor", out)
    (TD / "fwd.py").write_text(FWD)
    rc, out = run([TD / "fwd.py", PM, E4 / "cloth_sim_slim_conv.pt"])
    line = [l for l in out.split("\n") if l.startswith("RESULT ")]
    f = json.loads(line[-1][7:]) if line else {}
    check("4 VWorldModel forward with E4's predictor", rc == 0 and f.get("loss_finite") and f.get("blocks") == 6 and f.get("width") == 96
          and f.get("mix") == "LocalConv" and f.get("kernel_shifts") == 9, out[-500:])


def t5():
    rc, out = run([PM / "pm_e4.py", "vconv", "--out", E4 / "v_conv.json"])
    r = load(E4 / "v_conv.json")
    check("5 V-conv", rc == 0 and r["passed"] and r["receptive_field_rows"] == r["receptive_field_cols"] == 13 and r["blocks"] == 6, r)


def t6():
    argv = load(E4 / "cmd.json")["argv"]
    (E4 / "out").mkdir(exist_ok=True)
    rc, out = run(argv[1:] + ["--list_only"])
    sp = E4 / "out" / "train_cloth_sim_h1f5_mid4conv_split.json"
    check("6 list_only", rc == 0 and sp.exists(), out)
    rc, out = run([PM / "pm_e5.py", "vlist", "--split", sp, "--out", E4 / "v_list.json"])
    check("6 vlist", rc == 0 and load(E4 / "v_list.json")["passed"], out)


def t7():
    bad = TD / "cmd_bad.json"
    bad.write_text(json.dumps({"argv": ["python", "repro/colab/predictor_multi.py"], "V-one-change command": {"passed": False}}))
    rc, out = run([PM / "pm_e4.py", "train", "--cmd", bad])
    check("7 refuses an unchecked command", rc != 0 and "did not pass" in out, out[-300:])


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
    env = dict(ENV, DINO_WORK=str(w), PM_PY=str(fake))
    p = subprocess.run(["bash", str(PM / "run_pm_e4.sh")], capture_output=True, text=True, env=env)
    msg = (w / "runs/ptc_mech/e4_train/E4_FAILED").read_text() if (w / "runs/ptc_mech/e4_train/E4_FAILED").exists() else ""
    check("8 stops on another card", p.returncode != 0 and "training card must be" in msg, p.stdout[-300:] + p.stderr[-300:] + msg)
    p = subprocess.run(["bash", str(PM / "run_pm_e4.sh")], capture_output=True, text=True, env=dict(env, PM_E4_TOKENS="gpu"))
    msg = (w / "runs/ptc_mech/e4_train/E4_FAILED").read_text() if (w / "runs/ptc_mech/e4_train/E4_FAILED").exists() else ""
    check("8 refuses another token place", p.returncode != 0 and "PM_E4_TOKENS" in msg, msg)
    check("8 nothing made", not (w / "runs/ptc_mech/e4_train/cmd.json").exists() and not (w / "runs/ptc_mech/e4_train/tokens").exists())


try:
    E4.mkdir(parents=True)
    for t in (t1, t2, t3, t4, t5, t6, t7, t8):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
