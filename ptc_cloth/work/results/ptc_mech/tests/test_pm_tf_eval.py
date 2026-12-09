"""Test of the teacher-forcing evaluation (pm_tf_eval.py, run_pm_tf_eval.sh; design results/lab/design/20261208_ptc_mechanism/design.md 4.1, 6.1, 15, 20.5; Coder
2026-12-08). CPU, small (1 episode of 2 sets, four torch threads). The made-up states are the seed-0 initial weights of E5 (history 4) and E4 (conv) built by the
passed pm_e5.build_cpu / pm_e4.build_cpu from slims made by the passed pm_e5.py / pm_e4.py; a temporary DINO_TRAIN links the base run (its decoder). No trained
value is read. Outputs go to a temporary folder (run_test_clean.py, disk).
  1 the passed files used are unchanged (SHA256SUMS_pm_train1, _pm_e4; cloth_mid4 m4_stage1, m4_stage2; lc6_patch stage0); SHA256SUMS_pm_tf_eval holds the new
    files; run_pm_tf_eval.sh passes bash -n
  2 build of E5 (mm) and E4 (local): the merged checkpoints hold the states' predictor, action and proprio tensors and the base run's decoder; num_hist 4 / 1;
    the predictor target (ViT / pm_e4.conv_predictor); an existing build is refused
  3 rollout_h: with history 1 (E4) it equals lcfs_dino_eval.rollout_c4 bit for bit; with history 4 (E5) the first rolled-out frame (from the real frames 0-3)
    equals the prediction of frame 4 from the real frames 0-3 at batch 1 bit for bit, and cloth_size_eval.ahead's (nine windows in one batch) within 1e-4
  4 eval of E5 and E4 (--max_eps 1 --max_sets 2): the label file has the keys of dino_mid4.npz for <label>_s0_e14 / _e15 and the shared keys; meta H 4 / 1
  5 collect writes dino_pm.npz / .json with both labels; a label file whose px/real differs is refused
  6 choice writes e5_choice.json (labels E5 / E5alt) and is never overwritten
  7 run_pm_tf_eval.sh: eval stops on another card; E5 eval stops without e5_choice.json; build stops without E5_DONE
usage: CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_tf_eval.py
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
TD = Path(tempfile.mkdtemp(prefix="pm_tf_eval_", dir=base))
FAILS, N = [], [0]


def sourced_env():
    p = subprocess.run(["bash", "-c", "source repro/env.sh >/dev/null 2>&1; env -0"], cwd=REPO, capture_output=True)
    env = dict(kv.split("=", 1) for kv in p.stdout.decode().split("\0") if "=" in kv)
    env.update(CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), OMP_NUM_THREADS="4", DINO_TRAIN=str(TD / "train"))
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


def load(p):
    return json.load(open(p))


def t1():
    for d, files in ((PM, ["SHA256SUMS_pm_train1", "SHA256SUMS_pm_e4", "SHA256SUMS_pm_tf_eval"]),
                     (ROOT / "results/cloth_mid4", ["SHA256SUMS_m4_stage1", "SHA256SUMS_m4_stage2"]), (ROOT / "results/lc6_patch", ["SHA256SUMS_stage0"])):
        p = subprocess.run(["sha256sum", "-c"] + files, cwd=d, capture_output=True, text=True)
        check(f"1 {d.name} {' '.join(files)}", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(PM / "SHA256SUMS_pm_tf_eval") if l.strip()}
    check("1 SHA256SUMS_pm_tf_eval files", names == {"pm_tf_eval.py", "run_pm_tf_eval.sh", "tests/test_pm_tf_eval.py", "README_pm_tf_eval.md"}, names)
    check("1 bash -n run_pm_tf_eval.sh", subprocess.run(["bash", "-n", str(PM / "run_pm_tf_eval.sh")]).returncode == 0)


MAKE = r'''
import json, sys, torch
from pathlib import Path
from omegaconf import OmegaConf
sys.path.insert(0, sys.argv[1])
import pm_e5, pm_e4
row, slim, out, stem = sys.argv[2], sys.argv[3], Path(sys.argv[4]), sys.argv[5]
S = torch.load(slim, map_location="cpu", weights_only=False)
cfg = OmegaConf.create(S["cfg"])
torch.manual_seed(0)
if row == "E5":
    _, pr, ae, pe = pm_e5.build_cpu(cfg, 30)
else:
    pr, ae, pe = pm_e4.build_cpu(cfg, 30)
out.mkdir(parents=True, exist_ok=True)
for e in (14, 15):
    torch.save({"model_name": stem, "epoch": e, "predictor": pr.state_dict(), "action_encoder": ae.state_dict(), "proprio_encoder": pe.state_dict()}, out / f"{stem}_ep{e}.pt")
print("made")
'''

DRIVER = r'''
import sys
sys.path.insert(0, sys.argv[1])
import pm_tf_eval as X
X.VERSIONS[("E5", "mm")].update(slim=sys.argv[2], states=sys.argv[3])
X.VERSIONS[("E4", "local")].update(slim=sys.argv[4], states=sys.argv[5])
sys.exit(X.main(sys.argv[6:]))
'''

ROLL = r'''
import sys, json, torch
sys.path.insert(0, sys.argv[1])
import pm_tf_eval as X
import m4_train as MT
P, _ = MT.swap()
X.repo_paths()
P.dino_env()
sys.path.insert(0, str(P.ROOT / "results" / "lehami_lcfs"))
import hydra
from cloth_size_eval import ahead, load_model
from datasets.acwm_phys_dset import ACWMPhysDataset
from eval_acwm_phys import Episode, OBS_HW
import lcfs_dino_eval as LF
out = {}
for name, H in (("train_cloth_sim_h1f5_mid4conv_s0", 1), ("train_cloth_sim_h1f5_mid4h4_s0", 4)):
    m, cfg = load_model(name, 14, torch.device("cpu"))
    ds = cfg.env.dataset
    tf = hydra.utils.instantiate(ds.transform)
    kw = dict(normalize_action=cfg.normalize_action, action_dims=list(ds.action_dims), action_format=ds.action_format)
    train = ACWMPhysDataset(ds.data_path, "ind_train", **kw)
    d = ACWMPhysDataset(ds.data_path, "ind_test", transform=tf, action_stats=(train.action_mean, train.action_std), **kw)
    ep = Episode(d, 0, tf, OBS_HW["cloth_sim"])
    fo, fa = ep.vis[: 5 * 12 + 1: 5], ep.act[: 5 * 12].reshape(12, -1)
    with torch.no_grad():
        r = X.rollout_h(m, fo, fa, H, torch.device("cpu"))
        if H == 1:
            out["h1_equals_rollout_c4"] = bool(torch.equal(r, LF.rollout_c4(m, fo, fa, torch.device("cpu"))[1:]))
        else:
            zr1, _ = m.rollout({"visual": fo[None, 0:4], "proprio": torch.zeros(1, 4, 1)}, fa[None, 0:4])      # frame 4 from the real frames 0-3, batch 1
            out["h4_first_equals_one_step_batch1"] = bool(torch.equal(r[0], zr1["visual"][0, -1]))
            st_, zk = ahead(m, fo, fa, H, 1, torch.device("cpu"))                                           # the nine windows in one batch
            out["h4_first_vs_ahead_rel"] = float(((r[0] - zk["visual"][0, 0]).norm() / zk["visual"][0, 0].norm()))
            out["ahead_first_index"] = st_
print("RESULT " + json.dumps(out))
'''


def setup_inputs():
    """slims by the passed pm_e5.py / pm_e4.py, states from build_cpu, a DINO_TRAIN that links the base run"""
    (TD / "train" / "outputs").mkdir(parents=True)
    os.symlink(ROOT / "train_runs/outputs/train_cloth_sim_h1f5", TD / "train/outputs/train_cloth_sim_h1f5")
    for tool, sub in (("pm_e5.py", "e5"), ("pm_e4.py", "e4")):
        rc, out = run([PM / tool, "slim", "--out", TD / sub])
        check(f"0 slim by {tool}", rc == 0, out[-300:])
    (TD / "make.py").write_text(MAKE)
    for row, slim, sub, stem in (("E5", TD / "e5/cloth_sim_slim_h4.pt", "e5/out", "train_cloth_sim_h1f5_mid4h4_s0"),
                                 ("E4", TD / "e4/cloth_sim_slim_conv.pt", "e4/out", "train_cloth_sim_h1f5_mid4conv_s0")):
        rc, out = run([TD / "make.py", PM, row, slim, TD / sub, stem])
        check(f"0 states {row}", rc == 0, out[-300:])
    (TD / "driver.py").write_text(DRIVER)


def drv(args):
    return run([TD / "driver.py", PM, TD / "e5/cloth_sim_slim_h4.pt", TD / "e5/out", TD / "e4/cloth_sim_slim_conv.pt", TD / "e4/out"] + [str(x) for x in args])


def t2():
    for row, ver, H in (("E5", "mm", 4), ("E4", "local", 1)):
        rc, out = drv(["build", "--row", row, "--version", ver, "--work", TD / "tf_build"])
        r = load(TD / "tf_build" / f"build_{row}_{ver}.json") if (TD / "tf_build" / f"build_{row}_{ver}.json").exists() else {}
        check(f"2 build {row}", rc == 0 and r.get("passed") and r.get("num_hist") == H, out[-500:])
    rc, out = drv(["build", "--row", "E4", "--version", "local", "--work", TD / "tf_build2"])
    check("2 an existing build is refused", rc != 0 and "never overwritten" in out, out[-200:])


def t3():
    (TD / "roll.py").write_text(ROLL)
    rc, out = run([TD / "roll.py", PM])
    line = [l for l in out.split("\n") if l.startswith("RESULT ")]
    r = json.loads(line[-1][7:]) if line else {}
    check("3 rollout_h", rc == 0 and r.get("h1_equals_rollout_c4") and r.get("h4_first_equals_one_step_batch1") and r.get("ahead_first_index") == 4
          and r.get("h4_first_vs_ahead_rel", 1) <= 1e-4, (r, out[-400:]))


def keys(p):
    return {x[:-4] for x in zipfile.ZipFile(p).namelist()}


def t4_5_6():
    ev = TD / "eval"
    for row, ver, lab, H in (("E5", "mm", "E5", 4), ("E4", "local", "E4", 1)):
        rc, out = drv(["eval", "--row", row, "--version", ver, "--label", lab, "--out", ev / "tf", "--device", "cpu", "--workers", "1", "--max_eps", "1",
                       "--max_sets", "2"])
        f = ev / "tf" / f"{lab}.npz"
        check(f"4 eval {lab}", rc == 0 and f.exists(), out[-500:])
        if f.exists():
            k = keys(f)
            want = {f"px/{q}/{lab}_s0_e{e}/nine/a026" for q in ("roll_shared", "one_shared", "roll_own", "one_own", "recon_own") for e in (14, 15)}
            want |= {f"z1_std/{lab}_s0_e{e}/nine/a026" for e in (14, 15)} | {"px/real/nine/a026", "names/nine/a026", "z1/copy/nine/a026", "z1_std/copy/nine/a026"}
            check(f"4 {lab} keys", want <= k, sorted(want - k)[:5])
            check(f"4 {lab} meta H", load(f.with_suffix(".json"))["H"] == H)
    rc, out = run([PM / "pm_tf_eval.py", "collect", "--dir", ev])
    m = load(ev / "dino_pm.json") if (ev / "dino_pm.json").exists() else {}
    check("5 collect", rc == 0 and set(m.get("labels", {})) == {"E5", "E4"} and m.get("shared_keys_equal"), out[-300:])
    import numpy as np
    ev2 = TD / "eval2"
    (ev2 / "tf").mkdir(parents=True)
    for lab in ("E5", "E4"):
        shutil.copy(ev / "tf" / f"{lab}.json", ev2 / "tf" / f"{lab}.json")
        z = dict(np.load(ev / "tf" / f"{lab}.npz", allow_pickle=False))
        if lab == "E4":
            z["px/real/nine/a026"] = z["px/real/nine/a026"] + 1.0
        np.savez(ev2 / "tf" / f"{lab}.npz", **z)
    rc, out = run([PM / "pm_tf_eval.py", "collect", "--dir", ev2])
    check("5 collect refuses different shared keys", rc != 0 and "differ" in out, out[-200:])
    args = ["choice", "--dir", ev, "--chosen", "mm", "--chosen_card", "NVIDIA GeForce RTX 3090", "--chosen_torch", "2.3.0+cu121", "--by", "test"]
    rc, out = run([PM / "pm_tf_eval.py"] + args)
    c = load(ev / "e5_choice.json") if (ev / "e5_choice.json").exists() else {}
    check("6 choice", rc == 0 and c.get("labels") == {"E5": "mm", "E5alt": None}, c)
    rc, out = run([PM / "pm_tf_eval.py"] + args)
    check("6 choice never overwritten", rc != 0 and "never overwritten" in out, out[-200:])


FAKE = '''#!/usr/bin/env bash
if [ "$1" = "-c" ]; then case "$2" in *get_device_name*) echo "${FAKE_GPU:-NVIDIA GeForce RTX 3060}"; exit 0 ;; esac; fi
exec __PY__ "$@"
'''


def t7():
    fake = TD / "fakepy"
    fake.write_text(FAKE.replace("__PY__", str(PY)))
    fake.chmod(0o755)
    w = TD / "w"
    (w / "results").mkdir(parents=True)
    for name in ("ptc_mech", "cloth_mid4", "lc6_patch"):
        os.symlink(ROOT / "results" / name, w / "results" / name)
    os.symlink(REPO, w / "thread0-clothsize")
    env = dict(ENV, DINO_WORK=str(w), PM_PY=str(fake))
    sh = str(PM / "run_pm_tf_eval.sh")
    msg = lambda: (w / "runs/ptc_mech/TF_FAILED").read_text() if (w / "runs/ptc_mech/TF_FAILED").exists() else ""
    p = subprocess.run(["bash", sh, "eval", "E4", "local", "E4"], capture_output=True, text=True, env=env)
    check("7 eval stops on another card", p.returncode != 0 and "3090 Ti" in msg(), msg())
    (w / "runs/ptc_mech/TF_BUILD_E5_mm_DONE").write_text("x\n")
    p = subprocess.run(["bash", sh, "eval", "E5", "mm", "E5"], capture_output=True, text=True, env=dict(env, FAKE_GPU="NVIDIA GeForce RTX 3090 Ti"))
    check("7 E5 eval needs e5_choice.json", p.returncode != 0 and "e5_choice.json" in msg(), msg())
    p = subprocess.run(["bash", sh, "build", "E5", "mm"], capture_output=True, text=True, env=env)
    check("7 build needs E5_DONE", p.returncode != 0 and "E5_DONE" in msg(), msg())


try:
    t1()
    setup_inputs()
    for t in (t2, t3, t4_5_6, t7):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
