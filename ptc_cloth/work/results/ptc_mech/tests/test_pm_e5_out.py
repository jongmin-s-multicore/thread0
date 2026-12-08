"""Test of the outside E5 run (pm_e5_out.py, run_pm_e5_outside.sh, outside_e5/*.template; design results/lab/design/20261208_ptc_mechanism/design.md 20; Coder
2026-12-08). CPU, small (two real a060_train episodes for the token wrapper; the DINOv2 encoder of B's slim on the CPU; four torch threads, no workers). A
made-up outside DINO_WORK in a temporary folder (run_test_clean.py, disk) holds links to this machine's files. No result value is read or printed.
  1 the passed files used are unchanged (SHA256SUMS_pm_train1, cloth_mid2 SHA256SUMS_m2_train); SHA256SUMS_pm_e5_out holds the new files; the templates have
    no path of this machine; the runner passes bash -n
  2 prep writes the reference files with the outside DINO_WORK and DATASET_DIR (no placeholder left); with them pm_e5.py (passed) slim, cmd and windows pass
    V-hist parts 1, 2 and 4 on the outside folders, and the command equals this machine's E5 command (runs/ptc_mech/e5_train/cmd.json) but the slim, data
    root and out folder; with PM_TOKEN_DEVICES cuda:0 only --token_devices differs as well
  3 the encode_split wrapper returns the original's tokens unchanged and writes token_sample.npz whose rows are the original's sample rows (bit-equal)
  4 the VWorldModel wrapper records the sha256 of the training model's predictor and encoders; after torch.manual_seed(0) in predictor_multi's build order it
    equals pm_e5_out.py initref's value
  5 pack copies the listed files, writes env.txt, steps.json and SHA256SUMS (sha256sum -c passes), writes the outside folders as $DINO_WORK / $DATASET_DIR /
    $HOME in text files, refuses a missing file and an existing folder
  6 tokref reads the sample frames of a memmap token store (rows bit-equal)
  7 run_pm_e5_outside.sh refuses a RUN_ID with other characters, a missing dataset, and two visible cards
usage: CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_e5_out.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PMD = HERE.parent
ROOT = PMD.parents[1]
PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
REPO = ROOT / "thread0-clothsize"
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="pm_e5_out_", dir=base))
FAILS, N = [], [0]
TH = os.environ.get("DINO_TORCH_HOME") or str(ROOT / "torch_home")
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", TORCH_HOME=TH)
OW = TD / "outside_work"
OD = TD / "outside_data"


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-600:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def run(args, env, cwd=REPO):
    p = subprocess.run([str(PY)] + [str(x) for x in args], cwd=cwd, capture_output=True, text=True, env=env)
    return p.returncode, p.stdout + p.stderr


def outside():
    """a made-up outside DINO_WORK: results (links), thread0-clothsize (link), the shipped inputs (links), a data root holding cloth_sim (link)"""
    (OW / "results").mkdir(parents=True)
    for name in ("ptc_mech", "cloth_mid2"):
        os.symlink(ROOT / "results" / name, OW / "results" / name)
    os.symlink(REPO, OW / "thread0-clothsize")
    (OW / "runs/cloth_size/slim").mkdir(parents=True)
    os.symlink(ROOT / "runs/cloth_size/slim/cloth_sim_slim.pt", OW / "runs/cloth_size/slim/cloth_sim_slim.pt")
    sp = OW / "runs/lab/cloth_mid4_seeds03/train/out"
    sp.mkdir(parents=True)
    shutil.copy2(ROOT / "runs/lab/cloth_mid4_seeds03/train/out/train_cloth_sim_h1f5_mid4_split.json", sp)
    OD.mkdir()
    os.symlink("/data/dinowm/data/cloth_sim", OD / "cloth_sim")
    return dict(ENV, DINO_WORK=str(OW), DATASET_DIR=str(OD))


def t1():
    for d, files in ((PMD, ["SHA256SUMS_pm_train1", "SHA256SUMS_pm_e5_out"]), (ROOT / "results/cloth_mid2", ["SHA256SUMS_m2_train"])):
        p = subprocess.run(["sha256sum", "-c"] + files, cwd=d, capture_output=True, text=True)
        check(f"1 {d.name} {' '.join(files)}", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(PMD / "SHA256SUMS_pm_e5_out") if l.strip()}
    check("1 SHA256SUMS_pm_e5_out files", names == {"pm_e5_out.py", "run_pm_e5_outside.sh", "outside_e5/train.log.template", "outside_e5/train_s0.log.template",
                                                    "tests/test_pm_e5_out.py", "README_pm_e5_out.md"}, names)
    t = "".join((PMD / "outside_e5" / f).read_text() for f in ("train.log.template", "train_s0.log.template"))
    check("1 templates without this machine's paths", "/home/" not in t and "/data/dinowm" not in t and "@DINO_WORK@" in t and "@DATASET_DIR@" in t)
    check("1 bash -n run_pm_e5_outside.sh", subprocess.run(["bash", "-n", str(PMD / "run_pm_e5_outside.sh")]).returncode == 0)


def t2(env):
    E = OW / "runs/ptc_mech/e5_out"
    rc, out = run([PMD / "pm_e5_out.py", "prep", "--ref", E / "ref"], env)
    ref = (E / "ref/train.log").read_text()
    check("2 prep", rc == 0 and "@DINO_WORK@" not in ref and "@DATASET_DIR@" not in ref and str(OW.resolve()) in ref and str(OD.resolve()) in ref, out + ref[:300])
    env2 = dict(env, PM_B_LOG=str(E / "ref/train.log"), PM_B_TRAIN_LOG=str(E / "ref/train_s0.log"), PM_DATA=str(OD))
    for sub, extra in (("slim", []), ("cmd", []), ("windows", [])):
        o = E / "windows.json" if sub == "windows" else E
        rc, out = run([PMD / "pm_e5.py", sub, "--out", o] + extra, env2)
        check(f"2 pm_e5.py {sub} on the outside folders", rc == 0, out)
    c = json.load(open(E / "cmd.json"))
    mine = json.load(open(ROOT / "runs/ptc_mech/e5_train/cmd.json"))["argv"]
    diff = [i for i, (x, y) in enumerate(zip(c["argv"], mine)) if x != y]
    check("2 command = this machine's but slim, data root, out", len(c["argv"]) == len(mine) and diff == [2, 3, 4] and c["argv"][3] == str(OD.resolve()), (diff, c["argv"][:5]))
    E2 = OW / "runs/ptc_mech/e5_out80"
    E2.mkdir(parents=True)
    rc, out = run([PMD / "pm_e5.py", "cmd", "--out", E2, "--token_devices", "cuda:0"], env2)
    c2 = json.load(open(E2 / "cmd.json"))
    check("2 cuda:0 only adds --token_devices", rc == 0 and c2["V-hist part 2"]["passed"] and c2["options_differing"] == ["--tag", "--token_devices"], out)


INNER = r'''
import json, os, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import torch, hydra
from omegaconf import OmegaConf
from torchvision import transforms
torch.set_num_threads(4)
import pm_e5_out as X
X.SAMPLE_EPISODES = (0, 1)
PM = X.trainer()
orig_encode, VWM = PM.encode_split, PM.VWorldModel
run = Path(sys.argv[2]); run.mkdir(parents=True, exist_ok=True)
X.wrap(PM, run)
from datasets.acwm_phys_dset import ACWMPhysDataset
S = torch.load(sys.argv[3], map_location="cpu", weights_only=False)
cfg = OmegaConf.create(S["cfg"])
ds = OmegaConf.create(OmegaConf.to_container(cfg.env.dataset))
d = ACWMPhysDataset("/data/dinowm/data/cloth_sim", "a060_train", transform=hydra.utils.instantiate(ds.transform), normalize_action=cfg.normalize_action,
                    action_dims=list(ds.action_dims), action_format=ds.action_format, action_stats=(S["action_mean"], S["action_std"]))
eps = [(d, 0), (d, 1)]
enc = hydra.utils.instantiate(cfg.encoder).eval()
resize = transforms.Resize(cfg.img_size // 16 * enc.patch_size)
dev = torch.device("cpu")
parts, offs = PM.encode_split(eps, enc, resize, dev, 0, [dev])
ref_parts, ref_offs = orig_encode(eps, enc, resize, dev, 0, [dev])
out = {"tokens_unchanged": bool(torch.equal(torch.cat([t for _, t in parts]), torch.cat([t for _, t in ref_parts])))}
import numpy as np
z = np.load(run / "token_sample.npz")
rows = [int(ref_offs[k]) + f for k in (0, 1) for f in X.SAMPLE_FRAMES]
out["sample_equal"] = bool(np.array_equal(z["tokens"], torch.cat([t for _, t in ref_parts])[rows].numpy()))
# VWorldModel wrapper: predictor_multi's build order after manual_seed(0), with the CPU mask patch of pm_e5.build_cpu
sys.path.insert(0, sys.argv[1])
import pm_e5
from omegaconf import OmegaConf as OC
S4 = torch.load(sys.argv[4], map_location="cpu", weights_only=False)
cfg4 = OC.create(S4["cfg"])
torch.manual_seed(0)
m, pr, ae, pe = pm_e5.build_cpu(cfg4, 6 * cfg4.frameskip)
from predictor_long import CachedTokens
rec = PM.VWorldModel(image_size=cfg4.img_size, num_hist=cfg4.num_hist, num_pred=cfg4.num_pred, encoder=CachedTokens(384, 14), proprio_encoder=pe,
                     action_encoder=ae, decoder=None, predictor=pr, proprio_dim=cfg4.proprio_emb_dim, action_dim=cfg4.action_emb_dim,
                     concat_dim=cfg4.concat_dim, num_action_repeat=cfg4.num_action_repeat, num_proprio_repeat=cfg4.num_proprio_repeat,
                     train_encoder=False, train_predictor=True, train_decoder=False)
out["init_recorded"] = json.load(open(run / "init.json"))["training_model"]
print("RESULT " + json.dumps(out))
'''


def t3_4(env):
    (TD / "inner.py").write_text(INNER)
    slim4 = OW / "runs/ptc_mech/e5_out/cloth_sim_slim_h4.pt"
    p = subprocess.run([str(PY), str(TD / "inner.py"), str(PMD), str(TD / "wrapped"), str(ROOT / "runs/cloth_size/slim/cloth_sim_slim.pt"), str(slim4)],
                       cwd=REPO, capture_output=True, text=True, env=env)
    line = [l for l in p.stdout.split("\n") if l.startswith("RESULT ")]
    r = json.loads(line[-1][7:]) if line else {}
    check("3 run", p.returncode == 0 and r, p.stdout[-800:] + p.stderr[-800:])
    check("3 tokens unchanged by the wrapper", r.get("tokens_unchanged"), r)
    check("3 token sample = original rows", r.get("sample_equal"), r)
    rc, out = run([PMD / "pm_e5_out.py", "initref", "--slim", slim4, "--out", TD / "initref.json"], env)
    ref = json.load(open(TD / "initref.json"))["training_model"] if rc == 0 else None
    check("4 init record = initref", rc == 0 and r.get("init_recorded") == ref, (out, r.get("init_recorded"), ref))


def t5(env):
    run_dir = TD / "packrun"
    o = run_dir / "out"
    o.mkdir(parents=True)
    for e in (14, 15):
        (o / f"train_cloth_sim_h1f5_mid4h4_s0_ep{e}.pt").write_bytes(os.urandom(64))
    (o / "train_cloth_sim_h1f5_mid4h4_s0.jsonl").write_text(json.dumps({"note": f"x {OW.resolve()}/y and {OD.resolve()}/cloth_sim"}) + "\n")
    (o / "train_cloth_sim_h1f5_mid4h4_split.json").write_text("{}")
    for n in ("cmd.json", "slim_h4.json", "windows.json", "params.json", "v_list.json", "token_sample.json", "init.json", "run.json"):
        (run_dir / n).write_text(json.dumps({"p": f"{OW.resolve()}/runs", "d": str(OD), "h": f"{os.environ.get('HOME', '/x')}/z"}))
    (run_dir / "token_sample.npz").write_bytes(os.urandom(32))
    up = TD / "upload/runs/E5_card_test"
    rc, out = run([PMD / "pm_e5_out.py", "pack", "--run", run_dir, "--out", up], env)
    check("5 pack", rc == 0 and (up / "SHA256SUMS").exists() and (up / "env.txt").exists() and (up / "steps.json").exists(), out)
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=up, capture_output=True, text=True)
    check("5 SHA256SUMS -c", p.returncode == 0, p.stdout[-300:])
    txt = "".join((up / f).read_text() for f in ("cmd.json", "train_cloth_sim_h1f5_mid4h4_s0.jsonl"))
    check("5 folders written as placeholders", str(OW.resolve()) not in txt and str(OD.resolve()) not in txt and "$DINO_WORK" in txt and "$DATASET_DIR" in txt
          and os.environ.get("HOME", "/nohome") not in txt, txt[:300])
    check("5 binary files copied as they are", (up / "train_cloth_sim_h1f5_mid4h4_s0_ep14.pt").read_bytes() == (o / "train_cloth_sim_h1f5_mid4h4_s0_ep14.pt").read_bytes())
    rc, out = run([PMD / "pm_e5_out.py", "pack", "--run", run_dir, "--out", up], env)
    check("5 an existing folder is refused", rc != 0 and "never overwritten" in out, out)
    (run_dir / "init.json").unlink()
    rc, out = run([PMD / "pm_e5_out.py", "pack", "--run", run_dir, "--out", TD / "upload/runs/other"], env)
    check("5 a missing file is refused", rc != 0 and "missing" in out, out)


TOKREF = r'''
import json, sys
import numpy as np
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import pm_e5_out as X
X.SAMPLE_EPISODES = (0, 1)
t = Path(sys.argv[2]); t.mkdir()
mm = np.memmap(t / "train_tokens.f16", dtype=np.float16, mode="w+", shape=(128, 196, 384))
mm[:] = np.random.default_rng(0).standard_normal((128, 196, 384)).astype(np.float16); mm.flush()
(t / "tokens.json").write_text(json.dumps({"file": "train_tokens.f16", "shape": [128, 196, 384], "frames": 128}))
split = {"splits": {"a060_train": {"train": ["e0.mp4", "e1.mp4"]}, "a080_train": {"train": []}, "a125_train": {"train": []}, "a160_train": {"train": []}}}
(t / "split.json").write_text(json.dumps(split))
X.main(["tokref", "--tokens", str(t), "--split", str(t / "split.json"), "--out", str(t / "ref.npz")])
z = np.load(t / "ref.npz")
print("RESULT " + json.dumps({"equal": bool(np.array_equal(z["tokens"], np.asarray(mm[[0, 32, 64, 96]]))), "names": [str(x) for x in z["names"]]}))
'''


def t6(env):
    (TD / "tokref.py").write_text(TOKREF)
    p = subprocess.run([str(PY), str(TD / "tokref.py"), str(PMD), str(TD / "tokstore")], capture_output=True, text=True, env=env)
    line = [l for l in p.stdout.split("\n") if l.startswith("RESULT ")]
    r = json.loads(line[-1][7:]) if line else {}
    check("6 tokref rows", p.returncode == 0 and r.get("equal") and r.get("names", [""])[0] == "a060_train/e0.mp4#frame0", p.stdout[-300:] + p.stderr[-300:])


FAKE = '''#!/usr/bin/env bash
if [ "$1" = "-c" ]; then case "$2" in *get_device_properties*) echo "2|NVIDIA A100-SXM4-40GB|39|2.3.0+cu121"; exit 0 ;; esac; fi
exec __PY__ "$@"
'''


def t7(env):
    fake = TD / "fakepy"
    fake.write_text(FAKE.replace("__PY__", str(PY)))
    fake.chmod(0o755)
    sh = str(OW / "results/ptc_mech/run_pm_e5_outside.sh")
    p = subprocess.run(["bash", sh], capture_output=True, text=True, env=dict(env, RUN_ID="me@example", PM_PY=str(fake)))
    check("7 RUN_ID with other characters refused", p.returncode != 0 and "RUN_ID" in p.stderr, p.stderr[-200:])
    p = subprocess.run(["bash", sh], capture_output=True, text=True, env=dict(env, RUN_ID="t1", PM_PY=str(fake), DATASET_DIR=str(TD / "nodata")))
    msg = (OW / "runs/ptc_mech/e5_out/E5_FAILED").read_text() if (OW / "runs/ptc_mech/e5_out/E5_FAILED").exists() else ""
    check("7 missing dataset refused", p.returncode != 0 and "hanbin5/cloth-sim" in msg, p.stdout[-300:] + msg)
    p = subprocess.run(["bash", sh], capture_output=True, text=True, env=dict(env, RUN_ID="t1", PM_PY=str(fake)))
    msg = (OW / "runs/ptc_mech/e5_out/E5_FAILED").read_text() if (OW / "runs/ptc_mech/e5_out/E5_FAILED").exists() else ""
    check("7 two cards refused", p.returncode != 0 and "2 cards visible" in msg, p.stdout[-300:] + msg)


try:
    t1()
    env = outside()
    for t in (t2, t3_4, t5, t6, t7):
        try:
            t(env)
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
