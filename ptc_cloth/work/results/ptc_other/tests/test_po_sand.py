"""Test of the Push Sand part of PT-C on other datasets (po_sand.py, po_sand_train.py, run_po_sand.sh; design results/lab/design/20261208_ptc_other_datasets/
design.md 3, 6, 12.2.3; Coder 2026-12-08). CPU, small (2 or 3 training episodes, four torch threads). The real ACWM-Phys push_sand data, the baseline's
hydra.yaml and checkpoint, the October token file and cloth mid4 C seed 0's config of this machine; outputs in a temporary store. No result value is read.
  1 sha256: lc6_patch SHA256SUMS_stage0, _stage1_v3 unchanged; SHA256SUMS_po_sand holds the new files; bash -n
  2 split: 1,605 / 179 episodes = an independent randperm(1784, seed 42) (90 %); the action mean and std = an independent pose_next computation (std + 1e-6)
  3 actions (3 episodes): rows = the raw pose_next actions, the last row of an episode NaN, the json's episodes in the list order
  4 cache (2 episodes, CPU): tokens = the baseline model's encode_obs (plan.load_model, the October token path; bit equal, float16); train_actions = the
    normalized actions; index fields
  5 stats by lc6p_stats.py (unchanged); vlist passes; vlist fails with an episode from validation; pairing passes; pairing fails with actions shifted by a row
  6 vtoken-ref = sand_tokens_real.npy rows (ind e, ood 100 + e; steps frame / 5); vtoken of a sample against itself passes, against 2 % noise fails
  7 po_sand_train: 2 steps on the CPU; config parameters = cloth C's - 100; action embedding weight (10, 20, 1); action record = the baseline's normalization;
    sand_inputs.json; V-recipe against the real C seed 0 config differs only in the test's arguments (batch, steps, ckpt_steps); a made-up config with allowed
    differences passes, one with parameters - 90 or another batch fails
  8 chain (fake python for po_sand_train only): seed 0 -> SAND_TRAIN_DONE, V-token, V-list, pairing, V-recipe passed; a missing input stops; V-token fails with a
    perturbed reference (nothing trained); V-recipe fails -> the training is stopped, and started again it stops without training
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -p MemoryMax=8G python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python \
         results/ptc_other/tests/test_po_sand.py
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
PO = HERE.parent
ROOT = PO.parents[1]
LC = ROOT / "results" / "lc6_patch"
PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
REPO = ROOT / "thread0-clothsize"
REF_C = ROOT / "train_runs" / "cloth_mid4" / "PTC_s0" / "config.json"
BASE = ROOT / "train_runs" / "outputs" / "train_sand_h1f5"
DATA = "$DATA/data/acwm_phys/particle/push_sand"
REF_TOK = Path("$DATA/data/acwm_ood_tokens/sand_tokens_real.npy")
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="po_sand_", dir=base))
STORE = TD / "store"
FAILS, N = [], [0]
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", PO_ROOT=str(ROOT), PO_SAND_STORE=str(STORE), DINO_WORK=str(ROOT))


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-700:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run(args, env=None, cwd=REPO):
    p = subprocess.run([str(PY)] + [str(x) for x in args], cwd=cwd, capture_output=True, text=True, env=env or ENV)
    return p.returncode, p.stdout + p.stderr


def po(*args, env=None):
    return run(["-I", PO / "po_sand.py"] + list(args), env=env)


def load(p):
    return json.load(open(p))


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_stage0", "SHA256SUMS_stage1_v3"], cwd=LC, capture_output=True, text=True)
    check("1 lc6_patch sha256", p.returncode == 0, p.stdout[-300:] + p.stderr)
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_po_sand"], cwd=PO, capture_output=True, text=True)
    check("1 SHA256SUMS_po_sand", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(PO / "SHA256SUMS_po_sand") if l.strip()}
    check("1 SHA256SUMS_po_sand files", names == {"po_sand.py", "po_sand_train.py", "run_po_sand.sh", "tests/test_po_sand.py", "README_po_sand.md"}, names)
    check("1 bash -n run_po_sand.sh", subprocess.run(["bash", "-n", str(PO / "run_po_sand.sh")]).returncode == 0)


def raw_dataset():
    sys.path.insert(0, str(REPO))
    from datasets.acwm_phys_dset import ACWMPhysDataset
    return ACWMPhysDataset(DATA, "ind_train", normalize_action=False, action_format="pose_next")


def t2():
    import torch
    rc, out = po("split")
    s = load(STORE / "split.json")
    perm = torch.randperm(1784, generator=torch.Generator().manual_seed(42)).tolist()
    d = raw_dataset()
    allact = torch.cat(d.actions)
    check("2 split = randperm(1784, 42)", rc == 0 and [e["index"] for e in s["train"]] == perm[:1605] and [e["index"] for e in s["valid"]] == perm[1605:]
          and all(e["name"] == d.video_names[e["index"]] for e in s["train"][:50]), out[-300:])
    q = d.actions[0]
    yaw_ok = torch.allclose(q[:, 2] ** 2 + q[:, 3] ** 2, torch.ones(len(q)), atol=1e-5)
    check("2 action mean / std (std + 1e-6)", np.allclose(s["action_mean"], allact.mean(0).numpy(), rtol=0, atol=1e-7)
          and np.allclose(s["action_std"], (allact.std(0) + 1e-6).numpy(), rtol=0, atol=1e-7) and yaw_ok and s["n_obs"] == [64] and s["n_act"] == [63], s.get("action_std"))


def t3():
    import h5py
    rc, out = po("actions", "--max_episodes", "3")
    s = load(STORE / "split.json")
    d = raw_dataset()
    with h5py.File(STORE / "sand_actions.h5", "r") as f:
        a, off = f["action"][:], f["ep_offset"][:]
    side = load(STORE / "sand_actions.json")
    ok = rc == 0 and a.shape == (3 * 64, 4) and list(off) == [0, 64, 128]
    for e in range(3):
        i = s["train"][e]["index"]
        ok = ok and np.array_equal(a[e * 64: e * 64 + 63], d.actions[i].numpy()) and np.isnan(a[e * 64 + 63]).all()
    check("3 actions", ok and [x["name"] for x in side["episodes"]] == [x["name"] for x in s["train"][:3]], out[-300:])
    # the cache below uses 2 episodes: make the action file of the same 2 for vlist
    os.replace(STORE / "sand_actions.h5", TD / "actions3.h5")
    os.replace(STORE / "sand_actions.json", TD / "actions3.json")
    rc, out = po("actions", "--max_episodes", "2")
    check("3 actions (2 episodes)", rc == 0, out[-200:])


ENC = r'''
import json, sys, torch, numpy as np
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from omegaconf import OmegaConf
from plan import load_model
from datasets.acwm_phys_dset import ACWMPhysDataset, resize_transform
base = Path(sys.argv[2])
cfg = OmegaConf.load(base / "hydra.yaml")
model = load_model(base / "checkpoints" / "model_18.pth", cfg, cfg.num_action_repeat, "cpu")
model.eval()
d = ACWMPhysDataset(sys.argv[3], "ind_train", transform=resize_transform(224), normalize_action=False, action_format="pose_next")
vis = d.get_frames(int(sys.argv[4]), range(64))[0]["visual"]
with torch.no_grad():
    z = model.encode_obs({"visual": vis[None], "proprio": torch.zeros(1, 64, 1)})["visual"][0].half().numpy()
np.save(sys.argv[5], z)
print("enc", z.shape)
'''


def t4():
    rc, out = po("cache", "--max_episodes", "2", "--device", "cpu", "--workers", "0")
    idx = load(STORE / "cache" / "index.json")
    tok = np.load(STORE / "cache" / "train_tokens.npy", mmap_mode="r")
    acts = np.load(STORE / "cache" / "train_actions.npy")
    s = load(STORE / "split.json")
    eps = idx["sets"]["train"]["episodes"]
    check("4 cache index", rc == 0 and tok.shape == (128, 196, 384) and tok.dtype == np.float16 and acts.shape == (126, 4)
          and [(e["offset"], e["n_obs"], e["a_offset"], e["n_act"]) for e in eps] == [(0, 64, 0, 63), (64, 64, 63, 63)], out[-400:])
    (TD / "enc.py").write_text(ENC)
    i0 = s["train"][1]["index"]
    sp = subprocess.run(["bash", "-c", "source repro/env.sh >/dev/null 2>&1; env -0"], cwd=REPO, capture_output=True)
    senv = dict(kv.split("=", 1) for kv in sp.stdout.decode().split("\0") if "=" in kv)
    senv.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4")
    rc, out = run([TD / "enc.py", REPO, BASE, DATA, i0, TD / "enc.npy"], env=senv)
    if rc == 0:
        z = np.load(TD / "enc.npy")
        check("4 tokens = the baseline model's encode_obs (plan.load_model, the October path), bit equal", np.array_equal(z, tok[64:128]), float(np.abs(z.astype(np.float32) - tok[64:128].astype(np.float32)).max()))
    else:
        check("4 baseline encoder ran", False, out[-400:])
    d = raw_dataset()
    want = (d.actions[i0].numpy() - np.array(s["action_mean"], np.float32)) / np.array(s["action_std"], np.float32)
    check("4 train_actions = the normalized actions", np.allclose(acts[63:126], want, rtol=0, atol=1e-6))


def t5():
    rc, out = run(["-I", LC / "lc6p_stats.py", "stats", "--out", STORE / "token_stats.npz"], env=dict(ENV, LC6P_CACHE=str(STORE / "cache")))
    check("5 lc6p_stats", rc == 0 and (STORE / "token_stats.npz").exists(), out[-300:])
    rc, out = po("vlist", "--max_episodes", "2", "--out", TD / "vlist.json")
    check("5 vlist passes", rc == 0 and load(TD / "vlist.json")["passed"] is True, out[-300:])
    rc, out = po("pairing", "--out", TD / "pairing.json")
    p = load(TD / "pairing.json")
    check("5 pairing passes", rc == 0 and p["passed"] is True and p["episodes"] == 2 and set(p["episodes_without_shift_by_dim"]) == {"x", "z", "cos_yaw", "sin_yaw"}
          and [len(v) for v in p["episodes_without_shift_by_dim"].values()] == p["episodes_without_shift_per_dim"], out[-300:])
    bad = TD / "bad"
    shutil.copytree(STORE, bad, ignore=shutil.ignore_patterns("train_tokens.npy"))
    os.symlink(STORE / "cache" / "train_tokens.npy", bad / "cache" / "train_tokens.npy")
    idx = load(bad / "cache" / "index.json")
    idx["sets"]["train"]["episodes"][1]["name"] = load(STORE / "split.json")["valid"][0]["name"]
    (bad / "cache" / "index.json").write_text(json.dumps(idx))
    rc, out = po("vlist", "--max_episodes", "2", "--out", TD / "vlist_bad.json", env=dict(ENV, PO_SAND_STORE=str(bad)))
    v = load(TD / "vlist_bad.json")
    check("5 vlist fails with a validation episode", rc == 3 and v["from_validation"] == 1 and v["cache_equal"] is False, out[-200:])
    bad2 = TD / "bad2"
    shutil.copytree(STORE, bad2, ignore=shutil.ignore_patterns("train_tokens.npy"))
    a = np.load(STORE / "cache" / "train_actions.npy")
    np.save(bad2 / "cache" / "train_actions.npy", np.concatenate([a[1:], a[-1:]]))
    rc, out = po("pairing", "--out", TD / "pairing_bad.json", env=dict(ENV, PO_SAND_STORE=str(bad2)))
    check("5 pairing fails with actions shifted by a row", rc == 3 and load(TD / "pairing_bad.json")["passed"] is False, out[-200:])


def t6():
    rc, out = po("vtoken-ref", "--out", TD / "ref.npz", "--no_sha")
    z = np.load(TD / "ref.npz")
    t = np.load(REF_TOK, mmap_mode="r")
    ok = rc == 0 and z["tokens"].shape == (64, 196, 384)
    for j in (0, 5, 31, 32, 63):
        row = int(z["video"][j]) + (0 if z["group"][j] == "ind_test" else 100)
        ok = ok and np.array_equal(z["tokens"][j], t[row, int(z["frame"][j]) // 5])
    check("6 vtoken-ref rows", ok and list(z["frame"][:4]) == [0, 20, 40, 60] and list(z["group"][[0, 32]]) == ["ind_test", "ood_test"], out[-300:])
    rc, out = po("vtoken", "--host", TD / "ref.npz", "--ref", TD / "ref.npz", "--out", TD / "vt.json")
    check("6 vtoken equal passes", rc == 0 and load(TD / "vt.json")["rel_max"] == 0.0)
    b = dict(z)
    x = z["tokens"].astype(np.float32)
    rng = np.random.default_rng(0)
    b["tokens"] = (x + 0.02 * np.linalg.norm(x.reshape(64, -1), axis=1)[:, None, None] / np.sqrt(196 * 384) * rng.standard_normal(x.shape)).astype(np.float16)
    np.savez(TD / "noise.npz", **b)
    rc, out = po("vtoken", "--host", TD / "noise.npz", "--ref", TD / "ref.npz", "--out", TD / "vt2.json")
    check("6 vtoken 2 % noise fails", rc == 3 and load(TD / "vt2.json")["passed"] is False)


def t7():
    import torch
    r = TD / "run"
    rc, out = run(["-I", PO / "po_sand_train.py", "train", "--kind", "PT", "--arm", "C", "--seed", "0", "--batch", "2", "--clip", "13", "--steps", "2", "--ckpt_steps", "2",
                   "--device", "cpu", "--workers", "0", "--log_every", "1", "--val_every", "1000", "--val_batches", "1", "--save_every", "1000", "--out", r])
    if not (r / "config.json").exists():
        check("7 po_sand_train ran", False, out[-600:])
        return
    c, ref = load(r / "config.json"), load(REF_C)
    w = torch.load(r / "weights_step2.pt", map_location="cpu", weights_only=True)
    s = load(STORE / "split.json")
    check("7 po_sand_train 2 steps", rc == 0 and (r / "TRAIN_DONE").exists() and c["parameters"] == ref["parameters"] - 100 and c["clips"] == 8
          and tuple(w["action_encoder.patch_embed.weight"].shape) == (10, 20, 1) and c["action"]["std"] == s["action_std"] and (r / "sand_inputs.json").exists(),
          (c.get("parameters"), out[-300:]))
    rc, out = po("vrecipe", "--run", r, "--ref-config", REF_C, "--out", TD / "vr_real.json")
    v = load(TD / "vr_real.json")
    check("7 V-recipe against the real C config: only the test's arguments", set(v["not_allowed"]) == {"batch", "steps", "ckpt_steps"} and v["parameters_ok"]
          and v["inputs_ok"], v)
    for name, change, want in (("allowed", {"batch": ref["batch"], "steps": ref["steps"], "ckpt_steps": ref["ckpt_steps"]}, True),
                               ("parameters - 90", {"batch": ref["batch"], "steps": ref["steps"], "ckpt_steps": ref["ckpt_steps"], "parameters": ref["parameters"] - 90}, False),
                               ("batch 4", {"batch": 4, "steps": ref["steps"], "ckpt_steps": ref["ckpt_steps"]}, False)):
        m = TD / f"made_{name.replace(' ', '_')}"
        m.mkdir()
        (m / "config.json").write_text(json.dumps(dict(c, **change)))
        shutil.copy(r / "sand_inputs.json", m / "sand_inputs.json")
        rc, out = po("vrecipe", "--run", m, "--ref-config", REF_C, "--out", m / "v.json")
        check(f"7 V-recipe made-up {name}", load(m / "v.json")["passed"] is want and (rc == 0) is want, load(m / "v.json"))


FAKE = r'''#!__PY__
import json, os, sys, time
from pathlib import Path
REAL = "__PY__"
a = sys.argv[1:]
if len(a) >= 3 and a[0] == "-I" and Path(a[1]).name == "po_sand_train.py":
    rest = a[2:]
    arg = lambda k: rest[rest.index(k) + 1]
    runs = Path(os.environ["PO_RUNS"])
    log = open(runs / "calls.log", "a")
    if rest[0] == "bench":
        Path(arg("--out")).write_text(json.dumps({"peak_gib": 4.5})); log.write("bench\n"); sys.exit(0)
    out = Path(arg("--out")); out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(Path(a[1]).parent))
    import po_sand_train as T
    inp = T.inputs_record()
    (out / "sand_inputs.json").write_text(json.dumps(inp))
    c = json.load(open(os.environ["PO_IN"] + "/m4_PTC_s0_config.json"))
    c.update(seed=int(arg("--seed")), started_utc="x", parameters=c["parameters"] - 100 + int(os.environ.get("FAKE_PARAM_ADD", "0")),
             cache_index_sha256=inp["cache_index_sha256"], stats_sha256=inp["stats_sha256"])
    (out / "config.json").write_text(json.dumps(c)); log.write("train " + arg("--seed") + "\n"); log.flush()
    time.sleep(float(os.environ.get("FAKE_TRAIN_SEC", "8")))
    (out / "TRAIN_DONE").write_text("x"); sys.exit(0)
os.execv(REAL, [REAL] + a)
'''


def chain_space(name, store=None, perturb=False):
    w = TD / name
    inn = w / "runs" / "sand" / "in"
    inn.mkdir(parents=True)
    st = w / "store"
    if store is not None:
        shutil.copytree(store, st, symlinks=True)
    shutil.copy(REF_C, inn / "m4_PTC_s0_config.json")
    fake = w / "fakepy"
    fake.write_text(FAKE.replace("__PY__", str(PY)))
    fake.chmod(0o755)
    env = dict(ENV, PO_SAND_STORE=str(st), PO_RUNS=str(w / "runs"), PO_TRAIN_RUNS=str(w / "train_runs"), PO_IN=str(inn), PO_PY=str(fake), PO_WORKERS="0",
               PO_PREP_ARGS="--max_episodes 2", PO_CACHE_ARGS="--device cpu", PO_PICK_ARGS="--device cpu")
    return w, env, inn


def chain(env, *seeds, **extra):
    p = subprocess.run(["bash", str(PO / "run_po_sand.sh")] + [str(s) for s in seeds], capture_output=True, text=True, env=dict(env, **extra), cwd=str(REPO))
    return p.returncode, p.stdout + p.stderr


def calls(w):
    f = w / "runs" / "calls.log"
    return f.read_text().split("\n")[:-1] if f.exists() else []


def t8():
    w, env, inn = chain_space("c_pass")
    # the reference sample: this machine's CPU pick of the same frames (so V-token compares like with like here)
    rc, out = run(["-I", PO / "po_sand.py", "vtoken-pick", "--out", inn / "sand_vtoken_ref.npz", "--device", "cpu"], env=env)
    if rc != 0:
        check("8 reference pick", False, out[-400:])
        return
    rc, out = chain(env, 0)
    o = w / "runs" / "sand"
    ok = all((o / f).exists() and load(o / f)["passed"] for f in ("vtoken.json", "vlist.json", "pairing.json", "vrecipe_s0.json"))
    check("8 chain seed 0", rc == 0 and (o / "SAND_TRAIN_DONE").exists() and ok and calls(w) == ["bench", "train 0"] and (w / "store" / "token_stats.npz").exists(),
          (rc, calls(w), out[-700:]))
    prepared = w / "store"
    w2, env2, inn2 = chain_space("c_inputs", prepared)
    rc, out = chain(env2, 0)
    check("8 missing input stops", rc == 3 and (w2 / "runs" / "sand" / "STOP_inputs").exists() and calls(w2) == [], out[-300:])
    w3, env3, inn3 = chain_space("c_vtoken", prepared)
    z = dict(np.load(inn / "sand_vtoken_ref.npz"))
    z["tokens"] = (z["tokens"].astype(np.float32) * 1.05).astype(np.float16)
    np.savez(inn3 / "sand_vtoken_ref.npz", **z)
    rc, out = chain(env3, 0)
    check("8 V-token fails, nothing trained", rc == 3 and (w3 / "runs" / "sand" / "STOP_vtoken").exists() and calls(w3) == [], (rc, calls(w3), out[-300:]))
    w4, env4, inn4 = chain_space("c_vrecipe", prepared)
    shutil.copy(inn / "sand_vtoken_ref.npz", inn4 / "sand_vtoken_ref.npz")
    rc, out = chain(env4, 0, FAKE_PARAM_ADD="10", FAKE_TRAIN_SEC="20")
    o4 = w4 / "runs" / "sand"
    check("8 V-recipe fails: training stopped", rc == 3 and (o4 / "STOP_vrecipe_s0").exists() and not (w4 / "train_runs" / "PTC_sand_s0" / "TRAIN_DONE").exists(),
          (rc, calls(w4), out[-400:]))
    rc, out = chain(env4, 0)
    check("8 started again: stops without training", rc == 3 and calls(w4).count("train 0") == 1, (rc, calls(w4), out[-300:]))


try:
    for t in (t1, t2, t3, t4, t5, t6, t7, t8):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
