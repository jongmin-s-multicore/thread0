"""Test of the Pour Water training part of PT-C on other datasets (po_pour.py, po_pour_train.py, po_pour_bench.py, run_po_pour.sh; design
results/lab/design/20261208_ptc_other_datasets/design.md 16, 17; Coder 2 2026-12-08). CPU, small (2 or 3 training episodes, four torch threads). The real ACWM-Phys
pour_water data, the baseline's hydra.yaml and checkpoint (train_pw_h1f5) and cloth mid4 C seed 0's config of this machine; outputs in a temporary store.
No result value is read or printed.
  1 sha256: lc6_patch SHA256SUMS_stage0, _stage1_v3 unchanged; the Push Sand sums unchanged; SHA256SUMS_po_pour holds the new files; bash -n
  2 split: 882 / 98 episodes = an independent randperm(980, seed 42) over ind_train without episodes 60-79; no excluded episode; the action mean and std = an
    independent computation from metadata.pt (dims 1 and 3, std + 1e-6)
  3 actions (3 episodes): rows 0-298 = the raw actions (dims 1, 3), row 299 NaN, the json's episodes in the list order
  4 cache (2 episodes, CPU): tokens = the baseline model's encode_obs (plan.load_model on model_latest.pth, default_transform 224; bit equal, float16);
    train_actions = the normalized actions 0-298; index fields; an interrupted cache (index.partial.json after one episode) goes on with --resume_cache to the
    same tokens, and without it stops
  5 stats by lc6p_stats.py (unchanged); vlist passes; vlist fails with an episode from validation; pairing passes; pairing fails with actions shifted by a row
  6 vtoken-pick: 64 frames = ind_test / ood_test episodes 0-7 x frames 0, 100, 200, 295, rows equal to the cache path's tokens of those frames; vtoken of a sample
    against itself passes, against 2 % noise fails, against another frame order fails
  7 po_pour_train: no PO_POUR_STARTS or 241 stops; 2 steps on the CPU with starts 240: clips = 2 x 240, config starts 240, parameters = cloth C's - 200, action
    embedding weight (10, 10, 1), action record = the baseline's normalization, pour_inputs.json; a resume with other starts stops; V-recipe against the real C
    config differs only in the test's arguments (batch, steps, ckpt_steps); made-up configs: allowed differences pass, parameters - 190, batch 4 or starts not
    equal to pour_inputs.json fail; po_pour_bench (1 step on the CPU) writes kind PT, arm C
  8 chain (fake python for po_pour_train and po_pour_bench only): seed 0 -> POUR_TRAIN_DONE, V-token, V-list, pairing, V-recipe passed, starts 240 by default;
    a missing input stops; V-token fails with a perturbed reference (nothing trained); a failing bench stops (nothing trained); V-recipe fails -> the training
    is stopped, and started again it stops without training
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -p MemoryMax=8G python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python \
         results/ptc_other/tests/test_po_pour.py
"""
import hashlib
import json
import os
import re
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
BASE = ROOT / "train_runs" / "outputs" / "train_pw_h1f5"
DATA = "$DATA/data/acwm_phys/particle/pour_water"
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="po_pour_", dir=base))
STORE = TD / "store"
FAILS, N = [], [0]
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", PO_ROOT=str(ROOT), PO_POUR_STORE=str(STORE), DINO_WORK=str(ROOT))
ENV.pop("PO_POUR_STARTS", None)


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-700:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def run(args, env=None, cwd=REPO):
    p = subprocess.run([str(PY)] + [str(x) for x in args], cwd=cwd, capture_output=True, text=True, env=env or ENV)
    return p.returncode, p.stdout + p.stderr


def po(*args, env=None):
    return run(["-I", PO / "po_pour.py"] + list(args), env=env)


def load(p):
    return json.load(open(p))


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_stage0", "SHA256SUMS_stage1_v3"], cwd=LC, capture_output=True, text=True)
    check("1 lc6_patch sha256", p.returncode == 0, p.stdout[-300:] + p.stderr)
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_po_sand", "SHA256SUMS_po_sand_v2", "SHA256SUMS_po_sand_eval", "SHA256SUMS_po_pour"], cwd=PO, capture_output=True,
                       text=True)
    check("1 Push Sand sums unchanged, SHA256SUMS_po_pour", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(PO / "SHA256SUMS_po_pour") if l.strip()}
    check("1 SHA256SUMS_po_pour files", names == {"po_pour.py", "po_pour_train.py", "po_pour_bench.py", "run_po_pour.sh", "tests/test_po_pour.py",
                                                  "README_po_pour.md"}, names)
    check("1 bash -n run_po_pour.sh", subprocess.run(["bash", "-n", str(PO / "run_po_pour.sh")]).returncode == 0)


def ep_no(name):
    return int(re.search(r"(\d+)", Path(name).name).group(1))


def meta():
    import torch
    m = torch.load(Path(DATA) / "ind_train" / "metadata.pt", map_location="cpu", weights_only=True)
    return [e for e in m if not 60 <= ep_no(e["video_path"]) <= 79]


def t2():
    import torch
    rc, out = po("split")
    s = load(STORE / "split.json")
    m = meta()
    perm = torch.randperm(980, generator=torch.Generator().manual_seed(42)).tolist()
    allact = torch.cat([e["actions"][:, [1, 3]].float() for e in m])
    check("2 split = randperm(980, 42), 882 / 98", rc == 0 and len(m) == 980 and int(0.9 * 980) == 882 and [e["index"] for e in s["train"]] == perm[:882]
          and [e["index"] for e in s["valid"]] == perm[882:] and all(e["name"] == m[e["index"]]["video_path"] for e in s["train"] + s["valid"]), out[-300:])
    check("2 no excluded episode", not any(60 <= ep_no(e["name"]) <= 79 for e in s["train"] + s["valid"]))
    check("2 action mean / std (dims 1, 3, std + 1e-6)", np.allclose(s["action_mean"], allact.mean(0).numpy(), rtol=0, atol=1e-7)
          and np.allclose(s["action_std"], (allact.std(0) + 1e-6).numpy(), rtol=0, atol=1e-7) and s["n_act"] == [300] and s["action_dim"] == 2)


def t3():
    import h5py
    rc, out = po("actions", "--max_episodes", "3")
    s = load(STORE / "split.json")
    m = meta()
    with h5py.File(STORE / "pour_actions.h5", "r") as f:
        a, off = f["action"][:], f["ep_offset"][:]
    side = load(STORE / "pour_actions.json")
    ok = rc == 0 and a.shape == (3 * 300, 2) and list(off) == [0, 300, 600]
    for e in range(3):
        i = s["train"][e]["index"]
        ok = ok and np.array_equal(a[e * 300: e * 300 + 299], m[i]["actions"][:299, [1, 3]].float().numpy()) and np.isnan(a[e * 300 + 299]).all()
    check("3 actions", ok and [x["name"] for x in side["episodes"]] == [x["name"] for x in s["train"][:3]], out[-300:])
    os.replace(STORE / "pour_actions.h5", TD / "actions3.h5")
    os.replace(STORE / "pour_actions.json", TD / "actions3.json")
    rc, out = po("actions", "--max_episodes", "2")
    check("3 actions (2 episodes)", rc == 0, out[-200:])


ENC = r'''
import sys, torch, numpy as np
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from omegaconf import OmegaConf
from plan import load_model
from datasets.acwm_pour_water_dset import ACWMPourWaterDataset
from datasets.img_transforms import default_transform
base = Path(sys.argv[2])
cfg = OmegaConf.load(base / "hydra.yaml")
model = load_model(base / "checkpoints" / "model_latest.pth", cfg, cfg.num_action_repeat, "cpu")
model.eval()
d = ACWMPourWaterDataset(sys.argv[3], "ind_train", exclude=range(60, 80), transform=default_transform(224))
vis = d.get_frames(int(sys.argv[4]), range(300))[0]["visual"]
with torch.no_grad():
    z = torch.cat([model.encode_obs({"visual": vis[None, s:s + 256], "proprio": torch.zeros(1, len(vis[s:s + 256]), 1)})["visual"][0]
                   for s in range(0, 300, 256)]).half().numpy()   # lc6p_common.encode's 256 frames per call
np.save(sys.argv[5], z)
print("enc", z.shape)
'''


def source_env():
    sp = subprocess.run(["bash", "-c", "source repro/env.sh >/dev/null 2>&1; env -0"], cwd=REPO, capture_output=True)
    senv = dict(kv.split("=", 1) for kv in sp.stdout.decode().split("\0") if "=" in kv)
    senv.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4")
    return senv


def t4():
    rc, out = po("cache", "--max_episodes", "2", "--device", "cpu", "--workers", "0")
    idx = load(STORE / "cache" / "index.json")
    tok = np.load(STORE / "cache" / "train_tokens.npy", mmap_mode="r")
    acts = np.load(STORE / "cache" / "train_actions.npy")
    s = load(STORE / "split.json")
    eps = idx["sets"]["train"]["episodes"]
    check("4 cache index", rc == 0 and tok.shape == (600, 196, 384) and tok.dtype == np.float16 and acts.shape == (598, 2)
          and [(e["offset"], e["n_obs"], e["a_offset"], e["n_act"]) for e in eps] == [(0, 300, 0, 299), (300, 300, 299, 299)]
          and not (STORE / "cache" / "index.partial.json").exists(), out[-400:])
    (TD / "enc.py").write_text(ENC)
    i0 = s["train"][1]["index"]
    rc, out = run([TD / "enc.py", REPO, BASE, DATA, i0, TD / "enc.npy"], env=source_env())
    if rc == 0:
        z = np.load(TD / "enc.npy")
        check("4 tokens = the baseline model's encode_obs (plan.load_model), bit equal", np.array_equal(z, tok[300:600]))
    else:
        check("4 baseline encoder ran", False, out[-400:])
    m = meta()
    want = (m[i0]["actions"][:299, [1, 3]].float().numpy() - np.array(s["action_mean"], np.float32)) / np.array(s["action_std"], np.float32)
    check("4 train_actions = the normalized actions", np.allclose(acts[299:598], want, rtol=0, atol=1e-6))
    # resume: a store whose cache stopped after episode 0 (the partial file says so; episode 1's rows are zero)
    rs = TD / "resume"
    (rs / "cache").mkdir(parents=True)
    for f in ("split.json",):
        shutil.copy(STORE / f, rs / f)
    t = np.lib.format.open_memmap(rs / "cache" / "train_tokens.npy.tmp.npy", mode="w+", dtype=np.float16, shape=(600, 196, 384))
    t[:300] = tok[:300]
    t.flush()
    del t
    code = hashlib.sha256((PO / "po_pour.py").read_bytes()).hexdigest()
    (rs / "cache" / "index.partial.json").write_text(json.dumps({"split_sha256": hashlib.sha256((rs / "split.json").read_bytes()).hexdigest(), "episodes": 2,
                                                                 "code_sha256": code, "done": [s["train"][0]["index"]], "utc": "x"}))
    renv = dict(ENV, PO_POUR_STORE=str(rs))
    rc, out = po("cache", "--max_episodes", "2", "--device", "cpu", "--workers", "0", env=renv)
    check("4 interrupted cache without --resume_cache stops", rc != 0 and "resume_cache" in out and not (rs / "cache" / "CACHE_DONE").exists(), out[-300:])
    rc, out = po("cache", "--max_episodes", "2", "--device", "cpu", "--workers", "0", "--resume_cache", env=renv)
    ok = rc == 0 and (rs / "cache" / "CACHE_DONE").exists()
    check("4 --resume_cache gives the same tokens and index episodes", ok and np.array_equal(np.load(rs / "cache" / "train_tokens.npy", mmap_mode="r")[:], tok[:])
          and load(rs / "cache" / "index.json")["sets"] == idx["sets"] and "cache 1/2" not in out, out[-300:])


def t5():
    rc, out = run(["-I", LC / "lc6p_stats.py", "stats", "--out", STORE / "token_stats.npz"], env=dict(ENV, LC6P_CACHE=str(STORE / "cache")))
    check("5 lc6p_stats", rc == 0 and (STORE / "token_stats.npz").exists(), out[-300:])
    rc, out = po("vlist", "--max_episodes", "2", "--out", TD / "vlist.json")
    check("5 vlist passes", rc == 0 and load(TD / "vlist.json")["passed"] is True, out[-300:])
    rc, out = po("pairing", "--out", TD / "pairing.json")
    p = load(TD / "pairing.json")
    check("5 pairing passes", rc == 0 and p["passed"] is True and p["episodes"] == 2 and set(p["episodes_without_shift_by_dim"]) == {"dim1", "dim3"}
          and [len(v) for v in p["episodes_without_shift_by_dim"].values()] == p["episodes_without_shift_per_dim"], out[-300:])
    bad = TD / "bad"
    shutil.copytree(STORE, bad, ignore=shutil.ignore_patterns("train_tokens.npy"))
    os.symlink(STORE / "cache" / "train_tokens.npy", bad / "cache" / "train_tokens.npy")
    idx = load(bad / "cache" / "index.json")
    idx["sets"]["train"]["episodes"][1]["name"] = load(STORE / "split.json")["valid"][0]["name"]
    (bad / "cache" / "index.json").write_text(json.dumps(idx))
    rc, out = po("vlist", "--max_episodes", "2", "--out", TD / "vlist_bad.json", env=dict(ENV, PO_POUR_STORE=str(bad)))
    v = load(TD / "vlist_bad.json")
    check("5 vlist fails with a validation episode", rc == 3 and v["from_validation"] == 1 and v["cache_equal"] is False, out[-200:])
    bad2 = TD / "bad2"
    shutil.copytree(STORE, bad2, ignore=shutil.ignore_patterns("train_tokens.npy"))
    a = np.load(STORE / "cache" / "train_actions.npy")
    np.save(bad2 / "cache" / "train_actions.npy", np.concatenate([a[1:], a[-1:]]))
    rc, out = po("pairing", "--out", TD / "pairing_bad.json", env=dict(ENV, PO_POUR_STORE=str(bad2)))
    check("5 pairing fails with actions shifted by a row", rc == 3 and load(TD / "pairing_bad.json")["passed"] is False, out[-200:])


PICK1 = r'''
import sys, json, numpy as np, torch
sys.path.insert(0, sys.argv[1])
import po_pour as Q
P, enc, resize = Q.encoder(torch.device("cpu"))
fr = Q.Frames([int(sys.argv[3])], split=sys.argv[2], frames=[int(x) for x in sys.argv[4].split(",")])
i, vis = fr[0]
np.save(sys.argv[5], P.encode(enc, resize, vis, torch.device("cpu")).numpy())
'''


def t6():
    rc, out = po("vtoken-pick", "--out", TD / "ref.npz", "--device", "cpu")
    if rc != 0:
        check("6 vtoken-pick ran", False, out[-400:])
        return
    z = np.load(TD / "ref.npz")
    rows = [(str(g), int(v), int(f)) for g, v, f in zip(z["group"], z["video"], z["frame"])]
    want = [(g, e, f) for g in ("ind_test", "ood_test") for e in range(8) for f in (0, 100, 200, 295)]
    check("6 vtoken-pick rows", z["tokens"].shape == (64, 196, 384) and rows == want)
    (TD / "pick1.py").write_text(PICK1)
    rc, out = run([TD / "pick1.py", PO, "ood_test", 3, "0,100,200,295", TD / "one.npy"])
    check("6 vtoken-pick = the cache path on those frames (ood_test episode 3)", rc == 0 and np.array_equal(np.load(TD / "one.npy"), z["tokens"][44:48]), out[-300:])
    rc, out = po("vtoken", "--host", TD / "ref.npz", "--ref", TD / "ref.npz", "--out", TD / "vt.json")
    check("6 vtoken equal passes", rc == 0 and load(TD / "vt.json")["passed"] is True and load(TD / "vt.json")["bit_equal_frames"] == 64)
    b = dict(z)
    x = z["tokens"].astype(np.float32)
    rng = np.random.default_rng(0)
    b["tokens"] = (x + 0.02 * np.linalg.norm(x.reshape(64, -1), axis=1)[:, None, None] / np.sqrt(196 * 384) * rng.standard_normal(x.shape)).astype(np.float16)
    np.savez(TD / "noise.npz", **b)
    rc, out = po("vtoken", "--host", TD / "noise.npz", "--ref", TD / "ref.npz", "--out", TD / "vt2.json")
    check("6 vtoken 2 % noise fails", rc == 3 and load(TD / "vt2.json")["passed"] is False)
    c = dict(z)
    c["frame"] = z["frame"][::-1].copy()
    np.savez(TD / "order.npz", **c)
    rc, out = po("vtoken", "--host", TD / "order.npz", "--ref", TD / "ref.npz", "--out", TD / "vt3.json")
    check("6 vtoken other frames fails", rc == 3 and load(TD / "vt3.json")["same_frames"] is False)


TRAIN_ARGS = ["--kind", "PT", "--arm", "C", "--seed", "0", "--batch", "2", "--clip", "13", "--steps", "2", "--ckpt_steps", "2", "--device", "cpu", "--workers", "0",
              "--log_every", "1", "--val_every", "1000", "--val_batches", "1", "--save_every", "1000"]


def t7():
    import torch
    r = TD / "run"
    rc, out = run(["-I", PO / "po_pour_train.py", "train"] + TRAIN_ARGS + ["--out", TD / "run_nostarts"])
    check("7 no PO_POUR_STARTS stops", rc != 0 and "PO_POUR_STARTS" in out and not (TD / "run_nostarts" / "config.json").exists(), out[-200:])
    rc, out = run(["-I", PO / "po_pour_train.py", "train"] + TRAIN_ARGS + ["--out", TD / "run_241"], env=dict(ENV, PO_POUR_STARTS="241"))
    check("7 PO_POUR_STARTS 241 stops", rc != 0 and not (TD / "run_241" / "config.json").exists(), out[-200:])
    senv = dict(ENV, PO_POUR_STARTS="240")
    rc, out = run(["-I", PO / "po_pour_train.py", "train"] + TRAIN_ARGS + ["--out", r], env=senv)
    if not (r / "config.json").exists():
        check("7 po_pour_train ran", False, out[-600:])
        return
    c, ref = load(r / "config.json"), load(REF_C)
    w = torch.load(r / "weights_step2.pt", map_location="cpu", weights_only=True)
    s = load(STORE / "split.json")
    inp = load(r / "pour_inputs.json")
    check("7 po_pour_train 2 steps", rc == 0 and (r / "TRAIN_DONE").exists() and c["parameters"] == ref["parameters"] - 200 and c["clips"] == 2 * 240
          and c["starts"] == 240 and tuple(w["action_encoder.patch_embed.weight"].shape) == (10, 10, 1) and c["action"]["std"] == s["action_std"]
          and inp["starts"] == 240 and inp["act_in"] == 10, (c.get("parameters"), c.get("clips"), out[-300:]))
    rc, out = run(["-I", PO / "po_pour_train.py", "train"] + TRAIN_ARGS + ["--out", r, "--resume"], env=dict(ENV, PO_POUR_STARTS="100"))
    check("7 resume with other starts stops", rc != 0 and "starts" in out, out[-200:])
    rc, out = po("vrecipe", "--run", r, "--ref-config", REF_C, "--out", TD / "vr_real.json")
    v = load(TD / "vr_real.json")
    check("7 V-recipe against the real C config: only the test's arguments", set(v["not_allowed"]) == {"batch", "steps", "ckpt_steps"} and v["parameters_ok"]
          and v["inputs_ok"] and "starts" in v["keys_differing"], v)
    same = {"batch": ref["batch"], "steps": ref["steps"], "ckpt_steps": ref["ckpt_steps"]}
    for name, change, inp_change, want in (("allowed", same, {}, True), ("parameters - 190", dict(same, parameters=ref["parameters"] - 190), {}, False),
                                           ("batch 4", dict(same, batch=4), {}, False), ("starts not in pour_inputs", same, {"starts": 239}, False)):
        m = TD / f"made_{name.replace(' ', '_')}"
        m.mkdir()
        (m / "config.json").write_text(json.dumps(dict(c, **change)))
        (m / "pour_inputs.json").write_text(json.dumps(dict(inp, **inp_change)))
        rc, out = po("vrecipe", "--run", m, "--ref-config", REF_C, "--out", m / "v.json")
        check(f"7 V-recipe made-up {name}", load(m / "v.json")["passed"] is want and (rc == 0) is want, load(m / "v.json"))
    rc, out = run(["-I", PO / "po_pour_bench.py", "--out", TD / "bench.json", "--batch", "2", "--steps", "1", "--workers", "0", "--device", "cpu"], env=senv)
    b = load(TD / "bench.json") if (TD / "bench.json").exists() else {}
    check("7 po_pour_bench: kind PT, arm C", rc == 0 and b.get("kind") == "PT" and b.get("arm") == "C" and b["inputs"]["starts"] == 240, out[-400:])


FAKE = r'''#!__PY__
import json, os, sys, time
from pathlib import Path
REAL = "__PY__"
a = sys.argv[1:]
if len(a) >= 2 and a[0] == "-I" and Path(a[1]).name in ("po_pour_bench.py", "po_pour_train.py"):
    rest = a[2:]
    arg = lambda k: rest[rest.index(k) + 1]
    log = open(Path(os.environ["PO_RUNS"]) / "calls.log", "a")
    if Path(a[1]).name == "po_pour_bench.py":
        if os.environ.get("FAKE_BENCH_FAIL"):
            log.write("bench fail\n"); sys.exit(1)
        Path(arg("--out")).write_text(json.dumps({"kind": "PT", "arm": "C"})); log.write("bench C " + os.environ["PO_POUR_STARTS"] + "\n"); sys.exit(0)
    out = Path(arg("--out")); out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(Path(a[1]).parent))
    import po_pour_train as T
    inp = T.inputs_record()
    (out / "pour_inputs.json").write_text(json.dumps(inp))
    c = json.load(open(os.environ["PO_IN"] + "/m4_PTC_s0_config.json"))
    c.update(seed=int(arg("--seed")), started_utc="x", parameters=c["parameters"] - 200 + int(os.environ.get("FAKE_PARAM_ADD", "0")), starts=inp["starts"],
             cache_index_sha256=inp["cache_index_sha256"], stats_sha256=inp["stats_sha256"])
    (out / "config.json").write_text(json.dumps(c)); log.write("train " + arg("--seed") + "\n"); log.flush()
    time.sleep(float(os.environ.get("FAKE_TRAIN_SEC", "8")))
    (out / "TRAIN_DONE").write_text("x"); sys.exit(0)
os.execv(REAL, [REAL] + a)
'''


def chain_space(name, store=None):
    w = TD / name
    inn = w / "runs" / "pour" / "in"
    inn.mkdir(parents=True)
    st = w / "store"
    if store is not None:
        shutil.copytree(store, st, symlinks=True)
    shutil.copy(REF_C, inn / "m4_PTC_s0_config.json")
    fake = w / "fakepy"
    fake.write_text(FAKE.replace("__PY__", str(PY)))
    fake.chmod(0o755)
    env = dict(ENV, PO_POUR_STORE=str(st), PO_RUNS=str(w / "runs"), PO_TRAIN_RUNS=str(w / "train_runs"), PO_IN=str(inn), PO_PY=str(fake), PO_WORKERS="0",
               PO_PREP_ARGS="--max_episodes 2", PO_CACHE_ARGS="--device cpu", PO_PICK_ARGS="--device cpu")
    return w, env, inn


def chain(env, *seeds, **extra):
    p = subprocess.run(["bash", str(PO / "run_po_pour.sh")] + [str(s) for s in seeds], capture_output=True, text=True, env=dict(env, **extra), cwd=str(REPO))
    return p.returncode, p.stdout + p.stderr


def calls(w):
    f = w / "runs" / "calls.log"
    return f.read_text().split("\n")[:-1] if f.exists() else []


def t8():
    w, env, inn = chain_space("c_pass")
    shutil.copy(TD / "ref.npz", inn / "pour_vtoken_ref.npz")
    rc, out = chain(env, 0)
    o = w / "runs" / "pour"
    ok = all((o / f).exists() and load(o / f)["passed"] for f in ("vtoken.json", "vlist.json", "pairing.json", "vrecipe_s0.json"))
    check("8 chain seed 0 (starts 240 by default)", rc == 0 and (o / "POUR_TRAIN_DONE").exists() and ok and calls(w) == ["bench C 240", "train 0"]
          and (w / "store" / "token_stats.npz").exists(), (rc, calls(w), out[-700:]))
    prepared = w / "store"
    w2, env2, inn2 = chain_space("c_inputs", prepared)
    rc, out = chain(env2, 0)
    check("8 missing input stops", rc == 3 and (w2 / "runs" / "pour" / "STOP_inputs").exists() and calls(w2) == [], out[-300:])
    w3, env3, inn3 = chain_space("c_vtoken", prepared)
    z = dict(np.load(inn / "pour_vtoken_ref.npz"))
    z["tokens"] = (z["tokens"].astype(np.float32) * 1.05).astype(np.float16)
    np.savez(inn3 / "pour_vtoken_ref.npz", **z)
    rc, out = chain(env3, 0)
    check("8 V-token fails, nothing trained", rc == 3 and (w3 / "runs" / "pour" / "STOP_vtoken").exists() and calls(w3) == [], (rc, calls(w3), out[-300:]))
    w5, env5, inn5 = chain_space("c_bench", prepared)
    shutil.copy(inn / "pour_vtoken_ref.npz", inn5 / "pour_vtoken_ref.npz")
    rc, out = chain(env5, 0, FAKE_BENCH_FAIL="1")
    check("8 bench fails: STOP_bench, nothing trained", rc == 3 and (w5 / "runs" / "pour" / "STOP_bench").exists() and calls(w5) == ["bench fail"],
          (rc, calls(w5), out[-300:]))
    w4, env4, inn4 = chain_space("c_vrecipe", prepared)
    shutil.copy(inn / "pour_vtoken_ref.npz", inn4 / "pour_vtoken_ref.npz")
    rc, out = chain(env4, 0, FAKE_PARAM_ADD="10", FAKE_TRAIN_SEC="20")
    o4 = w4 / "runs" / "pour"
    check("8 V-recipe fails: training stopped", rc == 3 and (o4 / "STOP_vrecipe_s0").exists() and not (w4 / "train_runs" / "PTC_pour_s0" / "TRAIN_DONE").exists(),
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
