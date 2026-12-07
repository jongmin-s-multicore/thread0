"""Test of the cloth mid4 stage 1 code (m4_prep.py, m4_train.py, run_m4_stage1.sh; Coder 2026-12-06). dino_wm env, CPU, cwd thread0-clothsize with repro/env.sh
sourced. Everything is written under a temporary folder (TMPDIR, run_test_clean.py). No result value is printed: only flags, counts and differences.
  1. V-list on the real split files: 950 per split, 3,800, number mod 40 in 0..18, seeds 0/3 and 1/2 files equal
  2. actions (max 2 per split and kind): layout (65 rows per episode, last NaN, ep_offset), raw dims 0 1 2 4 5 6 of metadata equal to the rows, list order
  3. cache (max 1 per split and kind, CPU): copied rows equal the LC6-patch cache rows; encoded rows equal lc6p_common.encode of the episode's frames; actions equal
     the dataset's normalized actions; index fields lc6p_train.Clips reads; never overwritten
  4. vcache on that cache (CPU): encoded sample bit equal; copied episodes equal the LC6-patch rows
  5. lc6p_stats.py stats (unchanged) on the cache, then m4_train.py train 2 steps (CPU): lc6p_train's action pairing passes, mid4_inputs.json, the stats and cache of
     the run are the mid4 ones; --out required; bench refuses without the inputs
  6. run_m4_stage1.sh: bash -n, and every python step names a file of SHA256SUMS_m4_stage1
  (cwd thread0-clothsize, source repro/env.sh) CUDA_VISIBLE_DEVICES= python3 $DINO_WORK/results/lab/shared/coder/run_test_clean.py -- python -I $DINO_WORK/results/cloth_mid4/tests/test_m4_stage1.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
M4 = HERE.parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or M4.parents[1])
FAILS, N = [], [0]


def check(name, cond, detail=""):
    N[0] += 1
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)
    if not cond:
        FAILS.append(name)


def run(args, env):
    r = subprocess.run([sys.executable, "-I"] + [str(x) for x in args], capture_output=True, text=True, env=env, timeout=3600)
    return r.returncode, r.stdout[-3000:], r.stderr[-3000:]


def main():
    td = Path(tempfile.mkdtemp())
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", M4_DATA=str(td), OMP_NUM_THREADS="8")
    sys.path.insert(0, str(M4))
    import m4_prep as MP
    import torch

    lst, vl = MP.training_list()
    check("1. V-list on the split files", vl["passed"] and len(lst) == 3800 and vl["seeds12_file_equal"], json.dumps({k: vl[k] for k in vl if k != "per_split"}))

    rc, o, e = run([M4 / "m4_prep.py", "actions", "--max_per_split", "2"], env)
    h5p = td / "mid4_actions_test2.h5"
    ok = rc == 0 and h5p.exists()
    if ok:
        import h5py
        sys.path.insert(0, str(Path(MP.P.FC.REPO_CLOTH)))
        from datasets.acwm_phys_dset import ACWMPhysDataset
        side = json.load(open(str(h5p).replace(".h5", ".json")))
        with h5py.File(h5p, "r") as f:
            act, off, ln = f["action"][:], f["ep_offset"][:], f["ep_len"][:]
        eps = [(x["split"], x["name"]) for x in side["episodes"]]
        sub = MP.subset(lst, 2, MP.old_index()[1])
        ok &= eps == sub and len(eps) == 16 and act.shape == (16 * 65, 6) and (off == np.arange(16) * 65).all() and (ln == 65).all()
        d = {}
        for k, (sp, nm) in enumerate(eps):
            d.setdefault(sp, ACWMPhysDataset(MP.CLOTH, sp, transform=None, action_format="raw"))
            raw = d[sp].actions[d[sp].video_names.index(nm)].numpy()[:, MP.DIMS]
            ok &= np.array_equal(act[k * 65: k * 65 + 64], raw) and bool(np.isnan(act[k * 65 + 64]).all())
    check("2. actions: layout, raw dims, NaN last row, list order", bool(ok), e[-300:] if rc else "")

    sock = tempfile.mkdtemp(dir=os.path.expanduser("~"), prefix=".m4t")      # short TMPDIR for the workers' AF_UNIX socket (the test TMPDIR is too long)
    rc, o, e = run([M4 / "m4_prep.py", "cache", "--max_per_split", "1", "--device", "cpu", "--workers", "2"], dict(env, TMPDIR=sock))
    shutil.rmtree(sock, ignore_errors=True)
    cdir = td / "cache_test1"
    ok = rc == 0 and (cdir / "CACHE_DONE").exists()
    if ok:
        TC = MP.P.dino_env()
        from predictor_long import Frames
        idx = json.load(open(cdir / "index.json"))
        tok = np.load(cdir / "train_tokens.npy", mmap_mode="r")
        acts = np.load(cdir / "train_actions.npy")
        oidx, old = MP.old_index()
        otok = np.load(MP.OLD_CACHE / "train_tokens.npy", mmap_mode="r")
        S, cfg = TC.load_cfg()
        base = TC.make_dataset(cfg, "ind_train")
        enc, resize = MP.P.encoder_and_resize(cfg, torch.device("cpu"))
        epl = idx["sets"]["train"]["episodes"]
        ok &= [e_["source"] for e_ in epl].count("encoded") == 4 and len(epl) == 8
        ok &= all(k in epl[0] for k in ("split", "size", "name", "offset", "n_obs", "a_offset", "n_act")) and "action_mean" in idx and "action_std" in idx
        for e_ in epl:
            ds = TC.make_dataset(cfg, e_["split"], (base.action_mean, base.action_std))
            i = ds.video_names.index(e_["name"])
            rows = np.asarray(tok[e_["offset"]: e_["offset"] + e_["n_obs"]])
            ok &= np.array_equal(acts[e_["a_offset"]: e_["a_offset"] + e_["n_act"]], ds.actions[i].numpy().astype(np.float32))
            if e_["source"] == "lc6_patch_cache":
                o_ = old[(e_["split"], e_["name"])]
                ok &= np.array_equal(rows, np.asarray(otok[o_["offset"]: o_["offset"] + o_["n_obs"]]))
            else:
                _, vis = next(iter(torch.utils.data.DataLoader(Frames([(ds, i)]), batch_size=None, num_workers=0)))
                ok &= np.array_equal(rows, MP.P.encode(enc, resize, vis, torch.device("cpu")).numpy())
        rc2, _, e2 = run([M4 / "m4_prep.py", "cache", "--max_per_split", "1", "--device", "cpu"], env)
        ok &= rc2 != 0 and "never overwritten" in e2
    check("3. cache: copied rows = LC6-patch rows, encoded rows = encode path, actions, index fields, never overwritten", bool(ok), e[-300:] if rc else "")

    rc, o, e = run([M4 / "m4_prep.py", "vcache", "--cache", cdir, "--device", "cpu", "--out", td / "vcache.json"], env)
    ok = rc == 0
    if ok:
        r = json.load(open(td / "vcache.json"))
        ok &= r["bit_equal_encoded"] and r["copied_bit_equal"] and r["copied_episodes"] == 4 and len(r["sample"]) == 8   # one encoded episode per split here: first = middle
    check("4. vcache: encoded sample bit equal on the same device, copied episodes equal the LC6-patch rows", bool(ok), e[-300:] if rc else "")

    env2 = dict(env, LC6P_CACHE=str(cdir))
    rc, o, e = run([ROOT / "results/lc6_patch/lc6p_stats.py", "stats", "--out", td / "token_stats.npz"], env2)
    env3 = dict(env, M4_CACHE=str(cdir), M4_STATS=str(td / "token_stats.npz"), M4_ACTIONS=str(h5p))
    out = td / "run"
    rc3, o3, e3 = run([M4 / "m4_train.py", "train", "--kind", "PT", "--arm", "C", "--seed", "0", "--batch", "2", "--clip", "13", "--steps", "2", "--ckpt_steps", "2",
                       "--device", "cpu", "--workers", "0", "--log_every", "1", "--val_every", "0", "--val_batches", "1", "--save_every", "0", "--out", out], env3)
    ok = rc == 0 and rc3 == 0 and (out / "TRAIN_DONE").exists()
    if ok:
        cfg_ = json.load(open(out / "config.json"))
        inp = json.load(open(out / "mid4_inputs.json"))
        ok &= cfg_["action_pairing"]["passed"] and cfg_["stats_sha256"] == MP.P.sha256(td / "token_stats.npz")
        ok &= cfg_["cache_index_sha256"] == MP.P.sha256(cdir / "index.json") and cfg_["action"]["file_sha256"] == MP.P.sha256(h5p)
        ok &= inp["stats_sha256"] == cfg_["stats_sha256"] and inp["actions_h5_sha256"] == MP.P.sha256(h5p) and inp["V-list"]["passed"]
        ok &= cfg_["clips"] == 8 * 5 and cfg_["batch"] == 2 and cfg_["clip"] == 13 and (out / "weights_step2.pt").exists()
    rc4, _, e4 = run([M4 / "m4_train.py", "train", "--kind", "PT", "--arm", "C", "--seed", "0", "--batch", "2", "--clip", "13"], env3)
    rc5, _, e5 = run([M4 / "m4_train.py", "bench", "--batch", "2", "--clip", "13", "--out", td / "b.json"], dict(env, M4_DATA=str(td / "none")))
    ok &= rc4 != 0 and "--out is required" in e4 and rc5 != 0 and "missing input" in e5
    check("5. stats (unchanged code) + m4_train 2 steps: pairing, mid4 inputs in config and record, --out required, missing inputs refused", bool(ok),
          (e3[-400:] if rc3 else "") + (e[-200:] if rc else ""))

    sh = M4 / "run_m4_stage1.sh"
    r = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True)
    sums = (M4 / "SHA256SUMS_m4_stage1").read_text() if (M4 / "SHA256SUMS_m4_stage1").exists() else ""
    txt = sh.read_text()
    ok = r.returncode == 0 and all(f in sums for f in ("m4_prep.py", "m4_train.py")) and all(f in txt for f in ("m4_prep.py\" actions", "m4_prep.py\" cache",
                                                                                                             "lc6p_stats.py\" stats", "m4_prep.py\" vcache", "m4_train.py\" bench", "m4_train.py\" train"))
    check("6. run_m4_stage1.sh: bash -n, steps, sums file names the code", bool(ok), r.stderr[-200:])
    print(f"{N[0] - len(FAILS)}/{N[0]} ok" + (f"; FAILED: {FAILS}" if FAILS else ""), flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
