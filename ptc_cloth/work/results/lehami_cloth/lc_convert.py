"""LC (notes/lehami.md "## LC"; measure.md 8): the all9 training list of the cloth size test (3,781 episodes) as one stable-worldmodel HDF5 file for LeWM and
LeHami (raw frame interval, frameskip 1 at training). CPU (Coder 2026-11-28).

Episodes: runs/lab/size_law/train/out/train_cloth_sim_h1f5_all9lr_split.json: base_train.train of ind_train, then splits.<size>_train.train in the order of
  extra_split (V-list: the counts per split equal summary.per_split, 3,781 in all). Source /data/dinowm/data/cloth_sim/<split>.
Frames: the frames the size test's evaluations read (cloth_size_eval2.py / cloth_size_shift_eval.py): eval_acwm_phys.Episode with the dataset transform of
  the all9-lr run (hydra.yaml env.dataset.transform: default_transform, 224), all 65 raw frames, cloth_size_eval.to_u8 -> uint8 (65, 224, 224, 3).
Layout (as le-wm-phyworld/acwm/convert_acwm.py, the released tworoom.h5):
  pixels  (N, 224, 224, 3) uint8, gzip 1, one frame per chunk (random access as convert_phyworld.py)
  action  (N, 6) float32: row t = frame t and the action that takes frame t to t+1, dims 0, 1, 2, 4, 5, 6 of metadata.pt actions (the six DINO-WM uses,
          thread0-clothsize/conf/env/cloth_sim.yaml), raw values; the last row of an episode (frame 64) is NaN
  ep_idx, step_idx (N,), ep_len, ep_offset (episodes,)
<out>.json: per episode the split and video name, the action mean / std of the non-NaN rows (population std; the LeWM loader's own z-score is computed by
  le-wm utils.get_column_normalizer at training time), V-list, sha256 of the split file and of every metadata.pt, and this script's sha256.
usage (cwd thread0-clothsize, env sourced): CUDA_VISIBLE_DEVICES= python /home/hanbin5/Research/machine/results/lehami_cloth/lc_convert.py
        [--out /home/hanbin5/Research/machine/data_ssd/lehami_cloth/all9_train.h5] [--workers 12] [--max_per_split 0 (a test: N per split)]
"""
import argparse
import hashlib
import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np

ROOT = "/home/hanbin5/Research/machine"
REPO = os.path.join(ROOT, "thread0-clothsize")
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "repro", "eval"))
SPLIT_FILE = os.path.join(ROOT, "runs/lab/size_law/train/out/train_cloth_sim_h1f5_all9lr_split.json")
HYDRA = os.path.join(ROOT, "train_runs/outputs/train_cloth_sim_h1f5_all9lr_s1/hydra.yaml")
DATA = "/data/dinowm/data/cloth_sim"
OUT = os.path.join(ROOT, "data_ssd/lehami_cloth/all9_train.h5")
DIMS = [0, 1, 2, 4, 5, 6]
T, IMG = 65, 224
_S = {}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def training_list():
    s = json.load(open(SPLIT_FILE))
    lst = [(s["base_train"]["split"], n) for n in s["base_train"]["train"]]
    for sp in s["extra_split"].split(","):
        lst += [(sp, n) for n in s["splits"][sp]["train"]]
    per = {}
    for sp, _ in lst:
        per[sp] = per.get(sp, 0) + 1
    return lst, {"passed": bool(per == s["summary"]["per_split"] and len(lst) == s["summary"]["train_episodes"] == 3781 and len(set(lst)) == len(lst)), "per_split": per,
                 "total": len(lst)}


def _init():
    import torch
    torch.set_num_threads(1)
    import hydra
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(HYDRA)
    _S["tf"] = hydra.utils.instantiate(cfg.env.dataset.transform)
    _S["ds"] = {}


def _dataset(split):
    from datasets.acwm_phys_dset import ACWMPhysDataset
    if split not in _S["ds"]:
        _S["ds"][split] = ACWMPhysDataset(DATA, split, transform=_S["tf"], action_format="raw")   # raw actions, all 8 dims, not normalized
    return _S["ds"][split]


def read_episode(arg):
    """-> uint8 frames (65, 224, 224, 3) and actions (64, 6) float32"""
    from eval_acwm_phys import Episode, OBS_HW
    from cloth_size_eval import to_u8
    split, name = arg
    d = _dataset(split)
    e = d.video_names.index(name)
    ep = Episode(d, e, _S["tf"], OBS_HW["cloth_sim"])
    assert ep.n_obs == T and ep.vis.shape[0] == T, (split, name, ep.n_obs)
    act = d.actions[e][:, DIMS].float().numpy()
    assert act.shape == (T - 1, len(DIMS)), (split, name, act.shape)
    return to_u8(ep.vis), act


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--max_per_split", type=int, default=0)
    a = ap.parse_args(argv)
    import h5py
    out = a.out if not a.max_per_split else a.out.replace(".h5", f"_test{a.max_per_split}.h5")
    if os.path.exists(out):
        raise SystemExit(f"{out} exists: the outputs are never overwritten")
    t0 = time.time()
    lst, vl = training_list()
    if a.max_per_split:
        seen, sub = {}, []
        for sp, n in lst:
            if seen.get(sp, 0) < a.max_per_split:
                sub.append((sp, n))
                seen[sp] = seen.get(sp, 0) + 1
        lst = sub
    E, N = len(lst), len(lst) * T
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + ".tmp"
    act = np.full((N, len(DIMS)), np.nan, np.float32)
    with h5py.File(tmp, "w") as h:
        pix = h.create_dataset("pixels", (N, IMG, IMG, 3), np.uint8, chunks=(1, IMG, IMG, 3), compression="gzip", compression_opts=1)
        with get_context("spawn").Pool(a.workers, initializer=_init) as pool:
            for e, (fr, ac) in enumerate(pool.imap(read_episode, lst, chunksize=2)):
                pix[e * T: (e + 1) * T] = fr
                act[e * T: e * T + T - 1] = ac
                if e % 200 == 0:
                    print(f"{e}/{E} {time.time() - t0:.0f}s", flush=True)
        cols = (("action", act), ("ep_idx", np.repeat(np.arange(E, dtype=np.int32), T)), ("step_idx", np.tile(np.arange(T, dtype=np.int64), E)),
                ("ep_len", np.full(E, T, np.int32)), ("ep_offset", np.arange(E, dtype=np.int64) * T))
        for k, v in cols:
            h.create_dataset(k, data=v, chunks=(min(1000 if v.ndim > 1 or k in ("ep_idx", "step_idx") else 1024, len(v)),) + v.shape[1:])
    os.replace(tmp, out)
    ok = act[~np.isnan(act).any(1)]
    side = {"episodes": [{"split": sp, "name": n} for sp, n in lst], "action_dims": DIMS, "action_mean": ok.mean(0).tolist(), "action_std": ok.std(0).tolist(),
            "V-list": vl, "max_per_split": a.max_per_split, "split_file": SPLIT_FILE, "split_file_sha256": sha256(SPLIT_FILE), "hydra": HYDRA,
            "metadata_sha256": {sp: sha256(os.path.join(DATA, sp, "metadata.pt")) for sp in sorted({s for s, _ in lst})}, "script_sha256": sha256(os.path.abspath(__file__)),
            "frames": "eval_acwm_phys.Episode (all 65 raw frames) + cloth_size_eval.to_u8", "seconds": round(time.time() - t0, 1)}
    with open(out.replace(".h5", ".json"), "w") as f:
        json.dump(side, f, indent=1)
    print(f"wrote {out}: {E} episodes, {N} frames, V-list {'passed' if vl['passed'] else 'FAILED'}, {time.time() - t0:.0f}s, {os.path.getsize(out) / 2**30:.2f} GiB", flush=True)
    return 0 if vl["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
