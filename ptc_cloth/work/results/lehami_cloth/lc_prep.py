"""LC prep (CPU, dino_wm env; Coder 2026-11-28): the frames and Real pixel counts the evaluation and the probes use (measure.md 2.2, 2.3, 8). No model.

1. data_ssd/lehami_cloth/eval_sets.h5: for every set of lc_common.SETS the first 100 episodes (as the size test's parts), group "<cond>/<size>":
   pixels (100 * 65, 224, 224, 3) uint8 (eval_acwm_phys.Episode with the all9-lr dataset transform + cloth_size_eval.to_u8, as lc_convert.py and the size
   test's evaluations), action (100 * 65, 6) float32 raw dims 0, 1, 2, 4, 5, 6 with the last row of an episode NaN, names (100,).
2. runs/lehami_cloth/prep/counts.npz (Real cloth pixels of cloth_size_eval2.objects, the size test's measure, on the uint8 frames; shifts by lc_common.shift_u8):
   px/<set>              (100, 13)      raw frames 0, 5, ..., 60
   pxs/<set>             (100, 13, 4)   the four 16-pixel shifts SHIFTS4 (the out-of-range sets of OOR_FIT, for the probes)
   pxv/ln1/a010          (100, 13, 2)   V-pos: moved up 8 and 16 pixels
   fit_px                (9, 100, 13, 5) the in-range fitting frames: the first 100 episodes of every size of the all9 list (all9_train.h5), unshifted + SHIFTS4
   fit_episode           (9, 100) their episode index in all9_train.h5; fit_names, names/<set>
   meta (json): sets, sha256 of all9_train.h5 / its json / every metadata.pt, this script's sha256.
usage (cwd thread0-clothsize, env sourced): CUDA_VISIBLE_DEVICES= python /home/hanbin5/Research/machine/results/lehami_cloth/lc_prep.py [--workers 12]
       [--max_eps N (test: N episodes per set and size)] [--out_h5 ...] [--out_counts ...] [--train_h5 data_ssd/lehami_cloth/all9_train.h5]
"""
import argparse
import hashlib
import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lc_common as L  # noqa: E402

ROOT = "/home/hanbin5/Research/machine"
REPO = os.path.join(ROOT, "thread0-clothsize")
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "repro", "eval"))
HYDRA = os.path.join(ROOT, "train_runs/outputs/train_cloth_sim_h1f5_all9lr_s1/hydra.yaml")
_S = {}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def _init():
    import torch
    torch.set_num_threads(1)
    import hydra
    from omegaconf import OmegaConf
    _S["tf"] = hydra.utils.instantiate(OmegaConf.load(HYDRA).env.dataset.transform)
    _S["ds"] = {}


def _dataset(root, split):
    from datasets.acwm_phys_dset import ACWMPhysDataset
    if (root, split) not in _S["ds"]:
        _S["ds"][(root, split)] = ACWMPhysDataset(root, split, transform=_S["tf"], action_format="raw")
    return _S["ds"][(root, split)]


def px_of(frames_u8):
    from cloth_size_eval2 import objects
    return objects(frames_u8)[0]["px"]


def read_set_episode(arg):
    """(root, split, e, shifts, vpos) -> frames (65, ...), actions (64, 6), name, px (13,), px of the shifts (13, k), px of V-pos (13, 2)"""
    from eval_acwm_phys import Episode, OBS_HW
    from cloth_size_eval import to_u8
    root, split, e, do_shift, do_vpos = arg
    d = _dataset(root, split)
    ep = Episode(d, e, _S["tf"], OBS_HW["cloth_sim"])
    assert ep.n_obs == L.T_RAW, (split, e, ep.n_obs)
    fr = to_u8(ep.vis)
    act = d.actions[e][:, L.ACTION_DIMS].float().numpy()
    f5 = fr[L.RAW5]
    px = px_of(f5)
    ps = np.stack([px_of(L.shift_u8(f5, dx, dy)) for dx, dy in L.SHIFTS4], 1) if do_shift else None
    pv = np.stack([px_of(L.shift_u8(f5, dx, dy)) for dx, dy in L.VPOS], 1) if do_vpos else None
    return fr, act, d.video_names[e], px, ps, pv


def fit_counts(arg):
    """(train_h5, episode index) -> px (13, 5) of the raw-5k frames, unshifted and SHIFTS4"""
    import h5py
    h5, e = arg
    with h5py.File(h5, "r") as f:
        f5 = f["pixels"][e * L.T_RAW: (e + 1) * L.T_RAW][L.RAW5]
    return np.stack([px_of(f5)] + [px_of(L.shift_u8(f5, dx, dy)) for dx, dy in L.SHIFTS4], 1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--max_eps", type=int, default=0)
    ap.add_argument("--train_h5", default=os.path.join(ROOT, "data_ssd/lehami_cloth/all9_train.h5"))
    ap.add_argument("--out_h5", default=os.path.join(ROOT, "data_ssd/lehami_cloth/eval_sets.h5"))
    ap.add_argument("--out_counts", default=os.path.join(ROOT, "runs/lehami_cloth/prep/counts.npz"))
    a = ap.parse_args(argv)
    import h5py
    for p in (a.out_h5, a.out_counts):
        if os.path.exists(p):
            raise SystemExit(f"{p} exists: the outputs are never overwritten")
    t0 = time.time()
    n_eps = a.max_eps or L.N_EPS
    n_fit = a.max_eps or L.FIT_PER_SIZE
    C = {}
    os.makedirs(os.path.dirname(a.out_h5), exist_ok=True)
    os.makedirs(os.path.dirname(a.out_counts), exist_ok=True)
    with get_context("spawn").Pool(a.workers, initializer=_init) as pool, h5py.File(a.out_h5 + ".tmp", "w") as h:
        for key, (root, split) in L.SETS.items():
            args = [(root, split, e, key in L.OOR_FIT, key == L.VPOS_SET) for e in range(n_eps)]
            g = h.create_group(key)
            pix = g.create_dataset("pixels", (n_eps * L.T_RAW, 224, 224, 3), np.uint8, chunks=(1, 224, 224, 3), compression="gzip", compression_opts=1)
            act = np.full((n_eps * L.T_RAW, len(L.ACTION_DIMS)), np.nan, np.float32)
            names, px, ps, pv = [], [], [], []
            for e, (fr, ac, nm, p, s, v) in enumerate(pool.imap(read_set_episode, args, chunksize=2)):
                pix[e * L.T_RAW: (e + 1) * L.T_RAW] = fr
                act[e * L.T_RAW: e * L.T_RAW + L.T_RAW - 1] = ac
                names.append(nm)
                px.append(p)
                ps.append(s)
                pv.append(v)
            g.create_dataset("action", data=act)
            g.create_dataset("names", data=np.array(names, dtype="S"))
            C[f"px/{key}"], C[f"names/{key}"] = np.stack(px), np.array(names)
            if key in L.OOR_FIT:
                C[f"pxs/{key}"] = np.stack(ps)
            if key == L.VPOS_SET:
                C[f"pxv/{key}"] = np.stack(pv)
            print(f"{key}: {n_eps} episodes, {time.time() - t0:.0f}s", flush=True)
        side = json.load(open(a.train_h5.replace(".h5", ".json")))
        eps = side["episodes"]
        fit_ep = []
        for s in L.NINE:
            split = "ind_train" if s == "ind" else f"{s}_train"
            idx = [i for i, x in enumerate(eps) if x["split"] == split][:n_fit]
            assert len(idx) == n_fit, (s, len(idx))
            fit_ep.append(idx)
        fit_ep = np.array(fit_ep)
        cnt = list(pool.imap(fit_counts, [(a.train_h5, int(e)) for e in fit_ep.ravel()], chunksize=4))
        C["fit_px"] = np.stack(cnt).reshape(len(L.NINE), n_fit, len(L.RAW5), 1 + len(L.SHIFTS4))
        C["fit_episode"] = fit_ep
        C["fit_names"] = np.array([[eps[i]["split"] + "/" + eps[i]["name"] for i in row] for row in fit_ep])
    os.replace(a.out_h5 + ".tmp", a.out_h5)
    meta = {"sets": {k: list(v) for k, v in L.SETS.items()}, "max_eps": a.max_eps, "train_h5": a.train_h5, "train_h5_sha256": sha256(a.train_h5),
            "train_json_sha256": sha256(a.train_h5.replace(".h5", ".json")), "metadata_sha256": {k: sha256(os.path.join(r, s, "metadata.pt")) for k, (r, s) in L.SETS.items()},
            "eval_h5": a.out_h5, "script_sha256": sha256(os.path.abspath(__file__)), "lc_common_sha256": sha256(L.__file__), "seconds": round(time.time() - t0, 1)}
    np.savez_compressed(a.out_counts + ".tmp.npz", meta=np.array(json.dumps(meta)), **C)
    os.replace(a.out_counts + ".tmp.npz", a.out_counts)
    print(f"wrote {a.out_h5} and {a.out_counts} in {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
