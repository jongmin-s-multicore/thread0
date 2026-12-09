"""water_sim: the training lists, action files, token caches and slim files of PT-C and DINO-WM, and the decoder cache (design
results/lab/design/20261209_multi_amount, 1.3, 1.4, 3; Lab 2026-12-09; Coder0). dino_wm env; the cache and dec steps need a GPU.
A copy of results/sand_sim/sand_prep.py (passed) in which only the dataset's names and paths differ (diff the two files).
Passed code is imported unchanged: lc6_patch/lc6p_common (dino_env, encoder_and_resize, encode), fixed_token/train_cloth (load_cfg: the cloth slim cfg with the
DINOv2 encoder and default_transform 224), datasets.acwm_phys_dset.ACWMPhysDataset, cloth_size_eval.to_u8.

Rows (design 1.4, S): single = a100_train episodes 0-899; multi = a075_train 0-299, a100_train 0-299, a150_train 0-299 (V-list: multi's 1.0 = single's first 300).
--reduced: single 600 and multi 200 x 3 (as for sand_sim; not used unless Lab says so).
STORE (WATER_STORE, default <root>/data_ssd/water_sim_train); RAW (WATER_RAW, default <root>/data_ssd/water_sim) the generated splits (results/water_sim).

  roots --row R    STORE/roots/water_R/ind_train/: the row's episodes as episode_00000.mp4 ... (symlinks into RAW) and metadata.pt (video_path, actions float32
                   (64, 3), length 65, amount, n_particles, source_split, source_name). Both recipes read this root's ind_train (action statistics from the row's
                   own training list, design 3).
  vlist            V-list: multi's a100 sources = single's first N a100 sources; no source outside the train splits; -> STORE/v_list.json
  actions --row R  STORE/R/water_actions.h5 + .json: the layout lc6p_train reads (action (N, 3) float32 raw (pivot dx, pivot dz, tilt d_theta in radians), row t =
                   the action from frame t to t + 1, the last row of an episode NaN; ep_idx, step_idx, ep_len, ep_offset; json episodes (split "ind_train", name));
                   lc6p_train z-scores these rows itself
  cache --row R    (GPU) STORE/R/cache: train_tokens.npy (episodes x 65, 196, 384) float16 (encoder path of the cloth cache: transform, Resize 196, DINOv2,
                   half), train_actions.npy (the dataset's normalized actions), index.json (lc6p_train.Clips' fields, action_mean / std), CACHE_DONE
  slim --row R     STORE/R/slim.pt for repro/colab/predictor_multi.py (DINO-WM, the cloth mid4 B recipe): cfg = the cloth slim's with env.name water_sim, data_path =
                   STORE/roots/water_R, action_dims [0, 1, 2]; action_mean / std of the root's ind_train (ACWMPhysDataset); train_names = every episode,
                   val_names = the first 20 (monitoring only); model_name train_water_sim_h1f5
  dec              (GPU) STORE/dec: dec_tokens.npy (E x 13, 196, 384) float16, dec_frames.npy (E x 13, 224, 224, 3) uint8 (to_u8 of the transformed frames),
                   model frames raw 0, 5, ..., 60, index.json, DEC_DONE; episodes: the seven <size>_dec splits, a050 first, number order
Outputs are never overwritten. usage (cwd thread0-clothsize, env sourced): python results/water_sim/water_prep.py <cmd> [--row single|multi] [--reduced]
  [--workers 8] [--device cuda] [--max_eps N (tests)]
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("WATER_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
RAW = Path(os.environ.get("WATER_RAW") or ROOT / "data_ssd" / "water_sim")
STORE = Path(os.environ.get("WATER_STORE") or ROOT / "data_ssd" / "water_sim_train")
LC6P = ROOT / "results" / "lc6_patch"
ROWS = {"single": (("a100_train", 900),), "multi": (("a075_train", 300), ("a100_train", 300), ("a150_train", 300))}
REDUCED = {"single": (("a100_train", 600),), "multi": (("a075_train", 200), ("a100_train", 200), ("a150_train", 200))}
AMOUNTS = ("a050", "a075", "a100", "a125", "a150", "a200", "a300")
DIMS = [0, 1, 2]
T_RAW, N_ACT, FS = 65, 64, 5
FRAMES_DEC = list(range(0, T_RAW, FS))


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write_json(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False))
    os.replace(tmp, p)


def fresh(p):
    p = Path(p)
    if p.exists():
        raise SystemExit(f"{p} exists: never overwritten")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def root_of(row):
    return STORE / "roots" / f"water_{row}"


def meta_of(split_dir):
    import torch
    return torch.load(Path(split_dir) / "metadata.pt", map_location="cpu", weights_only=True)


def row_list(row, reduced, max_eps=0):
    """[(source split, record)] in training order"""
    out = []
    for split, n in (REDUCED if reduced else ROWS)[row]:
        recs = meta_of(RAW / split)
        n = min(n, max_eps) if max_eps else n
        if len(recs) < n:
            raise SystemExit(f"{RAW / split}: {len(recs)} episodes, {n} needed")
        for r in recs[:n]:
            if int(r["length"]) != T_RAW or tuple(r["actions"].shape) != (N_ACT, 3):
                raise SystemExit(f"{split}/{r['video_path']}: not a 65-frame episode with (64, 3) actions")
            out.append((split, r))
    return out


def cmd_roots(a):
    import torch
    d = root_of(a.row) / "ind_train"
    fresh(d / "metadata.pt")
    d.mkdir(parents=True, exist_ok=True)
    recs = []
    for i, (split, r) in enumerate(row_list(a.row, a.reduced, a.max_eps)):
        src = (RAW / split / Path(r["video_path"]).name).resolve()
        if not src.exists():
            raise SystemExit(f"{src} is missing")
        name = f"episode_{i:05d}.mp4"
        if not (d / name).exists():
            os.symlink(src, d / name)
        recs.append({"video_path": name, "actions": r["actions"].float(), "length": T_RAW, "amount": float(r["amount"]), "n_particles": int(r["n_particles"]),
                     "source_split": split, "source_name": Path(r["video_path"]).name})
    torch.save(recs, d / "metadata.pt")
    write_json(root_of(a.row) / "root.json", {"row": a.row, "reduced": a.reduced, "episodes": len(recs), "metadata_sha256": sha256(d / "metadata.pt"),
                                              "raw": str(RAW), "code_sha256": sha256(__file__), "utc": utc()})
    print(f"{a.row}: {len(recs)} episodes -> {d}", flush=True)
    return 0


def cmd_vlist(a):
    out = fresh(STORE / "v_list.json")
    s, m = meta_of(root_of("single") / "ind_train"), meta_of(root_of("multi") / "ind_train")
    m100 = [r["source_name"] for r in m if r["source_split"] == "a100_train"]
    s100 = [r["source_name"] for r in s]
    ok = (all(r["source_split"] == "a100_train" for r in s) and m100 == s100[: len(m100)]
          and all(r["source_split"] in ("a075_train", "a100_train", "a150_train") for r in m) and len(set((r["source_split"], r["source_name"]) for r in m)) == len(m))
    counts = {k: sum(r["source_split"] == k for r in m) for k in ("a075_train", "a100_train", "a150_train")}
    write_json(out, {"passed": bool(ok), "single": len(s), "multi": len(m), "multi_per_split": counts, "multi_100_equals_single_first": bool(m100 == s100[: len(m100)]),
                     "utc": utc()})
    print(f"V-list passed: {ok} -> {out}", flush=True)
    return 0 if ok else 1


def cmd_actions(a):
    import h5py
    recs = meta_of(root_of(a.row) / "ind_train")
    out = fresh(STORE / a.row / "water_actions.h5")
    E, N = len(recs), len(recs) * T_RAW
    act = np.full((N, len(DIMS)), np.nan, np.float32)
    for e, r in enumerate(recs):
        act[e * T_RAW: e * T_RAW + N_ACT] = r["actions"][:, DIMS].numpy()
    tmp = str(out) + ".tmp"
    with h5py.File(tmp, "w") as h:
        for k, v in (("action", act), ("ep_idx", np.repeat(np.arange(E, dtype=np.int32), T_RAW)), ("step_idx", np.tile(np.arange(T_RAW, dtype=np.int64), E)),
                     ("ep_len", np.full(E, T_RAW, np.int32)), ("ep_offset", np.arange(E, dtype=np.int64) * T_RAW)):
            h.create_dataset(k, data=v)
    os.replace(tmp, out)
    ok = ~np.isnan(act).any(1)
    write_json(out.with_suffix(".json"), {"episodes": [{"split": "ind_train", "name": r["video_path"], "source_split": r["source_split"], "source_name": r["source_name"]}
                                                        for r in recs], "mean": act[ok].astype(np.float64).mean(0).tolist(), "std": act[ok].astype(np.float64).std(0).tolist(),
                                          "dims": ["dx", "dz", "dtheta"], "metadata_sha256": sha256(root_of(a.row) / "ind_train" / "metadata.pt"),
                                          "h5_sha256": sha256(out), "code_sha256": sha256(__file__), "utc": utc()})
    print(f"{a.row}: {E} episodes -> {out}", flush=True)
    return 0


def dino_setup():
    sys.path.insert(0, str(LC6P))
    import lc6p_common as P
    TC = P.dino_env()
    S, cfg = TC.load_cfg()
    return P, TC, S, cfg


def dataset(cfg, data_path, split, stats=None, transform=True):
    import hydra
    from datasets.acwm_phys_dset import ACWMPhysDataset
    tf = hydra.utils.instantiate(cfg.env.dataset.transform) if transform else None
    return ACWMPhysDataset(str(data_path), split, transform=tf, normalize_action=True, action_dims=DIMS, action_format="raw", action_stats=stats)


class Frames:
    """episode i of a dataset -> its frames (n, 3, 224, 224)"""

    def __init__(self, d, idx, frames):
        self.d, self.idx, self.frames = d, idx, frames

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        return k, self.d.get_frames(self.idx[k], self.frames)[0]["visual"]


def cmd_cache(a):
    import torch
    P, TC, S, cfg = dino_setup()
    cdir = STORE / a.row / "cache"
    fresh(cdir / "index.json")
    fresh(cdir / "train_tokens.npy")
    d = dataset(cfg, root_of(a.row), "ind_train")
    E = len(d.video_names)
    dev = torch.device(a.device)
    enc, resize = P.encoder_and_resize(cfg, dev)
    mm = np.lib.format.open_memmap(str(cdir / "train_tokens.npy.tmp.npy"), mode="w+", dtype=np.float16, shape=(E * T_RAW, P.N_PATCH, P.VIS))
    acts = np.concatenate([d.actions[i].numpy().astype(np.float32) for i in range(E)])
    loader = torch.utils.data.DataLoader(Frames(d, list(range(E)), range(T_RAW)), batch_size=None, shuffle=False, num_workers=a.workers)
    t0 = time.time()
    for n, (k, vis) in enumerate(loader):
        mm[k * T_RAW: (k + 1) * T_RAW] = P.encode(enc, resize, vis, dev).numpy()
        if n % 100 == 0:
            print(f"cache {a.row}: {n}/{E} episodes {time.time() - t0:.0f}s", flush=True)
    mm.flush()
    del mm
    os.replace(cdir / "train_tokens.npy.tmp.npy", cdir / "train_tokens.npy")
    np.save(cdir / "train_actions.npy", acts)
    eps = [{"split": "ind_train", "name": d.video_names[e], "index": e, "offset": e * T_RAW, "n_obs": T_RAW, "a_offset": e * N_ACT, "n_act": N_ACT} for e in range(E)]
    write_json(cdir / "index.json", {"made_utc": utc(), "device": P.FC.device_record(a.device), "sets": {"train": {"episodes": eps, "frames": E * T_RAW}},
                                     "action_mean": d.action_mean.tolist(), "action_std": d.action_std.tolist(), "row": a.row,
                                     "metadata_sha256": sha256(root_of(a.row) / "ind_train" / "metadata.pt"), "code_sha256": sha256(__file__)})
    (cdir / "CACHE_DONE").write_text(utc() + "\n")
    print(f"cache {a.row}: {E} episodes in {time.time() - t0:.0f}s -> {cdir}", flush=True)
    return 0


def cmd_slim(a):
    import torch
    from omegaconf import OmegaConf
    P, TC, S, cfg = dino_setup()
    out = fresh(STORE / a.row / "slim.pt")
    c = OmegaConf.to_container(cfg, resolve=False)
    c["env"]["name"] = "water_sim"
    ds = c["env"]["dataset"]
    ds["data_path"], ds["action_dims"] = str(root_of(a.row)), list(DIMS)
    d = dataset(OmegaConf.create(c), root_of(a.row), "ind_train", transform=False)
    rec = {"cfg": c, "action_mean": d.action_mean, "action_std": d.action_std, "train_names": list(d.video_names), "val_names": list(d.video_names[:20]),
           "model_name": "train_water_sim_h1f5"}
    torch.save(rec, out)
    write_json(out.with_suffix(".json"), {"episodes": len(d.video_names), "action_mean": d.action_mean.tolist(), "action_std": d.action_std.tolist(),
                                          "data_path": ds["data_path"], "batch_size": c["training"]["batch_size"], "frameskip": c["frameskip"], "num_hist": c["num_hist"],
                                          "slim_sha256": sha256(out), "code_sha256": sha256(__file__), "utc": utc()})
    print(f"slim {a.row}: {out}", flush=True)
    return 0


def cmd_dec(a):
    import torch
    P, TC, S, cfg = dino_setup()
    from cloth_size_eval import to_u8
    out = STORE / "dec"
    fresh(out / "index.json")
    fresh(out / "dec_tokens.npy")
    dev = torch.device(a.device)
    enc, resize = P.encoder_and_resize(cfg, dev)
    sets, eps = [], []
    for size in AMOUNTS:
        recs = meta_of(RAW / f"{size}_dec")
        if a.max_eps:
            recs = recs[: a.max_eps]
        d = dataset(cfg, RAW, f"{size}_dec", stats=(torch.zeros(3), torch.ones(3)))
        sets.append((size, d, recs))
        for r in recs:
            eps.append({"split": f"{size}_dec", "name": Path(r["video_path"]).name, "amount": float(r["amount"]), "offset": len(eps) * len(FRAMES_DEC),
                        "n_frames": len(FRAMES_DEC)})
    n = len(eps) * len(FRAMES_DEC)
    tok = np.lib.format.open_memmap(str(out / "dec_tokens.tmp.npy"), mode="w+", dtype=np.float16, shape=(n, P.N_PATCH, P.VIS))
    fr = np.lib.format.open_memmap(str(out / "dec_frames.tmp.npy"), mode="w+", dtype=np.uint8, shape=(n, 224, 224, 3))
    o, t0 = 0, time.time()
    for size, d, recs in sets:
        idx = [d.video_names.index(Path(r["video_path"]).name) for r in recs]
        loader = torch.utils.data.DataLoader(Frames(d, idx, FRAMES_DEC), batch_size=None, shuffle=False, num_workers=a.workers)
        for k, vis in loader:
            m = len(FRAMES_DEC)
            tok[o: o + m] = P.encode(enc, resize, vis, dev).numpy()
            fr[o: o + m] = to_u8(vis)
            o += m
        print(f"dec {size}: {len(idx)} episodes {time.time() - t0:.0f}s", flush=True)
    assert o == n
    tok.flush()
    fr.flush()
    del tok, fr
    os.replace(out / "dec_tokens.tmp.npy", out / "dec_tokens.npy")
    os.replace(out / "dec_frames.tmp.npy", out / "dec_frames.npy")
    write_json(out / "index.json", {"frames_raw": FRAMES_DEC, "episodes": eps, "made_utc": utc(), "device": P.FC.device_record(a.device),
                                    "metadata_sha256": {f"{s}_dec": sha256(RAW / f"{s}_dec" / "metadata.pt") for s in AMOUNTS}, "code_sha256": sha256(__file__)})
    (out / "DEC_DONE").write_text(utc() + "\n")
    print(f"dec: {len(eps)} episodes -> {out}", flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    ap.add_argument("cmd", choices=("roots", "vlist", "actions", "cache", "slim", "dec"))
    ap.add_argument("--row", choices=tuple(ROWS))
    ap.add_argument("--reduced", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max_eps", type=int, default=0)
    a = ap.parse_args(argv)
    if a.cmd in ("roots", "actions", "cache", "slim") and not a.row:
        raise SystemExit("--row is required")
    return {"roots": cmd_roots, "vlist": cmd_vlist, "actions": cmd_actions, "cache": cmd_cache, "slim": cmd_slim, "dec": cmd_dec}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
