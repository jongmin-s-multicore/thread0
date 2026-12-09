"""PT-C on other datasets, ACWM-Phys Pour Water: the inputs of the training (design results/lab/design/20261208_ptc_other_datasets/design.md 16, with 3, 6
and 12.2.3; Lab 2026-12-08 12:2xZ, the user's words (사용자 요청); Coder 2 2026-12-08). dino_wm env with the DINO-WM checkout (FT_REPO_CLOTH, default
<root>/thread0-clothsize; its datasets/acwm_pour_water_dset.py is the hanbin5/water branch's blob a8506229) and the LC6-patch code (results/lc6_patch, unchanged).
The Push Sand files (po_sand*.py, passed) are not changed; this file follows po_sand.py and differs where the data differs.

The data cells (design 16.2) are read from the baseline DINO-WM run train_pw_h1f5 (PO_POUR_BASE/hydra.yaml) and its dataset code:
ACWMPourWaterDataset on <data_path>/ind_train with exclude 60-79 (the broken episodes; 1,000 -> 980), action_dims (1, 3) (dimensions 0 and 2 are always 0), the
transform default_transform 224 (Resize 224, CenterCrop 224, Normalize 0.5), normalize_action true: (a - mean) / (std + 1e-6) with the mean and std (torch, Bessel)
of every action of the 980 episodes; the training list = split_traj_datasets(those 980, train_fraction 0.9, random_seed 42) of
load_acwm_pour_water_slice_train_val (882 episodes, 98 for validation). Episodes are 300 frames with 300 actions; action t takes frame t to t + 1, so action 299
has no next frame and is not used (the h5 row 299 is NaN, as the last row of every episode in cloth mid4's layout). 2 dimensions per raw frame, 10 per model
step at frameskip 5. The clip starts (how many raw starts per episode lc6p_train draws clips of 13 from) are not set here: po_pour_train.py takes them
(PO_POUR_STARTS; design 16 question Q1 to the Designer, 2026-12-08 12:23Z).

  split        (CPU) STORE/split.json: the baseline's cells checked in hydra.yaml, the training and validation lists (dataset index and video name, in the order
               random_split gives), the action mean and std (with the 1e-6), the sha256 of hydra.yaml and metadata.pt
  actions      (CPU) STORE/pour_actions.h5 (+ .json): cloth mid4's layout: action (N, 2) float32 raw actions (dims 1, 3), row t = frame t and the action from
               frame t to t + 1, the last row of an episode NaN; ep_idx, step_idx, ep_len, ep_offset; the json has the episodes (split, name) in the training-list
               order (lc6p_common.train_h5_index reads it) and the baseline's mean / std
  cache        (GPU) STORE/cache: train_tokens.npy (882 x 300 frames, 196, 384) float16 (about 40 GB), train_actions.npy (882 x 299, 2) float32 (normalized),
               index.json (lc6p_train.Clips' fields: split, name, offset, n_obs, a_offset, n_act), CACHE_DONE. Tokens: the baseline's dataset transform and
               lc6p_common.encoder_and_resize / encode (the baseline's encoder dinov2_vits14, Resize 196, .half(), 256 frames per batch) = VWorldModel.encode_obs's
               path. With --resume_cache an interrupted cache goes on from the episodes index.partial.json lists (the token file is kept).
  vtoken-pick  (GPU on the host; CPU or GPU on the lab machine for the reference) 12.2.3's V-token sample for Pour Water: ind_test episodes 0-7 and ood_test
               episodes 0-7, frames 0, 100, 200, 295 (model steps 0, 20, 40, 59: before, during and after the pour), by the cache's path -> npz. There are no
               stored October Pour Water tokens, so the reference is made on the lab machine with this same command.
  vtoken       per frame ||host - ref|| / ||ref|| (float32 of float16), largest <= 1e-2 (design 6 V-token); the largest absolute cell difference beside it
  vlist        V-list: the cache index's and the action file's episodes = split.json's training list (names and order), 882, no repeat, none from validation,
               none of the excluded episodes 60-79
  vrecipe      design 6 V-recipe against cloth mid4 C seed 0's config.json: only the data cells and their records differ (RECIPE_MAY_DIFFER; "starts" only when it
               equals pour_inputs.json's starts), parameters = C's - 200 (action width 10), the same code sha256, pour_inputs.json with act_in 10 and the config's
               cache and statistics sha256
  pairing      as po_sand.py: (a) every cache action turned back with the index's mean / std against the h5 raw row of the same episode and step, per dimension
               <= 1e-4 x std; (b) every episode's actions shifted by one frame differ from the cache's by >= 100 x that bound in at least one dimension; the
               episodes where a dimension shows no shift are listed per dimension (config.json's action_pairing asks it of every dimension and may read false
               for that reason only)
Outputs are never overwritten (a command whose output exists stops). Nothing but paths and counts is printed.
usage: python results/ptc_other/po_pour.py split | actions | cache [--device cuda] [--workers 6] [--resume_cache] | vtoken-pick --out F [--device cuda]
       | vtoken --host F --ref F --out F | vlist --out F | pairing --out F | vrecipe --run DIR --ref-config F --out F        [--max_episodes N: tests]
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
ROOT = Path(os.environ.get("PO_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
BASE = Path(os.environ.get("PO_POUR_BASE") or ROOT / "train_runs" / "outputs" / "train_pw_h1f5")
STORE = Path(os.environ.get("PO_POUR_STORE") or ROOT / "data_ssd" / "ptc_other" / "pour")
LC6P = HERE.parent / "lc6_patch"
T_RAW, FS, ADIM = 300, 5, 2
ACTION_DIMS = (1, 3)
EXCLUDE = tuple(range(60, 80))
VT_EPS, VT_FRAMES = range(8), (0, 100, 200, 295)    # 12.2.3 for Pour Water: before, during and after the pour
REL_MAX = 1e-2
DESIGN = "results/lab/design/20261208_ptc_other_datasets/design.md"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write_json(path, rec):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def fresh(p):
    if Path(p).exists():
        raise SystemExit(f"{p} exists: never overwritten")
    return Path(p)


def repo():
    r = os.environ.get("FT_REPO_CLOTH") or str(ROOT / "thread0-clothsize")
    if r not in sys.path:
        sys.path.insert(0, r)
    return r


def cfg():
    from omegaconf import OmegaConf
    return OmegaConf.load(BASE / "hydra.yaml")


def data_path(c=None):
    return os.environ.get("PO_POUR_DATA") or str((c or cfg()).env.dataset.data_path)


def check_cells(c):
    ds = c.env.dataset
    cells = {"target": str(ds._target_), "normalize_action": bool(c.normalize_action), "dataset_normalize_action": bool(ds.normalize_action),
             "n_rollout": ds.n_rollout, "exclude": [int(x) for x in ds.exclude], "split_ratio": float(ds.split_ratio), "frameskip": int(c.frameskip),
             "num_hist": int(c.num_hist), "img_size": int(c.img_size), "transform": str(ds.transform._target_), "transform_img_size": int(ds.transform.img_size),
             "encoder": str(c.encoder._target_), "encoder_name": str(c.encoder.name)}
    want = {"target": "datasets.acwm_pour_water_dset.load_acwm_pour_water_slice_train_val", "normalize_action": True, "dataset_normalize_action": True,
            "n_rollout": None, "exclude": list(EXCLUDE), "split_ratio": 0.9, "frameskip": FS, "num_hist": 1, "img_size": 224,
            "transform": "datasets.img_transforms.default_transform", "transform_img_size": 224, "encoder": "models.dino.DinoV2Encoder", "encoder_name": "dinov2_vits14"}
    bad = {k: cells[k] for k in want if cells[k] != want[k]}
    return cells, bad


def dataset(split="ind_train", transform=None, stats=None, normalize=True):
    """the baseline's dataset: ind_train with its exclude; a test split has no exclude (load_acwm_pour_water_split) and takes the training statistics"""
    repo()
    from datasets.acwm_pour_water_dset import ACWMPourWaterDataset
    ex = EXCLUDE if split == "ind_train" else ()
    return ACWMPourWaterDataset(data_path(), split, exclude=ex, transform=transform, normalize_action=normalize, action_dims=ACTION_DIMS, action_stats=stats)


def base_transform():
    import hydra
    return hydra.utils.instantiate(cfg().env.dataset.transform)


def load_split():
    return json.load(open(STORE / "split.json"))


def train_list(a=None):
    lst = load_split()["train"]
    n = getattr(a, "max_episodes", 0) if a is not None else 0
    return lst[:n] if n else lst


def episode_number(name):
    import re
    return int(re.search(r"(\d+)", Path(name).name).group(1))


def cmd_split(a):
    out = fresh(STORE / "split.json")
    import torch
    repo()
    from datasets.traj_dset import split_traj_datasets
    c = cfg()
    cells, bad = check_cells(c)
    if bad:
        raise SystemExit(f"the baseline's cells differ from what this code reads: {bad}")
    d = dataset()
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):  # random_split_traj prints the index lists
        tr, va = split_traj_datasets(d, train_fraction=float(c.env.dataset.split_ratio), random_seed=42)
    n_obs = sorted(set(int(x) for x in d.seq_lengths))
    rec = {"what": "Pour Water training list of the baseline DINO-WM (load_acwm_pour_water_slice_train_val: split_traj_datasets(ind_train without episodes 60-79, "
           "0.9, random_seed 42))", "baseline": str(BASE), "hydra_sha256": sha256(BASE / "hydra.yaml"), "data_path": data_path(c),
           "metadata_sha256": {sp: sha256(Path(data_path(c)) / sp / "metadata.pt") for sp in ("ind_train", "ind_test", "ood_test")}, "cells": cells,
           "ind_train_episodes": len(d), "n_act": n_obs, "action_dims": list(ACTION_DIMS), "action_dim": int(d.action_dim),
           "action_mean": d.action_mean.tolist(), "action_std": d.action_std.tolist(),
           "action_rule": "(a - mean) / (std + 1e-6), mean and std (torch, Bessel) of every action of ind_train without episodes 60-79; action_std above includes "
           "the 1e-6", "train": [{"index": int(i), "split": "ind_train", "name": d.video_names[int(i)]} for i in tr.indices],
           "valid": [{"index": int(i), "split": "ind_train", "name": d.video_names[int(i)]} for i in va.indices],
           "torch": torch.__version__, "code_sha256": sha256(__file__), "made_utc": now()}
    assert n_obs == [T_RAW], n_obs
    assert not {episode_number(e["name"]) for e in rec["train"] + rec["valid"]} & set(EXCLUDE)
    write_json(out, rec)
    print(f"wrote {out}: train {len(rec['train'])}, valid {len(rec['valid'])}", flush=True)
    return 0


def cmd_actions(a):
    import h5py
    out = fresh(STORE / "pour_actions.h5")
    s = load_split()
    lst = train_list(a)
    d = dataset()
    raw = dataset(normalize=False)
    E = len(lst)
    act = np.full((E * T_RAW, ADIM), np.nan, np.float32)
    for e, ep in enumerate(lst):
        i = ep["index"]
        assert raw.video_names[i] == ep["name"] and int(raw.seq_lengths[i]) == T_RAW
        x = raw.actions[i].float().numpy()
        assert x.shape == (T_RAW, ADIM), (ep, x.shape)
        act[e * T_RAW: e * T_RAW + T_RAW - 1] = x[: T_RAW - 1]      # action 299 has no next frame
    assert np.allclose(d.action_mean.numpy(), s["action_mean"]) and np.allclose(d.action_std.numpy(), s["action_std"])
    tmp = str(out) + ".tmp"
    with h5py.File(tmp, "w") as h:
        for k, v in (("action", act), ("ep_idx", np.repeat(np.arange(E, dtype=np.int32), T_RAW)), ("step_idx", np.tile(np.arange(T_RAW, dtype=np.int64), E)),
                     ("ep_len", np.full(E, T_RAW, np.int32)), ("ep_offset", np.arange(E, dtype=np.int64) * T_RAW)):
            h.create_dataset(k, data=v)
    os.replace(tmp, out)
    side = {"episodes": [{"split": ep["split"], "name": ep["name"]} for ep in lst], "action_dims": "metadata actions[:, (1, 3)] (dims 0 and 2 are always 0)",
            "action_mean": s["action_mean"], "action_std": s["action_std"], "action_rule": s["action_rule"], "split_sha256": sha256(STORE / "split.json"),
            "h5_sha256": sha256(out), "max_episodes": a.max_episodes, "layout": "cloth mid4 mid4_actions.h5 (row t = frame t, last row NaN: action 299 has no next frame)",
            "code_sha256": sha256(__file__), "made_utc": now()}
    write_json(str(out).replace(".h5", ".json"), side)
    print(f"wrote {out}: {E} episodes", flush=True)
    return 0


class Frames:
    """episode index -> (index, transformed frames (len(frames), 3, 224, 224)); the dataset is made in the worker"""

    def __init__(self, items, split="ind_train", frames=None):
        self.items, self.split, self.frames, self._d = list(items), split, frames, None

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        import torch
        if self._d is None:
            self._d = dataset(self.split, transform=base_transform(), stats=(torch.zeros(ADIM), torch.ones(ADIM)))
        i = self.items[k]
        fr = range(self._d.get_seq_length(i)) if self.frames is None else self.frames
        return i, self._d.get_frames(i, fr)[0]["visual"]


def encoder(dev):
    repo()
    sys.path.insert(0, str(LC6P))
    import lc6p_common as P
    enc, resize = P.encoder_and_resize(cfg(), dev)
    return P, enc, resize


def device_record(dev):
    import socket
    import torch
    r = {"device": str(dev), "host": socket.gethostname(), "torch": torch.__version__, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    if str(dev).startswith("cuda"):
        r["gpu"] = torch.cuda.get_device_name(0)
    return r


def cmd_cache(a):
    """the token cache; with --resume_cache an interrupted cache goes on: index.partial.json lists the episodes whose tokens were flushed to the file"""
    import torch
    cache = STORE / "cache"
    if (cache / "CACHE_DONE").exists() or (cache / "index.json").exists():
        raise SystemExit(f"{cache} exists: never overwritten")
    tmp_tok, part = cache / "train_tokens.npy.tmp.npy", cache / "index.partial.json"
    if (tmp_tok.exists() or part.exists()) and not a.resume_cache:
        raise SystemExit(f"{cache} holds an interrupted cache: give --resume_cache to go on")
    cache.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    s = load_split()
    lst = train_list(a)
    E = len(lst)
    dev = torch.device(a.device)
    P, enc, resize = encoder(dev)
    split_sha = sha256(STORE / "split.json")
    done = set()
    if a.resume_cache and part.exists() and tmp_tok.exists():
        pj = json.load(open(part))
        if pj["split_sha256"] != split_sha or pj["episodes"] != E or pj["code_sha256"] != sha256(__file__):
            raise SystemExit("index.partial.json was made with another split, list length or code: start the cache again in an empty folder")
        done = set(pj["done"])
        tok = np.lib.format.open_memmap(tmp_tok, mode="r+")
        assert tok.shape == (E * T_RAW, 196, 384) and tok.dtype == np.float16
    else:
        tok = np.lib.format.open_memmap(tmp_tok, mode="w+", dtype=np.float16, shape=(E * T_RAW, 196, 384))
    d = dataset(stats=(torch.tensor(s["action_mean"]), torch.tensor(s["action_std"])))
    acts = np.zeros((E * (T_RAW - 1), ADIM), np.float32)
    for e, ep in enumerate(lst):
        acts[e * (T_RAW - 1): (e + 1) * (T_RAW - 1)] = d.actions[int(ep["index"])][: T_RAW - 1].numpy()
    pos = {ep["index"]: e for e, ep in enumerate(lst)}
    todo = [ep["index"] for ep in lst if ep["index"] not in done]
    loader = torch.utils.data.DataLoader(Frames(todo), batch_size=None, shuffle=False, num_workers=a.workers)
    for n, (i, vis) in enumerate(loader):
        e = pos[int(i)]
        assert vis.shape[0] == T_RAW, (i, vis.shape)
        tok[e * T_RAW: (e + 1) * T_RAW] = P.encode(enc, resize, vis, dev).numpy()
        done.add(int(i))
        if n % 50 == 49 or n == len(todo) - 1:
            tok.flush()
            write_json(part, {"split_sha256": split_sha, "episodes": E, "code_sha256": sha256(__file__), "done": sorted(done), "utc": now()})
            print(f"cache {len(done)}/{E} {time.time() - t0:.0f}s", flush=True)
    assert len(done) == E
    tok.flush()
    del tok
    os.replace(tmp_tok, cache / "train_tokens.npy")
    np.save(cache / "train_actions.npy", acts)
    eps = [{"split": ep["split"], "name": ep["name"], "index": ep["index"], "offset": e * T_RAW, "n_obs": T_RAW, "a_offset": e * (T_RAW - 1), "n_act": T_RAW - 1,
            "source": "encoded"} for e, ep in enumerate(lst)]
    idx = {"made_utc": now(), "device": device_record(dev), "sets": {"train": {"episodes": eps, "frames": E * T_RAW}}, "action_mean": s["action_mean"],
           "action_std": s["action_std"], "train_list": {"split_json": str(STORE / "split.json"), "sha256": split_sha},
           "max_episodes": a.max_episodes, "resumed": bool(a.resume_cache), "token_path": "the baseline's dataset transform (default_transform 224) and "
           "lc6p_common.encoder_and_resize / encode (dinov2_vits14 of the baseline's cfg, Resize 196, .half(), 256 per batch)",
           "hydra_sha256": sha256(BASE / "hydra.yaml"), "code_sha256": sha256(__file__), "seconds": round(time.time() - t0, 1)}
    write_json(cache / "index.json", idx)
    if part.exists():
        part.unlink()
    (cache / "CACHE_DONE").write_text(now() + "\n")
    print(f"wrote {cache}: {E} episodes, {E * T_RAW} frames, {time.time() - t0:.0f}s", flush=True)
    return 0


def vt_rows():
    return [(sp, e, t) for sp in ("ind_test", "ood_test") for e in VT_EPS for t in VT_FRAMES]


def cmd_pick(a):
    import torch
    out = fresh(a.out)
    dev = torch.device(a.device)
    P, enc, resize = encoder(dev)
    rows, cells, names = vt_rows(), [], {}
    for sp in ("ind_test", "ood_test"):
        fr = Frames(list(VT_EPS), split=sp, frames=list(VT_FRAMES))
        for k in range(len(fr)):
            i, vis = fr[k]
            cells += list(P.encode(enc, resize, vis, dev).numpy())
            names[f"{sp}/{i}"] = fr._d.video_names[i]
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(out) + ".tmp.npz", tokens=np.stack(cells).astype(np.float16), group=np.array([r[0] for r in rows]), video=np.array([r[1] for r in rows]),
             frame=np.array([r[2] for r in rows]))
    os.replace(str(out) + ".tmp.npz", out)
    rec = {"what": "V-token sample (design 12.2.3 for Pour Water): ind_test and ood_test episodes 0-7, frames 0, 100, 200, 295, the cache's token path",
           "names": names, "data_path": data_path(), "device": device_record(dev), "sample": str(out), "sample_sha256": sha256(out), "utc": now(),
           "code_sha256": sha256(__file__)}
    write_json(out.with_suffix(".json"), rec)
    print(f"wrote {out}", flush=True)
    return 0


def cmd_vtoken(a):
    h, r = np.load(a.host), np.load(a.ref)
    rec = {"rule": f"per frame ||host - ref|| / ||ref|| <= {REL_MAX} (float32 of the float16 cells; design 6 V-token)", "host": str(a.host), "host_sha256": sha256(a.host),
           "ref": str(a.ref), "ref_sha256": sha256(a.ref), "utc": now()}
    same = all(np.array_equal(h[k], r[k]) for k in ("group", "video", "frame")) and h["tokens"].shape == r["tokens"].shape
    rec["same_frames"] = bool(same)
    if not same:
        rec.update(passed=False, error="the two samples do not hold the same episodes and frames")
    else:
        x, y = h["tokens"].astype(np.float32), r["tokens"].astype(np.float32)
        rel = np.linalg.norm((x - y).reshape(len(x), -1), axis=1) / np.linalg.norm(y.reshape(len(y), -1), axis=1)
        i = int(rel.argmax())
        rec.update({"frames": int(len(x)), "rel_max": float(rel.max()), "rel_mean": float(rel.mean()), "abs_max": float(np.abs(x - y).max()),
                    "rel_max_at": {"set": str(h["group"][i]), "episode": int(h["video"][i]), "frame": int(h["frame"][i])},
                    "per_set_rel_max": {g: float(rel[h["group"] == g].max()) for g in ("ind_test", "ood_test")},
                    "bit_equal_frames": int(sum(np.array_equal(h["tokens"][j], r["tokens"][j]) for j in range(len(x)))),
                    "passed": bool(np.isfinite(rel).all() and rel.max() <= REL_MAX)})
    write_json(a.out, rec)
    print(f"{a.out}: passed {rec['passed']}", flush=True)
    return 0 if rec["passed"] else 3


def cmd_vlist(a):
    s = load_split()
    want = [(e["split"], e["name"]) for e in train_list(a)]
    idx = json.load(open(STORE / "cache" / "index.json"))["sets"]["train"]["episodes"]
    side = json.load(open(STORE / "pour_actions.json"))["episodes"]
    got_c, got_a = [(e["split"], e["name"]) for e in idx], [(e["split"], e["name"]) for e in side]
    val = {(e["split"], e["name"]) for e in s["valid"]}
    rec = {"rule": "design 6 V-list: the cache's and the action file's episodes = the baseline's training split (names and order), no repeat, none from validation, "
           "none of the excluded episodes 60-79", "train_list": len(want), "cache": len(got_c), "actions": len(got_a), "cache_equal": got_c == want,
           "actions_equal": got_a == want, "repeats": len(want) - len(set(want)), "from_validation": len(set(got_c) & val),
           "excluded_episodes": sum(episode_number(n) in EXCLUDE for _, n in got_c), "full_list": len(want) == len(s["train"]), "utc": now()}
    rec["passed"] = bool(rec["cache_equal"] and rec["actions_equal"] and not rec["repeats"] and not rec["from_validation"] and not rec["excluded_episodes"]
                         and (rec["full_list"] or a.max_episodes))
    write_json(a.out, rec)
    print(f"{a.out}: passed {rec['passed']}", flush=True)
    return 0 if rec["passed"] else 3


DIM_NAMES = ("dim1", "dim3")


def cmd_pairing(a, tol_rel=1e-4, shift_factor=100.0):
    import h5py
    idx = json.load(open(STORE / "cache" / "index.json"))
    acts = np.load(STORE / "cache" / "train_actions.npy")
    mean, std = np.array(idx["action_mean"]), np.array(idx["action_std"])
    with h5py.File(STORE / "pour_actions.h5", "r") as f:
        h5a, off = f["action"][:], f["ep_offset"][:]
    names = [(e["split"], e["name"]) for e in json.load(open(STORE / "pour_actions.json"))["episodes"]]
    h5i = {k: i for i, k in enumerate(names)}
    bound = tol_rel * std
    worst, no_shift, per_dim_no_shift = np.zeros(ADIM), [], np.zeros(ADIM, int)
    per_dim_names = {d: [] for d in DIM_NAMES}
    for ep in idx["sets"]["train"]["episodes"]:
        ca = acts[ep["a_offset"]: ep["a_offset"] + ep["n_act"]] * std + mean
        h0 = int(off[h5i[(ep["split"], ep["name"])]])
        ra = h5a[h0: h0 + ep["n_act"]]
        worst = np.maximum(worst, np.abs(ca - ra).max(0))
        sh = np.abs(ca[: ep["n_act"] - 1] - h5a[h0 + 1: h0 + ep["n_act"]]).max(0)
        per_dim_no_shift += sh < shift_factor * bound
        for j, dn in enumerate(DIM_NAMES):
            if sh[j] < shift_factor * bound[j]:
                per_dim_names[dn].append({"name": ep["name"], "index": ep.get("index")})
        if not (sh >= shift_factor * bound).any():
            no_shift.append(ep["name"])
    rec = {"rule": f"(a) max |cache raw - h5 raw| <= {tol_rel} x std per dimension; (b) per episode the h5 rows shifted by one frame differ by >= {shift_factor} x that "
           "bound in at least one dimension", "episodes": len(idx["sets"]["train"]["episodes"]), "max_abs_per_dim": worst.tolist(), "bound_per_dim": bound.tolist(),
           "episodes_without_shift": no_shift, "episodes_without_shift_per_dim": per_dim_no_shift.tolist(), "episodes_without_shift_by_dim": per_dim_names,
           "note": "lc6p_train.check_action_pairing asks (b) of every dimension; the counts and the episodes per dimension show where it would read false "
           "(design 13: recorded with the run)", "utc": now()}
    rec["passed"] = bool((worst <= bound).all() and not no_shift)
    write_json(a.out, rec)
    print(f"{a.out}: passed {rec['passed']}", flush=True)
    return 0 if rec["passed"] else 3


RECIPE_MAY_DIFFER = {"seed", "started_utc", "device", "host", "clips", "train_clips", "val_clips", "action_pairing", "parameters", "shared_tensors_sha256", "action",
                     "stats_sha256", "cache_index_sha256"}
ACT_PARAM_DIFF = -200   # ProprioceptiveEmbedding Conv1d (10 - 30) x 10 weights


def cmd_vrecipe(a):
    run = Path(a.run)
    c, r = json.load(open(run / "config.json")), json.load(open(a.ref_config))
    inp = json.load(open(run / "pour_inputs.json")) if (run / "pour_inputs.json").exists() else {}
    differ = sorted(k for k in set(c) | set(r) if c.get(k) != r.get(k))
    starts_ok = c.get("starts") is not None and c.get("starts") == inp.get("starts")
    bad = [k for k in differ if k not in RECIPE_MAY_DIFFER and not (k == "starts" and starts_ok)]
    rec = {"rule": "design 6 V-recipe: only the data cells and their records (" + ", ".join(sorted(RECIPE_MAY_DIFFER)) + "; starts when it equals pour_inputs.json's) "
           f"differ from cloth mid4 C seed 0; parameters = C's {ACT_PARAM_DIFF:+d} (action width 10); code sha256 equal; pour_inputs.json with act_in 10 and the cache / "
           "stats sha256 of the config", "run": str(run.resolve()), "config_sha256": sha256(run / "config.json"), "ref_config": str(a.ref_config),
           "ref_config_sha256": sha256(a.ref_config), "keys_differing": differ, "not_allowed": bad, "parameters": [c.get("parameters"), r.get("parameters")],
           "kind_arm": [c.get("kind"), c.get("arm")], "seed": c.get("seed"), "starts": [c.get("starts"), r.get("starts"), inp.get("starts")], "utc": now()}
    rec["inputs_ok"] = bool(inp.get("act_in") == 10 and inp.get("cache_index_sha256") == c.get("cache_index_sha256") and inp.get("stats_sha256") == c.get("stats_sha256")
                            and starts_ok)
    rec["parameters_ok"] = bool(c.get("parameters") is not None and r.get("parameters") is not None and c["parameters"] - r["parameters"] == ACT_PARAM_DIFF)
    rec["passed"] = bool(not bad and c.get("kind") == "PT" and c.get("arm") == "C" and rec["inputs_ok"] and rec["parameters_ok"])
    write_json(a.out, rec)
    print(f"{a.out}: passed {rec['passed']}", flush=True)
    return 0 if rec["passed"] else 3


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("split", "actions", "cache", "vlist", "pairing"):
        p = sub.add_parser(name)
        p.add_argument("--max_episodes", type=int, default=0, help="tests: the first N training episodes (with a test PO_POUR_STORE)")
        if name == "cache":
            p.add_argument("--device", default="cuda")
            p.add_argument("--workers", type=int, default=6)
            p.add_argument("--resume_cache", action="store_true")
        if name in ("vlist", "pairing"):
            p.add_argument("--out", required=True)
    p = sub.add_parser("vtoken-pick")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    p = sub.add_parser("vrecipe")
    p.add_argument("--run", required=True)
    p.add_argument("--ref-config", dest="ref_config", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("vtoken")
    p.add_argument("--host", required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"split": cmd_split, "actions": cmd_actions, "cache": cmd_cache, "vtoken-pick": cmd_pick, "vtoken": cmd_vtoken, "vlist": cmd_vlist,
            "pairing": cmd_pairing, "vrecipe": cmd_vrecipe}[a.command](a)


if __name__ == "__main__":
    sys.exit(main())
