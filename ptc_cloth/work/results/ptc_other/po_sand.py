"""PT-C on other datasets, ACWM-Phys Push Sand: the inputs of the training (design results/lab/design/20261208_ptc_other_datasets/design.md 3, 6, 12.2.3;
Coder 2026-12-08). dino_wm env with the DINO-WM checkout (FT_REPO_CLOTH, default <root>/thread0-clothsize) and the LC6-patch code (results/lc6_patch, unchanged).

The data cells of design 3 are read from the baseline DINO-WM run train_sand_h1f5 (PO_SAND_BASE/hydra.yaml): ACWMPhysDataset (datasets/acwm_phys_dset.py) on
<data_path>/ind_train, action_format pose_next (action t = (x, z, cos yaw, sin yaw) of the pusher pose at frame t + 1; 4 dimensions per raw frame, 20 per model step
at frameskip 5), normalize_action true: (a - mean) / (std + 1e-6) with the mean and std (torch, Bessel) of every ind_train action (1,784 episodes), n_rollout none,
exclude none; the training list = split_traj_datasets(ind_train, train_fraction 0.9, random_seed 42) of load_acwm_phys_slice_train_val (1,605 episodes, 179 for
validation). Episodes are 64 frames and 63 actions; clips of 13 model frames at frameskip 5 span raw 61 frames, so lc6p_train's starts 0..4 keep 0..3 (its own rule
s + 5 x 12 < n_obs).

  split        (CPU) STORE/split.json: the baseline's cells checked in hydra.yaml, the training and validation lists (dataset index and video name, in the order
               random_split gives), the action mean and std (with the 1e-6), the sha256 of hydra.yaml and metadata.pt
  actions      (CPU) STORE/sand_actions.h5 (+ .json): the layout of cloth mid4's mid4_actions.h5: action (N, 4) float32 raw pose_next actions, row t = frame t and
               the action from frame t to t + 1, the last row of an episode NaN; ep_idx, step_idx, ep_len, ep_offset; the json has the episodes (split, name) in the
               training-list order (lc6p_common.train_h5_index reads it) and the baseline's mean / std
  cache        (GPU) STORE/cache: train_tokens.npy (1,605 x 64 frames, 196, 384) float16, train_actions.npy (1,605 x 63, 4) float32 (the normalized actions),
               index.json (lc6p_train.Clips' fields: split, name, offset, n_obs, a_offset, n_act), CACHE_DONE. Tokens: the baseline's dataset transform
               (resize_transform 224: Resize (224, 224), Normalize 0.5) and lc6p_common.encoder_and_resize / encode (the baseline's encoder dinov2_vits14,
               Resize 196, .half(), 256 frames per batch) = VWorldModel.encode_obs's path (encoder_transform Resize 196, encoder).
  vtoken-pick  (GPU, the host) 12.2.3's 64 frames: ind_test episodes 0-7 and ood_test episodes 0-7, frames 0, 20, 40, 60, by the cache's path -> npz
  vtoken-ref   (CPU, this machine) the same 64 frames from acwm_ood_tokens' sand_tokens_real.npy (episodes ind_test 0-99 then ood_test 0-99, model steps of 5
               frames: frames 0, 20, 40, 60 = steps 0, 4, 8, 12) -> npz (12.2.3: "acwm_ood_tokens 에 같은 frame 이 있으면 그것")
  vtoken       per frame ||host - ref|| / ||ref|| (float32 of float16), largest <= 1e-2 (design 6 V-token); the largest absolute cell difference beside it
  vlist        V-list: the cache index's and the action file's episodes = split.json's training list (names and order), 1,605, no repeat, none from validation
  vrecipe      design 6 V-recipe against cloth mid4 C seed 0's config.json: only the data cells and their records differ (RECIPE_MAY_DIFFER), parameters
               = C's - 100 (the action width), the same code sha256, sand_inputs.json with act_in 20
  pairing      the action pairing for Push Sand: (a) every cache action turned back with the index's mean / std against the h5 raw row of the same episode and
               step, per dimension <= 1e-4 x std (lc6p_train.check_action_pairing's tolerance); (b) every episode's actions shifted by one frame differ from the
               cache's by >= 100 x that bound in at least one dimension (lc6p_train's own check asks it of every dimension; the pusher barely turns in a few
               episodes, so the cos-yaw column cannot show a shift there: config.json's action_pairing may read false for that reason only; this check is the one
               the chain requires)
Outputs are never overwritten (a command whose output exists stops). Nothing but paths and counts is printed.
usage: python results/ptc_other/po_sand.py split | actions | cache [--device cuda] [--workers 6] | vtoken-pick --out F | vtoken-ref --out F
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
BASE = Path(os.environ.get("PO_SAND_BASE") or ROOT / "train_runs" / "outputs" / "train_sand_h1f5")
STORE = Path(os.environ.get("PO_SAND_STORE") or ROOT / "data_ssd" / "ptc_other" / "sand")
REF_TOKENS = Path(os.environ.get("PO_SAND_REF_TOKENS") or "$DATA/data/acwm_ood_tokens/sand_tokens_real.npy")
LC6P = HERE.parent / "lc6_patch"
T_RAW, FS, ADIM = 64, 5, 4
VT_EPS, VT_FRAMES = range(8), (0, 20, 40, 60)       # 12.2.3
REF_N_IND = 100                                     # sand_tokens_real.npy rows: ind_test 0..99, then ood_test 0..99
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
    return os.environ.get("PO_SAND_DATA") or str((c or cfg()).env.dataset.data_path)


def check_cells(c):
    ds = c.env.dataset
    cells = {"target": str(ds._target_), "action_format": ds.action_format, "normalize_action": bool(c.normalize_action), "n_rollout": ds.n_rollout,
             "exclude": list(ds.exclude), "action_dims": ds.action_dims, "split_ratio": float(ds.split_ratio), "frameskip": int(c.frameskip),
             "num_hist": int(c.num_hist), "img_size": int(c.img_size), "transform": str(ds.transform._target_), "encoder": str(c.encoder._target_)}
    want = {"target": "datasets.acwm_phys_dset.load_acwm_phys_slice_train_val", "action_format": "pose_next", "normalize_action": True, "n_rollout": None,
            "exclude": [], "action_dims": None, "split_ratio": 0.9, "frameskip": 5, "num_hist": 1, "img_size": 224,
            "transform": "datasets.acwm_phys_dset.resize_transform", "encoder": "models.dino.DinoV2Encoder"}
    bad = {k: cells[k] for k in want if cells[k] != want[k]}
    return cells, bad


def dataset(split="ind_train", transform=None, stats=None):
    repo()
    from datasets.acwm_phys_dset import ACWMPhysDataset
    return ACWMPhysDataset(data_path(), split, transform=transform, normalize_action=True, action_format="pose_next", action_stats=stats)


def load_split():
    return json.load(open(STORE / "split.json"))


def train_list(a=None):
    s = load_split()
    lst = s["train"]
    n = getattr(a, "max_episodes", 0) if a is not None else 0
    return lst[:n] if n else lst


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
    rec = {"what": "Push Sand training list of the baseline DINO-WM (load_acwm_phys_slice_train_val: split_traj_datasets(ind_train, 0.9, random_seed 42))",
           "baseline": str(BASE), "hydra_sha256": sha256(BASE / "hydra.yaml"), "data_path": data_path(c),
           "metadata_sha256": {sp: sha256(Path(data_path(c)) / sp / "metadata.pt") for sp in ("ind_train", "ind_test", "ood_test")}, "cells": cells,
           "ind_train_episodes": len(d), "n_obs": sorted(set(int(x) for x in d.n_obs)), "n_act": sorted(set(int(x) for x in d.seq_lengths)), "action_dim": int(d.action_dim),
           "action_mean": d.action_mean.tolist(), "action_std": d.action_std.tolist(),
           "action_rule": "(a - mean) / (std + 1e-6), mean and std (torch, Bessel) of every ind_train action; action_std above includes the 1e-6",
           "train": [{"index": int(i), "split": "ind_train", "name": d.video_names[int(i)]} for i in tr.indices],
           "valid": [{"index": int(i), "split": "ind_train", "name": d.video_names[int(i)]} for i in va.indices],
           "torch": torch.__version__, "code_sha256": sha256(__file__), "made_utc": now()}
    write_json(out, rec)
    print(f"wrote {out}: train {len(rec['train'])}, valid {len(rec['valid'])}", flush=True)
    return 0


def cmd_actions(a):
    import h5py
    out = fresh(STORE / "sand_actions.h5")
    s = load_split()
    lst = train_list(a)
    d = dataset(stats=None)
    raw = dataset_raw()
    E = len(lst)
    act = np.full((E * T_RAW, ADIM), np.nan, np.float32)
    for e, ep in enumerate(lst):
        i = ep["index"]
        assert raw.video_names[i] == ep["name"] and int(raw.n_obs[i]) == T_RAW
        x = raw.actions[i].float().numpy()
        assert x.shape == (T_RAW - 1, ADIM), (ep, x.shape)
        act[e * T_RAW: e * T_RAW + T_RAW - 1] = x
    assert np.allclose(d.action_mean.numpy(), s["action_mean"]) and np.allclose(d.action_std.numpy(), s["action_std"])
    tmp = str(out) + ".tmp"
    with h5py.File(tmp, "w") as h:
        for k, v in (("action", act), ("ep_idx", np.repeat(np.arange(E, dtype=np.int32), T_RAW)), ("step_idx", np.tile(np.arange(T_RAW, dtype=np.int64), E)),
                     ("ep_len", np.full(E, T_RAW, np.int32)), ("ep_offset", np.arange(E, dtype=np.int64) * T_RAW)):
            h.create_dataset(k, data=v)
    os.replace(tmp, out)
    side = {"episodes": [{"split": ep["split"], "name": ep["name"]} for ep in lst], "action_dims": "pose_next (x, z, cos yaw, sin yaw)",
            "action_mean": s["action_mean"], "action_std": s["action_std"], "action_rule": s["action_rule"], "split_sha256": sha256(STORE / "split.json"),
            "h5_sha256": sha256(out), "max_episodes": a.max_episodes, "layout": "cloth mid4 mid4_actions.h5 (row t = frame t, last row NaN)",
            "code_sha256": sha256(__file__), "made_utc": now()}
    write_json(str(out).replace(".h5", ".json"), side)
    print(f"wrote {out}: {E} episodes", flush=True)
    return 0


def dataset_raw():
    repo()
    from datasets.acwm_phys_dset import ACWMPhysDataset
    return ACWMPhysDataset(data_path(), "ind_train", transform=None, normalize_action=False, action_format="pose_next")


class Frames:
    """episode index -> (index, transformed frames (len(frames), 3, 224, 224)); the dataset is made in the worker"""

    def __init__(self, items, split="ind_train", frames=None):
        self.items, self.split, self.frames, self._d = list(items), split, frames, None

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        import hydra
        if self._d is None:
            self._d = dataset(self.split, transform=hydra.utils.instantiate(cfg().env.dataset.transform), stats=(torch_zero(), torch_one()))
        i = self.items[k]
        fr = range(int(self._d.n_obs[i])) if self.frames is None else self.frames
        return i, self._d.get_frames(i, fr)[0]["visual"]


def torch_zero():
    import torch
    return torch.zeros(ADIM)


def torch_one():
    import torch
    return torch.ones(ADIM)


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
    import torch
    cache = STORE / "cache"
    if (cache / "CACHE_DONE").exists() or (cache / "index.json").exists():
        raise SystemExit(f"{cache} exists: never overwritten")
    cache.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    s = load_split()
    lst = train_list(a)
    E = len(lst)
    dev = torch.device(a.device)
    P, enc, resize = encoder(dev)
    tok = np.lib.format.open_memmap(cache / "train_tokens.npy.tmp.npy", mode="w+", dtype=np.float16, shape=(E * T_RAW, 196, 384))
    d = dataset(stats=(torch.tensor(s["action_mean"]), torch.tensor(s["action_std"])))
    acts = np.zeros((E * (T_RAW - 1), ADIM), np.float32)
    pos = {ep["index"]: e for e, ep in enumerate(lst)}
    loader = torch.utils.data.DataLoader(Frames([ep["index"] for ep in lst]), batch_size=None, shuffle=False, num_workers=a.workers)
    for n, (i, vis) in enumerate(loader):
        e = pos[int(i)]
        assert vis.shape[0] == T_RAW, (i, vis.shape)
        tok[e * T_RAW: (e + 1) * T_RAW] = P.encode(enc, resize, vis, dev).numpy()
        acts[e * (T_RAW - 1): (e + 1) * (T_RAW - 1)] = d.actions[int(i)].numpy()
        if n % 200 == 0:
            print(f"cache {n}/{E} {time.time() - t0:.0f}s", flush=True)
    tok.flush()
    del tok
    os.replace(cache / "train_tokens.npy.tmp.npy", cache / "train_tokens.npy")
    np.save(cache / "train_actions.npy", acts)
    eps = [{"split": ep["split"], "name": ep["name"], "index": ep["index"], "offset": e * T_RAW, "n_obs": T_RAW, "a_offset": e * (T_RAW - 1), "n_act": T_RAW - 1,
            "source": "encoded"} for e, ep in enumerate(lst)]
    idx = {"made_utc": now(), "device": device_record(dev), "sets": {"train": {"episodes": eps, "frames": E * T_RAW}}, "action_mean": s["action_mean"],
           "action_std": s["action_std"], "train_list": {"split_json": str(STORE / "split.json"), "sha256": sha256(STORE / "split.json")},
           "max_episodes": a.max_episodes, "token_path": "the baseline's dataset transform (resize_transform 224) and lc6p_common.encoder_and_resize / encode "
           "(dinov2_vits14 of the baseline's cfg, Resize 196, .half(), 256 per batch)", "hydra_sha256": sha256(BASE / "hydra.yaml"),
           "code_sha256": sha256(__file__), "seconds": round(time.time() - t0, 1)}
    write_json(cache / "index.json", idx)
    (cache / "CACHE_DONE").write_text(now() + "\n")
    print(f"wrote {cache}: {E} episodes, {E * T_RAW} frames, {time.time() - t0:.0f}s", flush=True)
    return 0


def vt_rows():
    return [(sp, e, t) for sp in ("ind_test", "ood_test") for e in VT_EPS for t in VT_FRAMES]


def save_sample(out, rows, cells, rec):
    out = fresh(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(out) + ".tmp.npz", tokens=np.stack(cells).astype(np.float16), group=np.array([r[0] for r in rows]), video=np.array([r[1] for r in rows]),
             frame=np.array([r[2] for r in rows]))
    os.replace(str(out) + ".tmp.npz", out)
    rec.update(sample=str(out), sample_sha256=sha256(out), utc=now(), code_sha256=sha256(__file__))
    write_json(out.with_suffix(".json"), rec)
    print(f"wrote {out}", flush=True)
    return 0


def cmd_pick(a):
    import torch
    dev = torch.device(a.device)
    P, enc, resize = encoder(dev)
    rows, cells, names = vt_rows(), [], {}
    for sp in ("ind_test", "ood_test"):
        fr = Frames(list(VT_EPS), split=sp, frames=list(VT_FRAMES))
        for k in range(len(fr)):
            i, vis = fr[k]
            cells += list(P.encode(enc, resize, vis, dev).numpy())
            names[f"{sp}/{i}"] = fr._d.video_names[i]
    rec = {"what": "V-token sample (design 12.2.3): ind_test and ood_test episodes 0-7, frames 0, 20, 40, 60, the cache's token path", "names": names,
           "data_path": data_path(), "device": device_record(dev)}
    return save_sample(a.out, rows, cells, rec)


def cmd_ref(a):
    tok = np.load(a.tokens or REF_TOKENS, mmap_mode="r")
    rows, cells = vt_rows(), []
    for sp, e, t in rows:
        assert t % FS == 0
        cells.append(np.asarray(tok[(0 if sp == "ind_test" else REF_N_IND) + e, t // FS]))
    src = Path(a.tokens or REF_TOKENS)
    rec = {"what": "V-token reference (design 12.2.3): the same 64 frames from acwm_ood_tokens sand_tokens_real.npy (rows ind_test 0-99 then ood_test 0-99, "
           "step = frame / 5); every frame is in that file", "source": str(src), "source_shape": list(tok.shape), "source_sha256": None if a.no_sha else sha256(src)}
    return save_sample(a.out, rows, cells, rec)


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
    side = json.load(open(STORE / "sand_actions.json"))["episodes"]
    got_c, got_a = [(e["split"], e["name"]) for e in idx], [(e["split"], e["name"]) for e in side]
    val = {(e["split"], e["name"]) for e in s["valid"]}
    rec = {"rule": "design 6 V-list: the cache's and the action file's episodes = the baseline's training split (names and order), no repeat, none from validation",
           "train_list": len(want), "cache": len(got_c), "actions": len(got_a), "cache_equal": got_c == want, "actions_equal": got_a == want,
           "repeats": len(want) - len(set(want)), "from_validation": len(set(got_c) & val), "full_list": len(want) == len(s["train"]), "utc": now()}
    rec["passed"] = bool(rec["cache_equal"] and rec["actions_equal"] and not rec["repeats"] and not rec["from_validation"] and (rec["full_list"] or a.max_episodes))
    write_json(a.out, rec)
    print(f"{a.out}: passed {rec['passed']}", flush=True)
    return 0 if rec["passed"] else 3


def cmd_pairing(a, tol_rel=1e-4, shift_factor=100.0):
    import h5py
    idx = json.load(open(STORE / "cache" / "index.json"))
    acts = np.load(STORE / "cache" / "train_actions.npy")
    mean, std = np.array(idx["action_mean"]), np.array(idx["action_std"])
    with h5py.File(STORE / "sand_actions.h5", "r") as f:
        h5a, off = f["action"][:], f["ep_offset"][:]
    names = [(e["split"], e["name"]) for e in json.load(open(STORE / "sand_actions.json"))["episodes"]]
    h5i = {k: i for i, k in enumerate(names)}
    bound = tol_rel * std
    worst, no_shift, per_dim_no_shift = np.zeros(ADIM), [], np.zeros(ADIM, int)
    per_dim_names = {d: [] for d in ("x", "z", "cos_yaw", "sin_yaw")}
    for ep in idx["sets"]["train"]["episodes"]:
        ca = acts[ep["a_offset"]: ep["a_offset"] + ep["n_act"]] * std + mean
        h0 = int(off[h5i[(ep["split"], ep["name"])]])
        ra = h5a[h0: h0 + ep["n_act"]]
        worst = np.maximum(worst, np.abs(ca - ra).max(0))
        sh = np.abs(ca[: ep["n_act"] - 1] - h5a[h0 + 1: h0 + ep["n_act"]]).max(0)
        per_dim_no_shift += sh < shift_factor * bound
        for j, dn in enumerate(per_dim_names):
            if sh[j] < shift_factor * bound[j]:
                per_dim_names[dn].append({"name": ep["name"], "index": ep.get("index")})
        if not (sh >= shift_factor * bound).any():
            no_shift.append(ep["name"])
    rec = {"rule": f"(a) max |cache raw - h5 raw| <= {tol_rel} x std per dimension; (b) per episode the h5 rows shifted by one frame differ by >= {shift_factor} x that "
           "bound in at least one dimension", "episodes": len(idx["sets"]["train"]["episodes"]), "max_abs_per_dim": worst.tolist(), "bound_per_dim": bound.tolist(),
           "episodes_without_shift": no_shift, "episodes_without_shift_per_dim": per_dim_no_shift.tolist(),
           "episodes_without_shift_by_dim": per_dim_names,
           "note": "lc6p_train.check_action_pairing asks (b) of every dimension; the counts and the episodes (name, ind_train index) per dimension show where it would read false (design 13: recorded with the run)", "utc": now()}
    rec["passed"] = bool((worst <= bound).all() and not no_shift)
    write_json(a.out, rec)
    print(f"{a.out}: passed {rec['passed']}", flush=True)
    return 0 if rec["passed"] else 3


RECIPE_MAY_DIFFER = {"seed", "started_utc", "device", "host", "clips", "train_clips", "val_clips", "action_pairing", "parameters", "shared_tensors_sha256", "action",
                     "stats_sha256", "cache_index_sha256"}
ACT_PARAM_DIFF = -100   # ProprioceptiveEmbedding Conv1d (20 - 30) x 10 weights


def cmd_vrecipe(a):
    run = Path(a.run)
    c, r = json.load(open(run / "config.json")), json.load(open(a.ref_config))
    inp = json.load(open(run / "sand_inputs.json")) if (run / "sand_inputs.json").exists() else {}
    differ = sorted(k for k in set(c) | set(r) if c.get(k) != r.get(k))
    bad = [k for k in differ if k not in RECIPE_MAY_DIFFER]
    rec = {"rule": "design 6 V-recipe: only the data cells and their records (" + ", ".join(sorted(RECIPE_MAY_DIFFER)) + ") differ from cloth mid4 C seed 0; "
           f"parameters = C's {ACT_PARAM_DIFF:+d} (action width 20); code sha256 equal; sand_inputs.json with act_in 20 and the cache / stats sha256 of the config",
           "run": str(run.resolve()), "config_sha256": sha256(run / "config.json"), "ref_config": str(a.ref_config), "ref_config_sha256": sha256(a.ref_config),
           "keys_differing": differ, "not_allowed": bad, "parameters": [c.get("parameters"), r.get("parameters")], "kind_arm": [c.get("kind"), c.get("arm")],
           "seed": c.get("seed"), "utc": now()}
    rec["inputs_ok"] = bool(inp.get("act_in") == 20 and inp.get("cache_index_sha256") == c.get("cache_index_sha256") and inp.get("stats_sha256") == c.get("stats_sha256"))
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
        p.add_argument("--max_episodes", type=int, default=0, help="tests: the first N training episodes (with a test PO_SAND_STORE)")
        if name == "cache":
            p.add_argument("--device", default="cuda")
            p.add_argument("--workers", type=int, default=6)
        if name in ("vlist", "pairing"):
            p.add_argument("--out", required=True)
    p = sub.add_parser("vtoken-pick")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    p = sub.add_parser("vtoken-ref")
    p.add_argument("--out", required=True)
    p.add_argument("--tokens", default=None)
    p.add_argument("--no_sha", action="store_true")
    p = sub.add_parser("vrecipe")
    p.add_argument("--run", required=True)
    p.add_argument("--ref-config", dest="ref_config", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("vtoken")
    p.add_argument("--host", required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"split": cmd_split, "actions": cmd_actions, "cache": cmd_cache, "vtoken-pick": cmd_pick, "vtoken-ref": cmd_ref, "vtoken": cmd_vtoken,
            "vlist": cmd_vlist, "pairing": cmd_pairing, "vrecipe": cmd_vrecipe}[a.command](a)


if __name__ == "__main__":
    sys.exit(main())
