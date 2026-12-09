"""PushT planning, PT-C against DINO-WM: common pieces (design results/lab/design/20261206_pusht_planning_ptc/design.md, ac49e2be, Part A 1-12 with 15, 16;
Coder 2026-12-06). dino_wm env. The DINO-WM code of thread0-pusht-lh (models/, datasets/, plan.py) is imported unchanged.

Paths (PP_* environment variables override):
  REPO    thread0-pusht-lh                         DINO-WM checkout with the PushT env, plan.py and the repro tools
  CACHE   data_ssd/pusht_noise_dinofeat.ssd_copy   token cache (thread0-hwm/hwm/precompute_features.py): <split>/feat.f16 (frames, 196, 384) float16 memmap of raw
                                                   frames 0, 5, 10, ... of every trajectory, index.npz (start, n_frames, seq_len, frameskip); same bytes as the HDD
                                                   copy (Lab, 2026-12-06)
  DATA    $DATASET_DIR/pusht_noise                 PushT trajectories (states, rel_actions, velocities, seq_lengths, obses/*.mp4)
  PUB     $DINO_CKPT/outputs/pusht                 the public checkpoint (hydra.yaml, checkpoints/model_latest.pth): proprio encoder (fixed in every row), DINOv2
  STATS   data_ssd/pusht_planning_ptc/stats.npz    PT-C standardization (pp_stats.py)
  TRAIN   train_runs/pusht_planning_ptc            D-eq and PT-C runs
Trajectories used for training (design 15.1): the training trajectories with at least 61 raw frames (a PT-C clip of 13 model frames), 18,382 of 18,685.
Normalization: the PushT dataset's (datasets/pusht_dset.py): actions = rel_actions / 100 z-scored with ACTION_MEAN / STD; proprio = (agent x, y, vx, vy)
  z-scored with PROPRIO_MEAN / STD. A model step joins the 5 raw actions of its frame: "(n f) d -> n (f d)" (10 numbers).
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
REPO = Path(os.environ.get("PP_REPO") or ROOT / "thread0-pusht-lh")
CACHE = Path(os.environ.get("PP_CACHE") or ROOT / "data_ssd" / "pusht_noise_dinofeat.ssd_copy")
DATA = Path(os.environ.get("PP_DATA") or Path(os.environ.get("DATASET_DIR", "$DATA/data")) / "pusht_noise")
PUB = Path(os.environ.get("PP_PUB") or Path(os.environ.get("DINO_CKPT", str(ROOT / "checkpoints"))) / "outputs" / "pusht")
STATS = Path(os.environ.get("PP_STATS") or ROOT / "data_ssd" / "pusht_planning_ptc" / "stats.npz")
TRAIN = Path(os.environ.get("PP_TRAIN") or ROOT / "train_runs" / "pusht_planning_ptc")
RUNS = Path(os.environ.get("PP_RUNS") or ROOT / "runs" / "pusht_planning_ptc")
DESIGN = "results/lab/design/20261206_pusht_planning_ptc/design.md (ac49e2bea7e09d75)"

FS, N_PATCH, VIS, PROP_IN, PROP_EMB, ACT_EMB = 5, 196, 384, 4, 10, 10
ACT_IN = 2 * FS
QDIM = VIS + PROP_EMB                       # 394: PT-C's q per token
WIDTH = VIS + PROP_EMB + ACT_EMB            # 404: the public predictor's width
CLIP, MIN_LEN = 13, 61                      # PT-C clip (model frames) and the raw frames it needs
HIST_DEQ, HIST_PTC = 3, 4
PTC_STEPS, PTC_BATCH = 61170, 8
PTC_CKPTS = (53014, 55053, 57092, 59131, 61170)
DEQ_STEPS, DEQ_BATCH, DEQ_FRAMES = 49701, 32, 4

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str))
    os.replace(tmp, path)


def device_record(dev):
    import torch
    r = {"device": str(dev), "torch": torch.__version__, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    if str(dev).startswith("cuda") and torch.cuda.is_available():
        r["gpu"] = torch.cuda.get_device_name(torch.device(dev))
        r["gpu_memory_mib"] = torch.cuda.get_device_properties(torch.device(dev)).total_memory // 2 ** 20
    return r


class Cache:
    """the token cache of a split: memmap (frames, 196, 384) float16 opened lazily (once per DataLoader worker), the index"""

    def __init__(self, split="train", root=None):
        self.dir = Path(root or CACHE) / split
        z = np.load(self.dir / "index.npz")
        self.start, self.n_frames, self.seq_len = z["start"].astype(np.int64), z["n_frames"].astype(np.int64), z["seq_len"].astype(np.int64)
        assert int(z["frameskip"]) == FS
        self.total = int(self.n_frames.sum())
        self._tok = None

    @property
    def tok(self):
        if self._tok is None:
            self._tok = np.memmap(self.dir / "feat.f16", dtype=np.float16, mode="r", shape=(self.total, N_PATCH, VIS))
        return self._tok

    def rows(self, traj, raw):
        """cache rows of raw frames `raw` (multiples of 5) of a trajectory"""
        raw = np.asarray(raw)
        assert (raw % FS == 0).all() and (raw < self.seq_len[traj]).all()
        return self.start[traj] + raw // FS

    def __getstate__(self):
        d = dict(self.__dict__)
        d["_tok"] = None
        return d


class Traj:
    """the normalized actions and proprio of the PushT trajectories of a split (datasets.pusht_dset's normalization), float32 numpy"""

    def __init__(self, split="train"):
        import torch
        from datasets.pusht_dset import PushTDataset
        d = PushTDataset(data_path=str(DATA / {"train": "train", "valid": "val", "val": "val"}[split]))   # the cache says valid, the data folder val
        self.actions = d.actions.numpy().astype(np.float32)          # (n, Tmax, 2), normalized
        self.proprios = d.proprios.numpy().astype(np.float32)        # (n, Tmax, 4), normalized
        self.states = d.states.numpy().astype(np.float32)            # (n, Tmax, 7) raw: agent xy, block xy, angle, agent v
        self.seq_len = np.array([int(x) for x in d.seq_lengths], np.int64)
        self.action_mean, self.action_std = d.action_mean.numpy(), d.action_std.numpy()
        self.proprio_mean, self.proprio_std = d.proprio_mean.numpy(), d.proprio_std.numpy()
        del torch

    def step_actions(self, traj, raw):
        """model-step actions (len(raw), 10) of frames at raw indices `raw`: raw r .. r + 4 joined"""
        return np.stack([self.actions[traj, r: r + FS].reshape(-1) for r in raw])


def used_trajectories(seq_len):
    """design 15.1: trajectories with at least MIN_LEN raw frames"""
    return np.nonzero(np.asarray(seq_len) >= MIN_LEN)[0]


def ptc_clips(seq_len, used):
    """(traj, raw start) of every PT-C clip: start a multiple of 5 with start + 5 (CLIP - 1) <= len - 1"""
    out = []
    for i in used:
        L = int(seq_len[i])
        out += [(int(i), s) for s in range(0, L - FS * (CLIP - 1), FS)]
    return np.array(out, np.int64)


def deq_windows(seq_len, used):
    """(traj, raw start) of every D-eq window of 4 model frames with their 20 actions (TrajSlicerDataset's end <= len), start a multiple of 5"""
    out = []
    for i in used:
        L = int(seq_len[i])
        out += [(int(i), s) for s in range(0, L - FS * DEQ_FRAMES + 1, FS)]
    return np.array(out, np.int64)


def public_cfg():
    from omegaconf import OmegaConf
    return OmegaConf.load(PUB / "hydra.yaml")


def public_parts(dev="cpu"):
    """the public checkpoint's modules (torch.load of model_latest.pth): proprio_encoder, action_encoder, predictor, decoder, epoch"""
    import torch
    return torch.load(PUB / "checkpoints" / "model_latest.pth", map_location=dev, weights_only=False)


def fixed_proprio_encoder(dev="cpu"):
    """the public proprio encoder (Conv1d 4 -> 10), frozen"""
    enc = public_parts(dev)["proprio_encoder"]
    for p in enc.parameters():
        p.requires_grad_(False)
    return enc.eval()


def tensor_sha(state):
    h = hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode())
        h.update(np.ascontiguousarray(state[k].detach().cpu().numpy()).tobytes())
    return h.hexdigest()
