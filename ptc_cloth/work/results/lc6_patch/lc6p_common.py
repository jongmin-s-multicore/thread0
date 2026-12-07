"""LC6-patch common (design results/lab/design/20261130_lc6_patch/design.md, 35f4c63fdf82998b; Engineer criteria results/lab/shared/engineer/20261130_lc6_patch.md;
Coder 2026-11-30). dino_wm env (the DINO-WM code of thread0-clothsize, the fixed-token code of results/lab/fixed_token, imported unchanged).

Paths (LC6P_* environment variables override):
  CACHE    data_ssd/lc6_patch/cache      train_cloth.py cache: train_tokens.npy (frames, 196, 384) float16, train_actions.npy, index.json (the all9-lr training list)
  STATS    data_ssd/lc6_patch/token_stats.npz   float64 per-dimension mean and std of the cache tokens and of the mean tokens (lc6p_stats.py)
  EVTOK    data_ssd/lc6_patch/evaltok    tokens of the evaluation sets of lc_common.SETS (the first 100 episodes, counts.npz order), all 65 raw frames (lc6p_evaltok.py)
  DEC      train_runs/lc6_patch/decoders the decoder pair D_0, D_1 (lc6p_decoder.py)
  RUNS     runs/lc6_patch                evaluations and reports
Token path (V-cache): the dataset transform of the all9-lr config (ACWMPhysDataset), Resize(cfg.img_size // 16 x patch size = 196), the DINOv2 encoder of the config,
  float16; the same as train_cloth.py's cache and as VWorldModel.encode_obs (Resize(encoder_image_size) then the encoder).
Mean token (PV and the D5 narrative): the mean over the 196 patch tokens of the float16 tokens cast to float32 (torch: tok.float().mean(-2)); the same in training
  and evaluation (design 13, 3).
Sizes (14): the nine in-range sizes and a010, a015, a020, a350, a420. Out-of-range decoder sets: lc_common.OOR_FIT (their 2.48x partner sets belong to size a248).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
FT = ROOT / "results" / "lab" / "fixed_token"
LCD = ROOT / "results" / "lehami_cloth"
for p in (str(FT), str(LCD)):
    if p not in sys.path:
        sys.path.insert(0, p)
import ft_common as FC  # noqa: E402
import lc_common as L  # noqa: E402

CACHE = Path(os.environ.get("LC6P_CACHE") or ROOT / "data_ssd" / "lc6_patch" / "cache")
STATS = Path(os.environ.get("LC6P_STATS") or ROOT / "data_ssd" / "lc6_patch" / "token_stats.npz")
EVTOK = Path(os.environ.get("LC6P_EVTOK") or ROOT / "data_ssd" / "lc6_patch" / "evaltok")
DEC = Path(os.environ.get("LC6P_DEC") or ROOT / "train_runs" / "lc6_patch" / "decoders")
RUNS = Path(os.environ.get("LC6P_RUNS") or ROOT / "runs" / "lc6_patch")
COUNTS = ROOT / "runs" / "lehami_cloth" / "prep" / "counts.npz"
TRAIN_H5 = ROOT / "data_ssd" / "lehami_cloth" / "all9_train.h5"
TRAIN_JSON = ROOT / "data_ssd" / "lehami_cloth" / "all9_train.json"
EVAL_H5 = ROOT / "data_ssd" / "lehami_cloth" / "eval_sets.h5"
DESIGN = "results/lab/design/20261130_lc6_patch/design.md (35f4c63fdf82998b)"
N_PATCH, VIS, T_RAW = 196, 384, 65
OOR_SIZE = {"ln1/a010": "a010", "ln1/a015": "a015", "ln1/a020": "a020", "pr350/a350": "a350", "pr350/a248": "a248", "pr420/a420": "a420", "pr420/a248": "a248"}
SIZES14 = list(L.NINE) + ["a010", "a015", "a020", "a350", "a420"]
READ14 = [(f"nine/{s}", s) for s in L.NINE] + [("ln1/a010", "a010"), ("ln1/a015", "a015"), ("ln1/a020", "a020"), ("pr350/a350", "a350"), ("pr420/a420", "a420")]


def sha256(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def dino_env():
    """the DINO-WM checkout first on sys.path (models/, datasets/, repro/eval) and the fixed-token train_cloth module"""
    FC.use_repo(FC.REPO_CLOTH)
    for sub in ("eval", "colab"):
        ev = os.path.join(FC.REPO_CLOTH, "repro", sub)
        if ev not in sys.path:
            sys.path.insert(0, ev)
    import train_cloth as TC
    return TC


def encoder_and_resize(cfg, dev):
    """the cache's encoder and resize (train_cloth.cmd_cache's lines)"""
    import hydra
    from torchvision import transforms
    enc = hydra.utils.instantiate(cfg.encoder).to(dev).eval()
    return enc, transforms.Resize(cfg.img_size // 16 * enc.patch_size)


def encode(enc, resize, vis, dev, bs=256):
    """vis (n, 3, 224, 224) float in [-1, 1] (the dataset transform) -> float16 tokens (n, 196, 384) on the CPU (the cache's expression)"""
    import torch
    with torch.no_grad():
        return torch.cat([enc(resize(vis[s:s + bs].to(dev))) for s in range(0, len(vis), bs)]).half().cpu()


def eval_dataset(cfg, key, stats):
    """ACWMPhysDataset of an lc_common.SETS key with the all9-lr transform and action statistics (train_cloth.make_dataset's call, the set's own root)"""
    import hydra
    from datasets.acwm_phys_dset import ACWMPhysDataset
    root, split = L.SETS[key]
    ds = cfg.env.dataset
    tf = hydra.utils.instantiate(ds.transform)
    kw = dict(normalize_action=cfg.normalize_action, action_dims=list(ds.action_dims), action_format=ds.action_format)
    return ACWMPhysDataset(root, split, transform=tf, action_stats=stats, **kw)


def train_h5_index():
    """{(split, video name): episode index of all9_train.h5} from all9_train.json"""
    j = json.load(open(TRAIN_JSON))
    return {(e["split"], e["name"]): i for i, e in enumerate(j["episodes"])}


def mean_token(tok):
    """float16 tokens (..., 196, 384) -> float32 mean tokens (..., 384), the one expression used in training and evaluation"""
    import torch
    t = torch.as_tensor(tok)
    return t.float().mean(-2)


def load_stats(path=STATS):
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str))
    os.replace(tmp, path)
