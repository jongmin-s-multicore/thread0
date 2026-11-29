"""K6 shared code (notes/lehami.md "## K6", section sha256 8451b6bee577af4e; Coder 2026-11-29): the LeHami predictor on DINO-WM's frozen DINOv2 (ViT-S/14, 224 px).
The encoder is fixed, so the stored features are the input: data_ssd/lewm_phyworld/dinov2_{train,eval}.npz (le-wm-phyworld/phyworld/frozen_dinov2.py extract),
keys `cls` (x_norm_clstoken) and `patchmean` (the mean of the 196 patch tokens), float16 (videos, 32, 384), in the video order of parabola_{train,eval}.h5.

Standardization (as frozen_dinov2.py train / standardized): per dimension the mean and the population std over every frame of the training videos (float64
sums in chunks of 1,000 videos, then float32); a frame's input is (float16 -> float32 - mu) / sd. The stats of an input are written to the run folder.
Model (build_model): lh_common.build_model's rule with the projector input 384 (Engineer's K6 criteria, "나머지 초기값"): torch.manual_seed(seed), the ViT-tiny
  encoder is built as there (vit_hf, so that the random numbers are drawn in the same order) and then dropped, projector MLP(384 -> 2048 -> 96,
  BatchNorm1d), action encoder Embedder(1, 192), predictor make_predictor(arm); the module's encoder is torch.nn.Identity (no ViT is used or trained: the
  features are the encoder output). So the projector of a seed is the same for arm A and B and for both inputs; the action encoder and predictor differ
  from K5's of the same seed only because the 384-input projector draws more numbers than the 192-input one.
  q = projector(standardized feature) = the latent the predictor, the loss, the readouts and the evaluation use.
Clips (as the LeHami runs): clip i of parabola_train.h5 (stable-worldmodel HDF5Dataset, 14 frames, frameskip 1) is video i // 19, frames i % 19 .. + 13;
  check_clip_index compares this with the dataset's clip_indices (no frame is read).
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lh_common as C  # noqa: E402

FEAT = {"train": C.DATA / "dinov2_train.npz", "eval": C.DATA / "dinov2_eval.npz"}
H5 = {"train": C.DATA / "parabola_train.h5", "eval": C.DATA / "parabola_eval.h5"}
INPUTS = ("cls", "patchmean")
TAG = {"cls": "cls", "patchmean": "mean"}
DIM = 384
T = C.T_EVAL
PER_VIDEO = T - C.CLIP + 1   # 19 clips per 32-frame video


def run_name(inp, arm, seed):
    return f"k6_{TAG[inp]}_arm{arm}_s{seed}"


def sha256(path, n=None):
    return C.sha256_of(path, n)


def load_feature(split, inp, path=None):
    """float16 (videos, 32, 384) of one input"""
    with np.load(path or FEAT[split], allow_pickle=False) as z:
        x = z[inp]
    assert x.ndim == 3 and x.shape[1:] == (T, DIM), x.shape
    return x


def stats(raw):
    """frozen_dinov2.train's mu, sd of float16 (V, T, D) features"""
    D = raw.shape[-1]
    s1, s2 = np.zeros(D), np.zeros(D)
    for i in range(0, len(raw), 1000):
        x = raw[i: i + 1000].reshape(-1, D).astype(np.float64)
        s1, s2 = s1 + x.sum(0), s2 + (x ** 2).sum(0)
    cnt = raw.shape[0] * raw.shape[1]
    return (s1 / cnt).astype(np.float32), np.sqrt(s2 / cnt - (s1 / cnt) ** 2).astype(np.float32)


def standardized(raw, mu, sd):
    """frozen_dinov2.standardized"""
    return (raw.astype(np.float32) - mu) / sd


def split_of(h5):
    name = Path(h5).name
    for s, p in H5.items():
        if name == p.name:
            return s
    raise ValueError(f"{h5}: K6 reads stored features of parabola_train.h5 and parabola_eval.h5 only")


def build_model(arm, seed=None, latent=C.LATENT, dim=DIM):
    import torch
    from jepa import JEPA
    from module import MLP, Embedder

    from stable_pretraining.backbone.utils import vit_hf

    if seed is not None:
        torch.manual_seed(seed)
    vit = vit_hf("tiny", patch_size=14, image_size=224, pretrained=False, use_mask_token=False)   # lh_common.build_model's first module: drawn, then dropped
    del vit
    projector = MLP(input_dim=dim, hidden_dim=2048, output_dim=latent, norm_fn=torch.nn.BatchNorm1d)
    action_encoder = Embedder(input_dim=1, emb_dim=2 * latent)
    predictor = C.make_predictor(arm, latent)
    return JEPA(encoder=torch.nn.Identity(), predictor=predictor, action_encoder=action_encoder, projector=projector, pred_proj=None)


class Features:
    """the standardized features of one input (train and eval) with the run's stats; embed(h5, vids) -> q (projector output) for eval_phyworld.run_eval"""

    def __init__(self, inp, mu, sd, paths=None):
        self.inp, self.mu, self.sd = inp, mu, sd
        self.raw = {s: load_feature(s, inp, (paths or {}).get(s)) for s in ("train", "eval")}

    def std(self, split, vids):
        return standardized(self.raw[split][np.asarray(vids)], self.mu, self.sd)

    def input_embed(self):
        import torch
        return lambda h5, vids: torch.from_numpy(self.std(split_of(h5), vids))

    def q_embed(self, model, dev, bs=8192):
        import torch

        @torch.no_grad()
        def f(h5, vids):
            x = torch.from_numpy(self.std(split_of(h5), vids))
            n = x.shape[0]
            flat = x.reshape(-1, x.shape[-1])
            out = torch.cat([model.projector(flat[i: i + bs].to(dev)).float().cpu() for i in range(0, len(flat), bs)])
            return out.view(n, T, -1)
        return f


def check_clip_index(h5=None):
    """the dataset's clip_indices equal (i // 19, i % 19) and every video has 32 frames"""
    ds = C.load_clip_dataset(h5)
    ci = np.asarray(ds.clip_indices)
    n = len(ci)
    want = np.stack([np.arange(n) // PER_VIDEO, np.arange(n) % PER_VIDEO], 1)
    return {"passed": bool(np.array_equal(ci, want) and (np.asarray(ds.lengths) == T).all()), "clips": int(n), "videos": int(len(ds.lengths))}


def clip_windows(idx):
    """clip indices (B,) -> video (B,), frames (B, 14)"""
    idx = np.asarray(idx)
    return idx // PER_VIDEO, (idx % PER_VIDEO)[:, None] + np.arange(C.CLIP)[None]


FROZEN_S0_STATS = C.ROOT / "results" / "lewm_phyworld" / "frozen_dinov2" / "run_s0" / "stats.npz"


def state_sha256(sd):
    """sha256 of a state dict (names, dtypes, shapes, bytes in key order); 0-dim tensors included (lh_common.tensors_sha256 cannot view them)"""
    h = hashlib.sha256()
    for k in sorted(sd):
        t = sd[k].detach().cpu().contiguous()
        h.update(f"{k}|{t.dtype}|{tuple(t.shape)}|".encode())
        h.update(t.reshape(-1).numpy().tobytes())
    return h.hexdigest()


def recipe_diff(cfg, k5_cfg):
    """the keys whose values differ between a K6 config and the K5 config of the same arm and seed (Engineer's "recipe 가 K5 와 같음")"""
    keys = sorted(set(cfg) | set(k5_cfg))
    return {k: {"k6": cfg.get(k), "k5": k5_cfg.get(k)} for k in keys if cfg.get(k) != k5_cfg.get(k)}


def write_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    os.replace(tmp, path)
