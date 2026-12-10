"""Shared pieces of the UWM-JEPA PhyWorld scripts (results/uwm_jepa_phyworld/PLAN.md): paths, the cached DINOv2 CLS input
of the `frozen` form, the LeWM image encoder of the `joint` form, the learning-rate schedule, and a ridge-probe monitor
that reads ID training videos only (stage 0b)."""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(os.environ.get("DINO_WORK", "<ROOT>"))
DATA = ROOT / "data_ssd/lewm_phyworld"
RUNS = ROOT / "runs/uwm_jepa_phyworld"
WEIGHTS = ROOT / "train_runs/uwm_jepa_phyworld"
LEWM = ROOT / "le-wm-phyworld"
T, H = 32, 3
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def lewm_path():
    for p in (str(LEWM), str(LEWM / "phyworld"), str(ROOT / "results/phyworld")):
        if p not in sys.path:
            sys.path.insert(0, p)


def inside(params, positions):
    """(n, T) bool: the ball is fully inside the 256 px frame (same rule as eval_phyworld.inside)"""
    r = 25.32 * params[:, None, 0]
    cx, cy = 25.5 * positions[..., 0], 255 - 25.5 * positions[..., 1]
    return (cx - r >= 0) & (cx + r <= 255) & (cy - r >= 0) & (cy + r <= 255)


def cls_stats():
    """per-dimension mean and std of the DINOv2 CLS token over all ID training frames (as frozen_dinov2.train)"""
    path = RUNS / "cls_stats.npz"
    if path.exists():
        st = np.load(path)
        return st["mu"], st["sd"]
    raw = np.load(DATA / "dinov2_train.npz")["cls"]
    s1, s2 = np.zeros(raw.shape[-1]), np.zeros(raw.shape[-1])
    for i in range(0, len(raw), 1000):
        x = raw[i : i + 1000].reshape(-1, raw.shape[-1]).astype(np.float64)
        s1, s2 = s1 + x.sum(0), s2 + (x ** 2).sum(0)
    n = raw.shape[0] * raw.shape[1]
    mu, sd = (s1 / n).astype(np.float32), np.sqrt(s2 / n - (s1 / n) ** 2).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, mu=mu, sd=sd)
    return mu, sd


def split_videos(n, seed):
    """90 / 10 split of the training videos by seed -> (train, val) index arrays"""
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).numpy()
    k = int(round(0.9 * n))
    return np.sort(perm[:k]), np.sort(perm[k:])


def lr_at(step, steps, warm):
    return (step + 1) / warm if step < warm else (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm))) / 2


def build_vit():
    """LeWM's image encoder (config/train/model/lewm.yaml): ViT-tiny, patch 14, 224 px, from scratch"""
    import stable_pretraining as spt
    return spt.backbone.utils.vit_hf(size="tiny", patch_size=14, image_size=224, pretrained=False, use_mask_token=False)


def vit_cls(vit, u8, dev, bf16=True):
    """(n, 224, 224, 3) uint8 frames -> CLS token (n, 192) float32; preprocessing as utils.get_img_preprocessor"""
    x = u8.to(dev, non_blocking=True).permute(0, 3, 1, 2).float().div_(255)
    mean = torch.tensor(IMAGENET_MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=dev).view(1, 3, 1, 1)
    x = (x - mean) / std
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        out = vit(x, interpolate_pos_encoding=True).last_hidden_state[:, 0]
    return out.float()


def ridge(X, Y, lam=1e-3):
    """closed-form ridge on standardized inputs (float64, on X's device) -> predict function"""
    X, Y = X.double(), Y.double()
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Z = (X - mu) / sd
    ym = Y.mean(0)
    W = torch.linalg.solve(Z.T @ Z + lam * len(Z) * torch.eye(Z.shape[1], dtype=Z.dtype, device=Z.device), Z.T @ (Y - ym))
    return lambda Q: ((Q.double() - mu) / sd) @ W + ym


@torch.no_grad()
def monitor(head, feats, params, positions, W=3):
    """Quick ID check with a linear probe, ID training videos only (stage 0b proxy, not a verdict).
    feats (n, T, F): per-frame features of n ID training videos; params (n, 2), positions (n, T, 2) numpy.
    The probe (ridge on the readout features) is fit on the first half of the videos and read on the second half."""
    was = head.training
    head.eval()
    z = head.encode(head.frame(feats), W)
    real = head.feat(z)  # (n, T, d)
    one = torch.full_like(real, float("nan"))
    one[:, 1:] = head.feat(head.advance(z[:, :-1], 1))
    head.train(was)
    dev = real.device
    ins = torch.from_numpy(inside(params, positions)).to(dev)
    pos = torch.from_numpy(positions).to(dev).double()
    rad = torch.from_numpy(params[:, :1]).to(dev).double()[:, None].expand(-1, real.shape[1], -1)
    n = len(real)
    a, b = slice(0, n // 2), slice(n // 2, n)
    m = ins.clone()
    m[:, : H - 1] = False
    probe = ridge(real[a][m[a]], torch.cat([pos[a][m[a]], rad[a][m[a]]], 1))
    pr = probe(real[b].flatten(0, 1)).view(n - n // 2, -1, 3)
    po = probe(torch.nan_to_num(one[b]).flatten(0, 1)).view(n - n // 2, -1, 3)
    mb = m[b]
    err = pr[..., :2] - pos[b]
    out = {"pos_rmse": float(err[mb].pow(2).sum(-1).mean().sqrt()), "r_rmse": float((pr[..., 2] - rad[b][..., 0])[mb].pow(2).mean().sqrt())}
    fr = slice(H, H + 10)
    both = (ins[b][:, fr] & ins[b][:, H - 1 : H + 9]).double()
    v_one = (((po[:, fr, 0] - pr[:, H - 1 : H + 9, 0]) * 10) * both).sum(1) / both.sum(1).clamp(min=1)
    v_real = (((pr[:, fr, 0] - pr[:, H - 1 : H + 9, 0]) * 10) * both).sum(1) / both.sum(1).clamp(min=1)
    vt = torch.from_numpy(params[n // 2 :, 1]).to(dev).double()
    sl = lambda y: float(((vt - vt.mean()) * (y - y.mean())).sum() / (vt - vt.mean()).pow(2).sum())
    out.update({"v_true": float(vt.mean()), "v_real": float(v_real.mean()), "v_real_slope": sl(v_real),
                "v_one": float(v_one.mean()), "v_one_slope": sl(v_one), "feat_std": float(real[m].std(0).mean())})
    vt_all = torch.from_numpy(params[:, 1]).to(dev).double()[:, None].expand(-1, real.shape[1])
    vp = ridge(real[a][m[a]], vt_all[a][m[a]][:, None])(real[b][mb])[:, 0]
    out["v_probe_r2"] = float(1 - (vp - vt_all[b][mb]).pow(2).sum() / (vt_all[b][mb] - vt_all[b][mb].mean()).pow(2).sum())
    if z.is_complex():
        pj = (z @ z).diagonal(dim1=-2, dim2=-1).sum(-1).real[m] - 1 / 16
        ev = torch.linalg.eigvalsh(head.frame(feats[:, : W + 10]))
        out.update({"purity_excess": float(pj.mean()), "purity_rel_std": float(pj.std() / pj.mean()),
                    "k_ratio": float((ev[..., -1] / ev[..., 0]).mean())})
    return out


class Logger:
    def __init__(self, path=None):
        self.t0, self.rows, self.path = time.time(), [], path

    def __call__(self, row):
        row = {k: (round(float(v), 5) if not isinstance(v, (str, bool, int)) else v) for k, v in row.items()}
        row["s"] = round(time.time() - self.t0, 1)
        self.rows.append(row)
        print(json.dumps(row), flush=True)
        if self.path:
            Path(self.path).write_text(json.dumps(self.rows, indent=0))
