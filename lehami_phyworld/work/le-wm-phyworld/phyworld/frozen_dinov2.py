"""Frozen DINOv2 embeddings + the LeWM predictor on PhyWorld parabola (results/lewm_phyworld/PLAN3.md).

LeWM with its encoder replaced by the frozen DINOv2 of DINO-WM: the embedding of a frame is the DINOv2 ViT-S/14 CLS token
(x_norm_clstoken, 384), standardized with the per-dimension mean and std of the ID training frames, and only LeWM's
ARPredictor + pred_proj are trained, with LeWM's recipe.

  extract  (envs/dino_wm python, GPU) DINOv2 of DINO-WM (same hub commit and preprocessing as models/dino.py and
           repro/phyworld/common.py: [-1, 1] normalize, resize to 196 px) on the 224 px frames of the LeWM files:
           CLS token and the mean of the patch tokens, fp16 -> DATA/dinov2_{eval,train}.npz (cls, patchmean:
           (videos, 32, 384)). --check compares the patch tokens of the first eval videos with the DINO-WM token cache.
  train    (le-wm/.venv python, GPU) ARPredictor (depth 6, heads 16, hidden 192, mlp 2048, dropout 0.1; input and
           output 384) + pred_proj on 4-frame windows (frames 1-3 predicted causally from 0-2), next-embedding MSE, AdamW
           lr 5e-5 / weight decay 1e-3, linear warmup 611 steps then cosine to 0 (stable_pretraining
           LinearWarmupCosineAnnealingLR as in LeWM's run), batch 128, 61,170 steps, bf16 autocast, grad clip 1.0,
           90/10 split of the 870,000 windows by --seed. No SIGReg: the embedding is fixed.
  eval     (le-wm/.venv python, GPU) eval_phyworld.run_eval on the standardized CLS + readout_cf.cross_fit
           -> <out>/eval_<tag>.npz, .json, _cf.npz, _cf.json, the files eval_phyworld.py and readout_cf.py write.

usage (cwd = le-wm-phyworld):
  ../envs/dino_wm/bin/python -I phyworld/frozen_dinov2.py extract [--check] [--max-videos N] [--workers 8]
  ../le-wm/.venv/bin/python phyworld/frozen_dinov2.py train --seed 0 --out <run dir> [--steps 61170]
  ../le-wm/.venv/bin/python phyworld/frozen_dinov2.py eval --run <run dir> --out <eval dir> [--tag NAME]
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

DATA = Path(os.environ["DINO_WORK"]) / "data_ssd/lewm_phyworld"
TOKENS = Path(os.environ["DINO_WORK"]) / "data_ssd/phyworld_dinov2"  # DINO-WM patch tokens (--check only)
HUB = "facebookresearch/dinov2:85a24602099d397264d5b30461ad7f3bfd726ca1"  # thread0 models/dino.py
T, H, DIM = 32, 3, 384
WIN = H + 1


def extract(a):
    import h5py
    import torch
    from torchvision import transforms
    os.environ.setdefault("TORCH_HOME", os.path.join(os.environ["DINO_WORK"], "torch_home"))
    torch.set_grad_enabled(False)
    torch.set_num_threads(4)
    dev = torch.device("cuda")
    model = torch.hub.load(HUB, "dinov2_vits14").to(dev).eval()
    tf = transforms.Compose([transforms.Resize(224), transforms.CenterCrop(224), transforms.Normalize([0.5] * 3, [0.5] * 3)])
    enc = transforms.Resize(196)

    class Chunks(torch.utils.data.Dataset):
        """videos [i * per, (i + 1) * per) of a LeWM file as uint8 (n * 32, 224, 224, 3)"""

        def __init__(self, path, n, per):
            self.path, self.n, self.per, self.f = path, n, per, None

        def __len__(self):
            return math.ceil(self.n / self.per)

        def __getitem__(self, i):
            if self.f is None:
                self.f = h5py.File(self.path, "r")
            v0, v1 = i * self.per, min(self.n, (i + 1) * self.per)
            return v0, torch.from_numpy(self.f["pixels"][v0 * T : v1 * T])

    for split in ("eval", "train"):
        path = DATA / f"parabola_{split}.h5"
        with h5py.File(path, "r") as f:
            n = len(f["pixels"]) // T
        n = min(n, a.max_videos or n)
        cls, pm = np.zeros((n, T, DIM), np.float16), np.zeros((n, T, DIM), np.float16)
        t0 = time.time()
        loader = torch.utils.data.DataLoader(Chunks(path, n, 16), batch_size=None, num_workers=a.workers, pin_memory=True,
                                             prefetch_factor=4 if a.workers else None)
        for v0, u8 in loader:
            x = u8.to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
            outs = [model.forward_features(enc(tf(x[s : s + 256]))) for s in range(0, len(x), 256)]
            c = torch.cat([o["x_norm_clstoken"] for o in outs])
            p = torch.cat([o["x_norm_patchtokens"].mean(1) for o in outs])
            k = len(x) // T
            cls[v0 : v0 + k] = c.view(k, T, DIM).half().cpu().numpy()
            pm[v0 : v0 + k] = p.view(k, T, DIM).half().cpu().numpy()
            if a.check and split == "eval" and v0 == 0:
                ref = np.memmap(TOKENS / "parabola_eval_fp32.bin", np.float32, "r", shape=(1056, T, 196, DIM))[:2]
                got = torch.cat([o["x_norm_patchtokens"] for o in outs])[: 2 * T].view(2, T, 196, DIM).cpu().numpy()
                d = np.abs(got - ref)
                print(f"check vs DINO-WM tokens (2 eval videos): max abs diff {d.max():.4f}, mean {d.mean():.5f}, "
                      f"token scale (mean |x|) {np.abs(ref).mean():.3f}, cosine {np.sum(got * ref) / np.linalg.norm(got) / np.linalg.norm(ref):.6f}",
                      flush=True)
            if v0 % 3200 == 0:
                print(f"{split} {v0 + k}/{n} videos, {time.time() - t0:.0f} s", flush=True)
        out = DATA / (f"dinov2_{split}.npz" if not a.max_videos else f"dinov2_{split}_first{n}.npz")
        np.savez(out, cls=cls, patchmean=pm)
        print(f"{split}: {n} videos in {time.time() - t0:.0f} s -> {out}", flush=True)


def build_model(dim=DIM):
    """LeWM's JEPA without encoder and projector: ARPredictor + Embedder + pred_proj as in config/train/model/lewm.yaml"""
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from jepa import JEPA
    from module import MLP, ARPredictor, Embedder
    return JEPA(encoder=torch.nn.Identity(),
                predictor=ARPredictor(num_frames=H, input_dim=dim, hidden_dim=192, output_dim=dim, depth=6, heads=16,
                                      mlp_dim=2048, dim_head=64, dropout=0.1, emb_dropout=0.0),
                action_encoder=Embedder(input_dim=1, emb_dim=dim),
                pred_proj=MLP(input_dim=dim, output_dim=dim, hidden_dim=2048, norm_fn=torch.nn.BatchNorm1d))


def cache(split, smoke=False):
    return np.load(DATA / (f"dinov2_{split}_first32.npz" if smoke else f"dinov2_{split}.npz"))["cls"]


def standardized(split, mu, sd, smoke=False):
    return (cache(split, smoke).astype(np.float32) - mu) / sd


def train(a):
    import torch
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    dev = torch.device("cuda")
    raw = cache("train", a.smoke)
    s1, s2 = np.zeros(DIM), np.zeros(DIM)
    for i in range(0, len(raw), 1000):
        x = raw[i : i + 1000].reshape(-1, DIM).astype(np.float64)
        s1, s2 = s1 + x.sum(0), s2 + (x ** 2).sum(0)
    cnt = raw.shape[0] * raw.shape[1]
    mu, sd = (s1 / cnt).astype(np.float32), np.sqrt(s2 / cnt - (s1 / cnt) ** 2).astype(np.float32)
    np.savez(out / "stats.npz", mu=mu, sd=sd)
    Z = (torch.from_numpy(raw).to(dev).float() - torch.from_numpy(mu).to(dev)) / torch.from_numpy(sd).to(dev)  # (V, T, D)
    V = len(Z)
    starts = T - WIN + 1
    gen = torch.Generator().manual_seed(a.seed)
    perm = torch.randperm(V * starts, generator=gen)
    n_tr = int(round(0.9 * len(perm)))
    tr, va = perm[:n_tr].to(dev), perm[n_tr:].to(dev)
    off = torch.arange(WIN, device=dev)

    def windows(idx):
        return Z[(idx // starts)[:, None], (idx % starts)[:, None] + off]  # (B, 4, D)

    model = build_model().to(dev)
    act0 = torch.zeros(a.batch, WIN, 1, device=dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-3)
    warm = int(0.01 * a.steps)
    lr_at = lambda s: s / warm if s < warm else (1 + math.cos(math.pi * (s - warm) / (a.steps - warm))) / 2
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    per_epoch = n_tr // a.batch
    log, acc, t0, step = [], torch.zeros((), device=dev), time.time(), 0

    def loss_of(idx, act):
        emb = windows(idx)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model.predict(emb[:, :H], model.action_encoder(act)[:, :H])
        return (pred.float() - emb[:, 1:]).pow(2).mean()

    while step < a.steps:
        order = tr[torch.randperm(n_tr, generator=gen).to(dev)]
        model.train()
        for b in range(per_epoch):
            if step >= a.steps:
                break
            loss = loss_of(order[b * a.batch : (b + 1) * a.batch], act0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            acc += loss.detach()
            if step % 1000 == 0:
                log.append({"step": step, "loss": float(acc) / 1000, "lr": opt.param_groups[0]["lr"], "s": round(time.time() - t0, 1)})
                acc.zero_()
                print(json.dumps(log[-1]), flush=True)
        model.eval()
        with torch.no_grad():
            vl = [loss_of(va[i : i + 4096], torch.zeros(len(va[i : i + 4096]), WIN, 1, device=dev)) * len(va[i : i + 4096])
                  for i in range(0, len(va), 4096)]
            val = float(sum(vl) / len(va))
        log.append({"step": step, "epoch_end": True, "val_loss": val, "s": round(time.time() - t0, 1)})
        print(json.dumps(log[-1]), flush=True)
    torch.save(model.state_dict(), out / "weights.pt")
    (out / "config.json").write_text(json.dumps({"embedding": "DINOv2 ViT-S/14 x_norm_clstoken, standardized (stats.npz)",
                                                 "hub": HUB, "dim": DIM, "seed": a.seed, "steps": a.steps, "batch": a.batch,
                                                 "lr": a.lr, "warmup": warm, "train_windows": n_tr, "val_windows": len(va),
                                                 "seconds": round(time.time() - t0), "torch": torch.__version__,
                                                 "gpu": torch.cuda.get_device_name(dev)}, indent=1))
    (out / "train_log.json").write_text(json.dumps(log, indent=0))


def evaluate(a):
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import eval_phyworld as EP
    import readout_cf as RC
    torch.set_grad_enabled(False)
    torch.set_num_threads(8)
    dev = torch.device("cuda")
    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = a.tag or run.name
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:6.0f} s] {m}", flush=True)
    model = build_model()
    model.load_state_dict(torch.load(run / "weights.pt", map_location="cpu", weights_only=True), strict=True)
    model = model.to(dev).eval()
    st = np.load(run / "stats.npz")
    Zs = {s: standardized(s, st["mu"], st["sd"], a.smoke) for s in ("train", "eval")}

    def embed(h5, vids):
        z = Zs["train" if "train" in Path(h5).name else "eval"]
        return torch.from_numpy(z[np.asarray(vids) % len(z) if a.smoke else np.asarray(vids)])

    res, check = EP.run_eval(model, embed, dev, log, max_eval=32 if a.smoke else 0, keep_fit=True)
    np.savez_compressed(out / f"eval_{tag}.npz", **res)
    meta = {"run": str(run.resolve()), "weights": str((run / "weights.pt").resolve()), "fit_videos": int(len(res["fit_videos"])),
            "eval_videos": int(len(res["params"])), "check": check, "seconds": round(time.time() - t0), "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(dev)}
    (out / f"eval_{tag}.json").write_text(json.dumps(meta, indent=1))
    log(f"eval done {json.dumps(check['eval_real'])}")
    cf, fold, check_cf = RC.cross_fit(res, res["emb_fit"], dev, log)
    np.savez_compressed(out / f"eval_{tag}_cf.npz", fold=fold, **cf)
    (out / f"eval_{tag}_cf.json").write_text(json.dumps({"run": str(run.resolve()), "eval": str((out / f"eval_{tag}.npz").resolve()),
                                                         "eval_check_max_diff": 0.0, "check_real_frames": check_cf,
                                                         "seconds": round(time.time() - t0)}, indent=1))
    log("done " + json.dumps({g: [round(c["xy_rmse_id_fit"], 3), round(c["xy_rmse_cf"], 3), round(c["r_cf"], 3)] for g, c in check_cf.items()}))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--check", action="store_true")
    e.add_argument("--max-videos", type=int, default=0)
    e.add_argument("--workers", type=int, default=8)
    t = sub.add_parser("train")
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--steps", type=int, default=61170)
    t.add_argument("--batch", type=int, default=128)
    t.add_argument("--lr", type=float, default=5e-5)
    t.add_argument("--smoke", action="store_true", help="code test on the dinov2_train_first32 cache of extract --max-videos 32")
    v = sub.add_parser("eval")
    v.add_argument("--run", required=True)
    v.add_argument("--out", required=True)
    v.add_argument("--tag", default="")
    v.add_argument("--smoke", action="store_true", help="code test on the first32 caches (wrong numbers)")
    a = ap.parse_args()
    {"extract": extract, "train": train, "eval": evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
