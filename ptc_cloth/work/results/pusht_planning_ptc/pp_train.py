"""PushT planning: training of D-eq and PT-C (design 3, 4, 15; Coder 2026-12-06). dino_wm env, GPU (CPU for tests).

Data (design 15.1): the token cache (pp_common.CACHE) of the 18,382 training trajectories with >= 61 raw frames; starts are multiples of 5 (cached frames).
  ptc  clips of 13 model frames (raw s, s+5, ..., s+60): tokens (13, 196, 384) float16, normalized proprio (13, 4), model-step actions (13, 10) (raw s+5t .. s+5t+4
       joined; step 12 is NaN -> 0, outside the loss as in lc6p_train). 250,480 clips.
  deq  windows of 4 model frames (raw s .. s+15) with their 20 actions (the public TrajSlicerDataset's window, start a multiple of 5): tokens, proprio, actions
       (4, 10). 404,202 windows minus those of the 303 short trajectories.
  Every clip / window of the list is used for training; batches come from lh_common.StepBatchSampler(list, batch, seed) (a permutation per epoch, full batches).
  Validation (logged only): the same kind of clips / windows of the 21 validation trajectories (valid cache), the first --val_batches batches, every --val_every steps.
Recipes:
  ptc  pp_models.PTC (seed 0), lh_common.lehami_loss unchanged (anchor frames 0-3, 7 self-fed steps, momentum targets p_interp_series, SIGReg weight 0) on
       q = [standardized tokens, standardized proprio embedding tiled over the 196 tokens] (stats file pp_stats.py; the proprio embedding is the public, fixed
       proprio encoder's); AdamW lr 5e-5 wd 1e-3 one group, lh_common.lr_at("step") (warm-up 611 steps, cosine), gradient clip 1.0, fp32, 61,170 steps, batch 8;
       weights at 53,014 / 55,053 / 57,092 / 59,131 / 61,170 (lc6p_train's recipe).
  deq  pp_models.DEq (seed 0), the public recipe: VWorldModel.forward's z_loss (pp_models.deq_loss), AdamW(predictor) lr 5e-4 and AdamW(action encoder) lr 5e-4
       (torch defaults: wd 0.01), no schedule, no clipping, dropout 0.1 in training mode, fp32, 49,701 steps, batch 32; the proprio encoder is the public one,
       fixed; weights at the last step.
Outputs of train (never overwritten; --resume continues from last.pt): <out>/config.json, log.jsonl, weights_step<N>.pt, last.pt every --save_every steps,
  TRAIN_DONE; NONFINITE and exit 2 on a non-finite loss.
bench (AGENTS.md 3.4, design 7 Stage 0): (1) real step/s with the loader, (2) step/s of one batch kept on the device, (3) loader-only batch/s, the peak GPU memory,
  the projected hours; throwaway weights (seed 12345).
usage (cwd anywhere, CUDA_VISIBLE_DEVICES set):
  python results/pusht_planning_ptc/pp_train.py train --row ptc --out train_runs/pusht_planning_ptc/PTC_s0 [--resume]
  python results/pusht_planning_ptc/pp_train.py train --row deq --out train_runs/pusht_planning_ptc/DEQ_s0 [--resume]
  python results/pusht_planning_ptc/pp_train.py bench --row ptc --steps 500 --out runs/pusht_planning_ptc/stage0/bench_ptc.json
Test hooks: --steps, --ckpt_steps, --max_traj (the first N used trajectories), --device cpu, --workers 0.
"""
import argparse
import json
import math
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pp_common as P  # noqa: E402

LHP = P.ROOT / "results" / "lehami_phyworld"
LEHAMI = P.ROOT / "lehami" / "lehami" / "models"
for _p in (str(LHP), str(LEHAMI)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import torch  # noqa: E402

import lh_common as C  # noqa: E402
import pp_models as M  # noqa: E402

PTC_LR, PTC_WD, PTC_CLIP = 5e-5, 1e-3, 1.0
DEQ_LR = 5e-4


def zero_sigreg(z):
    return z.new_zeros(())


class Items(torch.utils.data.Dataset):
    """clips (ptc) or windows (deq) of one split: tokens float16 (T, 196, 384), proprio (T, 4), actions (T, 10) (NaN where no action is read)"""

    def __init__(self, row, split, max_traj=0):
        self.row, self.split = row, split
        self.cache, self.tr = P.Cache(split), P.Traj(split)
        assert (self.cache.seq_len == self.tr.seq_len).all(), f"{split}: cache index and dataset lengths differ"
        used = P.used_trajectories(self.tr.seq_len)
        if max_traj:
            used = used[:max_traj]
        self.used = used
        self.items = P.ptc_clips(self.tr.seq_len, used) if row == "ptc" else P.deq_windows(self.tr.seq_len, used)
        self.T = P.CLIP if row == "ptc" else P.DEQ_FRAMES
        self.n_act = self.T - 1 if row == "ptc" else self.T

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        i, s = (int(x) for x in self.items[k])
        raw = s + P.FS * np.arange(self.T)
        r = self.cache.rows(i, raw)
        tok = torch.from_numpy(np.array(self.cache.tok[r[0]: r[-1] + 1]))
        prop = torch.from_numpy(self.tr.proprios[i, raw])
        act = torch.full((self.T, P.ACT_IN), float("nan"))
        act[: self.n_act] = torch.from_numpy(self.tr.step_actions(i, raw[: self.n_act]))
        return {"tok": tok, "prop": prop, "action": act}


class Std:
    """PT-C's standardization (pp_stats.py) of tokens and proprio embeddings, and q = [token, proprio embedding tiled]"""

    def __init__(self, dev, path=None):
        z = np.load(path or P.STATS, allow_pickle=False)
        f = lambda k: torch.as_tensor(z[k], dtype=torch.float32, device=dev)
        self.tmu, self.tsd, self.pmu, self.psd = f("token_mean"), f("token_std"), f("prop_mean"), f("prop_std")

    def q(self, tok, pe):
        """tok (B, T, 196, 384) float16/32, pe (B, T, 10) proprio embedding -> standardized q (B, T, 196, 394)"""
        t = (tok.float() - self.tmu) / self.tsd
        p = ((pe.float() - self.pmu) / self.psd).unsqueeze(2).expand(-1, -1, t.shape[2], -1)
        return torch.cat([t, p], -1)

    def back(self, q):
        """standardized q (..., 196, 394) -> visual tokens (..., 196, 384) and the proprio embedding (..., 10): the mean over the 196 tokens (design 15.4 a)"""
        vis = q[..., :P.VIS] * self.tsd + self.tmu
        pe = q[..., P.VIS:] * self.psd + self.pmu
        return vis, pe.mean(-2)


def prepare(row, batch, dev, prop_enc, std=None):
    tok = batch["tok"].to(dev, non_blocking=True)
    prop = batch["prop"].to(dev, non_blocking=True)
    act = torch.nan_to_num(batch["action"].to(dev, non_blocking=True), 0.0)
    with torch.no_grad():
        pe = prop_enc(prop)
    if row == "ptc":
        return std.q(tok, pe), act
    return tok.float(), prop, act


def build(row, seed, dev):
    model = (M.PTC if row == "ptc" else M.DEq)(seed)
    if dev.type == "cuda" and seed is not None:
        torch.cuda.manual_seed(seed)
    model = model.to(dev)
    if row == "ptc":
        opts = [torch.optim.AdamW(model.parameters(), lr=PTC_LR, weight_decay=PTC_WD)]
    else:
        opts = [torch.optim.AdamW(model.predictor.parameters(), lr=DEQ_LR), torch.optim.AdamW(model.action_encoder.parameters(), lr=DEQ_LR)]
    return model, opts


def step_fn(row, model, opts, prop_enc, data, step, steps):
    if row == "ptc":
        x, act = data
        for g in opts[0].param_groups:
            g["lr"] = C.lr_at("step", step, steps, PTC_LR)
        out = C.lehami_loss(model, zero_sigreg, x, act, encode=lambda f: f)
        opts[0].zero_grad(set_to_none=True)
        out["loss"].backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), PTC_CLIP)
        opts[0].step()
        return torch.stack([out[k].detach().float() for k in C.LOG_KEYS] + [gn.detach().float()])
    vis, prop, act = data
    z_loss, vl, pl = M.deq_loss(model, prop_enc, vis, prop, act)
    for o in opts:
        o.zero_grad(set_to_none=True)
    z_loss.backward()
    for o in opts:
        o.step()
    return torch.stack([z_loss.detach(), vl.detach(), pl.detach()])


LOG = {"ptc": C.LOG_KEYS + ("grad_norm",), "deq": ("z_loss", "z_visual_loss", "z_proprio_loss")}


def make_loader(ds, batch, seed, start, steps, workers, dev):
    sampler = C.StepBatchSampler(range(len(ds)), batch, seed, start, steps)
    kw = dict(batch_sampler=sampler, num_workers=workers, pin_memory=dev.type == "cuda")
    if workers > 0:
        kw.update(persistent_workers=True, prefetch_factor=3)
    return torch.utils.data.DataLoader(ds, **kw)


@torch.no_grad()
def validate(row, model, prop_enc, std, va, batch, n_batches, dev):
    model.eval()
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(va, range(min(len(va), n_batches * batch))), batch_size=batch, shuffle=False, drop_last=True,
                                         num_workers=0)
    acc = []
    for b in loader:
        data = prepare(row, b, dev, prop_enc, std)
        if row == "ptc":
            out = C.lehami_loss(model, zero_sigreg, *data, encode=lambda f: f)
            acc.append(torch.stack([out[k].detach().float() for k in C.LOG_KEYS]))
        else:
            acc.append(torch.stack(M.deq_loss(model, prop_enc, *data)))
    model.train()
    keys = C.LOG_KEYS if row == "ptc" else LOG["deq"]
    return dict(zip(keys, torch.stack(acc).mean(0).tolist())) if acc else {"batches": 0}


def defaults(row):
    if row == "ptc":
        return P.PTC_STEPS, P.PTC_BATCH, P.PTC_CKPTS
    return P.DEQ_STEPS, P.DEQ_BATCH, (P.DEQ_STEPS,)


def cmd_train(a):
    dev = torch.device(a.device)
    out = Path(a.out)
    if (out / "TRAIN_DONE").exists():
        raise SystemExit(f"{out} is done")
    if (out / "config.json").exists() and not a.resume:
        raise SystemExit(f"{out} has a config.json: use --resume or another --out")
    steps0, batch, ckpts0 = defaults(a.row)
    steps = a.steps or steps0
    ckpts = sorted({int(x) for x in a.ckpt_steps.split(",") if x} | {steps}) if a.ckpt_steps else sorted(set(c for c in ckpts0 if c <= steps) | {steps})
    batch = a.batch or batch
    ds, va = Items(a.row, "train", a.max_traj), Items(a.row, "valid")
    prop_enc = P.fixed_proprio_encoder(dev)
    std = Std(dev) if a.row == "ptc" else None
    model, opts = build(a.row, a.seed, dev)
    init_sha = P.tensor_sha(model.state_dict())
    model.train()
    start = 0
    last = out / "last.pt"
    if a.resume and last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        for o, s in zip(opts, ck["opts"]):
            o.load_state_dict(s)
        start = int(ck["step"])
    out.mkdir(parents=True, exist_ok=True)
    if start == 0:
        cfg = {"row": a.row, "seed": a.seed, "batch": batch, "steps": steps, "ckpt_steps": ckpts, "frames_per_item": ds.T, "items": len(ds),
               "trajectories": int(len(ds.used)), "max_traj": a.max_traj, "frames_seen": int(steps * batch * ds.T), "val_items": len(va),
               "recipe": ({"lr": PTC_LR, "wd": PTC_WD, "clip_norm": PTC_CLIP, "sched": "lh_common.lr_at step (warm-up 1 %, cosine)", "loss": "lh_common.lehami_loss",
                           "self_fed": P.CLIP - 6, "sigreg_weight": 0, "momentum_weight": C.MOMENTUM_WEIGHT}
                          if a.row == "ptc" else {"lr_predictor": DEQ_LR, "lr_action_encoder": DEQ_LR, "wd": "AdamW default 0.01", "sched": "none", "clip_norm": None,
                                                  "loss": "VWorldModel.forward z_loss", "dropout": M.DEQ_CORE["dropout"], "num_hist": P.HIST_DEQ}),
               "precision": "fp32", "parameters": sum(p.numel() for p in model.parameters()), "initial_weights_sha256": init_sha,
               "stats_sha256": P.sha256(P.STATS) if a.row == "ptc" else None, "cache": str(P.CACHE), "cache_index_sha256": P.sha256(P.CACHE / "train" / "index.npz"),
               "public_checkpoint_sha256": P.sha256(P.PUB / "checkpoints" / "model_latest.pth"),
               "code_sha256": {f: P.sha256(HERE / f) for f in ("pp_train.py", "pp_models.py", "pp_common.py")}
               | {"lh_common.py": P.sha256(LHP / "lh_common.py"), "vit.py": P.sha256(P.REPO / "models" / "vit.py")},
               "device": P.device_record(a.device), "host": socket.gethostname(), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        P.write_json(out / "config.json", cfg)
    it = iter(make_loader(ds, batch, a.seed, start, steps, a.workers, dev))
    if start:
        # after the iterator: making a DataLoader iterator draws once from the global generator (its base seed), as it did at step 0 of the first run
        torch.set_rng_state(ck["rng_cpu"])
        if dev.type == "cuda" and ck.get("rng_cuda") is not None:
            torch.cuda.set_rng_state(ck["rng_cuda"], dev)
    buf, t_log = [], time.time()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    def emit(rec):
        with open(out / "log.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")

    def save(path, obj):
        torch.save(obj, str(path) + ".tmp")
        os.replace(str(path) + ".tmp", path)

    for step in range(start, steps):
        data = prepare(a.row, next(it), dev, prop_enc, std)
        buf.append(step_fn(a.row, model, opts, prop_enc, data, step, steps))
        done = step + 1
        if done % a.log_every == 0 or done == steps:
            v = torch.stack(buf).mean(0).tolist()
            rec = {"kind": "train", "step": done, **dict(zip(LOG[a.row], v)), "sec_per_step": (time.time() - t_log) / len(buf),
                   "gpu_peak_gib": round(torch.cuda.max_memory_allocated(dev) / 1024 ** 3, 2) if dev.type == "cuda" else None}
            if a.row == "ptc":
                rec["lr"] = C.lr_at("step", done, steps, PTC_LR)
            buf, t_log = [], time.time()
            emit(rec)
            print(json.dumps(rec), flush=True)
            if not all(math.isfinite(x) for x in v):
                (out / "NONFINITE").write_text(f"non-finite loss in the {a.log_every} steps ending at step {done}\n")
                print(f"non-finite loss at step {done}", flush=True)
                return 2
        if a.val_every and done % a.val_every == 0 and done != steps:
            emit({"kind": "val", "step": done, **validate(a.row, model, prop_enc, std, va, batch, a.val_batches, dev)})
        if done in ckpts:
            save(out / f"weights_step{done}.pt", model.state_dict())
        if a.save_every and done % a.save_every == 0 and done != steps:
            save(last, {"model": model.state_dict(), "opts": [o.state_dict() for o in opts], "step": done, "rng_cpu": torch.get_rng_state(),
                        "rng_cuda": torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None})
    emit({"kind": "val", "step": steps, **validate(a.row, model, prop_enc, std, va, batch, a.val_batches, dev)})
    (out / "TRAIN_DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n")
    print("TRAIN_DONE", flush=True)
    return 0


def cmd_bench(a):
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    dev = torch.device(a.device)
    steps0, batch, _ = defaults(a.row)
    batch = a.batch or batch
    ds = Items(a.row, "train", a.max_traj)
    prop_enc = P.fixed_proprio_encoder(dev)
    std = Std(dev) if a.row == "ptc" else None
    model, opts = build(a.row, 12345, dev)
    model.train()
    sync = (lambda: torch.cuda.synchronize(dev)) if dev.type == "cuda" else (lambda: None)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    n = a.steps
    res = {"row": a.row, "batch": batch, "steps": n, "workers": a.workers, "device": P.device_record(a.device)}
    it = iter(make_loader(ds, batch, 0, 0, None, a.workers, dev))
    for _ in range(3):
        next(it)
    t0 = time.time()
    for _ in range(n):
        next(it)
    res["loader_batch_s"] = n / (time.time() - t0)
    it = iter(make_loader(ds, batch, 0, 0, None, a.workers, dev))
    for k in range(3):
        step_fn(a.row, model, opts, prop_enc, prepare(a.row, next(it), dev, prop_enc, std), k, steps0)
    sync()
    t0 = time.time()
    for k in range(n):
        v = step_fn(a.row, model, opts, prop_enc, prepare(a.row, next(it), dev, prop_enc, std), k, steps0)
    sync()
    res["real_step_s"] = n / (time.time() - t0)
    data = prepare(a.row, next(it), dev, prop_enc, std)
    t0 = time.time()
    for k in range(n):
        v = step_fn(a.row, model, opts, prop_enc, data, k, steps0)
    sync()
    res["cached_step_s"] = n / (time.time() - t0)
    res["peak_gib"] = torch.cuda.max_memory_allocated(dev) / 2 ** 30 if dev.type == "cuda" else None
    res["finite"] = bool(torch.isfinite(v).all())
    res["projected_hours"] = steps0 / res["real_step_s"] / 3600
    P.write_json(out, res)
    print(json.dumps(res), flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("train", "bench"):
        s = sub.add_parser(name)
        s.add_argument("--row", required=True, choices=("ptc", "deq"))
        s.add_argument("--out", required=True)
        s.add_argument("--device", default="cuda")
        s.add_argument("--workers", type=int, default=6)
        s.add_argument("--batch", type=int, default=0)
        s.add_argument("--max_traj", type=int, default=0)
        s.add_argument("--steps", type=int, default=0 if name == "train" else 500)
    t = sub.choices["train"]
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--resume", action="store_true")
    t.add_argument("--ckpt_steps", default="")
    t.add_argument("--log_every", type=int, default=200)
    t.add_argument("--val_every", type=int, default=5000)
    t.add_argument("--val_batches", type=int, default=20)
    t.add_argument("--save_every", type=int, default=5000)
    a = ap.parse_args(argv)
    return {"train": cmd_train, "bench": cmd_bench}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
