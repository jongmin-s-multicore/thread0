"""LC6-patch training of one arm and seed, the bench and the tier rule (design 3.5, 9; Engineer A1, A5-A9; Coder 2026-11-30). dino_wm env, GPU (CPU for tests).

Recipe (design 3.5): lh_common.lehami_loss unchanged (anchor model frames 0-3, self-fed T - 6 steps: 7 with clips of 13, 4 with clips of 10 (tier 4), momentum targets
p_interp_series, SIGReg weight 0: a sigreg that returns 0 is passed, design 13 (7)); AdamW lr 5e-5, weight decay 1e-3, one parameter group; lh_common.lr_at("step"):
warm-up 1 % then cosine, per optimizer step; gradient clip 1.0; fp32, no compile; 61,170 steps; weights at 53,014 / 55,053 / 57,092 / 59,131 / 61,170.
Data: the token cache (all9-lr training list, lc6p_common.CACHE): clips of T model frames at frameskip 5 starting at raw 0..4 of every episode (five clips per episode;
  tier 4's clips of 10 start at raw 0..19, twenty per episode, design 14, 5, so that their targets cover raw 20-54 as the clips of 13 do);
  the clip's tokens standardized on the device with the token_stats file (PT: (tok - token_mean) / token_std per dimension; PV: the mean token
  (lc6p_common.mean_token) standardized with mean_mean, mean_std). Actions (LC-fs's rule): the raw 6-d actions of all9_train.h5 (the episode found by split and video
  name), every raw row z-scored with the mean and std (torch, Bessel) of the non-NaN rows of that column, raw rows s + 5t .. s + 5t + 4 joined as "(n f) d -> n (f d)"
  for model step t = 0..T-2, step T-1 NaN, NaN -> 0 (train_lehami.prepare's rule). The NaN count of the action steps the loss uses (3 .. T-4) is logged and must be 0
  (design 14, 3 (b)); config.json records the cache-h5 action pairing check (design 14, 3 (a)).
  The clips are split train / validation by lh_common.split_clips(n, seed) and drawn by lh_common.StepBatchSampler(train, batch, seed): the six arms of a seed see the
  same batches in the same order (A5).
Bench (design 9, A8): N steps of PT-A on this card: (1) real step/s with the loader, (2) step/s of one batch kept on the device, (3) loader-only batch/s; the peak GPU
  memory; the projected hours of 61,170 steps. tier: the tiers (batch 24, 12, 8 with clips of 13; batch 8 with clips of 10) in order, the first with peak <= 22 GiB and
  projected hours <= the limit (24, Lab) is chosen and written to tier.json; none -> exit 3 (Lab is told). Throwaway weights; nothing else is written.
Outputs of train (never overwritten; --resume requires compatible config.json and last.pt): <out>/config.json, log.jsonl, weights_step<N>.pt, last.pt,
  TRAIN_DONE only after all target updates; NONFINITE and an exit on a non-finite loss. --c4 selects only PT-C with 13-frame clips, lazy-loads lc6p_c4,
  records its source/bank identities, and uses a separate PTC_C4_s<seed> default directory. C4-only --stop_after N checkpoints at completed update N without
  changing --steps, the total learning-rate schedule. Native mode retains the original model, loss, sampler, optimizer, FP32 and checkpoint weight format.
usage (cwd thread0-clothsize, env sourced):
  python results/lc6_patch/lc6p_train.py train --kind PT --arm A --seed 0 --batch 24 --clip 13 [--out DIR] [--resume]
  python results/lc6_patch/lc6p_train.py bench --batch 24 --clip 13 [--steps 100] --out bench.json
  python results/lc6_patch/lc6p_train.py tier --out tier.json [--limit_hours 24] [--steps 100]
  python results/lc6_patch/lc6p_train.py combine --tiers tier_s0.json tier_s1.json --out tier.json   (design 9: the larger tier number of the two cards)
"""
import argparse
import json
import math
import os
import random
import socket
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lc6p_common as P  # noqa: E402

LHP = P.ROOT / "results" / "lehami_phyworld"
sys.path.insert(0, str(LHP))
import torch  # noqa: E402

import lc6p_models as M  # noqa: E402
import lh_common as C  # noqa: E402

FS = 5
STARTS = {13: 5, 10: 20}          # clips of 13: starts raw 0-4; clips of 10 (tier 4): starts raw 0-19 (design 14, 5)
STEPS, CKPTS = 61170, (53014, 55053, 57092, 59131, 61170)
LR, WD, CLIP_NORM = 5e-5, 1e-3, 1.0
TIERS = ((24, 13), (12, 13), (8, 13), (8, 10))
MEM_MAX_GIB = 22.0
TRAIN_TMP = None


def zero_sigreg(z):
    return z.new_zeros(())


def action_table():
    """all9_train.h5 raw actions z-scored per row (the column's non-NaN rows, torch mean and Bessel std), (rows, 6) float32, and the record"""
    import h5py
    with h5py.File(P.TRAIN_H5, "r") as f:
        a = torch.from_numpy(f["action"][:]).float()
        off = f["ep_offset"][:]
    ok = ~torch.isnan(a).any(1)
    mean, std = a[ok].mean(0), a[ok].std(0)
    return ((a - mean) / std).numpy(), off, {"mean": mean.tolist(), "std": std.tolist(), "rows": int(ok.sum()), "file_sha256": P.sha256(P.TRAIN_H5)}


class Clips(torch.utils.data.Dataset):
    """(episode, start) clips of T model frames: tokens float16 (T, 196, 384), actions float32 (T, 30)"""

    def __init__(self, T):
        idx = json.load(open(P.CACHE / "index.json"))
        h5i = P.train_h5_index()
        self.T = T
        self.eps = idx["sets"]["train"]["episodes"]
        self.h5ep = [h5i[(e["split"], e["name"])] for e in self.eps]
        self.act, self.aoff, self.act_rec = action_table()
        self.clips = [(e, s) for e in range(len(self.eps)) for s in range(STARTS[T]) if s + FS * (T - 1) < self.eps[e]["n_obs"]]
        self._tok = None

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, i):
        if self._tok is None:
            self._tok = np.load(P.CACHE / "train_tokens.npy", mmap_mode="r")
        e, s = self.clips[i]
        ep = self.eps[e]
        rows = ep["offset"] + s + FS * np.arange(self.T)
        tok = torch.from_numpy(np.ascontiguousarray(self._tok[rows]))
        a0 = int(self.aoff[self.h5ep[e]]) + s
        raw = self.act[a0: a0 + FS * (self.T - 1)]
        act = torch.full((self.T, FS * raw.shape[1]), float("nan"))
        act[: self.T - 1] = torch.from_numpy(np.ascontiguousarray(raw)).reshape(self.T - 1, -1)
        return {"tok": tok, "action": act}


class Standardize:
    def __init__(self, kind, dev):
        s = P.load_stats()
        if kind == "PT":
            self.mu, self.sd = (torch.as_tensor(s[k], dtype=torch.float32, device=dev) for k in ("token_mean", "token_std"))
        else:
            self.mu, self.sd = (torch.as_tensor(s[k], dtype=torch.float32, device=dev) for k in ("mean_mean", "mean_std"))
        self.kind = kind

    def __call__(self, tok):
        """float16 (B, T, 196, 384) on the device -> standardized (B, T, n, 384) float32"""
        x = tok.float() if self.kind == "PT" else P.mean_token(tok)[..., None, :]
        return (x - self.mu) / self.sd


def prepare(batch, dev, std, nan_acc=None):
    """standardized tokens and the actions (NaN -> 0); nan_acc (a device tensor) adds the NaN count of the action steps lehami_loss uses (3 .. T - 4; design 14, 3 (b))"""
    x = std(batch["tok"].to(dev, non_blocking=True))
    a = batch["action"].to(dev, non_blocking=True)
    if nan_acc is not None:
        nan_acc += torch.isnan(a[:, 3: a.shape[1] - 3]).sum()
    return x, torch.nan_to_num(a, 0.0)


def check_action_pairing(ds, tol_rel=1e-4, shift_factor=100.0):
    """design 14, 3 (a), the Engineer's tolerance (criteria file, addition 3): for every training-list episode and step, the cache's own actions (train_actions.npy,
    normalized with the index's action_mean / std) turned back to raw values against the h5 raw actions of the same episode (found by split and name): per dimension the
    largest |difference| must be <= tol_rel x std; the same against the h5 rows shifted by one frame must be >= shift_factor x that bound in every dimension"""
    import h5py
    idx = json.load(open(P.CACHE / "index.json"))
    acts = np.load(P.CACHE / "train_actions.npy")
    mean, std = np.array(idx["action_mean"]), np.array(idx["action_std"])
    worst, worst_shift, rows = np.zeros(len(std)), np.full(len(std), np.inf), 0
    with h5py.File(P.TRAIN_H5, "r") as f:
        h5a = f["action"][:]
    for e, ep in enumerate(ds.eps):
        ca = acts[ep["a_offset"]: ep["a_offset"] + ep["n_act"]] * std + mean
        h0 = int(ds.aoff[ds.h5ep[e]])
        ra = h5a[h0: h0 + ep["n_act"]]
        worst = np.maximum(worst, np.nanmax(np.abs(ca - ra), 0))
        sh = h5a[h0 + 1: h0 + 1 + ep["n_act"] - 1]
        worst_shift = np.minimum(worst_shift, np.nanmax(np.abs(ca[: len(sh)] - sh), 0))
        rows += len(ca)
    bound = tol_rel * std
    return {"episodes": len(ds.eps), "rows": rows, "max_abs_per_dim": worst.tolist(), "bound_per_dim": bound.tolist(), "shifted_min_over_episodes_per_dim": worst_shift.tolist(),
            "passed": bool((worst <= bound).all() and (worst_shift >= shift_factor * bound).all()),
            "rule": f"max |cache raw - h5 raw| <= {tol_rel} x std per dimension; shifted by one frame >= {shift_factor} x that bound (Engineer, addition 3)"}


def ram_record():
    """Engineer A9: the host's MemAvailable and Shmem (/proc/meminfo, GiB) and the RssShmem of this process and its DataLoader workers (GiB)"""
    def kib(path, key):
        try:
            for line in open(path):
                if line.startswith(key + ":"):
                    return int(line.split()[1])
        except OSError:
            pass
        return 0

    def tree(pid):
        out = [pid]
        try:
            for t in os.listdir(f"/proc/{pid}/task"):
                for c in open(f"/proc/{pid}/task/{t}/children").read().split():
                    out += tree(int(c))
        except OSError:
            pass
        return out
    g = 1024 ** 2
    return {"mem_available_gib": round(kib("/proc/meminfo", "MemAvailable") / g, 2), "shmem_gib": round(kib("/proc/meminfo", "Shmem") / g, 2),
            "rss_shmem_gib": round(sum(kib(f"/proc/{p}/status", "RssShmem") for p in tree(os.getpid())) / g, 2)}


def make_loader(ds, idx, batch, seed, start=0, steps=None, workers=6, dev=None):
    sampler = C.StepBatchSampler(idx, batch, seed, start, steps)
    kw = dict(batch_sampler=sampler, num_workers=workers, pin_memory=dev is not None and dev.type == "cuda")
    if workers > 0:
        kw.update(persistent_workers=True, prefetch_factor=3)
    return torch.utils.data.DataLoader(ds, **kw)


def c4_mode(cfg):
    """C4 is explicit, never inferred from arm C, filenames, or checkpoint keys."""
    mode = cfg.get("c4", False)
    if not isinstance(mode, bool):
        raise SystemExit("config c4 must be a boolean")
    if mode and (cfg.get("kind"), cfg.get("arm"), cfg.get("clip")) != ("PT", "C", 13):
        raise SystemExit("C4 requires kind=PT, arm=C, clip=13")
    if not mode and any(k in cfg for k in ("c4_source", "c4_bank")):
        raise SystemExit("C4 metadata requires explicit c4=true")
    return mode


def training_data(cfg):
    """Native clip/split order; the bank sees full validation before smoke truncation."""
    ds = Clips(cfg["clip"])
    tr, full_va = C.split_clips(len(ds), cfg["seed"])
    va = full_va
    if cfg["max_clips"]:
        tr = tr[: cfg["max_clips"]]
        va = va[: max(2 * cfg["batch"], cfg["max_clips"] // 9)]
    return ds, tr, va, full_va


def training_inputs(ds, *, include_episode_mapping=False):
    inputs = {"action": ds.act_rec, "stats_sha256": P.sha256(P.STATS), "cache_index_sha256": P.sha256(P.CACHE / "index.json")}
    if include_episode_mapping:
        inputs["train_action_mapping_sha256"] = P.sha256(P.TRAIN_JSON)
    return inputs


def training_code():
    return {f: P.sha256(Path(__file__).parent / f) for f in ("lc6p_train.py", "lc6p_models.py", "lc6p_common.py")} | {
        "lh_common.py": P.sha256(LHP / "lh_common.py"), "ham_flow.py": P.sha256(M.LEHAMI / "lehami" / "ham_flow.py"),
        "vit.py": P.sha256(M.REPO / "models" / "vit.py")}


def require_config(saved, current, keys):
    bad = [k for k in keys if k not in saved or json.dumps(saved[k], sort_keys=True, default=str) != json.dumps(current[k], sort_keys=True, default=str)]
    if bad:
        raise SystemExit(f"run config mismatch: {', '.join(sorted(bad))}")


def open_saved_c4_bank(cfg):
    """Reconstruct only from saved training inputs, including the untruncated val split."""
    if not c4_mode(cfg):
        raise SystemExit("a saved C4 config is required")
    import lc6p_c4
    require_config(cfg, {"c4_source": lc6p_c4.source_identity(), "code_sha256": training_code()}, ("c4_source", "code_sha256"))
    ds, tr, va, full_va = training_data(cfg)
    current = training_inputs(ds, include_episode_mapping=True) | {"clips": len(ds), "train_clips": len(tr), "val_clips": len(va)}
    require_config(cfg, current, current)
    bank = lc6p_c4.open_bank(sys.modules[__name__], ds, tr, full_va)
    require_config(cfg, {"c4_bank": bank.identity}, ("c4_bank",))
    return bank


def check_c4_checkpoint(ck, cfg, step=None):
    """Authenticate explicit mode, exact saved config, bank/source and completed update before restoring tensors."""
    if not isinstance(ck, dict) or ck.get("c4") is not True:
        raise SystemExit("C4 requires an explicitly marked C4 checkpoint, not historical native C weights")
    require_config(ck, {"config": cfg, "c4_source": cfg["c4_source"], "c4_bank": cfg["c4_bank"]}, ("config", "c4_source", "c4_bank"))
    done = ck.get("step")
    if not isinstance(done, int) or not 0 <= done <= cfg["steps"] or (step is not None and done != step):
        raise SystemExit("C4 checkpoint completed step mismatch")


def loss_fn(model, x, act, bank=None):
    """Dimensionless standardized q/p targets, model frame t = raw frame 5t; commands are normalized packed raw rows.

    C4 owns its chart equations. This dispatch adds no world-frame m/m/s/N/s or OpenCV camera inputs and exposes no future labels to inference.
    """
    if bank is not None:
        import lc6p_c4
        return lc6p_c4.loss(sys.modules[__name__], model, x, act, bank)
    return C.lehami_loss(model, zero_sigreg, x, act, encode=lambda f: f)


def step_fn(model, opt, x, act, bank=None):
    out = loss_fn(model, x, act, bank)
    opt.zero_grad(set_to_none=True)
    out["loss"].backward()
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
    opt.step()
    return torch.stack([out[k].detach().float() for k in C.LOG_KEYS] + [gn.detach().float()])


def bench(batch, T, n, dev, workers, kind="PT", arm="A"):
    """AGENTS.md 3.4 / design 9: (1) real step/s, (2) one batch on the device, (3) the loader alone; the peak memory; throwaway weights (seed 12345)"""
    ds = Clips(T)
    tr, _ = C.split_clips(len(ds), 0)
    std = Standardize(kind, dev)
    model = M.build(kind, arm, 12345).to(dev)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    res = {"kind": kind, "arm": arm, "batch": batch, "clip": T, "self_fed": T - 6, "steps": n, "workers": workers, "device": P.FC.device_record(str(dev))}
    it = iter(make_loader(ds, tr, batch, 0, workers=workers, dev=dev))
    for _ in range(3):
        next(it)
    t0 = time.time()
    for _ in range(n):
        next(it)
    res["loader_batch_s"] = n / (time.time() - t0)
    it = iter(make_loader(ds, tr, batch, 0, workers=workers, dev=dev))
    sync = (lambda: torch.cuda.synchronize(dev)) if dev.type == "cuda" else (lambda: None)
    for _ in range(3):
        step_fn(model, opt, *prepare(next(it), dev, std))
    sync()
    t0 = time.time()
    for _ in range(n):
        v = step_fn(model, opt, *prepare(next(it), dev, std))
    sync()
    res["real_step_s"] = n / (time.time() - t0)
    x, act = prepare(next(it), dev, std)
    t0 = time.time()
    for _ in range(n):
        v = step_fn(model, opt, x, act)
    sync()
    res["cached_step_s"] = n / (time.time() - t0)
    res["peak_gib"] = torch.cuda.max_memory_allocated(dev) / 2 ** 30 if dev.type == "cuda" else None
    res["finite"] = bool(torch.isfinite(v).all())
    res["projected_hours"] = STEPS / res["real_step_s"] / 3600
    return res


def cmd_bench(a):
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    res = bench(a.batch, a.clip, a.steps, torch.device(a.device), a.workers)
    P.write_json(out, res)
    print(json.dumps(res), flush=True)
    return 0


def cmd_combine(a):
    """design 9: the two cards' tier files -> one tier for all twelve runs, the larger tier number; a card without a fitting tier -> exit 3, nothing chosen"""
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    cards = [json.load(open(f)) for f in a.tiers]
    picks = [c["chosen"] for c in cards]
    chosen = None if any(p is None for p in picks) else dict(max(picks, key=lambda p: p["tier"]))
    P.write_json(out, {"rule": "the larger tier number of the cards' tiers (design 9); none if a card has no fitting tier", "cards": dict(zip(a.tiers, picks)),
                       "chosen": chosen})
    print(json.dumps({"chosen": chosen}), flush=True)
    return 0 if chosen else 3


def cmd_tier(a):
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    dev = torch.device(a.device)
    rec = {"rule": f"first tier with peak <= {MEM_MAX_GIB} GiB and PT-A projected hours <= {a.limit_hours} (design 9, Lab's limit)", "tiers": []}
    chosen = None
    for k, (b, T) in enumerate(TIERS, 1):
        try:
            r = bench(b, T, a.steps, dev, a.workers)
        except torch.cuda.OutOfMemoryError as e:
            r = {"batch": b, "clip": T, "error": "CUDA out of memory", "detail": str(e)[:200]}
            torch.cuda.empty_cache()
        r["tier"] = k
        r["fits"] = bool(r.get("peak_gib") is not None and r["peak_gib"] <= MEM_MAX_GIB and r["projected_hours"] <= a.limit_hours) if "error" not in r else False
        rec["tiers"].append(r)
        print(json.dumps(r), flush=True)
        if r["fits"]:
            chosen = {"tier": k, "batch": b, "clip": T, "self_fed": T - 6}
            break
    rec["chosen"] = chosen
    P.write_json(out, rec)
    return 0 if chosen else 3


def cmd_train(a, *, on_admitted=None):
    use_c4 = getattr(a, "c4", False)
    stop_after = getattr(a, "stop_after", None)
    c4_mode({"c4": use_c4, "kind": a.kind, "arm": a.arm, "clip": a.clip})
    if stop_after is not None and (not use_c4 or not 0 < stop_after < a.steps):
        raise SystemExit("--stop_after requires --c4 and 0 < N < --steps (an absolute completed-update boundary)")
    dev = torch.device(a.device)
    name = f"{a.kind}{a.arm}{'_C4' if use_c4 else ''}_s{a.seed}"
    out = Path(a.out or P.ROOT / "train_runs" / "lc6_patch" / name)
    last = out / "last.pt"
    if (out / "TRAIN_DONE").exists():
        raise SystemExit(f"{out} is done")
    saved_cfg = None
    steps = a.steps
    ckpts = sorted({int(x) for x in a.ckpt_steps.split(",") if x} | {steps})
    requested = {"kind": a.kind, "arm": a.arm, "seed": a.seed, "batch": a.batch, "clip": a.clip, "steps": steps,
                 "ckpt_steps": ckpts, "max_clips": a.max_clips}
    if use_c4:
        requested |= {"c4": True, "loop": {k: getattr(a, k) for k in ("log_every", "val_every", "val_batches", "save_every", "workers")}}
    if a.resume:
        if not last.is_file() or not (out / "config.json").is_file():
            raise SystemExit("--resume requires both config.json and last.pt; weights-only is not a resume")
        saved_cfg = json.load(open(out / "config.json"))
        if c4_mode(saved_cfg) != use_c4:
            raise SystemExit("--c4 mode differs from saved config (historical native C is not a C4 candidate)")
        require_config(saved_cfg, requested, requested)
    elif (out / "config.json").exists():
        raise SystemExit(f"{out} has a config.json: use --resume or another --out")
    ds, tr, va, full_va = training_data(requested)
    inputs = training_inputs(ds, include_episode_mapping=use_c4)
    code = training_code()
    if saved_cfg is not None:
        require_config(saved_cfg, inputs, inputs)
    bank = None
    if use_c4:
        import lc6p_c4
        random.seed(a.seed)
        np.random.seed(a.seed % (2 ** 32))
        source = lc6p_c4.source_identity()
        if saved_cfg is not None:
            require_config(saved_cfg, {"c4_source": source, "code_sha256": code}, ("c4_source", "code_sha256"))
        bank = lc6p_c4.open_bank(sys.modules[__name__], ds, tr, full_va)
        requested |= {"c4_source": source, "c4_bank": bank.identity}
        if saved_cfg is not None:
            require_config(saved_cfg, requested, ("c4_source", "c4_bank"))
    std = Standardize(a.kind, dev)
    model = lc6p_c4.build(sys.modules[__name__], a.seed) if use_c4 else M.build(a.kind, a.arm, a.seed)
    shared_sha = C.tensors_sha256({k: v.reshape(-1) for k, v in model.shared_state().items()})
    cfg = requested | {
        "self_fed": a.clip - 6, "lr": LR, "wd": WD, "clip_norm": CLIP_NORM, "sched": "step (lh_common.lr_at)", "precision": "fp32",
        "sigreg_weight": 0, "momentum_weight": C.MOMENTUM_WEIGHT, "clips": len(ds), "train_clips": len(tr), "val_clips": len(va),
        "starts": STARTS[a.clip], "frameskip": FS,
        "action_pairing": check_action_pairing(ds) if (P.CACHE / "train_actions.npy").exists() else None,
        "parameters": sum(p.numel() for p in model.parameters()), "shared_tensors_sha256": shared_sha,
        **inputs, "code_sha256": code, "device": P.FC.device_record(a.device), "host": socket.gethostname(),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    # Match config.json's JSON types, including torch.__version__ (a str subclass unsafe for weights_only loading).
    cfg = json.loads(json.dumps(cfg, default=str))
    if saved_cfg is not None:
        ignored = {"device", "host", "started_utc"} | (set() if use_c4 else {"code_sha256"})
        require_config(saved_cfg, cfg, set(cfg) - ignored)
        cfg = saved_cfg
    model = model.to(dev)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    start, ck = 0, None
    if a.resume:
        ck = torch.load(last, map_location="cpu", weights_only=False)
        if use_c4:
            check_c4_checkpoint(ck, cfg)
        elif ck.get("c4", False):
            raise SystemExit("native training cannot restore a C4 checkpoint")
        elif "config" in ck and ck["config"] != cfg:
            raise SystemExit("last.pt config differs from config.json")
        start = int(ck["step"])
        if not 0 <= start < steps or (stop_after is not None and stop_after <= start):
            raise SystemExit("resume step must precede target/stop_after")
        if use_c4 and not all(k in ck for k in ("rng", "log_buffer", "action_nan_in_loss_steps")):
            raise SystemExit("C4 last.pt lacks deterministic continuation state")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
    out.mkdir(parents=True, exist_ok=True)
    if saved_cfg is None:
        P.write_json(out / "config.json", cfg)
    if on_admitted is not None:
        on_admitted()
    loader = make_loader(ds, tr, a.batch, a.seed, start, steps, a.workers, dev)
    it = iter(loader)
    buf, t_log = [], time.time()
    if use_c4 and ck is not None:
        # Iterator creation consumes a loader base seed; restore afterwards for workers=0 exact CPU continuation.
        rng = ck["rng"]
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"])
        if dev.type == "cuda" and rng["cuda"] is not None:
            torch.cuda.set_rng_state_all(rng["cuda"])
        buf = [v.to(dev) for v in ck["log_buffer"]]

    def emit(rec):
        with open(out / "log.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")

    def save(path, obj):
        tmp = str(path) + ".tmp"
        with open(tmp, "wb") as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)

    def endpoint(done):
        if not use_c4:
            return model.state_dict()
        return {"model": model.state_dict(), "step": done, "c4": True, "c4_source": cfg["c4_source"], "c4_bank": cfg["c4_bank"], "config": cfg}

    def continuation(done):
        state = {"model": model.state_dict(), "opt": opt.state_dict(), "step": done, "config": cfg, "c4": use_c4}
        if use_c4:
            state |= {"c4_source": cfg["c4_source"], "c4_bank": cfg["c4_bank"],
                      "rng": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
                              "cuda": torch.cuda.get_rng_state_all() if dev.type == "cuda" else None},
                      "log_buffer": [v.cpu() for v in buf], "action_nan_in_loss_steps": int(nan_acc)}
        return state

    nan_acc = torch.tensor(ck["action_nan_in_loss_steps"] if use_c4 and ck is not None else 0, device=dev, dtype=torch.long)
    for step in range(start, steps):
        for g in opt.param_groups:
            g["lr"] = C.lr_at("step", step, steps, LR)
        x, act = prepare(next(it), dev, std, nan_acc)
        buf.append(step_fn(model, opt, x, act, bank))
        done = step + 1
        if done % a.log_every == 0 or done == steps:
            v = torch.stack(buf).mean(0).tolist()
            rec = {"kind": "train", "step": done, "lr": C.lr_at("step", done, steps, LR), **dict(zip(C.LOG_KEYS + ("grad_norm",), v)),
                   "sec_per_step": (time.time() - t_log) / len(buf), "action_nan_in_loss_steps": int(nan_acc), **ram_record(),
                   "gpu_peak_gib": round(torch.cuda.max_memory_allocated(dev) / 1024 ** 3, 2) if dev.type == "cuda" else None}
            nan_acc.zero_()
            buf, t_log = [], time.time()
            emit(rec)
            print(json.dumps(rec), flush=True)
            if rec["action_nan_in_loss_steps"]:
                (out / "ACTION_NAN").write_text(f"NaN in the actions of the loss steps before step {done}\n")
                raise SystemExit(f"NaN action in the loss steps at step {done}")
            if not all(math.isfinite(x_) for x_ in v):
                (out / "NONFINITE").write_text(f"non-finite loss in the {a.log_every} steps ending at step {done}\n")
                raise SystemExit(f"non-finite loss at step {done}")
        if a.val_every and done % a.val_every == 0 and done != steps:
            emit({"kind": "val", "step": done, **validate(model, ds, va, a, dev, std, bank)})
        if done in ckpts:
            save(out / f"weights_step{done}.pt", endpoint(done))
        if (a.save_every and done % a.save_every == 0 and done != steps) or done == stop_after:
            save(last, continuation(done))
        if done == stop_after:
            print(f"TRAIN_STOPPED step={done} target={steps}", flush=True)
            return 0
    emit({"kind": "val", "step": steps, **validate(model, ds, va, a, dev, std, bank)})
    if use_c4:
        save(last, continuation(steps))
    (out / "TRAIN_DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n")
    print("TRAIN_DONE", flush=True)
    return 0


@torch.no_grad()
def validate(model, ds, va, a, dev, std, bank=None):
    model.eval()
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, va[: a.val_batches * a.batch]), batch_size=a.batch, shuffle=False, drop_last=True,
                                         num_workers=min(4, a.workers))
    acc = []
    for batch in loader:
        x, act = prepare(batch, dev, std)
        out = loss_fn(model, x, act, bank)   # the native flow enables grad for dV/dq itself
        acc.append(torch.stack([out[k].detach().float() for k in C.LOG_KEYS]))
    model.train()
    return dict(zip(C.LOG_KEYS, torch.stack(acc).mean(0).tolist())) if acc else {"batches": 0}


def main(argv=None, *, on_admitted=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--kind", required=True, choices=("PT", "PV"))
    t.add_argument("--arm", required=True, choices=M.ARMS)
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--batch", type=int, required=True)
    t.add_argument("--clip", type=int, required=True, choices=(13, 10))
    t.add_argument("--steps", type=int, default=STEPS)
    t.add_argument("--ckpt_steps", default=",".join(map(str, CKPTS)))
    t.add_argument("--out", default=None)
    t.add_argument("--resume", action="store_true")
    t.add_argument("--c4", action="store_true", help="explicit C4 candidate (only PT-C, clip 13); native mode stays unchanged")
    t.add_argument("--stop_after", type=int, default=None, help="C4 only: checkpoint and stop at update N < --steps without marking TRAIN_DONE")
    t.add_argument("--device", default="cuda")
    t.add_argument("--workers", type=int, default=6)
    t.add_argument("--log_every", type=int, default=200)
    t.add_argument("--val_every", type=int, default=5000)
    t.add_argument("--val_batches", type=int, default=50)
    t.add_argument("--save_every", type=int, default=5000)
    t.add_argument("--max_clips", type=int, default=0)
    b = sub.add_parser("bench")
    b.add_argument("--batch", type=int, required=True)
    b.add_argument("--clip", type=int, required=True, choices=(13, 10))
    b.add_argument("--steps", type=int, default=100)
    b.add_argument("--out", required=True)
    b.add_argument("--device", default="cuda")
    b.add_argument("--workers", type=int, default=6)
    r = sub.add_parser("tier")
    r.add_argument("--out", required=True)
    r.add_argument("--limit_hours", type=float, default=24.0)
    r.add_argument("--steps", type=int, default=100)
    r.add_argument("--device", default="cuda")
    r.add_argument("--workers", type=int, default=6)
    m = sub.add_parser("combine")
    m.add_argument("--tiers", nargs="+", required=True)
    m.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "train":
        return cmd_train(a, on_admitted=on_admitted)
    return {"bench": cmd_bench, "tier": cmd_tier, "combine": cmd_combine}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
