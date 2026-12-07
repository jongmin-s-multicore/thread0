"""FT2: the cloth_sim trainer of the fixed context token design (design 6, 7, 13; Engineer's criteria results/lab/shared/engineer/20261127_fixed_token.md FT2; Coder 2026-11-27).

A new file. The recipe is that of all9-lr (thread0-clothsize/repro/colab/predictor_multi_lr.py, sha256 0cfb332a92577bac..., run with the command of
runs/lab/size_law/train/place_all9lr_s1.json): batch 24, 30 epochs of 4,125 optimizer steps (123,750 steps), AdamW predictor 5e-5 and AdamW of the action and
proprio encoders 5e-4, both x 0.1 once at the start of epoch 16, TF32 and bf16 autocast, the training list of all9-lr (3,781 episodes: 421 of ind_train,
420 of each of the eight other sizes; read from that run's split file), the action statistics of ind_train, the batch order a permutation of all windows
continued over the epochs (torch.Generator seeded with the seed), torch.manual_seed(seed) right before the model is built, torch.cuda.manual_seed(seed) after.
What is new (design 6): the model of ft_model.py (width 468, token or constant), the context encoder in the predictor's optimizer (its learning rate is the
predictor's), the loss (teacher forcing or rollout K), the context draw, the token cache on disk, micro-batches, bench, resume.

Windows (model step = 5 frames, n_obs 65 frames and 64 actions per episode):
  tf       predictor_long.slices with 2 frames: start s = 0..T-10 (T = number of actions): frames s, s+5, action groups s..s+4 and s+5..s+9 (55 per episode)
  rollout  start s with s + 5K <= n_obs - 1 and s + 5K <= T: frames s, s+5, ..., s+5K and action groups of the steps 0..K-1 (the last group is zeros: its channels
           are outside the loss); 25 per episode with K = 8
Context (token arms; 6.2): for every sample another episode of the SAME size split of the training list (uniform over the others) and a start c uniform in
  0..min(n_obs - 11, T - 15): frames c, c+5, c+10 with their action groups. Drawn with a second generator (seed, 1) for EVERY arm (also the no-token arms, which do not
  read the frames), so the batch order and the context draws of a seed are the same in the four arms. Validation: the context of valid episode i is episode i+1
  (the last: the first) of the valid list, frames 0, 5, 10.
Token cache (13.1): float16 memmap files of the DINOv2 patch tokens (predictor_long.encode_all: dataset transform, Resize(196), dinov2_vits14 x_norm_patchtokens,
  .half()), made once by the `cache` command; batches are read from it by DataLoader workers and moved to the GPU (pin_memory, non_blocking).

Commands (cwd anywhere; FT_* environment variables in ft_common.py set the paths):
  python train_cloth.py cache <cache dir> [--workers 8] [--device cuda] [--max_episodes N]
  python train_cloth.py list <out json>                       the training list (all9-lr's) with the counts per size and the sha256 of the list (V-data)
  python train_cloth.py bench <cache dir> --arm C2 [--K 8] [--steps 100] [--micro 1] --out bench.json
         the three speeds (AGENTS.md 3.4): real step/s with the loader, step/s of one batch kept on the GPU, loader-only batch/s; GPU memory peak, RAM; the hours of
         the whole run; throwaway weights (seed 12345); it exits after writing the json
  python train_cloth.py train <cache dir> <out dir> --arm C2 --seed 1 [--K 8] [--micro 1] [--workers 6] [--resume] [--save_epochs 26,27,28,29,30]
Outputs of train (<out>/ft_<arm>_s<seed>*): _config.json (arm, seed, K, recipe, list sha256, cache index sha256, device record, code sha256, command), .jsonl
(one record per epoch: learning rates, sampled training loss, speed; validation every 5 epochs and at the saved epochs), _ep<N>.pt (weights), _state.pt
(for --resume: weights, optimizers, generators, position, epoch), TRAIN_DONE_<arm>_s<seed>.
Test hooks: --max_episodes N (the first N episodes of every split), --epoch_steps S (S steps per epoch instead of 4,125), --epochs E (instead of 30), --lr_drop_epoch.
"""
import argparse
import itertools
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ft_common as FC  # noqa: E402

FC.use_repo(FC.REPO_CLOTH)
import ft_model as M  # noqa: E402

B, EPOCH_STEPS, EPOCHS, LR_DROP_EPOCH, LR_DROP = 24, 4125, 30, 16, 0.1
F_SKIP = 5
SAVE_EPOCHS = (26, 27, 28, 29, 30)


def size_of(split):
    return split.split("_")[0]          # ind_train -> ind, a026_train -> a026


def load_cfg():
    from omegaconf import OmegaConf
    S = torch.load(FC.CLOTH_SLIM, map_location="cpu", weights_only=False)
    return S, OmegaConf.create(S["cfg"])


def make_dataset(cfg, split, stats=None):
    from datasets.acwm_phys_dset import ACWMPhysDataset
    import hydra
    ds = cfg.env.dataset
    tf = hydra.utils.instantiate(ds.transform)
    kw = dict(normalize_action=cfg.normalize_action, action_dims=list(ds.action_dims), action_format=ds.action_format)
    root = os.path.join(FC.DATA, "cloth_sim")
    return ACWMPhysDataset(root, split, transform=tf, action_stats=stats, **kw)


def training_list(path=FC.ALL9LR_SPLIT):
    """[(split, episode name)] of all9-lr: the base split's training episodes (ind_train) then the extra splits in the file's order"""
    s = json.load(open(path))
    out = [("ind_train", n) for n in s["base_train"]["train"]]
    for xs, r in s["splits"].items():
        out += [(xs, n) for n in r["train"]]
    return out


def list_record(lst):
    import hashlib
    h = hashlib.sha256("\n".join(f"{a}/{b}" for a, b in lst).encode()).hexdigest()
    per = {}
    for a, _ in lst:
        per[a] = per.get(a, 0) + 1
    return {"n": len(lst), "per_split": per, "sha256": h, "source": FC.ALL9LR_SPLIT}


# ------------------------------------------------------------------------------------------------ token cache
def cmd_cache(a):
    import hydra
    from torchvision import transforms
    FC.use_repo(FC.REPO_CLOTH)
    from predictor_long import Frames
    S, cfg = load_cfg()
    base = make_dataset(cfg, "ind_train")
    assert torch.allclose(base.action_mean, S["action_mean"]) and torch.allclose(base.action_std, S["action_std"]), "action statistics differ from the slim's"
    stats = (base.action_mean, base.action_std)
    sets = {"train": training_list(), "valid": [("ind_train", n) for n in S["val_names"]]}
    os.makedirs(a.cache, exist_ok=True)
    dev = torch.device(a.device)
    encoder = hydra.utils.instantiate(cfg.encoder).to(dev).eval()
    resize = transforms.Resize(cfg.img_size // 16 * encoder.patch_size)
    dsets = {}
    index = {"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "device": FC.device_record(a.device), "sets": {},
             "action_mean": base.action_mean.tolist(), "action_std": base.action_std.tolist(), "train_list": list_record(sets["train"])}
    for name, lst in sets.items():
        if a.max_episodes:
            keep, cnt = [], {}
            for sp, n in lst:
                if cnt.get(sp, 0) < a.max_episodes:
                    keep.append((sp, n)); cnt[sp] = cnt.get(sp, 0) + 1
            lst = keep
        eps = []
        for sp, n in lst:
            if sp not in dsets:
                dsets[sp] = make_dataset(cfg, sp, stats)
            d = dsets[sp]
            eps.append((d, d.video_names.index(n)))
        n_obs = [int(d.n_obs[i]) for d, i in eps]
        offs = np.concatenate([[0], np.cumsum(n_obs)[:-1]]).astype(np.int64)
        total = int(sum(n_obs))
        mm = np.lib.format.open_memmap(os.path.join(a.cache, f"{name}_tokens.npy"), mode="w+", dtype=np.float16, shape=(total, M.N_PATCH, M.VIS))
        acts = [d.actions[i].numpy().astype(np.float32) for d, i in eps]
        a_offs = np.concatenate([[0], np.cumsum([len(x) for x in acts])[:-1]]).astype(np.int64)
        np.save(os.path.join(a.cache, f"{name}_actions.npy"), np.concatenate(acts))
        loader = torch.utils.data.DataLoader(Frames(eps), batch_size=None, shuffle=False, num_workers=a.workers)
        t0 = time.time()
        with torch.no_grad():
            for k, vis in loader:
                z = torch.cat([encoder(resize(vis[s : s + 256].to(dev))) for s in range(0, len(vis), 256)]).half()
                mm[offs[k] : offs[k] + len(z)] = z.cpu().numpy()
                if k % 500 == 0:
                    print(f"  {name}: {k}/{len(eps)} episodes {time.time() - t0:.0f}s", flush=True)
        mm.flush()
        del mm
        index["sets"][name] = {"episodes": [{"split": sp, "size": size_of(sp), "name": n, "offset": int(o), "n_obs": int(no), "a_offset": int(ao), "n_act": int(len(x))}
                                            for (sp, n), o, no, ao, x in zip(lst, offs, n_obs, a_offs, acts)], "frames": total}
        print(f"{name}: {len(eps)} episodes, {total} frames, {total * M.N_PATCH * M.VIS * 2 / 2**30:.1f} GiB", flush=True)
    FC.write_json_atomic(index, os.path.join(a.cache, "index.json"))
    open(os.path.join(a.cache, "CACHE_DONE"), "w").write(time.strftime("%Y-%m-%dT%H:%M:%SZ\n", time.gmtime()))
    print("cache done", a.cache, flush=True)


class Cache:
    """the token cache of one set: memmap tokens (frames, 196, 384) float16, actions (all, A) float32, the episodes"""

    def __init__(self, cache, name):
        self.dir, self.name = cache, name
        idx = json.load(open(os.path.join(cache, "index.json")))
        self.eps = idx["sets"][name]["episodes"]
        self.acts = np.load(os.path.join(cache, f"{name}_actions.npy"))
        self.A = self.acts.shape[1] * F_SKIP
        self._tok = None

    @property
    def tok(self):
        if self._tok is None:  # opened lazily: once per DataLoader worker
            self._tok = np.load(os.path.join(self.dir, f"{self.name}_tokens.npy"), mmap_mode="r")
        return self._tok

    def __getstate__(self):
        d = dict(self.__dict__)
        d["_tok"] = None
        return d


def windows(cache, kind, K):
    """(n, 2) int64: (episode, start) of every window of the set"""
    out = []
    for e, ep in enumerate(cache.eps):
        T, n_obs = ep["n_act"], ep["n_obs"]
        if kind == "tf":
            last = T - 2 * F_SKIP                      # predictor_long.slices, 2 frames: T - num_frames * f + 1 starts
        else:
            last = min(n_obs - 1 - F_SKIP * K, T - F_SKIP * K)
        out += [(e, s) for s in range(0, last + 1)]
    return torch.tensor(out, dtype=torch.int64)


def ctx_max(ep):
    return min(ep["n_obs"] - 1 - 2 * F_SKIP, ep["n_act"] - 3 * F_SKIP)


def groups(cache):
    """{size: [episode indices]} of a set"""
    g = {}
    for e, ep in enumerate(cache.eps):
        g.setdefault(ep["size"], []).append(e)
    return g


def draw_context(cache, grp, ep_idx, u):
    """the context (episode, start) of samples of the episodes ep_idx from uniform integers u (n, 2): another episode of the same size, a start in 0..ctx_max"""
    out = np.empty((len(ep_idx), 2), np.int64)
    for j, (e, (u0, u1)) in enumerate(zip(ep_idx.tolist(), u.tolist())):
        g = grp[cache.eps[e]["size"]]
        pos = g.index(e)
        r = u0 % (len(g) - 1)
        e2 = g[r if r < pos else r + 1]
        out[j] = (e2, u1 % (ctx_max(cache.eps[e2]) + 1))
    return out


def frames_of(cache, e, s, n, K=None):
    """global frame indices and action rows of n model frames from start s of episode e: frames s + 5k; the action group of frame k is rows s+5k..s+5k+4 (zeros past the end)"""
    ep = cache.eps[e]
    fr = ep["offset"] + s + F_SKIP * np.arange(n)
    return fr, [(ep["a_offset"] + s + F_SKIP * k, s + F_SKIP * k + F_SKIP <= ep["n_act"]) for k in range(n)]


def gather_actions(cache, rows):
    out = np.zeros((len(rows), cache.A), np.float32)
    for j, (r0, ok) in enumerate(rows):
        if ok:
            out[j] = cache.acts[r0 : r0 + F_SKIP].reshape(-1)
    return out


class Batches(torch.utils.data.Dataset):
    """item j = batch j of a plan: (vis f16 (b, n, 196, 384), act (b, n, A), ctx vis f16 (b, 3, 196, 384) or empty, ctx act (b, 3, A))"""

    def __init__(self, cache, win, plan_idx, plan_ctx, n_frames, with_ctx):
        self.c, self.win, self.idx, self.ctx, self.n, self.with_ctx = cache, win, plan_idx, plan_ctx, n_frames, with_ctx

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, j):
        c = self.c
        fr, rows = [], []
        for w in self.idx[j].tolist():
            e, s = self.win[w].tolist()
            f_, r_ = frames_of(c, e, s, self.n)
            fr.append(f_); rows += r_
        fr = np.concatenate(fr)
        vis = torch.from_numpy(np.ascontiguousarray(c.tok[fr])).view(len(self.idx[j]), self.n, M.N_PATCH, M.VIS)
        act = torch.from_numpy(gather_actions(c, rows)).view(len(self.idx[j]), self.n, -1)
        if not self.with_ctx:
            return vis, act, torch.empty(0), torch.empty(0)
        cf, cr = [], []
        for e2, c0 in self.ctx[j].tolist():
            f_, r_ = frames_of(c, e2, c0, M.N_CTX)
            cf.append(f_); cr += r_
        cf = np.concatenate(cf)
        cvis = torch.from_numpy(np.ascontiguousarray(c.tok[cf])).view(len(self.idx[j]), M.N_CTX, M.N_PATCH, M.VIS)
        cact = torch.from_numpy(gather_actions(c, cr)).view(len(self.idx[j]), M.N_CTX, -1)
        return vis, act, cvis, cact


def valid_ctx(cache):
    """validation contexts: episode i -> (i + 1 mod n, start 0)"""
    n = len(cache.eps)
    return {e: ((e + 1) % n, 0) for e in range(n)}


# ------------------------------------------------------------------------------------------------ the run
class Run:
    def __init__(self, a, cache_dir, arm, seed, dev):
        data, self.use_token, self.loss_kind = M.ARMS[arm]
        assert data == "cloth", f"{arm} is not a cloth arm"
        self.a, self.arm, self.seed, self.dev = a, arm, seed, torch.device(dev)
        self.K = a.K if self.loss_kind == "rollout" else 1
        self.n_frames = self.K + 1 if self.loss_kind == "rollout" else 2
        self.S, self.cfg = load_cfg()
        self.train = Cache(cache_dir, "train")
        self.valid = Cache(cache_dir, "valid")
        self.win = windows(self.train, "tf" if self.loss_kind == "tf" else "rollout", self.K)
        self.grp = groups(self.train)
        self.amp = a.amp and self.dev.type == "cuda"
        if a.tf32 and self.dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

    def build(self, seed):
        torch.manual_seed(seed)  # the initial weights depend only on the seed (V-init); the shared parts are built first
        m = M.build(self.cfg.predictor, self.train.A, self.use_token, self.dev)
        op = torch.optim.AdamW(itertools.chain(m.predictor.parameters(), m.tok.parameters()), lr=self.cfg.training.predictor_lr)
        oa = torch.optim.AdamW(itertools.chain(m.action_encoder.parameters(), m.proprio_encoder.parameters()), lr=self.cfg.training.action_encoder_lr)
        return m, op, oa

    def plan(self, gen, gctx, state, steps):
        """the batches of `steps` steps: window indices (steps, B) continuing the permutation of state (perm, pos), and the contexts (steps, B, 2)"""
        n = len(self.win)
        idx = torch.full((steps, B), -1, dtype=torch.int64)   # -1: no sample (the short last batch of a permutation)
        for j in range(steps):
            if state["perm"] is None or state["pos"] >= n:      # predictor_multi_lr.py train_epoch: a new permutation when pos >= n, else the next slice
                state["perm"], state["pos"] = torch.randperm(n, generator=gen), 0
            got = state["perm"][state["pos"] : state["pos"] + B]  # at the end of a permutation the slice is short, as there
            state["pos"] += B
            idx[j, : len(got)] = got
        u = torch.randint(0, 2**62, (steps, B, 2), generator=gctx)
        ctx = np.zeros((steps, B, 2), np.int64)
        for j in range(steps):
            ok = idx[j] >= 0
            ep = self.win[idx[j][ok], 0]
            ctx[j][ok.numpy()] = draw_context(self.train, self.grp, ep, u[j][ok])
        return idx, ctx

    def loader(self, idx, ctx, workers):
        ds = Batches(self.train, self.win, [i[i >= 0] for i in idx], [c[(i >= 0).numpy()] for i, c in zip(idx, ctx)], self.n_frames, self.use_token)
        return torch.utils.data.DataLoader(ds, batch_size=None, shuffle=False, num_workers=workers, pin_memory=self.dev.type == "cuda",
                                           prefetch_factor=4 if workers else None)

    def loss(self, m, vis, act, cvis, cact):
        tok = m.token(len(vis), cvis, cact) if self.use_token else m.token(len(vis))
        if self.loss_kind == "tf":
            return m.tf_loss(vis, act, tok)
        L, V, _ = m.rollout_loss(vis, act, tok, self.K)
        return L, V

    def step(self, m, op, oa, batch, keep):
        vis, act, cvis, cact = [x.to(self.dev, non_blocking=True) for x in batch]
        vis = vis.float()
        cvis = cvis.float() if self.use_token else None
        cact = cact if self.use_token else None
        op.zero_grad(set_to_none=True); oa.zero_grad(set_to_none=True)
        b, micro = len(vis), self.a.micro
        assert B % micro == 0, f"batch {B} is not divisible into {micro} micro-batches"
        size, tot = (b + micro - 1) // micro, 0.0
        for s in range(0, b, size):  # micro-batches: the loss of each weighted by its share of the batch, one optimizer step (update count and learning rate unchanged)
            e = min(b, s + size)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
                L, V = self.loss(m, vis[s:e], act[s:e], None if cvis is None else cvis[s:e], None if cact is None else cact[s:e])
            (L * ((e - s) / b)).backward()
            tot = tot + V.detach() * ((e - s) / b)
        op.step(); oa.step()
        return tot if keep else None

    @torch.no_grad()
    def validate(self, m):
        """teacher-forcing one-step losses on every tf window of the valid set, and the rollout-K loss of the windows from start 0 (K = the run's K, 8 for tf arms)"""
        m.eval()
        c, out = self.valid, {}
        vctx = valid_ctx(c)
        for kind, K in (("tf", 1), ("rollout", self.a.K)):
            win = windows(c, kind, K)
            if kind == "rollout":
                win = win[win[:, 1] == 0]
            n_fr = 2 if kind == "tf" else K + 1
            tot, totv, n = 0.0, 0.0, 0
            for s0 in range(0, len(win), 128):
                w = win[s0 : s0 + 128]
                fr, rows, cf, cr = [], [], [], []
                for e, s in w.tolist():
                    f_, r_ = frames_of(c, e, s, n_fr); fr.append(f_); rows += r_
                    e2, c0 = vctx[e]
                    f_, r_ = frames_of(c, e2, c0, M.N_CTX); cf.append(f_); cr += r_
                vis = torch.from_numpy(np.ascontiguousarray(c.tok[np.concatenate(fr)])).view(len(w), n_fr, M.N_PATCH, M.VIS).to(self.dev).float()
                act = torch.from_numpy(gather_actions(c, rows)).view(len(w), n_fr, -1).to(self.dev)
                cvis = torch.from_numpy(np.ascontiguousarray(c.tok[np.concatenate(cf)])).view(len(w), M.N_CTX, M.N_PATCH, M.VIS).to(self.dev).float()
                cact = torch.from_numpy(gather_actions(c, cr)).view(len(w), M.N_CTX, -1).to(self.dev)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
                    tok = m.token(len(vis), cvis, cact) if self.use_token else m.token(len(vis))
                    if kind == "tf":
                        L, V = m.tf_loss(vis, act, tok)
                    else:
                        L, V, _ = m.rollout_loss(vis, act, tok, K)
                tot += float(L) * len(w); totv += float(V) * len(w); n += len(w)
            out[f"val_{kind}{K if kind == 'rollout' else ''}_z_loss"] = tot / n
            out[f"val_{kind}{K if kind == 'rollout' else ''}_z_visual_loss"] = totv / n
        m.train()
        return out


def config_record(R, a, cache_dir):
    from ft_model import sha256_of
    here = os.path.dirname(os.path.abspath(__file__))
    return {"arm": R.arm, "seed": R.seed, "data": "cloth", "token": R.use_token, "loss": R.loss_kind, "K": R.K, "micro_batches": a.micro,
            "recipe": {"batch": B, "epoch_steps": a.epoch_steps, "epochs": a.epochs, "steps": a.epoch_steps * a.epochs, "predictor_lr": float(R.cfg.training.predictor_lr),
                       "action_encoder_lr": float(R.cfg.training.action_encoder_lr), "context_encoder_lr": float(R.cfg.training.predictor_lr),
                       "lr_drop_epoch": a.lr_drop_epoch, "lr_drop_factor": LR_DROP, "tf32": bool(a.tf32), "bf16_autocast": bool(a.amp), "optimizer": "AdamW (PyTorch defaults otherwise)"},
            "windows": {"kind": "tf" if R.loss_kind == "tf" else "rollout", "n": int(len(R.win))}, "train_list": json.load(open(os.path.join(cache_dir, "index.json")))["train_list"],
            "cache": {"dir": os.path.abspath(cache_dir), "index_sha256": sha256_of(os.path.join(cache_dir, "index.json"))},
            "device_record": FC.device_record(R.dev), "code_sha256": {**M.code_record(FC.REPO_CLOTH), "train_cloth.py": sha256_of(os.path.join(here, "train_cloth.py")),
                                                                      "ft_common.py": sha256_of(os.path.join(here, "ft_common.py"))},
            "slim": {"path": FC.CLOTH_SLIM, "sha256": sha256_of(FC.CLOTH_SLIM)}, "command": " ".join(sys.argv)}


def lr_of(opt):
    return [g["lr"] for g in opt.param_groups]


def cmd_train(a):
    R = Run(a, a.cache, a.arm, a.seed, a.device)
    os.makedirs(a.out, exist_ok=True)
    name = f"ft_{a.arm}_s{a.seed}"
    state_path = os.path.join(a.out, f"{name}_state.pt")
    m, op, oa = R.build(a.seed)
    if R.dev.type == "cuda":
        torch.cuda.manual_seed(a.seed)  # dropout stream, as predictor_multi_lr.py
    gen, gctx = torch.Generator().manual_seed(a.seed), torch.Generator().manual_seed(a.seed * 1000 + 1)
    st, epoch0 = {"perm": None, "pos": 0}, 1
    if a.resume and os.path.exists(state_path):
        S = torch.load(state_path, map_location="cpu", weights_only=False)
        m.load_weights(S["weights"]); op.load_state_dict(S["op"]); oa.load_state_dict(S["oa"])
        gen.set_state(S["gen"]); gctx.set_state(S["gctx"]); st = S["plan_state"]; epoch0 = S["epoch"] + 1
        torch.set_rng_state(S["cpu_rng"])
        if R.dev.type == "cuda":
            torch.cuda.set_rng_state(S["cuda_rng"], R.dev)
        print(f"resumed after epoch {S['epoch']}", flush=True)
    else:
        FC.write_json_atomic(config_record(R, a, a.cache), os.path.join(a.out, f"{name}_config.json"))
    log = open(os.path.join(a.out, f"{name}.jsonl"), "a")

    def emit(rec):
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(json.dumps(rec)[:400], flush=True)

    m.train()
    if epoch0 == 1:
        emit({"model": name, "epoch": 0, **R.validate(m), "note": f"random initialization, seed {a.seed} on {R.dev}", **FC.device_record(R.dev)})
    t0 = time.time()
    for epoch in range(epoch0, a.epochs + 1):
        t_ep = time.time()
        if a.lr_drop_epoch and epoch == a.lr_drop_epoch:
            for opt in (op, oa):
                for g in opt.param_groups:
                    g["lr"] *= LR_DROP
            print(f"{name}: epoch {epoch}: learning rate x {LR_DROP}: predictor and context encoder {lr_of(op)}, action and proprio encoders {lr_of(oa)}", flush=True)
        idx, ctx = R.plan(gen, gctx, st, a.epoch_steps)
        sampled = []
        for j, batch in enumerate(R.loader(idx, ctx, a.workers)):
            v = R.step(m, op, oa, batch, j % 50 == 0)
            if v is not None:
                sampled.append(v)
        rec = {"model": name, "epoch": epoch, "steps_total": epoch * a.epoch_steps, "lr_predictor": lr_of(op), "lr_action_encoder": lr_of(oa),
               "train_z_visual_loss_sampled": float(torch.stack(sampled).float().mean().cpu()), "epoch_it_per_s": a.epoch_steps / (time.time() - t_ep),
               "minutes": (time.time() - t0) / 60, **FC.rss_record()}
        if R.dev.type == "cuda":
            rec["max_mem_gib"] = round(torch.cuda.max_memory_allocated(R.dev) / 2**30, 2)
        if epoch in a.save_epochs or epoch % 5 == 0:
            rec.update(R.validate(m))
        emit(rec)
        if epoch in a.save_epochs:
            FC.save_atomic({"model_name": name, "arm": a.arm, "seed": a.seed, "epoch": epoch, "K": R.K, **m.weights()}, os.path.join(a.out, f"{name}_ep{epoch}.pt"))
        S = {"weights": m.weights(), "op": op.state_dict(), "oa": oa.state_dict(), "gen": gen.get_state(), "gctx": gctx.get_state(), "plan_state": st, "epoch": epoch,
             "cpu_rng": torch.get_rng_state()}
        if R.dev.type == "cuda":
            S["cuda_rng"] = torch.cuda.get_rng_state(R.dev)
        FC.save_atomic(S, state_path)
    open(os.path.join(a.out, f"TRAIN_DONE_{a.arm}_s{a.seed}"), "w").write(time.strftime("%Y-%m-%dT%H:%M:%SZ\n", time.gmtime()))
    print("done", flush=True)


def cmd_bench(a):
    R = Run(a, a.cache, a.arm, 12345, a.device)
    m, op, oa = R.build(12345)
    gen, gctx = torch.Generator().manual_seed(12345), torch.Generator().manual_seed(12346)
    st = {"perm": None, "pos": 0}
    n = a.steps
    sync = (lambda: torch.cuda.synchronize(R.dev)) if R.dev.type == "cuda" else (lambda: None)
    idx, ctx = R.plan(gen, gctx, st, n + 10)
    # (3) loader only
    t = time.time()
    for j, batch in enumerate(R.loader(idx, ctx, a.workers)):
        [x.to(R.dev, non_blocking=True) for x in batch]
    sync(); loader_bps = (n + 10) / (time.time() - t)
    # (1) real training steps with the loader
    if R.dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(R.dev)
    it = iter(R.loader(idx, ctx, a.workers))
    for _ in range(10):
        R.step(m, op, oa, next(it), False)
    sync(); t = time.time()
    first = None
    for j in range(n):
        b = next(it)
        first = first or b
        R.step(m, op, oa, b, False)
    sync(); real = n / (time.time() - t)
    # (2) one batch kept on the GPU
    gb = [x.to(R.dev) for x in first]
    sync(); t = time.time()
    for _ in range(n):
        R.step(m, op, oa, gb, False)
    sync(); gpu_only = n / (time.time() - t)
    steps = EPOCH_STEPS * EPOCHS
    out = {"arm": a.arm, "K": R.K, "micro_batches": a.micro, "workers": a.workers, "bench_steps": n, "real_steps_per_s": round(real, 3),
           "gpu_only_steps_per_s_one_batch": round(gpu_only, 3), "loader_only_batches_per_s": round(loader_bps, 3),
           "projected_hours_123750_steps": round(steps / real / 3600, 2), "time_rule_36h": "K=8 if <= 36 h, else measure K=6, then K=4 (design 6.3)",
           "max_mem_gib": round(torch.cuda.max_memory_allocated(R.dev) / 2**30, 2) if R.dev.type == "cuda" else None, **FC.rss_record(), **FC.device_record(R.dev)}
    FC.write_json_atomic(out, a.out)
    print(json.dumps(out), flush=True)


def cmd_list(a):
    lst = training_list()
    rec = list_record(lst)
    rec["episodes"] = [f"{sp}/{n}" for sp, n in lst]
    FC.write_json_atomic(rec, a.out)
    print(json.dumps({k: v for k, v in rec.items() if k != "episodes"}), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cache"); c.add_argument("cache"); c.add_argument("--workers", type=int, default=8); c.add_argument("--device", default="cuda"); c.add_argument("--max_episodes", type=int, default=0)
    c = sub.add_parser("list"); c.add_argument("out")
    for nm in ("bench", "train"):
        c = sub.add_parser(nm)
        c.add_argument("cache")
        if nm == "train":
            c.add_argument("out")
            c.add_argument("--seed", type=int, required=True)
            c.add_argument("--resume", action="store_true")
            c.add_argument("--save_epochs", default=",".join(map(str, SAVE_EPOCHS)))
        else:
            c.add_argument("--steps", type=int, default=100)
            c.add_argument("--out", required=True)
        c.add_argument("--arm", required=True, choices=["C0", "C1", "C2", "C3"])
        c.add_argument("--K", type=int, default=8)
        c.add_argument("--micro", type=int, default=1, help="micro-batches per optimizer step (the same for the four arms; design 6.4)")
        c.add_argument("--workers", type=int, default=6)
        c.add_argument("--device", default="cuda")
        c.add_argument("--no_tf32", dest="tf32", action="store_false")
        c.add_argument("--no_amp", dest="amp", action="store_false")
        c.add_argument("--epoch_steps", type=int, default=EPOCH_STEPS)
        c.add_argument("--epochs", type=int, default=EPOCHS)
        c.add_argument("--lr_drop_epoch", type=int, default=LR_DROP_EPOCH)
    a = ap.parse_args(argv)
    if a.cmd == "train":
        a.save_epochs = [int(x) for x in a.save_epochs.split(",") if x]
    torch.set_num_threads(int(os.environ.get("FT_THREADS", "8")))
    {"cache": cmd_cache, "list": cmd_list, "bench": cmd_bench, "train": cmd_train}[a.cmd](a)


if __name__ == "__main__":
    main()
