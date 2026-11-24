"""predictor_multi_lr.py is predictor_multi.py (sha256 d0a42d7f6479e9f90e9953756ba28839adb80d582d0716ca4676a93f62943afe) with ONE addition: the learning rate is dropped once (--lr_drop_epoch, --lr_drop_factor, below)
and the learning rates are written to the log of every epoch. Nothing else differs: results/lab/cloth_mid4_lr/predictor_multi_lr.py.diff is the whole difference (design 20261119_cloth_mid4_lr_schedule, 11, CS1).

Several seeds of one predictor_long.py run in one process, one GPU per seed, sharing one token cache.

predictor_long.py keeps one copy of the DINOv2 tokens per run (GPU or RAM). Two seeds of a run whose tokens do not fit one
24 GB GPU or the machine's RAM (cloth_sim with 3,800 training episodes: 35 GB) can share one copy here: the training tokens
are split over the GPUs (whole episodes per GPU), and every seed's batch is gathered from both parts onto its own GPU.
Validation tokens stay in RAM. Every seed trains exactly as predictor_long.py --from_scratch: same model, loss, optimizers,
batch size, TF32 / bf16 switches, --ref_epoch_steps, the same initial weights for the same seed (the seed is set right before
the model is built). Its batch order and dropout use generators seeded with the seed (not the global stream of a single run).
Weights and logs per seed have the names of a single run with --tag <tag>_s<seed>: <out>/<model>_<tag>_s<seed>_ep<N>.pt and .jsonl.
Each seed trains in its own thread on its own GPU (one Python thread driving two GPUs launches the kernels of one step at a time:
14 steps/s per seed instead of 28 on an RTX 3090). The seeds meet at the end of every epoch for validation and logging.

--base_train RULE (all by default, as before) chooses which training episodes of the base split (ind_train for cloth_sim) join the training, with the rules of
--extra_train (see predictor_long.py); --base_train none trains on the extra splits only, the validation set and the action statistics are still the base split's.
--token_devices a,b,... puts the training tokens on these devices (whole episodes, about the same number of frames on each) instead of on --devices; "cpu" is allowed:
one 24 GB GPU holds the part of the tokens that fits and the machine's RAM the rest (--devices cuda:0 --token_devices cuda:0,cpu with one seed; the tokens of 3,800
cloth_sim episodes are 34.6 GB). --list_only writes <model>_<tag>_split.json and stops before the tokens are encoded.
--lr_drop_epoch E --lr_drop_factor F (NEW; defaults 0 and 1.0: nothing changes and the training is then bit for bit that of predictor_multi.py): at the start of epoch E, after the last step of epoch E - 1 and before the first step of epoch E,
the learning rate of every param group of BOTH optimizers (the AdamW of the predictor and the AdamW of the action and proprio encoders) is multiplied by F, once. With --ref_epoch_steps 4125, --lr_drop_epoch 16 --lr_drop_factor 0.1 trains the steps
1-61,875 at the learning rates of the config (predictor 5e-5, action and proprio encoders 5e-4) and the steps 61,876-123,750 (epochs 16-30) at 0.1 times those. No warmup and no other schedule. The weight decay of AdamW (PyTorch's default) is multiplied
by the learning rate inside AdamW, so it falls with it. A drop that would never happen is an error and not a silent no-op: one option without the other, a factor that is not above 0, an epoch before 1 or after the last epoch.
Every per-epoch record (epoch 1 and later) of the jsonl log has lr_predictor and lr_action_encoder, the lists of the learning rates of the param groups of that optimizer as used for the steps of that epoch.

usage (cwd = repo root):
  python repro/colab/predictor_multi.py <slim.pt> <data root> <out dir> --seeds 1,2 --devices cuda:0,cuda:1 --tag a026
         --extra_split a026_train --extra_train all:all --epochs 5,10,15 --ref_epoch_steps 4125 --tf32 --amp
         [--held_out_max 0] [--val_splits a026_test,... --val_max 20] [--val_every 5] [--workers 8] [--max_episodes 0] [--bench 0]
         [--base_train all] [--token_devices cuda:0,cpu] [--list_only] [--lr_drop_epoch 16 --lr_drop_factor 0.1]
"""
import os, sys, json, time, argparse, itertools, threading
import torch
import hydra
from omegaconf import OmegaConf
from torchvision import transforms

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from predictor_long import CachedTokens, Frames, slices, pick, remap, n_obs_of, save_atomic, encode_all, check_rule, pick_base, split_summary
from datasets.acwm_phys_dset import ACWMPhysDataset
from models.visual_world_model import VWorldModel


@torch.no_grad()
def encode_split(eps, encoder, resize, dev, workers, devices):
    """tokens of every frame, whole episodes on devices[0] then devices[1] ... (about the same number of frames on each)
    -> list of (first global frame, tensor on its device), first-frame offset of every episode"""
    n_obs = [n_obs_of(d, i) for d, i in eps]
    offs = torch.tensor([0] + list(itertools.accumulate(n_obs))[:-1])
    total = sum(n_obs)
    probe = encoder(resize(torch.zeros(1, 3, 224, 224, device=dev)))
    bounds, parts = [0], []
    for j in range(1, len(devices)):  # episode boundary closest to j / len(devices) of the frames
        k = int(torch.searchsorted(offs, torch.tensor(total * j // len(devices))))
        bounds.append(int(offs[min(k, len(eps) - 1)]))
    bounds.append(total)
    for j, d in enumerate(devices):
        parts.append((bounds[j], torch.empty(bounds[j + 1] - bounds[j], probe.shape[1], probe.shape[2], dtype=torch.float16, device=d)))
    loader = torch.utils.data.DataLoader(Frames(eps), batch_size=None, shuffle=False, num_workers=workers)
    t0 = time.time()
    for n, (k, vis) in enumerate(loader):
        z = torch.cat([encoder(resize(vis[s : s + 256].to(dev))) for s in range(0, len(vis), 256)]).half()
        o = int(offs[k])
        j = max(i for i, (b, _) in enumerate(parts) if b <= o)
        b, t = parts[j]
        t[o - b : o - b + len(z)] = z.to(t.device)
        if n % 500 == 0:
            print(f"  encoded {n}/{len(eps)} episodes {time.time() - t0:.0f}s", flush=True)
    return parts, offs


def gather(parts, idx, dev):
    """frames idx (any shape, CPU int64, global) of a split store -> float16 tensor on dev"""
    flat = idx.reshape(-1)
    out = torch.empty(len(flat), *parts[0][1].shape[1:], dtype=torch.float16, device=dev)
    for j, (b, t) in enumerate(parts):
        e = parts[j + 1][0] if j + 1 < len(parts) else b + len(t)
        m = (flat >= b) & (flat < e)
        if m.any():
            sel = torch.nonzero(m).squeeze(1)
            out[sel.to(dev)] = t[(flat[m] - b).to(t.device)].to(dev, non_blocking=True)
    return out.reshape(*idx.shape, *out.shape[1:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("slim"); ap.add_argument("data_root"); ap.add_argument("out")
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--devices", required=True, help="one GPU per seed, e.g. cuda:0,cuda:1; the training tokens are split over the same GPUs (--token_devices: other devices)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--epochs", default="5,10,15")
    ap.add_argument("--ref_epoch_steps", type=int, default=0)
    ap.add_argument("--extra_split", default="")
    ap.add_argument("--extra_train", default="")
    ap.add_argument("--held_out_max", type=int, default=-1)
    ap.add_argument("--val_splits", default="")
    ap.add_argument("--val_max", type=int, default=20)
    ap.add_argument("--val_every", type=int, default=5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max_episodes", type=int, default=0)
    ap.add_argument("--tf32", action="store_true")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--bench", type=int, default=0, help="time this many steps of all seeds before training (on throwaway models)")
    ap.add_argument("--base_train", default="all", help="rule (all|none|even|odd|mod<M>=<r>.<r>, by episode number) for the training episodes of the base split that join the training; "
                    "its validation episodes and the action statistics stay (default all: as before)")
    ap.add_argument("--token_devices", default="", help="devices of the training tokens, e.g. cuda:0,cpu (default: --devices)")
    ap.add_argument("--list_only", action="store_true", help="write <model>_<tag>_split.json and stop before the tokens are encoded")
    ap.add_argument("--lr_drop_epoch", type=int, default=0, help="the epoch whose first step is the first one at the dropped learning rate (0: no drop); goes with --lr_drop_factor")
    ap.add_argument("--lr_drop_factor", type=float, default=1.0, help="the factor that the learning rate of every param group of both optimizers is multiplied by, once, at the start of --lr_drop_epoch")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    devs = args.devices.split(",")
    assert len(seeds) == len(devs), "one device per seed"
    tok_devs = [d for d in args.token_devices.split(",") if d] or devs
    S = torch.load(args.slim, map_location="cpu")
    cfg = OmegaConf.create(S["cfg"])
    H, P, f, B = cfg.num_hist, cfg.num_pred, cfg.frameskip, cfg.training.batch_size
    milestones = sorted(int(e) for e in args.epochs.split(","))
    if args.lr_drop_epoch or args.lr_drop_factor != 1.0:  # the two options go together; a drop that would never happen is an error, not a silent no-op
        assert args.lr_drop_epoch >= 1 and args.lr_drop_factor > 0, f"--lr_drop_epoch (>= 1) and --lr_drop_factor (> 0) go together: got {args.lr_drop_epoch} and {args.lr_drop_factor}"
        assert args.lr_drop_epoch <= milestones[-1], f"--lr_drop_epoch {args.lr_drop_epoch} is after the last epoch {milestones[-1]}: the learning rate would never change"
    os.makedirs(args.out, exist_ok=True)
    if args.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    amp = lambda: torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp)

    # ---- data: as predictor_long.py
    ds = OmegaConf.create(OmegaConf.to_container(cfg.env.dataset))
    ds.data_path = remap(ds.data_path, args.data_root)
    _, trajs = hydra.utils.call(ds, num_hist=H, num_pred=P, frameskip=f)
    dset = trajs["train"].dataset
    tf = hydra.utils.instantiate(ds.transform)

    def make(split, **kw):
        return ACWMPhysDataset(ds.data_path, split, transform=tf, normalize_action=cfg.normalize_action,
                               action_dims=None if ds.action_dims is None else list(ds.action_dims), action_format=ds.action_format, **kw)
    assert torch.allclose(dset.action_mean, S["action_mean"]) and torch.allclose(dset.action_std, S["action_std"]), "action statistics differ"
    by_name = {n: i for i, n in enumerate(dset.video_names)}
    tr_idx, va_idx = [by_name[n] for n in S["train_names"]], [by_name[n] for n in S["val_names"]]
    n_base = len(tr_idx)
    if args.base_train != "all":  # which of the base split's training episodes join the training; its validation set and the action statistics stay
        tr_idx = [tr_idx[k] for k in pick_base([dset.video_names[i] for i in tr_idx], check_rule(args.base_train))]
    if args.max_episodes:
        tr_idx, va_idx = tr_idx[: args.max_episodes], va_idx[: max(args.max_episodes // 4, 2)]
    base_rec = None
    if args.base_train != "all":
        base_rec = {"split": getattr(getattr(dset, "split_path", None), "name", "base"), "rule": args.base_train, "n_train_before": n_base,
                    "train": [dset.video_names[i] for i in tr_idx]}
        print(f"base split {base_rec['split']}: {len(tr_idx)} of {n_base} training episodes into training (--base_train {args.base_train}); "
              f"{len(va_idx)} validation episodes and the action statistics kept", flush=True)
    sets = {"train": [(dset, i) for i in tr_idx], "valid": [(dset, i) for i in va_idx]}
    record = {}
    for xs in [s for s in args.extra_split.split(",") if s]:
        extra = make(xs, action_stats=(dset.action_mean, dset.action_std))
        ex_train, ex_held = pick(extra.video_names, dict(r.split(":") for r in args.extra_train.split(",") if r))
        if args.max_episodes:
            ex_train, ex_held = ex_train[:4], {g: v[:4] for g, v in ex_held.items()}
        if args.held_out_max >= 0:
            ex_held = {g: v[: args.held_out_max] for g, v in ex_held.items() if args.held_out_max > 0}
        sets["train"] += [(extra, i) for i in ex_train]
        for g, v in ex_held.items():
            sets[f"ood_{g}" if g != "all" else f"ood_{xs}"] = [(extra, i) for i in v]
        record[xs] = {"train": [extra.video_names[i] for i in ex_train], "held_out": {g: [extra.video_names[i] for i in v] for g, v in ex_held.items()}}
        print(f"extra split {xs}: {len(ex_train)} episodes into training", flush=True)
    assert sets["train"], "no training episodes: --base_train leaves none of the base split and no --extra_split adds any"
    body = {"extra_split": args.extra_split, "splits": record}
    if base_rec:  # only with --base_train: the base split's list, the counts per split and the remainders (the training list that the Engineer checks)
        body.update({"base_train": base_rec, "summary": split_summary(base_rec, record, dict(r.split(":") for r in args.extra_train.split(",") if r))})
    if args.list_only:
        json.dump(body, open(os.path.join(args.out, f"{S['model_name']}_{args.tag}_split.json"), "w"), indent=1)
        print(f"list only: {len(sets['train'])} training episodes, listed in {os.path.join(args.out, S['model_name'] + '_' + args.tag + '_split.json')}", flush=True)
        return
    for vs in [s for s in args.val_splits.split(",") if s]:
        v = make(vs, action_stats=(dset.action_mean, dset.action_std))
        sets[vs] = [(v, i) for i in range(min(args.val_max, len(v.video_names)) if not args.max_episodes else 2)]

    # ---- tokens: training set split over the GPUs, the rest in RAM
    encoder = hydra.utils.instantiate(cfg.encoder).to(devs[0]).eval()
    resize = transforms.Resize(cfg.img_size // 16 * encoder.patch_size)
    data, t0 = {}, time.time()
    for split, eps in sets.items():
        if split == "train":
            tok, offs = encode_split(eps, encoder, resize, devs[0], args.workers, tok_devs)
        else:
            tok, offs = encode_all(eps, encoder, resize, devs[0], args.workers, "cpu")
            tok = [(0, tok)]
        acts = [d.actions[i] for d, i in eps]
        a_offs = torch.tensor([0] + list(itertools.accumulate(len(a) for a in acts))[:-1])
        fr, ac = slices(eps, offs, a_offs, f, H + P)
        data[split] = (tok, torch.cat(acts), fr, ac)
        print(f"{split}: {len(eps)} episodes, {len(fr)} slices, tokens " + ", ".join(f"{t.numel() * 2 / 2**30:.1f} GB on {t.device}" for _, t in tok), flush=True)
    emb_dim, patch_size = encoder.emb_dim, encoder.patch_size
    del encoder
    torch.cuda.empty_cache()
    json.dump(body, open(os.path.join(args.out, f"{S['model_name']}_{args.tag}_split.json"), "w"), indent=1)
    print(f"encoding took {time.time() - t0:.0f}s", flush=True)

    A = dset.action_dim * f

    def build(dev):
        with torch.cuda.device(dev):  # models/vit.py puts its attention mask on the current device; the weights start on the CPU as in predictor_long.py
            pe = hydra.utils.instantiate(cfg.proprio_encoder, in_chans=1, emb_dim=cfg.proprio_emb_dim)
            ae = hydra.utils.instantiate(cfg.action_encoder, in_chans=A, emb_dim=cfg.action_emb_dim)
            pr = hydra.utils.instantiate(cfg.predictor, num_patches=(cfg.img_size // 16) ** 2, num_frames=H,
                                         dim=emb_dim + (cfg.proprio_emb_dim * cfg.num_proprio_repeat + cfg.action_emb_dim * cfg.num_action_repeat) * cfg.concat_dim)
            m = VWorldModel(image_size=cfg.img_size, num_hist=H, num_pred=P, encoder=CachedTokens(emb_dim, patch_size), proprio_encoder=pe,
                            action_encoder=ae, decoder=None, predictor=pr, proprio_dim=cfg.proprio_emb_dim, action_dim=cfg.action_emb_dim,
                            concat_dim=cfg.concat_dim, num_action_repeat=cfg.num_action_repeat, num_proprio_repeat=cfg.num_proprio_repeat,
                            train_encoder=False, train_predictor=True, train_decoder=False).to(dev)
        op = torch.optim.AdamW(pr.parameters(), lr=cfg.training.predictor_lr)
        oa = torch.optim.AdamW(itertools.chain(ae.parameters(), pe.parameters()), lr=cfg.training.action_encoder_lr)
        return {"model": m, "pred": pr, "ae": ae, "pe": pe, "op": op, "oa": oa, "dev": dev}

    def batch(split, idx, dev):
        tok, acts, fr, ac = data[split]
        obs = {"visual": gather(tok, fr[idx], dev).float(), "proprio": torch.zeros(len(idx), H + P, 1, device=dev)}
        return obs, acts[ac[idx]].reshape(len(idx), H + P, A).to(dev, non_blocking=True)

    def step(R, idx, keep):
        with torch.cuda.device(R["dev"]):
            with amp():
                _, _, _, loss, comp = R["model"](*batch("train", idx, R["dev"]))
            R["op"].zero_grad(set_to_none=True); R["oa"].zero_grad(set_to_none=True)
            loss.backward()
            R["op"].step(); R["oa"].step()
            return comp["z_visual_loss"].detach() if keep else None

    n_tr = len(data["train"][2])
    def in_threads(fn, rs):
        """fn(R) for every seed, each in its own thread on its own GPU (the GIL is released inside the CUDA calls)"""
        err = []

        def run(R):
            try:
                torch.cuda.set_device(R["dev"])
                fn(R)
            except BaseException as e:  # re-raised below
                err.append(e)
        th = [threading.Thread(target=run, args=(R,)) for R in rs]
        for t in th:
            t.start()
        for t in th:
            t.join()
        if err:
            raise err[0]

    if args.bench:  # steps of all seeds at the same time, one thread each; throwaway models, the seeds are set below
        tmp = [dict(build(d), g=torch.Generator().manual_seed(12345 + k)) for k, d in enumerate(devs)]

        def bench(R):
            step(R, torch.randint(n_tr, (B,), generator=R["g"]), False)
            torch.cuda.synchronize(R["dev"])
            t = time.time()
            for _ in range(args.bench):
                step(R, torch.randint(n_tr, (B,), generator=R["g"]), False)
            torch.cuda.synchronize(R["dev"])
            R["sps"] = args.bench / (time.time() - t)
        in_threads(bench, tmp)
        print(json.dumps({"bench_steps": args.bench, "step_per_s_per_seed": [round(R["sps"], 2) for R in tmp]}), flush=True)
        del tmp
        torch.cuda.empty_cache()

    runs = []
    for seed, dev in zip(seeds, devs):
        torch.manual_seed(seed)  # the initial weights depend only on the seed, as in predictor_long.py
        R = build(dev)
        R.update(seed=seed, name=f"{S['model_name']}_{args.tag}_s{seed}", gen=torch.Generator().manual_seed(seed), perm=None, pos=n_tr,
                 best=float("inf"))
        R["log"] = open(os.path.join(args.out, f"{R['name']}.jsonl"), "a")
        runs.append(R)
    for R in runs:  # dropout streams, one per GPU
        with torch.cuda.device(R["dev"]):
            torch.cuda.manual_seed(R["seed"])

    @torch.no_grad()
    def evaluate(R, split):
        R["model"].eval()
        n = len(data[split][2])
        tot = {"z_visual_loss": 0.0, "z_loss": 0.0}
        with torch.cuda.device(R["dev"]):
            for s in range(0, n, 256):
                idx = torch.arange(s, min(s + 256, n))
                with amp():
                    _, _, _, _, comp = R["model"](*batch(split, idx, R["dev"]))
                for k in tot:
                    tot[k] += comp[k].item() * len(idx)
        R["model"].train()
        return {k: v / n for k, v in tot.items()}

    def evaluate_all(R):
        v = evaluate(R, "valid")
        rec = {"val_z_visual_loss": v["z_visual_loss"], "val_z_loss": v["z_loss"]}
        for k in data:
            if k not in ("train", "valid"):
                rec[f"val_{k}_z_visual_loss"] = evaluate(R, k)["z_visual_loss"]
        return rec

    def emit(R, rec):
        R["log"].write(json.dumps(rec) + "\n"); R["log"].flush()
        print(json.dumps(rec)[:400], flush=True)

    def weights(R, epoch):
        return {"model_name": R["name"], "epoch": epoch, "predictor": R["pred"].state_dict(), "action_encoder": R["ae"].state_dict(),
                "proprio_encoder": R["pe"].state_dict()}

    for R in runs:
        emit(R, {"model": R["name"], "epoch": 0, **evaluate_all(R), "note": f"random initialization, seed {R['seed']} on {R['dev']}"})
    steps_per_epoch = args.ref_epoch_steps or (n_tr + B - 1) // B
    t0, step_n = time.time(), 0
    def train_epoch(R):
        R["sampled"] = []
        for j in range(steps_per_epoch):
            if R["pos"] >= n_tr:
                R["perm"], R["pos"] = torch.randperm(n_tr, generator=R["gen"]), 0
            idx = R["perm"][R["pos"] : R["pos"] + B]
            R["pos"] += B
            v = step(R, idx, j % 50 == 0)
            if v is not None:
                R["sampled"].append(v)

    for epoch in range(1, milestones[-1] + 1):
        t_ep = time.time()
        if args.lr_drop_epoch and epoch == args.lr_drop_epoch:  # once, between the last step of the epoch before and the first step of this one (the threads of the epoch before are joined)
            for R in runs:
                for opt in (R["op"], R["oa"]):
                    for g in opt.param_groups:
                        g["lr"] *= args.lr_drop_factor
                print(f"{R['name']}: epoch {epoch}: learning rate x {args.lr_drop_factor}: predictor {[g['lr'] for g in R['op'].param_groups]}, action and proprio encoders {[g['lr'] for g in R['oa'].param_groups]}", flush=True)
        in_threads(train_epoch, runs)
        step_n += steps_per_epoch
        sampled = {R["seed"]: R["sampled"] for R in runs}
        for R in runs:
            rec = {"model": R["name"], "epoch": epoch, "steps_total": epoch * steps_per_epoch,
                   "lr_predictor": [g["lr"] for g in R["op"].param_groups], "lr_action_encoder": [g["lr"] for g in R["oa"].param_groups],  # as used for the steps of this epoch
                   "data_passes": round(epoch * steps_per_epoch * B / n_tr, 3),
                   "train_z_visual_loss_sampled": float(torch.stack(sampled[R["seed"]]).float().mean().cpu()),
                   "it_per_s": step_n / (time.time() - t0), "epoch_it_per_s": steps_per_epoch / (time.time() - t_ep), "minutes": (time.time() - t0) / 60}
            if epoch in milestones or epoch % args.val_every == 0:
                rec.update(evaluate_all(R))
                if rec["val_z_visual_loss"] < R["best"]:
                    R["best"] = rec["val_z_visual_loss"]
                    save_atomic(weights(R, epoch), os.path.join(args.out, f"{R['name']}_best.pt"))
            emit(R, rec)
            if epoch in milestones:
                save_atomic(weights(R, epoch), os.path.join(args.out, f"{R['name']}_ep{epoch}.pt"))
    print("done", flush=True)


if __name__ == "__main__":
    main()
