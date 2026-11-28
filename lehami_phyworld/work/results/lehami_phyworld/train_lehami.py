"""LH-P training of the LeHami predictors on PhyWorld parabola (notes/lehami.md, "Run plan: LH-P").

  python -I results/lehami_phyworld/train_lehami.py --arm A --seed 0            # one run, 61,170 steps, checkpoints at 30,000 and 61,170
  python -I results/lehami_phyworld/train_lehami.py --arm A --seed 0 --bench 200  # three speeds (AGENTS.md 3.4), no files written
  python -I results/lehami_phyworld/train_lehami.py --arm A --seed 0 --init-encoder <LeWM weights .pt>   # K2: the run folder is k2_arm<A>_s<seed>
  python -I results/lehami_phyworld/train_lehami.py --arm A --seed 0 --init-encoder <LeWM weights .pt> --freeze-encoder   # K5: k5_arm<A>_s<seed>

  arm A  LeHami, T = 3-layer tanh MLP      arm B  LeHami, T = 1/2 |L p|^2      arm C  transformer on [q, SG(q)]
Everything but the predictor is shared (lh_common.py): ViT-tiny 224 px, projector 192 -> 2048 -> 96, q 96 + p 96, clips of
14 frames, 8 self-fed steps, SIGReg 0.25 on q, AdamW lr 5e-5 weight decay 1e-3 (one parameter group, as spt's default),
gradient clip 1.0, bf16 autocast (the Hamiltonian step itself runs in fp32), batch 32.

Learning rate (--sched): step = warmup 1 % (611 steps) then cosine to 0 at the last step, per optimizer step (default; spt's
LinearWarmupCosineAnnealingLR as the LeWM and LeHami runs used it); const = 5e-5.
Data: the HDF5 clips are read by DataLoader workers as uint8 and normalized on the GPU with the same torchvision ops as the
CPU transform of the LeWM runs (--gpu-normalize 1, test_lehami_data.py checks that the values are equal; 0 = the CPU transform).
No per-step host sync: the log values are collected on the device and read every --log-every steps.

K2 (notes/lehami.md, "K2"): --init-encoder overwrites the encoder with the encoder of a LeWM PhyWorld weights file (lh_common.init_encoder_from,
strict key match) after build_model(arm, seed). Nothing else changes: the projector, action encoder and predictor have the LH-P initial weights of the
same arm and seed, the data order and the loss are LH-P's. config.json has "init_encoder" (file, sha256, tensors, sha256 of the encoder).
config.json also has "host" (the training GPU name is "device"). Without --init-encoder the run, its weights, logs and config.json are
those of the LH-P code before K2 (the K2 keys "init_encoder" and "host" are not written).

K5 (notes/lehami.md, "K5"): --freeze-encoder (with --init-encoder) keeps the LeWM run1 encoder fixed: after init_encoder_from, the encoder's parameters get
requires_grad False, the optimizer holds only the other parameters (projector, action encoder, predictor), and the encoder stays in eval mode whenever the
rest is in train mode (training and after each validation). Everything else is K2's: the same build order and seeds, data order, loss, schedule, precision
(the encoder still runs under the bf16 autocast on every batch; no precomputed CLS), steps and checkpoints. At every checkpoint the sha256 of the encoder
tensors is compared with the one at the start (log.jsonl, kind "encoder_check"); a change stops the run. config.json has "freeze_encoder" (the counts of
trainable and frozen parameters). Without --freeze-encoder nothing of the K2 or LH-P path changes (test_k5.py).

Writes to the run folder (default train_runs/lehami_phyworld/arm<A>_s<seed>): config.json, weights_step<N>.pt (the state dict of
the JEPA module: encoder, projector, action_encoder, predictor), log.jsonl, last.pt (resume with --resume), TRAIN_DONE.
"""
import argparse
import json
import math
import os
import socket
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch  # noqa: E402

import lh_common as C  # noqa: E402


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, choices=C.ARMS)
    ap.add_argument("--seed", type=int, required=True, help="initial weights, train/val split of the clips, order of the batches")
    ap.add_argument("--steps", type=int, default=61170, help="optimizer steps")
    ap.add_argument("--ckpt-steps", default="30000,61170")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--sched", default="step", choices=("step", "const"))
    ap.add_argument("--precision", default="bf16", choices=("bf16", "fp32"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--prefetch", type=int, default=3)
    ap.add_argument("--gpu-normalize", type=int, default=1, choices=(0, 1))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=8, help="torch threads of the main process on the CPU")
    ap.add_argument("--out", default=None)
    ap.add_argument("--h5", default=str(C.TRAIN_H5))
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--val-every", type=int, default=5000)
    ap.add_argument("--val-batches", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=5000, help="last.pt for --resume")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--bench", type=int, default=0, help="N > 0: measure N steps (three speeds) and stop; writes nothing except --bench-out")
    ap.add_argument("--bench-out", default=None, help="json file for the bench result")
    ap.add_argument("--init-encoder", default=None, help="K2: LeWM PhyWorld weights file whose encoder replaces the initial encoder (after build_model)")
    ap.add_argument("--init-encoder-sha256", default=C.LEWM_RUN1_SHA256, help="the sha256 (prefix) that file must have; empty = do not check")
    ap.add_argument("--freeze-encoder", action="store_true", help="K5: keep the --init-encoder encoder fixed (no gradient, not in the optimizer, eval mode)")
    ap.add_argument("--max-clips", type=int, default=0, help="smoke test: use only the first N clips of the train split")
    ap.add_argument("--smoke-img-size", type=int, default=0, help="smoke test only: resize the frames to this size (the ViT interpolates its position embeddings)")
    return ap.parse_args()


def freeze_encoder(model):
    """K5: the encoder's parameters stop taking gradients; returns (trainable, frozen) parameter counts"""
    for p in model.encoder.parameters():
        p.requires_grad_(False)
    return sum(p.numel() for p in model.parameters() if p.requires_grad), sum(p.numel() for p in model.encoder.parameters())


def train_mode(model, frozen):
    """model.train(), and with a frozen encoder that encoder back to eval mode"""
    model.train()
    if frozen:
        model.encoder.eval()


def encoder_sha(model):
    return C.tensors_sha256(model.encoder.state_dict())


def make_loader(ds, indices, args, start=0, steps=None, dev=None):
    sampler = C.StepBatchSampler(indices, args.batch, args.seed, start, steps)
    kw = dict(batch_sampler=sampler, num_workers=args.workers, pin_memory=dev is not None and dev.type == "cuda")
    if args.workers > 0:
        kw.update(persistent_workers=True, prefetch_factor=args.prefetch)
    return torch.utils.data.DataLoader(ds, **kw), sampler


def prepare(batch, dev, norm, args):
    """uint8 (B, T, 3, H, W) from the workers -> normalized float frames on the device; the zero action as the LeWM runs
    (their z-score of an all-zero column gives NaN, nan_to_num makes it 0)"""
    pix = batch["pixels"].to(dev, non_blocking=True)
    if norm is not None:
        pix = norm(pix)
    if args.smoke_img_size:
        import torch.nn.functional as F

        B, T = pix.shape[:2]
        pix = F.interpolate(pix.reshape(B * T, *pix.shape[2:]), size=(args.smoke_img_size,) * 2, mode="bilinear", antialias=True).reshape(B, T, 3, args.smoke_img_size, args.smoke_img_size)
    act = torch.nan_to_num(batch["action"].to(dev, non_blocking=True), 0.0)
    return pix, act


def autocast(args, dev):
    return torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=args.precision == "bf16")


def log_vector(out, gn):
    return torch.stack([out[k].detach().float() for k in C.LOG_KEYS] + [gn.detach().float()])


@torch.no_grad()
def validate(model, sigreg, ds, val_idx, args, dev, norm):
    model.eval()
    idx = val_idx[: args.val_batches * args.batch]
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, idx), batch_size=args.batch, shuffle=False, drop_last=True,
                                         num_workers=min(4, args.workers), pin_memory=dev.type == "cuda")
    acc, n, rk = [], 0, []
    for batch in loader:
        pix, act = prepare(batch, dev, norm, args)
        with autocast(args, dev):
            out = C.lehami_loss(model, sigreg, pix, act, diag=True)
        acc.append(torch.stack([out[k].float() for k in C.LOG_KEYS]))
        rk.append(torch.stack([out["eff_rank_q"], out["eff_rank_p"]]))
        n += 1
    train_mode(model, args.freeze_encoder)
    if not n:
        return None
    v = torch.stack(acc).mean(0).tolist()
    r = torch.stack(rk).mean(0).tolist()
    return {**dict(zip(C.LOG_KEYS, v)), "eff_rank_q": r[0], "eff_rank_p": r[1], "batches": n}


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def run_bench(model, sigreg, opt, ds, train_idx, args, dev, norm):
    """AGENTS.md 3.4: (1) real step/s, (2) step/s on one batch kept on the device, (3) DataLoader alone, batch/s"""
    n = args.bench
    res = {"arm": args.arm, "device": str(dev), "steps": n, "workers": args.workers, "gpu_normalize": args.gpu_normalize, "batch": args.batch}
    # 3: the loader alone
    loader, _ = make_loader(ds, train_idx, args, 0, None, dev)
    it = iter(loader)
    for _ in range(5):
        next(it)
    t0 = time.time()
    for _ in range(n):
        next(it)
    res["loader_batch_s"] = n / (time.time() - t0)
    del it, loader

    def one_step(pix, act):
        with autocast(args, dev):
            out = C.lehami_loss(model, sigreg, pix, act)
        opt.zero_grad(set_to_none=True)
        out["loss"].backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        opt.step()
        return log_vector(out, gn)

    # 1: real steps (loader + step)
    loader, _ = make_loader(ds, train_idx, args, 0, None, dev)
    it = iter(loader)
    buf = []
    for _ in range(10):
        pix, act = prepare(next(it), dev, norm, args)
        buf.append(one_step(pix, act))
    sync(dev)
    t0 = time.time()
    for _ in range(n):
        pix, act = prepare(next(it), dev, norm, args)
        buf.append(one_step(pix, act))
    sync(dev)
    res["real_step_s"] = n / (time.time() - t0)
    res["max_gpu_gib"] = torch.cuda.max_memory_allocated(dev) / 2**30 if dev.type == "cuda" else None
    # 2: one batch repeated, no loader
    pix, act = prepare(next(it), dev, norm, args)
    for _ in range(5):
        one_step(pix, act)
    sync(dev)
    t0 = time.time()
    for _ in range(n):
        one_step(pix, act)
    sync(dev)
    res["cached_step_s"] = n / (time.time() - t0)
    v = torch.stack(buf).float()
    res["finite"] = bool(torch.isfinite(v).all())
    res["reading"] = ("real < cached: the step waits outside the model step (loader, copy, sync)" if res["real_step_s"] < 0.95 * res["cached_step_s"]
                      else "real is within 5 % of cached: no wait outside the model step")
    res["reading"] += ("; loader < cached: the data loading is the limit" if res["loader_batch_s"] < res["cached_step_s"] else "; loader >= cached: the loader keeps up")
    res["projected_hours"] = args.steps / res["real_step_s"] / 3600  # --steps at the real speed
    print(json.dumps(res, indent=1), flush=True)
    if args.bench_out:
        Path(args.bench_out).write_text(json.dumps(res, indent=1))
    return res


def main():
    args = parse()
    dev = torch.device(args.device)
    if dev.type == "cpu":
        torch.set_num_threads(args.threads)
    steps = args.steps
    ckpts = sorted({int(x) for x in args.ckpt_steps.split(",") if x} | {steps})
    if args.freeze_encoder and not args.init_encoder:
        raise SystemExit("--freeze-encoder needs --init-encoder (K5 keeps the LeWM run1 encoder fixed)")
    name = f"{'k5_' if args.freeze_encoder else 'k2_' if args.init_encoder else ''}arm{args.arm}_s{args.seed}"
    out_dir = Path(args.out) if args.out else C.TRAIN_RUNS / name
    log_path = out_dir / "log.jsonl"
    t_start = time.time()

    # data
    norm = C.GpuNormalizer() if args.gpu_normalize else None
    ds = C.load_clip_dataset(args.h5, transform=None if args.gpu_normalize else C.cpu_transform())
    acol = ds.get_col_data("action")
    assert (acol == 0).all(), "the action column is not all zero: this code feeds a zero action, as the LeWM runs did"
    train_idx, val_idx = C.split_clips(len(ds), args.seed)
    if args.max_clips:
        train_idx, val_idx = train_idx[: args.max_clips], val_idx[: max(2 * args.batch, args.max_clips // 9)]
    per_epoch = len(train_idx) // args.batch

    # model
    model = C.build_model(args.arm, seed=args.seed)
    init_rec = None
    if args.init_encoder:  # K2: only the encoder values are replaced, after the model was built as in LH-P
        init_rec = C.init_encoder_from(model, args.init_encoder, args.init_encoder_sha256 or None)
        print(f"init encoder from {init_rec['weights']}: {init_rec['encoder_tensors']} tensors, file sha256 {init_rec['weights_sha256']}, "
              f"encoder sha256 {init_rec['encoder_sha256']}, {init_rec['keys_not_copied']} keys outside the encoder not copied", flush=True)
    freeze_rec = None
    if args.freeze_encoder:  # K5: after the K2 transfer, nothing else changes
        n_train, n_frozen = freeze_encoder(model)
        freeze_rec = {"requires_grad": False, "in_optimizer": False, "eval_mode": True, "trainable_parameters": n_train, "frozen_parameters": n_frozen,
                      "encoder_sha256_start": encoder_sha(model)}
        print(f"freeze encoder: {n_frozen} parameters fixed, {n_train} trainable", flush=True)
    model = model.to(dev)
    sigreg = C.build_sigreg().to(dev)
    train_mode(model, args.freeze_encoder)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad] if args.freeze_encoder else model.parameters(), lr=args.lr, weight_decay=args.wd)
    n_par = sum(p.numel() for p in model.parameters())

    if args.bench:
        print(f"bench: arm {args.arm}, {n_par / 1e6:.2f}M parameters, {len(ds)} clips, {per_epoch} steps per epoch", flush=True)
        run_bench(model, sigreg, opt, ds, train_idx, args, dev, norm)
        return

    start = 0
    last = out_dir / "last.pt"
    if args.resume and last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start = int(ck["step"])
        torch.manual_seed(args.seed * 7919 + start)
        print(f"resume from step {start}", flush=True)
    elif (out_dir / "config.json").exists():
        raise SystemExit(f"{out_dir} has a config.json already: use --resume, another --out, or move the folder")
    out_dir.mkdir(parents=True, exist_ok=True)
    if start == 0:
        cfg = {"arm": args.arm, "seed": args.seed, "latent": C.LATENT, "enc_dim": C.ENC_DIM, "clip": C.CLIP, "steps": steps, "batch": args.batch,
               "lr": args.lr, "wd": args.wd, "clip_norm": args.clip, "sched": args.sched, "precision": args.precision,
               "sigreg_weight": C.SIGREG_WEIGHT, "sigreg": C.SIGREG_KW, "momentum_weight": C.MOMENTUM_WEIGHT, "ham_flow": C.HAM_KW if args.arm != "C" else None,
               "h5": str(args.h5), "ckpt_steps": ckpts, "clips": len(ds), "train_clips": len(train_idx), "val_clips": len(val_idx), "steps_per_epoch": per_epoch,
               "gpu_normalize": args.gpu_normalize, "workers": args.workers, "parameters": n_par, "lehami_commit": C.LEHAMI_COMMIT,
               "torch": torch.__version__, "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
               "code_sha256": {f: C.sha256_of(C.HERE / f, 16) for f in ("lh_common.py", "train_lehami.py")},
               "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "smoke_img_size": args.smoke_img_size, "max_clips": args.max_clips}
        if init_rec:  # K2 only: the default (LH-P) config has these two keys too little, nothing else differs
            cfg["init_encoder"] = init_rec
            cfg["host"] = socket.gethostname()
        if freeze_rec:  # K5 only
            cfg["freeze_encoder"] = freeze_rec
        (out_dir / "config.json").write_text(json.dumps(cfg, indent=1))
    print(f"run {name}: {n_par / 1e6:.2f}M parameters, {len(train_idx)} train clips ({per_epoch} steps per epoch), {steps} steps, sched {args.sched}, "
          f"lr {args.lr}, {args.precision}, workers {args.workers}, gpu-normalize {args.gpu_normalize}", flush=True)

    loader, sampler = make_loader(ds, train_idx, args, start, steps, dev)
    it = iter(loader)
    buf, t_log, step = [], time.time(), start

    def emit(rec):
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def save(path, obj):
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(obj, tmp)
        os.replace(tmp, path)

    for step in range(start, steps):
        lr = C.lr_at(args.sched, step, steps, args.lr)
        for g in opt.param_groups:
            g["lr"] = lr
        pix, act = prepare(next(it), dev, norm, args)
        with autocast(args, dev):
            out = C.lehami_loss(model, sigreg, pix, act)
        opt.zero_grad(set_to_none=True)
        out["loss"].backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        opt.step()
        buf.append(log_vector(out, gn))
        done = step + 1
        if done % args.log_every == 0 or done == steps:
            v = torch.stack(buf).mean(0).tolist()  # the only host sync of the loop
            rec = {"kind": "train", "step": done, "lr": C.lr_at(args.sched, done, steps, args.lr), "lr_last_step": lr, **dict(zip(C.LOG_KEYS + ("grad_norm",), v)),
                   "sec_per_step": (time.time() - t_log) / len(buf), "elapsed_s": time.time() - t_start}
            buf, t_log = [], time.time()
            emit(rec)
            print(f"step {done:6d} lr {rec['lr']:.2e} loss {rec['loss']:.4f} pos {rec['pos_loss']:.4f} mom {rec['mom_loss']:.4f} sigreg {rec['sigreg_loss']:.3f} "
                  f"gn {rec['grad_norm']:.2f} {1 / rec['sec_per_step']:.2f} step/s", flush=True)
            if not all(math.isfinite(x) for x in v):
                (out_dir / "NONFINITE").write_text(f"non-finite loss in the {args.log_every} steps ending at step {done}\n")
                raise SystemExit(f"non-finite loss at step {done}")
        if args.val_every and done % args.val_every == 0 and done != steps:
            vr = validate(model, sigreg, ds, val_idx, args, dev, norm)
            if vr:
                emit({"kind": "val", "step": done, **vr})
                print(f"  val  {done:6d} loss {vr['loss']:.4f} pos {vr['pos_loss']:.4f} mom {vr['mom_loss']:.4f} rank q {vr['eff_rank_q']:.1f} p {vr['eff_rank_p']:.1f}", flush=True)
        if done in ckpts:
            if freeze_rec:  # K5: the encoder must be the one of the start
                es = encoder_sha(model)
                emit({"kind": "encoder_check", "step": done, "encoder_sha256": es, "same_as_start": es == freeze_rec["encoder_sha256_start"],
                      "encoder_training": model.encoder.training})
                if es != freeze_rec["encoder_sha256_start"] or model.encoder.training:
                    (out_dir / "ENCODER_CHANGED").write_text(f"step {done}: encoder sha256 {es}, training mode {model.encoder.training}\n")
                    raise SystemExit(f"K5: the frozen encoder changed or is in train mode at step {done}")
            save(out_dir / f"weights_step{done}.pt", model.state_dict())
            print(f"saved weights_step{done}.pt", flush=True)
        if args.save_every and done % args.save_every == 0 and done != steps:
            save(last, {"model": model.state_dict(), "opt": opt.state_dict(), "step": done, "args": vars(args)})
    vr = validate(model, sigreg, ds, val_idx, args, dev, norm)
    if vr:
        emit({"kind": "val", "step": steps, **vr})
        print(f"  val  {steps:6d} loss {vr['loss']:.4f} pos {vr['pos_loss']:.4f} mom {vr['mom_loss']:.4f} rank q {vr['eff_rank_q']:.1f} p {vr['eff_rank_p']:.1f}", flush=True)
    (out_dir / "TRAIN_DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n")
    print("TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
