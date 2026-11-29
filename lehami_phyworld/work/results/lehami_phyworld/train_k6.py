"""K6 training: K5's LeHami recipe on DINO-WM's frozen DINOv2, from the stored features (notes/lehami.md "## K6", sha256 8451b6bee577af4e; Coder 2026-11-29).

  python -I results/lehami_phyworld/train_k6.py --input cls|patchmean --arm A|B --seed 0|1 [--device cuda] [--out DIR] [--resume] [--bench N]

Run folder train_runs/lehami_phyworld/k6_<cls|mean>_arm<A>_s<seed>: config.json, stats.npz (the input's mu, sd), log.jsonl, weights_step30000.pt,
weights_step61170.pt (state dict: projector, action encoder, predictor), last.pt (resume), TRAIN_DONE.
What is train_lehami.py's (K5) and is kept: lh_common.lehami_loss (Eq. 5: anchor frame 3 with the SG-causal p of frames 0..3, 8 self-fed steps, MSE of q and of
  the SG-centred p, SIGReg 0.25 on q of frames 2..T-3), the zero action, the clip list of parabola_train.h5 (570,000 clips of 14 frames) with
  lh_common.split_clips(seed) and lh_common.StepBatchSampler(seed) (the same clip indices per step as K5 of the same seed), AdamW lr 5e-5, wd 1e-3,
  lh_common.lr_at "step" (warmup 1 % = 611 steps, then cosine), 61,170 steps, batch 32, grad-norm clip 1.0, bf16 autocast, log every 200, validation every 5,000
  steps on the first 50 batches of the validation clips, checkpoints at 30,000 and 61,170.
What changes: the frames are the standardized stored features of the clip's video and frames (k6_common.Features, stats of the training features), fed
  to lehami_loss with encode = identity, so z = projector(feature) is q; the model is k6_common.build_model (no ViT). No data loader workers: the features
  sit on the device.
Start checks (in config.json; a failed one stops before training): k6_common.check_clip_index (the dataset's clip list is (i // 19, i % 19)); batch_read (the
  features of the first 3 batches equal the clip's video and frames standardized from the npz, bit for bit); for --input cls the stats equal
  results/lewm_phyworld/frozen_dinov2/run_s0/stats.npz bit for bit. Recorded: projector_init_sha256 (step 0), recipe_vs_k5 (the keys that differ from the K5
  config of the same arm and seed, k6_common.recipe_diff).
--bench N: N steps timed, nothing written but --bench-out. --config-only: the start checks and config.json, nothing trained.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import k6_common as K  # noqa: E402
import lh_common as C  # noqa: E402


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, choices=K.INPUTS)
    ap.add_argument("--arm", required=True, choices=("A", "B"))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=61170)
    ap.add_argument("--ckpt-steps", default="30000,61170")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--sched", default="step", choices=("step", "const"))
    ap.add_argument("--precision", default="bf16", choices=("bf16", "fp32"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default=None)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--val-every", type=int, default=5000)
    ap.add_argument("--val-batches", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=5000)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--bench", type=int, default=0)
    ap.add_argument("--bench-out", default=None)
    ap.add_argument("--feat-train", default=str(K.FEAT["train"]))
    ap.add_argument("--feat-eval", default=str(K.FEAT["eval"]))
    ap.add_argument("--max-clips", type=int, default=0, help="smoke test: the first N clips of the train split")
    ap.add_argument("--no-clip-check", action="store_true", help="tests with made-up features: skip the dataset clip check and the cls stats check")
    ap.add_argument("--config-only", action="store_true", help="the start checks and config.json (with recipe_vs_k5), then stop: nothing is trained")
    return ap.parse_args(argv)


def autocast(args, dev):
    return torch.autocast(dev.type, dtype=torch.bfloat16, enabled=args.precision == "bf16" and dev.type == "cuda")


def batch_of(Z, idx, dev):
    """Z (V, 32, 384) on the device, clip indices -> features (B, 14, 384), zero action (B, 14, 1)"""
    v, fr = K.clip_windows(idx)
    v_t, fr_t = torch.as_tensor(v, device=Z.device), torch.as_tensor(fr, device=Z.device)
    x = Z[v_t[:, None], fr_t]
    return x, torch.zeros(x.shape[0], x.shape[1], 1, device=dev)


def ident(x):
    return x


def validate(model, sigreg, Z, val_idx, args, dev):
    model.eval()
    idx = val_idx[: args.val_batches * args.batch]
    acc, rk = [], []
    with torch.no_grad():
        for i in range(0, len(idx) - args.batch + 1, args.batch):
            x, act = batch_of(Z, idx[i: i + args.batch], dev)
            with autocast(args, dev):
                out = C.lehami_loss(model, sigreg, x, act, encode=ident, diag=True)
            acc.append(torch.stack([out[k].float() for k in C.LOG_KEYS]))
            rk.append(torch.stack([out["eff_rank_q"], out["eff_rank_p"]]))
    model.train()
    if not acc:
        return None
    v, r = torch.stack(acc).mean(0).tolist(), torch.stack(rk).mean(0).tolist()
    return {**dict(zip(C.LOG_KEYS, v)), "eff_rank_q": r[0], "eff_rank_p": r[1], "batches": len(acc)}


def main(argv=None):
    args = parse(argv)
    dev = torch.device(args.device)
    torch.set_num_threads(args.threads)
    steps = args.steps
    ckpts = sorted({int(x) for x in args.ckpt_steps.split(",") if x} | {steps})
    out_dir = Path(args.out) if args.out else C.TRAIN_RUNS / K.run_name(args.input, args.arm, args.seed)
    t_start = time.time()
    raw = K.load_feature("train", args.input, args.feat_train)
    mu, sd = K.stats(raw)
    Z = torch.from_numpy(K.standardized(raw, mu, sd)).to(dev)
    del raw
    n_clips = Z.shape[0] * K.PER_VIDEO
    clip_check = {"skipped": True} if args.no_clip_check else K.check_clip_index()
    if not args.no_clip_check and not (clip_check["passed"] and clip_check["videos"] == Z.shape[0] and clip_check["clips"] == n_clips):
        raise SystemExit(f"the clip list does not match the features: {clip_check}, {Z.shape[0]} feature videos")
    train_idx, val_idx = C.split_clips(n_clips, args.seed)
    if args.max_clips:
        train_idx, val_idx = train_idx[: args.max_clips], val_idx[: max(2 * args.batch, args.max_clips // 9)]
    per_epoch = len(train_idx) // args.batch
    checks = {"clip_index": clip_check}
    if args.input == "cls" and not args.no_clip_check:
        fz = np.load(K.FROZEN_S0_STATS)
        same = bool(np.array_equal(fz["mu"], mu) and np.array_equal(fz["sd"], sd))
        checks["cls_stats_equal_frozen_run_s0"] = {"passed": same, "file": str(K.FROZEN_S0_STATS), "sha256": K.sha256(K.FROZEN_S0_STATS)}
        if not same:
            raise SystemExit("the cls stats differ from frozen_dinov2 run_s0's stats.npz")
    raw_chk = K.load_feature("train", args.input, args.feat_train)
    sam = iter(C.StepBatchSampler(train_idx, args.batch, args.seed, 0, 3))
    ok = True
    for _ in range(3):
        b = next(sam)
        x, _ = batch_of(Z, b, dev)
        v, fr = K.clip_windows(b)
        ok = ok and bool(np.array_equal(x.cpu().numpy(), K.standardized(raw_chk[v[:, None], fr], mu, sd)))
    del raw_chk
    checks["batch_read"] = {"passed": ok, "batches": 3}
    if not ok:
        raise SystemExit("the batch features differ from the npz")
    model = K.build_model(args.arm, seed=args.seed).to(dev)
    proj_sha = K.state_sha256(model.projector.state_dict())
    model.train()
    sigreg = C.build_sigreg().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    n_par = sum(p.numel() for p in model.parameters())
    if args.bench:
        it = iter(C.StepBatchSampler(train_idx, args.batch, args.seed, 0, args.bench + 5))
        for i in range(args.bench + 5):
            if i == 5:
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.time()
            x, act = batch_of(Z, next(it), dev)
            with autocast(args, dev):
                o = C.lehami_loss(model, sigreg, x, act, encode=ident)
            opt.zero_grad(set_to_none=True)
            o["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            opt.step()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        sps = args.bench / (time.time() - t0)
        rec = {"input": args.input, "arm": args.arm, "steps_per_s": sps, "hours_for_run": steps / sps / 3600, "parameters": n_par,
               "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"}
        print(json.dumps(rec), flush=True)
        if args.bench_out:
            K.write_json(args.bench_out, rec)
        return 0
    start, last = 0, out_dir / "last.pt"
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
        np.savez(out_dir / "stats.npz", mu=mu, sd=sd)
        cfg = {"k6": True, "input": args.input, "arm": args.arm, "seed": args.seed, "latent": C.LATENT, "enc_dim": K.DIM, "clip": C.CLIP, "steps": steps,
               "batch": args.batch, "lr": args.lr, "wd": args.wd, "clip_norm": args.clip, "sched": args.sched, "precision": args.precision,
               "sigreg_weight": C.SIGREG_WEIGHT, "sigreg": C.SIGREG_KW, "momentum_weight": C.MOMENTUM_WEIGHT, "ham_flow": C.HAM_KW,
               "features": {"train": args.feat_train, "train_sha256": K.sha256(args.feat_train), "eval": args.feat_eval, "eval_sha256": K.sha256(args.feat_eval),
                            "key": args.input, "standardization": "frozen_dinov2.py: per-dim mean and population std over all training frames",
                            "stats_sha256": K.sha256(out_dir / "stats.npz")},
               "h5": str(C.TRAIN_H5), "ckpt_steps": ckpts, "clips": n_clips, "train_clips": len(train_idx), "val_clips": len(val_idx), "steps_per_epoch": per_epoch,
               "start_checks": checks, "projector_init_sha256": proj_sha, "parameters": n_par, "lehami_commit": C.LEHAMI_COMMIT, "torch": torch.__version__,
               "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu", "host": os.uname().nodename,
               "code_sha256": {f: K.sha256(C.HERE / f, 16) for f in ("lh_common.py", "k6_common.py", "train_k6.py")}}
        k5p = C.TRAIN_RUNS / f"k5_arm{args.arm}_s{args.seed}" / "config.json"
        cfg["recipe_vs_k5"] = {"k5_config": str(k5p), "differences": K.recipe_diff(cfg, json.loads(k5p.read_text()))} if k5p.exists() else {"k5_config": None}
        K.write_json(out_dir / "config.json", cfg)
        if args.config_only:
            print(f"config written to {out_dir / 'config.json'}; start checks: " + ", ".join(f"{k} {'passed' if v.get('passed', True) else 'FAILED'}" for k, v in checks.items()), flush=True)
            return 0
    log = open(out_dir / "log.jsonl", "a")

    def emit(rec):
        log.write(json.dumps(rec) + "\n")
        log.flush()

    def save(path, obj):
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(obj, tmp)
        os.replace(tmp, path)

    it = iter(C.StepBatchSampler(train_idx, args.batch, args.seed, start, steps))
    buf, t_log = [], time.time()
    for step in range(start, steps):
        lr = C.lr_at(args.sched, step, steps, args.lr)
        for g in opt.param_groups:
            g["lr"] = lr
        x, act = batch_of(Z, next(it), dev)
        with autocast(args, dev):
            out = C.lehami_loss(model, sigreg, x, act, encode=ident)
        opt.zero_grad(set_to_none=True)
        out["loss"].backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        opt.step()
        buf.append(torch.stack([out[k].detach().float() for k in C.LOG_KEYS] + [gn.detach().float()]))
        done = step + 1
        if done % args.log_every == 0 or done == steps:
            v = torch.stack(buf).mean(0).tolist()
            rec = {"kind": "train", "step": done, "lr": C.lr_at(args.sched, done, steps, args.lr), "lr_last_step": lr, **dict(zip(C.LOG_KEYS + ("grad_norm",), v)),
                   "sec_per_step": (time.time() - t_log) / len(buf), "elapsed_s": time.time() - t_start}
            buf, t_log = [], time.time()
            emit(rec)
            print(f"step {done:6d} lr {rec['lr']:.2e} loss {rec['loss']:.4f} {1 / rec['sec_per_step']:.1f} step/s", flush=True)
            if not all(math.isfinite(x_) for x_ in v):
                (out_dir / "NONFINITE").write_text(f"non-finite loss in the {args.log_every} steps ending at step {done}\n")
                raise SystemExit(f"non-finite loss at step {done}")
        if args.val_every and done % args.val_every == 0 and done != steps:
            vr = validate(model, sigreg, Z, val_idx, args, dev)
            if vr:
                emit({"kind": "val", "step": done, **vr})
        if done in ckpts:
            save(out_dir / f"weights_step{done}.pt", model.state_dict())
            print(f"saved weights_step{done}.pt", flush=True)
        if args.save_every and done % args.save_every == 0 and done != steps:
            save(last, {"model": model.state_dict(), "opt": opt.state_dict(), "step": done, "args": vars(args)})
    vr = validate(model, sigreg, Z, val_idx, args, dev)
    if vr:
        emit({"kind": "val", "step": steps, **vr})
    (out_dir / "TRAIN_DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n")
    print("TRAIN_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
