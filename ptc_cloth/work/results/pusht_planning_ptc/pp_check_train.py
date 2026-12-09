"""PushT planning: the training-side checks of design 8 (Coder 2026-12-06). dino_wm env, GPU (CPU for tests).

vcache    V-cache: 64 frames (32 of the used training trajectories, 32 of the validation trajectories; trajectory and cached frame drawn with
          numpy default_rng(0)) are encoded again the DINO-WM way (the dataset's frames and transform, PushTDataset.get_frames; the public model's
          encode_obs: encoder_transform Resize(224), DINOv2 vits14 x_norm_patchtokens) and compared with the cache rows. Per frame the relative difference
          ||new - cache|| / ||cache|| (Frobenius, float32 of the float16 cache); passed when the largest is <= 1e-2 (design 8).
deqloss   V-deq-loss: one batch of 8 D-eq windows (drawn with default_rng(0) from the training windows): pp_models.deq_loss on the cache tokens against
          VWorldModel.forward's z_loss on the images of the same frames, with the same weights (pp_models.DEq seed 0, the public proprio encoder, the public
          DINOv2; decoder none), both in eval mode (dropout off). Passed when |a - b| / |b| <= 1e-3 (design 8). A non-trivial check: a second D-eq with seed 1
          gives another loss (recorded).
usage (cwd anywhere): python results/pusht_planning_ptc/pp_check_train.py vcache --out runs/pusht_planning_ptc/stage0/v_cache.json [--device cuda]
                      python results/pusht_planning_ptc/pp_check_train.py deqloss --out runs/pusht_planning_ptc/stage0/v_deq_loss.json [--device cuda]
Never overwritten. Only differences and flags are printed.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pp_common as P  # noqa: E402

TOL_CACHE, TOL_LOSS, N_FRAMES, N_WIN = 1e-2, 1e-3, 64, 8


def public_model(dev):
    """the public PushT VWorldModel (plan.load_model) for its encode_obs"""
    from plan import load_model
    cfg = P.public_cfg()
    m = load_model(P.PUB / "checkpoints" / "model_latest.pth", cfg, cfg.num_action_repeat, dev)
    m.eval()                      # VWorldModel.eval returns None
    return m, cfg


def dataset(split, cfg):
    import hydra
    from datasets.pusht_dset import PushTDataset
    tf = hydra.utils.instantiate(cfg.env.dataset.transform)
    return PushTDataset(data_path=str(P.DATA / {"train": "train", "valid": "val"}[split]), transform=tf)


def cmd_vcache(a):
    import torch
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    t0 = time.time()
    dev = torch.device(a.device)
    model, cfg = public_model(dev)
    rng = np.random.default_rng(0)
    rows = []
    for split, n in (("train", N_FRAMES // 2), ("valid", N_FRAMES // 2)):
        cache = P.Cache(split)
        ds = dataset(split, cfg)
        pool = P.used_trajectories(cache.seq_len) if split == "train" else np.arange(len(cache.seq_len))
        for _ in range(n):
            i = int(rng.choice(pool))
            raw = int(rng.integers(0, int(cache.n_frames[i]))) * P.FS
            obs, _, _, _ = ds.get_frames(i, [raw])
            with torch.no_grad():
                z = model.encode_obs({"visual": obs["visual"][None].to(dev), "proprio": obs["proprio"][None].to(dev)})["visual"][0, 0].float().cpu().numpy()
            c = np.asarray(cache.tok[cache.rows(i, [raw])[0]], np.float32)
            rows.append({"split": split, "traj": i, "raw": raw, "rel": float(np.linalg.norm(z - c) / np.linalg.norm(c)), "max_abs": float(np.abs(z - c).max()),
                         "rel_half": float(np.linalg.norm(z.astype(np.float16).astype(np.float32) - c) / np.linalg.norm(c))})
    worst = max(r["rel"] for r in rows)
    rec = {"check": "V-cache", "frames": len(rows), "rows": rows, "max_rel": worst, "max_abs": max(r["max_abs"] for r in rows), "tol": TOL_CACHE,
           "passed": bool(worst <= TOL_CACHE), "cache": str(P.CACHE), "device": P.device_record(a.device), "code_sha256": P.sha256(__file__),
           "seconds": round(time.time() - t0, 1)}
    P.write_json(out, rec)
    print(f"V-cache: {len(rows)} frames, largest relative difference {worst:.2e}, passed {rec['passed']}", flush=True)
    return 0 if rec["passed"] else 1


def cmd_deqloss(a):
    import hydra
    import torch
    from einops import rearrange
    import pp_models as M
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    t0 = time.time()
    dev = torch.device(a.device)
    pub, cfg = public_model(dev)
    prop_enc = P.fixed_proprio_encoder(dev)
    cache, tr = P.Cache("train"), P.Traj("train")
    wins = P.deq_windows(tr.seq_len, P.used_trajectories(tr.seq_len))
    pick = wins[np.random.default_rng(0).choice(len(wins), N_WIN, replace=False)]
    ds = dataset("train", cfg)
    vis_c, imgs, props, acts = [], [], [], []
    for i, s in pick:
        i, s = int(i), int(s)
        raw = s + P.FS * np.arange(P.DEQ_FRAMES)
        vis_c.append(torch.from_numpy(np.asarray(cache.tok[cache.rows(i, raw)], np.float32)))
        obs, act, _, _ = ds.get_frames(i, list(range(s, s + P.FS * P.DEQ_FRAMES)))
        imgs.append(obs["visual"][:: P.FS])
        props.append(obs["proprio"][:: P.FS])
        acts.append(rearrange(act, "(n f) d -> n (f d)", n=P.DEQ_FRAMES))
    vis_c, imgs, props, acts = (torch.stack(x).to(dev) for x in (vis_c, imgs, props, acts))
    res = {}
    for seed in (0, 1):
        deq = M.DEq(seed).to(dev).eval()
        with torch.no_grad():
            a_loss = M.deq_loss(deq, prop_enc, vis_c, props, acts)[0].item()
            vwm = hydra.utils.instantiate(cfg.model, encoder=pub.encoder, proprio_encoder=prop_enc, action_encoder=deq.action_encoder, predictor=deq.predictor,
                                          decoder=None, proprio_dim=cfg.proprio_emb_dim, action_dim=cfg.action_emb_dim, concat_dim=cfg.concat_dim,
                                          num_action_repeat=cfg.num_action_repeat, num_proprio_repeat=cfg.num_proprio_repeat).to(dev)
            vwm.eval()
            b_loss = vwm({"visual": imgs, "proprio": props}, acts)[4]["z_loss"].item()
        res[seed] = {"deq_loss_cache": a_loss, "vworldmodel_z_loss_images": b_loss, "rel": abs(a_loss - b_loss) / abs(b_loss)}
    with torch.no_grad():
        props_check = float((prop_enc(props) - pub.proprio_encoder(props)).abs().max())
    rec = {"check": "V-deq-loss", "windows": [[int(i), int(s)] for i, s in pick], "seed0": {"rel": res[0]["rel"]}, "seed1_rel": res[1]["rel"],
           "seeds_differ": res[0]["deq_loss_cache"] != res[1]["deq_loss_cache"], "fixed_vs_public_proprio_encoder_max_abs": props_check, "tol": TOL_LOSS,
           "passed": bool(res[0]["rel"] <= TOL_LOSS and res[0]["deq_loss_cache"] != res[1]["deq_loss_cache"]), "device": P.device_record(a.device),
           "code_sha256": {f: P.sha256(HERE / f) for f in ("pp_check_train.py", "pp_models.py", "pp_common.py")}, "seconds": round(time.time() - t0, 1)}
    P.write_json(out, rec)
    print(f"V-deq-loss: relative difference {res[0]['rel']:.2e} (seed 1: {res[1]['rel']:.2e}), passed {rec['passed']}", flush=True)
    return 0 if rec["passed"] else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("vcache", "deqloss"):
        s = sub.add_parser(n)
        s.add_argument("--out", required=True)
        s.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    return {"vcache": cmd_vcache, "deqloss": cmd_deqloss}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
