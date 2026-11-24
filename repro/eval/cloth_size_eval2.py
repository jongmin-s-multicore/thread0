"""Cloth-size experiment, evaluation with the centre keys (cloth_sim: PyFleX Cloth Move with nine cloth sizes).

cloth_size_eval.py plus the keys that measure the motion of the cloth and of the blue gripper ball apart from the size of the cloth.
The old file is not changed. Every old key is computed by the same operations in the same order, so a run on the same checkpoints and the
same GPU type gives the same numbers (pixel counts are integers). Helper functions are imported from cloth_size_eval.py.

Keys saved per size (arrays are (episodes, 13): model steps 0..12 of 5 frames, NaN where undefined). <m> is the label of a model.
Old keys, unchanged: kf, names, px/{real, recon, <m>}, iou/{recon, <m>}, ahead1/<m>, ahead5/<m>, mse/<m>, mmse/<m>, zr/<m>, z1/copy, z1/<m>.
  ahead1/<m> is the cloth pixel count of the frame predicted from the real frame one model step earlier (index = the predicted step, NaN at step 0).
  z1/copy is mean over patches and dims of (z_k - z_{k-1})^2, z1/<m> is the same for (zhat_k - z_k)^2, zhat_k predicted from the real z_{k-1}.
New keys (the names of Appendix A.2 of results/lab/design/20261112_cloth_multisize/design.md):
  cx/real, cy/real, cx/recon, cy/recon, cx/<m>, cy/<m>   centre (x, y) of the cloth mask in the 224 x 224 frame: real frame, encoder -> decoder of the
                                                         real frame, rollout from the first real frame. NaN when the mask has fewer than 6 pixels.
  cx1/<m>, cy1/<m>                                       the same for the one-step prediction, index = the predicted step (NaN at step 0)
  bpx/<kind>, bx/<kind>, by/<kind>  (kind real, recon, <m>)   pixel count and centre of the blue gripper ball, as above
  bpx1/<m>, bx1/<m>, by1/<m>                             the blue ball in the one-step prediction
  zb/<m>   one step, step k: mean over patches and dims of (zhat_k - z_{k-1}) . (z_k - z_{k-1})
  zc/<m>   one step, step k: mean over patches and dims of (zhat_k - z_{k-1})^2
  identity (checked by results/lab/cloth_multisize/check_eval.py): z1/<m> = z1/copy - 2 zb/<m> + zc/<m>, and z1/copy is the sum of (z_k - z_{k-1})^2
meta (json string): models {label: [name, epoch]}, checkpoints {label: {path, bytes, sha256}}, sizes, H, frameskip, hw, device, gpu_name, torch,
  script_sha256, git_head, args, no_ahead5, max_abs_recon_difference_between_models, elapsed_s.

The red ball is not measured. Step 0 of the rollout is the encoder -> decoder of frame 0 for every model. No autocast and no TF32 setting is
made here, as in the old file.

usage (cwd = repo root, env sourced):
  python repro/eval/cloth_size_eval2.py <out.npz> --models s0_e15=train_cloth_sim_h1f5:15,a026_e10=train_cloth_sim_h1f5_a026:10
         [--sizes a026,a040,...] [--max_eps N] [--no_ahead5] [--device cuda]
  --max_eps N   the first N test episodes of every size (same episodes as the old evaluation)
  --no_ahead5   leave out the frames predicted from five steps earlier (ahead5/<m>); the other keys do not change
  --device cpu  for small checks on a machine without a free GPU (slow). The repo's ViT mask is built on 'cuda' when a predictor is
                constructed; the checkpoints here hold pickled predictors, so loading needs no patch.
The output file is written to a temporary name and moved into place at the end.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import hydra

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "repro", "eval"))
from datasets.acwm_phys_dset import ACWMPhysDataset
from eval_acwm_phys import Episode, OBS_HW
from eval_acwm_phys_quant import measure
from cloth_size_eval import SIZES, ahead, iou, load_model, to_u8


def objects(frames_u8):
    """cloth and blue ball of every frame -> {key: (n,) float}, cloth masks (n, h, w). Centres are NaN below MIN_PX pixels (eval_acwm_phys_quant.blob)."""
    res = [measure("cloth_sim", im) for im in frames_u8]
    col = lambda obj, i: np.array([r[0][obj][i] for r in res], float)
    return ({"px": col("cloth", 0), "cx": col("cloth", 1), "cy": col("cloth", 2), "bpx": col("blue", 0), "bx": col("blue", 1), "by": col("blue", 2)},
            np.stack([r[1]["cloth"] for r in res]))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=os.path.dirname(os.path.abspath(__file__)), timeout=20).stdout.strip()
    except Exception:
        return ""


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--models", required=True, help="label=model_name:epoch,...")
    ap.add_argument("--sizes", default=",".join(SIZES))
    ap.add_argument("--max_eps", type=int, default=0)
    ap.add_argument("--no_ahead5", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    dev, t_start = args.device, time.time()
    spec = {}
    for m in args.models.split(","):
        lab, rest = m.split("=")
        spec[lab] = (rest.split(":")[0], int(rest.split(":")[1]))
    models, cfg, ckpts = {}, None, {}
    for lab, (name, ep) in spec.items():
        models[lab], c = load_model(name, ep, dev)
        cfg = cfg or c
        path = os.path.join(os.environ["DINO_TRAIN"], "outputs", name, "checkpoints", f"model_{ep}.pth")
        ckpts[lab] = {"path": path, "bytes": os.path.getsize(path), "sha256": sha256(path)}
    H, f, hw = cfg.num_hist, cfg.frameskip, OBS_HW["cloth_sim"]
    ds = cfg.env.dataset
    tf = hydra.utils.instantiate(ds.transform)
    kw = dict(normalize_action=cfg.normalize_action, action_dims=list(ds.action_dims), action_format=ds.action_format)
    train = ACWMPhysDataset(ds.data_path, "ind_train", **kw)
    first = next(iter(models.values()))
    up = lambda p: F.interpolate((p.clamp(-1, 1) + 1) / 2, size=hw, mode="bilinear", align_corners=False).permute(0, 2, 3, 1).cpu().numpy()
    ahead_steps = (1,) if args.no_ahead5 else (1, 5)
    out, recon_gap = {}, 0.0
    for size in args.sizes.split(","):
        d = ACWMPhysDataset(ds.data_path, f"{size}_test", transform=tf, action_stats=(train.action_mean, train.action_std), **kw)
        eps = range(len(d.video_names)) if not args.max_eps else range(min(args.max_eps, len(d.video_names)))
        rows = []
        for n_, e in enumerate(eps):
            ep = Episode(d, e, tf, hw)
            kf = min(len(ep.act) // f, (ep.n_obs - 1) // f) + 1
            fo = ep.vis[: f * (kf - 1) + 1 : f]  # (kf, 3, 224, 224)
            fa = ep.act[: f * (kf - 1)].reshape(kf - 1, -1)
            gt = ep.vis_hw[f * np.arange(kf)]
            w = 0.01 + np.abs(gt - gt[0][None]).max(axis=(0, 3))  # motion mask over the whole episode
            zero = lambda b, t: torch.zeros(b, t, 1, device=dev)
            z_real = first.encode_obs({"visual": fo[None].to(dev), "proprio": zero(1, kf)})
            rec = first.decode_obs(z_real)[0]["visual"][0]
            o_real, m_real = objects(to_u8(fo))
            o_rec, m_rec = objects(to_u8(rec))
            r = {"kf": kf, "px/real": o_real["px"], "px/recon": o_rec["px"], "iou/recon": iou(m_rec, m_real),
                 "z1/copy": np.concatenate([np.full(1, np.nan), ((z_real["visual"][0, 1:] - z_real["visual"][0, :-1]) ** 2).mean((1, 2)).float().cpu().numpy()])}
            for kind, o in (("real", o_real), ("recon", o_rec)):
                for k in ("cx", "cy", "bpx", "bx", "by"):
                    r[f"{k}/{kind}"] = o[k]
            for lab, model in models.items():
                if model is not first:
                    zr2 = model.encode_obs({"visual": fo[None].to(dev), "proprio": zero(1, kf)})
                    recon_gap = max(recon_gap, float((model.decode_obs(zr2)[0]["visual"][0] - rec).abs().max()))
                z_roll, _ = model.rollout({"visual": fo[None, :H].to(dev), "proprio": zero(1, H)}, fa[None].to(dev))
                p = model.decode_obs(z_roll)[0]["visual"][0]
                o_roll, mk = objects(to_u8(p))
                r[f"px/{lab}"], r[f"iou/{lab}"] = o_roll["px"], iou(mk, m_real)
                for k in ("cx", "cy", "bpx", "bx", "by"):
                    r[f"{k}/{lab}"] = o_roll[k]
                err = (up(p[H:]) - gt[H:]) ** 2
                r[f"mse/{lab}"] = np.concatenate([np.full(H, np.nan), err.mean((1, 2, 3))])
                r[f"mmse/{lab}"] = np.concatenate([np.full(H, np.nan), (w[None, :, :, None] * err).sum((1, 2, 3)) / (w.sum() * 3)])
                r[f"zr/{lab}"] = ((z_roll["visual"][0] - z_real["visual"][0]) ** 2).mean((1, 2)).float().cpu().numpy()
                for n in ahead_steps:
                    s0, zk = ahead(model, fo, fa, H, n, dev)
                    xk = model.decode_obs(zk)[0]["visual"][:, 0]
                    o_one, _ = objects(to_u8(xk))
                    r[f"ahead{n}/{lab}"] = np.concatenate([np.full(s0, np.nan), o_one["px"]])
                    if n == 1:
                        zt = z_real["visual"][0, s0:]
                        r[f"z1/{lab}"] = np.concatenate([np.full(s0, np.nan), ((zk["visual"][:, 0] - zt) ** 2).mean((1, 2)).float().cpu().numpy()])
                        dp = zk["visual"][:, 0] - z_real["visual"][0, s0 - 1 : kf - 1]  # predicted change from the real frame one step earlier
                        dr = zt - z_real["visual"][0, s0 - 1 : kf - 1]  # real change
                        r[f"zb/{lab}"] = np.concatenate([np.full(s0, np.nan), (dp * dr).mean((1, 2)).float().cpu().numpy()])
                        r[f"zc/{lab}"] = np.concatenate([np.full(s0, np.nan), (dp * dp).mean((1, 2)).float().cpu().numpy()])
                        for k in ("cx", "cy", "bpx", "bx", "by"):
                            r[f"{k}1/{lab}"] = np.concatenate([np.full(s0, np.nan), o_one[k]])
            rows.append(r)
            if n_ % 25 == 0:
                print(f"[{size}] {n_}/{len(eps)} {time.time() - t_start:.0f}s", flush=True)
        K = max(r["kf"] for r in rows)
        for k in rows[0]:
            if k == "kf":
                out[f"{size}/kf"] = np.array([r["kf"] for r in rows])
            else:
                out[f"{size}/{k}"] = np.stack([np.concatenate([r[k], np.full(K - len(r[k]), np.nan)]) for r in rows])
        out[f"{size}/names"] = np.array([d.video_names[e] for e in eps])
    me = os.path.abspath(__file__)
    out["meta"] = np.array(json.dumps({
        "models": {k: list(v) for k, v in spec.items()}, "checkpoints": ckpts, "H": int(H), "frameskip": int(f), "hw": list(hw), "sizes": args.sizes.split(","),
        "device": dev, "gpu_name": torch.cuda.get_device_name(0) if dev.startswith("cuda") else "cpu", "torch": torch.__version__,
        "script": os.path.basename(me), "script_sha256": sha256(me), "git_head": git_head(), "args": vars(args), "no_ahead5": bool(args.no_ahead5),
        "max_abs_recon_difference_between_models": recon_gap, "elapsed_s": round(time.time() - t_start)}))
    tmp = args.out + ".tmp.npz"
    np.savez_compressed(tmp, **out)
    os.replace(tmp, args.out)
    print("max |recon(model) - recon(first model)| =", recon_gap)
    print("wrote", args.out, f"{time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
