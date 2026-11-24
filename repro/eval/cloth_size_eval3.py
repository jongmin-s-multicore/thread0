"""Cloth-size experiment, evaluation with a data root, split names and a start step (size conservation law test: PyFleX Cloth Move cloths beyond the training range).
Design results/lab/design/20261119_size_conservation_law/design.md 5, 6, 7 and 11 (CC3); Engineer's L0 row "CC3 평가 script" (results/lab/shared/engineer/20261119_size_conservation_law.md); Coder 2026-11-19.

cloth_size_eval2.py is cloth_size_eval.py plus the centre keys; this file is cloth_size_eval2.py plus three arguments. The old files are not changed (cloth_size_eval2.py sha256 55be0000...). Helpers are imported
from them (SIZES, ahead, iou, load_model, to_u8 from cloth_size_eval.py; objects, sha256, git_head from cloth_size_eval2.py). Every key is computed by the same operations in the same order as in
cloth_size_eval2.py, so with the defaults (--start_step 0, --root and --split_fmt as in eval2) a run on the same checkpoints, device and episodes gives the same arrays bit for bit (NaN positions included).
The keys and their meaning are those of cloth_size_eval2.py (arrays are (episodes, 13): model steps 0..12 of 5 frames, NaN where undefined): kf, names, px/{real, recon, <m>}, iou/{recon, <m>}, ahead1/<m>, ahead5/<m>, mse/<m>,
mmse/<m>, zr/<m>, z1/copy, z1/<m>, cx|cy/{real, recon, <m>}, cx1|cy1/<m>, bpx|bx|by/{real, recon, <m>}, bpx1|bx1|by1/<m>, zb/<m>, zc/<m>, meta. <m> is the label of a model.

New arguments:
  --root <folder>         the data root (default: the dataset path of the model's config, $DATASET_DIR/cloth_sim as in eval2). The ladder data is $DATASET_DIR/cloth_sim_ladder
                          (results of thread0-clothsim/repro/cloth_sim/gen_ladder.py, with metadata.pt in every split folder).
  --split_fmt <format>    the split folder of a size, with {size} in it (default {size}_test as in eval2). The ladder splits are {size}_test_n1 and {size}_test_n3 (e.g. a010_test_n1, ind_test_n3).
                          The keys of a size stay <size>/... (the size name, not the split name), as in eval2; the splits are listed in the meta.
  --start_step <s>        0 (default): the rollout starts from the first real frame with all the actions, as in eval2. s > 0 (design: 4): the rollout starts from the REAL frame at model step s (frame 5 s)
                          and predicts the steps s+1..12 with the actions s..11. The rollout keys (px, iou, cx, cy, bpx, bx, by, mse, mmse, zr of every <m>) are saved with the same names and shape; their
                          steps 0..s are NaN (step 0 too: the rollout did not start there; the Enc->Dec of the real frames is px/recon) and the steps s+1..12 are the prediction. The keys that do not depend on
                          where the rollout starts (px/real, px/recon, iou/recon, cx|cy|bpx|bx|by/{real, recon}, ahead1, ahead5, z1, zb, zc, the one-step centres, z1/copy) are computed as for s = 0 and are the same
                          arrays. The prediction of step s+1 equals ahead1/<m> at step s+1 (the one-step prediction from the real frame at step s) up to the batch size of the network call (the pixel counts are equal).
  The action statistics stay those of cloth_sim ind_train as in eval2 (the model's own normalisation), whatever the root.
meta (json string) has the keys of eval2 and: start_step, root, split_fmt, splits {size: split}, script_sha256 of this file, imported_scripts {file: sha256} (cloth_size_eval.py, cloth_size_eval2.py), metadata_sha256 {size: sha256 of
the split's metadata.pt}.

usage (cwd = repo root, env sourced):
  python repro/eval/cloth_size_eval3.py <out.npz> --models all9_s1_e30=train_cloth_sim_h1f5_all9_s1:30,... [--sizes a010,a015] [--root $DATASET_DIR/cloth_sim_ladder] [--split_fmt {size}_test_n1]
         [--start_step 4] [--max_eps N] [--no_ahead5] [--device cuda]
  --max_eps N   the first N test episodes of every size
  --no_ahead5   leave out the frames predicted from five steps earlier (ahead5/<m>); the other keys do not change
  --device cpu  for small checks on a machine without a free GPU (slow)
The output file is written to a temporary name and moved into place at the end.
"""
import argparse
import hashlib
import json
import os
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
from cloth_size_eval import SIZES, ahead, iou, load_model, to_u8
from cloth_size_eval2 import objects, sha256, git_head


def embed(values, kf, first):
    """a (kf - first,) array of the steps first..kf-1 into a (kf,) float array that is NaN before it (the rollout keys of --start_step > 0)"""
    out = np.full(kf, np.nan)
    out[first:] = values
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--models", required=True, help="label=model_name:epoch,...")
    ap.add_argument("--sizes", default=",".join(SIZES))
    ap.add_argument("--max_eps", type=int, default=0)
    ap.add_argument("--no_ahead5", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--root", default=None, help="data root (default: the dataset path of the model's config)")
    ap.add_argument("--split_fmt", default="{size}_test", help="split folder of a size, e.g. {size}_test_n1")
    ap.add_argument("--start_step", type=int, default=0, help="model step of the real frame the rollout starts from (0 = eval2)")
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
    s0 = args.start_step
    assert s0 >= 0, "--start_step must be 0 or a model step"
    ds = cfg.env.dataset
    root = args.root or ds.data_path
    tf = hydra.utils.instantiate(ds.transform)
    kw = dict(normalize_action=cfg.normalize_action, action_dims=list(ds.action_dims), action_format=ds.action_format)
    train = ACWMPhysDataset(ds.data_path, "ind_train", **kw)
    first = next(iter(models.values()))
    up = lambda p: F.interpolate((p.clamp(-1, 1) + 1) / 2, size=hw, mode="bilinear", align_corners=False).permute(0, 2, 3, 1).cpu().numpy()
    ahead_steps = (1,) if args.no_ahead5 else (1, 5)
    out, recon_gap = {}, 0.0
    splits, meta_sha = {}, {}
    for size in args.sizes.split(","):
        split = args.split_fmt.format(size=size)
        splits[size] = split
        d = ACWMPhysDataset(root, split, transform=tf, action_stats=(train.action_mean, train.action_std), **kw)
        meta_sha[size] = sha256(os.path.join(root, split, "metadata.pt"))
        eps = range(len(d.video_names)) if not args.max_eps else range(min(args.max_eps, len(d.video_names)))
        rows = []
        for n_, e in enumerate(eps):
            ep = Episode(d, e, tf, hw)
            kf = min(len(ep.act) // f, (ep.n_obs - 1) // f) + 1
            assert s0 + H < kf, f"--start_step {s0} leaves no step to predict ({kf} model frames, {H} context frames)"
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
                if s0 == 0:  # the computation of cloth_size_eval2.py, line for line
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
                else:  # the rollout starts from the real frame at model step s0 and uses the actions s0..; the steps s0+H.. of the episode are predictions, the steps before are NaN
                    z_roll, _ = model.rollout({"visual": fo[None, s0 : s0 + H].to(dev), "proprio": zero(1, H)}, fa[None, s0:].to(dev))
                    p = model.decode_obs(z_roll)[0]["visual"][0]  # (kf - s0, 3, 224, 224): H context frames (the real frames, encoded and decoded), then the predictions of the steps s0+H..kf-1
                    o_roll, mk = objects(to_u8(p))
                    pred = lambda a, o=o_roll: embed(np.asarray(a)[H:], kf, s0 + H)
                    r[f"px/{lab}"], r[f"iou/{lab}"] = pred(o_roll["px"]), pred(iou(mk, m_real[s0:]))
                    for k in ("cx", "cy", "bpx", "bx", "by"):
                        r[f"{k}/{lab}"] = pred(o_roll[k])
                    err = (up(p[H:]) - gt[s0 + H :]) ** 2
                    r[f"mse/{lab}"] = embed(err.mean((1, 2, 3)), kf, s0 + H)
                    r[f"mmse/{lab}"] = embed((w[None, :, :, None] * err).sum((1, 2, 3)) / (w.sum() * 3), kf, s0 + H)
                    r[f"zr/{lab}"] = pred(((z_roll["visual"][0] - z_real["visual"][0, s0:]) ** 2).mean((1, 2)).float().cpu().numpy())
                for n in ahead_steps:
                    st, zk = ahead(model, fo, fa, H, n, dev)
                    xk = model.decode_obs(zk)[0]["visual"][:, 0]
                    o_one, _ = objects(to_u8(xk))
                    r[f"ahead{n}/{lab}"] = np.concatenate([np.full(st, np.nan), o_one["px"]])
                    if n == 1:
                        zt = z_real["visual"][0, st:]
                        r[f"z1/{lab}"] = np.concatenate([np.full(st, np.nan), ((zk["visual"][:, 0] - zt) ** 2).mean((1, 2)).float().cpu().numpy()])
                        dp = zk["visual"][:, 0] - z_real["visual"][0, st - 1 : kf - 1]  # predicted change from the real frame one step earlier
                        dr = zt - z_real["visual"][0, st - 1 : kf - 1]  # real change
                        r[f"zb/{lab}"] = np.concatenate([np.full(st, np.nan), (dp * dr).mean((1, 2)).float().cpu().numpy()])
                        r[f"zc/{lab}"] = np.concatenate([np.full(st, np.nan), (dp * dp).mean((1, 2)).float().cpu().numpy()])
                        for k in ("cx", "cy", "bpx", "bx", "by"):
                            r[f"{k}1/{lab}"] = np.concatenate([np.full(st, np.nan), o_one[k]])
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
    here = os.path.dirname(me)
    out["meta"] = np.array(json.dumps({
        "models": {k: list(v) for k, v in spec.items()}, "checkpoints": ckpts, "H": int(H), "frameskip": int(f), "hw": list(hw), "sizes": args.sizes.split(","),
        "device": dev, "gpu_name": torch.cuda.get_device_name(0) if dev.startswith("cuda") else "cpu", "torch": torch.__version__,
        "script": os.path.basename(me), "script_sha256": sha256(me), "git_head": git_head(), "args": vars(args), "no_ahead5": bool(args.no_ahead5),
        "max_abs_recon_difference_between_models": recon_gap, "elapsed_s": round(time.time() - t_start),
        "start_step": s0, "root": root, "split_fmt": args.split_fmt, "splits": splits, "metadata_sha256": meta_sha,
        "imported_scripts": {fn: sha256(os.path.join(here, fn)) for fn in ("cloth_size_eval.py", "cloth_size_eval2.py")}}))
    tmp = args.out + ".tmp.npz"
    np.savez_compressed(tmp, **out)
    os.replace(tmp, args.out)
    print("max |recon(model) - recon(first model)| =", recon_gap)
    print("wrote", args.out, f"{time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
