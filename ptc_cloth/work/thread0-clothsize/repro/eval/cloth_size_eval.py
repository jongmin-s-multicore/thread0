"""Cloth-size experiment (cloth_sim: PyFleX Cloth Move with nine cloth sizes): every model on the test episodes of every size.

The models share the frozen DINOv2 encoder and the decoder (trained on ind frames only); they differ in the predictor
(ckpt_tools.py build / merge put the predictor weights of predictor_long.py into checkpoints). H = 1 and frameskip 5,
so an episode has 13 model frames (frames 0, 5, ..., 60). Saved per episode, per model step:
  px/<kind>       cloth pixels (224x224, HSV rule of eval_acwm_phys_quant.measure) of real, recon (encoder -> decoder of the
                  real frame) and of every model's rollout from the first real frame with all actions
  iou/<kind>      cloth-mask IoU of recon and of the rollouts against the real frame
  ahead1/<model>  cloth pixels of frame t predicted from the real frame one model step earlier (NaN where there is none)
  ahead5/<model>  the same from five model steps (25 frames) earlier
  mse/<model>, mmse/<model>  pixel MSE and motion-masked MSE of the rollout at the ACWM metric size 240x240, values in [0, 1];
                  the motion mask is 0.01 + max over the episode of |frame - frame 0| (as results/acwm_phys/ood_small/curves.py)
  z1/<model>      latent MSE (mean over patches and dims) of the one-step prediction against the encoder tokens of the real frame
  z1/copy         the same for copying the tokens of the previous real frame (no model; the scale of the frame-to-frame change)
  zr/<model>      latent MSE of the rollout against the encoder tokens of the real frames
  kf, names
Step 0 of the rollout is the encoder -> decoder of frame 0 for every model. Arrays are (episodes, 13), NaN where undefined.

usage (cwd = repo root, env sourced):
  python repro/eval/cloth_size_eval.py <out.npz> --models ind_s0=train_cloth_sim_h1f5:15,a026=train_cloth_sim_h1f5_a026:15
         [--sizes a026,a040,...] [--max_eps N] [--device cuda]
"""
import os, sys, json, time, argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import hydra
from omegaconf import OmegaConf

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "repro", "eval"))
from datasets.acwm_phys_dset import ACWMPhysDataset
from eval_acwm_phys import Episode, OBS_HW
from eval_acwm_phys_quant import measure, MIN_PX

SIZES = ["a026", "a040", "a060", "a080", "ind", "a125", "a160", "a200", "a248"]
MODEL_KEYS = ["encoder", "predictor", "decoder", "proprio_encoder", "action_encoder"]


def load_model(name, epoch, dev):
    """the checkpoint of train_runs/outputs/<name> (train.py format, pickled modules) -> (model in eval mode, cfg)"""
    d = Path(os.environ["DINO_TRAIN"]) / "outputs" / name
    cfg = OmegaConf.load(d / "hydra.yaml")
    ck = torch.load(d / "checkpoints" / f"model_{epoch}.pth", map_location=dev, weights_only=False)
    m = {k: v.to(dev) for k, v in ck.items() if k in MODEL_KEYS}
    if "encoder" not in m:
        m["encoder"] = hydra.utils.instantiate(cfg.encoder).to(dev)
    model = hydra.utils.instantiate(cfg.model, encoder=m["encoder"], proprio_encoder=m["proprio_encoder"], action_encoder=m["action_encoder"],
                                    predictor=m["predictor"], decoder=m["decoder"], proprio_dim=cfg.proprio_emb_dim, action_dim=cfg.action_emb_dim,
                                    concat_dim=cfg.concat_dim, num_action_repeat=cfg.num_action_repeat, num_proprio_repeat=cfg.num_proprio_repeat)
    model.to(dev)
    model.eval()  # VWorldModel.eval() returns None
    return model, cfg


def to_u8(x):  # (n, 3, h, w) in [-1, 1] -> (n, h, w, 3) uint8
    return ((x.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()


def cloth(frames_u8):
    """-> pixel counts (n,), masks (n, h, w)"""
    res = [measure("cloth_sim", im) for im in frames_u8]
    return np.array([r[0]["cloth"][0] for r in res], float), np.stack([r[1]["cloth"] for r in res])


def iou(a, b):
    u = (a | b).sum((1, 2))
    return np.where(u >= MIN_PX, (a & b).sum((1, 2)) / np.maximum(u, 1), np.nan)


@torch.no_grad()
def ahead(model, fo, fa, H, n, dev):
    """frame t predicted from the real frames n model steps earlier -> first predicted index, latents (nw, p, d) of the predicted frames"""
    nw = len(fo) - H - n + 1
    io = torch.arange(H)[None] + torch.arange(nw)[:, None]
    ia = torch.arange(H + n - 1)[None] + torch.arange(nw)[:, None]
    zk, _ = model.rollout({"visual": fo[io].to(dev), "proprio": torch.zeros(nw, H, 1, device=dev)}, fa[ia].to(dev))
    return H + n - 1, {k: v[:, -1:] for k, v in zk.items()}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--models", required=True, help="label=model_name:epoch,...")
    ap.add_argument("--sizes", default=",".join(SIZES))
    ap.add_argument("--max_eps", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    dev, t_start = args.device, time.time()
    spec = {}
    for m in args.models.split(","):
        lab, rest = m.split("=")
        spec[lab] = (rest.split(":")[0], int(rest.split(":")[1]))
    models, cfg = {}, None
    for lab, (name, ep) in spec.items():
        models[lab], c = load_model(name, ep, dev)
        cfg = cfg or c
    H, f, hw = cfg.num_hist, cfg.frameskip, OBS_HW["cloth_sim"]
    ds = cfg.env.dataset
    tf = hydra.utils.instantiate(ds.transform)
    kw = dict(normalize_action=cfg.normalize_action, action_dims=list(ds.action_dims), action_format=ds.action_format)
    train = ACWMPhysDataset(ds.data_path, "ind_train", **kw)
    first = next(iter(models.values()))
    up = lambda p: F.interpolate((p.clamp(-1, 1) + 1) / 2, size=hw, mode="bilinear", align_corners=False).permute(0, 2, 3, 1).cpu().numpy()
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
            px_real, m_real = cloth(to_u8(fo))
            px_rec, m_rec = cloth(to_u8(rec))
            r = {"kf": kf, "px/real": px_real, "px/recon": px_rec, "iou/recon": iou(m_rec, m_real),
                 "z1/copy": np.concatenate([np.full(1, np.nan), ((z_real["visual"][0, 1:] - z_real["visual"][0, :-1]) ** 2).mean((1, 2)).float().cpu().numpy()])}
            for lab, model in models.items():
                if model is not first:
                    zr2 = model.encode_obs({"visual": fo[None].to(dev), "proprio": zero(1, kf)})
                    recon_gap = max(recon_gap, float((model.decode_obs(zr2)[0]["visual"][0] - rec).abs().max()))
                z_roll, _ = model.rollout({"visual": fo[None, :H].to(dev), "proprio": zero(1, H)}, fa[None].to(dev))
                p = model.decode_obs(z_roll)[0]["visual"][0]
                px, mk = cloth(to_u8(p))
                r[f"px/{lab}"], r[f"iou/{lab}"] = px, iou(mk, m_real)
                err = (up(p[H:]) - gt[H:]) ** 2
                r[f"mse/{lab}"] = np.concatenate([np.full(H, np.nan), err.mean((1, 2, 3))])
                r[f"mmse/{lab}"] = np.concatenate([np.full(H, np.nan), (w[None, :, :, None] * err).sum((1, 2, 3)) / (w.sum() * 3)])
                r[f"zr/{lab}"] = ((z_roll["visual"][0] - z_real["visual"][0]) ** 2).mean((1, 2)).float().cpu().numpy()
                for n in (1, 5):
                    s0, zk = ahead(model, fo, fa, H, n, dev)
                    xk = model.decode_obs(zk)[0]["visual"][:, 0]
                    r[f"ahead{n}/{lab}"] = np.concatenate([np.full(s0, np.nan), cloth(to_u8(xk))[0]])
                    if n == 1:
                        zt = z_real["visual"][0, s0:]
                        r[f"z1/{lab}"] = np.concatenate([np.full(s0, np.nan), ((zk["visual"][:, 0] - zt) ** 2).mean((1, 2)).float().cpu().numpy()])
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
    out["meta"] = np.array(json.dumps({"models": {k: list(v) for k, v in spec.items()}, "H": int(H), "frameskip": int(f), "hw": list(hw),
                                       "sizes": args.sizes.split(","), "max_abs_recon_difference_between_models": recon_gap,
                                       "elapsed_s": round(time.time() - t_start)}))
    np.savez_compressed(args.out, **out)
    print("max |recon(model) - recon(first model)| =", recon_gap)
    print("wrote", args.out, f"{time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
