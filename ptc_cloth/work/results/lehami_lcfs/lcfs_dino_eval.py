"""LC-fs: the DINO-WM all9-lr probe row at c = 4 (notes/lehami.md "## LC-fs", decision (4); Coder 2026-11-29). DINO-WM env, cwd = the thread0-clothsize
checkout (as cloth_size_tokmean_eval.py), env sourced.

Only the rollout is new. DINO-WM all9-lr has history 1, so the rollout starts from the real model frame 3 alone and is fed the actions of model steps
3..11 (frameskip 5, 30-d, the ind_train statistics, as cloth_size_tokmean_eval.py): 9 self-fed steps -> frames 4..12. Everything else of the row (z_real,
zs, zv, zfit, z_one = frame k from the real frame k - 1, z1, z1/copy) does not depend on the start of the rollout and is taken by lcfs_report.py from LC's
file runs/lehami_cloth/eval/dino_all9lr.npz (V passed; the same checkpoints, episodes and frames). This script reads the model list and the episode names
from that file's meta, and also writes z_real of every set, which must equal LC's z_real (lcfs_report.py: V-same-DINO; the GPU kind is in both metas).
The frames: Episode of eval_acwm_phys with the dataset transform, the 13 model frames raw 0, 5, ..., 60 (cloth_size_tokmean_eval.py's frames()).
Latent = the mean of the 196 patch tokens (384).
Output (never overwritten): <out>.npz with z_roll/<m>/<set> (n, 13, 384): steps 0-3 = the token mean of the real frames 0-3, steps 4-12 the rollout from frame 3;
  z_real/<set> (n, 13, 384); meta (models, checkpoints sha256, names, the LC file's sha256, gpu, code sha256).
usage (cwd = thread0-clothsize, source repro/env.sh): python <this file> <out.npz> [--lc_dino runs/lehami_cloth/eval/dino_all9lr.npz] [--max_eps N (tests)] [--device cuda]
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
import hydra

ROOT = os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "repro", "eval"))
sys.path.insert(0, os.path.join(ROOT, "results", "lehami_cloth"))
from datasets.acwm_phys_dset import ACWMPhysDataset  # noqa: E402
from eval_acwm_phys import Episode, OBS_HW  # noqa: E402
from cloth_size_eval import load_model  # noqa: E402
import lc_common as L  # noqa: E402

C4 = 4


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def tokmean(z):
    return z.float().mean(-2)


@torch.no_grad()
def rollout_c4(model, fo, fa, dev):
    """fo (13, 3, H, W) model frames, fa (12, 30) actions -> (10, 196, 384) latents of frames 3..12 (index 0 = the encoded real frame 3)"""
    zr, _ = model.rollout({"visual": fo[None, C4 - 1:C4].to(dev), "proprio": torch.zeros(1, 1, 1, device=dev)}, fa[None, C4 - 1:].to(dev))
    v = zr["visual"][0]
    assert v.shape[0] == 13 - C4 + 1, v.shape
    return v


@torch.no_grad()
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--lc_dino", default=os.path.join(ROOT, "runs/lehami_cloth/eval/dino_all9lr.npz"))
    ap.add_argument("--max_eps", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists: the outputs are never overwritten")
    dev, t0 = a.device, time.time()
    with np.load(a.lc_dino, allow_pickle=False) as z:
        lcmeta = json.loads(str(z["meta"]))
    spec = {lab: (v[0], int(v[1])) for lab, v in lcmeta["models"].items()}
    models, cfg, ckpts = {}, None, {}
    for lab, (name, ep) in spec.items():
        models[lab], c = load_model(name, ep, dev)
        cfg = cfg or c
        path = os.path.join(os.environ["DINO_TRAIN"], "outputs", name, "checkpoints", f"model_{ep}.pth")
        ckpts[lab] = {"path": path, "sha256": sha256(path)}
        if lcmeta.get("checkpoints", {}).get(lab, {}).get("sha256") not in (None, ckpts[lab]["sha256"]):
            raise SystemExit(f"{lab}: the checkpoint differs from the one of LC's file")
    H, f, hw = cfg.num_hist, cfg.frameskip, OBS_HW["cloth_sim"]
    assert f == 5 and H == 1, (f, H)
    ds = cfg.env.dataset
    tf = hydra.utils.instantiate(ds.transform)
    kw = dict(normalize_action=cfg.normalize_action, action_dims=list(ds.action_dims), action_format=ds.action_format)
    train = ACWMPhysDataset(ds.data_path, "ind_train", **kw)
    first = next(iter(models.values()))
    zero = lambda b, t: torch.zeros(b, t, 1, device=dev)
    out, names = {}, {}
    for key, (root, split) in L.SETS.items():
        d = ACWMPhysDataset(root, split, transform=tf, action_stats=(train.action_mean, train.action_std), **kw)
        want = lcmeta["names"][key] if not a.max_eps else lcmeta["names"][key][: a.max_eps]
        zreal, per = [], {lab: [] for lab in models}
        for nm in want:
            e = d.video_names.index(nm)
            ep = Episode(d, e, tf, hw)
            kf = min(len(ep.act) // f, (ep.n_obs - 1) // f) + 1
            assert kf == 13, kf
            fo, fa = ep.vis[: f * (kf - 1) + 1: f], ep.act[: f * (kf - 1)].reshape(kf - 1, -1)
            zr = tokmean(first.encode_obs({"visual": fo[None].to(dev), "proprio": zero(1, 13)})["visual"][0]).cpu()
            zreal.append(zr)
            for lab, model in models.items():
                v = tokmean(rollout_c4(model, fo, fa, dev)).cpu()
                per[lab].append(torch.cat([zr[:C4], v[1:]], 0))
        out[f"z_real/{key}"] = torch.stack(zreal).numpy()
        for lab in models:
            out[f"z_roll/{lab}/{key}"] = torch.stack(per[lab]).numpy()
        names[key] = list(want)
        print(f"[{key}] {len(want)} episodes {time.time() - t0:.0f}s", flush=True)
    me = os.path.abspath(__file__)
    gpu = torch.cuda.get_device_name(0) if str(dev).startswith("cuda") else "cpu"
    out["meta"] = np.array(json.dumps({
        "models": {k: list(v) for k, v in spec.items()}, "checkpoints": ckpts, "H": int(H), "frameskip": int(f), "c": C4, "self_fed_steps": 13 - C4,
        "names": names, "lc_dino": os.path.abspath(a.lc_dino), "lc_dino_sha256": sha256(a.lc_dino), "lc_dino_gpu_name": lcmeta.get("gpu_name"), "max_eps": a.max_eps,
        "latent": "mean of the 196 patch tokens (384)", "device": dev, "gpu_name": gpu, "host": os.uname().nodename, "torch": torch.__version__,
        "script_sha256": sha256(me), "cloth_size_eval_sha256": sha256(os.path.join(os.getcwd(), "repro", "eval", "cloth_size_eval.py")),
        "lc_common_sha256": sha256(L.__file__), "elapsed_s": round(time.time() - t0)}))
    tmp = a.out + ".tmp.npz"
    np.savez(tmp, **out)
    os.replace(tmp, a.out)
    print("wrote", a.out, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
