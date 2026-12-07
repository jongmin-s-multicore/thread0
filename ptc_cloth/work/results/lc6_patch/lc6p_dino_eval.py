"""LC6-patch Stage 0: DINO-WM all9-lr at c = 4 read by its own decoder and by the shared pair (design 4, 5.1, 5.3 V-bridge-D, V-ref; Engineer S5; Coder 2026-11-30).
dino_wm env, cwd = thread0-clothsize, GPU; counting on the CPU.

Models: the ten all9-lr checkpoints of LC's runs/lehami_cloth/eval/dino_all9lr.npz meta (seeds 1, 2, epochs 26-30; sha256 checked against that meta), cloth_size_eval.load_model.
Sets and episodes: every lc_common.SETS key, the counts.npz episodes (LC's names); frames as cloth_size_tokmean_eval.py (eval_acwm_phys.Episode, the dataset transform,
model frames raw 0, 5, ..., 60, the 12 actions of 30 dims with the ind_train statistics).
Per episode and model (history 1):
  z_real     encode_obs of the 13 model frames (the first model's encoder; DINOv2 is frozen and shared)
  rollout    from the real frame 3 alone with the actions of steps 3..11 (lcfs_dino_eval.rollout_c4): predicted tokens of steps 4..12
  one step   frame k from the real frame k - 1 (cloth_size_eval.ahead, n = 1), k = 4..12
  drawn      own decoder: model.decode_obs of z_real (recon), the rollout, the one step; shared decoder: D_(n mod 2) (lc6p_decoder) of the rollout and the one step (its
             recon of the real tokens is lc6p_vread's px_pair); every frame to uint8 by cloth_size_eval.to_u8 and counted by cloth_size_eval2.objects
  E1 parts   z1 = mean over tokens and dims of (one step - z_real)^2 at k = 4..12, z1/copy = of (z_real(k - 1) - z_real(k))^2 at k = 1..12 (the size test's definition)
  token mean of the rollout (float32, lc6p_common.mean_token) for the D5 narrative; the rollout tokens of rows 0 and 50 of nine/ind, ln1/a010, pr420/a420 (videos)
Checks: the checkpoints' sha256 = LC's meta; z_real's token mean = LC's dino_all9lr.npz z_real (cells that differ, largest difference; the same card kind gives 0);
  encode_obs tokens vs the evaluation-path tokens of lc6p_evaltok on episode 0 of every set (largest difference).
Outputs (never overwritten): <RUNS>/stage0/dino_c4.npz (px/real, px/recon_own/<m>, px/roll_own/<m>, px/one_own/<m>, px/roll_shared/<m>, px/one_shared/<m>, z1/<m>,
  z1/copy, roll_mean/<m> per set; video tokens), dino_c4.json (meta, checks).
usage (cwd thread0-clothsize, env sourced): python results/lc6_patch/lc6p_dino_eval.py [--device cuda] [--workers 8] [--max_eps N (tests)] [--models N (tests)]
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lc6p_common as P  # noqa: E402

C4 = 4
VIDEO = {"nine/ind": (0, 50), "ln1/a010": (0, 50), "pr420/a420": (0, 50)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(P.RUNS / "stage0"))
    ap.add_argument("--dec_dir", default=str(P.DEC))
    ap.add_argument("--lc_dino", default=str(P.ROOT / "runs" / "lehami_cloth" / "eval" / "dino_all9lr.npz"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max_eps", type=int, default=0)
    ap.add_argument("--models", type=int, default=0)
    a = ap.parse_args(argv)
    import hydra
    import torch
    out = Path(a.out)
    for f in ("dino_c4.npz", "dino_c4.json"):
        if (out / f).exists():
            raise SystemExit(f"{out / f} exists: never overwritten")
    out.mkdir(parents=True, exist_ok=True)
    P.dino_env()
    sys.path.insert(0, str(P.ROOT / "results" / "lehami_lcfs"))
    from cloth_size_eval import ahead, load_model, to_u8
    from datasets.acwm_phys_dset import ACWMPhysDataset
    from eval_acwm_phys import Episode, OBS_HW
    import lcfs_dino_eval as LF
    import lc6p_decoder as D
    import lc6p_vread as VR
    t0 = time.time()
    dev = torch.device(a.device)
    with np.load(a.lc_dino, allow_pickle=False) as z:
        lcmeta = json.loads(str(z["meta"]))
        lc_zreal = {k: z[f"z_real/{k}"] for k in P.L.SETS}
    spec = {lab: (v[0], int(v[1])) for lab, v in lcmeta["models"].items()}
    if a.models:
        spec = dict(list(spec.items())[: a.models])
    models, cfg, ckpts = {}, None, {}
    for lab, (name, ep) in spec.items():
        models[lab], c = load_model(name, ep, dev)
        cfg = cfg or c
        path = os.path.join(os.environ["DINO_TRAIN"], "outputs", name, "checkpoints", f"model_{ep}.pth")
        ckpts[lab] = {"path": path, "sha256": P.sha256(path)}
        ckpts[lab]["equal_lc"] = ckpts[lab]["sha256"] == lcmeta["checkpoints"][lab]["sha256"]
    H, f, hw = cfg.num_hist, cfg.frameskip, OBS_HW["cloth_sim"]
    assert f == 5 and H == 1, (f, H)
    ds = cfg.env.dataset
    tf = hydra.utils.instantiate(ds.transform)
    kw = dict(normalize_action=cfg.normalize_action, action_dims=list(ds.action_dims), action_format=ds.action_format)
    train = ACWMPhysDataset(ds.data_path, "ind_train", **kw)
    first = next(iter(models.values()))
    zero = lambda b, t: torch.zeros(b, t, 1, device=dev)
    decs = {p: D.load_decoder(Path(a.dec_dir) / f"D{p}" / "decoder.pt", dev) for p in (0, 1)}
    ev = json.load(open(P.EVTOK / "index.json"))
    counts = np.load(P.COUNTS, allow_pickle=False)
    pool = ProcessPoolExecutor(a.workers) if a.workers > 1 else None
    tm = lambda x: x.float().mean(-2)
    out_arr, checks = {}, {"zreal_vs_lc": {}, "encode_obs_vs_evaltok": {}}
    try:
        for key, (root, split) in P.L.SETS.items():
            d = ACWMPhysDataset(root, split, transform=tf, action_stats=(train.action_mean, train.action_std), **kw)
            names = [str(x) for x in counts[f"names/{key}"]]
            if a.max_eps:
                names = names[: a.max_eps]
            n = len(names)
            num = np.array([P.L.ep_number(x) for x in names])
            zr_all, z1c = [], np.full((n, 13), np.nan)
            frames_ep = []
            for i, nm in enumerate(names):
                ep = Episode(d, d.video_names.index(nm), tf, hw)
                fo, fa = ep.vis[: f * 12 + 1: f], ep.act[: f * 12].reshape(12, -1)
                with torch.no_grad():
                    zr = first.encode_obs({"visual": fo[None].to(dev), "proprio": zero(1, 13)})["visual"][0]
                zr_all.append(zr)
                z1c[i, 1:] = ((zr[1:] - zr[:-1]) ** 2).mean((1, 2)).float().cpu().numpy()
                frames_ep.append((fo, fa))
            Zr = torch.stack(zr_all)                                                       # (n, 13, 196, 384) on the device
            zmean = tm(Zr).cpu().numpy()
            lc = lc_zreal[key][:n]
            checks["zreal_vs_lc"][key] = {"cells_differ": int((zmean != lc).sum()), "max_abs": float(np.abs(zmean - lc).max())}
            et = np.load(P.EVTOK / ev["sets"][key]["file"], mmap_mode="r")
            checks["encode_obs_vs_evaltok"][key] = float(np.abs(Zr[0].half().float().cpu().numpy() - np.asarray(et[0][P.L.RAW5], np.float32)).max())
            out_arr[f"z1/copy/{key}"] = z1c
            out_arr[f"px/real/{key}"] = np.asarray(counts[f"px/{key}"][:n], np.float64)
            for lab, model in models.items():
                roll = torch.full((n, 13, P.N_PATCH, P.VIS), float("nan"), device=dev)
                one = torch.full_like(roll, float("nan"))
                roll[:, :C4] = Zr[:, :C4]
                with torch.no_grad():
                    for i, (fo, fa) in enumerate(frames_ep):
                        v = LF.rollout_c4(model, fo, fa, dev)                               # frames 3..12
                        roll[i, C4:] = v[1:]
                        st, zk = ahead(model, fo, fa, H, 1, dev)
                        one[i, st:] = zk["visual"][:, 0]
                    one[:, :C4] = float("nan")
                    z1 = np.full((n, 13), np.nan)
                    z1[:, C4:] = ((one[:, C4:] - Zr[:, C4:]) ** 2).mean((2, 3)).float().cpu().numpy()
                    own = lambda zz: to_u8(model.decode_obs({"visual": zz.reshape(-1, 1, P.N_PATCH, P.VIS), "proprio": zero(len(zz.reshape(-1, P.N_PATCH, P.VIS)), 1)})[0]["visual"][:, 0])
                    u8 = {"recon_own": [own(Zr[i]) for i in range(n)], "roll_own": [own(roll[i, C4:]) for i in range(n)], "one_own": [own(one[i, C4:]) for i in range(n)]}
                    u8["roll_shared"] = [VR.draw(decs[num[i] % 2], roll[i, C4:].cpu().numpy(), dev) for i in range(n)]
                    u8["one_shared"] = [VR.draw(decs[num[i] % 2], one[i, C4:].cpu().numpy(), dev) for i in range(n)]
                for q, frames in u8.items():
                    px = VR.count(np.concatenate(frames), pool)
                    arr = np.full((n, 13), np.nan)
                    if q == "recon_own":
                        arr[:] = px.reshape(n, 13)
                    else:
                        arr[:, C4:] = px.reshape(n, 13 - C4)
                    out_arr[f"px/{q}/{lab}/{key}"] = arr
                out_arr[f"z1/{lab}/{key}"] = z1
                out_arr[f"roll_mean/{lab}/{key}"] = tm(roll).cpu().numpy()
                if key in VIDEO:
                    for r in VIDEO[key]:
                        if r < n:
                            out_arr[f"video_tokens/{lab}/{key}/{r}"] = roll[r].half().cpu().numpy()
            print(f"[{key}] {n} episodes ({time.time() - t0:.0f} s)", flush=True)
    finally:
        if pool is not None:
            pool.shutdown()
    meta = {"design": P.DESIGN, "models": {k: list(v) for k, v in spec.items()}, "checkpoints": ckpts, "c": C4, "H": int(H), "frameskip": int(f), "checks": checks,
            "lc_dino_sha256": P.sha256(a.lc_dino), "lc_dino_gpu": lcmeta.get("gpu_name"), "decoders_sha256": {p: P.sha256(Path(a.dec_dir) / f"D{p}" / "decoder.pt") for p in (0, 1)},
            "device": P.FC.device_record(a.device), "max_eps": a.max_eps,
            "code_sha256": {"lc6p_dino_eval.py": P.sha256(__file__), "lcfs_dino_eval.py": P.sha256(LF.__file__), "lc6p_vread.py": P.sha256(VR.__file__)},
            "seconds": round(time.time() - t0, 1)}
    np.savez(out / "dino_c4.npz", **out_arr)
    P.write_json(out / "dino_c4.json", meta)
    print(f"wrote {out / 'dino_c4.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
