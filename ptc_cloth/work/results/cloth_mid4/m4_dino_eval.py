"""cloth mid4: DINO-WM mid4 read again at c = 4 by its own decoder and by the shared pair (design results/lab/design/20261206_cloth_mid4_ptc/design.md, 3, 5, 7,
14; Coder 2026-12-06). dino_wm env, cwd = thread0-clothsize, GPU; counting on the CPU.

The steps are those of results/lc6_patch/lc6p_dino_eval.py (passed, not changed; its loop is followed line for line here with another model list):
Models (design 14.1, seven run-checkpoints): mid4 s0 epochs 14, 15; s1 epoch 15; s2 epoch 15 and epoch 14 from the mid4L s2 run (train_cloth_sim_h1f5_mid4L_s2,
  the same training: its epoch 10 and 15 tensors equal mid4 s2's, checked here by the zip listing (size and CRC32 of every stored tensor)); s3 epochs 14, 15.
  cloth_size_eval.load_model; the sha256 of every checkpoint is recorded.
Sets and episodes: every lc_common.SETS key, the counts.npz episodes (LC's names); frames as lc6p_dino_eval (eval_acwm_phys.Episode, the dataset transform, model
  frames raw 0, 5, ..., 60, the 12 actions of 30 dims with the ind_train statistics).
Per episode and model (history 1):
  z_real     encode_obs of the 13 model frames (the first model's encoder; DINOv2 is frozen and shared)
  rollout    from the real frame 3 alone with the actions of steps 3..11 (lcfs_dino_eval.rollout_c4): predicted tokens of steps 4..12
  one step   frame k from the real frame k - 1 (cloth_size_eval.ahead, n = 1), k = 4..12
  drawn      own decoder (model.decode_obs) of z_real (recon), the rollout, the one step; shared decoder D_(n mod 2) (lc6p_decoder) of the rollout and the one step;
             every frame to uint8 by cloth_size_eval.to_u8 and counted by cloth_size_eval2.objects (lc6p_vread.count)
  E1 parts   design 5: in the PT-C-mid4 standardized space (the mid4 token statistics, per dimension): z1_std = mean over tokens and dims of ((one - z_real) / std)^2 at
             k = 4..12, z1_std/copy = the same of (z_real(k - 1) - z_real(k)) at k = 1..12; also the raw-token z1 and z1/copy of lc6p_dino_eval
  token mean of the rollout (float32) and the rollout tokens of rows 0 and 50 of nine/ind, ln1/a010, pr420/a420 (videos)
Checks: V-list (s2 epoch 14's source), the checkpoints' sha256; encode_obs tokens vs the evaluation-path tokens of lc6p_evaltok on episode 0 of every set (largest
  difference); V-pred: the one-step z1 (raw tokens, steps 4..12) against the stored evaluations of the same checkpoints and episodes
  (runs/lab/cloth_mid4_seeds03/beval/eval/part_b03.npz: s0, s3; runs/lab/cloth_multisize/stage2/eval/part_mid4.npz: s1, s2 epoch 15; the nine sets): the largest
  relative difference and whether it is <= 1e-3; both stored files were made on an RTX 3090, the card kind is recorded (design 7: "card 가 다르면 가장 큰 차를
  적는다"). The stored files hold no token means, so z1 (the same one-step prediction) is compared.
Outputs (never overwritten): <out>/dino_mid4.npz (px/real, px/recon_own/<m>, px/roll_own/<m>, px/one_own/<m>, px/roll_shared/<m>, px/one_shared/<m>, z1/<m>,
  z1/copy, z1_std/<m>, z1_std/copy, roll_mean/<m> per set; video tokens), dino_mid4.json (meta, checks).
usage (cwd thread0-clothsize, env sourced): python results/cloth_mid4/m4_dino_eval.py --out runs/cloth_mid4/eval [--device cuda] [--workers 8] [--max_eps N]
         [--models N (tests)]
"""
import argparse
import json
import os
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m4_train as MT  # noqa: E402

C4 = 4
VIDEO = {"nine/ind": (0, 50), "ln1/a010": (0, 50), "pr420/a420": (0, 50)}
RUN = "train_cloth_sim_h1f5_mid4_s{}"
MODELS = {"mid4_s0_e14": (RUN.format(0), 14), "mid4_s0_e15": (RUN.format(0), 15), "mid4_s1_e15": (RUN.format(1), 15),
          "mid4_s2_e14": ("train_cloth_sim_h1f5_mid4L_s2", 14), "mid4_s2_e15": (RUN.format(2), 15),
          "mid4_s3_e14": (RUN.format(3), 14), "mid4_s3_e15": (RUN.format(3), 15)}
SEED_OF = {k: int(k.split("_s")[1][0]) for k in MODELS}
STORED = {"part_b03": "runs/lab/cloth_mid4_seeds03/beval/eval/part_b03.npz", "part_mid4": "runs/lab/cloth_multisize/stage2/eval/part_mid4.npz"}
TOL_PRED = 1e-3


def zip_sig(path):
    with zipfile.ZipFile(path) as z:
        return sorted((i.filename.split("/", 1)[1], i.file_size, i.CRC) for i in z.infolist() if "/data/" in i.filename)


def v_list_s2(train_dir):
    """design 14.1: mid4L s2 is the same training as mid4 s2 (epochs 10 and 15 hold the same tensors)"""
    out = {}
    for ep in (10, 15):
        a = Path(train_dir) / "outputs" / RUN.format(2) / "checkpoints" / f"model_{ep}.pth"
        b = Path(train_dir) / "outputs" / "train_cloth_sim_h1f5_mid4L_s2" / "checkpoints" / f"model_{ep}.pth"
        out[f"epoch{ep}_equal"] = zip_sig(a) == zip_sig(b)
    out["passed"] = all(out.values())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max_eps", type=int, default=0)
    ap.add_argument("--models", type=int, default=0)
    a = ap.parse_args(argv)
    P, _ = MT.swap()
    import hydra
    import torch
    out = Path(a.out)
    for f in ("dino_mid4.npz", "dino_mid4.json"):
        if (out / f).exists():
            raise SystemExit(f"{out / f} exists: never overwritten")
    out.mkdir(parents=True, exist_ok=True)
    P.dino_env()
    sys.path.insert(0, str(P.ROOT / "results" / "lehami_lcfs"))
    sys.path.insert(0, str(P.ROOT / "results" / "lc6_patch"))
    from cloth_size_eval import ahead, load_model, to_u8
    from datasets.acwm_phys_dset import ACWMPhysDataset
    from eval_acwm_phys import Episode, OBS_HW
    import lcfs_dino_eval as LF
    import lc6p_decoder as D
    import lc6p_vread as VR
    t0 = time.time()
    dev = torch.device(a.device)
    vlist = v_list_s2(os.environ["DINO_TRAIN"])
    if not vlist["passed"]:
        raise SystemExit(f"V-list: mid4L s2 is not the mid4 s2 training ({vlist})")
    spec = dict(list(MODELS.items())[: a.models]) if a.models else dict(MODELS)
    models, cfg, ckpts = {}, None, {}
    for lab, (name, ep) in spec.items():
        models[lab], c = load_model(name, ep, dev)
        cfg = cfg or c
        path = os.path.join(os.environ["DINO_TRAIN"], "outputs", name, "checkpoints", f"model_{ep}.pth")
        ckpts[lab] = {"path": path, "sha256": P.sha256(path)}
    H, f, hw = cfg.num_hist, cfg.frameskip, OBS_HW["cloth_sim"]
    assert f == 5 and H == 1, (f, H)
    st = np.load(P.STATS, allow_pickle=False)
    tmu = torch.as_tensor(st["token_mean"], dtype=torch.float32, device=dev)
    tsd = torch.as_tensor(st["token_std"], dtype=torch.float32, device=dev)
    ds = cfg.env.dataset
    tf = hydra.utils.instantiate(ds.transform)
    kw = dict(normalize_action=cfg.normalize_action, action_dims=list(ds.action_dims), action_format=ds.action_format)
    train = ACWMPhysDataset(ds.data_path, "ind_train", **kw)
    first = next(iter(models.values()))
    zero = lambda b, t: torch.zeros(b, t, 1, device=dev)
    decs = {p: D.load_decoder(Path(P.DEC) / f"D{p}" / "decoder.pt", dev) for p in (0, 1)}
    ev = json.load(open(P.EVTOK / "index.json"))
    counts = np.load(P.COUNTS, allow_pickle=False)
    pool = ProcessPoolExecutor(a.workers) if a.workers > 1 else None
    tm = lambda x: x.float().mean(-2)
    sq_std = lambda d: (((d.float()) / tsd) ** 2).mean((-2, -1))
    out_arr, checks = {}, {"encode_obs_vs_evaltok": {}}
    try:
        for key, (root, split) in P.L.SETS.items():
            d = ACWMPhysDataset(root, split, transform=tf, action_stats=(train.action_mean, train.action_std), **kw)
            names = [str(x) for x in counts[f"names/{key}"]]
            if a.max_eps:
                names = names[: a.max_eps]
            n = len(names)
            num = np.array([P.L.ep_number(x) for x in names])
            zr_all, z1c, z1cs = [], np.full((n, 13), np.nan), np.full((n, 13), np.nan)
            frames_ep = []
            for i, nm in enumerate(names):
                ep = Episode(d, d.video_names.index(nm), tf, hw)
                fo, fa = ep.vis[: f * 12 + 1: f], ep.act[: f * 12].reshape(12, -1)
                with torch.no_grad():
                    zr = first.encode_obs({"visual": fo[None].to(dev), "proprio": zero(1, 13)})["visual"][0]
                zr_all.append(zr)
                z1c[i, 1:] = ((zr[1:] - zr[:-1]) ** 2).mean((1, 2)).float().cpu().numpy()
                z1cs[i, 1:] = sq_std(zr[1:] - zr[:-1]).cpu().numpy()
                frames_ep.append((fo, fa))
            Zr = torch.stack(zr_all)
            et = np.load(P.EVTOK / ev["sets"][key]["file"], mmap_mode="r")
            checks["encode_obs_vs_evaltok"][key] = float(np.abs(Zr[0].half().float().cpu().numpy() - np.asarray(et[0][P.L.RAW5], np.float32)).max())
            out_arr[f"z1/copy/{key}"] = z1c
            out_arr[f"z1_std/copy/{key}"] = z1cs
            out_arr[f"px/real/{key}"] = np.asarray(counts[f"px/{key}"][:n], np.float64)
            out_arr[f"names/{key}"] = np.array(names)
            for lab, model in models.items():
                roll = torch.full((n, 13, P.N_PATCH, P.VIS), float("nan"), device=dev)
                one = torch.full_like(roll, float("nan"))
                roll[:, :C4] = Zr[:, :C4]
                with torch.no_grad():
                    for i, (fo, fa) in enumerate(frames_ep):
                        v = LF.rollout_c4(model, fo, fa, dev)
                        roll[i, C4:] = v[1:]
                        st_, zk = ahead(model, fo, fa, H, 1, dev)
                        one[i, st_:] = zk["visual"][:, 0]
                    one[:, :C4] = float("nan")
                    z1, z1s = np.full((n, 13), np.nan), np.full((n, 13), np.nan)
                    z1[:, C4:] = ((one[:, C4:] - Zr[:, C4:]) ** 2).mean((2, 3)).float().cpu().numpy()
                    z1s[:, C4:] = sq_std(one[:, C4:] - Zr[:, C4:]).cpu().numpy()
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
                out_arr[f"z1_std/{lab}/{key}"] = z1s
                out_arr[f"roll_mean/{lab}/{key}"] = tm(roll).cpu().numpy()
                if key in VIDEO:
                    for r in VIDEO[key]:
                        if r < n:
                            out_arr[f"video_tokens/{lab}/{key}/{r}"] = roll[r].half().cpu().numpy()
            print(f"[{key}] {n} episodes ({time.time() - t0:.0f} s)", flush=True)
    finally:
        if pool is not None:
            pool.shutdown()
    checks["V-pred"] = v_pred(P, out_arr, list(spec))
    meta = {"design": "results/lab/design/20261206_cloth_mid4_ptc/design.md (e28e65c2)", "models": {k: list(v) for k, v in spec.items()}, "seed_of": SEED_OF,
            "checkpoints": ckpts, "V-list_s2_epoch14": vlist, "c": C4, "H": int(H), "frameskip": int(f), "checks": checks,
            "stats": str(P.STATS), "stats_sha256": P.sha256(P.STATS), "decoders_sha256": {p: P.sha256(Path(P.DEC) / f"D{p}" / "decoder.pt") for p in (0, 1)},
            "device": P.FC.device_record(a.device), "max_eps": a.max_eps,
            "code_sha256": {"m4_dino_eval.py": P.sha256(__file__), "m4_train.py": P.sha256(MT.__file__), "lcfs_dino_eval.py": P.sha256(LF.__file__),
                            "lc6p_vread.py": P.sha256(VR.__file__), "lc6p_dino_eval.py (followed)": P.sha256(P.ROOT / "results/lc6_patch/lc6p_dino_eval.py")},
            "seconds": round(time.time() - t0, 1)}
    np.savez(out / "dino_mid4.npz", **out_arr)
    P.write_json(out / "dino_mid4.json", meta)
    print(f"wrote {out / 'dino_mid4.json'}", flush=True)
    return 0


def v_pred(P, arr, labs):
    """design 7 V-pred: z1 (raw tokens, steps 4..12) against the stored evaluations of the same checkpoint and episodes (nine sets)"""
    rec, worst = {}, 0.0
    stored = {}
    for tag, rel in STORED.items():
        p = P.ROOT / rel
        if p.exists():
            z = np.load(p, allow_pickle=False)
            stored[tag] = (z, json.loads(str(z["meta"])))
    for lab in labs:
        for tag, (z, m) in stored.items():
            if lab not in m["models"]:
                continue
            if lab == "mid4_s2_e14":
                continue
            for size in P.L.NINE:
                key = f"nine/{size}"
                if f"z1/{lab}/{key}" not in arr:
                    continue
                mine_names = list(arr[f"names/{key}"])
                st_names = [str(x) for x in z[f"{size}/names"]]
                idx = [st_names.index(x) for x in mine_names]
                a_ = arr[f"z1/{lab}/{key}"][:, C4:]
                b_ = z[f"{size}/z1/{lab}"][idx][:, C4:]
                r = float(np.nanmax(np.abs(a_ - b_) / np.abs(b_)))
                rec[f"{lab}/{key}"] = {"stored": tag, "max_rel": r}
                worst = max(worst, r)
    gpu = {tag: m.get("gpu_name") for tag, (z, m) in stored.items()}
    return {"rows": rec, "max_rel": worst, "tol": TOL_PRED, "passed": bool(rec) and worst <= TOL_PRED, "stored_gpu": gpu,
            "note": "z1 of the one-step prediction is compared (the stored files have no token means); a card kind other than the stored one may exceed the tolerance, "
                    "design 7 then asks for the largest difference to be written"}


if __name__ == "__main__":
    sys.exit(main())
