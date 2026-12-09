"""PT-C on other datasets, ACWM-Phys Push Sand: the evaluation of PT-C sand and the baseline DINO-WM (design results/lab/design/20261208_ptc_other_datasets/
design.md 4.1, 6, 12.1-12.2, 15; Lab 2026-12-08; Coder). dino_wm env, GPU (host1's card; CPU for tests), cwd thread0-clothsize (the DINO-WM checkout).

Episodes: the baseline's ind_test (group "ind") and ood_test (group "ood") through the October quant tool's path (load_acwm_phys_split with the baseline's
  transform and dataset cells), the first --eps of each (100 as October). Model frames raw 0, 5, .., 60 (13); actions: the dataset's normalized actions
  (pose_next, the baseline's normalization), raw 5t .. 5t + 4 joined for model step t (20 per step; step 12 padded with 0, never used).
Drawing and counting (4.1): every frame is drawn by the baseline DINO-WM's decoder (decode_obs) and the sand pixels are counted with the October measure
  (eval_acwm_phys_quant.measure("acwm_push_sand"): hue 90-102); real = the real frame (224, the dataset transform) counted the same way; encdec = the real frame's
  tokens (the baseline's encode_obs) drawn by the decoder.
Rows:
  PTC     a PT-C sand run-checkpoint: po_sand_train.swap() (the sand statistics, actions, ACT_IN 20), lc6p_train's model of the run's config with the strict weights;
          tokens of the cache path (lc6p_common.encoder_and_resize / encode, = the training tokens), standardized with the sand statistics; rollout =
          lc_eval.forward("lehami") from the real frames 0-3 with the actions of steps 3..11 -> frames 4..12; one step k = 4..12 from the real k-4..k-1. The
          predicted tokens de-standardized are drawn by the baseline's decoder.
  DINOWM  the baseline train_sand_h1f5 (model_<epoch>, default 18 = its last): history 1; rollout = model.rollout from the real frame 3 with the actions of steps
          3..11 -> frames 4..12; one step k from the real frame k - 1.
  z1/<g> (n, 13): mean over tokens and channels of (one step - real)^2 in PT-C's standardized space (the sand statistics) for both rows; z1/copy/<g>: the same of
  (real k-1 - real k). Steps 0-3 NaN.
Output <PO_RUNS>/sand/eval/<label>.npz (labels PTC_sand_s<S>_e<26..30>, DINOWM_sand; default PO_RUNS = runs/ptc_other), keys: episodes/<g> (names),
  px/real/<g>, px/encdec/<g>, px/roll/<g>, px/one/<g> (n, 13; roll and one NaN at steps 0-3), z1/<g>, z1/copy/<g>, meta (json: checkpoint sha256, decoder
  sha256, device, statistics sha256, data path).
vrepro (12.2.1): the baseline evaluated the October way (rollout from the real frame 0 with every action, k = 1..12; recon = encoder-decoder of the real frame;
  both counted as above; ind_test and ood_test, the same episodes) -> r(k) = (ood mean - ind mean of the model's px) / (the same of recon's px); against the stored
  October values of results/acwm_phys/sand_h1f5_quant.json (PO_SAND_QUANT; px_curve model and recon, group "all"); passed when every |r - r_stored| <= 0.01 (k = 1..12;
  the card's difference is written: largest difference) -> <PO_RUNS>/sand/vrepro.json
Outputs are never overwritten. Nothing but paths and counts is printed.
usage (cwd thread0-clothsize, env sourced; PO_SAND_STORE, PO_SAND_BASE as for po_sand.py):
  python results/ptc_other/po_sand_eval.py eval --row PTC --run train_runs/ptc_other/PTC_sand_s0 --step 61170 [--device cuda] [--eps 100] [--bs 10]
  python results/ptc_other/po_sand_eval.py eval --row DINOWM [--epoch 18]
  python results/ptc_other/po_sand_eval.py vrepro [--epoch 18]
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import po_sand as PS  # noqa: E402  (BASE, STORE, cfg, data_path, repo, encoder, device_record; passed, unchanged)

ROOT = PS.ROOT
RUNS = Path(os.environ.get("PO_RUNS") or ROOT / "runs" / "ptc_other")
QUANT = Path(os.environ.get("PO_SAND_QUANT") or ROOT / "results" / "acwm_phys" / "sand_h1f5_quant.json")   # the October values (V-repro)
RAW5 = list(range(0, 65, 5))
GROUPS = {"ind": "ind_test", "ood": "ood_test"}
KS = {53014: 26, 55053: 27, 57092: 28, 59131: 29, 61170: 30}
ENV = "acwm_push_sand"


def sha256(p):
    return PS.sha256(p)


def fresh(p):
    p = Path(p)
    if p.exists():
        raise SystemExit(f"{p} exists: never overwritten")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def baseline(dev, epoch):
    PS.repo()
    from omegaconf import OmegaConf
    from plan import load_model
    cfg = OmegaConf.load(PS.BASE / "hydra.yaml")
    ck = PS.BASE / "checkpoints" / f"model_{epoch}.pth"
    m = load_model(ck, cfg, cfg.num_action_repeat, dev)
    m.eval()                                  # VWorldModel.eval() does not return the model
    assert int(cfg.num_hist) == 1 and int(cfg.frameskip) == 5
    return m, cfg, ck


def episodes(cfg, split, n):
    """(base dataset, indices) of a test split, the October quant tool's path"""
    import hydra
    from datasets.acwm_phys_dset import load_acwm_phys_split
    ds = cfg.env.dataset
    kw = dict(n_rollout=ds.n_rollout, exclude=list(ds.exclude), normalize_action=cfg.normalize_action,
              action_dims=None if ds.action_dims is None else list(ds.action_dims), action_format=ds.action_format)
    S = load_acwm_phys_split(hydra.utils.instantiate(ds.transform), PS.data_path(cfg), split, **kw)
    base, idxs = (S.dataset, list(S.indices)) if hasattr(S, "indices") else (S, list(range(len(S))))
    return base, idxs[:n]


def frames_actions(base, i, raw=RAW5):
    """(13, 3, 224, 224) frames in [-1, 1]; (13, 20) step actions (step 12 zero)"""
    import torch
    vis = base.get_frames(i, raw)[0]["visual"]
    a = torch.as_tensor(base.actions[i], dtype=torch.float32)[:60].reshape(12, -1)
    return vis, torch.cat([a, torch.zeros(1, a.shape[1])], 0)


def count(model, z_raw, dev):
    """raw tokens (b, T, 196, 384) -> sand pixels (b, T) of the baseline decoder's frames"""
    import torch
    from eval_acwm_phys_quant import measure
    from cloth_size_eval import to_u8
    b, T = z_raw.shape[:2]
    with torch.no_grad():
        pd = model.proprio_encoder.emb_dim if hasattr(model.proprio_encoder, "emb_dim") else 10
        img = model.decode_obs({"visual": z_raw.to(dev).float(), "proprio": torch.zeros(b, T, pd, device=dev)})[0]["visual"]
    u8 = to_u8(img.reshape(b * T, *img.shape[2:]).cpu())
    return np.array([measure(ENV, f)[0]["sand"][0] for f in u8], np.float64).reshape(b, T)


def real_px(vis):
    from eval_acwm_phys_quant import measure
    from cloth_size_eval import to_u8
    return np.array([measure(ENV, f)[0]["sand"][0] for f in to_u8(vis)], np.float64)


def cmd_eval(a):
    import torch
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    sys.path.insert(0, os.path.join(PS.repo(), "repro", "eval"))      # measure, to_u8 (the DINO-WM checkout of FT_REPO_CLOTH)
    bm, bcfg, bck = baseline(dev, a.epoch)
    if a.row == "PTC":
        import po_sand_train as PT
        PT.swap()
        sys.path.insert(0, str(ROOT / "results" / "lc6_patch"))
        import lc6p_train as TR
        sys.path.insert(0, str(ROOT / "results" / "lehami_cloth"))
        import lc_eval as LE
        run = Path(a.run)
        rcfg = json.load(open(run / "config.json"))
        model = TR.M.build(rcfg["kind"], rcfg["arm"], None)
        w = run / f"weights_step{a.step}.pt"
        model.load_state_dict(torch.load(w, map_location="cpu", weights_only=True), strict=True)
        model = model.to(dev).eval()
        P, enc, resize = PS.encoder(dev)
        label = f"PTC_sand_s{rcfg['seed']}_e{KS[a.step]}"
        ck = {"path": str(w), "sha256": sha256(w)}
    else:
        label, ck = "DINOWM_sand", {"path": str(bck), "sha256": sha256(bck)}
    out = fresh(Path(a.out) if a.out else RUNS / "sand" / "eval" / f"{label}.npz")
    st_path = PS.STORE / "token_stats.npz"
    s = np.load(st_path)
    mu = torch.as_tensor(s["token_mean"], dtype=torch.float32, device=dev)
    sd = torch.as_tensor(s["token_std"], dtype=torch.float32, device=dev)
    arr = {}
    t0 = time.time()
    for g, split in GROUPS.items():
        base, idxs = episodes(bcfg, split, a.eps)
        n = len(idxs)
        R = {k: np.full((n, 13), np.nan) for k in ("real", "encdec", "roll", "one", "z1", "copy")}
        for s0 in range(0, n, a.bs):
            ii = idxs[s0: s0 + a.bs]
            fa = [frames_actions(base, i) for i in ii]
            vis = torch.stack([f[0] for f in fa])                                       # (b, 13, 3, 224, 224)
            act = torch.stack([f[1] for f in fa]).to(dev)                               # (b, 13, 20)
            b = vis.shape[0]
            for j in range(b):
                R["real"][s0 + j] = real_px(vis[j])
            with torch.no_grad():
                zb = bm.encode_obs({"visual": vis.to(dev), "proprio": torch.zeros(b, 13, 1, device=dev)})["visual"]   # (b, 13, 196, 384)
            R["encdec"][s0: s0 + b] = count(bm, zb, dev)
            if a.row == "PTC":
                tok = torch.stack([P.encode(enc, resize, vis[j], dev).to(dev) for j in range(b)]).float()   # the cache path
                Z = ((tok - mu) / sd).reshape(b, 13, -1)
                with torch.no_grad():
                    A = model.action_encoder(act)
                    roll = LE.forward("lehami", model, Z[:, :4], A, 3, 9)                                # (b, 9, D)
                    one = torch.stack([LE.forward("lehami", model, Z[:, k - 4:k], A, k - 1, 1)[:, -1] for k in range(4, 13)], 1)
                back = lambda q: q.reshape(b, 9, 196, -1) * sd + mu
                pr, po = back(roll), back(one)
                ostd = one.reshape(b, 9, 196, -1)
                zstd = Z.reshape(b, 13, 196, -1)
            else:
                with torch.no_grad():
                    z_r, _ = bm.rollout({"visual": vis[:, 3:4].to(dev), "proprio": torch.zeros(b, 1, 1, device=dev)}, act[:, 3:12])
                    pr = z_r["visual"][:, 1:10]
                    po = torch.stack([bm.rollout({"visual": vis[:, k - 1:k].to(dev), "proprio": torch.zeros(b, 1, 1, device=dev)}, act[:, k - 1:k])[0]["visual"][:, 1]
                                      for k in range(4, 13)], 1)
                zstd = (zb - mu) / sd
                ostd = (po - mu) / sd
            R["roll"][s0: s0 + b, 4:] = count(bm, pr, dev)
            R["one"][s0: s0 + b, 4:] = count(bm, po, dev)
            R["z1"][s0: s0 + b, 4:] = ((ostd - zstd[:, 4:]) ** 2).mean((-2, -1)).double().cpu().numpy()
            R["copy"][s0: s0 + b, 1:] = ((zstd[:, :-1] - zstd[:, 1:]) ** 2).mean((-2, -1)).double().cpu().numpy()
            print(f"{label} {g} {s0 + b}/{n} ({time.time() - t0:.0f} s)", flush=True)
        arr[f"episodes/{g}"] = np.array([base.video_names[i] for i in idxs])
        for k in ("real", "encdec", "roll", "one"):
            arr[f"px/{k}/{g}"] = R[k]
        arr[f"z1/{g}"], arr[f"z1/copy/{g}"] = R["z1"], R["copy"]
    meta = {"what": "Push Sand evaluation (design 4.1)", "row": a.row, "label": label, "checkpoint": ck, "baseline": {"path": str(bck), "sha256": sha256(bck)},
            "statistics": {"path": str(st_path), "sha256": sha256(st_path)}, "data_path": PS.data_path(bcfg), "episodes_per_group": a.eps,
            "device": PS.device_record(dev), "seconds": round(time.time() - t0, 1), "code_sha256": {"po_sand_eval.py": sha256(__file__)}}
    arr["meta"] = np.array(json.dumps(meta))
    np.savez(str(out) + ".tmp.npz", **arr)
    os.replace(str(out) + ".tmp.npz", out)
    print(f"wrote {out}", flush=True)
    return 0


def cmd_vrepro(a):
    import torch
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    sys.path.insert(0, os.path.join(PS.repo(), "repro", "eval"))      # measure, to_u8 (the DINO-WM checkout of FT_REPO_CLOTH)
    out = fresh(Path(a.out) if a.out else RUNS / "sand" / "vrepro.json")
    bm, bcfg, bck = baseline(dev, a.epoch)
    mean = {}
    for g, split in GROUPS.items():
        base, idxs = episodes(bcfg, split, a.eps)
        M, Rc = [], []
        for s0 in range(0, len(idxs), a.bs):
            ii = idxs[s0: s0 + a.bs]
            fa = [frames_actions(base, i) for i in ii]
            vis = torch.stack([f[0] for f in fa])
            act = torch.stack([f[1] for f in fa]).to(dev)
            b = vis.shape[0]
            with torch.no_grad():
                z_r, _ = bm.rollout({"visual": vis[:, :1].to(dev), "proprio": torch.zeros(b, 1, 1, device=dev)}, act[:, :12])
                zb = bm.encode_obs({"visual": vis.to(dev), "proprio": torch.zeros(b, 13, 1, device=dev)})["visual"]
            M.append(count(bm, z_r["visual"][:, :13], dev))
            Rc.append(count(bm, zb, dev))
        mean[g] = {"model": np.concatenate(M).mean(0), "recon": np.concatenate(Rc).mean(0)}
    q = json.load(open(QUANT))
    st = {g: q["sets"][split]["groups"]["all"]["sand"]["px_curve"] for g, split in GROUPS.items()}
    ks = list(range(1, 13))
    r = [float((mean["ood"]["model"][k] - mean["ind"]["model"][k]) / (mean["ood"]["recon"][k] - mean["ind"]["recon"][k])) for k in ks]
    r0 = [float((st["ood"]["model"][k] - st["ind"]["model"][k]) / (st["ood"]["recon"][k] - st["ind"]["recon"][k])) for k in ks]
    d = [abs(x - y) for x, y in zip(r, r0)]
    rec = {"check": "V-repro (design 6, 12.2.1): the baseline the October way, r(k) k = 1..12 against results/acwm_phys/sand_h1f5_quant.json", "k": ks,
           "r_here": r, "r_stored": r0, "abs_diff": d, "max_abs_diff": max(d), "passed": bool(max(d) <= 0.01), "baseline_sha256": sha256(bck),
           "quant_sha256": sha256(QUANT), "episodes_per_group": a.eps, "device": PS.device_record(dev), "code_sha256": {"po_sand_eval.py": sha256(__file__)}}
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1) + "\n")
    os.replace(tmp, out)
    print(f"wrote {out}; V-repro {'passed' if rec['passed'] else 'FAILED'}", flush=True)
    return 0 if rec["passed"] else 3


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval")
    e.add_argument("--row", required=True, choices=("PTC", "DINOWM"))
    e.add_argument("--run", default="")
    e.add_argument("--step", type=int, default=0)
    e.add_argument("--epoch", type=int, default=18)
    v = sub.add_parser("vrepro")
    v.add_argument("--epoch", type=int, default=18)
    for q in (e, v):
        q.add_argument("--device", default="cuda")
        q.add_argument("--eps", type=int, default=100)
        q.add_argument("--bs", type=int, default=10)
        q.add_argument("--threads", type=int, default=8)
        q.add_argument("--out", default="")
    a = ap.parse_args(argv)
    if a.cmd == "eval" and a.row == "PTC" and not (a.run and a.step in KS):
        raise SystemExit("PTC: --run and --step (53014 .. 61170) are required")
    return {"eval": cmd_eval, "vrepro": cmd_vrepro}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
