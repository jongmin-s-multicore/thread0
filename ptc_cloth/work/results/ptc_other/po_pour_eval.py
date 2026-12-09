"""PT-C on other datasets, ACWM-Phys Pour Water: the evaluation of PT-C pour and the baseline DINO-WM train_pw_h1f5 (design
results/lab/design/20261208_ptc_other_datasets/design.md 16.3, 16.5, 17; Lab 2026-12-08; Coder 2 2026-12-08). dino_wm env, GPU (the host's card; CPU for tests),
cwd thread0-clothsize (the DINO-WM checkout). Follows po_sand_eval.py (passed, not changed).

October code used (FT_REPO_CLOTH/repro/eval/eval_pour_water.py, the hanbin5/water branch's blob e92fb6a9, imported unchanged as E): water_mask (HSV hue 98-110,
  saturation > 70, value > 100), band_count (the box-floor band x 140-310, y 225-300 of 360 px, scaled to the frame size), to_u8, water_px_frame0 (W0 = water
  pixels of the raw 360 px frame 0), W0_SPLIT 4000, FILL_FROM 250. It imports cv2, decord, skimage and the repo's LPIPS module.
Episodes: the baseline's ind_test and ood_test through load_acwm_pour_water_split (the October path: default_transform 224, the training statistics of the 980
  ind_train episodes), all 50 of each. Groups: ind = ind_test; low / high = ood_test with W0 < 4000 / >= 4000 (October: 26 / 24).
Model frames raw 0, 5, .., 295 (60). Actions: the dataset's normalized actions (dims 1, 3), raw 5t .. 5t + 4 joined for model step t (10 per step); step 59's
  actions lead past the episode and are never used.
Drawing and counting: every frame is drawn by the baseline's decoder (decode_obs) and counted twice with the October mask: band (E.band_count at 224) and full
  (water_mask over the whole 224 frame). real = the real frame (224, the dataset transform) counted the same way; encdec = the real frame's tokens (the
  baseline's encode_obs) drawn by the decoder.
Rows (design 17, Q2: the real frames 0-3, then a rollout to the episode's end, model steps 4-59):
  PTC     a PT-C pour run-checkpoint: po_pour_train.swap() (the pour statistics, actions, ACT_IN 10; PO_POUR_STARTS is read but not used here), lc6p_train's model
          of the run's config with the strict weights; tokens of the cache path standardized with the pour statistics; rollout = lc_eval.forward("lehami") from
          the real frames 0-3 with the actions of steps 3..58 -> frames 4..59; one step k = 4..59 from the real k-4..k-1. The predicted tokens de-standardized are
          drawn by the baseline's decoder. V-decode (design 6): px/vdecode/<g> = the real frames' cache-path tokens standardized and turned back by the same
          path, drawn and counted (to set beside encdec).
  DINOWM  the baseline train_pw_h1f5, model_<epoch> (default 6: the October evaluation's checkpoint, results/acwm_phys/pour_h1f5.json ckpt_epoch): history 1;
          rollout = model.rollout from the real frame 3 with the actions of steps 3..58 -> frames 4..59; one step k from the real frame k - 1.
  z1/<g> (n, 60): mean over tokens and channels of (one step - real)^2 in PT-C's standardized space (the pour statistics) for both rows; z1/copy/<g>: the same of
  (real k-1 - real k). Steps 0-3 NaN for z1, step 0 for copy.
Output <PO_RUNS>/pour/eval/<label>.npz (labels PTC_pour_s<S>_e<26..30>, DINOWM_pour), keys: episodes/<g> (names), w0/<g>, px/<band|full>/<real|encdec|roll|one>/<g>
  (n, 60; roll and one NaN at steps 0-3), px/<band|full>/vdecode/<g> (PTC only), z1/<g>, z1/copy/<g>, meta (json: checkpoint sha256, decoder sha256, device,
  statistics sha256, data path, the October code's sha256).
vrepro (design 16.5, 17): the baseline the October way (eval_pour_water.py M3: rollout from the real frame 0 with every action -> frames 0..59; per episode the
  band count of the model's frames at raw >= FILL_FROM, i.e. steps 50-59, averaged) -> the group means (ind, low, high) against results/pour_water/h1f5_ep6.json
  (PO_POUR_OCT: sets/<split>/m3_fill/<group>/model_px[0], the same checkpoint and episodes); passed when every |here - stored| / stored <= 0.02. The real and
  encoder-decoder fills beside them (gt_px, recon_px; no rule) -> <PO_RUNS>/pour/vrepro.json
Outputs are never overwritten. Nothing but paths and counts is printed.
usage (cwd thread0-clothsize, env sourced; PO_POUR_STORE, PO_POUR_BASE, PO_POUR_DATA as for po_pour.py):
  python results/ptc_other/po_pour_eval.py eval --row PTC --run train_runs/ptc_other/PTC_pour_s0 --step 61170 [--device cuda] [--eps 50] [--bs 4]
  python results/ptc_other/po_pour_eval.py eval --row DINOWM [--epoch 6]
  python results/ptc_other/po_pour_eval.py vrepro [--epoch 6]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import po_pour as PP  # noqa: E402  (BASE, STORE, cfg, data_path, repo, encoder, device_record)

ROOT = PP.ROOT
RUNS = Path(os.environ.get("PO_RUNS") or ROOT / "runs" / "ptc_other")
OCT = Path(os.environ.get("PO_POUR_OCT") or ROOT / "results" / "pour_water" / "h1f5_ep6.json")   # the October M3 fills (V-repro)
K, FS = 60, 5
RAW = list(range(0, K * FS, FS))
SPLITS = {"ind_test": ("ind",), "ood_test": ("low", "high")}
OCT_GROUP = {"ind": ("ind_test", "all"), "low": ("ood_test", "low"), "high": ("ood_test", "high")}
KS = {53014: 26, 55053: 27, 57092: 28, 59131: 29, 61170: 30}
REL_MAX = 0.02
DEC_CHUNK = 64


def sha256(p):
    return PP.sha256(p)


def fresh(p):
    p = Path(p)
    if p.exists():
        raise SystemExit(f"{p} exists: never overwritten")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def october():
    """eval_pour_water.py of the DINO-WM checkout (FT_REPO_CLOTH), unchanged"""
    d = os.path.join(PP.repo(), "repro", "eval")
    if d not in sys.path:
        sys.path.insert(0, d)
    import eval_pour_water as E
    return E


def baseline(dev, epoch):
    PP.repo()
    from omegaconf import OmegaConf
    from plan import load_model
    cfg = OmegaConf.load(PP.BASE / "hydra.yaml")
    ck = PP.BASE / "checkpoints" / f"model_{epoch}.pth"
    m = load_model(ck, cfg, cfg.num_action_repeat, dev)
    m.eval()                                  # VWorldModel.eval() does not return the model
    assert int(cfg.num_hist) == 1 and int(cfg.frameskip) == FS
    return m, cfg, ck


def episodes(cfg, split, n):
    """(base dataset, indices) of a test split, the October path (load_acwm_pour_water_split, default_transform)"""
    from datasets.acwm_pour_water_dset import load_acwm_pour_water_split
    from datasets.img_transforms import default_transform
    ds = cfg.env.dataset
    base = load_acwm_pour_water_split(default_transform(cfg.img_size), PP.data_path(cfg), split, n_rollout=ds.n_rollout, exclude=ds.exclude,
                                      normalize_action=cfg.normalize_action)
    return base, list(range(len(base)))[:n]


def groups_of(E, base, idxs, split):
    """{group: positions in idxs} and the W0 of each episode (October: ood_test split by W0 < 4000)"""
    w0 = np.array([E.water_px_frame0(base, i) for i in idxs], np.int64)
    if split == "ind_test":
        return {"ind": np.arange(len(idxs))}, w0
    return {"low": np.where(w0 < E.W0_SPLIT)[0], "high": np.where(w0 >= E.W0_SPLIT)[0]}, w0


def frames_actions(base, i):
    """(60, 3, 224, 224) frames in [-1, 1]; (60, 10) step actions (step 59 is raw 295-299: action 299 leads past the episode; never used)"""
    import torch
    vis = base.get_frames(i, RAW)[0]["visual"]
    a = torch.as_tensor(base.actions[i], dtype=torch.float32)
    assert a.shape[0] == K * FS, a.shape
    return vis, a.reshape(K, -1)


def full_count(E, frames_u8):
    return np.array([E.water_mask(f).sum() for f in frames_u8], np.float64)


def counts(E, u8):
    return {"band": E.band_count(u8, u8.shape[1]), "full": full_count(E, u8)}


def decode_count(E, model, z_raw, dev):
    """raw tokens (b, T, 196, 384) -> {"band", "full"}: water pixels (b, T) of the baseline decoder's frames (decoded DEC_CHUNK frames at a time)"""
    import torch
    b, T = z_raw.shape[:2]
    flat = z_raw.reshape(b * T, 1, *z_raw.shape[2:])
    pd = model.proprio_encoder.emb_dim if hasattr(model.proprio_encoder, "emb_dim") else 10
    out = {"band": [], "full": []}
    for s in range(0, len(flat), DEC_CHUNK):
        q = flat[s: s + DEC_CHUNK].to(dev).float()
        with torch.no_grad():
            img = model.decode_obs({"visual": q, "proprio": torch.zeros(len(q), 1, pd, device=dev)})[0]["visual"][:, 0]
        c = counts(E, E.to_u8(img.cpu()))
        for k in out:
            out[k].append(c[k])
    return {k: np.concatenate(v).reshape(b, T) for k, v in out.items()}


def cmd_eval(a):
    import torch
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    E = october()
    bm, bcfg, bck = baseline(dev, a.epoch)
    if a.row == "PTC":
        import po_pour_train as PT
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
        P, enc, resize = PP.encoder(dev)
        label = f"PTC_pour_s{rcfg['seed']}_e{KS[a.step]}"
        ck = {"path": str(w), "sha256": sha256(w)}
    else:
        label, ck = "DINOWM_pour", {"path": str(bck), "sha256": sha256(bck)}
    out = fresh(Path(a.out) if a.out else RUNS / "pour" / "eval" / f"{label}.npz")
    st_path = PP.STORE / "token_stats.npz"
    s = np.load(st_path)
    mu = torch.as_tensor(s["token_mean"], dtype=torch.float32, device=dev)
    sd = torch.as_tensor(s["token_std"], dtype=torch.float32, device=dev)
    kinds = ("real", "encdec", "roll", "one") + (("vdecode",) if a.row == "PTC" else ())
    arr, n_roll = {}, K - 4
    t0 = time.time()
    for split, gnames in SPLITS.items():
        base, idxs = episodes(bcfg, split, a.eps)
        grp, w0 = groups_of(E, base, idxs, split)
        n = len(idxs)
        R = {(m, k): np.full((n, K), np.nan) for m in ("band", "full") for k in kinds}
        R1, Rc = np.full((n, K), np.nan), np.full((n, K), np.nan)
        for s0 in range(0, n, a.bs):
            ii = idxs[s0: s0 + a.bs]
            fa = [frames_actions(base, i) for i in ii]
            vis = torch.stack([f[0] for f in fa])                                       # (b, 60, 3, 224, 224)
            act = torch.stack([f[1] for f in fa]).to(dev)                               # (b, 60, 10)
            b = vis.shape[0]
            for j in range(b):
                c = counts(E, E.to_u8(vis[j]))
                for m in ("band", "full"):
                    R[(m, "real")][s0 + j] = c[m]
            with torch.no_grad():
                zb = torch.cat([bm.encode_obs({"visual": vis[:, t: t + 20].to(dev), "proprio": torch.zeros(b, len(range(t, min(t + 20, K))), 1, device=dev)})["visual"]
                                for t in range(0, K, 20)], 1)                            # (b, 60, 196, 384)
            dc = {"encdec": decode_count(E, bm, zb, dev)}
            if a.row == "PTC":
                tok = torch.stack([P.encode(enc, resize, vis[j], dev).to(dev) for j in range(b)]).float()   # the cache path
                Z = ((tok - mu) / sd).reshape(b, K, -1)
                with torch.no_grad():
                    A = model.action_encoder(act)
                    roll = LE.forward("lehami", model, Z[:, :4], A, 3, n_roll)                           # (b, 56, D): frames 4..59
                    one = torch.stack([LE.forward("lehami", model, Z[:, k - 4:k], A, k - 1, 1)[:, -1] for k in range(4, K)], 1)
                back = lambda q, T: q.reshape(b, T, 196, -1) * sd + mu
                pr, po = back(roll, n_roll), back(one, n_roll)
                dc["vdecode"] = decode_count(E, bm, back(Z, K), dev)
                ostd = one.reshape(b, n_roll, 196, -1)
                zstd = Z.reshape(b, K, 196, -1)
            else:
                with torch.no_grad():
                    z_r, _ = bm.rollout({"visual": vis[:, 3:4].to(dev), "proprio": torch.zeros(b, 1, 1, device=dev)}, act[:, 3:K - 1])
                    pr = z_r["visual"][:, 1:1 + n_roll]
                    po = torch.stack([bm.rollout({"visual": vis[:, k - 1:k].to(dev), "proprio": torch.zeros(b, 1, 1, device=dev)}, act[:, k - 1:k])[0]["visual"][:, 1]
                                      for k in range(4, K)], 1)
                zstd = (zb - mu) / sd
                ostd = (po - mu) / sd
            assert pr.shape[1] == n_roll and po.shape[1] == n_roll
            dc["roll"], dc["one"] = decode_count(E, bm, pr, dev), decode_count(E, bm, po, dev)
            for k, c in dc.items():
                for m in ("band", "full"):
                    if k in ("roll", "one"):
                        R[(m, k)][s0: s0 + b, 4:] = c[m]
                    else:
                        R[(m, k)][s0: s0 + b] = c[m]
            R1[s0: s0 + b, 4:] = ((ostd - zstd[:, 4:]) ** 2).mean((-2, -1)).double().cpu().numpy()
            Rc[s0: s0 + b, 1:] = ((zstd[:, :-1] - zstd[:, 1:]) ** 2).mean((-2, -1)).double().cpu().numpy()
            print(f"{label} {split} {s0 + b}/{n} ({time.time() - t0:.0f} s)", flush=True)
        for g in gnames:
            pos = grp[g]
            arr[f"episodes/{g}"] = np.array([base.video_names[idxs[p]] for p in pos])
            arr[f"w0/{g}"] = w0[pos]
            for (m, k), v in R.items():
                arr[f"px/{m}/{k}/{g}"] = v[pos]
            arr[f"z1/{g}"], arr[f"z1/copy/{g}"] = R1[pos], Rc[pos]
    meta = {"what": "Pour Water evaluation (design 16.3, 17)", "row": a.row, "label": label, "checkpoint": ck, "baseline": {"path": str(bck), "sha256": sha256(bck)},
            "statistics": {"path": str(st_path), "sha256": sha256(st_path)}, "data_path": PP.data_path(bcfg), "episodes_per_split": a.eps,
            "groups": {g: int(len(arr[f"episodes/{g}"])) for g in ("ind", "low", "high")}, "steps": "rollout and one step at model steps 4-59 (raw 20-295)",
            "masks": {"band": "eval_pour_water.band_count at 224 (x 140-310, y 225-300 of 360 px scaled)", "full": "eval_pour_water.water_mask over the 224 frame"},
            "october_code": {"eval_pour_water.py": sha256(E.__file__)}, "device": PP.device_record(dev), "seconds": round(time.time() - t0, 1),
            "code_sha256": {"po_pour_eval.py": sha256(__file__), "po_pour.py": sha256(PP.__file__)}}
    arr["meta"] = np.array(json.dumps(meta))
    np.savez(str(out) + ".tmp.npz", **arr)
    os.replace(str(out) + ".tmp.npz", out)
    print(f"wrote {out}", flush=True)
    return 0


def cmd_vrepro(a):
    import torch
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    E = october()
    out = fresh(Path(a.out) if a.out else RUNS / "pour" / "vrepro.json")
    bm, bcfg, bck = baseline(dev, a.epoch)
    fill_k = [k for k in range(K) if k * FS >= E.FILL_FROM]
    assert fill_k == list(range(50, 60)), fill_k
    here = {}
    for split, gnames in SPLITS.items():
        base, idxs = episodes(bcfg, split, a.eps)
        grp, _ = groups_of(E, base, idxs, split)
        F = {m: np.full(len(idxs), np.nan) for m in ("model", "recon", "gt")}
        for s0 in range(0, len(idxs), a.bs):
            ii = idxs[s0: s0 + a.bs]
            fa = [frames_actions(base, i) for i in ii]
            vis = torch.stack([f[0] for f in fa])
            act = torch.stack([f[1] for f in fa]).to(dev)
            b = vis.shape[0]
            with torch.no_grad():
                z_r, _ = bm.rollout({"visual": vis[:, :1].to(dev), "proprio": torch.zeros(b, 1, 1, device=dev)}, act[:, :K - 1])
                zb = torch.cat([bm.encode_obs({"visual": vis[:, t: t + 20].to(dev), "proprio": torch.zeros(b, len(range(t, min(t + 20, K))), 1, device=dev)})["visual"]
                                for t in range(0, K, 20)], 1)
            F["model"][s0: s0 + b] = decode_count(E, bm, z_r["visual"][:, fill_k], dev)["band"].mean(1)
            F["recon"][s0: s0 + b] = decode_count(E, bm, zb[:, fill_k], dev)["band"].mean(1)
            F["gt"][s0: s0 + b] = np.array([E.band_count(E.to_u8(vis[j, fill_k]), 224).mean() for j in range(b)])
        for g in gnames:
            here[g] = {m: float(F[m][grp[g]].mean()) for m in F} | {"n": int(len(grp[g]))}
    oc = json.load(open(OCT))["sets"]
    stored = {g: {m: float(oc[sp]["m3_fill"][gg][f"{m}_px"][0]) for m in ("model", "recon", "gt")} for g, (sp, gg) in OCT_GROUP.items()}
    rel = {g: abs(here[g]["model"] - stored[g]["model"]) / stored[g]["model"] for g in here}
    rec = {"check": f"V-repro (design 16.5, 17): the baseline the October way (M3: rollout from the real frame 0 with every action; band water pixels at model steps "
           f"50-59, mean per episode, then per group) against {OCT.name} m3_fill model_px; |here - stored| / stored <= {REL_MAX} for ind, low and high",
           "here": here, "stored": stored, "rel_diff_model": rel, "max_rel_diff_model": max(rel.values()),
           "rel_diff_gt_recon": {g: {m: abs(here[g][m] - stored[g][m]) / max(stored[g][m], 1.0) for m in ("gt", "recon")} for g in here},
           "passed": bool(max(rel.values()) <= REL_MAX), "baseline_sha256": sha256(bck), "october_json_sha256": sha256(OCT), "episodes_per_split": a.eps,
           "october_code": {"eval_pour_water.py": sha256(E.__file__)}, "device": PP.device_record(dev), "code_sha256": {"po_pour_eval.py": sha256(__file__)}}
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
    e.add_argument("--epoch", type=int, default=6)
    v = sub.add_parser("vrepro")
    v.add_argument("--epoch", type=int, default=6)
    for q in (e, v):
        q.add_argument("--device", default="cuda")
        q.add_argument("--eps", type=int, default=50)
        q.add_argument("--bs", type=int, default=4)
        q.add_argument("--threads", type=int, default=8)
        q.add_argument("--out", default="")
    a = ap.parse_args(argv)
    if a.cmd == "eval" and a.row == "PTC" and not (a.run and a.step in KS):
        raise SystemExit("PTC: --run and --step (53014 .. 61170) are required")
    return {"eval": cmd_eval, "vrepro": cmd_vrepro}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
