"""PT-C mechanism: evaluation of the teacher-forcing rows E5 (history 4), E4 (local conv) and the outside E5 (design results/lab/design/20261208_ptc_mechanism/
design.md 4.1, 6.1, 15, 20.5, 21; Lab 2026-12-08; Coder). dino_wm env, cwd = thread0-clothsize, GPU (RTX 3090 Ti, 6.1); counting on the CPU.

build   the evaluation checkpoint of one row-version in train.py's format with ckpt_tools.build (repro/colab/ckpt_tools.py, not changed): the row's slim (its
        config: E5 num_hist 4, E4 the conv predictor target), the predictor_multi.py states of epochs 14 and 15 (steps 57,750 and 61,875) and the decoder of the
        base run train_cloth_sim_h1f5 (the own decoder of every mid4 DINO-WM evaluation, as ckpt_tools merge keeps it for B) -> $DINO_TRAIN/outputs/<name>/
        checkpoints/model_{14,15}.pth and hydra.yaml. (ckpt_tools merge cannot take E5: its base predictor has the position table of one frame.) The check:
        the predictor, action and proprio encoder tensors equal the states', the decoder equals the base run's, the config's num_hist and predictor target.
        Versions: E5 mm = runs/ptc_mech/e5_mm (this machine, the disk-token run), E5 out = an outside upload folder (OUTSIDE_RUNS.md), E4 = runs/ptc_mech/e4_train.
eval    the reading of results/cloth_mid4/m4_dino_eval.py (passed, followed line for line here with the history made general; m4_dino_eval itself asserts
        num_hist 1): every lc_common.SETS key and the counts.npz episodes, frames as m4_dino_eval (eval_acwm_phys.Episode, model frames raw 0, 5, .., 60, the
        12 actions of 30 dims with the ind_train statistics), per episode and checkpoint:
          z_real    encode_obs of the 13 model frames
          rollout   context = the real frames c - H .. c - 1 (c = 4; H = 1: the real frame 3 alone, which is lcfs_dino_eval.rollout_c4; H = 4: the real frames
                    0-3, design 15), the actions of steps c - H .. 11, model.rollout (the window of the last H frames slides): tokens of steps 4..12
          one step  frame k from the real frames k - H .. k - 1 (cloth_size_eval.ahead with n = 1), k = 4..12
          drawn     own decoder (recon of z_real, rollout, one step) and the shared pair D_(n mod 2) (rollout, one step); cloth_size_eval2.objects counts
          E1 parts  z1_std / z1_std/copy in the PT-C-mid4 standardized space, and the raw z1 / z1/copy, as m4_dino_eval
        -> runs/ptc_mech/eval/tf/<label>.npz with the keys of dino_mid4.npz for the labels <label>_s0_e14, <label>_s0_e15 (label = E5, E5alt or E4).
collect the label files into runs/ptc_mech/eval/dino_pm.npz and dino_pm.json (the keys of dino_mid4.npz; the shared keys px/real, names, z1/copy,
        z1_std/copy must be equal in every label file).
choice  eval/e5_choice.json (design 20.5): which E5 version is the verdict's (the one that finished first and passed its checks; the Engineer chooses by the
        files' times before any value is read) and which is the other, with the training card and torch of each; the labels: chosen -> E5, other -> E5alt.
usage (cwd thread0-clothsize, env sourced):
  python results/ptc_mech/pm_tf_eval.py build --row E5 --version mm
  python results/ptc_mech/pm_tf_eval.py eval --row E5 --version mm --label E5 --out runs/ptc_mech/eval/tf
  python results/ptc_mech/pm_tf_eval.py collect --dir runs/ptc_mech/eval
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "results" / "cloth_mid4"))
C4 = 4
EPOCHS = (14, 15)
BASE_RUN = "train_cloth_sim_h1f5"
VIDEO = {"nine/ind": (0, 50), "ln1/a010": (0, 50), "pr420/a420": (0, 50)}
VERSIONS = {
    ("E5", "mm"): {"slim": "runs/ptc_mech/e5_mm/cloth_sim_slim_h4.pt", "states": "runs/ptc_mech/e5_mm/out", "stem": "train_cloth_sim_h1f5_mid4h4_s0",
                   "name": "train_cloth_sim_h1f5_mid4h4_s0", "H": 4},
    ("E5", "out"): {"slim": "runs/ptc_mech/e5_mm/cloth_sim_slim_h4.pt", "states": None, "stem": "train_cloth_sim_h1f5_mid4h4_s0",
                    "name": "train_cloth_sim_h1f5_mid4h4out_s0", "H": 4},
    ("E4", "local"): {"slim": "runs/ptc_mech/e4_train/cloth_sim_slim_conv.pt", "states": "runs/ptc_mech/e4_train/out", "stem": "train_cloth_sim_h1f5_mid4conv_s0",
                      "name": "train_cloth_sim_h1f5_mid4conv_s0", "H": 1},
}
SHARED_KEYS = ("px/real/", "names/", "z1/copy/", "z1_std/copy/")


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def spec_of(row, version, states_dir=""):
    v = dict(VERSIONS[(row, version)])
    if states_dir:
        v["states"] = states_dir
    if not v["states"]:
        raise SystemExit(f"{row} {version}: give --states_dir (the folder with {v['stem']}_ep14.pt and _ep15.pt)")
    v["slim"] = str(ROOT / v["slim"]) if not os.path.isabs(v["slim"]) else v["slim"]
    v["states"] = str(ROOT / v["states"]) if not os.path.isabs(v["states"]) else v["states"]
    return v


def repo_paths():
    for p in (str(ROOT / "thread0-clothsize"), str(ROOT / "thread0-clothsize" / "repro" / "colab"), str(ROOT / "thread0-clothsize" / "repro" / "eval"), str(HERE)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import pm_e4
    pm_e4.pred_variants()                         # registers predfno_pred_variants (E4's pickled predictor class) before any load


def cmd_build(a):
    import torch
    repo_paths()
    import ckpt_tools as CT
    v = spec_of(a.row, a.version, a.states_dir)
    train = Path(os.environ.get("DINO_TRAIN") or ROOT / "train_runs")
    dst = train / "outputs" / v["name"]
    if (dst / "checkpoints").exists() and any((dst / "checkpoints" / f"model_{e}.pth").exists() for e in EPOCHS):
        raise SystemExit(f"{dst} has checkpoints: never overwritten")
    base = torch.load(train / "outputs" / BASE_RUN / "checkpoints" / "model_latest.pth", map_location="cpu", weights_only=False)
    decf = Path(a.work) / f"decoder_{BASE_RUN}.pt"
    decf.parent.mkdir(parents=True, exist_ok=True)
    if not decf.exists():
        torch.save({"decoder": base["decoder"].state_dict()}, decf)
    rec = {"row": a.row, "version": a.version, "name": v["name"], "slim": v["slim"], "slim_sha256": sha(v["slim"]), "decoder_from": f"{BASE_RUN}/model_latest.pth",
           "epochs": {}, "note": "built on the CPU: the ViT's attention mask (ones) is stored on the CPU; load_model's map_location moves it"}
    ok = True
    real_to = torch.Tensor.to

    def to_cpu(self, *args, **kw):                # models/vit.py builds its block-causal mask with .to('cuda'); kept on the CPU here (the same ones);
        if args and args[0] == "cuda":            # load_model's map_location moves every stored tensor to the evaluation card
            return self
        return real_to(self, *args, **kw)
    for e in EPOCHS:
        stf = Path(v["states"]) / f"{v['stem']}_ep{e}.pt"
        torch.Tensor.to = to_cpu
        try:
            CT.build(v["slim"], str(stf), str(decf), str(train), v["name"])
        finally:
            torch.Tensor.to = real_to
        ck = torch.load(dst / "checkpoints" / f"model_{e}.pth", map_location="cpu", weights_only=False)
        st = torch.load(stf, map_location="cpu")
        eq = {k: all(torch.equal(ck[k].state_dict()[n], t) for n, t in st[k].items()) and sorted(ck[k].state_dict()) == sorted(st[k])
              for k in ("predictor", "action_encoder", "proprio_encoder")}
        dsd, bsd = ck["decoder"].state_dict(), base["decoder"].state_dict()
        eq["decoder_equal_base"] = sorted(dsd) == sorted(bsd) and all(torch.equal(dsd[n], bsd[n]) for n in bsd)
        eq["epoch"] = int(ck["epoch"]) == e
        rec["epochs"][e] = {"state": str(stf), "state_sha256": sha(stf), "checkpoint_sha256": sha(dst / "checkpoints" / f"model_{e}.pth"), **eq}
        ok = ok and all(eq.values())
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(dst / "hydra.yaml")
    rec["num_hist"], rec["predictor_target"] = int(cfg.num_hist), str(cfg.predictor._target_)
    ok = ok and rec["num_hist"] == v["H"] and (rec["predictor_target"] == ("pm_e4.conv_predictor" if a.row == "E4" else "models.vit.ViTPredictor"))
    rec["passed"], rec["utc"] = ok, utc()
    out = Path(a.work) / f"build_{a.row}_{a.version}.json"
    out.write_text(json.dumps(rec, indent=1))
    print(f"build {a.row} {a.version}: passed {ok} -> {dst}", flush=True)
    return 0 if ok else 3


def sha(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def rollout_h(model, fo, fa, H, dev):
    """the rollout from the real context frames c - H .. c - 1 with the actions of steps c - H .. 11 -> tokens of steps 4..12 (9, 196, 384); H = 1 is
    lcfs_dino_eval.rollout_c4 (the real frame 3 alone)"""
    import torch
    zr, _ = model.rollout({"visual": fo[None, C4 - H:C4].to(dev), "proprio": torch.zeros(1, H, 1, device=dev)}, fa[None, C4 - H:].to(dev))
    v = zr["visual"][0]                           # the H context frames, then the 9 predicted frames of steps 4..12
    assert v.shape[0] == H + 13 - C4, v.shape
    return v[H:]


def cmd_eval(a):
    import m4_train as MT
    P, _ = MT.swap()
    import hydra
    import torch
    repo_paths()
    v = spec_of(a.row, a.version, "x")
    out = Path(a.out) / f"{a.label}.npz"
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    P.dino_env()
    sys.path.insert(0, str(P.ROOT / "results" / "lehami_lcfs"))
    sys.path.insert(0, str(P.ROOT / "results" / "lc6_patch"))
    from cloth_size_eval import ahead, load_model
    from cloth_size_eval import to_u8
    from datasets.acwm_phys_dset import ACWMPhysDataset
    from eval_acwm_phys import Episode, OBS_HW
    import lc6p_decoder as D
    import lc6p_vread as VR
    t0 = time.time()
    dev = torch.device(a.device)
    models, cfg, ckpts = {}, None, {}
    for e in EPOCHS:
        lab = f"{a.label}_s0_e{e}"
        models[lab], c = load_model(v["name"], e, dev)
        cfg = cfg or c
        path = os.path.join(os.environ["DINO_TRAIN"], "outputs", v["name"], "checkpoints", f"model_{e}.pth")
        ckpts[lab] = {"path": path, "sha256": P.sha256(path)}
    H, f, hw = int(cfg.num_hist), int(cfg.frameskip), OBS_HW["cloth_sim"]
    assert f == 5 and H == v["H"], (f, H)
    st = np.load(P.STATS, allow_pickle=False)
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
    sets = list(P.L.SETS.items())[: a.max_sets] if a.max_sets else list(P.L.SETS.items())
    try:
        for key, (root, split) in sets:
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
                        roll[i, C4:] = rollout_h(model, fo, fa, H, dev)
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
            print(f"[{a.label} {key}] {n} episodes ({time.time() - t0:.0f} s)", flush=True)
    finally:
        if pool is not None:
            pool.shutdown()
    meta = {"design": "results/lab/design/20261208_ptc_mechanism/design.md 4.1, 15, 20.5", "row": a.row, "version": a.version, "label": a.label,
            "models": {lab: [v["name"], e] for lab, e in zip(models, EPOCHS)}, "checkpoints": ckpts, "c": C4, "H": H, "frameskip": f,
            "context": "real frames c - H .. c - 1, the window of the last H frames slides (design 15)" if H > 1 else "the real frame 3 alone",
            "checks": checks, "stats": str(P.STATS), "stats_sha256": P.sha256(P.STATS),
            "decoders_sha256": {p: P.sha256(Path(P.DEC) / f"D{p}" / "decoder.pt") for p in (0, 1)}, "device": P.FC.device_record(a.device), "max_eps": a.max_eps,
            "code_sha256": {"pm_tf_eval.py": P.sha256(__file__), "m4_dino_eval.py (followed)": P.sha256(P.ROOT / "results/cloth_mid4/m4_dino_eval.py"),
                            "lc6p_vread.py": P.sha256(VR.__file__)}, "seconds": round(time.time() - t0, 1)}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez(tmp, **out_arr)
    os.replace(tmp, out)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1, default=str))
    print(f"wrote {out}", flush=True)
    return 0



def cmd_collect(a):
    d = Path(a.dir)
    files = sorted((d / "tf").glob("*.npz"))
    if not files:
        raise SystemExit(f"no label files in {d / 'tf'}")
    arr, meta, shared_ok = {}, {"labels": {}, "models": {}, "device": None, "utc": utc()}, True
    for p in files:
        z = np.load(p, allow_pickle=False)
        m = json.load(open(p.with_suffix(".json")))
        for k in z.files:
            if k.startswith(SHARED_KEYS):
                if k in arr:
                    same = np.array_equal(arr[k], z[k], equal_nan=True) if arr[k].dtype.kind == "f" else np.array_equal(arr[k], z[k])
                    shared_ok = shared_ok and same
                else:
                    arr[k] = z[k]
            else:
                arr[k] = z[k]
        meta["labels"][m["label"]] = {"file": p.name, "row": m["row"], "version": m["version"], "H": m["H"], "device": m["device"], "checkpoints": m["checkpoints"]}
        meta["models"].update(m["models"])
        meta["device"] = m["device"] if meta["device"] is None else meta["device"]
        if m["device"].get("gpu") != meta["device"].get("gpu"):
            meta["device"] = {"gpu": "mixed", "per_label": {k: v["device"].get("gpu") for k, v in meta["labels"].items()}}
    meta["shared_keys_equal"] = shared_ok
    if not shared_ok:
        raise SystemExit("the shared keys (px/real, names, z1/copy, z1_std/copy) differ between label files")
    tmp = d / "dino_pm.tmp.npz"
    np.savez(tmp, **arr)
    os.replace(tmp, d / "dino_pm.npz")
    (d / "dino_pm.json").write_text(json.dumps(meta, indent=1, default=str))
    print(f"collect: {len(files)} label files -> {d / 'dino_pm.npz'}", flush=True)
    return 0


def cmd_choice(a):
    out = Path(a.dir) / "e5_choice.json"
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    rec = {"chosen": a.chosen, "chosen_card": a.chosen_card, "chosen_torch": a.chosen_torch, "alt": a.alt or None, "alt_card": a.alt_card or None,
           "alt_torch": a.alt_torch or None, "chosen_by": a.by, "rule": "design 20.5: the version that finished first (TRAIN_DONE time) and passed its checks, "
           "chosen by file times before any evaluation value is read", "labels": {"E5": a.chosen, "E5alt": a.alt or None}, "utc": utc()}
    out.write_text(json.dumps(rec, indent=1))
    print(f"choice: E5 = {a.chosen}, E5alt = {a.alt or None}", flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    sub = ap.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    e = sub.add_parser("eval")
    for p in (b, e):
        p.add_argument("--row", required=True, choices=("E5", "E4"))
        p.add_argument("--version", required=True, choices=("mm", "out", "local"))
        p.add_argument("--states_dir", default="")
    b.add_argument("--work", default=str(ROOT / "runs" / "ptc_mech" / "tf_build"))
    e.add_argument("--label", required=True, choices=("E5", "E5alt", "E4"))
    e.add_argument("--out", required=True)
    e.add_argument("--device", default="cuda")
    e.add_argument("--workers", type=int, default=8)
    e.add_argument("--max_eps", type=int, default=0)
    e.add_argument("--max_sets", type=int, default=0)
    c = sub.add_parser("collect")
    c.add_argument("--dir", required=True)
    h = sub.add_parser("choice")
    h.add_argument("--dir", required=True)
    h.add_argument("--chosen", required=True, choices=("mm", "out"))
    h.add_argument("--chosen_card", required=True)
    h.add_argument("--chosen_torch", required=True)
    h.add_argument("--alt", default="", choices=("", "mm", "out"))
    h.add_argument("--alt_card", default="")
    h.add_argument("--alt_torch", default="")
    h.add_argument("--by", required=True)
    a = ap.parse_args(argv)
    return {"build": cmd_build, "eval": cmd_eval, "collect": cmd_collect, "choice": cmd_choice}[a.command](a)


if __name__ == "__main__":
    sys.exit(main())
