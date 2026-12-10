"""LC evaluation of one LeWM or LeHami cloth run-checkpoint (measure.md 2.2, 2.3, 8; notes/lehami.md "## LC"; Coder 2026-11-28). le-wm env, GPU (or CPU).
Writes latents only (no probe, no value): the probes and every quantity are lc_analyze.py's.

Model: LeWM (--kind lewm): eval_phyworld.load_model(<checkpoint dir with config.json>, weights); z = JEPA.encode emb (192, after LeWM's projector).
       LeHami (--kind lehami): lh_common.build_model(arm, seed, action_dim) of the run's config.json + strict state dict; z = q (96, encode emb).
       float32, eval mode, no autocast (as eval_phyworld.py and eval_lehami.py).
Frames: data_ssd/lehami_cloth/eval_sets.h5 (lc_prep.py) and, for the in-range probe frames, data_ssd/lehami_cloth/all9_train.h5 (episodes fit_episode of
       counts.npz); eval_phyworld.Encoder (the LeWM image preprocessing).
Actions: the six raw dims z-scored with the mean and std (torch, Bessel) of the non-NaN rows of the action column of the run's own training file (LeWM:
       config.yaml data.dataset.name; LeHami: config.json h5) = le-wm utils.get_column_normalizer on that file; NaN -> 0 (lejepa_forward,
       train_lehami.prepare). For LeHami the stats must also equal the run's config.json "action" record.
Predictions (raw frame interval; measure.md 8): action embedding of raw step t = action_encoder(u[t]) (u[t] takes raw frame t to t+1).
  LeWM   frame t+1 from the embeddings of raw t-2..t and the action embeddings of t-2..t (predict(...)[:, -1], as JEPA.rollout / training).
  LeHami state (q, p) at raw t, p = lehami.derivative.p_causal_last of q at raw t-3..t (float32), then predictor([q, p], action_encoder(u[t])) -> raw t+1.
  rollout   LeWM from the real raw 0-2, LeHami from the real raw 0-3, self-fed to raw 60; z_roll[:, k] = the prediction at raw 5k (k >= 1), z_roll[:, 0] = real.
  one step  k = 2..12: real frames up to raw s = 5(k-1) (LeWM s-2..s, LeHami s-3..s), five self-fed raw steps -> raw 5k; k = 1 is the rollout's step 1;
            z_one[:, 0] NaN.
  raw 1     (narrative) k = 1..12: real up to raw 5k - 1, one raw step -> raw 5k.
Output npz (float32): for every set S of lc_common.SETS: z_real/S, z_roll/S, z_one/S, z_raw1/S (n, 13, D); zs/S (n, 13, 4, D) of the four shifts of the
  out-of-range fit sets; zv/ln1/a010 (n, 13, 2, D) of V-pos; zfit (9, n_fit, 13, 5, D) of the in-range probe frames (unshifted + SHIFTS4); meta (json).
usage: le-wm/.venv/bin/python -I lc_eval.py --kind lewm|lehami --run DIR --weights FILE --label NAME --out FILE.npz [--device cuda] [--max_eps N (tests)]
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
ROOT = Path(os.environ.get("DINO_WORK", "<ROOT>"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "results" / "lehami_phyworld"))
import lc_common as L  # noqa: E402
import lh_common as C  # noqa: E402  (setup_paths: le-wm-phyworld, its phyworld/, the LeHami package)
import torch  # noqa: E402

import eval_phyworld as EP  # noqa: E402
from lehami.derivative import p_causal_last  # noqa: E402

EVAL_H5 = ROOT / "data_ssd/lehami_cloth/eval_sets.h5"
TRAIN_H5 = ROOT / "data_ssd/lehami_cloth/all9_train.h5"
COUNTS = ROOT / "runs/lehami_cloth/prep/counts.npz"
CTX = {"lewm": 3, "lehami": 4}     # real frames a prediction starts from


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def action_stats(train_h5):
    import h5py
    with h5py.File(train_h5, "r") as f:
        a = torch.from_numpy(f["action"][:])
    a = a[~torch.isnan(a).any(dim=1)]
    return a.mean(0), a.std(0)


def load(kind, run, weights, dev):
    run = Path(run)
    cfg = json.loads((run / "config.json").read_text())
    if kind == "lewm":
        model = EP.load_model(run, weights, dev)
    else:
        model = C.build_model(cfg["arm"], seed=cfg.get("seed"), action_dim=cfg["action"]["dim"])
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
        model = model.to(dev).eval()
    return model, cfg


@torch.no_grad()
def forward(kind, model, Zctx, A, s, n):
    """Zctx (B, CTX, D) real latents of raw s-CTX+1..s on the device, A (B, 65, E) action embeddings; n self-fed raw steps -> (B, n, D) of raw s+1..s+n"""
    out = []
    if kind == "lewm":
        ctx = Zctx
        for j in range(n):
            t = s + j                                        # the newest frame of the window
            nxt = model.predict(ctx[:, -3:], A[:, t - 2: t + 1])[:, -1]
            out.append(nxt)
            ctx = torch.cat([ctx[:, 1:], nxt[:, None]], 1)
        return torch.stack(out, 1)
    d = Zctx.shape[-1]
    q, p = Zctx[:, -1].float(), p_causal_last(Zctx.float())
    for j in range(n):
        o = model.predictor(torch.cat([q, p], -1).unsqueeze(1), A[:, s + j: s + j + 1], None)[:, 0]
        q, p = o[:, :d], o[:, d:]
        out.append(q)
    return torch.stack(out, 1)


def run_set(kind, model, enc, frames, acts, mean, std, dev):
    """frames uint8 (n, 65, 224, 224, 3), raw actions (n, 65, 6) -> dict of (n, 13, D) latents"""
    n = frames.shape[0]
    Z = enc(frames.reshape(-1, *frames.shape[2:])).view(n, L.T_RAW, -1).to(dev)
    u = torch.nan_to_num((torch.from_numpy(acts).float() - mean) / std, 0.0).to(dev)
    A = model.action_encoder(u)                                                     # (n, 65, E)
    c = CTX[kind]
    D = Z.shape[-1]
    roll = forward(kind, model, Z[:, :c], A, c - 1, 60 - (c - 1))                   # raw c .. 60
    z_roll = torch.full((n, 13, D), float("nan"), device=dev)
    z_roll[:, 0] = Z[:, 0]
    for k in range(1, 13):
        z_roll[:, k] = roll[:, 5 * k - c]
    z_one = torch.full_like(z_roll, float("nan"))
    z_one[:, 1] = z_roll[:, 1]
    for k in range(2, 13):
        s = 5 * (k - 1)
        z_one[:, k] = forward(kind, model, Z[:, s - c + 1: s + 1], A, s, 5)[:, -1]
    z_raw1 = torch.full_like(z_roll, float("nan"))
    for k in range(1, 13):
        s = 5 * k - 1
        z_raw1[:, k] = forward(kind, model, Z[:, s - c + 1: s + 1], A, s, 1)[:, -1]
    f = lambda x: x.float().cpu().numpy()
    return {"z_real": f(Z[:, L.RAW5]), "z_roll": f(z_roll), "z_one": f(z_one), "z_raw1": f(z_raw1)}


def encode_shifts(enc, f5, shifts):
    """f5 uint8 (n, 13, H, W, 3) -> (n, 13, len(shifts), D)"""
    n = f5.shape[0]
    zs = [enc(L.shift_u8(f5.reshape(-1, *f5.shape[2:]), dx, dy)).view(n, 13, -1) for dx, dy in shifts]
    return torch.stack(zs, 2).float().numpy()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", required=True, choices=("lewm", "lehami"))
    ap.add_argument("--run", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--eval_h5", default=str(EVAL_H5))
    ap.add_argument("--train_h5", default=str(TRAIN_H5))
    ap.add_argument("--counts", default=str(COUNTS))
    ap.add_argument("--max_eps", type=int, default=0)
    ap.add_argument("--bs", type=int, default=512)
    a = ap.parse_args(argv)
    import h5py
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists: the outputs are never overwritten")
    t0 = time.time()
    dev = torch.device(a.device)
    torch.set_grad_enabled(False)
    model, cfg = load(a.kind, a.run, a.weights, dev)
    enc = EP.Encoder(model, dev, bs=a.bs)
    if a.kind == "lehami":
        act_h5 = cfg["h5"]
    else:
        from omegaconf import OmegaConf
        act_h5 = OmegaConf.load(Path(a.run) / "config.yaml").data.dataset.name
    mean, std = action_stats(act_h5)
    act_check = None
    if a.kind == "lehami":
        rec = cfg["action"]["normalizer"]
        act_check = bool(np.allclose(rec["mean"], mean.numpy(), rtol=0, atol=1e-7) and np.allclose(rec["std"], std.numpy(), rtol=0, atol=1e-7))
        if not act_check:
            raise SystemExit("the action statistics of the training file differ from the run's config.json")
    counts = np.load(a.counts, allow_pickle=False)
    out = {}
    with h5py.File(a.eval_h5, "r") as f:
        for key in L.SETS:
            g = f[key]
            n = len(g["names"]) if not a.max_eps else min(a.max_eps, len(g["names"]))
            fr = g["pixels"][: n * L.T_RAW].reshape(n, L.T_RAW, 224, 224, 3)
            ac = g["action"][: n * L.T_RAW].reshape(n, L.T_RAW, -1)
            r = run_set(a.kind, model, enc, fr, ac, mean, std, dev)
            for q, v in r.items():
                out[f"{q}/{key}"] = v
            f5 = fr[:, L.RAW5]
            if key in L.OOR_FIT:
                out[f"zs/{key}"] = encode_shifts(enc, f5, L.SHIFTS4)
            if key == L.VPOS_SET:
                out[f"zv/{key}"] = encode_shifts(enc, f5, L.VPOS)
            print(f"{a.label} {key}: {n} episodes, {time.time() - t0:.0f}s", flush=True)
    fit_ep = counts["fit_episode"]
    if a.max_eps:
        fit_ep = fit_ep[:, : a.max_eps]
    zfit = []
    with h5py.File(a.train_h5, "r") as f:
        for row in fit_ep:
            f5 = np.stack([f["pixels"][int(e) * L.T_RAW: (int(e) + 1) * L.T_RAW][L.RAW5] for e in row])
            zfit.append(encode_shifts(enc, f5, ((0, 0),) + L.SHIFTS4))
    out["zfit"] = np.stack(zfit)
    meta = {"kind": a.kind, "label": a.label, "run": str(Path(a.run).resolve()), "weights": str(Path(a.weights).resolve()), "weights_sha256": sha256(a.weights),
            "config": cfg if a.kind == "lehami" else {"embed": "LeWM emb (192)"}, "arm": cfg.get("arm"), "seed": cfg.get("seed"),
            "action_h5": str(act_h5), "action_mean": mean.tolist(), "action_std": std.tolist(), "action_stats_equal_config": act_check, "max_eps": a.max_eps,
            "device": str(dev), "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu", "host": os.uname().nodename, "torch": torch.__version__,
            "inputs_sha256": {p: sha256(p) for p in (a.eval_h5, a.train_h5, a.counts)},
            "code_sha256": {"lc_eval.py": sha256(__file__), "lc_common.py": sha256(L.__file__), "lh_common.py": sha256(C.__file__), "eval_phyworld.py": sha256(EP.__file__)},
            "conventions": {"ctx_real_frames": CTX[a.kind], "rollout_to_raw": 60, "one_step": "5 raw steps from real up to raw 5(k-1), k = 2..12", "raw1": "1 raw step"},
            "seconds": round(time.time() - t0, 1)}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out + ".tmp.npz", meta=np.array(json.dumps(meta, default=str)), **out)
    os.replace(a.out + ".tmp.npz", a.out)
    print(f"wrote {a.out} ({time.time() - t0:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
