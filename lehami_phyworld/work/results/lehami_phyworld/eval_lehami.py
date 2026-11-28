"""LH-P evaluation of one LeHami run (arm A, B or C) on the PhyWorld parabola eval videos (notes/lehami.md, "Evaluation").

  python -I results/lehami_phyworld/eval_lehami.py <run dir with config.json> <weights .pt> <out dir> [--tag NAME]
         [--fit-videos 3000] [--max-eval 0] [--device cuda]

Per eval video (parabola_eval: 1,056 videos x 32 frames), with the weights of one checkpoint:
  real      q of every frame (the encoder + projector), p = Savitzky-Golay centred derivative of the real q (frames 2..29)
  onestep   frame t (t = 4..31) from the REAL frames t-4..t-1: state (q_{t-1}, SG-causal of q_{t-4..t-1}), one predictor step.
            Arm C gets the same state.
  rollout   real frames 0..3 give the anchor (q_3, SG-causal of q_0..q_3); frames 4..31 are predicted by repeating the step
            (k-th step = frame 3 + k, k = 10 is frame 13). No SG after the anchor.
Readouts. The files have the keys of eval_phyworld.py / readout_cf.py (the LeWM PhyWorld runs): emb_<kind> (q, float16),
xy_ridge / xy_mlp / r_ridge fit on ID training videos (ID-fit probes), and in <name>_cf.npz the cross-fit MLP probes xy_cf, r_cf,
r_cfridge on q (PLAN2.md section 1: same folds, same 3,000 ID training videos plus the other fold's real frames). The kinds
lin_one / lin_roll are eval_phyworld's ridge predictor on q (history 3), kept so that the files have the same keys; the LH-P
report does not use them. New keys: p_real, p_onestep, p_rollout (p, float32) and, in _cf.npz, v_cf_<kind>: horizontal
velocity (x(t) - x(t-1)) * 10 read from p by a cross-fit MLP probe (diagnostic of the plan; trained on the centred SG p of real
frames, ball inside at t-1 and t, t = 2..29).
float32 copies of the q arrays are in the eval npz as q_real, q_onestep, q_rollout (the emb_<kind> arrays are float16 as in the LeWM files).
--eval-videos 0,192,193,... evaluates only these eval videos (a subset file is written to <out>/subset_<tag>/); --max-eval N takes the first N.
Writes <out>/eval_<tag>.npz, .json, eval_<tag>_cf.npz, _cf.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import lh_common as C  # noqa: E402
import eval_phyworld as EP  # noqa: E402  (le-wm-phyworld/phyworld)
import readout_cf as RC  # noqa: E402
from lehami.derivative import p_causal_last, p_interp_series  # noqa: E402

T = EP.T
FIRST = C.FIRST_PRED


_mlp_predict = EP.MLP.predict


def _predict_safe(self, X):
    """eval_phyworld.MLP.predict, but an empty input (a fold without videos in a small test subset) gives an empty output"""
    if len(X) == 0:
        return np.zeros((0, len(self.ym)), np.float32)
    return _mlp_predict(self, X)


EP.MLP.predict = _predict_safe


def make_subset(ids, out, eval_h5):
    """eval videos `ids` of the converted eval file as a small file of the same layout (pixels, and params / positions in the .npz)"""
    import h5py

    out.mkdir(parents=True, exist_ok=True)
    src = Path(eval_h5)
    evz = np.load(src.with_suffix(".npz"))
    with h5py.File(src, "r") as f, h5py.File(out / "parabola_eval_subset.h5", "w") as g:
        pix = f["pixels"]
        dst = g.create_dataset("pixels", shape=(len(ids) * T,) + pix.shape[1:], dtype=pix.dtype, chunks=(1,) + pix.shape[1:])
        for i, v in enumerate(ids):
            dst[i * T : (i + 1) * T] = pix[v * T : (v + 1) * T]
    np.savez(out / "parabola_eval_subset.npz", params=evz["params"][ids], positions=evz["positions"][ids])
    return out / "parabola_eval_subset.h5"


def load_run(run, weights, dev):
    cfg = json.loads((Path(run) / "config.json").read_text())
    model = C.build_model(cfg["arm"])
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    return model.to(dev).eval(), cfg


def _zero_act(model, n, dev):
    return model.action_encoder(torch.zeros(n, 1, 1, device=dev))


@torch.no_grad()
def onestep_lh(model, Z, dev, bs=4096):
    """Z (N, T, d) real q (CPU). Returns q_hat, p_hat (N, T, d), NaN for t < 4: frame t from the real frames t-4..t-1"""
    N, Tn, d = Z.shape
    r = Tn - FIRST
    win = torch.arange(FIRST)[None] + torch.arange(r)[:, None]  # (r, 4): frames t-4..t-1 for t = 4 + row
    W = Z[:, win].reshape(N * r, FIRST, d)
    oq, op = [], []
    for s in range(0, len(W), bs):
        w = W[s : s + bs].to(dev)
        state = torch.cat([w[:, FIRST - 1], p_causal_last(w)], -1).unsqueeze(1)
        o = model.predictor(state, _zero_act(model, len(w), dev), None)[:, 0].detach().float().cpu()
        oq.append(o[:, :d])
        op.append(o[:, d:])
    Q = torch.full((N, Tn, d), float("nan"))
    P = torch.full((N, Tn, d), float("nan"))
    Q[:, FIRST:] = torch.cat(oq).view(N, r, d)
    P[:, FIRST:] = torch.cat(op).view(N, r, d)
    return Q, P


@torch.no_grad()
def rollout_lh(model, Z, dev, bs=512):
    """frames 4..31 predicted from the anchor (real frames 0..3). Returns q (frames 0..3 real), p (anchor SG at frame 3, NaN before)"""
    N, Tn, d = Z.shape
    Qs, Ps = [], []
    for s in range(0, N, bs):
        ctx = Z[s : s + bs, :FIRST].to(dev)
        q, p = ctx[:, FIRST - 1], p_causal_last(ctx)
        qs, ps = [ctx], [torch.full_like(ctx[:, : FIRST - 1], float("nan")), p.unsqueeze(1)]
        act = _zero_act(model, len(ctx), dev)
        for _ in range(Tn - FIRST):
            o = model.predictor(torch.cat([q, p], -1).unsqueeze(1), act, None)[:, 0].detach()
            q, p = o[:, :d], o[:, d:]
            qs.append(q.unsqueeze(1))
            ps.append(p.unsqueeze(1))
        Qs.append(torch.cat(qs, 1).float().cpu())
        Ps.append(torch.cat(ps, 1).float().cpu())
    return torch.cat(Qs), torch.cat(Ps)


def real_momentum(Z):
    """centred SG momentum of the real q (N, T, d) -> numpy float32, NaN where the centred window does not fit (t < 2, t > T-3)"""
    P = p_interp_series(Z.float()).numpy().astype(np.float32)
    P[:, :2] = np.nan
    P[:, -2:] = np.nan
    return P


def cross_fit_p(L, Pf, fold, dev, log):
    """cross-fit MLP probe p -> horizontal velocity (x(t) - x(t-1)) * 10, same folds and fit videos as readout_cf.cross_fit.
    L: eval dict (params, positions, fit_videos, p_real, p_onestep, p_rollout); Pf (F, T, d): centred p of the real fit videos"""
    params, pos, fit = L["params"], L["positions"].astype(np.float32), L["fit_videos"]
    N = len(params)
    trz = np.load(EP.DATA / "parabola_train.npz")
    ins_f, ins_e = EP.inside(trz["params"][fit], trz["positions"][fit]), EP.inside(params, pos)

    def velocity(positions, ins):
        v = np.full(ins.shape, np.nan, np.float32)
        v[:, 1:] = (positions[:, 1:, 0] - positions[:, :-1, 0]) * 10
        ok = ins.copy()
        ok[:, 1:] &= ins[:, :-1]
        ok[:, 0] = False
        return v, ok

    v_f, ok_f = velocity(trz["positions"][fit].astype(np.float32), ins_f)
    v_e, ok_e = velocity(pos, ins_e)
    ok_f &= np.isfinite(Pf).all(-1)
    P = {k: L[f"p_{k}"] for k in ("real", "onestep", "rollout")}
    ok_e &= np.isfinite(P["real"]).all(-1)
    vid_f = np.repeat(np.arange(len(fit)), T).reshape(len(fit), T)
    vid_e = np.repeat(np.arange(N) + len(fit), T).reshape(N, T)
    out = {f"v_cf_{k}": np.full((N, T, 1), np.nan, np.float32) for k in P}
    for f in (0, 1):
        m = ok_e & (fold != f)[:, None]
        X = np.concatenate([Pf[ok_f], P["real"][m]])
        Y = np.concatenate([v_f[ok_f], v_e[m]]).reshape(-1, 1)
        G = np.concatenate([vid_f[ok_f], vid_e[m]])
        pr = EP.MLP(dev).fit(X, Y, G)
        te = fold == f
        for k, A in P.items():
            z = A[te]
            bad = np.isnan(z).any(-1)
            flat = np.nan_to_num(z.reshape(-1, z.shape[-1]))
            q = pr.predict(flat).reshape(int(te.sum()), T, 1).astype(np.float32)
            q[bad] = np.nan
            out[f"v_cf_{k}"][te] = q
        log(f"p probe fold {f}: fit on {len(X)} frames, best epoch {pr.best_epoch}")
    rc, vc = RC.MR.groups(params)
    check = {}
    for gname, a, b in RC.GROUPS:
        mm = ok_e & ((rc == a) & (vc == b))[:, None]
        if mm.any():
            check[gname] = {"frames": int(mm.sum()), "v_rmse_cf": float(np.sqrt(((out["v_cf_real"][..., 0][mm] - v_e[mm]) ** 2).mean())),
                            "v_true": float(v_e[mm].mean()), "v_cf": float(out["v_cf_real"][..., 0][mm].mean())}
    return out, check


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("weights")
    ap.add_argument("out")
    ap.add_argument("--tag", default="")
    ap.add_argument("--fit-videos", type=int, default=3000)
    ap.add_argument("--max-eval", type=int, default=0)
    ap.add_argument("--eval-videos", default="", help="comma-separated eval video indices (test subset)")
    ap.add_argument("--train-h5", default=str(EP.DATA / "parabola_train.h5"))
    ap.add_argument("--eval-h5", default=str(EP.DATA / "parabola_eval.h5"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    tag = a.tag or Path(a.weights).stem
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:6.0f} s] {m}", flush=True)  # noqa: E731

    model, cfg = load_run(a.run, a.weights, dev)
    enc = EP.Encoder(model, dev)
    stash = {}

    def onestep(model_, E, dev_, bs=4096):
        Q, P = onestep_lh(model_, E, dev_)
        stash["p_onestep"], stash["q_onestep"], stash["q_real"] = P, Q, E  # E: the real q (float32) run_eval passes in
        return Q

    def rollout(model_, E, dev_, bs=1024):
        Q, P = rollout_lh(model_, E, dev_)
        stash["p_rollout"], stash["q_rollout"] = P, Q
        return Q

    EP.onestep, EP.rollout = onestep, rollout  # run_eval looks both up by name
    ids = [int(x) for x in a.eval_videos.split(",")] if a.eval_videos else None
    if ids:
        a.eval_h5 = str(make_subset(ids, out / f"subset_{tag}", Path(a.eval_h5)))
    res, check = EP.run_eval(model, lambda h5, vids: EP.encode_videos(h5, vids, enc), dev, log, a.fit_videos, 0 if ids else a.max_eval, a.train_h5, a.eval_h5, keep_fit=True)
    if ids:
        res["eval_video_ids"] = np.array(ids)
    Ef = res["emb_fit"]
    res["p_real"] = real_momentum(stash["q_real"])  # from the float32 q, not from the float16 emb_real
    res["p_onestep"] = stash["p_onestep"].numpy().astype(np.float32)
    res["p_rollout"] = stash["p_rollout"].numpy().astype(np.float32)
    for k in ("real", "onestep", "rollout"):
        res[f"q_{k}"] = stash[f"q_{k}"].numpy().astype(np.float32)
    np.savez_compressed(out / f"eval_{tag}.npz", **res)
    meta = {"run": str(Path(a.run).resolve()), "weights": str(Path(a.weights).resolve()), "arm": cfg["arm"], "seed": cfg["seed"],
            "weights_sha256": C.sha256_of(a.weights, 16), "fit_videos": int(len(res["fit_videos"])), "eval_videos": int(len(res["params"])),
            "check": check, "seconds": round(time.time() - t0), "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
            "convention": {"first_predicted_frame": FIRST, "onestep": "frame t from real frames t-4..t-1", "rollout": "anchor frame 3 (real frames 0..3), step k = frame 3 + k"},
            "code_sha256": {"eval_lehami.py": C.sha256_of(Path(__file__), 16), "lh_common.py": C.sha256_of(C.HERE / "lh_common.py", 16),
                            "eval_phyworld.py": C.sha256_of(C.LEWM / "phyworld" / "eval_phyworld.py", 16), "readout_cf.py": C.sha256_of(C.LEWM / "phyworld" / "readout_cf.py", 16)}}
    (out / f"eval_{tag}.json").write_text(json.dumps(meta, indent=1, default=float))
    log(f"real-frame readout check {json.dumps(check['eval_real'], default=float)}")

    # cross-fit readouts (q) and the p probe
    cf, fold, check_cf = RC.cross_fit(res, Ef, dev, log)
    Pf = real_momentum(torch.from_numpy(Ef))
    vcf, check_p = cross_fit_p(res, Pf, fold, dev, log)
    np.savez_compressed(out / f"eval_{tag}_cf.npz", fold=fold, **cf, **vcf)
    meta_cf = {"run": meta["run"], "weights": meta["weights"], "eval": str((out / f"eval_{tag}.npz").resolve()), "check_real_frames": check_cf,
               "check_p_probe_real_frames": check_p, "seconds": round(time.time() - t0)}
    (out / f"eval_{tag}_cf.json").write_text(json.dumps(meta_cf, indent=1, default=float))
    log("done " + json.dumps({g: [round(c["xy_rmse_id_fit"], 3), round(c["xy_rmse_cf"], 3), round(c["r_cf"], 3)] for g, c in check_cf.items()}))


if __name__ == "__main__":
    main()
