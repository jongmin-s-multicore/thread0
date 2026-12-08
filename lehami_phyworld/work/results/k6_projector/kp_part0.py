"""K6 projector Part 0: linear readings of q and p of the stored K6 mean-A and mean-B (design results/lab/design/20261203_k6_projector/design.md 2, 11, 12.5;
Coder 2026-12-03). CPU, fp32 (no autocast), le-wm env: CUDA_VISIBLE_DEVICES= ... Values to files only; nothing but the paths is printed.

Checkpoints: train_runs/lehami_phyworld/k6_mean_arm<A|B>_s<0|1>/weights_step61170.pt, loaded by eval_k6.load_run (passed, unchanged); q of a video =
  k6_common.Features(...).q_embed (the projector on the standardized stored feature, the evaluation's path) on the CPU in float32.
p at frame t = lehami.derivative.p_causal_last(q[t-3 .. t]) (the p a one step receives), t = 4..12.
Truth: x, y = positions; v_x(t) = (x_t - x_(t-1)) * 10, v_y the same with y; a frame counts when the ball is inside at t and t-1 (eval_phyworld.inside;
  eval_lehami.cross_fit_p's rule). Groups: make_report.groups (ID = id/id, fast = id/fast) of the 1,056 eval videos.
Fit: the evaluation's 3,000 fit videos (np.random.RandomState(0).choice of the training videos, sorted; the hold-out is not removed), frames 4..12.
Ridge: eval_phyworld.Ridge(alphas=(1,)) (inputs standardized, alpha 1, video groups).
  R_q   ridge q -> (x, y, v_x, v_y); R2 per target (eval_phyworld.r2) on the ID and on the fast eval frames
  s_p   ridge p -> v_x; on the fast eval frames the OLS slope of predicted v_x on true v_x (np.polyfit degree 1); the ID slope is written too
  c_p   cosine of (mean p of the fast frames - mean p of the ID frames) and the ridge coefficient in the original p space (W / sd of the ridge)
  n_p   mean |p| of the fast frames / of the ID frames, next to the mean horizontal velocity (params[:, 1]) of the fast videos / of the ID videos
  A group without frames (only with --max-eval in tests) gives NaN, and H-lin of a seed with a NaN s_p is 가르지 못함.
H-lin (design 2 with 11.1): per seed 참 when s_p(B) >= 0.8 and s_p(A) <= 0.6; 거짓 when both >= 0.8 or both <= 0.6; else 가르지 못함.
  The mark: 참 when both seeds are 참, 거짓 when both are 거짓, else 가르지 못함.
Checks written (narrative): the fit list equals the stored evaluation's fit_videos; no eval video has the positions of a fit video (no overlap); the
  largest |q - stored q_real| over the eval videos (precision: bf16 autocast at evaluation on the GPU, fp32 here: design 11.4, limit 5).
Outputs (never overwritten): <out>/part0_values.json, part0_tables.md.
usage: CUDA_VISIBLE_DEVICES= le-wm/.venv/bin/python -I results/k6_projector/kp_part0.py [--out runs/k6_projector/part0] [--threads 8]
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kp_models as KM  # noqa: E402

K, C = KM.K, KM.C
import eval_k6 as EV  # noqa: E402

EP, EL = EV.EP, EV.EL
FRAMES = list(range(4, 13))
ARMS, SEEDS, STEP = ("A", "B"), (0, 1), 61170
TRUE, FALSE, UNDET = "참", "거짓", "가르지 못함"


def fit_list(n_train, n=3000):
    return np.sort(np.random.RandomState(0).choice(n_train, min(n, n_train), replace=False))


def truth(params, positions):
    """(N, 9) x, y, v_x, v_y and the ok mask at frames 4..12"""
    ins = EP.inside(params, positions)
    pos = positions.astype(np.float64)
    f = np.array(FRAMES)
    ok = ins[:, f] & ins[:, f - 1]
    v = (pos[:, f] - pos[:, f - 1]) * 10
    return {"x": pos[:, f, 0], "y": pos[:, f, 1], "vx": v[..., 0], "vy": v[..., 1]}, ok


def momentum(Q):
    """Q (N, 32, d) torch float32 -> p (N, 9, d) numpy float64 at frames 4..12"""
    import torch
    from lehami.derivative import p_causal_last
    with torch.no_grad():
        return np.stack([p_causal_last(Q[:, t - 3: t + 1].float()).numpy() for t in FRAMES], 1).astype(np.float64)


def slope(x, y):
    """OLS slope of y on x; NaN with fewer than 2 frames"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float(np.polyfit(x, y, 1)[0]) if len(x) >= 2 and np.ptp(x) > 0 else float("nan")


def r2(y, p):
    return EP.r2(y, p) if len(y) >= 2 else float("nan")


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def measures(qf, pf, tf, okf, qe, pe, te, oke, params_e):
    """f = fit videos, e = eval videos; q, p (N, 9, d); t dict of (N, 9); ok (N, 9)"""
    import make_report as MRp   # results/phyworld, on the path through lh_common
    rc, vc = MRp.groups(params_e)
    gid, gfast = (rc == "id") & (vc == "id"), (rc == "id") & (vc == "fast")
    vid_f = np.broadcast_to(np.arange(len(qf))[:, None], okf.shape)
    Y = np.stack([tf[k] for k in ("x", "y", "vx", "vy")], -1)
    rq = EP.Ridge(alphas=(1.0,)).fit(qf[okf], Y[okf], vid_f[okf])
    rp = EP.Ridge(alphas=(1.0,)).fit(pf[okf], tf["vx"][okf][:, None], vid_f[okf])
    Ye = np.stack([te[k] for k in ("x", "y", "vx", "vy")], -1)
    out = {"R_q": {}, "videos": {"ID": int(gid.sum()), "fast": int(gfast.sum())}, "frames": {}}
    sel = {}
    for g, m in (("ID", gid), ("fast", gfast)):
        mk = oke & m[:, None]
        sel[g] = mk
        out["frames"][g] = int(mk.sum())
        pr = rq.predict(qe[mk]) if mk.any() else np.zeros((0, 4))
        out["R_q"][g] = {k: r2(Ye[mk][:, i], pr[:, i]) for i, k in enumerate(("x", "y", "vx", "vy"))}
    pv = {g: rp.predict(pe[sel[g]])[:, 0] if sel[g].any() else np.zeros(0) for g in sel}
    out["s_p"] = slope(te["vx"][sel["fast"]], pv["fast"])
    out["s_p_ID"] = slope(te["vx"][sel["ID"]], pv["ID"])
    out["R2_p_vx"] = {g: r2(te["vx"][sel[g]], pv[g]) for g in sel}
    w = rp.W[:, 0] / rp.sd
    both = sel["fast"].any() and sel["ID"].any()
    d = pe[sel["fast"]].mean(0) - pe[sel["ID"]].mean(0) if both else None
    out["c_p"] = cosine(d, w) if both else float("nan")
    out["n_p"] = float(np.linalg.norm(pe[sel["fast"]], axis=-1).mean() / np.linalg.norm(pe[sel["ID"]], axis=-1).mean()) if both else float("nan")
    out["true_speed_ratio"] = float(params_e[gfast, 1].mean() / params_e[gid, 1].mean()) if gfast.any() and gid.any() else float("nan")
    out["ridge_alpha"] = {"q": rq.alpha, "p": rp.alpha}
    return out


def h_lin_seed(sa, sb):
    if not (np.isfinite(sa) and np.isfinite(sb)):
        return UNDET
    if sb >= 0.8 and sa <= 0.6:
        return TRUE
    if (sa >= 0.8 and sb >= 0.8) or (sa <= 0.6 and sb <= 0.6):
        return FALSE
    return UNDET


def h_lin(per_seed):
    """per_seed {seed: mark}; both seeds needed"""
    v = [per_seed.get(s) for s in SEEDS]
    if all(x == TRUE for x in v):
        return TRUE
    if all(x == FALSE for x in v):
        return FALSE
    return UNDET


def overlap(pos_f, pos_e):
    hf = {hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest() for x in pos_f}
    return int(sum(hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest() in hf for x in pos_e))


def one(run, weights, stored_eval, trz, evz, fit, feat_paths, max_eval, threads):
    import torch
    torch.set_num_threads(threads)
    dev = torch.device("cpu")
    model, cfg, mu, sd = EV.load_run(run, weights, dev)
    feats = K.Features(cfg["input"], mu, sd, feat_paths)
    emb = feats.q_embed(model, dev)
    n_e = max_eval or len(evz["params"])
    Qf = emb(str(K.H5["train"]), fit)
    Qe = emb(str(K.H5["eval"]), np.arange(n_e))
    pf, pe = momentum(Qf), momentum(Qe)
    f = np.array(FRAMES)
    qf, qe = Qf.numpy().astype(np.float64)[:, f], Qe.numpy().astype(np.float64)[:, f]
    tf, okf = truth(trz["params"][fit], trz["positions"][fit])
    te, oke = truth(evz["params"][:n_e], evz["positions"][:n_e])
    m = measures(qf, pf, tf, okf, qe, pe, te, oke, evz["params"][:n_e])
    chk = {"weights_sha256": C.sha256_of(weights), "precision": "CPU float32, no autocast", "torch": torch.__version__}
    if stored_eval and Path(stored_eval).exists():
        z = np.load(stored_eval)
        chk["fit_list_equals_stored"] = bool(np.array_equal(z["fit_videos"], fit))
        chk["max_abs_q_minus_stored_q_real"] = float(np.abs(z["q_real"][:n_e] - Qe.numpy()).max())
        chk["stored_eval"] = str(stored_eval)
    return m, chk


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(C.ROOT / "runs" / "k6_projector" / "part0"))
    ap.add_argument("--train-runs", default=str(C.TRAIN_RUNS))
    ap.add_argument("--eval-runs", default=str(C.RUNS))
    ap.add_argument("--feat-train", default=str(K.FEAT["train"]))
    ap.add_argument("--feat-eval", default=str(K.FEAT["eval"]))
    ap.add_argument("--pos-train", default=str(EP.DATA / "parabola_train.npz"))
    ap.add_argument("--pos-eval", default=str(EP.DATA / "parabola_eval.npz"))
    ap.add_argument("--fit-videos", type=int, default=3000)
    ap.add_argument("--max-eval", type=int, default=0)
    ap.add_argument("--step", type=int, default=STEP)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args(argv)
    out = Path(a.out)
    for f in ("part0_values.json", "part0_tables.md"):
        if (out / f).exists():
            raise SystemExit(f"{out / f} exists: never overwritten")
    trz, evz = dict(np.load(a.pos_train)), dict(np.load(a.pos_eval))
    fit = fit_list(len(trz["params"]), a.fit_videos)
    n_e = a.max_eval or len(evz["params"])
    res = {"design": "results/lab/design/20261203_k6_projector/design.md (4425a6af) 2, 11, 12.5", "step": a.step, "frames": FRAMES,
           "fit_videos": int(len(fit)), "fit_list_sha256": hashlib.sha256(fit.astype(np.int64).tobytes()).hexdigest(),
           "eval_videos_with_fit_positions": overlap(trz["positions"][fit], evz["positions"][:n_e]), "runs": {}, "inputs_sha256": {}}
    fp = {"train": a.feat_train, "eval": a.feat_eval}
    for f in (a.feat_train, a.feat_eval, a.pos_train, a.pos_eval):
        res["inputs_sha256"][f] = C.sha256_of(f, 16)
    for arm in ARMS:
        for s in SEEDS:
            name = f"k6_mean_arm{arm}_s{s}"
            run = Path(a.train_runs) / name
            st = Path(a.eval_runs) / name / f"eval_step{a.step}" / f"eval_step{a.step}.npz"
            m, chk = one(run, run / f"weights_step{a.step}.pt", st, trz, evz, fit, fp, a.max_eval, a.threads)
            res["runs"][f"mean-{arm}_s{s}"] = {**m, "checks": chk}
    per = {s: h_lin_seed(res["runs"][f"mean-A_s{s}"]["s_p"], res["runs"][f"mean-B_s{s}"]["s_p"]) for s in SEEDS}
    res["H-lin"] = {"per_seed": {str(s): v for s, v in per.items()}, "mark": h_lin(per)}
    res["code_sha256"] = {f: C.sha256_of(HERE / f, 16) for f in ("kp_part0.py", "kp_models.py")}
    out.mkdir(parents=True, exist_ok=True)
    fm = lambda x: f"{x:.3f}"  # noqa: E731
    L = ["# K6 projector Part 0: q 와 p 의 선형 읽기 (저장된 K6 mean-A, mean-B, step %d)" % a.step, "",
         f"fit video {len(fit)} 개 (frame 4–12), 평가 video {n_e} 개. CPU fp32.", "",
         "| run | R_q ID (x, y, v_x, v_y) | R_q fast (x, y, v_x, v_y) | s_p (fast) | s_p (ID) | c_p | n_p | 참 속도 비 | ID frame | fast frame |", "|---|---|---|---|---|---|---|---|---|---|"]
    for n_, r in res["runs"].items():
        L.append(f"| {n_} | {', '.join(fm(v) for v in r['R_q']['ID'].values())} | {', '.join(fm(v) for v in r['R_q']['fast'].values())} | {fm(r['s_p'])} | {fm(r['s_p_ID'])} | "
                 f"{fm(r['c_p'])} | {fm(r['n_p'])} | {fm(r['true_speed_ratio'])} | {r['frames']['ID']} | {r['frames']['fast']} |")
    L += ["", "## H-lin", "", "| seed | 판정 |", "|---|---|"] + [f"| {s} | {v} |" for s, v in res["H-lin"]["per_seed"].items()] + ["", f"H-lin: {res['H-lin']['mark']}"]
    for name, text in (("part0_values.json", json.dumps(res, indent=1, ensure_ascii=False, default=float)), ("part0_tables.md", "\n".join(L) + "\n")):
        tmp = out / (name + ".tmp")
        tmp.write_text(text)
        os.replace(tmp, out / name)
    print(f"wrote {out / 'part0_values.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
