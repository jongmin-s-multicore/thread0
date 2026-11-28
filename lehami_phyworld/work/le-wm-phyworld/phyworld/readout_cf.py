"""Cross-fit probe readout of a LeWM PhyWorld eval (results/lewm_phyworld/PLAN2.md, section 1).

The probes of eval_phyworld.py are fit on ID training videos only and misread real OOD frames (checks.md). Here the eval
videos are split in two folds, half of every group (video level, seed 0). For each fold an MLP (eval_phyworld.MLP) is fit
on the real frames of the same ID training videos as eval_phyworld.py plus the real frames of the other fold (all groups),
ball fully inside, and applied to the embeddings of this fold: real, onestep, rollout, lin_one, lin_roll. Position (x, y)
and radius get separate MLPs; a radius ridge on the same frames is added for reference.

usage (cwd = le-wm-phyworld, le-wm/.venv python, GPU):
  python phyworld/readout_cf.py <run dir with config.json> <weights .pt> <eval npz of eval_phyworld.py>
  (an eval npz with emb_fit, e.g. from frozen_dinov2.py, needs no model: run and weights are only recorded)
Writes <eval npz>_cf.npz next to it (xy_cf_<kind>, r_cf_<kind>, r_cfridge_<kind>, fold) and _cf.json (real-frame check).
"""
import os  # public release: $DINO_WORK
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, os.path.join(os.environ["DINO_WORK"], "results/phyworld"))
import make_report as MR  # noqa: E402
from eval_phyworld import DATA, KINDS, MLP, T, Encoder, Ridge, encode_videos, inside, load_model  # noqa: E402

GROUPS = (("ID", "id", "id"), ("slow", "id", "slow"), ("fast", "id", "fast"), ("small r", "small", "id"), ("large r", "large", "id"))


def cross_fit(L, Ef, dev, log):
    """L: eval npz of eval_phyworld.py; Ef: (F, T, D) real embeddings of its fit videos -> (readouts, fold, check)"""
    params, pos, fit = L["params"], L["positions"].astype(np.float32), L["fit_videos"]
    N = len(params)
    E = {k: L[f"emb_{k}"].astype(np.float32) for k in KINDS}
    trz = np.load(DATA / "parabola_train.npz")
    P_fit = trz["params"][fit]
    ins_f, ins_e = inside(P_fit, trz["positions"][fit]), inside(params, pos)
    xy_f = trz["positions"][fit].astype(np.float32)
    r_f = np.broadcast_to(P_fit[:, None, :1], (len(fit), T, 1)).astype(np.float32)
    r_e = np.broadcast_to(params[:, None, :1], (N, T, 1)).astype(np.float32)
    vid_f = np.repeat(np.arange(len(fit)), T).reshape(len(fit), T)
    vid_e = np.repeat(np.arange(N) + len(fit), T).reshape(N, T)
    rc, vc = MR.groups(params)
    fold = np.zeros(N, int)
    rng = np.random.RandomState(0)
    for a, b in sorted(set(zip(rc, vc))):
        idx = rng.permutation(np.where((rc == a) & (vc == b))[0])
        fold[idx[: len(idx) // 2]] = 1
    names = (("xy_cf", 2), ("r_cf", 1), ("r_cfridge", 1))
    out = {f"{p}_{k}": np.full((N, T, d), np.nan, np.float32) for p, d in names for k in KINDS}
    for f in (0, 1):
        m = ins_e & (fold != f)[:, None]
        X = np.concatenate([Ef[ins_f], E["real"][m]])
        G = np.concatenate([vid_f[ins_f], vid_e[m]])
        Yxy, Yr = np.concatenate([xy_f[ins_f], pos[m]]), np.concatenate([r_f[ins_f], r_e[m]])
        probes = {"xy_cf": MLP(dev).fit(X, Yxy, G), "r_cf": MLP(dev).fit(X, Yr, G), "r_cfridge": Ridge().fit(X, Yr, G)}
        te = fold == f
        for k in KINDS:
            z = E[k][te]
            bad = np.isnan(z).any(-1)
            flat = np.nan_to_num(z.reshape(-1, z.shape[-1]))
            for name, pr in probes.items():
                p = pr.predict(flat).reshape(int(te.sum()), T, -1).astype(np.float32)
                p[bad] = np.nan
                out[f"{name}_{k}"][te] = p
        log(f"fold {f}: fit on {len(X)} frames ({int(ins_f.sum())} ID training, {int(m.sum())} eval), "
            f"best epochs xy {probes['xy_cf'].best_epoch}, r {probes['r_cf'].best_epoch}, ridge alpha {probes['r_cfridge'].alpha}")
    check = {}
    for gname, a, b in GROUPS:
        m = ins_e & ((rc == a) & (vc == b))[:, None]
        rm = lambda q: float(np.sqrt(((q[m] - pos[m]) ** 2).sum(-1).mean()))
        check[gname] = {"frames": int(m.sum()), "xy_rmse_id_fit": rm(L["xy_mlp_real"]), "xy_rmse_cf": rm(out["xy_cf_real"]),
                        "r_true": float(r_e[m].mean()), "r_id_fit": float(L["r_ridge_real"][m].mean()),
                        "r_cf": float(out["r_cf_real"][m].mean()), "r_cfridge": float(out["r_cfridge_real"][m].mean())}
    return out, fold, check


def main():
    run, weights, ev_path = sys.argv[1:4]
    ev_path = Path(ev_path)
    torch.set_grad_enabled(False)
    torch.set_num_threads(8)
    dev = torch.device("cuda")
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:6.0f} s] {m}", flush=True)
    L = np.load(ev_path)
    if "emb_fit" in L.files:  # stored by eval_phyworld.run_eval(keep_fit=True), e.g. frozen_dinov2.py
        Ef, diff = L["emb_fit"].astype(np.float32), 0.0
        log(f"fit video embeddings from the eval npz ({len(Ef)} videos)")
    else:
        model = load_model(run, weights, dev)
        enc = Encoder(model, dev)
        # the stored embeddings must come from these weights
        diff = float(np.abs(encode_videos(DATA / "parabola_eval.h5", np.arange(4), enc).numpy() - L["emb_real"][:4].astype(np.float32)).max())
        assert diff < 0.05, f"eval npz does not match the weights (max diff {diff})"
        Ef = encode_videos(DATA / "parabola_train.h5", L["fit_videos"], enc).numpy()
        log(f"encoded {len(Ef)} ID training videos (eval npz check: max diff {diff:.4f})")
    out, fold, check = cross_fit(L, Ef, dev, log)
    stem = ev_path.with_suffix("")
    np.savez_compressed(f"{stem}_cf.npz", fold=fold, **out)
    meta = {"run": str(Path(run).resolve()), "weights": str(Path(weights).resolve()), "eval": str(ev_path.resolve()),
            "eval_check_max_diff": diff, "check_real_frames": check, "seconds": round(time.time() - t0)}
    Path(f"{stem}_cf.json").write_text(json.dumps(meta, indent=1))
    log("done " + json.dumps({g: [round(c["xy_rmse_id_fit"], 3), round(c["xy_rmse_cf"], 3), round(c["r_cf"], 3)] for g, c in check.items()}))


if __name__ == "__main__":
    main()
