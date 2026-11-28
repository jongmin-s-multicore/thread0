"""Checks on the LeWM PhyWorld eval that report_phyworld.py does not make (results/lewm_phyworld/checks.md).

  1. per group: position probe error on real frames, and the within-group slope of the real-frame velocity readout
     (PLAN.md first criterion) and of the one-step readout, for epochs 2, 5, 10
  2. probe-free one-step step fraction in the LeWM latent: (p_t - e_{t-1}) . (e_t - e_{t-1}) / |e_t - e_{t-1}|^2 summed
     over frames 3-12 of a video (1 = the predicted step covers the real step, 0 = no move), and the cosine of the two
     steps; for the LeWM predictor and the linear predictor
  3. is the position in the embedding of OOD frames: MLP probes fit on half of the eval videos (all groups, or the same
     group only) and tested on the other half, next to the probe fit on ID training videos
  4. (not in PLAN.md, added after seeing 1) velocity groups split by whether the real-frame readout of a video is within
     0.3 of the true velocity (0.15 for slow): one step of LeWM and DINO-WM on the videos LeWM reads correctly

usage (cwd = le-wm-phyworld, le-wm/.venv python, GPU for 3):
  python phyworld/extra_checks.py <results/lewm_phyworld> <results/phyworld/main/eval_step60000.npz>
"""
import os  # public release: $DINO_WORK
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, os.path.join(os.environ["DINO_WORK"], "results/phyworld"))
import make_report as MR  # noqa: E402
import report_phyworld as RP  # noqa: E402
from eval_phyworld import MLP  # noqa: E402

GROUPS = (("ID", "id", "id"), ("slow", "id", "slow"), ("fast", "id", "fast"), ("small r", "small", "id"), ("large r", "large", "id"))


def main():
    res_dir, dino = Path(sys.argv[1]), sys.argv[2]
    D = MR.analyse(dino)
    ins = D["ok"]["real"]
    rc, vc = D["rc"], D["vc"]
    both = ins.copy()
    both[:, 1:] &= ins[:, :-1]
    both[:, 0] = False
    out = ["# LeWM PhyWorld: extra checks", "", "From `le-wm-phyworld/phyworld/extra_checks.py`. Positions in world units (the frame is 10 wide).", ""]

    out += ["## 1. Probe error and velocity slopes per group", "",
            "slope: OLS of the per-video value (frames 3-12 mean) on the true velocity inside the group.", "",
            "| epoch | group | videos | ID-fit MLP position RMSE | real v | real v slope | onestep v | onestep v slope |",
            "|---|---|---:|---:|---:|---:|---:|---:|"]
    for ep in (2, 5, 10):
        L = dict(np.load(res_dir / "eval" / f"eval_weights_epoch_{ep}.npz"))
        A = RP.lewm_arrays(L, ins, "xy_mlp")
        pos = L["positions"]
        for name, a, b in GROUPS:
            g = (rc == a) & (vc == b)
            m = ins & g[:, None]
            rmse = np.sqrt(((L["xy_mlp_real"][m] - pos[m]) ** 2).sum(-1).mean())
            tv = L["params"][g, 1]
            real = MR.per_video(A["vx"]["recon"], RP.ONE)[g]
            one = MR.per_video(A["vx"]["onestep"], RP.ONE)[g]
            out.append(f"| {ep} | {name} | {g.sum()} | {rmse:.3f} | {np.nanmean(real):.2f} | {MR.slope(tv, real):.2f} | "
                       f"{np.nanmean(one):.2f} | {MR.slope(tv, one):.2f} |")

    out += ["", "## 2. One-step step fraction in the LeWM latent (no probe)", "",
            "| epoch | group | videos | LeWM fraction (p10-p90) | linear predictor fraction | cos(predicted step, real step) |",
            "|---|---|---:|---|---:|---:|"]
    for ep in (5, 10):
        L = np.load(res_dir / "eval" / f"eval_weights_epoch_{ep}.npz")
        E, Pm, Lo = (L[k].astype(np.float64) for k in ("emb_real", "emb_onestep", "emb_lin_one"))
        for name, a, b in GROUPS[:3]:
            frac, lin, cos = [], [], []
            for n in np.where((rc == a) & (vc == b))[0]:
                ts = [t for t in range(3, 13) if both[n, t]]
                if not ts:
                    continue
                prev = [t - 1 for t in ts]
                d = E[n, ts] - E[n, prev]
                p, q = Pm[n, ts] - E[n, prev], Lo[n, ts] - E[n, prev]
                frac.append((p * d).sum() / (d * d).sum())
                lin.append((q * d).sum() / (d * d).sum())
                cos.append(np.mean((p * d).sum(1) / (np.linalg.norm(p, axis=1) * np.linalg.norm(d, axis=1) + 1e-9)))
            out.append(f"| {ep} | {name} | {len(frac)} | {np.mean(frac):.2f} ({np.percentile(frac, 10):.2f}-{np.percentile(frac, 90):.2f}) | "
                       f"{np.mean(lin):.2f} | {np.mean(cos):.2f} |")

    out += ["", "## 3. Position in the embedding of real eval frames (epoch 10)", "",
            "Held-out position RMSE. ID-fit: the MLP probe of eval_phyworld.py (3,000 ID training videos). Eval-fit: an MLP fit on half of the eval videos and tested on the other half (2 folds by video).", "",
            "| group | videos | ID-fit MLP | eval-fit MLP, all groups | eval-fit MLP, same group only |", "|---|---:|---:|---:|---:|"]
    L = np.load(res_dir / "eval" / "eval_weights_epoch_10.npz")
    E, pos = L["emb_real"].astype(np.float32), L["positions"].astype(np.float32)
    N, T, _ = E.shape
    dev = torch.device("cuda")
    vid = np.repeat(np.arange(N), T).reshape(N, T)
    fold = np.random.RandomState(0).permutation(N) % 2
    preds = {m: np.full((N, T, 2), np.nan, np.float32) for m in ("all", "same")}
    for name, a, b in GROUPS:
        g = (rc == a) & (vc == b)
        for mode in preds:
            pool = np.ones(N, bool) if mode == "all" else g
            for f in (0, 1):
                tr, te = ins & ((fold != f) & pool)[:, None], ins & ((fold == f) & g)[:, None]
                preds[mode][te] = MLP(dev, epochs=80).fit(E[tr], pos[tr], vid[tr]).predict(E[te])
    for name, a, b in GROUPS:
        g = (rc == a) & (vc == b)
        m = ins & g[:, None]
        rm = lambda q: np.sqrt(((q[m] - pos[m]) ** 2).sum(-1).mean())
        out.append(f"| {name} | {g.sum()} | {rm(L['xy_mlp_real']):.3f} | {rm(preds['all']):.3f} | {rm(preds['same']):.3f} |")

    out += ["", "## 4. Velocity groups split by the real-frame readout (epoch 10; added after section 1, not in PLAN.md)", "",
            "good: the per-video real-frame readout (frames 3-12) is within 0.3 of the true velocity (0.15 for slow).", "",
            "| group | part | videos | true | LeWM real | slope | LeWM onestep | slope | step fraction | DINO-WM onestep | slope |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    Ld = dict(L)
    A = RP.lewm_arrays(Ld, ins, "xy_mlp")
    Er, Pm = L["emb_real"].astype(np.float64), L["emb_onestep"].astype(np.float64)
    for name, a, b in GROUPS[:3]:
        g = np.where((rc == a) & (vc == b))[0]
        tv = L["params"][g, 1]
        real = MR.per_video(A["vx"]["recon"], RP.ONE)[g]
        one = MR.per_video(A["vx"]["onestep"], RP.ONE)[g]
        dino = MR.per_video(D["vx"]["onestep"], RP.ONE)[g]
        fr = []
        for n in g:
            ts = [t for t in range(3, 13) if both[n, t]]
            prev = [t - 1 for t in ts]
            d, p = Er[n, ts] - Er[n, prev], Pm[n, ts] - Er[n, prev]
            fr.append((p * d).sum() / (d * d).sum() if ts else np.nan)
        fr = np.array(fr)
        good = np.abs(real - tv) < (0.15 if b == "slow" else 0.3)
        for part, m in (("good", good), ("bad", ~good)):
            if m.sum() < 3:
                continue
            out.append(f"| {name} | {part} | {m.sum()} | {tv[m].mean():.2f} | {np.nanmean(real[m]):.2f} | {MR.slope(tv[m], real[m]):.2f} | "
                       f"{np.nanmean(one[m]):.2f} | {MR.slope(tv[m], one[m]):.2f} | {np.nanmean(fr[m]):.2f} | {np.nanmean(dino[m]):.2f} | "
                       f"{MR.slope(tv[m], dino[m]):.2f} |")
    (res_dir / "checks.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
