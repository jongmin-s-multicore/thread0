"""LeWM on PhyWorld parabola: ball velocity and radius of one-step and rollout predictions, read from the embedding by
probes fit on ID training videos. Counterpart of the DINO-WM evaluation (thread0 branch hanbin5/phyworld,
repro/phyworld/eval_parabola.py and results/phyworld/make_report.py), which reads decoded frames; LeWM has no decoder.

Per eval video (parabola_eval: 1056 videos, 32 frames), with the weights of one epoch:
  real      encoder embedding of every frame
  onestep   frame t predicted from the real embeddings t-3..t-1 (t = 3..31), zero actions
  rollout   frames 3..31 predicted autoregressively from the real embeddings 0-2
  lin_one, lin_roll
            the same with a linear predictor fit on ID training embeddings (ridge, [e(t-3), e(t-2), e(t-1)] -> e(t)).
            It shows whether the embedding lets a map fit on ID data extrapolate (on DINOv2 tokens an ID ridge
            predictor clamps the velocity like the trained predictor, results/predparam/transport_inertia).
Probes, fit on the real embeddings of --fit-videos ID training videos, frames with the ball fully inside the 256 px frame
(PhyWorld renderer: centre 25.5 x, 255 - 25.5 y, radius 25.32 r px): world x and y (ridge with alpha by video-grouped
CV, and a 2-layer MLP), radius (ridge). A tenth of the fit videos is held out to check the probes.

usage (cwd = le-wm-phyworld, le-wm/.venv python):
  python phyworld/eval_phyworld.py <run dir with config.json> <weights .pt> <out dir> [--tag NAME] [--fit-videos 3000]
                                   [--max-eval 0] [--train-h5 ...] [--eval-h5 ...]
Writes <out>/eval_<tag>.npz (embeddings fp16, readouts per kind and probe, params, positions) and eval_<tag>.json.
"""
import os  # public release: $DINO_WORK
import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = Path(os.environ["DINO_WORK"]) / "data_ssd/lewm_phyworld"
T, H = 32, 3
KINDS = ("real", "onestep", "rollout", "lin_one", "lin_roll")


def load_model(run, weights, dev):
    import hydra
    from omegaconf import OmegaConf
    model = hydra.utils.instantiate(OmegaConf.create(json.loads((Path(run) / "config.json").read_text())))
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    return model.to(dev).eval()


class Encoder:
    def __init__(self, model, dev, bs=512):
        from utils import get_img_preprocessor
        self.prep = get_img_preprocessor(source="pixels", target="pixels", img_size=224)
        self.model, self.dev, self.bs = model, dev, bs

    @torch.no_grad()
    def __call__(self, u8):
        """(n, 224, 224, 3) uint8 -> (n, D) float32 on the CPU"""
        out = []
        for s in range(0, len(u8), self.bs):
            pix = self.prep({"pixels": torch.from_numpy(u8[s : s + self.bs]).permute(0, 3, 1, 2)})["pixels"]
            out.append(self.model.encode({"pixels": pix.unsqueeze(0).to(self.dev)})["emb"][0].float().cpu())
        return torch.cat(out)


def encode_videos(h5_path, vids, enc, per=16):
    """real embeddings (len(vids), T, D) of the given videos of a converted file"""
    out = []
    with h5py.File(h5_path, "r") as f:
        pix = f["pixels"]
        for s in range(0, len(vids), per):
            u8 = np.concatenate([pix[v * T : (v + 1) * T] for v in vids[s : s + per]])
            z = enc(u8)
            out.append(z.view(-1, T, z.shape[-1]))
    return torch.cat(out)


def inside(params, positions):
    """(n, T) bool: the ball is fully inside the 256 px frame"""
    r = 25.32 * params[:, None, 0]
    cx, cy = 25.5 * positions[..., 0], 255 - 25.5 * positions[..., 1]
    return (cx - r >= 0) & (cx + r <= 255) & (cy - r >= 0) & (cy + r <= 255)


class Ridge:
    """multi-output ridge on standardized inputs, alpha by video-grouped K-fold CV"""

    def __init__(self, alphas=(1e-2, 1e-1, 1, 10, 100, 1000, 1e4)):
        self.alphas = alphas

    @staticmethod
    def _solve(Z, Y, alphas):
        zm, ym = Z.mean(0), Y.mean(0)
        Zc = Z - zm
        G, C = Zc.T @ Zc, Zc.T @ (Y - ym)
        out = []
        for a in alphas:
            A = G.copy()
            A[np.diag_indices_from(A)] += a
            out.append((zm, ym, np.linalg.solve(A, C)))
        return out

    def fit(self, X, Y, groups, k=5):
        X, Y = np.asarray(X, np.float64), np.asarray(Y, np.float64).reshape(len(X), -1)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-8
        Z = (X - self.mu) / self.sd
        ug = np.unique(groups)
        fold = dict(zip(np.random.RandomState(0).permutation(ug), np.arange(len(ug)) % k))
        f = np.array([fold[g] for g in groups])
        err = np.zeros(len(self.alphas))
        for i in range(k):
            for j, (zm, ym, W) in enumerate(self._solve(Z[f != i], Y[f != i], self.alphas)):
                err[j] += (((Z[f == i] - zm) @ W + ym - Y[f == i]) ** 2).sum()
        self.alpha = self.alphas[int(np.argmin(err))]
        self.zm, self.ym, self.W = self._solve(Z, Y, [self.alpha])[0]
        self.cv_err = (err / len(Y)).tolist()
        return self

    def predict(self, X):
        Z = (np.asarray(X, np.float64) - self.mu) / self.sd
        return ((Z - self.zm) @ self.W + self.ym).astype(np.float32)


class MLP:
    """2-layer MLP on standardized inputs and outputs (GPU), early stopping on 10 % of the groups"""

    def __init__(self, dev, hidden=512, epochs=60, bs=1024, lr=1e-3, wd=1e-4, seed=0):
        self.dev, self.h, self.epochs, self.bs, self.lr, self.wd, self.seed = dev, hidden, epochs, bs, lr, wd, seed

    def fit(self, X, Y, groups):
        torch.manual_seed(self.seed)
        Y = np.asarray(Y, np.float32).reshape(len(X), -1)
        ug = np.unique(groups)
        val_g = set(np.random.RandomState(self.seed).permutation(ug)[: max(1, len(ug) // 10)])
        v = np.array([g in val_g for g in groups])
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-8
        self.ym, self.ys = Y.mean(0), Y.std(0) + 1e-8
        Xt = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32, device=self.dev)
        Yt = torch.tensor((Y - self.ym) / self.ys, dtype=torch.float32, device=self.dev)
        net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], self.h), torch.nn.ReLU(), torch.nn.Linear(self.h, self.h),
                                  torch.nn.ReLU(), torch.nn.Linear(self.h, Y.shape[1])).to(self.dev)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.wd)
        tr, va = torch.nonzero(torch.tensor(~v))[:, 0].to(self.dev), torch.nonzero(torch.tensor(v))[:, 0].to(self.dev)
        best, best_sd = 1e18, None
        with torch.enable_grad():
            for ep in range(self.epochs):
                perm = tr[torch.randperm(len(tr), device=self.dev)]
                for i in range(0, len(perm), self.bs):
                    j = perm[i : i + self.bs]
                    loss = ((net(Xt[j]) - Yt[j]) ** 2).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                with torch.no_grad():
                    vl = float(((net(Xt[va]) - Yt[va]) ** 2).mean())
                if vl < best:
                    best, best_sd, self.best_epoch = vl, {k: t.clone() for k, t in net.state_dict().items()}, ep
        net.load_state_dict(best_sd)
        self.net, self.val_loss = net.eval(), best
        return self

    @torch.no_grad()
    def predict(self, X):
        Xt = torch.tensor((np.asarray(X) - self.mu) / self.sd, dtype=torch.float32, device=self.dev)
        out = torch.cat([self.net(Xt[i : i + 65536]) for i in range(0, len(Xt), 65536)]).cpu().numpy()
        return out * self.ys + self.ym


def r2(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean(0)) ** 2).sum())


@torch.no_grad()
def onestep(model, E, dev, bs=4096):
    """E (N, T, D) real -> (N, T, D) with frame t predicted from frames t-3..t-1 (NaN for t < 3)"""
    N, _, D = E.shape
    win = torch.arange(H)[None] + torch.arange(T - H)[:, None]
    W = E[:, win].flatten(0, 1)  # (N * 29, 3, D)
    out = []
    for s in range(0, len(W), bs):
        w = W[s : s + bs].to(dev)
        act = model.action_encoder(torch.zeros(len(w), H, 1, device=dev))
        out.append(model.predict(w, act)[:, -1].float().cpu())
    P = torch.full((N, T, D), float("nan"))
    P[:, H:] = torch.cat(out).view(N, T - H, D)
    return P


@torch.no_grad()
def rollout(model, E, dev, bs=1024):
    """frames 3..31 predicted from the real frames 0-2 (frames 0-2 are the real ones)"""
    out = []
    for s in range(0, len(E), bs):
        ctx = E[s : s + bs, :H].to(dev)
        act = model.action_encoder(torch.zeros(len(ctx), H, 1, device=dev))
        for _ in range(T - H):
            ctx = torch.cat([ctx, model.predict(ctx[:, -H:], act)[:, -1:]], 1)
        out.append(ctx.float().cpu())
    return torch.cat(out)


def lin_windows(E):
    """[e(t-3), e(t-2), e(t-1)] -> e(t) pairs, t = 3..31: X (N * 29, 3 D), Y (N * 29, D)"""
    win = torch.arange(H)[None] + torch.arange(T - H)[:, None]
    return E[:, win].flatten(2).flatten(0, 1).numpy(), E[:, H:].flatten(0, 1).numpy()


def lin_onestep(lin, E):
    N, _, D = E.shape
    X, _ = lin_windows(E)
    P = np.full((N, T, D), np.nan, np.float32)
    P[:, H:] = lin.predict(X).reshape(N, T - H, D)
    return torch.from_numpy(P)


def lin_rollout(lin, E):
    Z = E[:, :H].numpy().astype(np.float32)
    for _ in range(T - H):
        Z = np.concatenate([Z, lin.predict(Z[:, -H:].reshape(len(Z), -1))[:, None]], 1)
    return torch.from_numpy(Z)


def run_eval(model, embed, dev, log, fit_videos=3000, max_eval=0, train_h5=DATA / "parabola_train.h5",
             eval_h5=DATA / "parabola_eval.h5", keep_fit=False):
    """Probes and the linear predictor on ID training videos, predictions and readouts on the eval videos.
    embed(h5 path, video indices) -> real embeddings (n, T, D), float32 CPU tensor. Returns (npz dict, check dict);
    keep_fit adds the real embeddings of the fit videos (emb_fit, float32) for readout_cf.py."""
    # ---- probes and linear predictor on ID training videos
    trz = np.load(Path(train_h5).with_suffix(".npz"))
    n_train = len(trz["params"])
    fit = np.sort(np.random.RandomState(0).choice(n_train, min(fit_videos, n_train), replace=False))
    Ef = embed(train_h5, fit)  # (F, T, D)
    log(f"encoded {len(fit)} fit videos")
    P_fit, X_fit = trz["params"][fit], trz["positions"][fit]
    ins = inside(P_fit, X_fit)
    vid = np.repeat(np.arange(len(fit)), T).reshape(len(fit), T)
    hold = np.isin(np.arange(len(fit)), np.random.RandomState(1).permutation(len(fit))[: max(1, len(fit) // 10)])
    m_fit = ins & ~hold[:, None]
    m_hold = ins & hold[:, None]
    Xe = Ef.numpy()
    xy = X_fit.astype(np.float32)
    rad = np.broadcast_to(P_fit[:, None, :1], (len(fit), T, 1)).astype(np.float32)
    probes = {"xy_ridge": Ridge().fit(Xe[m_fit], xy[m_fit], vid[m_fit]),
              "xy_mlp": MLP(dev).fit(Xe[m_fit], xy[m_fit], vid[m_fit]),
              "r_ridge": Ridge().fit(Xe[m_fit], rad[m_fit], vid[m_fit])}
    check = {}
    for name, pr in probes.items():
        tgt = xy if name.startswith("xy") else rad
        p = pr.predict(Xe[m_hold])
        check[name] = {"held_out_r2": [r2(tgt[m_hold][:, i], p[:, i]) for i in range(tgt.shape[-1])],
                       "held_out_rmse": [float(np.sqrt(((tgt[m_hold][:, i] - p[:, i]) ** 2).mean())) for i in range(tgt.shape[-1])],
                       "alpha": getattr(pr, "alpha", None), "best_epoch": getattr(pr, "best_epoch", None)}
    log(f"probes {json.dumps(check)}")
    Xl, Yl = lin_windows(Ef[~hold])
    lin = Ridge(alphas=(1e-1, 1, 10, 100, 1000, 1e4)).fit(Xl, Yl, np.repeat(np.arange(int((~hold).sum())), T - H))
    Xh, Yh = lin_windows(Ef[hold])
    check["lin_predictor"] = {"alpha": lin.alpha, "held_out_r2": r2(Yh, lin.predict(Xh)),
                              "held_out_mse": float(((lin.predict(Xh) - Yh) ** 2).mean()),
                              "copy_mse": float(((Xh[:, -Yh.shape[1]:] - Yh) ** 2).mean())}
    log(f"linear predictor {json.dumps(check['lin_predictor'])}")

    # ---- eval videos
    evz = np.load(Path(eval_h5).with_suffix(".npz"))
    n_eval = max_eval or len(evz["params"])
    ev = np.arange(n_eval)
    E = {"real": embed(eval_h5, ev)}
    log(f"encoded {n_eval} eval videos")
    E["onestep"] = onestep(model, E["real"], dev)
    E["rollout"] = rollout(model, E["real"], dev)
    E["lin_one"] = lin_onestep(lin, E["real"])
    E["lin_roll"] = lin_rollout(lin, E["real"])
    log("predictions done")
    res = {"params": evz["params"][:n_eval], "positions": evz["positions"][:n_eval], "fit_videos": fit}
    for k in KINDS:
        z = E[k].numpy()
        res[f"emb_{k}"] = z.astype(np.float16)
        flat = np.nan_to_num(z.reshape(-1, z.shape[-1]))
        bad = np.isnan(z).any(-1)
        for name, pr in probes.items():
            p = pr.predict(flat).reshape(n_eval, T, -1)
            p[bad] = np.nan
            res[f"{name}_{k}"] = p.astype(np.float32)
    ins_e = inside(res["params"], res["positions"])
    check["eval_real"] = {name: {"r2_x": r2(res["positions"][ins_e][:, 0], res[f"{name}_real"][ins_e][:, 0]),
                                 "r2_y": r2(res["positions"][ins_e][:, 1], res[f"{name}_real"][ins_e][:, 1])}
                          for name in ("xy_ridge", "xy_mlp")}
    check["eval_real"]["r_ridge"] = {"r2": r2(np.broadcast_to(res["params"][:, None, 0], ins_e.shape)[ins_e], res["r_ridge_real"][ins_e][:, 0])}
    if keep_fit:
        res["emb_fit"] = Xe.astype(np.float32)
    return res, check


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("weights")
    ap.add_argument("out")
    ap.add_argument("--tag", default="")
    ap.add_argument("--fit-videos", type=int, default=3000)
    ap.add_argument("--max-eval", type=int, default=0)
    ap.add_argument("--train-h5", default=str(DATA / "parabola_train.h5"))
    ap.add_argument("--eval-h5", default=str(DATA / "parabola_eval.h5"))
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    torch.set_num_threads(8)
    dev = torch.device(a.device)
    tag = a.tag or Path(a.weights).stem
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:6.0f} s] {m}", flush=True)
    model = load_model(a.run, a.weights, dev)
    enc = Encoder(model, dev)
    res, check = run_eval(model, lambda h5, vids: encode_videos(h5, vids, enc), dev, log, a.fit_videos, a.max_eval,
                          a.train_h5, a.eval_h5)
    np.savez_compressed(out / f"eval_{tag}.npz", **res)
    meta = {"run": str(Path(a.run).resolve()), "weights": str(Path(a.weights).resolve()), "fit_videos": int(len(res["fit_videos"])),
            "eval_videos": int(len(res["params"])), "check": check, "seconds": round(time.time() - t0), "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"}
    (out / f"eval_{tag}.json").write_text(json.dumps(meta, indent=1))
    log(f"done {json.dumps(check['eval_real'])}")


if __name__ == "__main__":
    main()
