"""Checks of the frame bookkeeping of eval_lehami.py with stand-in predictors whose answers are known by hand.

 one step: frame t (t = 4..31) from the REAL frames t-4..t-1 (anchor t-1, causal SG of t-4..t-1), NaN before frame 4
 rollout : frames 0..3 real, frame 3 + k after k steps, p of the anchor = causal SG of frames 0..3, NaN p before frame 3
 p of real frames: centred SG, NaN at frames 0, 1, 30, 31
Stand-ins: "shift" (q' = q + p, p' = p) and "acc" (p' = p + g, q' = q + p'). The expected values are computed here with numpy
from the SG weights, not with the code under test.
usage: le-wm/.venv/bin/python -I results/lehami_phyworld/test_lehami_eval.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import eval_lehami as E  # noqa: E402

N_OK = N_BAD = 0
WC = np.array([0.45, -0.85, -0.65, 1.05])  # causal SG, frames t-3..t
WZ = np.array([-0.2, -0.1, 0.0, 0.1, 0.2])  # centred SG, frames t-2..t+2


def ok(cond, msg):
    global N_OK, N_BAD
    N_OK += bool(cond)
    N_BAD += not cond
    print(("ok   " if cond else "FAIL ") + msg, flush=True)


class Pred(torch.nn.Module):
    def __init__(self, kind, g=None):
        super().__init__()
        self.kind, self.g = kind, g

    def forward(self, x, c, dt=None):
        d = x.shape[-1] // 2
        q, p = x[..., :d], x[..., d:]
        if self.kind == "shift":
            return torch.cat([q + p, p], -1)
        p2 = p + self.g
        return torch.cat([q + p2, p2], -1)


class Model:
    def __init__(self, kind, g=None, d=5):
        self.predictor = Pred(kind, g)
        self.d = d

    def action_encoder(self, a):
        return torch.zeros(a.shape[0], a.shape[1], 2 * self.d)


def main():
    rng = np.random.RandomState(0)
    N, T, d = 4, 32, 5
    Z = rng.randn(N, T, d).astype(np.float64) + np.cumsum(rng.randn(N, T, d) * 0.3, 1)  # arbitrary trajectories
    Zt = torch.from_numpy(Z.astype(np.float32))

    # shift stand-in
    m = Model("shift", d=d)
    Q, P = E.onestep_lh(m, Zt, torch.device("cpu"))
    Q, P = Q.numpy(), P.numpy()
    ok(np.isnan(Q[:, :4]).all() and np.isnan(P[:, :4]).all() and np.isfinite(Q[:, 4:]).all(), "one step: NaN for frames 0..3, values for frames 4..31")
    expQ = np.full_like(Z, np.nan)
    expP = np.full_like(Z, np.nan)
    for t in range(4, T):
        win = Z[:, t - 4 : t]  # real frames t-4..t-1
        p = np.einsum("nwd,w->nd", win, WC)
        expP[:, t] = p
        expQ[:, t] = win[:, -1] + p
    ok(np.allclose(Q[:, 4:], expQ[:, 4:], atol=2e-5) and np.allclose(P[:, 4:], expP[:, 4:], atol=2e-5),
       f"one step (shift): q_t = q_(t-1) + SG-causal(q_(t-4..t-1)), p_t = that SG; max |diff| {np.abs(Q[:, 4:] - expQ[:, 4:]).max():.1e}")
    # a line is predicted exactly
    b = rng.randn(N, 1, d)
    L = (rng.randn(N, 1, d) + b * np.arange(T)[None, :, None]).astype(np.float32)
    Q2, P2 = E.onestep_lh(m, torch.from_numpy(L), torch.device("cpu"))
    ok(np.allclose(Q2.numpy()[:, 4:], L[:, 4:], atol=1e-4) and np.allclose(P2.numpy()[:, 4:], np.broadcast_to(b, (N, T - 4, d)), atol=1e-4),
       "one step (shift): a straight line q_t = a + b t gives q_t and p_t = b")

    # rollout
    R, PR = E.rollout_lh(m, Zt, torch.device("cpu"))
    R, PR = R.numpy(), PR.numpy()
    pa = np.einsum("nwd,w->nd", Z[:, :4], WC)
    expR = np.concatenate([Z[:, :4], Z[:, 3:4] + pa[:, None] * np.arange(1, T - 3)[None, :, None]], 1)
    ok(np.allclose(R[:, :4], Z[:, :4], atol=1e-6), "rollout: frames 0..3 are the real q")
    ok(np.allclose(R, expR, atol=2e-4), f"rollout (shift): frame 3 + k = q_3 + k * p_anchor; max |diff| {np.abs(R - expR).max():.1e}")
    ok(np.isnan(PR[:, :3]).all() and np.allclose(PR[:, 3:], pa[:, None], atol=1e-5), "rollout (shift): p is NaN before frame 3, p_anchor at frame 3 and after")
    # the k = 10 frame
    ok(np.allclose(R[:, 13], Z[:, 3] + 10 * pa, atol=1e-4), "rollout: k = 10 is frame 13")

    # acceleration stand-in: p_k = p_anchor + k g, q_k = q_3 + sum_j (p_anchor + j g)
    g = 0.05
    m2 = Model("acc", g=g, d=d)
    R2, PR2 = E.rollout_lh(m2, Zt, torch.device("cpu"))
    ks = np.arange(1, T - 3)
    expq = Z[:, 3:4] + (pa[:, None] * ks[None, :, None] + g * (ks * (ks + 1) / 2)[None, :, None])
    expp = pa[:, None] + g * ks[None, :, None]
    ok(np.allclose(R2.numpy()[:, 4:], expq, atol=5e-4) and np.allclose(PR2.numpy()[:, 4:], expp, atol=1e-4), "rollout (acc): self-fed state, q and p follow the closed form")
    Q3, P3 = E.onestep_lh(m2, Zt, torch.device("cpu"))
    ok(np.allclose(P3.numpy()[:, 4:], expP[:, 4:] + g, atol=2e-5), "one step (acc): p_t = SG-causal + g (every one-step starts from the real anchor, not from the previous prediction)")

    # real momentum
    PRL = E.real_momentum(Zt)
    exp = np.full_like(Z, np.nan)
    for t in range(2, T - 2):
        exp[:, t] = np.einsum("nwd,w->nd", Z[:, t - 2 : t + 3], WZ)
    ok(np.isnan(PRL[:, [0, 1, 30, 31]]).all() and np.isfinite(PRL[:, 2:30]).all(), "real p: NaN at frames 0, 1, 30, 31")
    ok(np.allclose(PRL[:, 2:30], exp[:, 2:30], atol=2e-5), f"real p = centred SG of the real q, frames 2..29; max |diff| {np.abs(PRL[:, 2:30] - exp[:, 2:30]).max():.1e}")
    # test subset of eval videos
    import tempfile

    import h5py

    ids = [0, 160, 192, 384, 512]
    tmp = Path(tempfile.mkdtemp(prefix="lh_eval_test_"))
    sub = E.make_subset(ids, tmp, E.EP.DATA / "parabola_eval.h5")
    evz, sz = np.load(E.EP.DATA / "parabola_eval.npz"), np.load(sub.with_suffix(".npz"))
    with h5py.File(E.EP.DATA / "parabola_eval.h5", "r") as f, h5py.File(sub, "r") as g:
        same = all(np.array_equal(f["pixels"][v * 32 : (v + 1) * 32], g["pixels"][i * 32 : (i + 1) * 32]) for i, v in enumerate(ids))
        shape = g["pixels"].shape
    ok(same and shape == (5 * 32, 224, 224, 3) and np.array_equal(sz["params"], evz["params"][ids]) and np.array_equal(sz["positions"], evz["positions"][ids]),
       f"--eval-videos subset file: pixels {shape}, params and positions of the named videos")
    # a probe applied to an empty fold gives an empty answer (small test subsets)
    mlp = E.EP.MLP(torch.device("cpu"), epochs=2).fit(np.random.randn(200, 4).astype(np.float32), np.random.randn(200, 2).astype(np.float32), np.repeat(np.arange(20), 10))
    empty = mlp.predict(np.zeros((0, 4), np.float32))
    ok(empty.shape == (0, 2) and mlp.predict(np.random.randn(3, 4).astype(np.float32)).shape == (3, 2), "MLP probe: an empty input gives shape (0, 2), a normal input is unchanged")
    print(f"\n{N_OK} ok, {N_BAD} failed")
    sys.exit(1 if N_BAD else 0)


if __name__ == "__main__":
    main()
