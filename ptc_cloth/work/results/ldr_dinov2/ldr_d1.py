"""LDR on frozen DINOv2, row D1 on PhyWorld: LDR's structured latent (keypoints read from the DINOv2 tokens) with LDR's integrator and a token decoder
(design results/lab/design/20261208_ldr_dinov2/design.md 3.2, 3.5, 15.4, 15.5; Lab and Designer 2026-12-08; Coder). dino_wm env, GPU (CPU for tests).

Written from the design's equations (12.3: no LDR code is copied here; the V-code comparison with LDR's own rollout (15.6) is the command vcode, which imports
the public code unchanged and is not run before the user's approval in the Coder session). PW-patch's trainer (results/pw_patch/pw_train.py, passed) runs with
its own commands, with views as in ldr_d2.py (passed, imported unchanged for view(), gate(), start_state()):
  pw_train.M -> pw_models with build() also making D1; pw_train.C -> lh_common with lehami_loss() replaced by d1_loss(); pw_train.P -> write_json() adding D1's
  fields to config.json. Data, split, batch order, standardization, optimizer, schedule, clip, fp32, steps and checkpoints are PT-C's tier 2 (3.5).
Model (torch.manual_seed(seed), then in this order):
  head    Linear(384, 16) on every standardized token -> 16 maps of 14 x 14 (token i = row i // 14 (y), column i % 14 (x)); per map the mean over columns of each
          row and the mean over rows of each column, softmax over the 14 (no temperature, 15.5), grid linspace(-1, 1, 14): mu_x, mu_y, var_x, var_y;
          sigma = sqrt(0.5 (var_x + var_y) + 1e-6). State s (48) = per keypoint [mu_x, mu_y, sigma].
  f       MLP [s, v] (96) -> 256 -> 256 -> 48 with SiLU; the last layer's weight and bias 0 (f = 0 at the start). The step: v <- v + a0 + 0.5 tanh(f(s, v)),
          s <- s + v; a0 = a0_raw^3 / (a0_raw^2 + kappa^2) of the conditioning frames' second difference of s, fixed over the rollout; kappa = softplus(log_kappa),
          a scalar, kappa_0 = 0.15 (15.2: D1 keeps the code's 0.5 and 0.15); f's input is the state before the update (15.5). No action input (3.2).
  decoder per keypoint a Gaussian exp(-((x - mu_x)^2 + (y - mu_y)^2) / (2 max(sigma, 0.04)^2)) on a 56 x 56 grid aligned with the patches (patch c's four
          sample points at (c + (u + 0.5) / 4 - 0.5) * 2 / 13 - 1, u = 0..3), averaged 4 x 4 to 14 x 14 (15.4); the target map minus the reference map (16
          channels) joined to the reference token q_ref (384 + 16 = 400, 15.4), Linear(400, 394), a ViT core of PT-C's kind with depth 2 and heads 8 (lc6p_models
          make_core with CORE_KW's depth and heads changed for the call; dim_head 64, mlp 2048, 196 positions), Linear(394, 384) with weight and bias 0 (Coder's
          choice: the decoder starts as the copy q_hat = q_ref), q_hat = q_ref + delta.
Loss (3.2, the code's weights): clips of 14 frames; s_t = head(q_t); reference = frame 3 (q_ref = q_3, s_ref = s_3); rollout of s from frames 1, 2, 3 for 8 steps
  (frames 4..11). L_roll = mean over the 8 of MSE(decoder(q_ref, s_ref, s_hat_k), q_{4+k}); L_ae = mean over frames 4..11 of MSE(decoder(q_ref, s_ref, s_t), q_t)
  (Coder's choice of frames: the same targets as L_roll); L_lat = mean over the 8 of MSE(s_hat_k, stop_gradient(s_{4+k})) (15.5: only the target is stopped).
  loss = L_roll + 1.0 L_ae + 0.5 L_lat. The returned dict has lh_common.LOG_KEYS (loss, pred_loss = L_roll, pos_loss = L_ae, mom_loss = L_lat, sigreg 0, std_q
  of the predicted tokens, std_p of v).
Commands: train, bench (pw_train's, --arm D1); vinit (V-init-D1: at the initial weights the D1 rollout of s equals s + v k + a0 k(k+1)/2 computed apart,
  relative 1e-6, and the decoder gives q_ref bit for bit); vgauss (the 56 -> 14 map against a direct sum, and the sigma floor); vsa (V-sa, 9: softmax sums,
  mu in [-1, 1], sigma > 0, peaks, a drawn ball within one patch); dbench (pw_train.bench with arm D1, --tokens stored | on-the-fly); vcode (15.6, LDR's _residual set to f's weights: not run before approval).
usage (cwd results/pw_patch's root env, PW_* set):
  python results/ldr_dinov2/ldr_d1.py train --kind PT --arm D1 --seed 2 --batch 4 --clip 14 --tokens stored --out <train_runs>/D1_s2 [--resume]
  CUDA_VISIBLE_DEVICES= python results/ldr_dinov2/ldr_d1.py vinit --out runs/ldr/d1_vinit.json
"""
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ldr_d2 as L2  # noqa: E402  (passed; view, gate, start_state, modules, fresh, write)

K_PTS, G14, G56 = 16, 14, 56
WIDTH, KAPPA0 = 0.5, 0.15                        # 15.2: D1 keeps the code's constants
SIGMA_MIN = 0.04
DEC_DEPTH, DEC_HEADS = 2, 8
W_AE, W_LAT = 1.0, 0.5
ROWS = ("D1",)
_S = {}


def modules():
    return L2.modules()


def grids(torch):
    lin = torch.linspace(-1.0, 1.0, G14)
    step = 2.0 / (G14 - 1)
    c = torch.arange(G14).float()
    u = (torch.arange(4).float() + 0.5) / 4 - 0.5
    g56 = ((c[:, None] + u[None, :]).reshape(-1)) * step - 1.0         # (56,) the patch-aligned sample points
    return lin, g56


def soft_argmax(maps, lin):
    """maps (B, 196, K) -> (B, K, 3) [mu_x, mu_y, sigma]"""
    torch = _S["torch"]
    B = maps.shape[0]
    h = maps.reshape(B, G14, G14, -1)                                     # (B, y, x, K)
    py = torch.softmax(h.mean(2), 1)                                       # (B, 14 rows, K): the mean over columns of each row
    px = torch.softmax(h.mean(1), 1)                                       # (B, 14 cols, K): the mean over rows of each column
    L = lin.to(maps)[None, :, None]
    mx, my = (px * L).sum(1), (py * L).sum(1)
    vx = (px * (L - mx[:, None]) ** 2).sum(1)
    vy = (py * (L - my[:, None]) ** 2).sum(1)
    return torch.stack([mx, my, torch.sqrt(0.5 * (vx + vy) + 1e-6)], -1)


def gauss14(s, g56):
    """s (B, K, 3) -> (B, 196, K): Gaussians on the 56 x 56 grid, averaged 4 x 4 to 14 x 14 (15.4)"""
    torch = _S["torch"]
    g = g56.to(s)
    mx, my = s[..., 0][..., None, None], s[..., 1][..., None, None]
    sg = torch.clamp(s[..., 2], min=SIGMA_MIN)[..., None, None]
    m = torch.exp(-((g[None, None, None, :] - mx) ** 2 + (g[None, None, :, None] - my) ** 2) / (2 * sg ** 2))   # (B, K, 56 y, 56 x)
    m = m.reshape(*m.shape[:2], G14, 4, G14, 4).mean((3, 5))                                                 # (B, K, 14, 14)
    return m.reshape(m.shape[0], m.shape[1], -1).transpose(1, 2)


def make_dec_core(M):
    """lc6p_models.make_core(196) with depth 2 and heads 8 for this call (dim_head, mlp, dropout as PT-C's)"""
    old = dict(M.M.CORE_KW)
    M.M.CORE_KW.update(depth=DEC_DEPTH, heads=DEC_HEADS)
    try:
        return M.M.make_core(196)
    finally:
        M.M.CORE_KW.clear()
        M.M.CORE_KW.update(old)


def model_class():
    torch, nn, PM, M = modules()
    _S["torch"] = torch
    if "D1M" in _S:
        return _S["D1M"]

    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(M.VIS + K_PTS, M.DIM)
            self.core = make_dec_core(PM)
            self.out = nn.Linear(M.DIM, M.VIS)
            with torch.no_grad():
                self.out.weight.zero_()
                self.out.bias.zero_()

        def forward(self, q_ref, s_ref, s, g56):
            dmap = gauss14(s, g56) - gauss14(s_ref, g56)
            return q_ref + self.out(self.core(self.inp(torch.cat([q_ref, dmap], -1))))

    class D1Model(nn.Module):
        def __init__(self, seed):
            super().__init__()
            if seed is not None:
                torch.manual_seed(seed)
            self.head = nn.Linear(M.VIS, K_PTS)
            self.f = nn.Sequential(nn.Linear(6 * K_PTS, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 3 * K_PTS))
            with torch.no_grad():
                self.f[-1].weight.zero_()
                self.f[-1].bias.zero_()
            self.decoder = Decoder()
            self.log_kappa = nn.Parameter(torch.tensor(math.log(math.expm1(KAPPA0))))
            lin, g56 = grids(torch)
            self.register_buffer("lin", lin, persistent=False)
            self.register_buffer("g56", g56, persistent=False)
            self.n, self.arm, self.row, self.mode, self.width = 196, "D1", "D1", "d1", WIDTH
            self.projector = nn.Identity()

        def kappa(self):
            return torch.nn.functional.softplus(self.log_kappa)

        def state(self, q):
            """q (..., 196, 384) -> (..., 48)"""
            sh = q.shape[:-2]
            s = soft_argmax(self.head(q.reshape(-1, 196, q.shape[-1])), self.lin)
            return s.reshape(*sh, 3 * K_PTS)

        def step(self, s, v, a0):
            v = v + a0 + self.width * torch.tanh(self.f(torch.cat([s, v], -1)))
            return s + v, v

        def decode(self, q_ref, s_ref, s):
            B = q_ref.shape[0]
            return self.decoder(q_ref, s_ref.reshape(B, K_PTS, 3), s.reshape(B, K_PTS, 3), self.g56)

        def shared_state(self):
            return {f"head.{k}": t for k, t in self.head.state_dict().items()}
    _S["D1M"] = D1Model
    return D1Model


def build(kind, arm, seed, M0=None):
    torch, nn, PM, M = modules()
    if arm not in ROWS:
        return (M0 or PM).build(kind, arm, seed)
    assert kind == "PT", "D1 is a PT row"
    return model_class()(seed)


def rollout_s(model, S, t0, n):
    """S (B, T, 48) head states; n steps from frames t0-3 .. t0-1 -> (B, n, 48), v"""
    torch = _S["torch"]
    s, v, a0r = L2.start_state(S, t0)
    a0 = L2.gate(a0r, model.kappa())
    out = []
    for _ in range(n):
        s, v = model.step(s, v, a0)
        out.append(s)
    return torch.stack(out, 1), v


def d1_loss(model, sigreg, x, action, encode=None, **kw):
    torch = _S["torch"]
    F = torch.nn.functional
    if getattr(model, "mode", None) != "d1":
        return _S["base_loss"](model, sigreg, x, action, encode=encode, **kw)
    B, T = x.shape[:2]
    q = x.reshape(B, T, model.n, -1).float()
    S = model.state(q)                                                     # (B, T, 48)
    shat, v = rollout_s(model, S, 4, 8)
    q_ref, s_ref = q[:, 3], S[:, 3]
    roll = [F.mse_loss(model.decode(q_ref, s_ref, shat[:, k]), q[:, 4 + k]) for k in range(8)]
    ae = [F.mse_loss(model.decode(q_ref, s_ref, S[:, t]), q[:, t]) for t in range(4, 12)]
    lat = [F.mse_loss(shat[:, k], S[:, 4 + k].detach()) for k in range(8)]
    L_roll, L_ae, L_lat = torch.stack(roll).mean(), torch.stack(ae).mean(), torch.stack(lat).mean()
    loss = L_roll + W_AE * L_ae + W_LAT * L_lat
    z = loss.new_zeros(())
    return {"loss": loss, "pred_loss": L_roll, "pos_loss": L_ae, "mom_loss": L_lat, "sigreg_loss": z, "std_p": v.detach().float().std(),
            "std_q": shat.detach().float().std(), "terms": roll}


def setup():
    if "setup" in _S:
        return _S["P"], _S["TR"]
    torch, nn, PM, M = modules()
    _S["torch"] = torch
    import pw_train as TR
    import pw_common as P
    _S["base_loss"] = TR.C.lehami_loss
    TR.C = L2.view(TR.C, lehami_loss=d1_loss)
    TR.M = L2.view(PM, build=lambda kind, arm, seed: build(kind, arm, seed, PM), ARMS=tuple(PM.ARMS) + ROWS, M=PM.M)
    base_write = TR.P.write_json

    def write_json(path, obj):
        if Path(path).name == "config.json" and isinstance(obj, dict) and "code_sha256" in obj and obj.get("arm") in ROWS:
            obj = dict(obj)
            obj["code_sha256"] = dict(obj["code_sha256"], **{"ldr_d1.py": L2.sha256(__file__), "ldr_d2.py": L2.sha256(L2.__file__)})
            obj["row"] = "D1: keypoints (16 x [mu_x, mu_y, sigma]) read from the tokens, LDR's integrator (0.5, 0.15), token decoder; L_roll + 1.0 L_ae + 0.5 L_lat"
            obj["ldr"] = {"width": WIDTH, "kappa_0": KAPPA0, "keypoints": K_PTS, "sigma_min": SIGMA_MIN, "grid": "56 x 56 patch-aligned, mean 4 x 4 -> 14 x 14",
                          "decoder": f"Linear(400, 394), ViT core depth {DEC_DEPTH} heads {DEC_HEADS}, Linear(394, 384) at 0; q_hat = q_ref + delta",
                          "loss": "L_roll + 1.0 L_ae (frames 4-11) + 0.5 L_lat (target stopped)", "reference": "frame 3"}
        return base_write(path, obj)
    TR.P = L2.view(TR.P, write_json=write_json)
    _S.update(P=P, TR=TR, setup=True)
    return P, TR


# ------------------------------------------------------------------------------------------------ checks
def cmd_vinit(a):
    torch, nn, PM, M = modules()
    _S["torch"] = torch
    torch.manual_seed(0)
    m = model_class()(2).double()
    B, T = 3, 14
    q = torch.randn(B, T, 196, 384, dtype=torch.float64)
    S = m.state(q)
    shat, _ = rollout_s(m, S, 4, 8)
    s, v, a0r = L2.start_state(S, 4)
    a0 = L2.gate(a0r, m.kappa())
    k = torch.arange(1, 9, dtype=torch.float64)[None, :, None]
    want = s[:, None] + v[:, None] * k + a0[:, None] * k * (k + 1) / 2
    rel = float(((shat - want).abs().max() / want.abs().max()).item())
    dec = m.decode(q[:, 3], S[:, 3], shat[:, 2])
    rec = {"check": "V-init-D1: f = 0 rollout = s + v k + a0 k (k + 1) / 2 (relative 1e-6); decoder at the start = q_ref bit for bit", "rel": rel,
           "decoder_is_copy": bool(torch.equal(dec, q[:, 3])), "passed": bool(rel < 1e-6 and torch.equal(dec, q[:, 3]))}
    return L2.write(a.out, rec)


def cmd_vgauss(a):
    torch, nn, PM, M = modules()
    _S["torch"] = torch
    _, g56 = grids(torch)
    rng = torch.Generator().manual_seed(0)
    s = torch.rand(2, K_PTS, 3, generator=rng, dtype=torch.float64) * 2 - 1
    s[..., 2] = torch.rand(2, K_PTS, generator=rng, dtype=torch.float64) * 0.3
    got = gauss14(s, g56.double())
    sg = s[..., 2].clamp(min=SIGMA_MIN)
    want = torch.zeros(2, K_PTS, G14, G14, dtype=torch.float64)
    for r in range(G14):
        for c in range(G14):
            ys, xs = g56.double()[4 * r: 4 * r + 4], g56.double()[4 * c: 4 * c + 4]
            e = torch.exp(-((xs[None, None, None, :] - s[..., 0, None, None]) ** 2 + (ys[None, None, :, None] - s[..., 1, None, None]) ** 2)
                          / (2 * sg[..., None, None] ** 2))
            want[:, :, r, c] = e.mean((-1, -2))
    rel = float(((got - want.reshape(2, K_PTS, -1).transpose(1, 2)).abs().max()).item())
    centers = g56.reshape(G14, 4).mean(1)
    rec = {"check": "V-gauss (15.4): the 56 -> 14 map equals a direct sum per patch (1e-12); patch centers of the 56 grid = linspace(-1, 1, 14)",
           "max_abs": rel, "centers_max_abs": float((centers - torch.linspace(-1, 1, G14)).abs().max()), "sigma_min": SIGMA_MIN}
    rec["passed"] = bool(rel < 1e-12 and rec["centers_max_abs"] < 1e-6)
    return L2.write(a.out, rec)


def cmd_vsa(a):
    """V-sa (9): softmax sums 1, mu in [-1, 1], sigma > 0 on random maps; a peaked map is read at its grid point (1e-6), two equal peaks at their mean; a ball
    (a disk of radius 1.5 patches drawn on the 14 x 14 map at a random centre) is read within one patch (2 / 13) of its centre"""
    torch, nn, PM, M = modules()
    _S["torch"] = torch
    lin, _ = grids(torch)
    lin = lin.double()
    g = torch.Generator().manual_seed(0)
    rnd = torch.randn(64, 196, K_PTS, generator=g, dtype=torch.float64) * 3
    h = rnd.reshape(64, G14, G14, K_PTS)
    sums = max(float((torch.softmax(h.mean(2), 1).sum(1) - 1).abs().max()), float((torch.softmax(h.mean(1), 1).sum(1) - 1).abs().max()))
    s = soft_argmax(rnd, lin)
    in_box = bool((s[..., :2].abs() <= 1).all())
    pos = bool((s[..., 2] > 0).all())
    maps = torch.full((1, 196, 2), -1e4, dtype=torch.float64)
    maps[0, 5 * 14 + 9, 0] = 1e6
    maps[0, 2 * 14 + 3, 1] = 1e6
    maps[0, 2 * 14 + 7, 1] = 1e6
    sp = soft_argmax(maps, lin)
    e1 = max(abs(float(sp[0, 0, 0]) - float(lin[9])), abs(float(sp[0, 0, 1]) - float(lin[5])))
    e2 = abs(float(sp[0, 1, 0]) - float((lin[3] + lin[7]) / 2))
    cy, cx = torch.rand(2, 16, generator=g, dtype=torch.float64) * 1.6 - 0.8
    yy, xx = lin[:, None].expand(G14, G14), lin[None, :].expand(G14, G14)
    ball = torch.stack([((xx - cx[k]) ** 2 + (yy - cy[k]) ** 2 <= (1.5 * 2 / 13) ** 2).double() * 40.0 for k in range(16)], -1).reshape(1, 196, 16)
    sb = soft_argmax(ball, lin)
    eb = float(torch.maximum((sb[0, :, 0] - cx).abs(), (sb[0, :, 1] - cy).abs()).max())
    rec = {"check": "V-sa (9): softmax sums 1 (1e-12), mu in [-1, 1], sigma > 0 (64 random maps x 16); a peak at its grid point and two peaks at their mean "
                    "(1e-6); 16 balls (disks of radius 1.5 patches, height 40) read within one patch (2 / 13) of their centres",
           "softmax_sum_err": sums, "mu_in_box": in_box, "sigma_positive": pos, "err_peak": e1, "err_two_peaks": e2, "ball_err_max": eb, "patch": 2 / 13}
    rec["passed"] = bool(sums < 1e-12 and in_box and pos and e1 < 1e-6 and e2 < 1e-6 and eb <= 2 / 13)
    return L2.write(a.out, rec)


def cmd_dbench(a):
    P, TR = setup()
    torch = _S["torch"]
    out = L2.fresh(a.out)
    res = TR.bench(a.batch, a.clip, a.steps, torch.device(a.device), a.workers, a.tokens, kind="PT", arm="D1", n_videos=a.max_videos or P.N_TRAIN)
    res.update(bench_of="ldr_d1.py dbench (pw_train.bench with arm D1: the trained arm)", code_sha256={"ldr_d1.py": L2.sha256(__file__), "pw_train.py": L2.sha256(TR.__file__)})
    P.write_json(out, res)
    print(json.dumps({k: res.get(k) for k in ("arm", "batch", "clip", "steps", "real_step_s", "peak_gib", "projected_hours", "finite")}), flush=True)
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    import argparse
    if argv[:1] in (["vinit"], ["vgauss"], ["vsa"]):
        ap = argparse.ArgumentParser(prog=f"ldr_d1.py {argv[0]}")
        ap.add_argument("--out", required=True)
        a = ap.parse_args(argv[1:])
        return {"vinit": cmd_vinit, "vgauss": cmd_vgauss, "vsa": cmd_vsa}[argv[0]](a)
    if argv[:1] == ["dbench"]:
        ap = argparse.ArgumentParser(prog="ldr_d1.py dbench")
        ap.add_argument("--batch", type=int, default=4)
        ap.add_argument("--clip", type=int, default=14)
        ap.add_argument("--steps", type=int, default=500)
        ap.add_argument("--tokens", default="on-the-fly", choices=("stored", "on-the-fly"))
        ap.add_argument("--out", required=True)
        ap.add_argument("--device", default="cuda")
        ap.add_argument("--workers", type=int, default=6)
        ap.add_argument("--max_videos", type=int, default=0)
        return cmd_dbench(ap.parse_args(argv[1:]))
    if argv[:1] == ["vcode"]:
        raise SystemExit("vcode imports the public LDR code; it is not run before the user's approval in the Coder session (design 15.6, 12.3)")
    if argv[:1] == ["bench"]:
        raise SystemExit("bench: use 'ldr_d1.py dbench' (pw_train's bench measures PT-A)")
    P, TR = setup()
    return TR.main(argv)


if __name__ == "__main__":
    sys.exit(main())
