"""Checks (a), (b), (c) of the LH-P code request and the loss copy, on random inputs, CPU only.

 (a) leapfrog Jacobian of the predictors of arm A and B in float64: |det J - 1| < 1e-6 (latent 96), and J^T Omega J = Omega
 (b) Savitzky-Golay weights: causal (0.45, -0.85, -0.65, 1.05), centred (-0.2, -0.1, 0, 0.1, 0.2)
 (c) arm B: grad_p T = L^T L p
 (d') the loss of lh_common.lehami_loss equals the repo's `_forward` (builders._build_lehami_sg_sep_sreg_joint_ms_conv) on the
     same model, batch and random seed, for the three predictor kinds; arms build, train one step with finite gradients

usage: le-wm/.venv/bin/python -I results/lehami_phyworld/test_lehami_structure.py
The repo's ham_flow.py runs the step in float32 (`.float()`), so (a) executes the repo file with ".float()" replaced by
".double()" (the replaced text is counted and printed) and compares that copy with the float32 original.
"""
import math
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import lh_common as C  # noqa: E402

N_OK = N_BAD = 0


def ok(cond, msg):
    global N_OK, N_BAD
    N_OK += bool(cond)
    N_BAD += not cond
    print(("ok   " if cond else "FAIL ") + msg, flush=True)


def ham_flow_double():
    """the repo's ham_flow.py with float32 -> float64 by replacing `.float()` with `.double()`"""
    import lehami.ham_flow as hf

    src = Path(hf.__file__).read_text()
    n = src.count(".float()")
    mod = types.ModuleType("ham_flow_double")
    exec(compile(src.replace(".float()", ".double()"), "ham_flow_double.py", "exec"), mod.__dict__)
    return hf, mod, n, src.count("float32")


def jacobian(pred, x, c):
    f = lambda v: pred(v.view(1, 1, -1), c).view(-1)  # noqa: E731
    return torch.autograd.functional.jacobian(f, x)


def test_sg():
    from lehami import derivative as D

    ok(np.allclose(D.CAUSAL_WEIGHTS, [0.45, -0.85, -0.65, 1.05], atol=1e-12), f"(b) causal SG weights {np.round(D.CAUSAL_WEIGHTS, 12).tolist()}")
    ok(np.allclose(D.CENTERED_WEIGHTS, [-0.2, -0.1, 0.0, 0.1, 0.2], atol=1e-12), f"(b) centred SG weights {np.round(D.CENTERED_WEIGHTS, 12).tolist()}")
    ok(D.CAUSAL_WINDOW == 4 and D.CENTERED_HALFWIDTH == 2 and D.ANCHOR_OFFSET == 3, "(b) windows: causal 4 frames, centred 5 frames, anchor frame 3")
    t = torch.arange(32, dtype=torch.float64)
    z = torch.stack([2.0 * t + 1.0, 0.5 * t**2 - 3 * t, torch.full_like(t, 7.0)], -1)  # (T, 3): linear, quadratic, constant
    p = D.p_interp_series(z)
    ok(torch.allclose(p[2:30, 0], torch.full((28,), 2.0, dtype=torch.float64)) and torch.allclose(p[2:30, 2], torch.zeros(28, dtype=torch.float64)),
       "(b) centred stencil gives the slope of a line and 0 for a constant")
    ok(torch.allclose(p[2:30, 1], t[2:30] - 3), "(b) centred stencil gives the derivative of a quadratic at t")
    pc = D.p_causal_last(z[10:14])
    ok(torch.allclose(pc, torch.tensor([2.0, 10.0, 0.0], dtype=torch.float64), atol=1e-12), "(b) causal stencil gives the derivative at its last frame (line 2, quadratic 0.5 t^2 - 3 t at t = 13: 10, constant 0)")
    # the SG of a window is the same linear map as the weights
    w = torch.tensor(D.CAUSAL_WEIGHTS, dtype=torch.float64)
    zz = torch.randn(5, 4, 6, dtype=torch.float64)
    ok(torch.allclose(D.p_causal_last(zz), torch.einsum("bwd,w->bd", zz, w)), "(b) p_causal_last is the weighted sum")


def test_jacobian():
    hf, hd, n_rep, n_f32 = ham_flow_double()
    print(f"     ham_flow.py: {n_rep} '.float()' replaced by '.double()'; 'float32' occurs {n_f32} time(s) (both in the per-sample dt branch, unused here)")
    ok(n_rep == 21 and n_f32 == 2, "(a) ham_flow.py has the expected float32 spots (21 `.float()` calls on 17 lines, 2 `float32` in the per-sample dt branch)")
    d = C.LATENT
    for arm in ("A", "B"):
        kw = dict(C.HAM_KW, even_kinetic="none" if arm == "A" else "quadratic")
        for scale in (1.0, 3.0):
            torch.manual_seed(7 + int(scale))
            P32 = hf.HamiltonianPredictor(embed_dim=2 * d, latent_dim=d, action_emb_dim=2 * d, **kw)
            P64 = hd.HamiltonianPredictor(embed_dim=2 * d, latent_dim=d, action_emb_dim=2 * d, **kw)
            with torch.no_grad():
                for p in P32.parameters():
                    p.mul_(scale) if p.dim() > 1 else p.add_(0.1 * torch.randn_like(p))
                if arm == "B":
                    P32.flow.H_net.L_kin.add_(0.3 * torch.randn(d, d))
                P32.flow.log_p_scale.add_(0.2 * torch.randn(d))
            P64.load_state_dict(P32.state_dict())
            P64 = P64.double()
            x = torch.randn(2 * d, dtype=torch.float64)
            c = torch.randn(1, 1, 2 * d, dtype=torch.float64)
            J = jacobian(P64, x, c)
            sign, logdet = torch.linalg.slogdet(J)
            det = float(sign * torch.exp(logdet))
            I = torch.eye(2 * d, dtype=torch.float64)
            Om = torch.zeros(2 * d, 2 * d, dtype=torch.float64)
            Om[:d, d:], Om[d:, :d] = torch.eye(d), -torch.eye(d)
            symp = float((J.T @ Om @ J - Om).abs().max())
            far = float((J - I).norm())
            ok(abs(det - 1) < 1e-6, f"(a) arm {arm}, weight scale {scale}: det J = {det:.12f}, |det - 1| = {abs(det - 1):.2e}, symplectic error {symp:.2e}, |J - I|_F = {far:.2f}")
            ok(symp < 1e-8 and far > 0.05, f"(a) arm {arm}, scale {scale}: J^T Omega J = Omega (max error {symp:.1e}) and J is not the identity")
            # the float64 copy of the repo code is the repo step: float32 original agrees on the same input
            y64 = P64(x.view(1, 1, -1), c).view(-1).detach()
            y32 = P32(x.float().view(1, 1, -1), c.float()).view(-1).detach()
            ok(float((y32.double() - y64).abs().max()) < 1e-4, f"(a) arm {arm}, scale {scale}: float32 repo step vs float64 copy, max diff {float((y32.double() - y64).abs().max()):.1e}")
    # also the determinant of the float32 repo step itself (loose: float32 round-off)
    torch.manual_seed(5)
    P = hf.HamiltonianPredictor(embed_dim=2 * d, latent_dim=d, action_emb_dim=2 * d, **dict(C.HAM_KW, even_kinetic="none"))
    x, c = torch.randn(2 * d), torch.randn(1, 1, 2 * d)
    J = jacobian(P, x, c)
    sign, logdet = torch.linalg.slogdet(J.double())
    ok(abs(float(torch.exp(logdet)) - 1) < 1e-3, f"(a) float32 repo step, arm A: |det - 1| = {abs(float(torch.exp(logdet)) - 1):.1e} (float32 round-off)")


def test_quadratic_grad():
    hf, hd, _, _ = ham_flow_double()
    d = C.LATENT
    torch.manual_seed(11)
    P = hd.HamiltonianPredictor(embed_dim=2 * d, latent_dim=d, action_emb_dim=2 * d, **dict(C.HAM_KW, even_kinetic="quadratic")).double()
    flow = P.flow
    with torch.no_grad():
        flow.H_net.L_kin.copy_(torch.eye(d, dtype=torch.float64) + 0.4 * torch.randn(d, d, dtype=torch.float64))
    L = flow.H_net.L_kin.detach()
    ok(torch.equal(torch.eye(d), hf.HamiltonianPredictor(embed_dim=2 * d, latent_dim=d, action_emb_dim=2 * d, **dict(C.HAM_KW, even_kinetic="quadratic")).flow.H_net.L_kin.detach()),
       "(c) L is initialised to the identity")
    for trial in range(3):
        p = torch.randn(7, d, dtype=torch.float64, requires_grad=True)
        K = flow.H_net.K(p)
        (g,) = torch.autograd.grad(K.sum(), p)
        ref = p.detach() @ (L.T @ L).T  # (L^T L p) for each row
        e1 = float((g - ref).abs().max())
        ok(e1 < 1e-10 and torch.allclose(K, 0.5 * (p @ L.T).pow(2).sum(-1)), f"(c) trial {trial}: grad_p T = L^T L p, max error {e1:.1e}; T = 1/2 |L p|^2")
    # through the flow with a momentum scale s: dH/dp = (1/s) * L^T L (p/s)
    with torch.no_grad():
        flow.log_p_scale.copy_(0.3 * torch.randn(d, dtype=torch.float64))
    s = flow.log_p_scale.exp().detach()
    q, p, u = torch.randn(5, d, dtype=torch.float64), torch.randn(5, d, dtype=torch.float64), torch.randn(5, 2 * d, dtype=torch.float64)
    _, dHdp = flow.symplectic_grads(q, p, u, create_graph=False)
    ref = ((p / s) @ (L.T @ L).T) / s
    e2 = float((dHdp - ref).abs().max())
    ok(e2 < 1e-10, f"(c) flow.symplectic_grads dH/dp = (1/s) L^T L (p/s) with a random scale s, max error {e2:.1e}")
    # T is even in p
    ok(torch.allclose(flow.H_net.K(p), flow.H_net.K(-p)), "(c) T(-p) = T(p)")


def random_predictor(arm, seed, scale=2.0):
    """arm A or B predictor with random weights (not small: T, V saturate), random momentum scale s != 1 and, for B, a random L"""
    d = C.LATENT
    torch.manual_seed(seed)
    P = C.make_predictor(arm)
    with torch.no_grad():
        for prm in P.parameters():
            prm.mul_(scale) if prm.dim() > 1 else prm.add_(0.1 * torch.randn_like(prm))
        P.flow.log_p_scale.copy_(0.4 * torch.randn(d))
        if arm == "B":
            P.flow.H_net.L_kin.copy_(torch.eye(d) + 0.3 * torch.randn(d, d))
    return P


def own_step(flow, q, p, e):
    """the three equations of the plan (kick, drift, kick; drift = gradient of T(p_half / s) w.r.t. p_half), written here with autograd"""
    dt, s = flow.dt, flow.log_p_scale.exp()
    qv = q.clone().requires_grad_(True)
    (g1,) = torch.autograd.grad(flow.H_net.V(qv, e).sum(), qv)
    p_half = (p - 0.5 * dt * g1).detach()
    ph = p_half.clone().requires_grad_(True)
    (gk,) = torch.autograd.grad(flow.H_net.K(ph / s).sum(), ph)
    q_next = (q + dt * gk).detach()
    qn = q_next.clone().requires_grad_(True)
    (g2,) = torch.autograd.grad(flow.H_net.V(qn, e).sum(), qn)
    return q_next, p_half - 0.5 * dt * g2, p_half, gk


def test_step_float64():
    """(a) 20 draws per arm with random weights, random momentum scale, random (q, p, e): det J, J^T Omega J, the step against the
    three equations written here (1e-12), arm B's drift increment, and the training path against the evaluation path"""
    d = C.LATENT
    Om = torch.zeros(2 * d, 2 * d, dtype=torch.float64)
    Om[:d, d:], Om[d:, :d] = torch.eye(d, dtype=torch.float64), -torch.eye(d, dtype=torch.float64)
    for arm in ("A", "B"):
        worst_det = worst_symp = worst_own = worst_drift = 0.0
        for draw in range(20):
            P = random_predictor(arm, 100 + draw)
            P64 = C.predictor_float64(P)
            q, p = torch.randn(d, dtype=torch.float64), torch.randn(d, dtype=torch.float64)
            e = torch.randn(2 * d, dtype=torch.float64)
            J = jacobian(P64, torch.cat([q, p]), e.view(1, 1, -1))
            sign, logdet = torch.linalg.slogdet(J)
            worst_det = max(worst_det, abs(float(sign * torch.exp(logdet)) - 1))
            worst_symp = max(worst_symp, float((J.T @ Om @ J - Om).abs().max()))
            q2, p2 = (x.detach() for x in C.leapfrog_step_float64(P, q[None], p[None], e[None]))
            oq, op, p_half, gk = own_step(P64.flow, q[None], p[None], e[None])
            worst_own = max(worst_own, float((q2 - oq).abs().max()), float((p2 - op).abs().max()))
            if arm == "B":
                L = P64.flow.H_net.L_kin.detach()
                s_ = P64.flow.log_p_scale.exp().detach()
                drift = P64.flow.dt * ((p_half / s_) @ (L.T @ L).T) / s_  # dt S^-1 L^T L S^-1 p_half
                worst_drift = max(worst_drift, float((q2 - q[None] - drift).abs().max()))
        ok(worst_det < 1e-6 and worst_symp < 1e-8, f"(a) arm {arm}, 20 draws (random weights, random sigma): max |det J - 1| = {worst_det:.1e}, max |J^T Omega J - Omega| = {worst_symp:.1e}")
        ok(worst_own < 1e-12, f"(a) arm {arm}: the repo step in float64 equals the three equations written in the test, max |diff| {worst_own:.1e}")
        if arm == "B":
            ok(worst_drift < 1e-12, f"(c) arm B: q' - q = dt S^-1 L^T L S^-1 p_half with a random sigma, max |diff| {worst_drift:.1e}")
    # a2: the training path (grad enabled, create_graph=True inside) and the evaluation path (no_grad) give the same output
    for arm in ("A", "B", "C"):
        P = random_predictor(arm, 7) if arm != "C" else C.make_predictor("C")
        P.eval()
        x, c = torch.randn(5, 1, 2 * d), torch.randn(5, 1, 2 * d)
        out_train = P(x.clone().requires_grad_(True), c, None)
        with torch.no_grad():
            out_eval = P(x, c, None)
        ok(torch.equal(out_train.detach(), out_eval), f"(a2) arm {arm}: the same input gives bitwise the same output with gradients enabled and under no_grad")


def tiny_cfg(kind):
    from omegaconf import OmegaConf

    ham = {"hidden_dim": 64, "n_layers": 3, "dt": 1.0, "phase_space": True, "separable": True, "learnable_scale": True}
    model = {"name": "lehami_sg_sep_sreg_q_ms_conv", "latent_dim": 12, "fd_dt": 1.0, "momentum_weight": 1.0, "enc_window": 1, "sigreg_mode": "q"}
    if kind == "A":
        model["ham_flow"] = ham
    elif kind == "B":
        model["ham_flow"] = dict(ham, even_kinetic="quadratic")
    else:
        model["predictor_kind"] = "transformer"
        model["free_predictor"] = {"depth": 2, "heads": 4, "mlp_dim": 64, "dim_head": 16, "dropout": 0.1, "emb_dropout": 0.0, "hidden_dim": 64}
    return OmegaConf.create({"embed_dim": 48, "img_size": 32, "model": model, "data": {"action_dim": 1},
                             "loss": {"sigreg": {"weight": 0.25, "kwargs": {"knots": 17, "num_proj": 64}}}})


def test_loss_copy():
    from lehami.builders import _build_lehami_sg_sep_sreg_joint_ms_conv

    class Holder:
        def log_dict(self, *a, **k):
            pass

    for kind in ("A", "B", "C"):
        cfg = tiny_cfg(kind)
        torch.manual_seed(3)
        model, sigreg, fwd = _build_lehami_sg_sep_sreg_joint_ms_conv(cfg)
        h = Holder()
        h.model, h.sigreg = model, sigreg
        torch.manual_seed(4)
        pix = torch.randn(3, 14, 3, 32, 32)
        act = torch.zeros(3, 14, 1)
        for mode in ("eval", "train"):
            getattr(model, mode)()
            torch.manual_seed(9)
            ref = fwd(h, {"pixels": pix, "action": act}, "fit")
            torch.manual_seed(9)
            mine = C.lehami_loss(model, sigreg, pix, act, encode=lambda x: model.encoder(x))
            diffs = {k: float((ref[k] - mine[k]).abs()) for k in ("loss", "pred_loss", "pos_loss", "mom_loss", "sigreg_loss")}
            ok(max(diffs.values()) < 1e-6 and float(ref["loss"]) > 0, f"loss copy, predictor {kind}, {mode}: repo {float(ref['loss']):.6f} mine {float(mine['loss']):.6f}, max diff {max(diffs.values()):.1e}")


def test_sg_precision():
    """The SG momentum of the training loss is computed in float32 under bf16 autocast (Lab: LeHami, 2026-11-26 04:40Z): the causal
    coefficients sum to 0 at float32, a constant q gives p = 0, the anchor p of the training path equals the p of the evaluation path
    (float32 q) for the same q. The repo's stencil, given bf16, rounds the coefficients to bf16 (sum -0.0039); shown for reference."""
    from lehami import derivative as D
    from lehami.builders import _build_lehami_sg_sep_sreg_joint_ms_conv

    wc = torch.tensor(D.CAUSAL_WEIGHTS, dtype=torch.float32)
    wz = torch.tensor(D.CENTERED_WEIGHTS, dtype=torch.float32)
    ok(abs(float(wc.sum())) < 1e-7 and abs(float(wz.sum())) < 1e-7, f"float32 SG coefficients: causal sum {float(wc.sum()):.1e}, centred sum {float(wz.sum()):.1e} (both below 1e-7)")
    wb = torch.tensor(D.CAUSAL_WEIGHTS, dtype=torch.bfloat16).float()
    ok(abs(float(wb.sum()) + 0.00390625) < 1e-9, f"for reference: the bf16 causal coefficients {wb.tolist()} sum to {float(wb.sum()):.5f}")
    z = torch.full((2, 14, 5), 1.234, dtype=torch.bfloat16)
    pr, pa = C.sg_momentum(z)
    ok(pr.dtype == torch.float32 and pa.dtype == torch.float32 and float(pa.abs().max()) < 1e-6 and float(pr[:, 2:12].abs().max()) < 1e-6,
       f"sg_momentum of a constant bf16 q: float32 output, anchor p {float(pa.abs().max()):.1e}, centred p {float(pr[:, 2:12].abs().max()):.1e}")
    with torch.autocast("cpu", dtype=torch.bfloat16):  # inside autocast: einsum would give bf16 if autocast were not switched off
        pr2, pa2 = C.sg_momentum(torch.full((2, 14, 5), 1.234, dtype=torch.float32))
        pr3, pa3 = C.sg_momentum(z)
    ok(pr2.dtype == pa2.dtype == pr3.dtype == pa3.dtype == torch.float32 and float(pa3.abs().max()) < 1e-6, "sg_momentum inside bf16 autocast returns float32 for float32 and bf16 input")
    pa_repo = D.p_causal_last(z[:, :4])
    ok(pa_repo.dtype == torch.bfloat16 and float(pa_repo.abs().max()) > 1e-3, f"for reference: the repo stencil on the same bf16 q gives p = {float(pa_repo.abs().max()):.4f} (bf16)")
    for kind in ("A", "B", "C"):
        cfg = tiny_cfg(kind)
        torch.manual_seed(3)
        model, sigreg, _ = _build_lehami_sg_sep_sreg_joint_ms_conv(cfg)
        model.train()
        torch.manual_seed(4)
        pix, act = torch.randn(3, 14, 3, 32, 32), torch.zeros(3, 14, 1)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = C.lehami_loss(model, sigreg, pix, act, encode=lambda x: model.encoder(x), diag=True)
        zq = out["z"]
        pa_eval = D.p_causal_last(zq.float()[:, :4])  # what eval_lehami does with the float32 q
        pa_np = np.einsum("bwd,w->bd", zq.float().numpy().astype(np.float64)[:, :4], np.array(D.CAUSAL_WEIGHTS))
        ok(zq.dtype == torch.bfloat16 and out["p_anchor"].dtype == torch.float32 and torch.equal(out["p_anchor"], pa_eval) and np.allclose(out["p_anchor"].numpy(), pa_np, atol=1e-6)
           and bool(torch.isfinite(out["loss"])), f"predictor {kind} under bf16 autocast: q is bf16, the anchor p is float32 and equals the evaluation path's p for the same q (and a float64 numpy SG, atol 1e-6), loss {float(out['loss']):.4f}")


def test_arms():
    """full-size arms build, run the loss on a small batch at 224 px, backward gives finite gradients for every parameter"""
    counts = {}
    for arm in C.ARMS:
        model = C.build_model(arm, seed=0)
        n = {k: sum(p.numel() for p in getattr(model, k).parameters()) for k in ("encoder", "projector", "action_encoder", "predictor")}
        counts[arm] = n
        sig = C.build_sigreg()
        torch.manual_seed(1)
        pix = torch.randn(2, 14, 3, 224, 224)
        act = torch.zeros(2, 14, 1)
        model.train()
        out = C.lehami_loss(model, sig, pix, act, diag=True)
        out["loss"].backward()
        bad = [n_ for n_, p in model.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
        # the unused parameters of the arms: ViT pooler (not used by CLS read-out) and the transformer's final output norm are fine
        bad = [n_ for n_ in bad if "pooler" not in n_]
        ok(not bad and bool(torch.isfinite(out["loss"])), f"arm {C.ARM_TEXT[arm]}: loss {float(out['loss']):.4f} (pos {float(out['pos_loss']):.4f}, mom {float(out['mom_loss']):.4f}, sigreg {float(out['sigreg_loss']):.4f}), "
                                                      f"params without a finite gradient: {bad[:3]}")
        print("     parameters: " + ", ".join(f"{k} {v / 1e6:.3f}M" for k, v in n.items()))
        if arm == "A":
            ok(model.predictor.flow.log_p_scale.grad is not None and bool((model.predictor.flow.log_p_scale.grad != 0).any()), "arm A: the learned momentum scale gets a gradient")
        if arm == "B":
            ok(model.predictor.flow.H_net.L_kin.grad is not None and float(model.predictor.flow.H_net.L_kin.grad.abs().sum()) > 0, "arm B: L gets a gradient")
        ok(out["eff_rank_q"] > 1 and out["eff_rank_p"] > 1, f"arm {arm}: effective ranks of q and p are above 1 ({float(out['eff_rank_q']):.1f}, {float(out['eff_rank_p']):.1f})")
    ok(counts["A"]["encoder"] == counts["B"]["encoder"] == counts["C"]["encoder"] and counts["A"]["projector"] == counts["C"]["projector"],
       "arms share the encoder and projector sizes")
    # the q the loss trains is the q the evaluation reads: projector(vit_cls(frames)) equals JEPA.encode (what eval_phyworld.Encoder calls)
    m = C.build_model("A", seed=2).eval()
    x = torch.randn(1, 3, 3, 224, 224)
    with torch.no_grad():
        q_enc = m.encode({"pixels": x.clone()})["emb"][0]
        q_loss = m.projector(C.vit_cls(m, x[0]))
    ok(torch.equal(q_enc, q_loss) and q_enc.shape == (3, C.LATENT), f"q of the loss equals JEPA.encode (shape {tuple(q_enc.shape)})")
    # same seed -> same encoder / projector / action encoder initial weights across arms, different predictors
    mA, mB, mC = (C.build_model(a, seed=5) for a in C.ARMS)
    same = lambda a, b, k: all(torch.equal(x, y) for x, y in zip(getattr(a, k).parameters(), getattr(b, k).parameters()))  # noqa: E731
    ok(all(same(mA, m, k) for m in (mB, mC) for k in ("encoder", "projector", "action_encoder")), "same seed: encoder, projector and action encoder start equal in A, B, C")
    ok(not torch.equal(mA.encoder.embeddings.cls_token, C.build_model("A", seed=6).encoder.embeddings.cls_token), "another seed: another encoder")


def test_lr():
    """lr_at against spt's LinearWarmupCosineAnnealingLR (what the LeWM and LeHami runs used; spt.Module steps it after every
    optimizer step), for every one of the 61,170 steps, and against the logged value of LeWM run1"""
    from stable_pretraining.optim.lr_scheduler import LinearWarmupCosineAnnealingLR

    total, base = 61170, 5e-5
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([p], lr=base, weight_decay=1e-3)
    sch = LinearWarmupCosineAnnealingLR(opt, warmup_steps=max(1, int(0.01 * total)), max_steps=total, warmup_start_lr=0.0, eta_min=0.0)
    worst, n_bad = 0.0, 0
    for s in range(total):
        ref = opt.param_groups[0]["lr"]
        mine = C.lr_at("step", s, total, base)
        err = abs(mine - ref) / ref if ref > 0 else abs(mine)
        worst = max(worst, err)
        n_bad += err > 1e-12
        opt.step()
        sch.step()
    ok(n_bad == 0, f"lr_at('step') equals spt LinearWarmupCosineAnnealingLR (warmup {sch.warmup_steps}, max {total}) at all {total} steps, worst relative difference {worst:.1e}")
    ok(C.lr_at("const", 100, total, base) == base, "lr const")
    ok(C.lr_at("step", 0, total, base) == 0.0 and abs(C.lr_at("step", 611, total, base) - base) < 1e-18 and C.lr_at("step", total - 1, total, base) < 1e-13,
       f"lr step: 0 at step 0, 5e-5 at step 611, {C.lr_at('step', 30000, total, base):.3e} at step 30000, {C.lr_at('step', total - 1, total, base):.1e} at the last step")
    # LeWM run1, runs/lewm_phyworld: step 201 -> 1.6448445e-5 (Engineer, STEPLOG), step 61054 -> 4.526547020183847e-10 (chain.log)
    ok(abs(C.lr_at("step", 201, total, base) - 1.6448445e-5) < 5e-13 and abs(C.lr_at("step", 61054, total, base) / 4.526547020183847e-10 - 1) < 1e-9,
       f"LeWM run1 logged values: step 201 {C.lr_at('step', 201, total, base):.7e} (log 1.6448445e-5), step 61054 {C.lr_at('step', 61054, total, base):.12e} (log 4.526547020183847e-10)")


def main():
    for f in (test_sg, test_jacobian, test_step_float64, test_quadratic_grad, test_loss_copy, test_sg_precision, test_lr, test_arms):
        print(f"== {f.__name__}", flush=True)
        f()
    print(f"\n{N_OK} ok, {N_BAD} failed")
    sys.exit(1 if N_BAD else 0)


if __name__ == "__main__":
    main()
