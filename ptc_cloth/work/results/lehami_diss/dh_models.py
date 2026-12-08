"""LeHami on cloth with a dissipative (D) or forced (F) Hamiltonian step (design results/lab/design/20261202_lehami_dissipative_cloth/design.md 2, 11; Engineer
criteria results/lab/shared/engineer/20261202_lehami_dissipative_cloth.md C1-C10; Coder 2026-12-02). lc6p_models.py and LeHami's ham_flow.py are imported unchanged.

Arms (PT only, PT-B's quadratic T and V transformer):
  D   p <- e^(-gamma/2) p, one leapfrog step, p <- e^(-gamma/2) p (conformal symplectic Strang form); gamma = softplus(theta) (384, shared by every token),
      theta initialised so that softplus(theta) = 0.01
  F   the two kicks get a force: p <- p - 1/2 dt (dV/dq - f); f(q, u) = Linear(394, 384) of the V transformer's output tokens (not a gradient), per token 384;
      the second kick's f is made again at q_next (11 1); the Linear's weight and bias are set to 0 after it is built
Build (11 4): lc6p_models.build("PT", "B", seed) makes every PT-B parameter first (so they are bit-equal to PT-B's of the seed); theta and the Linear are made after
  that and live in the predictor (one parameter group with it, 11 2). The PT-B state-dict keys are unchanged; the added keys are predictor.theta and
  predictor.force.{weight, bias}.
step(): eval-free copy of SeparableHamiltonianFlow.forward's leapfrog lines (float32, autocast off, create_graph = grad enabled) with the two additions; with
  gamma = 0 and f = 0 it gives the flow's output bit for bit (V-reduce). V and f come from one pass of the core: V = head(core(x)) summed over tokens (TokenH.V's
  ops), f = force(core(x)).
"""
import math

import torch
from torch import nn

import lc6p_models as M

VIS, ACT_EMB, DIM = M.VIS, M.ACT_EMB, M.DIM
ARMS = M.ARMS + ("D", "F")
GAMMA0 = 0.01


def theta0():
    return math.log(math.expm1(GAMMA0))


def v_and_core(H, q, u):
    """TokenH.V's ops with the core output kept: q (B, n 384), u (B, 10) -> V (B,), h (B, n, 394)"""
    B = q.shape[0]
    x = torch.cat([q.reshape(B, H.n, VIS), u.reshape(B, 1, ACT_EMB).expand(B, H.n, ACT_EMB)], -1)
    h = H.core(x)
    return H.head(h).squeeze(-1).sum(-1), h


def step(flow, q, p, u, gamma=None, force=None):
    """one step of the flow's leapfrog with damping gamma (384,) and the force module (Linear 394 -> 384); None leaves the part out"""
    from lehami.ham_flow import _ensure_grad
    dt = flow._resolve_dt(None, q)
    scale = flow._get_p_scale()
    H = flow.H_net
    create_graph = torch.is_grad_enabled()
    device_type = "cuda" if q.is_cuda else "cpu"
    with torch.autocast(device_type=device_type, enabled=False):
        with torch.enable_grad():
            q32 = _ensure_grad(q.float())
            p32 = _ensure_grad(p.float())
            u32 = u.float()
            if gamma is not None:
                damp = torch.exp(-0.5 * gamma.float()).repeat(H.n)
                p32 = p32 * damp
            V1, h1 = v_and_core(H, q32, u32)
            (dVdq1,) = torch.autograd.grad(V1.sum(), [q32], create_graph=create_graph, retain_graph=create_graph)   # as the flow
            if force is not None:
                dVdq1 = dVdq1 - force(h1).reshape(q32.shape)
            p_half = p32 - 0.5 * dt * dVdq1
            K1 = H.K(p_half / scale.to(p_half.dtype))
            (dKdp,) = torch.autograd.grad(K1.sum(), [p_half], create_graph=create_graph)
            q_next = q32 + dt * dKdp
            V2, h2 = v_and_core(H, q_next, u32)
            (dVdq2,) = torch.autograd.grad(V2.sum(), [q_next], create_graph=create_graph)                          # as the flow
            if force is not None:
                dVdq2 = dVdq2 - force(h2).reshape(q32.shape)
            p_next = p_half - 0.5 * dt * dVdq2
            if gamma is not None:
                p_next = p_next * damp
    return q_next.to(q.dtype), p_next.to(q.dtype)


class DFPredictor(M.HamPredictor):
    """PT-B's predictor with the arm's addition (the class of a built HamPredictor is swapped to this one)"""

    def gamma(self):
        return nn.functional.softplus(self.theta) if hasattr(self, "theta") else None

    def forward(self, x, c, h=None):
        B, T, D = x.shape
        d = self.n * VIS
        xf, cf = x.reshape(B * T, D), c.reshape(B * T, -1)
        q, p = step(self.flow, xf[:, :d], xf[:, d:], cf, self.gamma(), getattr(self, "force", None))
        return torch.cat([q, p], -1).reshape(B, T, D)


def build(kind, arm, seed):
    """lc6p_models.build for A, B, C; D and F = PT-B of the seed plus the addition made after every PT-B parameter"""
    assert arm in ARMS, arm
    if arm in M.ARMS:
        return M.build(kind, arm, seed)
    assert kind == "PT", "the dissipative and forced arms are PT arms"
    m = M.build("PT", "B", seed)
    pr = m.predictor
    pr.__class__ = DFPredictor
    if arm == "D":
        pr.theta = nn.Parameter(torch.full((VIS,), theta0()))
    else:
        pr.force = nn.Linear(DIM, VIS)
        with torch.no_grad():
            pr.force.weight.zero_()
            pr.force.bias.zero_()
    m.df_arm = arm                    # m.arm stays "B": lc6p_models.TokenModel.shared_state reads it (the core of the Hamiltonian arms)
    return m
