"""LC6-patch arms: LeHami predictors on the 196 frozen DINOv2 patch tokens (design 3.2-3.4; Engineer A2-A4; Coder 2026-11-30). torch; the DINO-WM code (thread0-clothsize
models/vit.py, models/proprio.py) and LeHami's ham_flow.py are imported unchanged.

State: q_i = the standardized patch token i (384, the token_stats file), p_i its momentum (lh_common.lehami_loss: causal SG at the anchor, p_interp_series targets).
The predictor sees the flattened phase vector [q (n x 384), p (n x 384)] (n = 196 tokens for PT, 1 mean token for PV), the interface of LH-P's predictors
(predictor(x (B, 1, 2 n 384), c (B, 1, 10), None) -> (B, 1, 2 n 384)), so lh_common.lehami_loss runs unchanged.
  shared part   built first after torch.manual_seed(seed), in this order, so the arms of a seed start from the same weights (A3):
                action embedding  models.proprio.ProprioceptiveEmbedding(in_chans=30, emb_dim=10) (Conv1d 30 -> 10, DINO-WM's action encoder)
                core              models.vit.ViTPredictor(num_patches=n, num_frames=1, dim=394 (= 384 + 10), depth 6, heads 16, dim_head 64, mlp_dim 2048, dropout 0,
                                  emb_dropout 0); one frame, so the block-causal mask is all ones: vit.py puts its mask on 'cuda' when built, here it is replaced by a
                                  buffer of ones (the same values) that moves with the module
  PT-A, PT-B    H = sum_i k(p_i / s) + V(q, u); LeHami's SeparableHamiltonianFlow (leapfrog, dt 1, its own p scale fixed at 1) with its H_net replaced by TokenH:
                K(p) = sum over tokens of k(p_i / s), s = exp(log_s) a learned 384-vector shared by every token (LH-P learns a per-dimension momentum scale; shared
                here so that every token keeps the same k); A: k = LeHami's MLP T (SeparableHamiltonianNet._build_mlp(384, 1024, 3): tanh, no output bias);
                B: k(p) = 1/2 ||L p||^2, L 384 x 384, initialised to the identity (LeHami's quadratic T)
                V(q, u) = sum over tokens of head(core([q_i, e(u)])), head = Linear(394, 1); u = the action embedding e (10) appended to every token
  PT-C (free)   [q_i, p_i, e(u)] (778) -> Linear(778, 394) -> core -> Linear(394, 768) -> (dq_i, dp_i); q' = q + dq, p' = p + dp
  PV-A/B/C      the same with n = 1 (the mean token, standardized with the mean-token statistics)
"""
import os
import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or Path(__file__).resolve().parents[2])
REPO = Path(os.environ.get("LC6P_REPO") or ROOT / "thread0-clothsize")
LEHAMI = ROOT / "lehami" / "lehami" / "models"
for p in (str(REPO), str(LEHAMI)):
    if p not in sys.path:
        sys.path.insert(0, p)

VIS, ACT_IN, ACT_EMB = 384, 30, 10
DIM = VIS + ACT_EMB
ARMS = ("A", "B", "C")
CORE_KW = dict(depth=6, heads=16, dim_head=64, mlp_dim=2048, dropout=0.0, emb_dropout=0.0)


class _CPUMask:
    def __init__(self, t):
        self.t = t

    def to(self, *a, **k):
        return self.t


def make_core(n):
    """thread0 models.vit.ViTPredictor for one frame of n tokens; its attention masks become all-ones buffers"""
    import models.vit as vit
    # The public DINO-WM pin has only the unfused path; the optional pilot
    # overlay exposes a flag whose enabled path lacks double backward.
    assert not getattr(vit, "USE_SDPA", False), "DINO_WM_SDPA must be off: the fused attention has no double backward"
    orig = vit.generate_mask_matrix
    vit.generate_mask_matrix = lambda npatch, nwindow: _CPUMask(orig(npatch, nwindow))
    try:
        core = vit.ViTPredictor(num_patches=n, num_frames=1, dim=DIM, **CORE_KW)
    finally:
        vit.generate_mask_matrix = orig
    for m in core.modules():
        if isinstance(m, vit.Attention):
            b = m.bias
            assert torch.equal(b, torch.ones_like(b)), "one frame: the block-causal mask must be all ones"
            del m.bias
            m.register_buffer("bias", b.clone(), persistent=False)
    return core


def make_action_embed():
    from models.proprio import ProprioceptiveEmbedding
    return ProprioceptiveEmbedding(num_frames=1, tubelet_size=1, in_chans=ACT_IN, emb_dim=ACT_EMB)


class TokenH(nn.Module):
    """stands in for SeparableHamiltonianNet inside SeparableHamiltonianFlow: K(p) and V(q, u) on flattened (B, n x 384) vectors"""

    def __init__(self, n, arm, core):
        super().__init__()
        from lehami.ham_flow import SeparableHamiltonianNet
        self.n, self.arm = n, arm
        self.core = core
        self.head = nn.Linear(DIM, 1)
        self.log_s = nn.Parameter(torch.zeros(VIS))
        if arm == "A":
            self.K_net = SeparableHamiltonianNet._build_mlp(VIS, 1024, 3)
            self.L_kin = None
        else:
            self.K_net = None
            self.L_kin = nn.Parameter(torch.eye(VIS))

    def k(self, p):
        """per-token kinetic energy (B, n) of p (B, n, 384)"""
        x = p / self.log_s.exp()
        if self.arm == "A":
            return self.K_net(x).squeeze(-1)
        return 0.5 * torch.nn.functional.linear(x, self.L_kin).pow(2).sum(-1)

    def K(self, p):
        return self.k(p.reshape(p.shape[0], self.n, VIS)).sum(-1)

    def V(self, q, u):
        B = q.shape[0]
        x = torch.cat([q.reshape(B, self.n, VIS), u.reshape(B, 1, ACT_EMB).expand(B, self.n, ACT_EMB)], -1)
        return self.head(self.core(x)).squeeze(-1).sum(-1)

    def forward(self, q, p, u):
        return self.K(p) + self.V(q, u)


class HamPredictor(nn.Module):
    """PT-A / PT-B / PV-A / PV-B: LeHami's leapfrog (SeparableHamiltonianFlow, unchanged) on the token H"""

    def __init__(self, n, arm, core):
        super().__init__()
        from lehami.ham_flow import SeparableHamiltonianFlow
        self.n, self.arm = n, arm
        # the flow's own H_net is replaced below: it is built in the small "none" form (hidden 1) for both arms; a "quadratic" build would allocate an
        # (n 384)^2 identity. The arm's kinetic form is TokenH's.
        self.flow = SeparableHamiltonianFlow(latent_dim=n * VIS, action_dim=ACT_EMB, hidden_dim=1, n_layers=2, dt=1.0, p_scale=1.0,
                                             learnable_scale=False, even_kinetic="none", step="leapfrog")
        self.flow.H_net = TokenH(n, arm, core)
        self.flow.even_kinetic = "none" if arm == "A" else "quadratic (TokenH)"

    def forward(self, x, c, h=None):
        B, T, D = x.shape
        d = self.n * VIS
        xf, cf = x.reshape(B * T, D), c.reshape(B * T, -1)
        q, p = self.flow(xf[:, :d], xf[:, d:], cf)
        return torch.cat([q, p], -1).reshape(B, T, D)


class FreePredictor(nn.Module):
    """PT-C / PV-C: the same core, (dq, dp) per token from [q_i, p_i, e(u)]"""

    def __init__(self, n, core):
        super().__init__()
        self.n = n
        self.core = core
        self.inp = nn.Linear(2 * VIS + ACT_EMB, DIM)
        self.out = nn.Linear(DIM, 2 * VIS)

    def forward(self, x, c, h=None):
        B, T, D = x.shape
        d = self.n * VIS
        xf = x.reshape(B * T, D)
        q, p = xf[:, :d].reshape(-1, self.n, VIS), xf[:, d:].reshape(-1, self.n, VIS)
        e = c.reshape(B * T, 1, ACT_EMB).expand(-1, self.n, ACT_EMB)
        dqp = self.out(self.core(self.inp(torch.cat([q, p, e], -1))))
        q2, p2 = q + dqp[..., :VIS], p + dqp[..., VIS:]
        return torch.cat([q2.reshape(B * T, d), p2.reshape(B * T, d)], -1).reshape(B, T, D)


class TokenModel(nn.Module):
    """what lh_common.lehami_loss reads: projector, action_encoder, predictor (encode= gives the standardized tokens)"""

    def __init__(self, n, arm, seed):
        super().__init__()
        if seed is not None:
            torch.manual_seed(seed)
        self.action_encoder = make_action_embed()
        core = make_core(n)
        self.projector = nn.Identity()
        self.n, self.arm = n, arm
        self.predictor = HamPredictor(n, arm, core) if arm in ("A", "B") else FreePredictor(n, core)

    def shared_state(self):
        """the tensors that must be equal across the arms of a seed (action embedding and core)"""
        core = self.predictor.flow.H_net.core if self.arm in ("A", "B") else self.predictor.core
        out = {f"action_encoder.{k}": v for k, v in self.action_encoder.state_dict().items()}
        out.update({f"core.{k}": v for k, v in core.state_dict().items()})
        return out


def build(kind, arm, seed):
    """kind PT (196 tokens) or PV (one mean token)"""
    return TokenModel(196 if kind == "PT" else 1, arm, seed)
