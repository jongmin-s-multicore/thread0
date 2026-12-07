"""cloth mid4 follow-up, Part 2: the row M = DINO-WM's predictor trained the PT-C way (design results/lab/design/20261207_cloth_mid4_followup/design.md, 5.1, 8, 13.3;
Lab 2026-12-07; Coder). torch; the DINO-WM code of thread0-clothsize (models/vit.py, models/proprio.py) is imported unchanged.

MModel (design 5.1: the form of B, models.visual_world_model.VWorldModel with concat_dim 1, num_hist 1, the mid4 hydra.yaml):
  built after torch.manual_seed(seed) in train.py's order: proprio encoder ProprioceptiveEmbedding(in_chans=1, emb_dim=10), action encoder
  ProprioceptiveEmbedding(in_chans=30, emb_dim=10), predictor ViTPredictor(num_patches=196, num_frames=1, dim=404, depth 6, heads 16, mlp_dim 2048, dim_head 64,
  pool mean, dropout 0, emb_dropout 0). One frame, so the block-causal mask is all ones; vit.py puts it on 'cuda' when built, here it becomes a buffer of ones
  that moves with the module (lc6p_models.make_core's way; the same values).
  step(vis, a_emb, prop): z = [vis (196 x 384), prop (196 x 10), a_emb tiled (196 x 10)] -> predictor -> (visual 384, proprio 10) of the next frame
  (VWorldModel.encode / predict / separate_emb). The first step from a real frame takes prop = proprio_encoder(0) (B's input: the cloth dataset's proprio is a
  zero of one dimension, datasets/acwm_phys_dset.py get_frames, in training and in evaluation); later steps carry the predicted proprio channels and put the new
  action embedding in (VWorldModel._rollout, replace_actions_from_z).
  Inputs and outputs are tokens in the standardized space of PT-C-mid4 (the mid4 token statistics; lc6p_train.Standardize PT). With the statistics left out
  (mean 0, std 1) and B's weights loaded, step is B's one step (V-form-M).
m_loss (design 5.1, V-loss-M): lh_common.lehami_loss's call form, so lc6p_train's loop runs unchanged: from the real frame 3 (standardized), 7 self-fed steps
  with the actions of steps 3..9 (each embedded on its own, as lehami_loss does), F.mse_loss of the visual prediction against the standardized real frame
  4 + k; loss = pos_loss = the mean of the 7 terms; no proprio and no momentum term. The other log keys of lh_common.LOG_KEYS are 0 (mom_loss, sigreg_loss,
  std_p) or the standardized tokens' std (std_q).
run_batch: lc6p_eval.run_batch's contract for M: Z (b, 13, 196 x 384) standardized real latents, A (b, 13, 10) action embeddings -> rollout (b, 9, D) of frames
  4..12 from the real frame 3 (lcfs_dino_eval.rollout_c4's steps) and one step (b, 9, D): frame k from the real frame k - 1 (cloth_size_eval.ahead, n = 1).
"""
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or Path(__file__).resolve().parents[2])
REPO = Path(os.environ.get("LC6P_REPO") or ROOT / "thread0-clothsize")
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

VIS, ACT_IN, ACT_EMB, PROP_IN, PROP_EMB, NP = 384, 30, 10, 1, 10, 196
DIM = VIS + PROP_EMB + ACT_EMB
CORE_KW = dict(depth=6, heads=16, dim_head=64, mlp_dim=2048, dropout=0.0, emb_dropout=0.0, pool="mean")
ARM = "M"
A3 = 3


class _CPUMask:
    def __init__(self, t):
        self.t = t

    def to(self, *a, **k):
        return self.t


def make_predictor():
    import models.vit as vit
    orig = vit.generate_mask_matrix
    vit.generate_mask_matrix = lambda npatch, nwindow: _CPUMask(orig(npatch, nwindow))
    try:
        pred = vit.ViTPredictor(num_patches=NP, num_frames=1, dim=DIM, **CORE_KW)
    finally:
        vit.generate_mask_matrix = orig
    for m in pred.modules():
        if isinstance(m, vit.Attention):
            b = m.bias
            assert torch.equal(b, torch.ones_like(b)), "one frame: the block-causal mask must be all ones"
            del m.bias
            m.register_buffer("bias", b.clone(), persistent=False)
    return pred


class MModel(nn.Module):
    def __init__(self, seed=None):
        super().__init__()
        from models.proprio import ProprioceptiveEmbedding
        if seed is not None:
            torch.manual_seed(seed)
        self.proprio_encoder = ProprioceptiveEmbedding(num_frames=1, tubelet_size=1, in_chans=PROP_IN, emb_dim=PROP_EMB)
        self.action_encoder = ProprioceptiveEmbedding(num_frames=1, tubelet_size=1, in_chans=ACT_IN, emb_dim=ACT_EMB)
        self.predictor = make_predictor()
        self.projector = nn.Identity()

    def shared_state(self):
        """lc6p_train records the sha256 of these at the start (the initial weights of the seed)"""
        return dict(self.state_dict())

    def prop0(self, b, device):
        """the proprio channels of a real frame: proprio_encoder(0) tiled over the 196 tokens -> (b, 196, 10)"""
        pe = self.proprio_encoder(torch.zeros(b, 1, PROP_IN, device=device))
        return pe.expand(b, NP, PROP_EMB) if pe.shape[1] == 1 else pe

    def step(self, vis, a_emb, prop):
        """vis (b, 196, 384), a_emb (b, 1, 10) or (b, 10), prop (b, 196, 10) -> next visual (b, 196, 384), next proprio channels (b, 196, 10)"""
        b = vis.shape[0]
        a = a_emb.reshape(b, 1, ACT_EMB).expand(b, NP, ACT_EMB)
        z = torch.cat([vis, prop, a], -1)
        out = self.predictor(z)                                   # VWorldModel.predict with T = 1: "b (t p) d" is (b, 196, 404)
        return out[..., :VIS], out[..., VIS:VIS + PROP_EMB]

    def load_vwm(self, vwm):
        """B's predictor and encoders (a loaded VWorldModel) into this module (V-form-M)"""
        self.predictor.load_state_dict(vwm.predictor.state_dict(), strict=True)
        self.action_encoder.load_state_dict(vwm.action_encoder.state_dict(), strict=True)
        self.proprio_encoder.load_state_dict(vwm.proprio_encoder.state_dict(), strict=True)
        return self


def build(kind, arm, seed):
    """lc6p_models.build's call form for arm M (kind PT: the 196 tokens)"""
    assert kind == "PT" and arm == ARM, (kind, arm)
    return MModel(seed)


def m_loss(model, sigreg, pixels, action, encode=None, diag=False, **kw):
    """lh_common.lehami_loss's call form for M; pixels = standardized tokens (B, T, 196, 384), action (B, T, 30); returns the LOG_KEYS dict (+ "terms")"""
    x = pixels
    B, T = x.shape[:2]
    n = T - 6                                                     # lehami_loss's n_unroll with clips of 13 and 10: 7, 4
    vis, prop = x[:, A3].float(), model.prop0(B, x.device)
    terms = []
    for k in range(n):
        a_emb = model.action_encoder(action[:, A3 + k: A3 + k + 1].to(dtype=torch.float32))
        vis, prop = model.step(vis, a_emb, prop)
        terms.append(F.mse_loss(vis, x[:, A3 + 1 + k]))
    pos = sum(terms) / n
    zero = pos.new_zeros(())
    out = {"loss": pos, "pred_loss": pos, "pos_loss": pos, "mom_loss": zero, "sigreg_loss": zero, "std_p": zero}
    with torch.no_grad():
        out["std_q"] = x.detach().float().std()
    if diag:
        out["terms"] = terms
    return out


@torch.no_grad()
def run_batch(model, Z, A):
    """lc6p_eval's contract: Z (b, 13, 196 x 384) standardized, A (b, 13, 10) action embeddings -> rollout (b, 9, D), one step (b, 9, D) of frames 4..12"""
    b, T = Z.shape[:2]
    z = Z.reshape(b, T, NP, VIS)
    vis, prop = z[:, A3], model.prop0(b, Z.device)
    roll = []
    for t in range(A3, T - 1):
        vis, prop = model.step(vis, A[:, t], prop)
        roll.append(vis.reshape(b, -1))
    one = [model.step(z[:, k - 1], A[:, k - 1], model.prop0(b, Z.device))[0].reshape(b, -1) for k in range(A3 + 1, T)]
    return torch.stack(roll, 1), torch.stack(one, 1)
