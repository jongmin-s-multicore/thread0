"""cloth mid4 follow-up, Part 2, version 2: the row M with proprio_encoder(0) at every step (design results/lab/design/20261207_cloth_mid4_followup/design.md,
5.1, 8, 14.3 (29cbf6f2); Lab 2026-12-07; Coder). torch.

Version 1 (m4_mmodel.py, SHA256SUMS_m4_m 56556759, not changed) carried the predicted proprio channels into the next step (VWorldModel._rollout). Design 14.3
replaces that: in M's training and evaluation every step's proprio input is proprio_encoder(0) (the cloth data's proprio is always 0); the predicted proprio
channels are dropped; the action channels are that step's action; only the visual channels take M's own output.
The module is version 1's MModel unchanged (the same weights, the same step); only m_loss and run_batch are new here:
m_loss: from the real frame 3 (standardized), 7 self-fed steps with the actions of steps 3..9 (each embedded on its own, as lh_common.lehami_loss does), every
  step with prop = proprio_encoder(0) computed afresh; F.mse_loss of the visual prediction against the standardized real frame 4 + k; loss = pos_loss = mean of
  the 7 terms. With diag=True it also returns the proprio inputs of every step ("prop_inputs") for V-loss-M (14.3).
run_batch: lc6p_eval.run_batch's contract: rollout (b, 9, D) of frames 4..12 from the real frame 3 and one step (b, 9, D) of frame k from the real frame k - 1;
  every step with proprio_encoder(0).
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m4_mmodel as V1  # noqa: E402

MModel, build, ARM, REPO, VIS, NP, A3 = V1.MModel, V1.build, V1.ARM, V1.REPO, V1.VIS, V1.NP, V1.A3


def m_loss(model, sigreg, pixels, action, encode=None, diag=False, **kw):
    """lh_common.lehami_loss's call form for M; pixels = standardized tokens (B, T, 196, 384), action (B, T, 30); every step's proprio = proprio_encoder(0)"""
    x = pixels
    B, T = x.shape[:2]
    n = T - 6
    vis = x[:, A3].float()
    terms, props = [], []
    for k in range(n):
        prop = model.prop0(B, x.device)
        a_emb = model.action_encoder(action[:, A3 + k: A3 + k + 1].to(dtype=torch.float32))
        vis, _ = model.step(vis, a_emb, prop)                    # the predicted proprio channels are dropped (14.3)
        terms.append(F.mse_loss(vis, x[:, A3 + 1 + k]))
        props.append(prop)
    pos = sum(terms) / n
    zero = pos.new_zeros(())
    out = {"loss": pos, "pred_loss": pos, "pos_loss": pos, "mom_loss": zero, "sigreg_loss": zero, "std_p": zero}
    with torch.no_grad():
        out["std_q"] = x.detach().float().std()
    if diag:
        out["terms"], out["prop_inputs"] = terms, props
    return out


@torch.no_grad()
def run_batch(model, Z, A):
    """Z (b, 13, 196 x 384) standardized, A (b, 13, 10) action embeddings -> rollout (b, 9, D), one step (b, 9, D) of frames 4..12; proprio_encoder(0) at every step"""
    b, T = Z.shape[:2]
    z = Z.reshape(b, T, NP, VIS)
    vis = z[:, A3]
    roll = []
    for t in range(A3, T - 1):
        vis, _ = model.step(vis, A[:, t], model.prop0(b, Z.device))
        roll.append(vis.reshape(b, -1))
    one = [model.step(z[:, k - 1], A[:, k - 1], model.prop0(b, Z.device))[0].reshape(b, -1) for k in range(A3 + 1, T)]
    return torch.stack(roll, 1), torch.stack(one, 1)
