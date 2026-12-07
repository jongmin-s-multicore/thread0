"""PT-C recipe split: the arms R-TF and R-TF-q next to LC6-patch's (design results/lab/design/20261202_ptc_recipe_split/design.md 2; Engineer criteria
results/lab/shared/engineer/20261202_ptc_recipe_split.md C2-C4; Coder 2026-12-02). lc6p_models.py (passed) is imported unchanged.

  TF   R-TF: lc6p_models.build("PT", "C", seed) itself (FreePredictor on [q_i, p_i, e(u)]); only the loss differs (rs_train.tf_loss), so its initial weights are
       bit-equal to PT-C's of the seed (every tensor).
  TFQ  R-TF-q: after torch.manual_seed(seed) the shared part in lc6p_models' order (action embedding, then the core), then QPredictor: [q_i, e(u)] (394) ->
       Linear(394, 394) -> core -> Linear(394, 384) = dq_i; q' = q + dq. The shared part is bit-equal to PT-C's of the seed. The predictor keeps LH-P's interface
       (x = [q, p], returns [q', p]): p is carried through unread, so lh_common / lc_eval.forward("lehami") and lc6p_eval run unchanged and the prediction depends on
       the real frame k - 1 alone (one step) or on the real frame 3 alone (rollout).
"""
import torch
from torch import nn

import lc6p_models as M

VIS, ACT_EMB, DIM = M.VIS, M.ACT_EMB, M.DIM
ARMS = M.ARMS + ("TF", "TFQ")


class QPredictor(nn.Module):
    """R-TF-q: dq_i from [q_i, e(u)] with the core; p carried through"""

    def __init__(self, n, core):
        super().__init__()
        self.n = n
        self.core = core
        self.inp = nn.Linear(VIS + ACT_EMB, DIM)
        self.out = nn.Linear(DIM, VIS)

    def forward(self, x, c, h=None):
        B, T, D = x.shape
        d = self.n * VIS
        xf = x.reshape(B * T, D)
        q = xf[:, :d].reshape(-1, self.n, VIS)
        e = c.reshape(B * T, 1, ACT_EMB).expand(-1, self.n, ACT_EMB)
        q2 = q + self.out(self.core(self.inp(torch.cat([q, e], -1))))
        return torch.cat([q2.reshape(B * T, d), xf[:, d:]], -1).reshape(B, T, D)


class QModel(nn.Module):
    """the R-TF-q model with lc6p_models.TokenModel's attributes (projector, action_encoder, predictor, shared_state)"""

    def __init__(self, n, seed):
        super().__init__()
        if seed is not None:
            torch.manual_seed(seed)
        self.action_encoder = M.make_action_embed()
        core = M.make_core(n)
        self.projector = nn.Identity()
        self.n, self.arm = n, "TFQ"
        self.predictor = QPredictor(n, core)

    def shared_state(self):
        out = {f"action_encoder.{k}": v for k, v in self.action_encoder.state_dict().items()}
        out.update({f"core.{k}": v for k, v in self.predictor.core.state_dict().items()})
        return out


def build(kind, arm, seed):
    """lc6p_models.build for A, B, C; TF = PT-C's network; TFQ = QModel (PT only)"""
    assert arm in ARMS, arm
    if arm in M.ARMS:
        return M.build(kind, arm, seed)
    assert kind == "PT", "the split arms are PT arms"
    if arm == "TF":
        m = M.build("PT", "C", seed)
        m.arm = "TF"
        return m
    return QModel(196, seed)
