"""PushT planning: the two trained rows (design 4, 15; Coder 2026-12-06). torch; thread0-pusht-lh models/vit.py and models/proprio.py are imported unchanged.

PT-C (design 4, the form of LC6-patch PT-C, results/lc6_patch/lc6p_models.py FreePredictor; only the proprio and action sizes differ):
  q_i = [standardized patch token i (384), standardized proprio embedding (10)] (394), p_i its momentum (lh_common.lehami_loss: causal SG at the anchor)
  built after torch.manual_seed(seed) in this order (as lc6p_models.TokenModel): action embedding ProprioceptiveEmbedding(in_chans=10, emb_dim=10) (design 15.4 c),
  core ViTPredictor(num_patches=196, num_frames=1, dim=404, depth 6, heads 16, dim_head 64, mlp 2048, dropout 0, emb_dropout 0) with its all-ones one-frame mask as a
  buffer (lc6p_models.make_core's way), then Linear(394 x 2 + 10 -> 404) and Linear(404 -> 788).
  predictor(x (B, 1, 2 x 196 x 394), c (B, 1, 10), None) -> (B, 1, 2 x 196 x 394): q' = q + dq, p' = p + dp, the interface lh_common.lehami_loss and
  lc_eval.forward use.
D-eq (design 4, the public recipe): ViTPredictor(num_patches=196, num_frames=3, dim=404, depth 6, heads 16, dim_head 64, mlp 2048, dropout 0.1, emb_dropout 0,
  pool mean) with the block-causal mask of 3 frames as a buffer (vit.py puts it on 'cuda' when built; the same values here, moving with the module), action encoder
  ProprioceptiveEmbedding(in_chans=10, emb_dim=10); the proprio encoder is the public one, fixed. Built after torch.manual_seed(seed): action encoder, predictor
  (train.py's order without the proprio encoder).
  deq_z(): VWorldModel.encode's concat_dim = 1 lines on cached tokens: [visual (196 x 384), proprio emb tiled (10), action emb tiled (10)] per frame.
  deq_loss(): VWorldModel.forward's z_loss: MSE of predict(z[:, :3]) and z[:, 1:] over the visual and proprio channels (all but the last 10).
"""
import torch
from torch import nn
from einops import rearrange, repeat

import pp_common as P

PTC_CORE = dict(depth=6, heads=16, dim_head=64, mlp_dim=2048, dropout=0.0, emb_dropout=0.0)
DEQ_CORE = dict(depth=6, heads=16, dim_head=64, mlp_dim=2048, dropout=0.1, emb_dropout=0.0, pool="mean")


class _Mask:
    def __init__(self, t):
        self.t = t

    def to(self, *a, **k):
        return self.t


def vit(num_patches, num_frames, dim, kw):
    """thread0 models.vit.ViTPredictor; the attention masks become buffers with the values vit.py would put on 'cuda'"""
    import models.vit as V
    orig = V.generate_mask_matrix
    V.generate_mask_matrix = lambda npatch, nwindow: _Mask(orig(npatch, nwindow))
    try:
        core = V.ViTPredictor(num_patches=num_patches, num_frames=num_frames, dim=dim, **kw)
    finally:
        V.generate_mask_matrix = orig
    want = orig(num_patches, num_frames)
    for m in core.modules():
        if isinstance(m, V.Attention):
            b = m.bias
            assert torch.equal(b, want)
            del m.bias
            m.register_buffer("bias", b.clone(), persistent=False)
    return core


def action_embed():
    from models.proprio import ProprioceptiveEmbedding
    return ProprioceptiveEmbedding(num_frames=1, tubelet_size=1, in_chans=P.ACT_IN, emb_dim=P.ACT_EMB)


class FreePredictor(nn.Module):
    def __init__(self, n, core):
        super().__init__()
        self.n = n
        self.core = core
        self.inp = nn.Linear(2 * P.QDIM + P.ACT_EMB, P.WIDTH)
        self.out = nn.Linear(P.WIDTH, 2 * P.QDIM)

    def forward(self, x, c, h=None):
        B, T, D = x.shape
        d = self.n * P.QDIM
        xf = x.reshape(B * T, D)
        q, p = xf[:, :d].reshape(-1, self.n, P.QDIM), xf[:, d:].reshape(-1, self.n, P.QDIM)
        e = c.reshape(B * T, 1, P.ACT_EMB).expand(-1, self.n, P.ACT_EMB)
        dqp = self.out(self.core(self.inp(torch.cat([q, p, e], -1))))
        q2, p2 = q + dqp[..., :P.QDIM], p + dqp[..., P.QDIM:]
        return torch.cat([q2.reshape(B * T, d), p2.reshape(B * T, d)], -1).reshape(B, T, D)


class PTC(nn.Module):
    """what lh_common.lehami_loss reads: projector, action_encoder, predictor"""

    def __init__(self, seed):
        super().__init__()
        if seed is not None:
            torch.manual_seed(seed)
        self.action_encoder = action_embed()
        core = vit(P.N_PATCH, 1, P.WIDTH, PTC_CORE)
        self.projector = nn.Identity()
        self.predictor = FreePredictor(P.N_PATCH, core)


class DEq(nn.Module):
    """the trained part of D-eq: predictor and action encoder"""

    def __init__(self, seed):
        super().__init__()
        if seed is not None:
            torch.manual_seed(seed)
        self.action_encoder = action_embed()
        self.predictor = vit(P.N_PATCH, P.HIST_DEQ, P.WIDTH, DEQ_CORE)


def deq_z(model, prop_enc, vis, prop, act):
    """vis (B, T, 196, 384) float32, prop (B, T, 4) normalized, act (B, T, 10) normalized -> z (B, T, 196, 404) (VWorldModel.encode, concat_dim 1, repeats 1)"""
    pe = prop_enc(prop)                                               # (B, T, 10)
    ae = model.action_encoder(act)                                    # (B, T, 10)
    n = vis.shape[2]
    pt = repeat(pe.unsqueeze(2), "b t 1 a -> b t f a", f=n)
    at = repeat(ae.unsqueeze(2), "b t 1 a -> b t f a", f=n)
    return torch.cat([vis, pt, at], dim=3)


def deq_predict(model, z):
    """VWorldModel.predict"""
    T = z.shape[1]
    out = model.predictor(rearrange(z, "b t p d -> b (t p) d"))
    return rearrange(out, "b (t p) d -> b t p d", t=T)


def deq_loss(model, prop_enc, vis, prop, act):
    """VWorldModel.forward's z_loss (num_hist 3, num_pred 1): visual + proprio channels of frames 1..3 predicted from frames 0..2; also the two parts"""
    z = deq_z(model, prop_enc, vis, prop, act)
    z_src, z_tgt = z[:, :P.HIST_DEQ], z[:, 1:]
    z_pred = deq_predict(model, z_src)
    mse = nn.functional.mse_loss
    a = P.ACT_EMB
    z_loss = mse(z_pred[..., :-a], z_tgt[..., :-a].detach())
    vis_loss = mse(z_pred[..., :-(P.PROP_EMB + a)], z_tgt[..., :-(P.PROP_EMB + a)].detach())
    prop_loss = mse(z_pred[..., -(P.PROP_EMB + a):-a], z_tgt[..., -(P.PROP_EMB + a):-a].detach())
    return z_loss, vis_loss, prop_loss
