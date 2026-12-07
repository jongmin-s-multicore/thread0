"""FT1: the model of the fixed context token design (results/lab/design/20261126_fixed_context_token/design.md 6.1-6.3; Coder 2026-11-27).

One module for both data sets (cloth_sim and PhyWorld parabola). DINO-WM with a one-frame window (num_hist 1, num_pred 1) and the DINOv2
patch tokens given (the frozen encoder runs outside: a token cache for cloth_sim, the GPU encoder for PhyWorld).

Predictor input per patch: [DINOv2 384 | proprio 10 | action 10 | token 64] = 468 channels. The first 404 are DINO-WM's concat_dim 1 layout
(models/visual_world_model.py VWorldModel.encode with num_proprio_repeat = num_action_repeat = 1); the token is the last 64.
  token arms     the token comes from ContextEncoder (6.2) over three real context frames, computed once per sample.
  no-token arms  the token is ConstToken: one learned 64-dim vector (initial values N(0, 0.02^2)), the same for every sample; there is no context encoder.
The predictor is models.vit.ViTPredictor (depth 6, heads 16, mlp 2048, dropout 0.1 from the data set's config) with num_frames 1 and width 468, the same
class and parameter count in the four arms.

Initial weights (V-init): torch.manual_seed(seed) right before build(), then the shared parts in the order of predictor_multi_lr.py's build()
(proprio encoder, action encoder, predictor), then the token module (ContextEncoder or ConstToken). The shared parts of the four arms of a seed are bit-equal.

Losses (6.3), on the channels [0, 394) (visual and proprio) as DINO-WM's z_loss (concat_dim 1: everything but the action channels), MSE mean:
  teacher forcing  real frame t (+ its action) and the token -> frame t+1.
  rollout K        from the real frame t0: K predictions, each fed back as the next input with the predicted visual and proprio channels, the action
                   channels of the real action of that step (as VWorldModel.replace_actions_from_z) and the token channels overwritten with the SAME token
                   (the output's token channels are dropped: they enter neither the loss nor the next input). The loss is the mean of the K step losses with
                   equal weights; the gradient flows through all steps; step 1 is the teacher-forcing term, no extra teacher-forcing term.

Building on the CPU: models/vit.py puts the attention mask on 'cuda' in Attention.__init__. On a CUDA device the predictor is built inside
torch.cuda.device(dev) as predictor_multi_lr.py does; on the CPU the mask is kept on the CPU (a mask of ones for one frame; the weights do not depend on it).
"""
import contextlib
import hashlib
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

VIS, PROP, ACT, TOK = 384, 10, 10, 64
Z = VIS + PROP + ACT          # 404: DINO-WM's width
LOSS_CH = VIS + PROP          # 394: the channels of z_loss
WIDTH = Z + TOK               # 468
N_PATCH = 196
N_CTX = 3


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


@contextlib.contextmanager
def _mask_device(dev):
    """models/vit.py Attention.__init__ does generate_mask_matrix(...).to('cuda'): build under the right CUDA device, or keep the mask on the CPU"""
    import models.vit as V
    dev = torch.device(dev)
    if dev.type == "cuda":
        with torch.cuda.device(dev):
            yield
        return
    orig = V.generate_mask_matrix

    class _Stay:
        def __init__(self, t):
            self.t = t

        def to(self, *a, **k):
            return self.t

    V.generate_mask_matrix = lambda n, w: _Stay(orig(n, w))
    try:
        yield
    finally:
        V.generate_mask_matrix = orig


class ConstToken(nn.Module):
    """the no-token arms: a learned constant in the token channels"""

    def __init__(self, dim=TOK, std=0.02):
        super().__init__()
        self.value = nn.Parameter(torch.randn(dim) * std)

    def forward(self, b):
        return self.value[None].expand(b, -1)


class ContextEncoder(nn.Module):
    """6.2: per frame, the 196 DINOv2 tokens -> linear 384->128 + learned position embedding -> attention pooling with one learned query (8 heads) -> 128;
    with the frame's action and proprio embeddings (10 each, the encoder's own linear maps) 148 -> linear -> 512 (+ a learned frame-position embedding);
    the three frames and one learned query token -> Transformer encoder (4 layers, 8 heads, width 512, FFN 1024) -> the query's output -> MLP -> 64."""

    def __init__(self, action_in, proprio_in=1, n_frames=N_CTX, dropout=0.1):
        super().__init__()
        self.proj = nn.Linear(VIS, 128)
        self.pos = nn.Parameter(torch.randn(1, N_PATCH, 128) * 0.02)
        self.pool_q = nn.Parameter(torch.randn(1, 1, 128) * 0.02)
        self.pool = nn.MultiheadAttention(128, 8, batch_first=True)
        self.act = nn.Linear(action_in, ACT)
        self.prop = nn.Linear(proprio_in, PROP)
        self.up = nn.Linear(128 + ACT + PROP, 512)
        self.frame_pos = nn.Parameter(torch.randn(1, n_frames, 512) * 0.02)
        self.query = nn.Parameter(torch.randn(1, 1, 512) * 0.02)
        layer = nn.TransformerEncoderLayer(512, 8, dim_feedforward=1024, dropout=dropout, activation="gelu", batch_first=True)
        self.tf = nn.TransformerEncoder(layer, 4, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Linear(512, 512), nn.GELU(), nn.Linear(512, TOK))

    def forward(self, vis, act, prop):
        """vis (b, 3, 196, 384), act (b, 3, action_in), prop (b, 3, proprio_in) -> (b, 64)"""
        b, n = vis.shape[:2]
        x = self.proj(vis.flatten(0, 1)) + self.pos                       # (b n, 196, 128)
        q = self.pool_q.expand(len(x), -1, -1)
        f, _ = self.pool(q, x, x, need_weights=False)                     # (b n, 1, 128)
        f = f.view(b, n, 128)
        e = self.up(torch.cat([f, self.act(act), self.prop(prop)], -1)) + self.frame_pos[:, :n]
        h = self.tf(torch.cat([self.query.expand(b, -1, -1), e], 1))
        return self.head(h[:, 0])


class FTModel(nn.Module):
    """the predictor, the action and proprio encoders and the token module of one arm"""

    def __init__(self, pe, ae, pr, tok, use_token, action_in):
        super().__init__()
        self.proprio_encoder, self.action_encoder, self.predictor, self.tok = pe, ae, pr, tok
        self.use_token, self.action_in = bool(use_token), int(action_in)

    # ---- inputs
    def embed(self, vis, act, prop=None):
        """vis (b, t, 196, 384), act (b, t, action_in) -> z (b, t, 196, 404) = [vis | proprio emb | action emb] (VWorldModel.encode, concat_dim 1)"""
        b, t, p = vis.shape[:3]
        if prop is None:
            prop = vis.new_zeros(b, t, 1)
        pe = self.proprio_encoder(prop)[:, :, None].expand(-1, -1, p, -1)
        ae = self.action_encoder(act)[:, :, None].expand(-1, -1, p, -1)
        return torch.cat([vis, pe, ae], -1)

    def act_channels(self, act):
        """act (b, action_in) -> the action channels (b, 196, 10) of one step (VWorldModel.replace_actions_from_z)"""
        return self.action_encoder(act[:, None])[:, 0, None].expand(-1, N_PATCH, -1)

    def token(self, b, ctx_vis=None, ctx_act=None, ctx_prop=None):
        """(b, 64): the context encoder's token (token arms; the context must be given) or the constant (no-token arms; the context is ignored)"""
        if not self.use_token:
            return self.tok(b)
        assert ctx_vis is not None and ctx_act is not None, "a token arm needs the context frames"
        if ctx_prop is None:
            ctx_prop = ctx_vis.new_zeros(*ctx_vis.shape[:2], 1)
        return self.tok(ctx_vis, ctx_act, ctx_prop)

    def step(self, z, tok):
        """z (b, 196, 404), tok (b, 64) -> the predictor output (b, 196, 468); the input's token channels are tok, every step"""
        x = torch.cat([z, tok[:, None].expand(-1, z.shape[1], -1)], -1)
        return self.predictor(x)

    # ---- losses
    def tf_loss(self, vis, act, tok):
        """teacher forcing: vis (b, 2, 196, 384), act (b, 2, action_in) -> (z_loss, z_visual_loss)"""
        z = self.embed(vis, act)
        pred = self.step(z[:, 0], tok)
        tgt = z[:, 1].detach()
        return F.mse_loss(pred[..., :LOSS_CH], tgt[..., :LOSS_CH]), F.mse_loss(pred[..., :VIS], tgt[..., :VIS])

    def rollout_loss(self, vis, act, tok, K):
        """rollout loss: vis (b, K+1, 196, 384) real frames t0..t0+K, act (b, K+1, action_in) (the last group is not used: its channels are outside the loss)
        -> (mean z_loss over the K steps, mean z_visual_loss, the K step z_losses detached)"""
        assert vis.shape[1] == K + 1, (vis.shape, K)
        z = self.embed(vis, act)
        cur, losses, vlosses = z[:, 0], [], []
        for k in range(1, K + 1):
            pred = self.step(cur, tok)
            tgt = z[:, k].detach()
            losses.append(F.mse_loss(pred[..., :LOSS_CH], tgt[..., :LOSS_CH]))
            vlosses.append(F.mse_loss(pred[..., :VIS], tgt[..., :VIS]))
            if k < K:
                cur = torch.cat([pred[..., :LOSS_CH], z[:, k, :, LOSS_CH:Z]], -1)
        L = torch.stack(losses)
        return L.mean(), torch.stack(vlosses).mean(), L.detach()

    # ---- evaluation
    @torch.no_grad()
    def rollout(self, vis0, acts, tok, prop0=None):
        """vis0 (b, 196, 384) the real start frame, acts (b, n, action_in) the actions of the steps 0..n-1, tok (b, 64)
        -> the predicted [visual | proprio] channels of the steps 1..n, (b, n, 196, 394)"""
        cur = self.embed(vis0[:, None], acts[:, :1], None if prop0 is None else prop0[:, None])[:, 0]
        out = []
        for k in range(1, acts.shape[1] + 1):
            pred = self.step(cur, tok)
            out.append(pred[..., :LOSS_CH])
            if k < acts.shape[1]:
                cur = torch.cat([pred[..., :LOSS_CH], self.act_channels(acts[:, k])], -1)
        return torch.stack(out, 1)

    @torch.no_grad()
    def one_step(self, vis, act, tok):
        """vis (b, 196, 384) real frames, act (b, action_in), tok (b, 64) -> the predicted visual channels of the next frame (b, 196, 384)"""
        return self.step(self.embed(vis[:, None], act[:, None])[:, 0], tok)[..., :VIS]

    # ---- weights
    def weights(self):
        return {"predictor": self.predictor.state_dict(), "action_encoder": self.action_encoder.state_dict(), "proprio_encoder": self.proprio_encoder.state_dict(),
                "token_module": self.tok.state_dict(), "use_token": self.use_token, "action_in": self.action_in}

    def load_weights(self, w):
        assert bool(w["use_token"]) == self.use_token, "the weights are of the other kind of arm (token / no token)"
        for m, k in ((self.predictor, "predictor"), (self.action_encoder, "action_encoder"), (self.proprio_encoder, "proprio_encoder"), (self.tok, "token_module")):
            m.load_state_dict(w[k])


def build(pred_cfg, action_in, use_token, dev, proprio_in=1, ctx_dropout=0.1):
    """the model of one arm, weights built on the CPU in the fixed order (V-init), then moved to dev. pred_cfg: the data set's predictor config
    (depth, heads, mlp_dim, dropout, emb_dropout, pool; _target_ is ignored). The caller sets torch.manual_seed(seed) right before."""
    from models.proprio import ProprioceptiveEmbedding
    from models.vit import ViTPredictor
    kw = {k: pred_cfg[k] for k in ("depth", "heads", "mlp_dim", "dropout", "emb_dropout", "pool") if k in pred_cfg}
    with _mask_device(dev):
        pe = ProprioceptiveEmbedding(num_frames=1, tubelet_size=1, in_chans=proprio_in, emb_dim=PROP, use_3d_pos=False)
        ae = ProprioceptiveEmbedding(num_frames=1, tubelet_size=1, in_chans=action_in, emb_dim=ACT, use_3d_pos=False)
        pr = ViTPredictor(num_patches=N_PATCH, num_frames=1, dim=WIDTH, **kw)
    tok = ContextEncoder(action_in, proprio_in, dropout=ctx_dropout) if use_token else ConstToken()
    return FTModel(pe, ae, pr, tok, use_token, action_in).to(dev)


def code_record(repo):
    """sha256 of the model code that a run uses (this file and the repository's models/vit.py and models/proprio.py)"""
    return {"ft_model.py": sha256_of(os.path.abspath(__file__)), "models/vit.py": sha256_of(os.path.join(repo, "models", "vit.py")),
            "models/proprio.py": sha256_of(os.path.join(repo, "models", "proprio.py"))}


ARMS = {  # arm -> (data, token, loss)
    "C0": ("cloth", False, "tf"), "C1": ("cloth", True, "tf"), "C2": ("cloth", True, "rollout"), "C3": ("cloth", False, "rollout"),
    "P0": ("phyworld", False, "tf"), "P1": ("phyworld", True, "tf"), "P2": ("phyworld", True, "rollout"), "P3": ("phyworld", False, "rollout"),
}
