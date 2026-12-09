"""Output parameterizations of the predictor, for the study of how far predictions are pulled back to the training data.

Every variant wraps the same ViTPredictor (models/vit.py) and has its call signature: (b, T*N, d) -> (b, T*N, d),
where the output tokens of frame t are the prediction of frame t+1.

  abs        the ViTPredictor itself: it outputs the next frame's tokens (DINO-WM as published).
  delta      x + head(vit(x)) with head initialized to zero: the identity at the start, the network learns the change in place.
  transport  P x + head(vit(x)): P is a (b, N, N) soft transport per frame inside a (2R+1)^2 window of the patch grid,
             from queries and keys of vit(x) plus a learned bias per offset that starts at the identity. With Sinkhorn
             normalization P is (nearly) doubly stochastic: every source token is used once in total, so content is moved,
             not copied or removed. head starts at zero, so the start is (almost) the identity.
  transport_pen  transport, trained with an extra loss lam * mean(head(vit(x))^2) (repro/colab/predictor_variants.py --tp_penalty)
             so that changes are made by moving tokens where possible.

Two variants replace the ViT instead of wrapping it. They keep the ViT's block layout (pre-LayerNorm residual blocks, depth,
MLP width, dropout, final LayerNorm, absolute output like abs); attention is replaced by a mixing of the patch grid, and there
is no positional embedding. They take one frame (num_hist 1).

  fno        the mixing is an FNO spectral convolution (Li et al. 2021) between a down (dim -> width) and an up (width -> dim)
             projection: rfft2 of the 14 x 14 grid, a learned complex width x width matrix for each kept mode
             (|k_y| < modes, 0 <= k_x < modes; modes 7 keeps every mode but the Nyquist one), irfft2.
  conv       the same network with a kernel x kernel convolution instead of the spectral one: local mixing only.

Both mixings are circular convolutions of the grid (conv uses circular padding), so these predictors commute with shifts of
the patch grid. The DINOv2 tokens they read still carry the encoder's own position embedding.

build(variant, vit, dim, **kw) returns the module; abs returns vit unchanged so its state dict is the original layout.
"""
import torch
import torch.nn as nn

from models.vit import FeedForward

VARIANTS = ("abs", "delta", "transport", "transport_pen", "fno", "conv")


def zero_linear(dim):
    head = nn.Linear(dim, dim)
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    return head


class DeltaPredictor(nn.Module):
    def __init__(self, vit, dim):
        super().__init__()
        self.vit = vit
        self.head = zero_linear(dim)

    def forward(self, x):
        return x + self.head(self.vit(x))


class TransportPredictor(nn.Module):
    def __init__(self, vit, dim, grid=14, radius=3, dk=64, sinkhorn=8, self_bias=8.0):
        super().__init__()
        self.vit, self.grid, self.radius, self.sinkhorn = vit, grid, radius, sinkhorn
        self.q = nn.Linear(dim, dk, bias=False)
        self.k = nn.Linear(dim, dk, bias=False)
        nn.init.normal_(self.q.weight, std=0.02)
        nn.init.normal_(self.k.weight, std=0.02)
        w = 2 * radius + 1
        rel = torch.zeros(w, w)
        rel[radius, radius] = self_bias  # softmax weight ~0.98 on the same patch at the start
        self.rel = nn.Parameter(rel)
        self.head = zero_linear(dim)
        self.scale = dk ** -0.5
        ys, xs = torch.meshgrid(torch.arange(grid), torch.arange(grid), indexing="ij")
        ys, xs = ys.flatten(), xs.flatten()
        dy, dx = ys[None, :] - ys[:, None], xs[None, :] - xs[:, None]  # [target q, source p] = offset of p from q
        self.register_buffer("inside", (dy.abs() <= radius) & (dx.abs() <= radius), persistent=False)
        self.register_buffer("rel_idx", (dy.clamp(-radius, radius) + radius) * w + dx.clamp(-radius, radius) + radius, persistent=False)
        self.stats_log = None  # set to a list to collect, in eval mode, [share of P on the same patch, mean (Px - x)^2, mean r^2] per call
        self.pen = None  # mean r^2 of the last training forward (for the transport_pen loss)

    def plan(self, h):
        """h (b, N, dim) -> P (b, N, N), rows = target patches, columns = source patches"""
        logits = torch.einsum("bqc,bpc->bqp", self.q(h), self.k(h)) * self.scale + self.rel.flatten()[self.rel_idx]
        logits = logits.masked_fill(~self.inside, float("-inf"))
        for _ in range(self.sinkhorn):
            logits = logits - torch.logsumexp(logits, dim=1, keepdim=True)  # every source distributes a total of 1
            logits = logits - torch.logsumexp(logits, dim=2, keepdim=True)  # every target is a convex combination
        if not self.sinkhorn:
            logits = logits.log_softmax(-1)
        return logits.exp()

    def forward(self, x):
        b, n, d = x.shape
        N = self.grid ** 2
        h = self.vit(x)
        out, pen = [], 0.0
        for t in range(n // N):
            xs, hs = x[:, t * N : (t + 1) * N], h[:, t * N : (t + 1) * N]
            P = self.plan(hs)
            moved = torch.bmm(P, xs)
            r = self.head(hs)
            out.append(moved + r)
            pen = pen + r.pow(2).mean() / (n // N)
            if not self.training and isinstance(self.stats_log, list):
                self.stats_log.append(torch.stack([P.diagonal(dim1=1, dim2=2).mean(), (moved - xs).pow(2).mean(), r.pow(2).mean()]).detach())
        self.pen = pen if self.training else None
        return torch.cat(out, 1)


class SpectralConv(nn.Module):
    """(b, g, g, c) -> (b, g, g, c): rfft2 over the grid, the modes |k_y| < modes, 0 <= k_x < modes each multiplied by its own
    complex c x c matrix, the other modes set to zero, irfft2"""
    def __init__(self, c, grid, modes):
        super().__init__()
        assert modes <= grid // 2, (modes, grid)
        self.grid, self.kx = grid, modes
        self.register_buffer("ky", torch.cat([torch.arange(modes), torch.arange(grid - modes + 1, grid)]), persistent=False)
        self.w = nn.Parameter(torch.randn(2 * modes - 1, modes, c, c, 2) * (6 * c) ** -0.5)  # E|w|^2 = 1/(3c), as nn.Linear's init

    def forward(self, h):
        X = torch.fft.rfft2(h, dim=(1, 2), norm="ortho")[:, self.ky, : self.kx]
        Y = torch.einsum("bxyi,xyio->bxyo", X, torch.view_as_complex(self.w))
        out = torch.zeros(h.shape[0], self.grid, self.grid // 2 + 1, Y.shape[-1], dtype=Y.dtype, device=h.device)
        out[:, self.ky, : self.kx] = Y
        return torch.fft.irfft2(out, s=(self.grid, self.grid), dim=(1, 2), norm="ortho")


class LocalConv(nn.Module):
    """(b, g, g, c) -> (b, g, g, c): kernel x kernel convolution with circular padding, written as one matmul over the shifted
    copies so that it runs in float32 like the rest (cuDNN convolutions may use TF32). No bias, as SpectralConv."""
    def __init__(self, c, kernel):
        super().__init__()
        r = kernel // 2
        self.shifts = [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1)]
        self.lin = nn.Linear(kernel * kernel * c, c, bias=False)

    def forward(self, h):
        return self.lin(torch.cat([torch.roll(h, s, dims=(1, 2)) for s in self.shifts], -1))


class OperatorBlock(nn.Module):
    """x + up(mix(down(LN x))), then x + FeedForward(x): a ViT block (models/vit.py) with the attention replaced by mix"""
    def __init__(self, dim, mlp_dim, width, mix, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.down, self.mix, self.up = nn.Linear(dim, width), mix, nn.Linear(width, dim)
        self.drop = nn.Dropout(dropout)
        self.ff = FeedForward(dim, mlp_dim, dropout)

    def forward(self, x, g):
        b, n, _ = x.shape
        h = self.mix(self.down(self.norm(x)).reshape(b, g, g, -1)).reshape(b, n, -1)
        x = x + self.drop(self.up(h))
        return x + self.ff(x)


class OperatorPredictor(nn.Module):
    def __init__(self, dim, op="fno", grid=14, depth=6, mlp_dim=2048, dropout=0.1, width=96, modes=7, kernel=3):
        super().__init__()
        self.grid = grid
        mix = (lambda: SpectralConv(width, grid, modes)) if op == "fno" else (lambda: LocalConv(width, kernel))
        self.blocks = nn.ModuleList([OperatorBlock(dim, mlp_dim, width, mix(), dropout) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        assert x.shape[1] == self.grid ** 2, "operator predictors take one frame (num_hist 1)"
        for blk in self.blocks:
            x = blk(x, self.grid)
        return self.norm(x)


def build(variant, vit, dim, **kw):
    if variant == "abs":
        return vit
    if variant == "delta":
        return DeltaPredictor(vit, dim)
    if variant in ("transport", "transport_pen"):
        return TransportPredictor(vit, dim, **kw)
    if variant in ("fno", "conv"):
        return OperatorPredictor(dim, op=variant, **kw)  # the ViT is not used
    raise ValueError(variant)
