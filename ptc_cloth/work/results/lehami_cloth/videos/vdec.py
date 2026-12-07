"""Measurement decoder for the LC cloth videos (measure.md 2.1: a decoder may draw the videos, it is not used for any verdict; Coder 2026-11-28). torch only, so
that the le-wm env (training) and the dino_wm env (rendering) both import it.
VDec: z (D) -> standardized with the training latents' mean and std (buffers) -> Linear -> 512 x 7 x 7 -> five blocks [ConvTranspose 4/2/1, GroupNorm(8), SiLU,
Conv 3, GroupNorm(8), SiLU] (512, 256, 128, 64, 32, 16 channels; 7 -> 224 px) -> Conv 3 -> sigmoid: an RGB frame in [0, 1] (B, 3, 224, 224).
to_u8: round(255 x) as uint8 (B, 224, 224, 3), the frames the cloth pixels are counted on.
"""
import torch
from torch import nn

CH = (512, 256, 128, 64, 32, 16)


class VDec(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.register_buffer("mu", torch.zeros(d))
        self.register_buffer("sd", torch.ones(d))
        self.fc = nn.Linear(d, CH[0] * 7 * 7)
        blocks = []
        for a, b in zip(CH[:-1], CH[1:]):
            blocks += [nn.ConvTranspose2d(a, b, 4, 2, 1), nn.GroupNorm(8, b), nn.SiLU(), nn.Conv2d(b, b, 3, 1, 1), nn.GroupNorm(8, b), nn.SiLU()]
        self.up = nn.Sequential(*blocks)
        self.out = nn.Conv2d(CH[-1], 3, 3, 1, 1)

    def set_norm(self, z):
        """z (N, D): the training latents"""
        z = torch.as_tensor(z, dtype=torch.float32)
        self.mu.copy_(z.mean(0))
        self.sd.copy_(z.std(0).clamp_min(1e-6))

    def forward(self, z):
        h = self.fc((z - self.mu) / self.sd).view(-1, CH[0], 7, 7)
        return torch.sigmoid(self.out(self.up(h)))


def to_u8(x):
    """(B, 3, H, W) in [0, 1] -> numpy uint8 (B, H, W, 3)"""
    return (x.clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()


@torch.no_grad()
def decode(dec, z, dev="cpu", bs=64):
    """numpy or tensor (N, D) -> uint8 (N, 224, 224, 3); NaN rows give black frames"""
    z = torch.as_tensor(z, dtype=torch.float32)
    out = []
    for s in range(0, len(z), bs):
        zz = z[s: s + bs].to(dev)
        bad = ~torch.isfinite(zz).all(1)
        y = dec(torch.nan_to_num(zz))
        y[bad] = 0
        out.append(to_u8(y))
    import numpy as np
    return np.concatenate(out) if out else np.zeros((0, 224, 224, 3), np.uint8)


def load(path, dev="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    dec = VDec(ck["d"])
    dec.load_state_dict(ck["state"], strict=True)
    return dec.to(dev).eval()
