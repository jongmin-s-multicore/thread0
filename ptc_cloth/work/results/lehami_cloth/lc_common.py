"""LC shared definitions (notes/lehami.md "## LC"; results/lab/design/20261128_lehami_cloth_measure/measure.md, sha256 43fd3bb025fd25b2 after the 08:05:39Z change
that fits a probe pair per run-checkpoint; Coder 2026-11-28). numpy and torch only: imported by lc_prep.py (dino_wm env), lc_eval.py (le-wm env) and
lc_analyze.py (CPU).

Time: the size test's step k is raw frame 5k (k = 0..12), RAW5 = [0, 5, ..., 60]; episodes have 65 raw frames (0..64) and 64 actions.
Sets (100 episodes each, the first 100 of the split, as the size test's parts): see SETS. A set is "<cond>/<size>"; cond nine = the nine in-range test
  sets (gate), ln1 = the small out-of-range sets, bn1 = the small side's end size a026, pr350 / pr420 = the large K sets and their 2.48x pairs.
Probe fitting (measure.md 2.2): in-range = the first 100 episodes of every size of the all9 training list, the 13 raw-5k frames, with the frames shifted by
  SHIFTS4 (the four 16-pixel shifts); out of range = the sets of OOR_FIT (their 13 raw-5k frames and the four shifts) split by the episode number's parity:
  probe_0 = in-range + odd-numbered, probe_1 = in-range + even-numbered; episode i of any test set is read by probe_(i mod 2) (no episode is read by the
  probe its frames fitted; the pair sets share the numbers).
shift(): cloth_size_shift_eval_neg.shift (rows then columns, the emptied lines repeat the nearest content line), copied here so the le-wm env needs no
  thread0 import; tests/test_lc.py checks it against the original, tensor for tensor.
ridge: standardized z (mean and population std of the fitting rows; a dim with std 0 is left at 0), intercept, alpha 1 on the sum of squares (the
  closed form of sklearn's Ridge(alpha=1)); target a = ln(px), rows with px < 6 left out.
"""
import re

import numpy as np

DATA = "/data/dinowm/data"
RAW5 = list(range(0, 65, 5))
T_RAW = 65
NINE = ("a026", "a040", "a060", "a080", "ind", "a125", "a160", "a200", "a248")
SETS = {**{f"nine/{s}": (f"{DATA}/cloth_sim", f"{s}_test") for s in NINE},
        **{f"ln1/{s}": (f"{DATA}/cloth_sim_ladder", f"{s}_test_n1") for s in ("a020", "a015", "a010")},
        "bn1/a026": (f"{DATA}/cloth_sim_ladder", "a026_test_n1"),
        "pr350/a350": (f"{DATA}/cloth_sim_pairs/sets/p350", "a350_pair_n1"), "pr350/a248": (f"{DATA}/cloth_sim_pairs/sets/p350", "a248_pair_n1"),
        "pr420/a420": (f"{DATA}/cloth_sim_pairs_42/sets/p420", "a420_pair_n1"), "pr420/a248": (f"{DATA}/cloth_sim_pairs_42/sets/p420", "a248_pair_n1")}
OOR_FIT = ("ln1/a020", "ln1/a015", "ln1/a010", "pr350/a350", "pr350/a248", "pr420/a420", "pr420/a248")
SHIFTS4 = ((0, -16), (0, 16), (-16, 0), (16, 0))
VPOS = ((0, -8), (0, -16))          # V-pos: the 0.10x frames moved up 8 and 16 pixels
VPOS_SET = "ln1/a010"
N_EPS = 100
FIT_PER_SIZE = 100
MIN_PX = 6
ACTION_DIMS = [0, 1, 2, 4, 5, 6]


def ep_number(name):
    return int(re.search(r"(\d+)\.mp4$", str(name)).group(1))


def shift_axis(x, d, axis):
    """x (..., H, W) torch tensor: content moved by d along axis (-1 = columns, -2 = rows); positive = right / down, negative = left / up; the emptied
    lines repeat the nearest content line (cloth_size_shift_eval_neg.shift_axis)"""
    import torch
    if d == 0:
        return x.clone()
    L = x.shape[axis]
    out = torch.empty_like(x)
    sl = lambda a, b: (slice(None),) * (x.dim() + axis) + (slice(a, b),)
    if d > 0:
        out[sl(d, L)] = x[sl(0, L - d)]
        out[sl(0, d)] = out[sl(d, d + 1)]
    else:
        e = -d
        out[sl(0, L - e)] = x[sl(e, L)]
        out[sl(L - e, L)] = out[sl(L - e - 1, L - e)]
    return out


def shift(x, dx, dy):
    """x (..., C, H, W): content moved dx right (left when negative) and dy down (up when negative); rows first, then columns"""
    if dx == 0 and dy == 0:
        return x.clone()
    return shift_axis(shift_axis(x, dy, -2), dx, -1)


def shift_u8(frames, dx, dy):
    """numpy uint8 (n, H, W, 3) -> the same shift on the image plane (the shift is pointwise in the values, so shifting the uint8 frame equals shifting the
    [-1, 1] frame and converting)"""
    import torch
    t = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2)
    return shift(t, dx, dy).permute(0, 2, 3, 1).contiguous().numpy()


class Ridge:
    """standardized ridge with an intercept, alpha on the sum of squares"""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        X, y = np.asarray(X, np.float64), np.asarray(y, np.float64)
        self.mu, sd = X.mean(0), X.std(0)
        self.sd = np.where(sd > 0, sd, 1.0)
        Z = (X - self.mu) / self.sd
        Z[:, sd == 0] = 0.0
        self.zero = sd == 0
        self.b0 = y.mean()
        zm = Z.mean(0)
        Zc = Z - zm
        A = Zc.T @ Zc + self.alpha * np.eye(Z.shape[1])
        self.w = np.linalg.solve(A, Zc.T @ (y - self.b0))
        self.b0 = self.b0 - zm @ self.w
        self.n = len(y)
        return self

    def predict(self, X):
        Z = (np.asarray(X, np.float64) - self.mu) / self.sd
        Z[..., self.zero] = 0.0
        return Z @ self.w + self.b0


def fit_rows(z, px):
    """flatten latents (..., D) and counts (...) to (rows, D), (rows,) keeping px >= 6"""
    z = np.asarray(z, np.float64).reshape(-1, np.asarray(z).shape[-1])
    px = np.asarray(px, np.float64).reshape(-1)
    keep = np.isfinite(px) & (px >= MIN_PX) & np.isfinite(z).all(1)
    return z[keep], np.log(px[keep])
