"""Shared code of the action-OOD test (design results/lab/design/20261112_cloth_action_ood/design.md; Coder CA2, CA3, CA4). CPU, numpy (torch only to read metadata.pt).
No verdict is written here. Notation of the design (6 and 7):

  world displacement of a gripper ball in one step = SCALE (15) x the stored (executed) action. Ball 1 = red (action columns 0-2), ball 2 = blue (columns 4-6).
  model step = 5 env steps. A test pair (episode e, model step k = 2..12) has the action group of the env steps 5(k-1)..5k-1 and the frames 5(k-1) and 5k (13 frames per episode).
  d_b, d_r   world displacement of the blue / red ball over the 5 env steps of a pair;  |d| its length.
  A_b, A_r   the largest |d_b|, |d_r| the arm saw in training. Training windows are the windows of train.py's slicer: 55 windows per episode (start s = 0..54), the action group of a
             window is the env steps s..s+4, so the range is taken over ALL these windows ("windows", primary). The model steps of the test (start 5(k-1)) are only a part of them; the range over
             those alone ("aligned") is smaller and is written next to it.
  r_b, r_r   |d_b| / A_b, |d_r| / A_r;  r = max(r_b, r_r).
  box        per ball and axis the minimum and maximum position over all 65 frames of all training episodes of the arm (position = start + SCALE x cumulative action; start from
             cloth_env.ball_start(size) and the stored x0). A pair is "position out" when a ball is outside the box in frame 5(k-1) or 5k.
  groups     M-in: r_b <= 1 and position in;  M-hi: 0.6 < r_b <= 1 and position in;  M-out: r_b > 1 and position in;  Position-out: position out. For the cloth centre the same
             with r in place of r_b.
  s(G)       least-squares slope (with intercept) of Y_par on |X| over the pairs of G; gain(G) = sum Y_par / sum |X|;  X = c_real(k) - c_real(k-1), Y = c_one(k) - c_recon(k-1) (px),
             Y_par = Y . X / |X| (pairs with |X| = 0 are left out and counted).
"""
import hashlib
import json
import os
import sys
import types

import numpy as np

ROOT = os.environ["DINO_WORK"]
CLOTHSIM = f"{ROOT}/thread0/repro/cloth_sim"
MS = f"{ROOT}/results/lab/cloth_multisize"
OLD_DATA = os.environ.get("DATASET_DIR", os.environ["DINO_WORK"] + "/data") + "/cloth_sim"
NEW_DATA = os.environ.get("DATASET_DIR", os.environ["DINO_WORK"] + "/data") + "/cloth_sim_action_ood"
SLIM = f"{ROOT}/runs/cloth_size/slim/cloth_sim_slim.pt"
SCALE = 15.0
F = 5  # env steps per model step
KS = np.arange(2, 13)  # model steps of the pairs
RED, BLUE = 0, 1
MID4_SPLITS = ("a060_train", "a080_train", "a125_train", "a160_train")
MID4_RULE = "mod40=" + ".".join(str(i) for i in range(19))
CONDITIONS = {"m_out_min": 0.10, "position_out_max": 0.10}  # design 9.1, VA0 (since 2026-11-12 18:03:22 UTC: the share of clipped env steps is a value, not a condition)
CLIP_ATOL = 1e-9  # a stored (float32) step counts as clipped when it differs from the commanded one by more than this (a clipped step differs by more than 1e-6, float32 rounding by at most 1.2e-10)


def parse_counts(spec, default=100):
    """"ind_n1:100,ind_n3:200" -> {"ind_n1": 100, "ind_n3": 200}; a split that is not named has `default` (use .get(name, default))"""
    out = {}
    for item in [x for x in (spec or "").split(",") if x.strip()]:
        name, _, n = item.partition(":")
        assert n.strip().isdigit(), f"counts: {item!r}"
        out[name.strip()] = int(n)
    return out


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def cloth_modules():
    """actions, actions_ood, cloth_env of thread0 (pyflex is replaced by an empty module: only the pure python parts of cloth_env are used)"""
    sys.dont_write_bytecode = True
    sys.modules.setdefault("pyflex", types.ModuleType("pyflex"))
    if CLOTHSIM not in sys.path:
        sys.path.insert(0, CLOTHSIM)
    import actions
    import actions_ood
    import cloth_env
    return actions, actions_ood, cloth_env


def size_of_split(split):
    """ind_train -> ind, a125_n2_test -> a125"""
    return split.split("_")[0]


def load_split(root, split):
    """metadata.pt of a split -> dict: names, actions (n, 64, 8) float32, x0, seed, size, commanded (when stored)"""
    import torch
    meta = torch.load(os.path.join(root, split, "metadata.pt"), map_location="cpu", weights_only=True)
    out = {"split": split, "size": size_of_split(split), "names": [e["video_path"] for e in meta], "actions": np.stack([e["actions"].numpy() for e in meta]).astype(np.float32),
           "x0": np.array([e["x0"] for e in meta], float), "seed": np.array([e["seed"] for e in meta], np.int64)}
    if "commanded_actions" in meta[0]:
        out["commanded"] = np.asarray([e["commanded_actions"] for e in meta], np.float32)
    if "noise_scale" in meta[0]:
        out["noise_scale"] = float(meta[0]["noise_scale"])
    return out


def subset(d, idx):
    return {k: (v[idx] if isinstance(v, np.ndarray) else ([v[i] for i in idx] if isinstance(v, list) else v)) for k, v in d.items()}


def episode_number(name):
    import re
    return int(re.search(r"(\d+)", name.split("episode")[-1]).group(1))


def starts_of(cloth_env, size, x0):
    """(n, 2, 3) start position of the two ball centres (red, blue) for the episodes of one size"""
    y, zr, zb = cloth_env.ball_start(size)
    x0 = np.asarray(x0, float)
    return np.stack([np.stack([x0, np.full_like(x0, y), np.full_like(x0, zr)], -1), np.stack([x0, np.full_like(x0, y), np.full_like(x0, zb)], -1)], 1)


def steps_of(a):
    """(n, 64, 2, 3) float64 executed steps of the red and blue ball (action units)"""
    a = np.asarray(a)
    return np.stack([a[..., 0:3], a[..., 4:7]], -2).astype(np.float64)


def ball_paths(a, start):
    """(n, 65, 2, 3) ball centres in all 65 frames: start + SCALE x cumulative step"""
    c = np.cumsum(steps_of(a), axis=1) * SCALE
    return start[:, None] + np.concatenate([np.zeros_like(c[:, :1]), c], axis=1)


def aligned_disp(a):
    """(n, 12, 2, 3) world displacement of each ball over the model steps 1..12 (env steps 5(k-1)..5k-1)"""
    s = steps_of(a)[:, : 12 * F]
    return s.reshape(len(s), 12, F, 2, 3).sum(2) * SCALE


def window_disp(a):
    """(n, 55, 2, 3) world displacement over the action group (5 env steps) of every training window, start s = 0..54"""
    s = steps_of(a)
    c = np.concatenate([np.zeros_like(s[:, :1]), np.cumsum(s, axis=1)], axis=1)
    return (c[:, F: F + 55] - c[:, :55]) * SCALE


def arm_range(train):
    """training range of an arm. train: list of load_split dicts holding the training episodes only (size in each dict). -> dict with A (windows, primary) and A_aligned per ball
    [red, blue], box (2 balls, 3 axes, [min, max]) and the counts"""
    cloth_env = cloth_modules()[2]
    a_win, a_al, lo, hi, n = np.zeros(2), np.zeros(2), np.full((2, 3), np.inf), np.full((2, 3), -np.inf), 0
    for d in train:
        a_win = np.maximum(a_win, np.linalg.norm(window_disp(d["actions"]), axis=-1).max(axis=(0, 1)))
        a_al = np.maximum(a_al, np.linalg.norm(aligned_disp(d["actions"]), axis=-1).max(axis=(0, 1)))
        p = ball_paths(d["actions"], starts_of(cloth_env, d["size"], d["x0"]))
        lo, hi, n = np.minimum(lo, p.min(axis=(0, 1))), np.maximum(hi, p.max(axis=(0, 1))), n + len(d["actions"])
    return {"A": a_win, "A_aligned": a_al, "box": np.stack([lo, hi], -1), "n_episodes": n}


def clipped_pairs(a, commanded):
    """(n, 11) bool, (n, 11) bool: the pair (k = 2..12) has an env step among its five (5(k-1)..5k-1) in which the executed step of the blue ball (resp. of either ball) differs from the commanded step
    by more than CLIP_ATOL (columns 4-6 blue, 0-2 red of the stored action arrays)"""
    d = np.abs(np.asarray(a, np.float64) - np.asarray(commanded, np.float64))
    blue, red = (d[..., 4:7] > CLIP_ATOL).any(-1), (d[..., 0:3] > CLIP_ATOL).any(-1)  # (n, 64)
    grp = lambda m: m[:, F: 12 * F].reshape(len(m), 11, F).any(2)
    return grp(blue), grp(blue | red)


def pair_groups(a, x0, size, rng, use="A", commanded=None):
    """the pairs (e, k = 2..12) of the episodes with actions a (n, 64, 8): dict of (n, 11) arrays r_b, r_r, r, pos_out and the boolean group masks of the blue ball (b_*) and of the
    cloth centre (c_*, by r). rng: arm_range() dict; use: "A" (windows) or "A_aligned". With the commanded steps (n, 64, 8) the M-out pairs are split into clipped and unclipped pairs
    (b_out_clipped, b_out_unclipped: a blue step of the pair was changed by the limits or the sphere rule; c_out_clipped, c_out_unclipped: a step of either ball was)."""
    cloth_env = cloth_modules()[2]
    A = np.asarray(rng[use], float)
    nrm = np.linalg.norm(aligned_disp(a), axis=-1)[:, 1:]  # (n, 11, 2)
    r_r, r_b = nrm[..., RED] / A[RED], nrm[..., BLUE] / A[BLUE]
    r = np.maximum(r_r, r_b)
    pos = ball_paths(a, starts_of(cloth_env, size, x0))[:, ::F]  # (n, 13, 2, 3) frames 0, 5, ..., 60
    lo, hi = rng["box"][..., 0], rng["box"][..., 1]
    out = ((pos < lo) | (pos > hi)).any(axis=(-1, -2))  # (n, 13)
    pos_out = out[:, 1:12] | out[:, 2:13]  # frames 5(k-1) and 5k of the pair k = 2..12
    g = {"r_b": r_b, "r_r": r_r, "r": r, "pos_out": pos_out, "frame_out": out}
    for name, v in (("b", r_b), ("c", r)):
        g[f"{name}_in"] = (v <= 1) & ~pos_out
        g[f"{name}_hi"] = (v > 0.6) & (v <= 1) & ~pos_out
        g[f"{name}_out"] = (v > 1) & ~pos_out
    if commanded is not None:
        g["b_clipped"], g["any_clipped"] = clipped_pairs(a, commanded)
        g["b_out_clipped"], g["b_out_unclipped"] = g["b_out"] & g["b_clipped"], g["b_out"] & ~g["b_clipped"]
        g["c_out_clipped"], g["c_out_unclipped"] = g["c_out"] & g["any_clipped"], g["c_out"] & ~g["any_clipped"]
    return g


# ------------------------------------------------------------------ slopes ------------------------------------------------------------------------
def ls_slope(x, y):
    """slope of y on x with an intercept; NaN for fewer than 3 points or no spread in x"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3:
        return float("nan")
    xm, ym = x.mean(), y.mean()
    sxx = float(((x - xm) ** 2).sum())
    return float(((x - xm) * (y - ym)).sum() / sxx) if sxx > 0 else float("nan")


def pair_xy(real, recon, pred, row="model"):
    """X, Y (n, 11, 2) px and the mask of the pairs k = 2..12 that have every centre they need. real, recon, pred (n, 13, 2): the centres of the real frame, of its encoder -> decoder frame and of
    the one-step prediction (index = predicted step). row model: Y = pred(k) - recon(k-1); real: Y = X; recon: Y = recon(k) - recon(k-1); copy: Y = 0."""
    k = KS
    X = real[:, k] - real[:, k - 1]
    if row == "model":
        Y, need = pred[:, k] - recon[:, k - 1], (real[:, k], real[:, k - 1], pred[:, k], recon[:, k - 1])
    elif row == "real":
        Y, need = X, (real[:, k], real[:, k - 1])
    elif row == "recon":
        Y, need = recon[:, k] - recon[:, k - 1], (real[:, k], real[:, k - 1], recon[:, k], recon[:, k - 1])
    else:
        Y, need = np.zeros_like(X), (real[:, k], real[:, k - 1], recon[:, k - 1])
    m = np.ones(X.shape[:2], bool)
    for c in need:
        m &= np.isfinite(c).all(-1)
    return X, Y, m


def parallel(X, Y):
    """|X| and Y_par = Y . X / |X| of every pair (n, 11); |X| = 0 gives NaN in both"""
    xn = np.linalg.norm(X, axis=-1)
    with np.errstate(all="ignore"):
        yp = (Y * X).sum(-1) / xn
    return np.where(xn > 0, xn, np.nan), np.where(xn > 0, yp, np.nan)


def group_stats(xn, yp, mask):
    """slope, gain and count of the pairs in mask with a defined Y_par"""
    m = mask & np.isfinite(xn) & np.isfinite(yp)
    x, y = xn[m], yp[m]
    return {"n": int(m.sum()), "slope": ls_slope(x, y), "gain": float(y.sum() / x.sum()) if len(x) and x.sum() > 0 else float("nan")}


def _clean(o):
    """json-safe copy: numpy values to python, non-finite floats to None (jq cannot read NaN)"""
    if isinstance(o, dict):
        return {(k if isinstance(k, str) else str(k)): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def jdump(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(_clean(obj), f, indent=1)
    os.replace(tmp, path)
