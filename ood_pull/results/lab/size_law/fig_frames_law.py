"""Frames figure of the size conservation law test: Real, Enc->Dec and Rollout frames of one cloth size.

Purpose
  Show frames of one cloth size (a rung such as a010 or a500) for a few episodes and model steps. A second size, for
  example a026 as the in-range reference, can be added as a block under the first. The reader sees whether the model
  keeps the size of the cloth. The Enc->Dec row is the decoder's picture of the real frame. The Rollout row is the
  prediction of the model.

Request
  Design results/lab/design/20261119_size_conservation_law/design.md, section 7 "Measurements", last line, figure (3):
  "the farthest rung's Real, Enc->Dec and all9 rollout, a few frames". Coder, 2026-11-20.

Definitions
  Model step k = 0..12 is video frame 5 k (frameskip 5, 13 model frames).
  A shown frame is the 224 x 224 RGB uint8 image that objects() of cloth_size_eval2.py measures, made by to_u8() of
  cloth_size_eval.py. Rows from top to bottom:
    Real      the video frames 0, 5, ..., 60 after the dataset transform (class Episode of eval_acwm_phys.py)
    Enc->Dec  the same frames through encode_obs and decode_obs of the model
    Rollout   the prediction from the first real frame with all 60 actions (rollout, then decode_obs)
  compute_episode() does what cloth_size_eval3.py does for --start_step 0, in the same order. So the cloth pixel counts of
  the shown frames are the values that the evaluation stores in px/real, px/recon and px/<label> for the same model,
  epoch, split, episode and step. The json lists them for every shown frame and for all 13 steps.
  Layout: the columns are the chosen steps, the episodes are blocks side by side and the sizes are blocks stacked. The
  frames are butted. A grey line of one pixel separates the blocks. Step numbers stand above the first row. When two or
  more sizes are drawn, the area ratio of each size (a010 is 0.10) stands at the left. The PNG holds every frame pixel
  for pixel: one frame pixel is one PNG pixel, 300 dpi. The text is Computer Modern (cmr10, mathtext cm) as in the lab figures.

Reads and writes
  Reads the data root (<root>/<split>/metadata.pt and the mp4 files), the action statistics split of the model's own
  config (<dataset path>/ind_train/metadata.pt, as cloth_size_eval3.py does), hydra.yaml and the checkpoint in
  $DINO_TRAIN/outputs/<model>, the DINOv2 code and weights of the torch hub cache (the frozen encoder is not in the
  checkpoint), and the evaluation code. Writes the PNG and the json, each to a temporary name that is moved into place
  at the end. The folders of --out and --json are made when they are missing. Nothing else is written.

Checks (the results are in the json, "checks")
  1. The pixel counts of the json equal the evaluation arrays. This is compared outside the script with an evaluation
     file of the same model, epoch, split, episodes and device (px/real, px/recon, px/<label>).
  2. After saving, the PNG is opened again and every shown frame is compared with its uint8 array (must be equal).
  3. The sha256 of cloth_size_eval3.py is compared with the one this script was written for (a notice, not an error).
  Two runs with the same arguments on the same device give the same PNG bytes and the same json except "made_utc".

Usage (cwd = repo root, DINO-WM environment, as for cloth_size_eval3.py)
  cd $DINO_WORK/thread0 && source repro/env.sh
  python $DINO_WORK/results/lab/size_law/fig_frames_law.py --model train_cloth_sim_h1f5_all9_s1 --epoch 30 \
      --size a010 --also_sizes a026 --episodes 0,1 --steps 0,4,8,12 --device cuda --out <folder>/fig_frames_a010.png
  CPU check on the old data (the GPUs stay free):
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 python fig_frames_law.py --model train_cloth_sim_h1f5 --epoch 15 \
      --root $DATASET_DIR/cloth_sim --split_fmt '{size}_test' --size a026 --device cpu --out <folder>/dev.png
  --root       data root (default $DATASET_DIR/cloth_sim_ladder)
  --split_fmt  split folder of a size, {size} inside (default {size}_test_n1)
  --episodes   episode numbers, the index in the metadata of the split, the same for every size (default 0,1)
  --steps      model steps 0..12, increasing (default 0,4,8,12)
  --also_sizes extra sizes, each in its own block under the first one
  --json       json path (default: the PNG name with .json)
  Exit code 0 when the files are written, 2 for a wrong argument or a missing input (one line on stderr).
  DINO_TRAIN must be set. With --device cpu the GPUs are hidden. OMP_NUM_THREADS defaults to 4.
"""
import sys

sys.dont_write_bytecode = True  # the repo folders have their own __pycache__ and nothing is written there

import argparse
import hashlib
import json
import math
import os
import platform
import re
import time
import types
import warnings

SCRIPT = os.path.abspath(__file__)
DEFAULT_ROOT = os.environ.get("DATASET_DIR", os.environ["DINO_WORK"] + "/data") + "/cloth_sim_ladder"
EVAL3_SHA256_PREFIX = "0ef5d08a8ec7"  # cloth_size_eval3.py as checked in L0 (README_eval.md, chain step e3a)
N_STEPS = 13  # model steps 0..12
KINDS = (("real", "Real"), ("recon", "Enc\u2192Dec"), ("rollout", "Rollout"))  # row key, row label
FRAME = 224  # side of a shown frame in pixels
DPI = 300
SEP = 1  # width of the grey line between blocks, in pixels
SEP_RGB = (138, 138, 138)
INK = "#222222"
FONT_PT = 7
PAD_OUT, GAP_SIZE, GAP_ROW, TOP_PAD, NUM_GAP, RIGHT_PAD, BOTTOM_PAD = 8, 10, 8, 5, 7, 3, 3  # pixels around the labels
EVAL_FILES = ("repro/eval/cloth_size_eval3.py", "repro/eval/cloth_size_eval.py", "repro/eval/cloth_size_eval2.py",
              "repro/eval/eval_acwm_phys.py", "repro/eval/eval_acwm_phys_quant.py", "datasets/acwm_phys_dset.py",
              "datasets/img_transforms.py", "models/visual_world_model.py", "models/dino.py", "models/vit.py",
              "models/vqvae.py", "models/proprio.py")  # the code that makes the frames, hashed into the json
_TEXT = {"\u2192": r"${\to}$", "\u2013": "$-$", "\u2212": "$-$", "\u00d7": r"$\times$"}  # characters that cmr10 lacks


class UsageError(Exception):
    """a wrong argument or a missing input: one line on stderr, exit code 2"""


class OneLineParser(argparse.ArgumentParser):
    def error(self, message):
        raise UsageError(message)


def T(s):
    """text for matplotlib: the characters that cmr10 lacks (arrow, en dash, minus, times) become mathtext"""
    for k, v in _TEXT.items():
        s = s.replace(k, v)
    return s


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def int_list(text, name, lo=None, hi=None, increasing=False):
    parts = [t.strip() for t in text.split(",")]
    if not text.strip() or any(not re.fullmatch(r"-?\d+", t) for t in parts):
        raise UsageError(f"{name} must be a comma list of integers, got '{text}'")
    vals = [int(t) for t in parts]
    for v in vals:
        if (lo is not None and v < lo) or (hi is not None and v > hi):
            raise UsageError(f"{name}: {v} is out of range ({lo} or more)" if hi is None else f"{name}: {v} is out of range {lo}..{hi}")
    if len(set(vals)) != len(vals):
        raise UsageError(f"{name} has a repeated value: '{text}'")
    if increasing and vals != sorted(vals):
        raise UsageError(f"{name} must be increasing, got '{text}'")
    return vals


def size_list(text, name):
    names = [t.strip() for t in text.split(",") if t.strip()]
    for s in names:
        if not re.fullmatch(r"[A-Za-z0-9_]+", s):
            raise UsageError(f"{name}: '{s}' is not a size code such as a010 or ind")
    return names


def parse_args(argv):
    ap = OneLineParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="model folder name in $DINO_TRAIN/outputs, e.g. train_cloth_sim_h1f5_all9_s1")
    ap.add_argument("--epoch", type=int, required=True, help="checkpoint epoch (model_<epoch>.pth)")
    ap.add_argument("--root", default=DEFAULT_ROOT, help="data root (default %(default)s)")
    ap.add_argument("--split_fmt", default="{size}_test_n1", help="split folder of a size (default %(default)s)")
    ap.add_argument("--size", required=True, help="size code, e.g. a010 or a500")
    ap.add_argument("--episodes", default="0,1", help="episode numbers (default %(default)s)")
    ap.add_argument("--steps", default="0,4,8,12", help="model steps 0..12 (default %(default)s)")
    ap.add_argument("--device", default="cpu", help="cpu or cuda (default %(default)s)")
    ap.add_argument("--out", required=True, help="PNG path")
    ap.add_argument("--json", default=None, help="json path (default: next to the PNG)")
    ap.add_argument("--also_sizes", default="", help="extra sizes, each in its own block (e.g. a026, the in-range reference)")
    a = ap.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_.\-]+", a.model) or a.model in (".", ".."):
        raise UsageError(f"--model must be a folder name in $DINO_TRAIN/outputs, got '{a.model}'")
    if a.epoch < 0:
        raise UsageError(f"--epoch must not be negative, got {a.epoch}")
    if not re.fullmatch(r"cpu|cuda(:\d+)?", a.device):
        raise UsageError(f"--device must be cpu or cuda, got '{a.device}'")
    a.steps = int_list(a.steps, "--steps", 0, N_STEPS - 1, increasing=True)
    a.episodes = int_list(a.episodes, "--episodes", 0)
    sizes = size_list(a.size, "--size")
    if len(sizes) != 1:
        raise UsageError(f"--size takes one size code, got '{a.size}'")
    a.sizes = sizes + size_list(a.also_sizes, "--also_sizes")
    if len(set(a.sizes)) != len(a.sizes):
        raise UsageError(f"a size is listed twice: {','.join(a.sizes)}")
    if "{size}" not in a.split_fmt:
        raise UsageError(f"--split_fmt must contain {{size}}, got '{a.split_fmt}'")
    try:
        a.split_of = {s: a.split_fmt.format(size=s) for s in a.sizes}
    except (KeyError, IndexError, ValueError) as e:
        raise UsageError(f"--split_fmt must be a format with {{size}} only, got '{a.split_fmt}' ({type(e).__name__})")
    if not a.out.endswith(".png"):
        raise UsageError(f"--out must end with .png, got '{a.out}'")
    a.out = os.path.abspath(a.out)
    a.json = os.path.abspath(a.json) if a.json else a.out[: -len(".png")] + ".json"
    if not a.json.endswith(".json"):
        raise UsageError(f"--json must end with .json, got '{a.json}'")
    a.root = os.path.abspath(a.root)
    return a


def find_repo():
    """the repo root: the working directory as in cloth_size_eval3.py, else THREAD0 (set by repro/env.sh)"""
    for cand in (os.getcwd(), os.environ.get("THREAD0", "")):
        if cand and os.path.isfile(os.path.join(cand, "repro", "eval", "cloth_size_eval3.py")):
            return os.path.abspath(cand)
    raise UsageError("run it in the repo root (the folder with repro/eval/cloth_size_eval3.py), after source repro/env.sh")


def check_inputs(a):
    """the checkpoint and the data splits must exist: errors before anything heavy is imported"""
    train = os.environ.get("DINO_TRAIN")
    if not train:
        raise UsageError("DINO_TRAIN is not set (source repro/env.sh in the repo root)")
    a.model_dir = os.path.join(train, "outputs", a.model)
    a.ckpt = os.path.join(a.model_dir, "checkpoints", f"model_{a.epoch}.pth")
    if not os.path.isfile(a.ckpt):
        raise UsageError(f"checkpoint not found: {a.ckpt}")
    if not os.path.isfile(os.path.join(a.model_dir, "hydra.yaml")):
        raise UsageError(f"hydra.yaml not found: {os.path.join(a.model_dir, 'hydra.yaml')}")
    if not os.path.isdir(a.root):
        raise UsageError(f"data root not found: {a.root}")
    for s in a.sizes:
        if not os.path.isfile(os.path.join(a.root, a.split_of[s], "metadata.pt")):
            raise UsageError(f"unknown size {s}: split folder {os.path.join(a.root, a.split_of[s])} has no metadata.pt")


def check_with_torch(a):
    """The device must exist and the episode numbers must exist in every split (the count is read from metadata.pt as
    ACWMPhysDataset reads it). Only torch is imported here, so a failure prints one line and nothing else."""
    import torch

    if a.device.startswith("cuda") and not torch.cuda.is_available():
        raise UsageError(f"--device {a.device}: CUDA is not available")
    for size in a.sizes:
        n = len(torch.load(os.path.join(a.root, a.split_of[size], "metadata.pt"), map_location="cpu", weights_only=True))
        bad = [e for e in a.episodes if e >= n]
        if bad:
            raise UsageError(f"episode {bad[0]} is out of range: split {a.split_of[size]} has {n} episodes (0..{n - 1})")


def load_eval_code(repo):
    """import the evaluation code of the repo as cloth_size_eval3.py does (cwd and repro/eval first on sys.path)"""
    os.chdir(repo)
    sys.path.insert(0, os.getcwd())
    sys.path.insert(0, os.path.join(os.getcwd(), "repro", "eval"))
    try:
        import numpy
        import torch
        import hydra
        from datasets.acwm_phys_dset import ACWMPhysDataset
        from eval_acwm_phys import Episode, OBS_HW
        from cloth_size_eval import load_model, to_u8
        from cloth_size_eval2 import objects
    except ImportError as e:
        raise UsageError(f"the evaluation code cannot be imported ({e}): use the DINO-WM environment (source repro/env.sh)")
    return types.SimpleNamespace(np=numpy, torch=torch, hydra=hydra, ACWMPhysDataset=ACWMPhysDataset, Episode=Episode, OBS_HW=OBS_HW,
                                 load_model=load_model, to_u8=to_u8, objects=objects)


def open_model_and_data(E, a):
    """the model, its config, the dataset transform and one dataset per size: the set-up lines of cloth_size_eval3.py"""
    model, cfg = E.load_model(a.model, a.epoch, a.device)  # one model, train.py checkpoint
    ds = cfg.env.dataset
    tf = E.hydra.utils.instantiate(ds.transform)
    kw = dict(normalize_action=cfg.normalize_action, action_dims=list(ds.action_dims), action_format=ds.action_format)
    train = E.ACWMPhysDataset(ds.data_path, "ind_train", **kw)  # the action statistics of the model, as in the evaluation
    datasets = {}
    for s in a.sizes:
        d = E.ACWMPhysDataset(a.root, a.split_of[s], transform=tf, action_stats=(train.action_mean, train.action_std), **kw)
        assert all(e < len(d.video_names) for e in a.episodes), f"split {a.split_of[s]} has {len(d.video_names)} episodes"
        datasets[s] = d
    return model, cfg, tf, datasets


def compute_episode(E, model, cfg, d, tf, e, dev):
    """The three frame sets and their cloth pixel counts of episode e of dataset d.
    The operations and their order are those of cloth_size_eval3.py for --start_step 0 (the lines from Episode(d, e, tf, hw)
    to objects(to_u8(p))), with one model."""
    torch = E.torch
    H, f, hw = cfg.num_hist, cfg.frameskip, E.OBS_HW["cloth_sim"]
    with torch.no_grad():
        ep = E.Episode(d, e, tf, hw)
        kf = min(len(ep.act) // f, (ep.n_obs - 1) // f) + 1
        assert H < kf, f"{kf} model frames, {H} context frames"
        fo = ep.vis[: f * (kf - 1) + 1 : f]  # (kf, 3, 224, 224)
        fa = ep.act[: f * (kf - 1)].reshape(kf - 1, -1)
        zero = lambda b, t: torch.zeros(b, t, 1, device=dev)
        z_real = model.encode_obs({"visual": fo[None].to(dev), "proprio": zero(1, kf)})
        rec = model.decode_obs(z_real)[0]["visual"][0]
        z_roll, _ = model.rollout({"visual": fo[None, :H].to(dev), "proprio": zero(1, H)}, fa[None].to(dev))
        p = model.decode_obs(z_roll)[0]["visual"][0]
        u8 = {"real": E.to_u8(fo), "recon": E.to_u8(rec), "rollout": E.to_u8(p)}
    px = {}
    for kind, frames in u8.items():
        assert frames.shape == (kf, FRAME, FRAME, 3) and frames.dtype == E.np.uint8, f"{kind}: {frames.shape} {frames.dtype}"
        count = E.objects(frames)[0]["px"]
        assert E.np.isfinite(count).all(), f"{kind}: a pixel count is not finite"
        px[kind] = [int(v) for v in count]
    return {"kf": int(kf), "u8": u8, "px": px}


def compute_all(E, a, model, cfg, tf, datasets):
    results = {}
    for s in a.sizes:
        for e in a.episodes:
            r = compute_episode(E, model, cfg, datasets[s], tf, e, a.device)
            if max(a.steps) >= r["kf"]:
                raise UsageError(f"step {max(a.steps)} is out of range: episode {e} of {a.split_of[s]} has {r['kf']} model frames")
            results[(s, e)] = r
            k = a.steps[-1]
            print(f"[{s}] episode {e} ({datasets[s].video_names[e]}) {r['kf']} model frames, at step {k}: px real {r['px']['real'][k]} "
                  f"recon {r['px']['recon'][k]} rollout {r['px']['rollout'][k]}", flush=True)
    return results


def size_label(code):
    """the area ratio of a size code: a010 -> 0.10, ind -> 1.00 (the trained size)"""
    m = re.fullmatch(r"a(\d{3})", code)
    if m:
        return f"{int(m.group(1)) / 100:.2f}"
    return "1.00" if code == "ind" else code


def measure(plt, text, rotation=0):
    """width and height in pixels of one label at the figure's dpi"""
    fig = plt.figure(figsize=(2, 2), dpi=DPI)
    box = fig.text(0.5, 0.5, T(text), fontsize=FONT_PT, rotation=rotation).get_window_extent(fig.canvas.get_renderer())
    plt.close(fig)
    return box.width, box.height


def draw_figure(np, steps, sizes, episodes, frames):
    """frames[(size, episode)][kind] is (13, 224, 224, 3) uint8. Returns pyplot, the figure, the canvas (the PNG as an array)
    and the position in the PNG of every drawn frame {(size, episode, kind, step): (x, y)}."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.unicode_minus": False,
                         "font.size": FONT_PT})
    try:
        font_manager.findfont("cmr10", fallback_to_default=False)
    except ValueError:
        raise UsageError("the font cmr10 is not found by matplotlib (use the DINO-WM environment)")
    n_col, n_block, n_band, n_row = len(steps), len(episodes), len(sizes), len(KINDS)
    for key, arr in frames.items():
        for kind, _ in KINDS:
            assert arr[kind].dtype == np.uint8 and arr[kind].shape[1:] == (FRAME, FRAME, 3), f"{key} {kind}: {arr[kind].dtype} {arr[kind].shape}"
    label_w = math.ceil(max(measure(plt, t)[0] for _, t in KINDS))
    size_w = math.ceil(max(measure(plt, size_label(s), 90)[0] for s in sizes)) if n_band > 1 else 0
    digit_h = math.ceil(max(measure(plt, str(s))[1] for s in steps))
    left = PAD_OUT + (size_w + GAP_SIZE if n_band > 1 else 0) + label_w + GAP_ROW  # x of the first frame column
    top = TOP_PAD + digit_h + NUM_GAP  # y of the first frame row
    block_w, band_h = n_col * FRAME, n_row * FRAME
    width = left + n_block * block_w + (n_block - 1) * SEP + RIGHT_PAD
    height = top + n_band * band_h + (n_band - 1) * SEP + BOTTOM_PAD
    canvas = np.full((height, width, 3), 255, np.uint8)
    place = {}
    for i, size in enumerate(sizes):
        y_band = top + i * (band_h + SEP)
        for j, ep in enumerate(episodes):
            x_block = left + j * (block_w + SEP)
            for r, (kind, _) in enumerate(KINDS):
                for c, step in enumerate(steps):
                    x, y = x_block + c * FRAME, y_band + r * FRAME
                    canvas[y : y + FRAME, x : x + FRAME] = frames[(size, ep)][kind][step]
                    place[(size, ep, kind, step)] = (x, y)
    for j in range(1, n_block):  # grey lines between the episode blocks and between the size blocks
        x = left + j * (block_w + SEP) - SEP
        canvas[top : height - BOTTOM_PAD, x : x + SEP] = SEP_RGB
    for i in range(1, n_band):
        y = top + i * (band_h + SEP) - SEP
        canvas[y : y + SEP, left : width - RIGHT_PAD] = SEP_RGB
    fig = plt.figure(figsize=((width + 0.01) / DPI, (height + 0.01) / DPI), dpi=DPI, facecolor="white")  # +0.01 px: int() must not round down
    fig.figimage(canvas, 0, 0, origin="upper", interpolation="nearest", resize=False)
    put = lambda x, y, s, **kw: fig.text(x / width, 1 - y / height, T(s), fontsize=FONT_PT, color=INK, **kw)
    for j in range(n_block):  # step numbers above the first row only
        for c, step in enumerate(steps):
            put(left + j * (block_w + SEP) + (c + 0.5) * FRAME, top - NUM_GAP, str(step), ha="center", va="baseline")
    for i, size in enumerate(sizes):
        y_band = top + i * (band_h + SEP)
        for r, (_, label) in enumerate(KINDS):
            put(left - GAP_ROW, y_band + (r + 0.5) * FRAME, label, ha="right", va="center_baseline")
        if n_band > 1:
            put(PAD_OUT + size_w / 2, y_band + band_h / 2, size_label(size), ha="center", va="center", rotation=90)
    return plt, fig, canvas, place


def save_png(np, plt, fig, canvas, place, frames_of, tmp_png):
    """Save the PNG to a temporary name and stop on a font problem. Then open it again and compare every drawn frame with
    its uint8 array. Returns the size of the PNG."""
    from PIL import Image

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with open(tmp_png, "wb") as fh:
            fig.savefig(fh, format="png", dpi=DPI, facecolor="white")
    missing = sorted({str(w.message) for w in caught if "missing from current font" in str(w.message) or "not found" in str(w.message)})
    assert not missing, f"font problem (use T() for glyphs that cmr10 lacks): {missing}"
    plt.close(fig)
    with Image.open(tmp_png) as im:
        arr = np.asarray(im.convert("RGB"))
    assert arr.shape == canvas.shape, f"PNG is {arr.shape[1]} x {arr.shape[0]} px, the canvas {canvas.shape[1]} x {canvas.shape[0]}"
    bad = [k for k, (x, y) in place.items() if not (arr[y : y + FRAME, x : x + FRAME] == frames_of(k)).all()]
    assert not bad, f"{len(bad)} frames in the PNG differ from their uint8 arrays, first {bad[0]}"
    return arr.shape[1], arr.shape[0]


def build_record(E, a, repo, cfg, datasets, results, place, png_info, eval3_sha):
    """the json: inputs, the cloth pixel counts of every shown frame and of all steps, the PNG, the checks"""
    import matplotlib

    torch, np = E.torch, E.np
    f = cfg.frameskip
    blocks = []
    for s in a.sizes:
        d = datasets[s]
        eps = []
        for e in a.episodes:
            r = results[(s, e)]
            shown = [{"step": k, "frame": int(f * k), "px_real": r["px"]["real"][k], "px_recon": r["px"]["recon"][k],
                      "px_rollout": r["px"]["rollout"][k], "png_xy": {kind: list(place[(s, e, kind, k)]) for kind, _ in KINDS}} for k in a.steps]
            eps.append({"episode": e, "name": d.video_names[e], "model_frames": r["kf"], "frames": shown, "px_all_steps": r["px"]})
        blocks.append({"size": s, "area_ratio_label": size_label(s), "split": a.split_of[s], "split_dir": os.path.join(a.root, a.split_of[s]),
                       "metadata_sha256": file_sha256(os.path.join(a.root, a.split_of[s], "metadata.pt")),
                       "n_episodes_in_split": len(d.video_names), "episodes": eps})
    cfg_path = os.path.join(a.model_dir, "hydra.yaml")
    enc_path = os.path.join(torch.hub.get_dir(), "checkpoints", f"{cfg.encoder.name}_pretrain.pth")
    return {
        "figure": "fig_frames_law",
        "request": "results/lab/design/20261119_size_conservation_law/design.md section 7, figure (3)",
        "made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "script": {"path": SCRIPT, "sha256": file_sha256(SCRIPT)},
        "inputs": {
            "model": a.model, "epoch": a.epoch,
            "checkpoint": {"path": a.ckpt, "bytes": os.path.getsize(a.ckpt), "sha256": file_sha256(a.ckpt)},
            "model_config": {"path": cfg_path, "sha256": file_sha256(cfg_path)},
            "frozen_encoder": {"name": cfg.encoder.name, "weights_path": enc_path,
                               "weights_sha256": file_sha256(enc_path) if os.path.isfile(enc_path) else None},
            "root": a.root, "split_fmt": a.split_fmt, "splits": a.split_of,
            "action_statistics_split": os.path.join(cfg.env.dataset.data_path, "ind_train"),
            "episodes": {s: {str(e): datasets[s].video_names[e] for e in a.episodes} for s in a.sizes},
            "cloth_size_eval3_sha256": eval3_sha,
            "eval_code_sha256": {fn: file_sha256(os.path.join(repo, fn)) for fn in EVAL_FILES},
        },
        "arguments": {"steps": a.steps, "episodes": a.episodes, "sizes": a.sizes, "device": a.device},
        "model_steps": {"H": int(cfg.num_hist), "frameskip": int(f), "frame_of_step": {str(k): int(f * k) for k in a.steps}},
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "torch_threads": torch.get_num_threads(),
                        "numpy": np.__version__, "matplotlib": matplotlib.__version__},
        "blocks": blocks,
        "png": png_info,
        "checks": [
            {"name": "every shown frame is in the PNG pixel for pixel", "ok": True, "detail": f"{len(place)} frames compared"},
            {"name": "cloth_size_eval3.py has the sha256 prefix this script was written for", "ok": eval3_sha.startswith(EVAL3_SHA256_PREFIX),
             "detail": f"{eval3_sha[:12]} against {EVAL3_SHA256_PREFIX}"},
        ],
    }


def run(argv):
    a = parse_args(argv)
    repo = find_repo()
    if a.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""  # the GPUs belong to other jobs
    for k, v in (("OMP_NUM_THREADS", "4"), ("MKL_NUM_THREADS", "4"), ("OMP_WAIT_POLICY", "PASSIVE")):
        os.environ.setdefault(k, v)
    check_inputs(a)
    check_with_torch(a)
    E = load_eval_code(repo)
    model, cfg, tf, datasets = open_model_and_data(E, a)
    results = compute_all(E, a, model, cfg, tf, datasets)
    plt, fig, canvas, place = draw_figure(E.np, a.steps, a.sizes, a.episodes, {k: v["u8"] for k, v in results.items()})
    for folder in sorted({os.path.dirname(a.out), os.path.dirname(a.json)}):
        os.makedirs(folder, exist_ok=True)
    tmp_png, tmp_json = a.out + ".tmp", a.json + ".tmp"
    try:
        size_px = save_png(E.np, plt, fig, canvas, place, lambda k: results[(k[0], k[1])]["u8"][k[2]][k[3]], tmp_png)
        eval3_sha = file_sha256(os.path.join(repo, EVAL_FILES[0]))
        png_info = {"path": a.out, "size_px": list(size_px), "dpi": DPI, "frame_px": FRAME, "separator_px": SEP,
                    "rows": [k for k, _ in KINDS], "sha256": file_sha256(tmp_png), "bytes": os.path.getsize(tmp_png)}
        doc = build_record(E, a, repo, cfg, datasets, results, place, png_info, eval3_sha)
        if not doc["checks"][1]["ok"]:
            print(f"notice: cloth_size_eval3.py sha256 {eval3_sha[:12]} is not {EVAL3_SHA256_PREFIX}: check that the frames still follow it", file=sys.stderr)
        with open(tmp_json, "w") as fh:
            json.dump(doc, fh, indent=1)
            fh.write("\n")
        os.replace(tmp_png, a.out)
        os.replace(tmp_json, a.json)
    finally:
        for p in (tmp_png, tmp_json):
            if os.path.exists(p):
                os.remove(p)
    print(f"wrote {a.out} ({size_px[0]} x {size_px[1]} px) and {a.json}", flush=True)
    return 0


def main(argv=None):
    try:
        return run(sys.argv[1:] if argv is None else argv)
    except UsageError as e:
        print(f"fig_frames_law.py: error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
