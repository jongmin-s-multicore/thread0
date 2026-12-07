"""LH-P (notes/lehami.md, "Run plan: LH-P"): LeHami predictors on PhyWorld parabola. Shared code.

The model is the JEPA of our LeWM PhyWorld runs (ViT-tiny, 224 px, CLS token -> projector, action Embedder; `jepa.py` and
`module.py` of le-wm-phyworld, le-wm commit 8edfeb3) with LeHami's predictor in place of the transformer, and the loss is
a copy of `_forward` in `_build_lehami_sg_sep_sreg_joint_ms_conv` (LeHami commit f90a3b1, sigreg_mode q, window 1, no
per-episode step). The LeHami repository is only read: `ROOT/lehami`.

  arm A  HamiltonianPredictor, separable H = T(p/s) + V(q, u), T a 3-layer tanh MLP (even_kinetic "none"): the paper's model
  arm B  the same with T(p) = 1/2 |L p|^2 (even_kinetic "quadratic")
  arm C  FreePhasePredictor(kind "transformer"): LeWM's transformer on the same state [q, SG(q)]

State: q (96) from the projector, p (96) = Savitzky-Golay derivative of q (causal at the anchor, centred for targets).
Clip: 14 frames, anchor at frame 3, 8 self-fed steps (frames 4..11), SIGReg on q of frames 2..11.

Paths can be moved with LH_ROOT (default /home/hanbin5/Research/machine) and LH_DATA. The le-wm-phyworld evaluation scripts
used by eval_lehami.py and reeval_lewm.py have the absolute paths of this machine inside.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("LH_ROOT", "/home/hanbin5/Research/machine"))
LEHAMI = ROOT / "lehami"  # github.com/rominay/LeHami at f90a3b1, read only
LEWM = ROOT / "le-wm-phyworld"  # JEPA, MLP, Embedder, SIGReg, ARPredictor, utils.py, phyworld/
DATA = Path(os.environ.get("LH_DATA", ROOT / "data_ssd" / "lewm_phyworld"))
TRAIN_H5 = DATA / "parabola_train.h5"
EVAL_H5 = DATA / "parabola_eval.h5"
HERE = Path(__file__).resolve().parent
RUNS = ROOT / "runs" / "lehami_phyworld"
TRAIN_RUNS = ROOT / "train_runs" / "lehami_phyworld"
LEWM_RUN1_SHA256 = "de96404d0f0642f3"  # K0's run1 (first 16 hex of the sha256 of that file)
LEWM_RUN1_WEIGHTS = ROOT / "train_runs" / "lewm_phyworld" / "home" / "checkpoints" / "lewm_phyworld_parabola" / "weights_epoch_10.pt"  # K2 start; sha256 de96404d0f0642f3

LATENT = 96  # q and p width; phase space 192, the width of our LeWM embedding
ENC_DIM = 192  # ViT-tiny CLS token
CLIP = 14  # frames per training clip
ANCHOR = 3  # anchor frame of a rollout (causal window 0..3)
T_EVAL = 32  # frames per PhyWorld video
FIRST_PRED = ANCHOR + 1  # first predicted frame of the LeHami arms
LEHAMI_COMMIT = "f90a3b1"
ARMS = ("A", "B", "C")
ARM_TEXT = {"A": "LeHami, T = 3-layer tanh MLP", "B": "LeHami, T = 1/2 |L p|^2", "C": "transformer on [q, SG(q)]"}
HAM_KW = dict(hidden_dim=1024, n_layers=3, dt=1.0, phase_space=True, separable=True, learnable_scale=True)
SIGREG_KW = dict(knots=17, num_proj=1024)
SIGREG_WEIGHT = 0.25
MOMENTUM_WEIGHT = 1.0
FD_DT = 1.0


def setup_paths():
    """Put the LeHami package (models/lehami as `lehami`), le-wm-phyworld (jepa, module, utils) and the old report code on sys.path."""
    for p in (ROOT / "results" / "phyworld", LEWM / "phyworld", LEWM, LEHAMI / "lehami" / "models"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


setup_paths()


def sha256_of(path, n=None):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest() if n is None else h.hexdigest()[:n]


# ---------------------------------------------------------------- model

def make_predictor(arm, latent=LATENT):
    from lehami.free_predictor import FreePhasePredictor
    from lehami.ham_flow import HamiltonianPredictor

    phase = 2 * latent
    if arm in ("A", "B"):
        return HamiltonianPredictor(embed_dim=phase, latent_dim=latent, action_emb_dim=phase,
                                    even_kinetic="none" if arm == "A" else "quadratic", **HAM_KW)
    if arm == "C":
        return FreePhasePredictor(kind="transformer", phase_dim=phase, action_emb_dim=phase)
    raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")


def build_model(arm, latent=LATENT, seed=None, action_dim=1):
    """JEPA(encoder, predictor, action_encoder, projector). With a seed the modules are built in a fixed order (encoder, projector,
    action encoder, predictor), so arms of one seed share the encoder, projector and action encoder initial weights.
    action_dim: the input width of the action encoder (1 = PhyWorld's zero action; LC on cloth: 6)."""
    import torch
    from jepa import JEPA
    from module import MLP, Embedder
    from stable_pretraining.backbone.utils import vit_hf

    if seed is not None:
        torch.manual_seed(seed)
    encoder = vit_hf("tiny", patch_size=14, image_size=224, pretrained=False, use_mask_token=False)
    projector = MLP(input_dim=ENC_DIM, hidden_dim=2048, output_dim=latent, norm_fn=torch.nn.BatchNorm1d)
    action_encoder = Embedder(input_dim=action_dim, emb_dim=2 * latent)
    predictor = make_predictor(arm, latent)
    return JEPA(encoder=encoder, predictor=predictor, action_encoder=action_encoder, projector=projector, pred_proj=None)


def tensors_sha256(sd):
    """sha256 over the tensors of a state dict, in sorted key order: the name, dtype, shape and raw bytes of each tensor"""
    import torch

    h = hashlib.sha256()
    for k in sorted(sd):
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8") + b"\0" + str(t.dtype).encode() + b"\0" + str(tuple(t.shape)).encode() + b"\0")
        h.update(t.view(torch.uint8).numpy().tobytes() if t.numel() else b"")
    return h.hexdigest()


def init_encoder_from(model, weights, expect_sha256=None):
    """K2 (notes/lehami.md, "K2"): overwrite the encoder of `model` (a JEPA made by build_model) with the encoder of a LeWM PhyWorld
    weights file (the state dict of a JEPA module: keys "encoder.*", "projector.*", ...). Call it AFTER build_model(arm, seed): the modules
    were built (and the random numbers used) as in LH-P, so projector, action encoder and predictor keep the LH-P initial weights of the
    same arm and seed; only the encoder values are replaced. Strict: the "encoder." keys of the file and the keys of model.encoder must be
    the same set, with the same shapes and dtypes (ValueError otherwise); keys outside the encoder (LeWM's projector 192 -> 192,
    predictor, action encoder, pred_proj) are not copied. expect_sha256: the file's sha256 (full or a prefix) it must have.
    Returns a record of what was copied (file sha256, number of tensors, sha256 of the copied tensors, number of keys left in the file)."""
    import torch

    weights = Path(weights)
    sha = sha256_of(weights)
    if expect_sha256 and not sha.startswith(expect_sha256):
        raise ValueError(f"{weights} has sha256 {sha}, expected {expect_sha256}")
    sd = torch.load(weights, map_location="cpu", weights_only=True)
    enc = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
    own = model.encoder.state_dict()
    missing, extra = sorted(set(own) - set(enc)), sorted(set(enc) - set(own))
    bad = [(k, tuple(own[k].shape), tuple(enc[k].shape), str(own[k].dtype), str(enc[k].dtype)) for k in sorted(set(own) & set(enc))
           if own[k].shape != enc[k].shape or own[k].dtype != enc[k].dtype]
    if missing or extra or bad:
        raise ValueError(f"encoder keys of {weights.name} do not fit the model: {len(missing)} missing {missing[:3]}, {len(extra)} extra {extra[:3]}, "
                         f"{len(bad)} with another shape or dtype {bad[:2]}")
    model.encoder.load_state_dict(enc, strict=True)
    return {"weights": str(weights.resolve()), "weights_sha256": sha, "encoder_tensors": len(enc), "encoder_sha256": tensors_sha256(enc),
            "keys_not_copied": sum(1 for k in sd if not k.startswith("encoder."))}


_DOUBLE_HAM = None


def ham_flow_double():
    """(original, float64) versions of the repo's ham_flow.py. The repo's step casts its input to float32 (`.float()`); the second
    module is the same file text with `.float()` replaced by `.double()`, so the step runs in float64. Cached."""
    global _DOUBLE_HAM
    if _DOUBLE_HAM is None:
        import types

        import lehami.ham_flow as hf

        mod = types.ModuleType("ham_flow_double")
        exec(compile(Path(hf.__file__).read_text().replace(".float()", ".double()"), "ham_flow_double.py", "exec"), mod.__dict__)
        _DOUBLE_HAM = (hf, mod)
    return _DOUBLE_HAM


def predictor_float64(predictor):
    """float64 copy (same architecture, same weights) of an arm A or B HamiltonianPredictor, from ham_flow_double()"""
    _, hd = ham_flow_double()
    flow = predictor.flow
    d = predictor.latent_dim
    hidden = flow.H_net.V_net[0].out_features
    a = flow.H_net.V_net[0].in_features - d  # action embedding width
    p64 = hd.HamiltonianPredictor(embed_dim=2 * d, latent_dim=d, action_emb_dim=a, hidden_dim=hidden, n_layers=HAM_KW["n_layers"], dt=flow.dt,
                                  phase_space=True, separable=True, learnable_scale=True, even_kinetic=predictor.even_kinetic)
    p64.load_state_dict(predictor.state_dict())
    return p64.double()


def leapfrog_step_float64(predictor, q, p, e):
    """One step (q, p) -> (q', p') of an arm A or B predictor in float64: q, p (B, d), action embedding e (B, a). The same code as the
    repo's step (`HamiltonianPredictor.forward`), run in float64; weights, including the momentum scale, are those of `predictor`."""
    p64 = predictor_float64(predictor)
    import torch

    out = p64(torch.cat([q, p], -1).double().unsqueeze(1), e.double().unsqueeze(1), None).squeeze(1)
    d = q.shape[-1]
    return out[..., :d], out[..., d:]


def build_sigreg():
    from module import SIGReg

    return SIGReg(**SIGREG_KW)


def vit_cls(model, x):
    """(N, 3, H, W) normalized frames -> (N, 192) CLS token, as JEPA.encode does before the projector"""
    return model.encoder(x, interpolate_pos_encoding=True).last_hidden_state[:, 0]


def participation_rank(x):
    """effective rank of the column-centred (N, d) matrix, (sum s)^2 / sum s^2 (builders._participation_rank)"""
    import torch

    xf = x.reshape(-1, x.shape[-1]).float()
    sv = torch.linalg.svdvals(xf - xf.mean(0, keepdim=True))
    return (sv.sum() ** 2) / (sv.pow(2).sum() + 1e-12)


def sg_momentum(z, fd_dt=FD_DT, anchor=ANCHOR):
    """Savitzky-Golay momentum of q, computed in float32 whatever the dtype of z (bf16 under autocast; Lab: LeHami 2026-11-26 04:40Z).
    The repo's stencils take the dtype of their input, so under bf16 the causal coefficients (0.45, -0.85, -0.65, 1.05) are rounded
    to bf16 and sum to -0.004 instead of 0. Here q is converted to float32 first and autocast is off, as in the evaluation.
    z (B, T, d). Returns p_ref (B, T, d), the centred SG (tails causal, lehami.derivative.p_interp_series), and p_anchor (B, d),
    the causal SG of z[:, :anchor + 1]."""
    import torch
    from lehami.derivative import p_causal_last, p_interp_series

    # autocast is switched off: the stencils use einsum, which autocast would run in bf16 even for float32 inputs
    with torch.autocast(device_type=z.device.type, enabled=False):
        zf = z.float()
        return p_interp_series(zf, fd_dt), p_causal_last(zf[:, : anchor + 1], fd_dt)


def lehami_loss(model, sigreg, pixels, action, encode=None, momentum_weight=MOMENTUM_WEIGHT, sigreg_weight=SIGREG_WEIGHT,
                fd_dt=FD_DT, diag=False):
    """Copy of `_forward` of builders._build_lehami_sg_sep_sreg_joint_ms_conv for sigreg_mode "q", encoder window 1 and no
    per-episode step. pixels (B, T, 3, H, W) normalized, action (B, T, a). Returns a dict of tensors (nothing is synchronised).
    One difference to the repo: the SG momentum is computed in float32 (sg_momentum); the projector output stays under autocast.
    In float32 (no autocast) the values equal the repo's.

      z       = projector(encoder(frames))                          q of every frame (B, T, d)
      p_ref   = SG centred (t = 2..T-3), tails causal               momentum targets (float32)
      anchor  = (z[:, 3], SG causal of z[:, 0:4])
      8 steps : (q, p) <- predictor([q, p], action_encoder(u[:, 3 + k])); MSE to z[:, 4 + k] and p_ref[:, 4 + k]
      loss    = pos + momentum_weight * mom + sigreg_weight * SIGReg(z[:, 2:T-2])
    """
    import torch
    import torch.nn.functional as F
    from lehami.derivative import ANCHOR_OFFSET, CAUSAL_WINDOW, CENTERED_HALFWIDTH

    B, T = pixels.shape[:2]
    A, HW = ANCHOR_OFFSET, CENTERED_HALFWIDTH
    assert T >= CAUSAL_WINDOW + 2 * HW + 1, f"clip too short for the SG momentum: T={T}"
    n_unroll = T - 1 - HW - A  # T = 14 -> 8
    flat = pixels.reshape(B * T, *pixels.shape[2:])
    enc = encode(flat) if encode is not None else vit_cls(model, flat)
    z = model.projector(enc.reshape(B * T, -1)).view(B, T, -1)
    latent = z.shape[-1]

    p_ref, p_anchor = sg_momentum(z, fd_dt, A)  # float32 (B, T, d) and (B, d)

    q_pred, p_pred = z[:, A].float(), p_anchor
    pos_loss = mom_loss = 0.0
    for step in range(n_unroll):
        a = action[:, A + step : A + step + 1].to(dtype=torch.float32)
        if a.dim() == 2:
            a = a.unsqueeze(-1)
        act_emb = model.action_encoder(a)
        qp_next = model.predictor(torch.cat([q_pred, p_pred], dim=-1).unsqueeze(1), act_emb, None).squeeze(1)
        q_pred, p_pred = qp_next[..., :latent], qp_next[..., latent:]
        f = A + 1 + step
        pos_loss = pos_loss + F.mse_loss(q_pred, z[:, f])
        mom_loss = mom_loss + F.mse_loss(p_pred, p_ref[:, f])
    pos_loss = pos_loss / n_unroll
    mom_loss = mom_loss / n_unroll

    z_win = z[:, HW : T - HW]
    sreg_loss = sigreg(z_win.transpose(0, 1))
    loss = pos_loss + momentum_weight * mom_loss + sigreg_weight * sreg_loss
    out = {"loss": loss, "pred_loss": pos_loss + mom_loss, "pos_loss": pos_loss, "mom_loss": mom_loss, "sigreg_loss": sreg_loss}
    with torch.no_grad():
        out["std_p"] = p_ref.detach().float().std()
        out["std_q"] = z.detach().float().std()
        if diag:
            out["eff_rank_q"] = participation_rank(z.detach())
            out["eff_rank_p"] = participation_rank(p_ref.detach())
            out["z"], out["p_anchor"] = z.detach(), p_anchor.detach()  # for the tests: the q and the anchor momentum the loss used
    return out


LOG_KEYS = ("loss", "pred_loss", "pos_loss", "mom_loss", "sigreg_loss", "std_p", "std_q")


# ---------------------------------------------------------------- data

def load_clip_dataset(h5=None, num_steps=CLIP, transform=None):
    """HDF5 clips of num_steps frames, frameskip 1, pixels + action (as the LeWM runs: swm.data.load_dataset, action cached)"""
    import stable_worldmodel as swm

    return swm.data.load_dataset(str(h5 or TRAIN_H5), transform=transform, cache_dir=os.environ.get("LOCAL_DATASET_DIR", None),
                                 num_steps=num_steps, frameskip=1, keys_to_load=["pixels", "action"], keys_to_cache=["action"])


def action_normalizer(ds):
    """LC: the z-score of the action column exactly as the LeWM loader makes it (le-wm utils.get_column_normalizer on the same column: mean and std of the
    rows without NaN, torch std with Bessel's correction). Returns the transform and a record (mean, std as lists)."""
    import numpy as np
    import torch
    from utils import get_column_normalizer

    t = get_column_normalizer(ds, "action", "action")
    data = torch.from_numpy(np.array(ds.get_col_data("action")))
    data = data[~torch.isnan(data).any(dim=1)]
    return t, {"mean": data.mean(0).tolist(), "std": data.std(0).tolist(), "rows": int(len(data)), "by": "le-wm utils.get_column_normalizer"}


def cpu_transform():
    """the per-sample transform of the LeWM runs (utils.get_img_preprocessor: ToImage with ImageNet stats, Resize 224)"""
    from utils import get_img_preprocessor

    return get_img_preprocessor(source="pixels", target="pixels", img_size=224)


class GpuNormalizer:
    """uint8 (B, T, 3, H, W) on the device -> float32 normalized frames. The same torchvision ops as the CPU transform
    (ToDtype with scale, Normalize with the ImageNet statistics), so the values are the same; test_lehami_data.py checks it."""

    def __init__(self):
        from stable_pretraining import data as dt
        from torchvision.transforms import v2
        import torch

        st = dt.dataset_stats.ImageNet
        self.t = v2.Compose([v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean=st["mean"], std=st["std"])])

    def __call__(self, u8):
        B, T = u8.shape[:2]
        return self.t(u8.reshape(B * T, *u8.shape[2:])).reshape(B, T, *u8.shape[2:])


class StepBatchSampler:
    """Batches of dataset indices, epoch after epoch. Epoch e uses a permutation of `indices` drawn with a generator seeded by
    (seed, e); only full batches are used (drop_last). `start_step` skips the batches of an earlier run (resume). The sampler
    stops after `max_steps` batches in total."""

    def __init__(self, indices, batch_size, seed, start_step=0, max_steps=None):
        self.indices = list(indices)
        self.bs, self.seed, self.start, self.max_steps = batch_size, seed, start_step, max_steps
        self.per_epoch = len(self.indices) // batch_size
        assert self.per_epoch > 0, "fewer clips than one batch"

    def perm(self, epoch):
        import torch

        return torch.randperm(len(self.indices), generator=torch.Generator().manual_seed(self.seed * 1000003 + epoch)).tolist()

    def __iter__(self):
        step = self.start
        while self.max_steps is None or step < self.max_steps:
            epoch, k = divmod(step, self.per_epoch)
            perm = self.perm(epoch)
            for j in range(k, self.per_epoch):
                yield [self.indices[i] for i in perm[j * self.bs : (j + 1) * self.bs]]
                step += 1
                if self.max_steps is not None and step >= self.max_steps:
                    return

    def __len__(self):
        return max(0, (self.max_steps or 0) - self.start)


def split_clips(n, seed, train_split=0.9):
    """train / val clip indices as in the LeWM runs: torch random_split of the clip list with a generator seeded by the seed"""
    import torch

    n_train = int(n * train_split)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()
    return perm[:n_train], perm[n_train:]


def lr_at(sched, step, total, base):
    """learning rate used by optimizer step `step` (0-based) of `total` steps.
      step   warmup 1 % of the total steps (linear from 0), then cosine to 0 at the last step. This is spt's default
             LinearWarmupCosineAnnealingLR (warmup_steps = int(0.01 * total), max_steps = total) as the LeWM and LeHami runs used it:
             spt.Module steps its scheduler after every optimizer step whatever `interval` says (stable_pretraining/module.py,
             training_step), so the schedule is per step. test_lehami_structure.py compares this function with the spt class.
      const  base"""
    import math

    if sched == "const":
        return base
    warm = max(1, int(0.01 * total))
    if step < warm:
        return base * step / warm
    return base * (1 + math.cos(math.pi * (step - warm) / (total - warm))) / 2


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1, default=float))
