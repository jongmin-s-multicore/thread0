"""Fixed 128-update C4 cloth pilot, frozen tokens only; no decoder or RGB.

Launch with ``python -I m4_c4_pilot.py --config FILE --work-root NATIVE_LAYOUT
--out FRESH [--token-bundle NPZ] [--reference-checkpoint FILE]``.

q[B,t,d] uses native-normalized, dimensionless DINO features, d=384*patch+channel,
patch=0..195 and channel=0..383. p is an independent latent/model-step phase,
NOT dq/dt or physical momentum. Actions [B,t,30] retain the native normalized
packing; action t drives frame t -> t+1. Frame indices are zero-based. The four
observed frames 0..3 seed nine open-loop predictions of frames 4..12. Native
training supervises ONLY the seven frames 4..10, omitting the two SG boundaries.

The pinned implementation, not this runner, evaluates
  z'=eta, eta'=-Gamma[eta,eta], w'=-Gamma[eta,w], s in [0,1];
  q_next=g(z(1)), p_next=J_g(z(1))w(1),
with two shared RK4 substeps. s is dimensionless, not seconds. No m, m/s, N,
world z-up positions or OpenCV camera coordinates (x right/y down/z forward)
are inferred. Gamma, charts, source-bank precision and native loss are unchanged.
Diagnostics run in eval mode ONLY, outside all optimizer steps. This endpoint
checkpoint is not a training-resume checkpoint.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import sys
from time import perf_counter

# python -I deliberately omits the script directory; never import from cwd.
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True

import numpy as np
import torch
from torch.nn import functional as F


FIXED = {
    "seed": 0, "batch": 1, "prefix": 4, "warm_phase_updates": 16,
    "continuation_updates": 112, "threads": 4,
    "validation_updates": [0, 16, 64, 128],
    "geometry": {"neighbors": 24, "rank": 3, "ridge": 0.001, "substeps": 2},
}
# Published postflight authenticates the legacy checkpoint's absent mode/schedule
# metadata, even when its bytes are provided privately at an external path.
PILOT_REFERENCE_SHA256 = "e9f0ca624a12cac8874eec5f0288c12ade950bf0c1b0e7ab85755259a78379df"
PILOT_TENSORS_SHA256 = "81f3ddfcaafabee46f3614cc59d9be82d929be9643c9149c2daeabbd4e676060"
SCOPE = {
    "mode": "C4", "oracle": False, "device": "cpu", "frozen_precomputed_tokens": True,
    "training_updates": 128, "additional_training_updates": 0,
    "decoder": False, "rgb": False, "uploads": False,
    "gamma_clipping": False, "adaptive_geometry": False, "fallbacks": 0,
    "diagnostics": "eval-mode at fixed validation checkpoints and final test; no extra gradients or sampler draws",
    "checkpoint": "endpoint weights only; not resumable training state",
    "interpretation": "fixed-seed diagnostic pilot, not an independent physical-generalization claim",
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def canonical_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def record(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def tensor_bytes(value):
    """A byte view; contiguous() copies only if the supplied tensor is strided."""
    return value.detach().cpu().contiguous().reshape(-1).view(torch.uint8)


def tensor_digest(value):
    h = hashlib.sha256()
    h.update(str(value.dtype).encode())
    h.update(json.dumps(list(value.shape)).encode())
    h.update(memoryview(tensor_bytes(value).numpy()))
    return h.hexdigest()


def read_config(path):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or set(cfg) != set(FIXED) | {"cohort"}:
        raise ValueError("Config must contain exactly the fixed pilot fields and cohort")
    # JSON equality alone would accept bool for seed=0 and float for integer steps.
    if canonical_digest({k: cfg[k] for k in FIXED}) != canonical_digest(FIXED):
        raise ValueError("C4 pilot mode/schedule/geometry is fixed; no hyperparameter overrides")
    if not isinstance(cfg["cohort"], dict):
        raise ValueError("cohort must be the loader's explicit input configuration")
    return cfg


def schedule_identity(native, cfg):
    if (native.LR, native.WD, native.CLIP_NORM) != (5e-5, 1e-3, 1.0):
        raise ValueError("Native optimizer constants differ from the pinned pilot")
    return {
        "warm_phase_updates": cfg["warm_phase_updates"],
        "continuation_updates": cfg["continuation_updates"], "total_updates": 128,
        "scheduler": "native.C.lr_at('step', phase_update, phase_updates, native.LR)",
        "optimizer": "AdamW", "optimizer_restart": False,
        "lr": native.LR, "weight_decay": native.WD, "clip_norm": native.CLIP_NORM,
        "batch": cfg["batch"], "seed": cfg["seed"], "prefix": cfg["prefix"],
        "geometry": cfg["geometry"], "validation_updates": cfg["validation_updates"],
    }


def reference_checkpoint(path, schedule):
    if path is None:
        return None, {"requested": False}
    sha = digest(path)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(saved, dict) or not isinstance(saved.get("model"), dict):
        raise ValueError("Reference must contain a model tensor state dict, updates and seed")
    if (type(saved.get("updates")) is not int or saved["updates"] != 128
            or type(saved.get("seed")) is not int or saved["seed"] != 0):
        raise ValueError("Reference endpoint/seed mismatch")
    if "mode" in saved and saved["mode"] != "C4":
        raise ValueError("Reference mode mismatch")
    if "schedule" in saved and canonical_digest(saved["schedule"]) != canonical_digest(schedule):
        raise ValueError("Reference schedule mismatch")
    published = sha == PILOT_REFERENCE_SHA256
    if not published and (saved.get("mode") != "C4" or "schedule" not in saved or "cohort_sha256" not in saved):
        raise ValueError("Unbound reference: require C4 mode, schedule and cohort metadata, or the historical checkpoint SHA-256")
    if any(not isinstance(k, str) or not isinstance(v, torch.Tensor) for k, v in saved["model"].items()):
        raise ValueError("Every reference state-dict entry must be a named tensor")
    return saved, {"requested": True, "sha256": sha,
                   "authentication": "published pilot SHA-256" if published else "explicit external C4 metadata",
                   "weights_only": True, "mode": "C4", "schedule": schedule}


def validate_reference_inputs(saved, reference_identity, input_identity, cohort_sha256):
    """Reject an unpaired cohort before building a bank or running updates."""
    if reference_identity.get("sha256") == PILOT_REFERENCE_SHA256 and input_identity["ordered_episode_tensors_sha256"] != PILOT_TENSORS_SHA256:
        raise ValueError("The historical checkpoint requires the exact ordered historical pilot input tensors")
    if saved is not None and "cohort_sha256" in saved and saved["cohort_sha256"] != cohort_sha256:
        raise ValueError("Reference input cohort mismatch")


def checkpoint_parity(current, saved):
    """Compare EVERY state tensor strictly, including dtype, shape and signed zero.

    Numeric max absolute error is reported separately; it is never a tolerance.
    Missing/extra keys and nonfinite differences cannot pass strict byte parity.
    """
    other = saved["model"]
    rows, maxima, unquantifiable = [], [], False
    for key in sorted(current.keys() | other.keys()):
        row = {"tensor": key, "bitwise_equal": False, "max_abs_diff": None}
        if key not in current or key not in other:
            row["reason"] = "missing_current" if key not in current else "missing_reference"
            unquantifiable = True
        else:
            a, b = current[key], other[key]
            row.update(shape=list(a.shape), dtype=str(a.dtype), reference_shape=list(b.shape),
                       reference_dtype=str(b.dtype))
            if a.shape != b.shape or a.dtype != b.dtype:
                row["reason"] = "shape_or_dtype_mismatch"
                unquantifiable = True
            else:
                ab, bb = tensor_bytes(a), tensor_bytes(b)
                equal = torch.equal(ab, bb)
                row["bitwise_equal"] = equal
                row["mismatched_bytes"] = 0 if equal else int(torch.count_nonzero(ab != bb))
                row["mismatched_elements"] = 0 if equal else int(torch.count_nonzero(a != b))
                difference = 0.0 if equal or not a.numel() else (a.double() - b.double()).abs().max().item()
                if math.isfinite(difference):
                    row["max_abs_diff"] = difference
                    maxima.append(difference)
                else:
                    row["reason"] = "nonfinite_numeric_difference"
                    unquantifiable = True
        rows.append(row)
    return {"bitwise_equal": all(row["bitwise_equal"] for row in rows),
            "current_tensor_count": len(current), "reference_tensor_count": len(other),
            "compared_tensor_count": len(current.keys() & other.keys()),
            "mismatched_tensor_count": sum(not row["bitwise_equal"] for row in rows),
            "max_abs_diff": max(maxima, default=0.0),
            "has_unquantifiable_mismatch": unquantifiable, "tensors": rows}


def cohort_identity(train, validation, test):
    rows = []
    seen = set()
    for role, episodes in (("train", train), ("validation", validation), ("test", test)):
        if not episodes:
            raise ValueError(f"Empty {role} cohort")
        for uid, split, q, action in episodes:
            if not isinstance(uid, str) or not isinstance(split, str) or uid in seen:
                raise ValueError("Episode IDs must be unique strings across disjoint cohorts")
            seen.add(uid)
            if role == "train" and split != "train" or role == "validation" and split != "validation":
                raise ValueError(f"Wrong split in {role} cohort")
            if role == "test" and split in ("train", "validation"):
                raise ValueError("Training/validation episode supplied for test evaluation")
            for name, value, shape in (("q", q, (13, 75264)), ("actions", action, (13, 30))):
                if (not isinstance(value, torch.Tensor) or value.shape != shape or value.dtype != torch.float32
                        or value.device.type != "cpu" or value.requires_grad or not bool(torch.isfinite(value).all())):
                    raise ValueError(f"{uid}: {name} must be frozen finite CPU float32 {shape}")
            rows.append({"role": role, "episode": uid, "split": split,
                         "q_sha256": tensor_digest(q), "actions_sha256": tensor_digest(action)})
    if len(train) != 8 or len(validation) != 4:
        raise ValueError("The fixed pilot requires eight training and four disjoint validation episodes")
    return {"sha256": canonical_digest(rows), "episodes": rows}


@contextmanager
def numerical_evidence(out, **context):
    try:
        yield
    except FloatingPointError as error:
        record(out / "numerical_rejection.json", {**context, "reason": str(error),
               "fallbacks": 0, "diagnostics": getattr(error, "diagnostics", {})})
        raise


def training_plan(native, count, cfg):
    warm, extra = cfg["warm_phase_updates"], cfg["continuation_updates"]
    sampler = native.C.StepBatchSampler(range(count), cfg["batch"], cfg["seed"], max_steps=warm + extra)
    for index, batch in enumerate(sampler):
        phase_index, phase_updates = (index, warm) if index < warm else (index - warm, extra)
        yield index, batch, native.C.lr_at("step", phase_index, phase_updates, native.LR)


@contextmanager
def evaluation_state(model):
    """Keep diagnostic replays out of all sampling RNG and mutable model state."""
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    was_training = model.training
    tensors = [(value, value._version) for value in (*model.parameters(), *model.buffers())]
    try:
        with torch.random.fork_rng(devices=[]):
            model.eval()
            yield
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        model.train(was_training)
        if any(value._version != version for value, version in tensors):
            raise RuntimeError("Evaluation replay mutated a model parameter or buffer")


@torch.no_grad()
def common_validation(model, validation, chart_at, causal, reference, rollout, substeps, update):
    """Exact native pilot reduction: MSE over seven self-fed q/p targets."""
    model.eval()
    q_error, p_error = [], []
    for _, _, q, a in validation:
        q, a = q[None], a[None]
        pred = list(rollout(model, chart_at, q[:, :4], a[:, 3:-3], causal, substeps))
        steps_q, steps_p = (torch.stack([item[k] for item in pred], 1) for k in (0, 1))
        q_error.append(F.mse_loss(steps_q, q[:, 4:-2]).item())
        p_error.append(F.mse_loss(steps_p, reference(q, 1.)[:, 4:-2]).item())
    pos, mom = float(np.mean(q_error)), float(np.mean(p_error))
    return {"update": update, "pos": pos, "mom": mom, "loss": pos + mom}


@torch.no_grad()
def score(model, episode, chart_at, causal, reference, rollout, substeps):
    """Replay the published C4 score, with separately labeled teacher diagnostics.

    Only q[:,:4] and prescribed actions enter open inference. Teacher windows are
    explicitly refreshed with observations and are NOT open-loop predictions.
    Full-trajectory SG and GT-next chart reconstruction are evaluator labels only.
    """
    uid, split, q, a = episode
    q, a = q[None], a[None]
    start = perf_counter()
    opened = list(rollout(model, chart_at, q[:, :4], a[:, 3:-1], causal, substeps))
    elapsed = perf_counter() - start
    zp, pp = (torch.stack([item[k] for item in opened], 1)[0] for k in (0, 1))
    teacher = [next(rollout(model, chart_at, q[:, i-4:i], a[:, i-1:i], causal, substeps))
               for i in range(4, q.shape[1])]
    one = torch.cat([item[0] for item in teacher])
    target, ref = q[0, 4:], reference(q, 1.)[0, 4:]
    ref_speed = ref.square().mean(-1).sqrt()
    replayed = list(rollout(model, chart_at, q[:, :4], a[:, 3:-1], causal, substeps, diagnose=True))
    diagnostics = []
    teacher_diagnostics = []
    for h, (plain, diagnosed, taught) in enumerate(zip(opened, replayed, teacher, strict=True), 1):
        frame = h + 3
        refreshed = next(rollout(model, chart_at, q[:, frame-4:frame], a[:, frame-1:frame],
                                 causal, substeps, diagnose=True))
        if (any(not torch.equal(x, y) for x, y in zip(plain[:2], diagnosed[:2], strict=True))
                or any(not torch.equal(x, y) for x, y in zip(taught[:2], refreshed[:2], strict=True))):
            raise RuntimeError("Evaluation diagnostics changed the C4 forecast")
        # GT-only graph reconstruction; this chart never initializes/updates inference.
        gt_chart = chart_at(q[0, frame-1])
        reconstruction = (gt_chart.reconstruct(gt_chart.coordinates(q[0, frame])) - q[0, frame]).square().mean().item()
        info, teacher_info = diagnosed[2][0], refreshed[2][0]
        info["gt_next_chart_reconstruction_mse"] = reconstruction
        diagnostics.append(info)
        teacher_diagnostics.append({
            "horizon": h, "prediction_horizon": 1, "target_frame_index": frame,
            "action_index": frame - 1, "observed_prefix_frame_indices": list(range(frame-4, frame)),
            "q_mse": (taught[0][0] - target[h-1]).square().mean().item(),
            "p_sg_label_mse": (taught[1][0] - ref[h-1]).square().mean().item(),
            "geometry": teacher_info,
        })
    fd, true_fd = zp.diff(dim=0), target.diff(dim=0)
    rms = lambda x: x.square().mean(-1).sqrt()
    consistency = zp[1:] - zp[:-1] - (pp[1:] + pp[:-1]) * .5
    row = {
        "episode": uid, "split": split, "seconds_rollout": elapsed,
        "mse": (zp - target).square().mean(-1).tolist(),
        "one_mse": (one - target).square().mean(-1).tolist(),
        "copy_mse": (q[0, 3:-1] - target).square().mean(-1).tolist(),
        "v_ratio": (rms(pp) / ref_speed.clamp_min(1e-12)).tolist(),
        "v_reference_rms": ref_speed.tolist(),
        "velocity_cosine": F.cosine_similarity(pp, ref, dim=-1).tolist(),
        "qp_consistency": rms(consistency).tolist(), "geometry": diagnostics,
        "trajectory_velocity_ratio": (rms(fd) / rms(true_fd).clamp_min(1e-12)).tolist(),
        "trajectory_velocity_cosine": F.cosine_similarity(fd, true_fd, dim=-1).tolist(),
        "predicted_displacement_rms": rms(zp - q[0, 3]).tolist(),
        "target_displacement_rms": rms(target - q[0, 3]).tolist(),
        "velocity_mse": (pp - ref).square().mean(-1).tolist(),
        "trajectory_velocity_mse": (fd - true_fd).square().mean(-1).tolist(),
        "trajectory_vs_sg_ratio": (rms(fd) / rms(ref[1:]).clamp_min(1e-12)).tolist(),
        "trajectory_vs_sg_cosine": F.cosine_similarity(fd, ref[1:], dim=-1).tolist(),
        "trajectory_vs_sg_mse": (fd - ref[1:]).square().mean(-1).tolist(),
        "teacher_geometry": [],  # Keep the published native score schema unchanged.
    }
    # Native lehami_loss accumulates seven per-step FP32 MSEs, then divides.
    # Do not substitute an average of Python floats or a differently reduced MSE.
    q_losses = [F.mse_loss(opened[h][0], target[h][None]) for h in range(7)]
    p_losses = [F.mse_loss(opened[h][1], ref[h][None]) for h in range(7)]
    native_pos, native_mom = sum(q_losses) / 7, sum(p_losses) / 7
    diagnostic_row = {
        "episode": uid, "split": split,
        "open_loop": [{"horizon": h, "prediction_horizon": h, "target_frame_index": h+3,
                       "action_index": h+2, "observed_prefix_frame_indices": [0, 1, 2, 3],
                       "native_loss_target": h <= 7, "q_mse": row["mse"][h-1],
                       "p_sg_label_mse": row["velocity_mse"][h-1], "geometry": info}
                      for h, info in enumerate(diagnostics, 1)],
        "teacher_one_step": teacher_diagnostics,
        "native_seven_target_objective": {
            "target_frame_indices": list(range(4, 11)), "action_indices": list(range(3, 10)),
            "position_mse_by_horizon": [value.item() for value in q_losses],
            "phase_sg_mse_by_horizon": [value.item() for value in p_losses],
            "position": native_pos.item(), "phase": native_mom.item(),
            "loss": (native_pos + native_mom).item(),
            "scope": "label-only evaluation of self-fed predictions; native training loss is unmodified",
        },
    }
    return row, diagnostic_row


def source_files(native, c4, data):
    modules = {"runner": Path(__file__), "loader": Path(data.__file__),
               "lc6p_train": Path(native.__file__), "lc6p_common": Path(native.P.__file__),
               "lc6p_models": Path(native.M.__file__), "lh_common": Path(native.C.__file__)}
    vendor_root = Path(c4.__file__).resolve().parent
    modules["lc6p_c4"] = Path(c4.__file__)
    for path in sorted((vendor_root / "c4_vendor").rglob("*.py")):
        modules[path.relative_to(vendor_root).as_posix()] = path
    for name in ("lehami.derivative", "models.vit", "models.proprio"):
        modules[name] = Path(sys.modules[name].__file__)
    return {name: digest(path) for name, path in modules.items()}


def execute(args, cfg, out, manifest):
    import m4_c4_pilot_data as data

    native = data.bootstrap(args.work_root, args.token_bundle)
    import lc6p_c4 as c4  # Installs ONLY the pinned vendored scene_physics package.
    from lehami.derivative import p_causal_last, p_interp_series
    from scene_physics.baselines.ptc_geometry_coupled import make_model, training_losses, rollout
    from scene_physics.research.covariant_geometry import TrainingLatentGeometry

    schedule = schedule_identity(native, cfg)
    saved, ref_identity = reference_checkpoint(args.reference_checkpoint, schedule)
    train, validation, test, input_identity = data.load(cfg, args.work_root, args.token_bundle)
    cohort = cohort_identity(train, validation, test)
    validate_reference_inputs(saved, ref_identity, input_identity, cohort["sha256"])
    manifest.update(input_identity=input_identity, input_identity_sha256=canonical_digest(input_identity),
                    cohort=cohort, schedule=schedule, reference=ref_identity)
    qtrain, atrain = (torch.stack(items) for items in zip(*[(q, a) for _, _, q, a in train], strict=True))
    geom = cfg["geometry"]
    bank = TrainingLatentGeometry(qtrain.flatten(0, 1), split="train", neighbor_count=geom["neighbors"],
                                  rank=geom["rank"], ridge=geom["ridge"])
    chart_at, substeps = bank.chart_at_point, geom["substeps"]
    model = make_model(native, cfg["seed"])
    manifest.update(code_sha256=source_files(native, c4, data), c4_source_identity=c4.source_identity(),
                    native_source_reference="9ffa169c9aaae8a485bdae666254d63c065ae591",
                    initial_model_tensors_sha256=native.C.tensors_sha256(model.state_dict()))
    optimizer = torch.optim.AdamW(model.parameters(), lr=native.LR, weight_decay=native.WD)
    trace, val_curve, evaluations = [], [], []
    training_seconds = 0.0

    def validate(update):
        with numerical_evidence(out, mode="C4", stage="validation", optimizer_update=update):
            val_curve.append(common_validation(model, validation, chart_at, p_causal_last, p_interp_series,
                                               rollout, substeps, update))
            # One fixed held-out clip, never a sampled/reselected monitoring set.
            with evaluation_state(model):
                diagnostic = score(model, validation[0], chart_at, p_causal_last, p_interp_series,
                                   rollout, substeps)[1]
            monitoring = {"update": update, "cohort": "validation", "selection": "validation[0], fixed loader order",
                          "common_validation": val_curve[-1], "episodes": [diagnostic]}
            record(out / f"diagnostics_validation_{update:03d}.json", monitoring)
            evaluations.append(monitoring)

    for index, batch, lr in training_plan(native, len(train), cfg):
        if index in cfg["validation_updates"]:
            validate(index)
        model.train()
        start = perf_counter()
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        ids = [train[i][0] for i in batch]
        with numerical_evidence(out, mode="C4", stage="train", optimizer_update=index+1, train_ids=ids):
            parts = training_losses(model, qtrain[batch], atrain[batch], p_causal_last, p_interp_series,
                                    chart_at, substeps)
            values = {k: v.item() for k, v in parts.items()}
            if not all(map(math.isfinite, values.values())):
                raise FloatingPointError(f"C4: nonfinite loss at optimizer index {index}")
            parts["loss"].backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), native.CLIP_NORM, error_if_nonfinite=True)
        optimizer.step()
        training_seconds += perf_counter() - start
        trace.append({"update": index+1, **values, "aux_weighted": 0.0,
                      "gradient_l2_before_clip": gn.item(), "lr": lr, "train_ids": ids})
    if len(trace) != 128:
        raise RuntimeError("Native sampler did not produce the exact 128-update pilot")
    validate(128)
    checkpoint = {"model": model.state_dict(), "updates": 128, "seed": cfg["seed"],
                  "mode": "C4", "schedule": schedule, "cohort_sha256": cohort["sha256"]}
    torch.save(checkpoint, out / "C4.pt")
    parity = ref_identity
    if saved is not None:
        parity = {**ref_identity, **checkpoint_parity(checkpoint["model"], saved)}
    model.eval()
    scores, diagnostic_episodes = [], []
    for ep in test:
        with numerical_evidence(out, mode="C4", stage="evaluation", optimizer_update=128, episode=ep[0]):
            with evaluation_state(model):
                row, diagnostic_row = score(model, ep, chart_at, p_causal_last, p_interp_series, rollout, substeps)
        scores.append(row)
        diagnostic_episodes.append(diagnostic_row)
    evaluations.append({"update": 128, "cohort": "test", "episodes": diagnostic_episodes})
    record(out / "diagnostics.json", {
        "mode": "C4", "oracle": False, "monitoring": SCOPE["diagnostics"],
        "units": {"q": "dimensionless normalized latent", "p": "latent/model-step, independent phase",
                  "path_parameter": "dimensionless s in [0,1]", "physical_coordinates": "none"},
        "indexing": "zero-based q/action indices; h=1 predicts q4 from q0..q3 with action3",
        "sg_labels": "native p_interp_series(q,1); evaluator labels ONLY, never forecast inputs",
        "evaluations": evaluations,
    })
    record(out / "result.json", {
        "config": cfg, "environment": "cloth", "mode": "C4", "scope": SCOPE,
        "input_identity": input_identity, "cohort_sha256": cohort["sha256"],
        "train_episode_ids": [ep[0] for ep in train], "validation_episode_ids": [ep[0] for ep in validation],
        "checkpoint_parity": parity,
        "arms": {"C4": {"train_curve": trace, "validation_curve": val_curve,
                         "train_seconds": training_seconds, "n_params": sum(p.numel() for p in model.parameters()),
                         "aux": {"weight": 0.0}, "episodes": scores}},
    })
    return 0 if saved is None or parity["bitwise_equal"] else 3


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Fresh, nonexistent output directory")
    parser.add_argument("--token-bundle", type=Path, help="Private precomputed normalized token/action NPZ")
    parser.add_argument("--reference-checkpoint", type=Path, help="Authenticated C4 endpoint, compared only after training")
    args = parser.parse_args(argv)
    cfg = read_config(args.config)
    args.work_root = args.work_root.resolve(strict=True)
    args.out = args.out.resolve()
    if args.token_bundle is not None:
        args.token_bundle = args.token_bundle.resolve(strict=True)
    if args.reference_checkpoint is not None:
        args.reference_checkpoint = args.reference_checkpoint.resolve(strict=True)
    os.environ.update(LP_ROOT=str(args.work_root), LH_ROOT=str(args.work_root), DINO_WORK=str(args.work_root),
                      DINO_WM_SDPA="0", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
    torch.set_num_threads(cfg["threads"])
    args.out.mkdir(parents=True, exist_ok=False)
    record(args.out / "config.json", cfg)
    manifest = {
        "schema": "thread0.c4-pilot.v1", "status": "incomplete", "scope": SCOPE,
        "config": cfg, "config_sha256": digest(args.out / "config.json"),
        "supplied_config_sha256": digest(args.config), "config_identity_sha256": canonical_digest(cfg),
        "torch": {"version": str(torch.__version__), "threads": torch.get_num_threads(),
                  "default_dtype": str(torch.get_default_dtype()), "device": "cpu"},
        "python": platform.python_version(), "numpy": np.__version__,
        "isolated_python": bool(sys.flags.isolated),
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "input_mode": "external_bundle" if args.token_bundle is not None else "native_cache",
    }
    start = perf_counter()
    try:
        code = execute(args, cfg, args.out, manifest)
        manifest["status"] = "complete" if code == 0 else "reference_tensor_mismatch"
        manifest["exit_code"] = code
        return code
    finally:
        manifest["elapsed_seconds"] = perf_counter() - start
        manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["output_sha256"] = {path.name: digest(path) for path in sorted(args.out.iterdir()) if path.is_file()}
        record(args.out / "manifest.json", manifest)


if __name__ == "__main__":
    raise SystemExit(main())
