"""C4 fast training, diagnostics hook, stop rules, V-exact-bank, V-hook and profile runner (Option A;
design results/lab/design/20261209_c4_manifold/design.md 1, 6, 8, 11, sha256 deeae281; Lab 2026-12-09; Coder2).

Zero pinned C4 files (thread0-c4-pilot fc3fca0b) are modified on disk.
All runs enforce fp32 with TF32 disabled (matmul.allow_tf32 = False, cudnn.allow_tf32 = False).

Commands:
  vexact   (design 11.1) V-exact-bank:
             (1) neighbor parity on >= 64 real mid4 queries across in-range 0.60, 1.00, 1.60x and out-of-range 4.2x
                 against the unmodified _NativeCacheBank: 24 neighbor indices and order 100% identical (0 mismatches);
             (2) training parity on >= 4 steps (same seed 0 and batch order): per-step loss and parameter gradients
                 within relative 1e-5 between unmodified _NativeCacheBank and VramExactBank.
  vhook    (design 8) V-hook: first N steps (default 400; configurable for synthetic unit tests) with the 200-step
           diagnostic hook ON vs OFF produce bit-identical training losses and final model weights.
  pilot_rel (design 8(b)) Recompute the relative RK4 step-halving ratios on the saved 128-update CPU pilot endpoint
           (C4.pt) over its validation episode without printing raw loss/eval values.
  profile  (design 11.2) Short GPU profile (--steps 10 default, via --stop_after): records bank VRAM load time,
           bank VRAM GiB, per-update wall time (updates 1..N), peak GPU memory GiB, host RSS/MemAvailable GiB,
           and projected hours for 61,170 updates against the 48-hour rule.
  train    (design 1, 6, 8, 11) Full 61,170-step C4 seed 0 training with VramExactBank, the 200-step fixed-batch
           diagnostic hook (8 training clips drawn with numpy default_rng(0)), checkpoint evaluation-set chart
           diagnostics (1.00, 0.60, 1.60, 4.2, 2.48, 0.10x), and the 1.3 stop rules:
             - non-finite loss/parameter/diagnostic -> NONFINITE + status.json ("학습 발산 (step)"), exit 2
             - 3 consecutive diagnostic records (600 steps) with dt_halving_rel_max > 1e-2 or
               max_metric_condition > 1e4 -> NUMERICAL_STOP + status.json ("수치 불안정 (step, 양)"), exit 2.
  vrecipe  (design 1.1, 6) Verify a C4 run's config.json and mid4_inputs.json against native PTC_s0, plus initial
           shared tensor sha256 parity.
  pack     (design 6) Pack an outside PRO 6000 / Colab G4 run folder for return/verification with paths sanitized.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c4_vram_bank as VB  # noqa: E402


HALVING_LIMIT = 1e-2
COND_LIMIT = 1e4
CONSEC_LIMIT = 3
DIAG_CLIPS = 8
EVAL_DIAG_SETS = ("nine/ind", "nine/a060", "nine/a160", "pr420/a420", "nine/a248", "ln1/a010")
EVAL_DIAG_EPS = 8
CKPT_STEPS = (53014, 55053, 57092, 59131, 61170)


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for blk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(blk)
    return h.hexdigest()


def write_json(path: Path, obj: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def disable_tf32() -> dict:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return {
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }


def setup_c4_env(work_root: Path):
    """Bootstrap the pinned C4 work_root (m4_train.swap + lc6p_c4) without modifying any file on disk."""
    root = Path(work_root).resolve(strict=True)
    os.environ.update(LP_ROOT=str(root), LH_ROOT=str(root), DINO_WORK=str(root), DINO_WM_SDPA="0")
    for name in ("cloth_mid4", "lc6_patch"):
        p = str(root / "results" / name)
        if p not in sys.path:
            sys.path.insert(0, p)
    import m4_train as MT
    P, LT = MT.swap()
    import lc6p_c4
    return root, MT, P, LT, lc6p_c4


@contextmanager
def isolate_rng_and_model(model: torch.nn.Module, dev: torch.device):
    """Save and restore Python, NumPy, CPU torch, CUDA torch RNG states, training mode, and verify no param/buffer mutated."""
    py_state = random.getstate()
    np_state = np.random.get_state()
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if dev.type == "cuda" and torch.cuda.is_available() else None
    was_training = model.training
    versions = [(t, t._version) for t in (*model.parameters(), *model.buffers())]
    try:
        model.eval()
        yield
    finally:
        model.train(was_training)
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
        if any(t._version != v for t, v in versions):
            raise RuntimeError("Diagnostic hook mutated a model parameter or buffer")


def summarize_diag_rows(rows: list[dict]) -> dict:
    """Summarize per-(step, batch) geometry diagnostic dicts into batch medians and maxima (design 1.2 & 8)."""
    def vals(key):
        out = [float(r[key]) for r in rows if r.get(key) is not None and math.isfinite(float(r[key]))]
        return out

    def med_max(key):
        v = vals(key)
        if not v:
            return {"median": None, "max": None}
        return {"median": float(np.median(v)), "max": float(np.max(v))}

    def min_val(key):
        v = vals(key)
        return float(np.min(v)) if v else None

    nonfinite = sum(
        1 for r in rows for v in r.values()
        if isinstance(v, float) and not math.isfinite(v)
    )
    return {
        "n_step_samples": len(rows),
        "nonfinite_count": nonfinite,
        # (a) Gamma acceleration (design 8a)
        "gamma_coord_l2": med_max("gamma_coord_l2"),
        "gamma_ambient_l2": med_max("gamma_ambient_l2"),
        "gamma_over_eta_sq": med_max("gamma_over_eta_sq"),
        # (b) RK4 step-halving (design 8b)
        "dt_halving_rel_max": med_max("dt_halving_rel_max"),
        "dt_halving_rel_q": med_max("dt_halving_rel_q"),
        "dt_halving_rel_p": med_max("dt_halving_rel_p"),
        "dt_halving_rel_path_vel": med_max("dt_halving_rel_path_vel"),
        "dt_halving_rms": med_max("dt_halving_rms"),
        "dt_halving_velocity_rms": med_max("dt_halving_velocity_rms"),
        "dt_halving_path_velocity_rms": med_max("dt_halving_path_velocity_rms"),
        # (c) metric condition & min eigenvalue (design 8c)
        "max_metric_condition": med_max("max_metric_condition"),
        "min_metric_eigenvalue": {"min": min_val("min_metric_eigenvalue"), **med_max("min_metric_eigenvalue")},
        "metric_condition_init": med_max("metric_condition"),
        # (d) geodesic speed & parallel transport (design 8d)
        "geodesic_speed_relative_error": med_max("geodesic_speed_relative_error"),
        "metric_norm_relative_error": med_max("metric_norm_relative_error"),
        "parallel_transport_ambient_change_rms": med_max("parallel_transport_ambient_change_rms"),
        # (e) chart reconstruction (design 8e)
        "chart_fit_relative_reconstruction_rms": med_max("chart_fit_relative_reconstruction_rms"),
        "chart_reconstruction_rms": med_max("chart_reconstruction_rms"),
        "prefix_reconstruction_rms": med_max("prefix_reconstruction_rms"),
        # (f) coordinate support radius ratio (design 8f)
        "max_coordinate_radius_ratio": med_max("max_coordinate_radius_ratio"),
        "extrapolation_fraction": float(np.mean([1.0 if r.get("chart_radial_extrapolation") else 0.0 for r in rows])) if rows else 0.0,
    }


def make_fixed_diag_batch(LT, ds, tr, dev: torch.device, std, n_clips: int = DIAG_CLIPS):
    """Select `n_clips` fixed training clips using numpy default_rng(0) without touching global RNGs."""
    rng = np.random.default_rng(0)
    pick = rng.choice(len(tr), size=min(n_clips, len(tr)), replace=False)
    clip_ids = [int(tr[i]) for i in sorted(pick.tolist())]
    items = [ds[c] for c in clip_ids]
    batch = {k: torch.stack([it[k] for it in items], dim=0) for k in items[0]}
    with torch.no_grad():
        x, act = LT.prepare(batch, dev, std)
    return clip_ids, x.flatten(2), act


@torch.no_grad()
def run_diag_batch(model, bank, frames_flat: torch.Tensor, act: torch.Tensor) -> dict:
    """Run no_grad rollout(..., diagnose=True) on the fixed 7-step training horizon (frames 0..3 -> 4..10)."""
    from lehami.derivative import p_causal_last
    from scene_physics.baselines import ptc_geometry_coupled as coupled
    from scene_physics.baselines.ptc_geometry_free import GeometryNumericalError

    t0 = time.perf_counter()
    rows = []
    try:
        for _q, _p, step_rows in coupled.rollout(
            model, bank.chart_at_point, frames_flat[:, :4], act[:, 3:frames_flat.shape[1] - 3],
            p_causal_last, substeps=2, diagnose=True,
        ):
            rows.extend(step_rows)
    except GeometryNumericalError as err:
        return {
            "numerical_error": str(err),
            "diagnostics": getattr(err, "diagnostics", {}),
            "nonfinite_count": 1,
            "diag_seconds": round(time.perf_counter() - t0, 3),
        }
    summary = summarize_diag_rows(rows)
    summary["diag_seconds"] = round(time.perf_counter() - t0, 3)
    return summary


@torch.no_grad()
def eval_set_chart_diagnostics(P, LT, bank: VB.VramExactBank, dev: torch.device, n_eps: int = EVAL_DIAG_EPS) -> dict:
    """Design 1.2: at each checkpoint, record chart_fit_relative_reconstruction_rms median and nearest-bank distance median
    across in-range (1.00, 0.60, 1.60) and out-of-range (4.2, 2.48, 0.10) sets."""
    ev_idx = Path(P.EVTOK) / "index.json"
    if not ev_idx.is_file():
        return {"skipped": "no evaltok/index.json on this machine"}
    sets_meta = json.loads(ev_idx.read_text())["sets"]
    std = LT.Standardize("PT", dev)
    out = {}
    for key in EVAL_DIAG_SETS:
        if key not in sets_meta:
            continue
        tok_file = Path(P.EVTOK) / sets_meta[key]["file"]
        if not tok_file.is_file():
            continue
        mm = np.load(tok_file, mmap_mode="r", allow_pickle=False)
        m = min(n_eps, mm.shape[0])
        # Frame index 15 = model frame 3 (last observed prefix frame)
        raw = torch.from_numpy(np.ascontiguousarray(mm[:m, 15])).to(device=dev)
        q = std(raw).reshape(m, -1)
        rows_list = bank.nearest_rows_batch(q)
        charts = bank.charts_at_points(q)
        rel_rms, nn_dists = [], []
        for i, (rows, ch) in enumerate(zip(rows_list, charts)):
            rel_rms.append(float(ch.fit_diagnostics.relative_reconstruction_rms.item()))
            nbr0 = bank._base._normalized(rows[:1]).to(device=dev, dtype=q.dtype)
            nn_dists.append(float((q[i] - nbr0[0]).norm().item()))
        out[key] = {
            "episodes": m,
            "chart_fit_relative_reconstruction_rms_median": float(np.median(rel_rms)),
            "chart_fit_relative_reconstruction_rms_max": float(np.max(rel_rms)),
            "bank_nearest_l2_median": float(np.median(nn_dists)),
            "bank_nearest_l2_max": float(np.max(nn_dists)),
        }
    return out


class NumericalStop(Exception):
    def __init__(self, step: int, kind: str, reason: str, detail: dict):
        super().__init__(reason)
        self.step = step
        self.kind = kind
        self.reason = reason
        self.detail = detail


def install_step_hook(LT, out_dir: Path, diag_every: int, bank_holder: dict, *, enable_eval_sets: bool = True):
    """Wrap LT.step_fn in memory so every `diag_every` completed updates (and at checkpoint steps) it runs the
    isolated no_grad diagnostic hook on the fixed 8-clip batch and enforces the design 1.3 stop rules."""
    orig_step_fn = LT.step_fn
    state = {
        "calls": 0,
        "start_offset": 0,
        "consec_halving": 0,
        "consec_cond": 0,
        "diag_batch": None,
        "diag_clip_ids": None,
        "records": 0,
    }
    diag_log = out_dir / "c4_diag.jsonl"
    # If resuming, count existing completed steps from last.pt if present
    last_pt = out_dir / "last.pt"
    if last_pt.is_file():
        ck = torch.load(last_pt, map_location="cpu", weights_only=False)
        state["start_offset"] = int(ck.get("step", 0))
    if diag_log.is_file():
        # Restore streak counters from previous records <= start_offset
        kept = []
        for line in diag_log.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("kind") == "c4_diag" and int(r["step"]) <= state["start_offset"]:
                kept.append(r)
        diag_log.write_text("".join(json.dumps(r) + "\n" for r in kept))
        for r in kept:
            h_bad = (r.get("dt_halving_rel_max", {}).get("max") or 0.0) > HALVING_LIMIT
            c_bad = (r.get("max_metric_condition", {}).get("max") or 0.0) > COND_LIMIT
            state["consec_halving"] = state["consec_halving"] + 1 if h_bad else 0
            state["consec_cond"] = state["consec_cond"] + 1 if c_bad else 0

    def hooked_step_fn(model, opt, x, act, bank=None):
        vec = orig_step_fn(model, opt, x, act, bank)
        if bank is None or diag_every <= 0:
            return vec
        state["calls"] += 1
        done = state["start_offset"] + state["calls"]
        # Check non-finite model parameters immediately at diagnostic intervals
        if done % diag_every != 0 and done not in CKPT_STEPS:
            return vec
        dev = x.device
        with isolate_rng_and_model(model, dev):
            if state["diag_batch"] is None:
                cfg = json.loads((out_dir / "config.json").read_text())
                ds, tr, _va, _fva = LT.training_data(cfg)
                std = LT.Standardize("PT", dev)
                cids, fx, fa = make_fixed_diag_batch(LT, ds, tr, dev, std, DIAG_CLIPS)
                state["diag_clip_ids"] = cids
                state["diag_batch"] = (fx, fa)
                write_json(out_dir / "c4_diag_clips.json", {"clip_indices": cids, "n_clips": len(cids)})
            param_finite = all(bool(torch.isfinite(p).all()) for p in model.parameters())
            fx, fa = state["diag_batch"]
            summary = run_diag_batch(model, bank, fx, fa)
            rec = {
                "kind": "c4_diag",
                "step": done,
                "utc": utc(),
                "parameters_finite": param_finite,
                **summary,
            }
            if enable_eval_sets and done in CKPT_STEPS and isinstance(bank, VB.VramExactBank):
                rec["eval_sets_chart"] = eval_set_chart_diagnostics(LT.P, LT, bank, dev)
            with diag_log.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            state["records"] += 1

            if not param_finite or "numerical_error" in summary or summary.get("nonfinite_count", 0) > 0:
                (out_dir / "NONFINITE").write_text(f"non-finite parameter or diagnostic at step {done}\n")
                raise NumericalStop(done, "diverged", f"학습 발산 (step {done})", rec)

            h_max = summary["dt_halving_rel_max"]["max"]
            c_max = summary["max_metric_condition"]["max"]
            state["consec_halving"] = state["consec_halving"] + 1 if (h_max is not None and h_max > HALVING_LIMIT) else 0
            state["consec_cond"] = state["consec_cond"] + 1 if (c_max is not None and c_max > COND_LIMIT) else 0

            if state["consec_halving"] >= CONSEC_LIMIT:
                (out_dir / "NUMERICAL_STOP").write_text(f"dt_halving_rel_max > {HALVING_LIMIT} for {CONSEC_LIMIT} records at step {done}\n")
                raise NumericalStop(done, "unstable", f"수치 불안정 (step {done}, RK4 반감 차)", rec)
            if state["consec_cond"] >= CONSEC_LIMIT:
                (out_dir / "NUMERICAL_STOP").write_text(f"max_metric_condition > {COND_LIMIT} for {CONSEC_LIMIT} records at step {done}\n")
                raise NumericalStop(done, "unstable", f"수치 불안정 (step {done}, metric condition)", rec)
        return vec

    LT.step_fn = hooked_step_fn
    return state


# --------------------------------------------------------------------------- Subcommands

def collect_mid4_eval_queries(P, LT, per_set: int = 16) -> tuple[torch.Tensor, list[dict]]:
    """Gather >= 64 real mid4 standardized queries across 0.60, 1.00, 1.60 and 4.2x (design 11.1)."""
    sets = ("nine/a060", "nine/ind", "nine/a160", "pr420/a420")
    ev_idx = Path(P.EVTOK) / "index.json"
    sets_meta = json.loads(ev_idx.read_text())["sets"]
    std = LT.Standardize("PT", "cpu")
    qs, meta = [], []
    frames_pick = (3, 7, 11, 12)  # model frames -> raw frames 15, 35, 55, 60
    eps_needed = math.ceil(per_set / len(frames_pick))
    for s in sets:
        mm = np.load(Path(P.EVTOK) / sets_meta[s]["file"], mmap_mode="r", allow_pickle=False)
        count = 0
        for ep in range(min(eps_needed, mm.shape[0])):
            for mf in frames_pick:
                if count >= per_set:
                    break
                raw = torch.from_numpy(np.ascontiguousarray(mm[ep, mf * 5]))
                q = std(raw[None]).reshape(-1)
                qs.append(q)
                meta.append({"set": s, "episode": ep, "raw_frame": mf * 5})
                count += 1
    return torch.stack(qs, dim=0), meta


def cmd_vexact(a) -> int:
    """Design 11.1 V-exact-bank: (1) 100% neighbor index & order match on >= 64 real/supplied queries across 0.60, 1.00, 1.60, 4.2x,
    (2) 4-step training loss and parameter gradient relative difference <= 1e-5."""
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    tf32_rec = disable_tf32()
    root, MT, P, LT, lc6p_c4 = setup_c4_env(a.work_root)
    import lc6p_c4_bank as orig_bank_mod
    dev = torch.device(a.device)
    bank_dev = torch.device(a.bank_device) if a.bank_device else dev

    if a.reduced_core:
        LT.M.CORE_KW.update(depth=1, heads=2, dim_head=8, mlp_dim=32)

    cfg = {"kind": "PT", "arm": "C", "seed": 0, "batch": a.batch, "clip": 13, "max_clips": a.max_clips}
    ds, tr, va, full_va = LT.training_data(cfg)
    ref_bank = orig_bank_mod.open_bank(LT, ds, tr, full_va)
    fast_bank = VB.VramExactBank(ref_bank, bank_device=bank_dev, cand_m=a.cand_m)
    fast_bank.ensure_loaded(dev)

    # Part 1: Neighbor parity across >= 64 queries
    if (Path(P.EVTOK) / "index.json").is_file() and not a.synthetic_queries:
        queries, q_meta = collect_mid4_eval_queries(P, LT, per_set=max(16, math.ceil(a.num_queries / 4)))
        query_source = "real_mid4_eval_sets_060_100_160_420"
    else:
        # Synthetic queries covering near-bank (small diffs) and scaled 4.2x out-of-range queries
        rng = np.random.default_rng(0)
        n_q = max(64, a.num_queries)
        pick = rng.choice(len(ref_bank._rows), size=n_q, replace=True)
        base_q = ref_bank._normalized(ref_bank._rows[pick])
        noise = torch.from_numpy(rng.normal(0, 0.05, size=base_q.shape).astype(np.float32))
        scales = torch.ones((n_q, 1), dtype=torch.float32)
        scales[n_q // 2:] = 2.5
        queries = base_q * scales + noise
        q_meta = [{"set": "in" if i < n_q // 2 else "out_scaled", "i": i} for i in range(n_q)]
        query_source = "synthetic_in_and_out_scaled"

    fast_rows = fast_bank.nearest_rows_batch(queries.to(dev))
    mismatches = 0
    per_set_counts = {}
    for i, m_info in enumerate(q_meta):
        s_key = m_info["set"]
        per_set_counts[s_key] = per_set_counts.get(s_key, 0) + 1
        r_ref = ref_bank._nearest_rows(queries[i].cpu())
        r_fast = fast_rows[i]
        if not np.array_equal(r_ref, r_fast):
            mismatches += 1

    # Part 2: >= 4 training steps loss & parameter gradient parity (seed 0, same batch order)
    steps = max(4, a.steps)
    std_cpu = LT.Standardize("PT", torch.device("cpu"))
    loader = LT.make_loader(ds, tr, a.batch, 0, 0, steps, 0, torch.device("cpu"))
    batches = [LT.prepare(b, torch.device("cpu"), std_cpu) for b in loader]
    assert len(batches) == steps

    def run_steps(use_fast: bool):
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(0)
        m = lc6p_c4.build(LT, 0).to(dev)
        m.train()
        opt = torch.optim.AdamW(m.parameters(), lr=LT.LR, weight_decay=LT.WD)
        losses, grad_max_rels = [], []
        b_obj = fast_bank if use_fast else ref_bank
        for s_idx, (bx, bact) in enumerate(batches):
            for g in opt.param_groups:
                g["lr"] = LT.C.lr_at("step", s_idx, 61170, LT.LR)
            bx_d, bact_d = bx.to(dev), bact.to(dev)
            out_d = lc6p_c4.loss(LT, m, bx_d, bact_d, b_obj)
            opt.zero_grad(set_to_none=True)
            out_d["loss"].backward()
            grads = {k: p.grad.detach().cpu().clone() for k, p in m.named_parameters() if p.grad is not None}
            torch.nn.utils.clip_grad_norm_(m.parameters(), LT.CLIP_NORM)
            opt.step()
            losses.append((float(out_d["loss"].detach().cpu().item()), grads))
        return losses

    # Install batched rollout for the fast path, keep unpatched for reference
    ref_trace = run_steps(use_fast=False)
    VB.install_fast_c4(bank_device=bank_dev, cand_m=a.cand_m)
    fast_trace = run_steps(use_fast=True)

    max_loss_rel = 0.0
    max_grad_rel = 0.0
    for (l_ref, g_ref), (l_fast, g_fast) in zip(ref_trace, fast_trace, strict=True):
        l_rel = abs(l_fast - l_ref) / max(abs(l_ref), 1e-12)
        max_loss_rel = max(max_loss_rel, l_rel)
        # Global parameter-vector relative L2 grad difference and per-tensor relative L2 with norm floor
        num_sq = sum((g_fast[k] - g_ref[k]).double().square().sum().item() for k in g_ref)
        den_sq = sum(g_ref[k].double().square().sum().item() for k in g_ref)
        g_rel = math.sqrt(num_sq) / max(math.sqrt(den_sq), 1e-12)
        max_grad_rel = max(max_grad_rel, g_rel)

    passed = (
        len(q_meta) >= 64
        and mismatches == 0
        and steps >= 4
        and max_loss_rel <= 1e-5
        and max_grad_rel <= 1e-5
    )
    rec = {
        "check": "V-exact-bank (design 11.1)",
        "passed": bool(passed),
        "cand_m": a.cand_m,
        "device": str(dev),
        "bank_device": str(bank_dev),
        "bank_rows": fast_bank.row_count,
        "bank_load_seconds": round(fast_bank.load_seconds, 3),
        "bank_vram_gib": round(fast_bank.bank_vram_gib, 3),
        "precision": tf32_rec,
        "neighbor_check": {
            "query_source": query_source,
            "num_queries": len(q_meta),
            "per_set_counts": per_set_counts,
            "mismatches": mismatches,
            "neighbor_count": 24,
            "passed": len(q_meta) >= 64 and mismatches == 0,
        },
        "training_check": {
            "steps": steps,
            "batch": a.batch,
            "max_clips": a.max_clips,
            "reduced_core": bool(a.reduced_core),
            "max_loss_rel_diff": max_loss_rel,
            "max_grad_l2_rel_diff": max_grad_rel,
            "tolerance": 1e-5,
            "passed": steps >= 4 and max_loss_rel <= 1e-5 and max_grad_rel <= 1e-5,
        },
        "code_sha256": {
            "c4_vram_bank.py": sha256_file(HERE / "c4_vram_bank.py"),
            "c4_fast_run.py": sha256_file(Path(__file__)),
        },
        "utc": utc(),
    }
    write_json(out, rec)
    print(f"V-exact-bank: passed={rec['passed']} queries={len(q_meta)} mismatches={mismatches} steps={steps}", flush=True)
    return 0 if rec["passed"] else 3


def cmd_vhook(a) -> int:
    """Design 8 V-hook: compare training with the diagnostic hook ON vs OFF; training loss records and final model
    weights must be bit-identical."""
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    disable_tf32()
    work_dir = Path(a.scratch_dir)
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)

    def run_arm(name: str, with_hook: bool) -> Path:
        rdir = work_dir / f"{name}_s0"
        code = f"""
import os, sys
sys.path.insert(0, {str(HERE)!r})
import c4_fast_run as R, c4_vram_bank as VB
R.disable_tf32()
root, MT, P, LT, lc6p_c4 = R.setup_c4_env({str(a.work_root)!r})
if {bool(a.reduced_core)!r}:
    LT.M.CORE_KW.update(depth=1, heads=2, dim_head=8, mlp_dim=32)
holder = VB.install_fast_c4(bank_device={a.device!r}, cand_m={a.cand_m})
if {with_hook!r}:
    R.install_step_hook(LT, R.Path({str(rdir)!r}), {a.diag_every}, holder, enable_eval_sets=False)
argv = ["train", "--kind", "PT", "--arm", "C", "--c4", "--seed", "0", "--batch", "{a.batch}", "--clip", "13",
        "--steps", "61170", "--stop_after", "{a.steps}", "--log_every", "{a.log_every}", "--val_every", "0",
        "--save_every", "{a.steps}", "--workers", "0", "--device", {a.device!r}, "--max_clips", "{a.max_clips}",
        "--out", {str(rdir)!r}]
sys.exit(LT.main(argv))
"""
        p = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(f"vhook {name} failed rc={p.returncode}: {p.stderr[-600:]}")
        return rdir

    try:
        off_dir = run_arm("off", False)
        on_dir = run_arm("on", True)
        off_logs = [json.loads(l) for l in (off_dir / "log.jsonl").read_text().splitlines() if l.strip()]
        on_logs = [json.loads(l) for l in (on_dir / "log.jsonl").read_text().splitlines() if l.strip()]
        keys = ("step", "lr", "loss", "pred_loss", "pos_loss", "mom_loss", "sigreg_loss", "std_p", "std_q", "grad_norm", "action_nan_in_loss_steps")
        logs_bit_equal = len(off_logs) == len(on_logs) and len(off_logs) > 0 and all(
            [r1[k] for k in keys] == [r2[k] for k in keys] for r1, r2 in zip(off_logs, on_logs)
        )
        ck_off = torch.load(off_dir / "last.pt", map_location="cpu", weights_only=False)["model"]
        ck_on = torch.load(on_dir / "last.pt", map_location="cpu", weights_only=False)["model"]
        weights_bit_equal = ck_off.keys() == ck_on.keys() and all(torch.equal(ck_off[k], ck_on[k]) for k in ck_off)
        diag_records = [json.loads(l) for l in (on_dir / "c4_diag.jsonl").read_text().splitlines() if l.strip()]
        expected_diag = a.steps // a.diag_every
        diag_ok = len(diag_records) == expected_diag and all(
            r["gamma_coord_l2"]["max"] is not None and r["dt_halving_rel_max"]["max"] is not None
            for r in diag_records
        )
    finally:
        if not a.keep_scratch:
            shutil.rmtree(work_dir, ignore_errors=True)

    passed = bool(logs_bit_equal and weights_bit_equal and diag_ok)
    rec = {
        "check": "V-hook (design 8)",
        "passed": passed,
        "steps": a.steps,
        "log_every": a.log_every,
        "diag_every": a.diag_every,
        "batch": a.batch,
        "max_clips": a.max_clips,
        "reduced_core": bool(a.reduced_core),
        "logs_bit_equal": logs_bit_equal,
        "weights_bit_equal": weights_bit_equal,
        "diag_records_written": len(diag_records),
        "diag_records_expected": expected_diag,
        "utc": utc(),
    }
    write_json(out, rec)
    print(f"V-hook: passed={passed} logs_bit_equal={logs_bit_equal} weights_bit_equal={weights_bit_equal} diag_records={len(diag_records)}", flush=True)
    return 0 if passed else 3


def cmd_pilot_rel(a) -> int:
    """Design 8(b): recompute the relative RK4 step-halving ratios on the saved 128-update CPU pilot C4.pt."""
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    disable_tf32()
    root = Path(a.work_root).resolve(strict=True)
    sys.path.insert(0, str(root / "results" / "cloth_mid4"))
    import m4_c4_pilot as pilot
    import m4_c4_pilot_data as pdata

    native = pdata.bootstrap(root, None)
    import lc6p_c4  # noqa: F401
    VB.install_fast_c4(bank_device="cpu", cand_m=DEFAULT_CAND)
    from lehami.derivative import p_causal_last
    from scene_physics.baselines.ptc_geometry_coupled import make_model, rollout
    from scene_physics.research.covariant_geometry import TrainingLatentGeometry

    cfg = pilot.read_config(Path(a.pilot_dir) / "config.json")
    train, validation, _test, _id = pdata.load(cfg, root, None)
    qtrain = torch.stack([q for _, _, q, _ in train])
    geom = cfg["geometry"]
    bank = TrainingLatentGeometry(qtrain.flatten(0, 1), split="train",
                                  neighbor_count=geom["neighbors"], rank=geom["rank"], ridge=geom["ridge"])
    ck = torch.load(Path(a.pilot_dir) / "C4.pt", map_location="cpu", weights_only=False)
    model = make_model(native, cfg["seed"])
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    rows = []
    with torch.no_grad():
        for _uid, _sp, q, act in validation:
            for _qp, _pp, srows in rollout(model, bank.chart_at_point, q[None, :4], act[None, 3:-1],
                                           p_causal_last, substeps=geom["substeps"], diagnose=True):
                rows.extend(srows)
    summary = summarize_diag_rows(rows)
    rec = {
        "what": "pilot 128-update relative RK4 step-halving and Christoffel diagnostics (design 8b)",
        "pilot_c4_pt_sha256": sha256_file(Path(a.pilot_dir) / "C4.pt"),
        "validation_episodes": len(validation),
        "summary": summary,
        "within_stop_thresholds": bool(
            (summary["dt_halving_rel_max"]["max"] or 0.0) <= HALVING_LIMIT
            and (summary["max_metric_condition"]["max"] or 0.0) <= COND_LIMIT
        ),
        "utc": utc(),
    }
    write_json(out, rec)
    print(f"pilot_rel written -> {out} (within_stop_thresholds={rec['within_stop_thresholds']})", flush=True)
    return 0


DEFAULT_CAND = VB.DEFAULT_CAND_M


def rss_and_avail_gib() -> dict:
    out = {"rss_gib": None, "mem_available_gib": None}
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                out["rss_gib"] = round(int(line.split()[1]) / (1024 ** 2), 2)
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                out["mem_available_gib"] = round(int(line.split()[1]) / (1024 ** 2), 2)
    except OSError:
        pass
    return out


def cmd_profile(a) -> int:
    """Design 11.2: short GPU/CPU profile (--steps 10 default) recording bank load time, step times, VRAM, RAM, and 48h projection."""
    out_json = Path(a.out)
    if out_json.exists():
        raise SystemExit(f"{out_json} exists: never overwritten")
    tf32_rec = disable_tf32()
    root, MT, P, LT, lc6p_c4 = setup_c4_env(a.work_root)
    if a.reduced_core:
        LT.M.CORE_KW.update(depth=1, heads=2, dim_head=8, mlp_dim=32)
    dev = torch.device(a.device)
    bank_dev = torch.device(a.bank_device) if a.bank_device else dev
    holder = VB.install_fast_c4(bank_device=bank_dev, cand_m=a.cand_m)

    run_dir = Path(a.run_dir) if a.run_dir else out_json.parent / (out_json.stem + "_run_s0")
    if run_dir.exists():
        raise SystemExit(f"{run_dir} exists: pass a fresh --run_dir")

    orig_step_fn = LT.step_fn
    step_times = []
    t_prev = [None]

    def timed_step_fn(model, opt, x, act, bank=None):
        if bank is not None and isinstance(bank, VB.VramExactBank):
            bank.ensure_loaded(x.device)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        v = orig_step_fn(model, opt, x, act, bank)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        step_times.append(time.perf_counter() - t0)
        return v

    LT.step_fn = timed_step_fn
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    rec_in = run_dir / "mid4_inputs.json"
    inputs = MT.inputs_record()

    def write_receipt():
        if not rec_in.exists():
            P.write_json(rec_in, inputs)

    argv = [
        "train", "--kind", "PT", "--arm", "C", "--c4", "--seed", "0",
        "--batch", str(a.batch), "--clip", "13", "--steps", "61170",
        "--stop_after", str(a.steps), "--log_every", str(a.steps), "--val_every", "0",
        "--save_every", str(a.steps), "--workers", str(a.workers), "--device", a.device,
        "--max_clips", str(a.max_clips), "--out", str(run_dir),
    ]
    t_wall0 = time.perf_counter()
    rc = LT.main(argv, on_admitted=write_receipt)
    wall_s = time.perf_counter() - t_wall0
    if rc != 0:
        raise SystemExit(f"profile training exited with {rc}")

    vb = holder["active_bank"]
    steady = step_times[1:] if len(step_times) > 1 else step_times
    mean_s = float(np.mean(steady))
    proj_h = 61170.0 * mean_s / 3600.0
    peak_gib = round(torch.cuda.max_memory_allocated(dev) / (1024 ** 3), 2) if dev.type == "cuda" else None
    reserved_gib = round(torch.cuda.max_memory_reserved(dev) / (1024 ** 3), 2) if dev.type == "cuda" else None
    prof = {
        "what": "Option A VramExactBank profile (design 11.2)",
        "steps": a.steps,
        "batch": a.batch,
        "workers": a.workers,
        "cand_m": a.cand_m,
        "device": str(dev),
        "gpu_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else None,
        "gpu_total_gib": round(torch.cuda.get_device_properties(dev).total_memory / (1024 ** 3), 2) if dev.type == "cuda" else None,
        "precision": tf32_rec,
        "bank_rows": vb.row_count if vb else None,
        "bank_load_seconds": round(vb.load_seconds, 3) if vb else None,
        "bank_vram_gib": round(vb.bank_vram_gib, 3) if vb else None,
        "step_seconds": [round(x, 4) for x in step_times],
        "first_step_seconds": round(step_times[0], 4) if step_times else None,
        "steady_mean_step_seconds": round(mean_s, 4),
        "projected_hours_61170": round(proj_h, 2),
        "within_48_hours": bool(proj_h <= 48.0),
        "gpu_peak_allocated_gib": peak_gib,
        "gpu_peak_reserved_gib": reserved_gib,
        **rss_and_avail_gib(),
        "total_wall_seconds": round(wall_s, 2),
        "utc": utc(),
    }
    write_json(out_json, prof)
    if not a.keep_run:
        shutil.rmtree(run_dir, ignore_errors=True)
    print(
        f"profile: bank_load={prof['bank_load_seconds']}s step1={prof['first_step_seconds']}s "
        f"steady={prof['steady_mean_step_seconds']}s/step projected={prof['projected_hours_61170']}h "
        f"within_48h={prof['within_48_hours']} peak_vram={peak_gib}GiB",
        flush=True,
    )
    return 0


def cmd_train(a) -> int:
    """Design 1, 6, 8, 11: C4 seed 0 training with VramExactBank, 200-step diagnostic hook, and stop rules."""
    tf32_rec = disable_tf32()
    root, MT, P, LT, lc6p_c4 = setup_c4_env(a.work_root)
    if a.reduced_core:
        LT.M.CORE_KW.update(depth=1, heads=2, dim_head=8, mlp_dim=32)
    dev = torch.device(a.device)
    bank_dev = torch.device(a.bank_device) if a.bank_device else dev
    out_dir = Path(a.out) if a.out else Path(MT.ROOT) / "train_runs" / "cloth_mid4" / f"PTC_C4_s{a.seed}"
    if not out_dir.name.endswith(f"_s{a.seed}"):
        raise SystemExit(f"--out {out_dir} must end with _s{a.seed}")
    rdir = Path(a.records_dir) if a.records_dir else out_dir

    holder = VB.install_fast_c4(bank_device=bank_dev, cand_m=a.cand_m)
    install_step_hook(LT, out_dir, a.diag_every, holder, enable_eval_sets=not a.no_eval_sets)

    # Record initial model tensor sha256 (V-out-init, design 6) before training
    init_m = lc6p_c4.build(LT, a.seed)
    init_all_sha = LT.C.tensors_sha256({k: v.reshape(-1) for k, v in init_m.state_dict().items()})
    init_shared_sha = LT.C.tensors_sha256({k: v.reshape(-1) for k, v in init_m.shared_state().items()})
    del init_m

    rdir.mkdir(parents=True, exist_ok=True)
    write_json(rdir / "precision.json", {
        **tf32_rec,
        "rule": "design 6 & 11: fp32 with TF32 off",
        "cand_m": a.cand_m,
        "diag_every": a.diag_every,
        "initial_model_tensors_sha256": init_all_sha,
        "initial_shared_tensors_sha256": init_shared_sha,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "utc": utc(),
    })

    rec_in = out_dir / "mid4_inputs.json"
    inputs = MT.inputs_record()
    if rec_in.exists():
        saved_in = json.loads(rec_in.read_text())
        bad = [k for k in set(saved_in) | set(inputs) if k != "utc" and saved_in.get(k) != inputs.get(k)]
        if bad:
            raise SystemExit(f"mid4 input mismatch: {', '.join(sorted(bad))}")

    def write_receipt():
        if not rec_in.exists():
            P.write_json(rec_in, inputs)
        cmd_rec = {
            "seed": a.seed, "batch": a.batch, "clip": 13, "steps": a.steps,
            "ckpt_steps": a.ckpt_steps, "log_every": a.log_every, "diag_every": a.diag_every,
            "cand_m": a.cand_m, "workers": a.workers, "device": a.device, "bank_device": str(bank_dev),
            "precision": "fp32_tf32_off", "c4": True,
            "c4_source": lc6p_c4.source_identity(),
            "code_sha256": {
                "c4_vram_bank.py": sha256_file(HERE / "c4_vram_bank.py"),
                "c4_fast_run.py": sha256_file(Path(__file__)),
            },
            "utc": utc(),
        }
        write_json(rdir / "cmd.json", cmd_rec)

    argv = [
        "train", "--kind", "PT", "--arm", "C", "--c4",
        "--seed", str(a.seed), "--batch", str(a.batch), "--clip", "13",
        "--steps", str(a.steps), "--ckpt_steps", a.ckpt_steps,
        "--log_every", str(a.log_every), "--val_every", str(a.val_every),
        "--val_batches", str(a.val_batches), "--save_every", str(a.save_every),
        "--workers", str(a.workers), "--device", a.device,
        "--max_clips", str(a.max_clips), "--out", str(out_dir),
    ]
    if a.stop_after is not None:
        argv += ["--stop_after", str(a.stop_after)]
    if a.resume:
        argv.append("--resume")

    try:
        rc = LT.main(argv, on_admitted=write_receipt)
    except NumericalStop as stop:
        status = {
            "status": stop.kind,
            "label": stop.reason,
            "step": stop.step,
            "rule": "design 1.3: counts as gate failure",
            "utc": utc(),
        }
        write_json(rdir / "status.json", status)
        if out_dir != rdir:
            write_json(out_dir / "status.json", status)
        print(f"C4 STOPPED ({stop.reason})", flush=True)
        return 2
    except SystemExit as exc:
        if (out_dir / "NONFINITE").exists():
            status = {
                "status": "diverged",
                "label": f"학습 발산 ({(out_dir / 'NONFINITE').read_text().strip()})",
                "rule": "design 1.3: counts as gate failure",
                "utc": utc(),
            }
            write_json(rdir / "status.json", status)
            if out_dir != rdir:
                write_json(out_dir / "status.json", status)
            return 2
        raise
    return rc


def cmd_vrecipe(a) -> int:
    """Design 1.1 & 6: check C4 config.json and mid4_inputs.json against native PTC_s0."""
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    run = Path(a.run)
    ref = Path(a.ref)
    c = json.loads((run / "config.json").read_text())
    c0 = json.loads((ref / "config.json").read_text())
    inp = json.loads((run / "mid4_inputs.json").read_text())
    inp0 = json.loads((ref / "mid4_inputs.json").read_text())

    allowed_cfg = {
        "c4", "c4_source", "c4_bank", "loop", "train_action_mapping_sha256",
        "code_sha256", "device", "host", "started_utc",
    }
    diff_cfg = sorted(k for k in set(c) | set(c0) if c.get(k, "<missing>") != c0.get(k, "<missing>"))
    bad_cfg = [k for k in diff_cfg if k not in allowed_cfg]

    allowed_inp = {"cache", "stats", "actions_h5", "m4_train_sha256", "lc6p_train_sha256", "utc"}
    diff_inp = sorted(k for k in set(inp) | set(inp0) if inp.get(k, "<missing>") != inp0.get(k, "<missing>"))
    bad_inp = [k for k in diff_inp if k not in allowed_inp]

    shared_eq = c.get("shared_tensors_sha256") == c0.get("shared_tensors_sha256")
    cache_eq = inp.get("cache_index_sha256") == inp0.get("cache_index_sha256")
    stats_eq = inp.get("stats_sha256") == inp0.get("stats_sha256")
    map_eq = inp.get("actions_json_sha256") == inp0.get("actions_json_sha256")

    passed = bool(
        c.get("c4") is True and not bad_cfg and not bad_inp
        and shared_eq and cache_eq and stats_eq and map_eq
    )
    rec = {
        "check": "V-recipe / V-out-recipe (design 1.1 & 6)",
        "passed": passed,
        "config_keys_differing": diff_cfg,
        "config_not_allowed": bad_cfg,
        "inputs_keys_differing": diff_inp,
        "inputs_not_allowed": bad_inp,
        "shared_tensors_equal": shared_eq,
        "cache_index_equal": cache_eq,
        "stats_equal": stats_eq,
        "actions_mapping_equal": map_eq,
        "c4_bank_sha256": c.get("c4_bank", {}).get("sha256") if isinstance(c.get("c4_bank"), dict) else None,
        "utc": utc(),
    }
    write_json(out, rec)
    print(f"V-recipe: passed={passed} bad_cfg={bad_cfg} bad_inp={bad_inp}", flush=True)
    return 0 if passed else 3


def path_subs() -> list[tuple[str, str]]:
    pairs = []
    for var in ("DINO_WORK", "DATASET_DIR", "HOME"):
        v = os.environ.get(var)
        if v:
            for form in {str(Path(v).resolve()), v.rstrip("/")}:
                if len(form) > 1:
                    pairs.append((form, f"${var}"))
    return sorted(pairs, key=lambda kv: -len(kv[0]))


def sanitize_copy(src: Path, dst: Path, subs: list[tuple[str, str]]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix in {".json", ".jsonl", ".log", ".txt"}:
        t = src.read_text(errors="replace")
        for k, v in subs:
            t = t.replace(k, v)
        dst.write_text(t)
    else:
        shutil.copy2(src, dst)


def cmd_pack(a) -> int:
    """Design 6: pack a finished or stopped C4 run folder for return, sanitizing local paths."""
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    run = Path(a.run)
    rdir = Path(a.records_dir) if a.records_dir else run
    stopped = (rdir / "status.json").exists() or (run / "status.json").exists()
    need = [run / "config.json", run / "mid4_inputs.json"]
    if not stopped:
        need += [run / "log.jsonl", *[run / f"weights_step{s}.pt" for s in CKPT_STEPS]]
    elif (run / "log.jsonl").exists():
        need.append(run / "log.jsonl")
    if (run / "c4_diag.jsonl").exists():
        need.append(run / "c4_diag.jsonl")
    miss = [str(p) for p in need if not p.exists()]
    if miss:
        raise SystemExit(f"pack missing files: {miss}")
    out.mkdir(parents=True)
    (out / "runs").mkdir()
    subs = path_subs()
    for p in need + sorted(run.glob("*.json")):
        if p.is_file():
            sanitize_copy(p, out / p.name, subs)
    if rdir != run and rdir.is_dir():
        for p in sorted(rdir.glob("*.json")):
            sanitize_copy(p, out / "runs" / p.name, subs)
    for extra in (a.token_sample, a.outside_cache):
        if extra and Path(extra).is_file():
            sanitize_copy(Path(extra), out / Path(extra).name, subs)
    env_lines = [
        f"python {platform.python_version()}",
        f"torch {torch.__version__}",
        f"torch CUDA {torch.version.cuda}",
        f"cards visible {torch.cuda.device_count()}",
    ]
    for k in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(k)
        env_lines.append(f"card {k}: {torch.cuda.get_device_name(k)}, {p.total_memory // (1024 ** 2)} MiB")
    (out / "env.txt").write_text("\n".join(env_lines) + "\n")
    files = sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file())
    (out / "SHA256SUMS").write_text("".join(f"{sha256_file(out / f)}  {f}\n" for f in files))
    print(f"pack: {len(files)} files -> {out}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    sub = ap.add_subparsers(dest="cmd", required=True)

    ve = sub.add_parser("vexact")
    ve.add_argument("--work_root", required=True)
    ve.add_argument("--out", required=True)
    ve.add_argument("--device", default="cpu")
    ve.add_argument("--bank_device", default="")
    ve.add_argument("--cand_m", type=int, default=DEFAULT_CAND)
    ve.add_argument("--num_queries", type=int, default=64)
    ve.add_argument("--steps", type=int, default=4)
    ve.add_argument("--batch", type=int, default=2)
    ve.add_argument("--max_clips", type=int, default=0)
    ve.add_argument("--reduced_core", action="store_true")
    ve.add_argument("--synthetic_queries", action="store_true")

    vh = sub.add_parser("vhook")
    vh.add_argument("--work_root", required=True)
    vh.add_argument("--out", required=True)
    vh.add_argument("--scratch_dir", required=True)
    vh.add_argument("--device", default="cpu")
    vh.add_argument("--cand_m", type=int, default=DEFAULT_CAND)
    vh.add_argument("--steps", type=int, default=400)
    vh.add_argument("--log_every", type=int, default=200)
    vh.add_argument("--diag_every", type=int, default=200)
    vh.add_argument("--batch", type=int, default=8)
    vh.add_argument("--max_clips", type=int, default=0)
    vh.add_argument("--reduced_core", action="store_true")
    vh.add_argument("--keep_scratch", action="store_true")

    pr = sub.add_parser("pilot_rel")
    pr.add_argument("--work_root", required=True)
    pr.add_argument("--pilot_dir", required=True)
    pr.add_argument("--out", required=True)

    pf = sub.add_parser("profile")
    pf.add_argument("--work_root", required=True)
    pf.add_argument("--out", required=True)
    pf.add_argument("--run_dir", default="")
    pf.add_argument("--device", default="cuda")
    pf.add_argument("--bank_device", default="")
    pf.add_argument("--cand_m", type=int, default=DEFAULT_CAND)
    pf.add_argument("--steps", type=int, default=10)
    pf.add_argument("--batch", type=int, default=8)
    pf.add_argument("--workers", type=int, default=6)
    pf.add_argument("--max_clips", type=int, default=0)
    pf.add_argument("--reduced_core", action="store_true")
    pf.add_argument("--keep_run", action="store_true")

    tr = sub.add_parser("train")
    tr.add_argument("--work_root", required=True)
    tr.add_argument("--out", default="")
    tr.add_argument("--records_dir", default="")
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--batch", type=int, default=8)
    tr.add_argument("--steps", type=int, default=61170)
    tr.add_argument("--ckpt_steps", default="53014,55053,57092,59131,61170")
    tr.add_argument("--log_every", type=int, default=200)
    tr.add_argument("--diag_every", type=int, default=200)
    tr.add_argument("--val_every", type=int, default=2000)
    tr.add_argument("--val_batches", type=int, default=25)
    tr.add_argument("--save_every", type=int, default=2000)
    tr.add_argument("--workers", type=int, default=6)
    tr.add_argument("--device", default="cuda")
    tr.add_argument("--bank_device", default="")
    tr.add_argument("--cand_m", type=int, default=DEFAULT_CAND)
    tr.add_argument("--max_clips", type=int, default=0)
    tr.add_argument("--stop_after", type=int, default=None)
    tr.add_argument("--resume", action="store_true")
    tr.add_argument("--reduced_core", action="store_true")
    tr.add_argument("--no_eval_sets", action="store_true")

    vr = sub.add_parser("vrecipe")
    vr.add_argument("--run", required=True)
    vr.add_argument("--ref", required=True)
    vr.add_argument("--out", required=True)

    pk = sub.add_parser("pack")
    pk.add_argument("--run", required=True)
    pk.add_argument("--records_dir", default="")
    pk.add_argument("--out", required=True)
    pk.add_argument("--token_sample", default="")
    pk.add_argument("--outside_cache", default="")

    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    dispatch = {
        "vexact": cmd_vexact,
        "vhook": cmd_vhook,
        "pilot_rel": cmd_pilot_rel,
        "profile": cmd_profile,
        "train": cmd_train,
        "vrecipe": cmd_vrecipe,
        "pack": cmd_pack,
    }
    return dispatch[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
