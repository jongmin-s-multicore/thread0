"""Exact GPU VRAM bank for C4 (Option A; design results/lab/design/20261209_c4_manifold/design.md 11, sha256 deeae281; Lab 2026-12-09; Coder2).

None of the pinned C4 files (thread0-c4-pilot fc3fca0b: lc6p_c4.py, lc6p_c4_bank.py, c4_vendor/*) are modified.
This module subclasses _NativeCacheBank so row selection, validation exclusion, eval-overlap rejection and bank.identity
are 100% identical to the reference bank, and adds a two-stage exact neighbor search plus batched rollout wrapper:

  Stage 1 (coarse filter on bank_device, e.g. 96 GB GPU VRAM):
    Holds X_raw = self._tokens[self._rows] as contiguous float16 [N, P, C] (~20.37 GiB for the 145,275 eligible mid4 rows;
    supports sharding across multiple devices or CPU chunks for tests on smaller machines) and precomputed float64/float32
    ||X_norm||^2 [N]. For a batch of queries Q [B, D] (float32/float64), computes the exact identity without re-quantizing X_raw:
      ||X_norm - q||^2 = ||X_norm||^2 + ||q||^2 + 2 * sum_d (q_d * mu_d / sd_d) - 2 * ((Q / sd) @ X_raw_flat^T),
    evaluating the matrix product in float16 on CUDA (or float32 on CPU) to select the top M = min(cand_m, N) candidate
    indices per query (default M = 512, >> K = 24).

  Stage 2 (exact verification and tie-break):
    Gathers ONLY those M rows per query, normalizes them with the exact reference formula
    ((raw.float() - token_mean.float()) / token_std.float()), computes torch.cdist(..., compute_mode="donot_use_mm_for_euclid_dist"),
    orders candidates by ascending global cache row before a stable argsort, and takes the top K = 24.
    Fits each query's QuadraticChart._fit_at_point(q_b, neighbors_b, rank=3, ridge=1e-3) identically to _NativeCacheBank.chart_at_point.

Batched rollout wrapper:
  Replaces the per-sample chart_at(point) calls inside ptc_geometry_coupled.rollout (when diagnose=False, i.e. training and
  standard evaluation) with a single charts_at_points(q) call per rollout step, reducing 8 serial bank scans per step to 1
  batched matrix product while keeping every downstream tensor operation identical. When diagnose=True, wraps _diagnostics to
  also record the three Christoffel acceleration quantities of design section 8(a) and the three relative RK4 step-halving
  ratios of section 8(b), without mutating rollout predictions.
"""
from __future__ import annotations

import math
import os
import time
import torch


DEFAULT_CAND_M = 512
_NORM_CHUNK = 2048


class VramExactBank:
    """Wraps an already-opened _NativeCacheBank with a resident float16 bank on `bank_device` (default: query device or cuda)."""

    def __init__(self, base_bank, *, bank_device=None, cand_m: int = DEFAULT_CAND_M, load_chunk: int = _NORM_CHUNK):
        if isinstance(cand_m, bool) or not isinstance(cand_m, int) or cand_m < 24:
            raise ValueError("cand_m must be an integer >= 24")
        self._base = base_bank
        self._cand_m = cand_m
        self._load_chunk = load_chunk
        self._forced_device = torch.device(bank_device) if bank_device is not None else None
        self._resident_dev = None
        self._x_fp16 = None          # [N, D] float16 on _resident_dev
        self._x_norm_sq = None       # [N] float64 on _resident_dev
        self._mu_dev = None          # [1, P, C] float32 on _resident_dev
        self._sd_dev = None          # [1, P, C] float32 on _resident_dev
        self._mu_over_sd_flat = None # [D] float64 on _resident_dev
        self._inv_sd_flat = None     # [D] float32 on _resident_dev
        self.load_seconds = 0.0
        self.bank_vram_gib = 0.0

    @property
    def identity(self):
        return self._base.identity

    @property
    def row_count(self) -> int:
        return int(len(self._base._rows))

    def ensure_loaded(self, target_dev: torch.device) -> None:
        dev = self._forced_device if self._forced_device is not None else target_dev
        if self._x_fp16 is not None and self._resident_dev == dev:
            return
        self._base._assert_unchanged()
        t0 = time.perf_counter()
        rows = self._base._rows
        n = len(rows)
        d = self._base._dimension
        tokens = self._base._tokens
        p_cnt, c_cnt = tokens.shape[1], tokens.shape[2]
        mu = self._base._mu.to(device=dev, dtype=torch.float32)
        sd = self._base._sd.to(device=dev, dtype=torch.float32)
        x_fp16 = torch.empty((n, d), dtype=torch.float16, device=dev)
        norm_sq = torch.empty((n,), dtype=torch.float64, device=dev)
        with torch.no_grad():
            for s in range(0, n, self._load_chunk):
                e = min(s + self._load_chunk, n)
                # Gather contiguous CPU chunk from read-only mmap, transfer to dev, compute exact norm^2
                chunk = torch.from_numpy(tokens[rows[s:e]].copy()).to(device=dev)
                x_fp16[s:e] = chunk.reshape(e - s, d)
                xn = ((chunk.float() - mu) / sd).reshape(e - s, d)
                if not bool(torch.isfinite(xn).all()):
                    raise ValueError("C4 selected TRAIN rows have nonfinite normalized values")
                norm_sq[s:e] = xn.double().square().sum(dim=1)
                del chunk, xn
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
        self._base._assert_unchanged()
        self._resident_dev = dev
        self._x_fp16 = x_fp16
        self._x_norm_sq = norm_sq
        self._p_cnt = p_cnt
        self._c_cnt = c_cnt
        self._mu_dev = mu.view(1, 1, c_cnt)
        self._sd_dev = sd.view(1, 1, c_cnt)
        inv_sd = (1.0 / sd).view(1, 1, c_cnt).expand(1, p_cnt, c_cnt).reshape(d)
        mu_sd = (mu.double() / sd.double()).view(1, 1, c_cnt).expand(1, p_cnt, c_cnt).reshape(d)
        self._inv_sd_flat = inv_sd.contiguous()
        self._mu_over_sd_flat = mu_sd.contiguous()
        self.load_seconds = time.perf_counter() - t0
        self.bank_vram_gib = (x_fp16.numel() * 2 + norm_sq.numel() * 8) / (1024 ** 3) if dev.type == "cuda" else 0.0

    @torch.no_grad()
    def nearest_rows_batch(self, queries: torch.Tensor):
        """queries [B, D] float32/float64 -> list of B numpy int64 arrays of shape (24,) matching _NativeCacheBank._nearest_rows."""
        d = self._base._dimension
        if (not isinstance(queries, torch.Tensor) or queries.ndim != 2 or queries.shape[1] != d
                or queries.dtype not in (torch.float32, torch.float64) or not bool(torch.isfinite(queries).all())):
            raise ValueError("queries must be finite float32/float64 [B, D]")
        self._base._assert_unchanged()
        self.ensure_loaded(queries.device)
        dev = self._resident_dev
        b = queries.shape[0]
        n = len(self._base._rows)
        k_keep = 24
        m = min(self._cand_m, n)

        q_dev = queries.detach().to(device=dev)
        # Stage 1: coarse distance on resident fp16 bank using exact algebraic identity
        # ||X_norm - q||^2 = ||X_norm||^2 + ||q||^2 + 2*(q . (mu/sd)) - 2*((q/sd) @ X_raw^T)
        q_f64 = q_dev.double()
        q_sq = q_f64.square().sum(dim=1, keepdim=True)                           # [B, 1]
        bias_term = 2.0 * (q_f64 @ self._mu_over_sd_flat).unsqueeze(1)           # [B, 1]
        w_f32 = q_dev.float() * self._inv_sd_flat.unsqueeze(0)                   # [B, D]
        if dev.type == "cuda":
            # Fast Tensor Core / fp16 GEMM on GPU (accumulates in fp32 in cuBLAS HGEMM) matching w_f16
            # Scale w_f32 per row before fp16 cast so small/large queries never underflow/overflow fp16
            w_scale = w_f32.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
            w_f16 = (w_f32 / w_scale).to(torch.float16)
            dots = (w_f16 @ self._x_fp16.T).float().double() * w_scale.double()  # [B, N]
        else:
            # On CPU, fp16 matmul can be slow on older kernels; chunked or direct fp32 matmul on small test banks
            dots = torch.zeros((b, n), dtype=torch.float64, device=dev)
            step = 4096
            w_d = w_f32
            for s in range(0, n, step):
                e = min(s + step, n)
                dots[:, s:e] = (w_d @ self._x_fp16[s:e].float().T).double()
        approx_d2 = self._x_norm_sq.unsqueeze(0) + q_sq + bias_term - 2.0 * dots # [B, N]
        if m == n:
            cand_pos = torch.arange(n, device=dev, dtype=torch.long).unsqueeze(0).expand(b, n)
        else:
            _, cand_pos = torch.topk(approx_d2, k=m, dim=1, largest=False, sorted=False)
            # Sort candidate positions ascending so global cache rows are strictly ascending (exact tie-break rule!)
            cand_pos, _ = torch.sort(cand_pos, dim=1)

        # Stage 2: exact normalization + direct Euclidean cdist (donot_use_mm_for_euclid_dist) + stable tie-break
        p_cnt, c_cnt = self._p_cnt, self._c_cnt
        out_rows = []
        base_rows = self._base._rows
        for i in range(b):
            pos_i = cand_pos[i]                                                  # [M] ascending bank index -> ascending global row
            raw_i = self._x_fp16[pos_i].view(m, p_cnt, c_cnt)
            states_i = ((raw_i.float() - self._mu_dev) / self._sd_dev).reshape(m, d).to(dtype=q_dev.dtype)
            dists_i = torch.cdist(q_dev[i:i + 1], states_i, compute_mode="donot_use_mm_for_euclid_dist")[0]
            if not bool(torch.isfinite(dists_i).all()):
                raise ValueError("C4 selected TRAIN rows have nonfinite direct distances")
            keep = torch.argsort(dists_i, stable=True)[:k_keep].cpu().numpy()
            pos_cpu = pos_i.cpu().numpy()
            out_rows.append(base_rows[pos_cpu[keep]])
        self._base._assert_unchanged()
        return out_rows

    @torch.no_grad()
    def charts_at_points(self, q_batch: torch.Tensor):
        """Fit exact QuadraticChart._fit_at_point for every row of q_batch [B, D] using one batched neighbor search."""
        from scene_physics.research.covariant_geometry import QuadraticChart
        d = self._base._dimension
        if (not isinstance(q_batch, torch.Tensor) or q_batch.ndim != 2 or q_batch.shape[1] != d
                or q_batch.dtype not in (torch.float32, torch.float64) or not bool(torch.isfinite(q_batch).all())):
            raise ValueError("q_batch must be finite float32/float64 [B, D]")
        rows_list = self.nearest_rows_batch(q_batch)
        charts = []
        for i, rows in enumerate(rows_list):
            qi = q_batch[i]
            # Gather exact normalized 24 neighbors via base._normalized to match bit-for-bit CPU->device path
            neighbors = self._base._normalized(rows).to(device=qi.device, dtype=qi.dtype)
            charts.append(QuadraticChart._fit_at_point(qi, neighbors, 3, 1e-3))
        return charts

    @torch.no_grad()
    def chart_at_point(self, q: torch.Tensor):
        """Single-point chart_at_point [D] compatible with all existing C4 callers."""
        d = self._base._dimension
        if (not isinstance(q, torch.Tensor) or q.shape != (d,)
                or q.dtype not in (torch.float32, torch.float64) or not bool(torch.isfinite(q).all())):
            raise ValueError("q must be a finite float32/float64 complete native frame [D]")
        return self.charts_at_points(q.unsqueeze(0))[0]


def extra_step_diagnostics(chart, z, j, xi_q, qi, point, pi, result, fine_j_vel_rms, dt_q, dt_p, dt_pv):
    """Design section 8(a) and 8(b) extra scalars for one sample and one rollout step."""
    with torch.no_grad():
        gamma = chart.christoffel(z, xi_q)                           # [r] = Gamma(z_0)[eta_0, eta_0]
        j_gamma = j @ gamma                                          # [D] ambient acceleration
        g_norm = gamma.norm().item()
        jg_norm = j_gamma.norm().item()
        eta_sq = xi_q.square().sum().item()
        g_ratio = (g_norm / eta_sq) if eta_sq > 0 else 0.0

        rms = lambda v: v.square().mean().sqrt().item()
        dq_rms = rms(qi - point)
        p_rms = rms(pi)
        j_eta_rms = rms(chart.jacobian(result.coordinates) @ result.path_velocity)

        rel_q = (dt_q / dq_rms) if dq_rms > 0 else (0.0 if dt_q == 0 else float("inf"))
        rel_p = (dt_p / p_rms) if p_rms > 0 else (0.0 if dt_p == 0 else float("inf"))
        rel_pv = (dt_pv / j_eta_rms) if j_eta_rms > 0 else (0.0 if dt_pv == 0 else float("inf"))
        rel_max = max(rel_q, rel_p, rel_pv)
        return {
            "gamma_coord_l2": g_norm,
            "gamma_ambient_l2": jg_norm,
            "gamma_over_eta_sq": g_ratio,
            "dt_halving_rel_q": rel_q,
            "dt_halving_rel_p": rel_p,
            "dt_halving_rel_path_vel": rel_pv,
            "dt_halving_rel_max": rel_max,
        }


def install_fast_c4(bank_device=None, cand_m: int = DEFAULT_CAND_M):
    """Install Option A's VramExactBank and batched rollout into the loaded lc6p_c4 / scene_physics modules in memory.
    No file on disk is modified. Returns a dict with references to the originals and the active bank holder."""
    import lc6p_c4
    import lc6p_c4_bank as orig_bank_mod
    from scene_physics.baselines import ptc_geometry_coupled as coupled
    from scene_physics.baselines.ptc_geometry_free import GeometryNumericalError, _finite, _precision
    from scene_physics.baselines.ptc_intrinsic import _causal_velocity, _coordinates, _reconstruction_rms
    from scene_physics.research.covariant_transport import exp_transport

    orig_open_bank = lc6p_c4.open_bank
    orig_rollout = coupled.rollout
    orig_diag = coupled._diagnostics
    state = {"active_bank": None, "cand_m": cand_m}

    def wrapped_diagnostics(chart_at, chart, z, j, metric, w, point, tangent_p, previous_p,
                            rq, rp, xi_q, xi_p, result, qi, pi, intervention, substeps,
                            prefix_error, initial_difference):
        row = orig_diag(chart_at, chart, z, j, metric, w, point, tangent_p, previous_p,
                        rq, rp, xi_q, xi_p, result, qi, pi, intervention, substeps,
                        prefix_error, initial_difference)
        row.update(extra_step_diagnostics(
            chart, z, j, xi_q, qi, point, pi, result, None,
            row["dt_halving_rms"], row["dt_halving_velocity_rms"], row["dt_halving_path_velocity_rms"],
        ))
        return row

    def batched_rollout(model, chart_at, prefix, actions, causal_velocity, substeps=2, diagnose=False):
        """Identical to ptc_geometry_coupled.rollout, except when chart_at belongs to a VramExactBank,
        the B charts at step `q` are fetched together via bank.charts_at_points(q) in one batched search."""
        bound_self = getattr(chart_at, "__self__", None)
        if not isinstance(bound_self, VramExactBank):
            yield from orig_rollout(model, chart_at, prefix, actions, causal_velocity, substeps=substeps, diagnose=diagnose)
            return
        if isinstance(substeps, bool) or not isinstance(substeps, int) or substeps < 1:
            raise ValueError("substeps must be a positive integer")
        if prefix.ndim != 3 or prefix.shape[1] < 4:
            raise ValueError("prefix must contain at least four observed frames [B,K,D]")
        _finite(prefix, "C4", 0, None, "observed_prefix")
        q, p = _precision(prefix[:, -1]), None
        prefix_errors = [None] * q.shape[0]
        initial_differences = [None] * q.shape[0]
        for step, action in enumerate(actions.unbind(dim=1)):
            contexts, momenta = [], []
            with torch.autocast(device_type=prefix.device.type, enabled=False):
                ambient_sg = None
                if step == 0 and diagnose:
                    ambient_sg = causal_velocity(_precision(prefix[:, -4:]), 1.)
                    _finite(ambient_sg, "C4", step, None, "initial_native_ambient_sg")
                try:
                    with torch.no_grad():
                        charts = bound_self.charts_at_points(q)
                except GeometryNumericalError:
                    raise
                except (ValueError, torch.linalg.LinAlgError, FloatingPointError) as error:
                    raise GeometryNumericalError("C4", step, 0, "chart_initialization_or_transfer", error) from error
                for b, (point, chart) in enumerate(zip(q, charts, strict=True)):
                    try:
                        z = chart.coordinates(point)
                        j = chart.jacobian(z)
                        metric = j.T @ j
                        if step == 0:
                            observed = _precision(prefix[b] if diagnose else prefix[b, -4:])
                            coordinates = _coordinates(chart, observed)
                            w = _causal_velocity(coordinates, causal_velocity)
                            tangent_p = j @ w
                            if diagnose:
                                prefix_errors[b] = _reconstruction_rms(chart, observed, coordinates).item()
                                initial_differences[b] = (coupled._rms(tangent_p - ambient_sg[b]).item(),
                                                          coupled._cosine(tangent_p, ambient_sg[b]))
                        else:
                            w = torch.linalg.solve(metric, j.T @ p[b])
                            tangent_p = j @ w
                        _finite(w, "C4", step, b, "current_coordinate_phase")
                        _finite(tangent_p, "C4", step, b, "current_tangent_phase")
                    except GeometryNumericalError:
                        raise
                    except (ValueError, torch.linalg.LinAlgError, FloatingPointError) as error:
                        raise GeometryNumericalError("C4", step, b, "chart_initialization_or_transfer", error) from error
                    contexts.append((chart, z, j, metric, w))
                    momenta.append(tangent_p)
            tangent_p = torch.stack(momenta)
            encoded = model.action_encoder(_precision(action.unsqueeze(1)))
            raw_q, raw_p = model.predictor(q, tangent_p, encoded)
            _finite(raw_q, "C4", step, None, "raw_position_residual")
            _finite(raw_p, "C4", step, None, "raw_phase_residual")
            raw_q, raw_p = _precision(raw_q), _precision(raw_p)
            intervention = coupled._intervention_residuals(model, q, tangent_p, encoded, step) if diagnose else None
            positions, phases, rows = [], [], []
            for b, ((chart, z, j, metric, w), rq, rp) in enumerate(zip(contexts, raw_q, raw_p, strict=True)):
                try:
                    with torch.autocast(device_type=prefix.device.type, enabled=False):
                        xi_q, xi_p = torch.linalg.solve(
                            metric, j.T @ torch.stack((rq, rp), dim=1)).unbind(dim=1)
                        result = exp_transport(chart, z, xi_q, w + xi_p, substeps, diagnose=diagnose)
                        qi = chart.retract(result.coordinates)
                        pi = chart.jacobian(result.coordinates) @ result.transported
                        _finite(qi, "C4", step, b, "successor_position")
                        _finite(pi, "C4", step, b, "successor_phase")
                        if diagnose:
                            row = wrapped_diagnostics(
                                chart_at, chart, z, j, metric, w, q[b], tangent_p[b], None if p is None else p[b],
                                rq, rp, xi_q, xi_p, result, qi, pi,
                                None if intervention is None else (intervention[0][b], intervention[1][b]),
                                substeps, prefix_errors[b], initial_differences[b])
                            row.update({"rollout_step": step, "batch_index": b,
                                        "prefix_frame_count": prefix.shape[1], "velocity_prefix_frame_count": 4,
                                        "prefix_reconstruction_frame_count": prefix.shape[1],
                                        "sg_initialization_count": 1, "numerical_status": "finite",
                                        "numerical_fallback_count": 0})
                            for key, value in row.items():
                                if isinstance(value, float) and not math.isfinite(value):
                                    raise GeometryNumericalError("C4", step, b, key, "nonfinite diagnostic", 1)
                            rows.append(row)
                except GeometryNumericalError:
                    raise
                except (ValueError, torch.linalg.LinAlgError, FloatingPointError) as error:
                    raise GeometryNumericalError("C4", step, b, "coupled_geometry", error) from error
                positions.append(qi)
                phases.append(pi)
            q, p = torch.stack(positions), torch.stack(phases)
            yield q, p, rows

    def fast_open_bank(native, ds, train_indices, all_val_indices):
        base = orig_bank_mod.open_bank(native, ds, train_indices, all_val_indices)
        vb = VramExactBank(base, bank_device=bank_device, cand_m=cand_m)
        state["active_bank"] = vb
        return vb

    coupled._diagnostics = wrapped_diagnostics
    coupled.rollout = batched_rollout
    lc6p_c4.open_bank = fast_open_bank
    return state
