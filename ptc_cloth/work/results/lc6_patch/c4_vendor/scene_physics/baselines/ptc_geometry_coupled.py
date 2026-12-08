"""C4: independent native PT-C residuals evolved on fixed TRAIN geometry.

q[B,K,D] keeps row-major patch/channel indices d=0..D-1. Local coordinates
z[i], i=0..r-1, and q are dimensionless native-normalized latent quantities.
p=J(z)w is an independent dynamical state, initially latent/model-step, NOT
canonical momentum or dq/dt. No m, m/s, N, seconds, world z-up or OpenCV camera
(x right/y down/z forward) coordinates are recovered. Actions retain native
units; actions[:,k] drives prediction k, and training u[:,t] drives t -> t+1.

With frozen chart g, J=dg/dz and G=J.T@J, the native raw heads give
    xi_q = solve(G, J.T@r_q), xi_p = solve(G, J.T@r_p).
On the dimensionless path parameter s in [0,1], integrate together
    dz/ds=eta, d eta/ds=-Gamma[eta,eta], dw/ds=-Gamma[eta,w],
starting at (z, xi_q, w+xi_p). Return q_next=g(z_end), p_next=J(z_end)w_end.
The residual r_q is already a one-step displacement: there is NO extra model
time multiplier, no p-driven position baseline, and no dq/dt overwrite of p.
Only initialization uses causal SG on one chart's observed prefix coordinates.
Chart transitions solve w=J^+p_previous; discarded ambient components are
reported, never silently preserved or replaced with a new SG estimate.
"""
from __future__ import annotations

import math

import torch

from scene_physics.baselines.ptc_geometry_free import GeometryNumericalError, _finite, _precision
from scene_physics.baselines.ptc_geometry_residual import (
    ResidualHead,
    _successor_diagnostics,
    native_next_state_losses,
)
from scene_physics.baselines.ptc_intrinsic import (
    _causal_velocity,
    _coordinates,
    _reconstruction_rms,
)
from scene_physics.research.covariant_transport import exp_transport


def make_model(native, seed):
    """Reuse every native seeded tensor and head; allocate no learned modules.

    native is the authenticated trainer exposing M.build and C.lehami_loss.
    Wrapping the existing head consumes no RNG draws or additional parameters.
    """
    model = native.M.build("PT", "C", seed)
    model.predictor = ResidualHead(model.predictor)
    model._geometry_native_loss = native.C.lehami_loss
    return model


def _rms(vector):
    return vector.square().mean().sqrt()


def _cosine(a, b):
    an, bn = a.norm(), b.norm()
    return (torch.dot(a, b) / (an * bn)).item() if bool(an > 0) and bool(bn > 0) else None


def _removed_fraction(removed, original):
    norm = original.norm()
    return (removed.norm() / norm).item() if bool(norm > 0) else None


def _relative_norm_error(before, after):
    """Absolute relative norm drift: zero->zero is 0; zero->nonzero is undefined."""
    return ((after - before).abs() / before).item() if bool(before > 0) else (
        0.0 if not bool(after > 0) else None)


@torch.no_grad()
def _intervention_residuals(model, q, p, action, step):
    """Symmetric 1% radial tangent-p intervention, holding q and u fixed.

    Native PT-C inference has no cross-example interaction. Both calls retain
    the current batch and encoded controls; their phase-head outputs are
    deliberately ignored. These evaluation-only calls never feed rollout state.
    """
    if not bool(p.norm() > 0):
        return None
    plus, _ = model.predictor(q, p + .01 * p, action)
    minus, _ = model.predictor(q, p - .01 * p, action)
    _finite(plus, "C4", step, None, "intervention_position_residual_plus")
    _finite(minus, "C4", step, None, "intervention_position_residual_minus")
    return _precision(plus), _precision(minus)


@torch.no_grad()
def _diagnostics(chart_at, chart, z, j, metric, w, point, tangent_p, previous_p,
                 rq, rp, xi_q, xi_p, result, qi, pi, intervention, substeps,
                 prefix_error, initial_difference):
    """All norms use complete flattened frames, not token-wise averaging.

    metric_norm=sqrt(w.T G w)=||Jw||, so pure transport compares corrected
    initial w+xi_p to the transported endpoint, not the learned correction or
    chart transition. Geodesic speed is ||J eta||, in latent/path-parameter
    units, distinct from independent p in latent/model-step units. Both norms
    are conserved by the continuous fixed-chart equations, with RK4 truncation
    error in their endpoint comparisons. Relative error is zero for zero->zero,
    None for zero->nonzero. Cosines/removed fractions are None at zero denominator.
    Legacy dt_halving_* keys halve the PATH integration step (twice substeps),
    NOT a physical/model-time interval. Head outputs and the chart stay fixed;
    dt_halving_velocity_rms compares independent p, whereas
    dt_halving_path_velocity_rms compares ambient J eta at the actual endpoints.
    max_metric_condition and min_metric_eigenvalue aggregate only this chart's
    stages/substep endpoints, not successor charts or the fine/intervention runs.
    metric_condition retains its previous INITIAL-metric meaning, and
    chart_design_condition still concerns the TRAIN fit, not G.
    """
    corrected = w + xi_p
    corrected_p = j @ corrected
    fine = exp_transport(chart, z, xi_q, corrected, 2 * substeps)
    fine_q = chart.retract(fine.coordinates)
    fine_j = chart.jacobian(fine.coordinates)
    fine_p = fine_j @ fine.transported
    endpoint_path_velocity = chart.jacobian(result.coordinates) @ result.path_velocity
    speed_before, speed_after = (j @ xi_q).norm(), endpoint_path_velocity.norm()
    before, after = corrected_p.norm(), pi.norm()
    removed = torch.zeros_like(tangent_p) if previous_p is None else tangent_p - previous_p
    fit = chart.fit_diagnostics
    successor = _successor_diagnostics(chart_at, qi, pi)
    max_support = max(result.max_coordinate_radius_ratio.item(),
                      successor["successor_coordinate_radius_ratio"])
    gain = None
    perturbation = .01 * tangent_p
    if bool(perturbation.norm() > 0):
        # The SAME starting J^+ maps both perturbed r_q values. Use the original
        # corrected w in both solves: changes in the phase head cannot cause q.
        eta_plus, eta_minus = torch.linalg.solve(
            metric, j.T @ torch.stack(intervention, dim=1)).unbind(dim=1)
        plus = exp_transport(chart, z, eta_plus, corrected, substeps)
        minus = exp_transport(chart, z, eta_minus, corrected, substeps)
        gain = (_rms(chart.retract(plus.coordinates) - chart.retract(minus.coordinates))
                / (2 * _rms(perturbation))).item()
    row = {
        "chart_reconstruction_rms": _rms(chart.retract(z) - point).item(),
        "prefix_reconstruction_rms": prefix_error,
        "chart_fit_reconstruction_rms": fit.reconstruction_rms.item(),
        "chart_fit_relative_reconstruction_rms": fit.relative_reconstruction_rms.item(),
        "chart_design_condition": fit.design_condition.item(),
        "metric_condition": torch.linalg.cond(metric.detach()).item(),
        "max_metric_condition": result.max_metric_condition.item(),
        "min_metric_eigenvalue": result.min_metric_eigenvalue.item(),
        "max_coordinate_radius_ratio": max_support,
        "chart_radial_extrapolation": max_support > 1.,
        "velocity_removed_rms": _rms(removed).item(),
        "rechart_removed_rms": _rms(removed).item(),
        "rechart_removed_norm_fraction": (None if previous_p is None
                                          else _removed_fraction(removed, previous_p)),
        "dt_halving_rms": _rms(fine_q - qi).item(),
        "dt_halving_velocity_rms": _rms(fine_p - pi).item(),
        "dt_halving_path_velocity_rms": _rms(fine_j @ fine.path_velocity - endpoint_path_velocity).item(),
        "geodesic_speed_before": speed_before.item(),
        "geodesic_speed_after": speed_after.item(),
        "geodesic_speed_relative_error": _relative_norm_error(speed_before, speed_after),
        "p_position_residual_cosine": _cosine(tangent_p, rq),
        "p_displacement_cosine": _cosine(tangent_p, qi - point),
        "position_residual_removed_norm_fraction": _removed_fraction(rq - j @ xi_q, rq),
        "phase_residual_removed_norm_fraction": _removed_fraction(rp - j @ xi_p, rp),
        "learned_p_correction_rms": _rms(j @ xi_p).item(),
        "parallel_transport_ambient_change_rms": _rms(pi - corrected_p).item(),
        "metric_norm_before_transport": before.item(),
        "metric_norm_after_transport": after.item(),
        "metric_norm_relative_error": _relative_norm_error(before, after),
        "initial_intrinsic_vs_native_sg_rms": initial_difference[0],
        "initial_intrinsic_vs_native_sg_cosine": initial_difference[1],
        "p_to_q_directional_gain": gain,
    }
    row.update(successor)
    return row


def rollout(model, chart_at, prefix, actions, causal_velocity, substeps=2, diagnose=False):
    """Yield (q[B,D], p[B,D], rows) from prefix and planned actions ONLY.

    prefix[B,K,D], K>=4, is observed through frame K-1. Fit chart_at at current
    q using the authorized TRAIN bank's query-anchored chart_at_point, with its
    original rank/neighbors/ridge. Never fit on the prefix or append predictions
    to the bank. Initial w uses native causal SG over the final four coordinates
    in ONE initial chart. After that p is only corrected, transported and
    recharted; no SG, future state, masks, RGB, tracks or theta enter inference.

    diagnose is evaluation-only: additionally reconstruct all K prefix frames,
    compare initial intrinsic and ambient SG, halve the path step at fixed heads,
    monitor stage/endpoint metric spectra and fixed-chart geodesic/transport norm
    conservation, and measure a symmetric p->q intervention on the SAME charts
    and controls. Spectral decompositions are detached and never change a solve.
    No diagnostic prediction, chart or intervention replaces rollout state.
    Geometry failures raise GeometryNumericalError with step/batch/stage and
    zero fallback count.
    """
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
            for b, point in enumerate(q):
                try:
                    with torch.no_grad():
                        chart = chart_at(point)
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
                            initial_differences[b] = (_rms(tangent_p - ambient_sg[b]).item(),
                                                      _cosine(tangent_p, ambient_sg[b]))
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
        # Match native FP32 geometry even under AMP; FP64 synthetic limits stay
        # FP64. Casting preserves head gradients and does not allocate in FP32.
        raw_q, raw_p = _precision(raw_q), _precision(raw_p)
        intervention = _intervention_residuals(model, q, tangent_p, encoded, step) if diagnose else None
        positions, phases, rows = [], [], []
        for b, ((chart, z, j, metric, w), rq, rp) in enumerate(zip(contexts, raw_q, raw_p, strict=True)):
            try:
                with torch.autocast(device_type=prefix.device.type, enabled=False):
                    # One starting metric solve, two RHS: never map r_p at the
                    # endpoint and never use p as the initial path direction.
                    xi_q, xi_p = torch.linalg.solve(
                        metric, j.T @ torch.stack((rq, rp), dim=1)).unbind(dim=1)
                    result = exp_transport(chart, z, xi_q, w + xi_p, substeps, diagnose=diagnose)
                    qi = chart.retract(result.coordinates)
                    pi = chart.jacobian(result.coordinates) @ result.transported
                    _finite(qi, "C4", step, b, "successor_position")
                    _finite(pi, "C4", step, b, "successor_phase")
                    if diagnose:
                        row = _diagnostics(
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


def training_losses(model, q, u, causal_velocity, reference_velocity, chart_at, substeps=2):
    """Unchanged native next-state objective, ambient q/p targets, acc=0.

    Anchor=3; exactly T-6 self-fed predictions use controls 3..T-4 inclusive.
    Targets remain ORIGINAL q[:,4:T-2] and native p_interp_series(q,1)[:,4:T-2],
    not chart reconstructions. Equal position/momentum weights; no acceleration,
    consistency, geometry or regularization loss. reference_velocity remains a
    shared caller-contract argument: native lehami_loss creates its own labels,
    which never enter the rollout. The inference prefix is exactly q[:,:4].
    """
    if q.ndim != 3 or q.shape[1] < 9:
        raise ValueError("native SG loss requires at least nine frames [B,T,D]")
    predictions = rollout(model, chart_at, q[:, :4], u[:, 3:q.shape[1]-3],
                          causal_velocity, substeps=substeps)
    return native_next_state_losses(model, predictions, q, u)
