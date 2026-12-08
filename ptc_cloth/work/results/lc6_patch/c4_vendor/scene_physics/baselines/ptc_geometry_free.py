"""C3-A/B: deterministic TRAIN geometry and unrestricted native PT-C residuals.

q[B,K,D] preserves native row-major patch/channel indices d=0..D-1; local
coordinates s[i], i=0..r-1, are dimensionless. p is latent/model-step, not
canonical mechanical momentum. dt=1 model-step, not s; no m, m/s, N, world
z-up or OpenCV camera (x right/y down/z forward) coordinates are recovered.
Actions retain native units; actions[:,k] drives the kth predicted transition.

The frozen TRAIN chart g has J=dg/ds, G=J.T@J. Internally only,
    v=solve(G,J.T@p), p_t=J@v, s'=v, v'=-Gamma(s)[v,v].
RK4 produces (s_g,v_g); q_g=q+[g(s_g)-g(s)], p_g=J(s_g)@v_g. Then
    C3-A: q_next=q_g+dq, p_next=p_g+dp;
    C3-B: c_q=[g(s_g)-g(s)]-dt*p_t, c_p=p_g-p_t,
          q_next=(q+dq)+lambda*c_q, p_next=(p+dp)+lambda*c_p.
Both heads see RAW ambient q,p, including their normal components. Only the
first four-frame observation derivative is SG; predictions feed back unchanged.
No residual/final tangent projection, snapping, clipping or numerical fallback.
Fitting is detached; chart evaluation/integration retain state gradients.
"""
from __future__ import annotations

import math

import torch

from scene_physics.baselines.ptc_geometry_residual import (
    ResidualHead,
    _successor_diagnostics,
    _support,
    native_next_state_losses,
)
from scene_physics.baselines.ptc_intrinsic import _coordinates, _reconstruction_rms
from scene_physics.research.covariant_geometry import TrainingLatentGeometry


class GeometryNumericalError(FloatingPointError):
    """Rejected transition, with a serializable record for the runner to persist."""

    def __init__(self, arm, step, batch, stage, reason, nonfinite_count=None):
        self.diagnostics = {
            "arm": arm, "rollout_step": step, "batch_index": batch, "failure_stage": stage,
            "failure_reason": str(reason), "nonfinite_count": nonfinite_count,
            "numerical_status": "rejected", "numerical_fallback_count": 0,
        }
        super().__init__(f"{arm} rejected step={step} batch={batch} stage={stage}: {reason}; nonfinite_count={nonfinite_count}")


def _finite(value, arm, step, batch, stage):
    finite = torch.isfinite(value)
    if not bool(finite.all()):
        raise GeometryNumericalError(arm, step, batch, stage, "nonfinite tensor",
                                     int((~finite).sum().item()))


def _arm(arm):
    if arm not in ("C3-A", "C3-B"):
        raise ValueError("arm must be C3-A or C3-B")


def make_model(native, arm, seed):
    """Reuse every native seeded tensor: 20,080,968 parameters for pinned PT-C.

    No learned geometry/gate parameters and no extra RNG draws are introduced.
    native is the authenticated trainer providing M.build and C.lehami_loss.
    """
    _arm(arm)
    model = native.M.build("PT", "C", seed)
    model.predictor = ResidualHead(model.predictor)
    model._geometry_native_loss = native.C.lehami_loss
    return model


def _precision(value):
    # Native inference/SG uses FP32, even under mixed precision. Retain FP64 for
    # numerical experiments; float() is allocation-free for native FP32 inputs.
    return value if value.dtype == torch.float64 else value.float()


def _geodesic(chart, q, p, substeps):
    s = chart.coordinates(q)
    v = chart.coordinate_velocity(s, p)
    tangent_p = chart.jacobian(s) @ v
    origin = chart.retract(s)
    geo = chart.integrate_intrinsic(s, v, torch.zeros_like(v), dt=1., substeps=substeps)
    displacement = geo.position - origin
    return s, tangent_p, geo, displacement


def _update(arm, q, p, rq, rp, tangent_p, geo, displacement, weight):
    if arm == "C3-A":
        return (q + displacement) + rq, geo.velocity + rp
    return (q + rq) + weight * (displacement - tangent_p), (p + rp) + weight * (geo.velocity - tangent_p)


def _contributions(geometry, residual, name):
    """Full-frame norms; -dot(r,g)/||g||^2=1 means exact cancellation of g.

    Negative cancellation amplifies g; values above one overshoot. There is no
    epsilon denominator or cosine clamp: undefined quantities are JSON None.
    """
    gn, rn = geometry.norm(), residual.norm()
    dot = torch.dot(geometry, residual)
    moving, correcting = bool(gn > 0), bool(rn > 0)
    return {
        f"{name}_geometry_contribution_norm": gn.item(),
        f"{name}_residual_norm": rn.item(),
        f"{name}_geometry_to_residual_ratio": (gn / rn).item() if correcting else None,
        f"{name}_residual_to_geometry_ratio": (rn / gn).item() if moving else None,
        f"{name}_geometry_residual_cosine": (dot / (gn * rn)).item() if moving and correcting else None,
        f"{name}_geometry_cancellation_ratio": (-dot / gn.square()).item() if moving else None,
    }


@torch.no_grad()
def _train_drift(chart_at, successor):
    """Error against an INDEPENDENT TRAIN-neighbor-centered diagnostic graph.

    Use the EXISTING TrainingLatentGeometry.chart fit, anchored at a TRAIN
    neighbor and with coordinates relative to that neighbor center. In contrast,
    chart_at_point(successor) is anchored at successor and has trivial zero
    query reconstruction error. This diagnostic never changes inference's
    pinned chart_at_point method or feeds its fit back into the prediction.
    Arbitrary callbacks without a TRAIN-bank boundary cannot establish this
    independent reference; return None, never label query anchoring as no drift.
    """
    bank = getattr(chart_at, "__self__", None)
    if not isinstance(bank, TrainingLatentGeometry):
        return {"off_manifold_drift_rms": None,
                "off_manifold_reference": None,
                "successor_train_graph_reconstruction_rms": None}
    chart = bank.chart(successor)
    error = (chart.retract(chart.coordinates(successor)) - successor).square().mean().sqrt().item()
    return {"off_manifold_drift_rms": error,
            "off_manifold_reference": "independent_train_neighbor_chart",
            "successor_train_graph_reconstruction_rms": error}


def _counts(prefix, step, skipped):
    return {"rollout_step": step, "prefix_frame_count": prefix.shape[1],
            "velocity_prefix_frame_count": 4,
            "prefix_reconstruction_frame_count": 0 if skipped else prefix.shape[1],
            "sg_initialization_count": 1, "geometry_branch_skipped": skipped,
            "numerical_status": "finite", "numerical_fallback_count": 0}


# Existing C1/C2 geometry report names remain available, including a skipped
# branch's explicit unavailable values. No chart is fitted to manufacture them.
_GEOMETRY_FIELDS = (
    "tangent_acceleration_rms", "normal_acceleration_rms", "chart_reconstruction_rms",
    "prefix_reconstruction_rms", "velocity_removed_rms", "dt_halving_rms",
    "dt_halving_velocity_rms", "geodesic_dt_halving_rms", "geodesic_dt_halving_velocity_rms",
    "metric_condition", "max_coordinate_radius_ratio", "tangent_normal_inner_product",
    "chart_fit_reconstruction_rms", "chart_fit_relative_reconstruction_rms",
    "chart_design_condition", "successor_chart_fit_reconstruction_rms",
    "successor_chart_fit_relative_reconstruction_rms", "successor_chart_design_condition",
    "successor_metric_condition", "successor_coordinate_radius_ratio",
    "successor_velocity_removed_rms", "chart_radial_extrapolation",
    "geodesic_displacement_norm", "residual_displacement_norm", "residual_to_geodesic_ratio",
    "residual_geodesic_cosine", "geodesic_cancellation_ratio", "geodesic_velocity_norm",
)


@torch.no_grad()
def _diagnostics(arm, chart_at, chart, s, q, p, qi, pi, rq, rp, tangent_p,
                 geo, displacement, weight, substeps, prefix_error):
    _, fine_tangent, fine, fine_displacement = _geodesic(chart, q, p, 2 * substeps)
    fine_q, fine_p = _update(arm, q, p, rq, rp, fine_tangent, fine, fine_displacement, weight)
    fit, geometry = chart.fit_diagnostics, geo.diagnostics
    successor = _successor_diagnostics(chart_at, qi, pi)
    max_support = torch.maximum(geometry.max_coordinate_radius_ratio,
                                _support(chart, chart.coordinates(qi))).item()
    max_support = max(max_support, successor["successor_coordinate_radius_ratio"])
    row = {
        "tangent_acceleration_rms": geo.tangent_acceleration.square().mean().sqrt().item(),
        "normal_acceleration_rms": geo.normal_acceleration.square().mean().sqrt().item(),
        "chart_reconstruction_rms": (chart.retract(s) - q).square().mean().sqrt().item(),
        "prefix_reconstruction_rms": prefix_error,
        "velocity_removed_rms": (tangent_p - p).square().mean().sqrt().item(),
        "dt_halving_rms": (fine_q - qi).square().mean().sqrt().item(),
        "dt_halving_velocity_rms": (fine_p - pi).square().mean().sqrt().item(),
        "geodesic_dt_halving_rms": (fine_displacement - displacement).square().mean().sqrt().item(),
        "geodesic_dt_halving_velocity_rms": (fine.velocity - geo.velocity).square().mean().sqrt().item(),
        "metric_condition": geometry.metric_condition.item(),
        "max_coordinate_radius_ratio": max_support,
        "chart_radial_extrapolation": max_support > 1.,
        "tangent_normal_inner_product": geometry.tangent_normal_inner_product.item(),
        "chart_fit_reconstruction_rms": fit.reconstruction_rms.item(),
        "chart_fit_relative_reconstruction_rms": fit.relative_reconstruction_rms.item(),
        "chart_design_condition": fit.design_condition.item(),
        "geodesic_velocity_norm": geo.velocity.norm().item(),
    }
    geometric_q = displacement if arm == "C3-A" else weight * (displacement - tangent_p)
    geometric_p = geo.velocity - p if arm == "C3-A" else weight * (geo.velocity - tangent_p)
    row.update(_contributions(geometric_q, rq, "q"))
    row.update(_contributions(geometric_p, rp, "p"))
    # The old q-only geodesic names always describe the full geodesic, not B's
    # smaller applied correction. New q_/p_ keys describe the applied branch.
    legacy = _contributions(displacement, rq, "legacy")
    row.update({"geodesic_displacement_norm": legacy["legacy_geometry_contribution_norm"],
                "residual_displacement_norm": legacy["legacy_residual_norm"],
                "residual_to_geodesic_ratio": legacy["legacy_residual_to_geometry_ratio"],
                "residual_geodesic_cosine": legacy["legacy_geometry_residual_cosine"],
                "geodesic_cancellation_ratio": legacy["legacy_geometry_cancellation_ratio"]})
    if arm == "C3-B":
        row.update({"position_correction_norm": (displacement - tangent_p).norm().item(),
                    "velocity_correction_norm": (geo.velocity - tangent_p).norm().item(),
                    "weighted_position_correction_norm": geometric_q.norm().item(),
                    "weighted_velocity_correction_norm": geometric_p.norm().item()})
    row.update(successor)
    row.update(_train_drift(chart_at, qi))
    return row


def rollout(model, arm, chart_at, prefix, actions, causal_velocity, substeps=2,
            diagnose=False, *, geometry_weight=1.):
    """Yield (q[B,D],p[B,D],rows) using observed prefix and planned actions only.

    lambda is a fixed scalar; the registered pilot uses 1. For C3-B lambda=0,
    skip ALL geometry, including diagnostics, and execute the native additions
    bit-for-bit. This analytic branch skip is not a numerical-failure fallback.
    Diagnostics are evaluation-only and do not change output tensors. A rejected
    transition raises GeometryNumericalError with .diagnostics; callers must
    record/reject it, not retry with a different dynamics rule.
    """
    _arm(arm)
    if isinstance(geometry_weight, torch.Tensor) or not math.isfinite(geometry_weight):
        raise ValueError("geometry_weight must be a finite fixed scalar")
    if arm == "C3-A" and geometry_weight != 1.:
        raise ValueError("C3-A has no geometry weight; use 1")
    if isinstance(substeps, bool) or not isinstance(substeps, int) or substeps < 1:
        raise ValueError("substeps must be a positive integer")
    if prefix.ndim != 3 or prefix.shape[1] < 4:
        raise ValueError("prefix must contain at least four observed frames [B,K,D]")
    skipped = arm == "C3-B" and geometry_weight == 0.
    _finite(prefix, arm, 0, None, "observed_prefix")
    q = _precision(prefix[:, -1])
    with torch.autocast(device_type=prefix.device.type, enabled=False):
        p = causal_velocity(_precision(prefix[:, -4:]), 1.)
    _finite(p, arm, 0, None, "initial_ambient_sg")
    prefix_errors = [None] * q.shape[0]
    # Encode each transition with the native [B,1,A] call shape, preserving even
    # its floating-point execution order rather than batching future actions.
    for step, action in enumerate(actions.unbind(dim=1)):
        encoded = model.action_encoder(_precision(action.unsqueeze(1)))
        rq, rp = model.predictor(q, p, encoded)
        _finite(rq, arm, step, None, "raw_position_residual")
        _finite(rp, arm, step, None, "raw_velocity_residual")
        if skipped:
            next_q, next_p = q + rq, p + rp
            rows = []
            if diagnose:
                for b in range(q.shape[0]):
                    row = dict.fromkeys(_GEOMETRY_FIELDS)
                    row.update(_counts(prefix, step, True))
                    row.update(_contributions(torch.zeros_like(rq[b]), rq[b], "q"))
                    row.update(_contributions(torch.zeros_like(rp[b]), rp[b], "p"))
                    row.update({"geometry_weight": geometry_weight,
                                "position_correction_norm": None, "velocity_correction_norm": None,
                                "weighted_position_correction_norm": 0., "weighted_velocity_correction_norm": 0.,
                                "off_manifold_drift_rms": None, "off_manifold_reference": None,
                                "successor_train_graph_reconstruction_rms": None})
                    rows.append(row)
        else:
            positions, velocities, rows = [], [], []
            for b in range(q.shape[0]):
                try:
                    with torch.no_grad():
                        chart = chart_at(q[b])
                    s, tangent_p, geo, displacement = _geodesic(chart, q[b], p[b], substeps)
                    _finite(geo.position, arm, step, b, "geodesic_position")
                    _finite(geo.velocity, arm, step, b, "geodesic_velocity")
                    qi, pi = _update(arm, q[b], p[b], rq[b], rp[b], tangent_p,
                                     geo, displacement, geometry_weight)
                    _finite(qi, arm, step, b, "successor_position")
                    _finite(pi, arm, step, b, "successor_velocity")
                    if diagnose:
                        if step == 0:
                            with torch.no_grad():
                                observed = _precision(prefix[b])
                                prefix_errors[b] = _reconstruction_rms(
                                    chart, observed, _coordinates(chart, observed)).item()
                        row = _diagnostics(arm, chart_at, chart, s, q[b], p[b], qi, pi,
                                           rq[b], rp[b], tangent_p, geo, displacement,
                                           geometry_weight, substeps, prefix_errors[b])
                        row.update(_counts(prefix, step, False))
                        row["geometry_weight"] = geometry_weight
                        # Infinities in fit conditioning are evidence too: reject,
                        # never conceal numerical failure in a successful row.
                        for key, value in row.items():
                            if isinstance(value, float) and not math.isfinite(value):
                                raise GeometryNumericalError(arm, step, b, key, "nonfinite diagnostic", 1)
                        rows.append(row)
                except (ValueError, torch.linalg.LinAlgError) as error:
                    raise GeometryNumericalError(arm, step, b, "geometry", error) from error
                positions.append(qi)
                velocities.append(pi)
            next_q, next_p = torch.stack(positions), torch.stack(velocities)
        _finite(next_q, arm, step, None, "successor_position")
        _finite(next_p, arm, step, None, "successor_velocity")
        q, p = next_q, next_p
        yield q, p, rows


def training_losses(model, arm, q, u, causal_velocity, reference_velocity, chart_at, substeps=2):
    """Native next-state loss, equal ambient q/p weights, and exactly zero acc.

    Anchor frame=3; T-6 self-fed steps use controls 3..T-4 and targets 4..T-3.
    reference_velocity is retained for the runner's shared contract; the native
    objective computes its own p_interp_series labels, never inference inputs.
    No diagnostic/reconstruction/acceleration/tangent loss is added.
    """
    _arm(arm)
    if q.ndim != 3 or q.shape[1] < 9:
        raise ValueError("native SG loss requires at least nine frames [B,T,D]")
    predictions = rollout(model, arm, chart_at, q[:, :4], u[:, 3:q.shape[1]-3],
                          causal_velocity, substeps=substeps)
    return native_next_state_losses(model, predictions, q, u)
