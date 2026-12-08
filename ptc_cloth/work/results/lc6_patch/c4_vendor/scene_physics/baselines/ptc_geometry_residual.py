"""Fixed-geometry C1/C2 PT-C predictors and the original native next-state loss.

Frames q[B,T,D] preserve row-major patch/channel order d=0..D-1. Chart
coordinates s[i], i=0..r-1, are dimensionless; p=J(s)v and v=ds/dt use latent
units/model-step. Acceleration uses latent units/model-step^2, dt=1 is NOT a
second. No positions in m, velocities in m/s, forces in N, world z-up or
OpenCV camera (x right/y down/z forward) coordinates are recovered. Controls
retain native units, and u[:,t] drives frame t -> t+1.

C1 is the unchanged CovariantHead/intrinsic_steps path. C2 reuses the native
FreePredictor input/core/output tensors without its ambient residual addition:
    s_geo' = v_geo, v_geo' = -Gamma(s_geo)[v_geo,v_geo],
    dz = solve(J_geo.T J_geo, J_geo.T r_q),
    dv = solve(J_geo.T J_geo, J_geo.T r_p),
    q_next = g(s_geo+dz), p_next = J(s_geo+dz)(v_geo+dv).
Both corrections use the SAME exact RK endpoint Jacobian. They are not ambient
additions. Initialization and subsequent LS chart transfers match intrinsic C.
The authorized chart_at callback must fit query-centered charts from TRAIN only.
"""
from __future__ import annotations

import torch
from torch import nn

from scene_physics.baselines.ptc_covariant import CovariantHead
from scene_physics.baselines.ptc_intrinsic import (
    _causal_velocity,
    _coordinates,
    _reconstruction_rms,
    intrinsic_acceleration_loss,
    intrinsic_steps,
)


class ResidualHead(nn.Module):
    """Native per-token raw (r_q,r_p), preserving every seeded native tensor."""

    def __init__(self, free):
        super().__init__()
        self.n = free.n
        self.inp, self.core, self.out = free.inp, free.core, free.out

    def forward(self, q, p, action):
        q = q.reshape(q.shape[0], self.n, -1)
        p = p.reshape_as(q)
        e = action.reshape(q.shape[0], 1, -1).expand(-1, self.n, -1)
        raw = self.out(self.core(self.inp(torch.cat((q, p, e), dim=-1))))
        rq, rp = raw.chunk(2, dim=-1)
        return rq.flatten(1), rp.flatten(1)


def _arm(arm):
    if arm not in ("C1", "C2"):
        raise ValueError("arm must be C1 or C2")


def make_model(native, arm, seed):
    """Build in native seeded order; only C1 allocates its existing smaller head.

    native is the authenticated trainer module (M.build, C.lehami_loss). The
    loss callable is retained, not copied/reimplemented or patched globally.
    """
    _arm(arm)
    model = native.M.build("PT", "C", seed)
    model.predictor = (CovariantHead(model.predictor) if arm == "C1"
                       else ResidualHead(model.predictor))
    model._geometry_native_loss = native.C.lehami_loss
    return model


def _support(chart, s):
    center = chart.training_coordinate_center
    return (s if center is None else s - center).norm() / chart.fit_diagnostics.training_radius


def _successor_diagnostics(chart_at, q, p):
    """Diagnose, but never snap to, the successor's own TRAIN-fit query chart."""
    chart = chart_at(q)
    s = chart.coordinates(q)
    j = chart.jacobian(s)
    v = chart.coordinate_velocity(s, p)
    fit = chart.fit_diagnostics
    return {
        "successor_chart_fit_reconstruction_rms": fit.reconstruction_rms.item(),
        "successor_chart_fit_relative_reconstruction_rms": fit.relative_reconstruction_rms.item(),
        "successor_chart_design_condition": fit.design_condition.item(),
        "successor_metric_condition": torch.linalg.cond(j.T @ j).item(),
        "successor_coordinate_radius_ratio": _support(chart, s).item(),
        "successor_velocity_removed_rms": (j @ v - p).square().mean().sqrt().item(),
    }


def _correct(chart, geodesic, rq, rp):
    # Do not recover v_geo from ambient p: retain the actual differentiable RK
    # state, and solve both residuals together with the endpoint's r-by-r G.
    s, v = geodesic.endpoint_coordinates, geodesic.endpoint_coordinate_velocity
    j = chart.jacobian(s)
    dz, dv = torch.linalg.solve(j.T @ j, j.T @ torch.stack((rq, rp), dim=1)).unbind(dim=1)
    corrected = s + dz
    return chart.retract(corrected), chart.jacobian(corrected) @ (v + dv), corrected


def _residual_diagnostics(q0, geodesic, corrected):
    """Full-frame Euclidean norms, using ACTUAL retracted residual displacement.

    cancellation=-dot(residual,geo)/||geo||^2: 1 cancels the baseline, 0 is
    orthogonal, negative amplifies it; values >1 overshoot. Ratios/cosine are
    None when their denominator is zero, rather than a fabricated zero value.
    """
    geo = geodesic.position - q0
    residual = corrected - geodesic.position
    gn, rn = geo.norm(), residual.norm()
    dot = torch.dot(geo, residual)
    moving, correcting = bool(gn > 0), bool(rn > 0)
    return {
        "geodesic_displacement_norm": gn.item(),
        "residual_displacement_norm": rn.item(),
        "residual_to_geodesic_ratio": (rn / gn).item() if moving else None,
        "residual_geodesic_cosine": (dot / (gn * rn)).item() if moving and correcting else None,
        "geodesic_cancellation_ratio": (-dot / gn.square()).item() if moving else None,
    }


def rollout(model, arm, chart_at, prefix, actions, causal_velocity, substeps=2, diagnose=False):
    """Yield (q[B,D],p[B,D],rows) with no future-observation argument.

    Only prefix[-4:] initializes v through SG of same-chart coordinates.
    Afterward chart_at sees predicted q only and v=LS(J,p_old); SG is never
    rerun. Diagnostics include corrected endpoints in TRAIN support maxima.
    Half-step errors rerun RK with twice the substeps and the same raw head
    outputs; C2 reapplies endpoint LS/retraction at that refined endpoint.
    """
    _arm(arm)
    if arm == "C1":
        for q, p, rows in intrinsic_steps(model, chart_at, prefix, actions, causal_velocity,
                                          substeps=substeps, diagnose=diagnose):
            if diagnose:
                for row, qi, pi in zip(rows, q, p, strict=True):
                    row.update(_successor_diagnostics(chart_at, qi, pi))
            yield q, p, rows
        return
    if prefix.ndim != 3 or prefix.shape[1] < 4:
        raise ValueError("prefix must contain at least four observed frames [B,K,D]")
    q, p = prefix[:, -1], None
    prefix_errors = []
    for step, action in enumerate(model.action_encoder(actions).unbind(dim=1)):
        contexts, momenta, transfers = [], [], []
        for b, point in enumerate(q):
            chart = chart_at(point)
            if step == 0:
                observed = prefix[b] if diagnose else prefix[b, -4:]
                coordinates = _coordinates(chart, observed)
                s, v = coordinates[-1], _causal_velocity(coordinates, causal_velocity)
                if diagnose:
                    prefix_errors.append(_reconstruction_rms(chart, observed, coordinates).item())
            else:
                s = chart.coordinates(point)
                v = chart.coordinate_velocity(s, p[b])
            transferred = chart.jacobian(s) @ v
            if diagnose:
                transfers.append(0.0 if step == 0 else
                                 (transferred - p[b]).square().mean().sqrt().item())
            contexts.append((chart, s, v))
            momenta.append(transferred)
        raw_q, raw_p = model.predictor(q, torch.stack(momenta), action)
        next_q, next_p, rows = [], [], []
        for b, ((chart, s, v), rq, rp) in enumerate(zip(contexts, raw_q, raw_p, strict=True)):
            zero = torch.zeros_like(v)
            geo = chart.integrate_intrinsic(s, v, zero, dt=1.0, substeps=substeps)
            qi, pi, corrected = _correct(chart, geo, rq, rp)
            next_q.append(qi)
            next_p.append(pi)
            if diagnose:
                fine = chart.integrate_intrinsic(s, v, zero, dt=1.0, substeps=2 * substeps)
                fine_q, fine_p, _ = _correct(chart, fine, rq, rp)
                fit, geometry = chart.fit_diagnostics, geo.diagnostics
                row = {
                    "tangent_acceleration_rms": geo.tangent_acceleration.square().mean().sqrt().item(),
                    "normal_acceleration_rms": geo.normal_acceleration.square().mean().sqrt().item(),
                    "chart_reconstruction_rms": (chart.retract(s) - q[b]).square().mean().sqrt().item(),
                    "prefix_reconstruction_rms": prefix_errors[b],
                    "velocity_removed_rms": transfers[b],
                    "dt_halving_rms": (fine_q - qi).square().mean().sqrt().item(),
                    "dt_halving_velocity_rms": (fine_p - pi).square().mean().sqrt().item(),
                    "geodesic_dt_halving_rms": (fine.position - geo.position).square().mean().sqrt().item(),
                    "metric_condition": geometry.metric_condition.item(),
                    "max_coordinate_radius_ratio": torch.maximum(
                        geometry.max_coordinate_radius_ratio, _support(chart, corrected)).item(),
                    "tangent_normal_inner_product": geometry.tangent_normal_inner_product.item(),
                    "chart_fit_reconstruction_rms": fit.reconstruction_rms.item(),
                    "chart_fit_relative_reconstruction_rms": fit.relative_reconstruction_rms.item(),
                    "chart_design_condition": fit.design_condition.item(),
                }
                row.update(_residual_diagnostics(q[b], geo, qi))
                row.update(_successor_diagnostics(chart_at, qi, pi))
                rows.append(row)
        q, p = torch.stack(next_q), torch.stack(next_p)
        yield q, p, rows


class _RolloutPredictor(nn.Module):
    """Adapt the actual rollout to the native phase-state predictor interface."""

    def __init__(self, predictions):
        super().__init__()
        self.predictions = predictions

    def forward(self, phase, action, history=None):
        q, p, _ = next(self.predictions)
        return torch.cat((q, p), dim=-1).unsqueeze(1)


def native_next_state_losses(model, predictions, q, u):
    """Apply the unmodified native objective to a self-fed (q,p,rows) iterator.

    This adapter adds no auxiliary loss. Native SG label construction, target
    indices, FP32 policy and equal position/momentum weights remain native.
    """
    objective = nn.Module()
    objective.projector, objective.action_encoder = nn.Identity(), nn.Identity()
    objective.predictor = _RolloutPredictor(predictions)
    native = model._geometry_native_loss(
        objective, lambda z: z.new_zeros(()), q, u, encode=lambda z: z,
        momentum_weight=1.0, sigreg_weight=0.0, fd_dt=1.0)
    return {"loss": native["loss"], "pos": native["pos_loss"],
            "mom": native["mom_loss"], "acc": native["loss"].new_zeros(())}


def next_state_losses(model, arm, q, u, causal_velocity, reference_velocity, chart_at, substeps=2):
    """Original native lehami_loss, without auxiliary or SIGReg.

    Anchor=3; n_unroll=T-6, actions 3..T-4, targets q[:,4:T-2] and native
    p_interp_series(q,1)[:,4:T-2]. Targets stay ORIGINAL normalized ambient
    latents, never chart reconstructions. Equal position/momentum weights.
    The callback reference_velocity is the native p_interp_series supplied by
    the caller for the shared train/evaluation contract; lehami_loss itself
    imports and computes that native reference (including its FP32 policy).
    A private predictor adapter consumes one self-fed rollout step per native
    predictor call. Native global functions/modules and model are not patched.
    """
    _arm(arm)
    if q.ndim != 3 or q.shape[1] < 9:
        raise ValueError("native SG loss requires at least nine frames [B,T,D]")
    predictions = rollout(model, arm, chart_at, q[:, :4], u[:, 3:q.shape[1]-3],
                          causal_velocity, substeps=substeps)
    return native_next_state_losses(model, predictions, q, u)


def training_losses(model, arm, q, u, causal_velocity, reference_velocity, chart_at,
                    substeps=2, acc_weight=0.0):
    """Native next-state loss plus caller-pinned lambda*L_acc for C1 only."""
    losses = next_state_losses(model, arm, q, u, causal_velocity, reference_velocity,
                               chart_at, substeps=substeps)
    if arm == "C1":
        losses["acc"] = intrinsic_acceleration_loss(model, q, u, causal_velocity, chart_at)
        losses["loss"] = losses["loss"] + acc_weight * losses["acc"]
    return losses
