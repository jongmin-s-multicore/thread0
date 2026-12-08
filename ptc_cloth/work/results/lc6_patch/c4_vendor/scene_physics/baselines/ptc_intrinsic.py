"""PT-C with causal initialization and dynamics in local graph coordinates.

A complete native-normalized frame is q[d], d=0..D-1, in the caller's
row-major patch/channel order. Graph coordinates s[i], i=0..r-1, are
s=U^T(q-anchor), NOT the metric least-squares coordinates of a tangent vector.
For g(s), J=dg/ds and G=J^T J, p=Jv and the equations are
    s' = v,  v' = A_local - Gamma(s)[v,v].
The ambient head gives A_local=solve(G,J^T raw), held coordinate-constant for
one native model interval dt=1. The head and action encoder are unchanged.

q and s are dimensionless; p,v have latent units/model-step and acceleration
has latent units/model-step^2. A model-step is NOT one second. These are not
positions in m, velocities in m/s or forces in N, and neither world z-up nor
OpenCV camera (x right, y down, z forward) coordinates are recovered here.
Actions retain the native encoder's units. action[:,t] drives frame t -> t+1.
"""
from __future__ import annotations

import torch
from torch import Tensor

from scene_physics.research.covariant_geometry import QuadraticChart


def _coordinates(chart: QuadraticChart, frames: Tensor) -> Tensor:
    return torch.stack([chart.coordinates(frame) for frame in frames])


def _causal_velocity(coordinates: Tensor, causal_velocity) -> Tensor:
    # The supplied native degree-2 SG derivative sees exactly four past frames.
    return causal_velocity(coordinates[-4:].unsqueeze(0), 1.0)[0]


def _target_local(chart: QuadraticChart, coordinates: Tensor) -> Tensor:
    """Five centered coordinates, with their anchor at index 2 (label only)."""
    center = coordinates[2]
    velocity = (2 * (coordinates[4] - coordinates[0])
                + coordinates[3] - coordinates[1]) / 10
    acceleration = (2 * ((coordinates[0] - center) + (coordinates[4] - center))
                    - ((coordinates[1] - center) + (coordinates[3] - center))) / 7
    return acceleration + chart.christoffel(center, velocity)


def intrinsic_target(chart: QuadraticChart, centered_window: Tensor) -> Tensor:
    """Ambient covariant teacher target J(s)(SG2(s)+Gamma(s)[SG1(s),SG1(s)]).

    centered_window is [5,D], ordered t-2..t+2. Fit chart at CURRENT q[t]
    using the authorized training bank before calling this label-only helper.
    Both derivatives are centered degree-2 SG stencils in that SAME chart;
    future frames are labels, never initialization or predictor features.
    """
    if centered_window.ndim != 2 or centered_window.shape[0] != 5:
        raise ValueError("centered_window must contain five complete frames [5,D]")
    coordinates = _coordinates(chart, centered_window)
    return chart.jacobian(coordinates[2]) @ _target_local(chart, coordinates)


def _reconstruction_rms(chart: QuadraticChart, frames: Tensor, coordinates: Tensor) -> Tensor:
    errors = torch.stack([chart.retract(s) - frame
                          for frame, s in zip(frames, coordinates, strict=True)])
    return errors.square().mean().sqrt()


def intrinsic_steps(model, chart_at, prefix, actions, causal_velocity, substeps=2, diagnose=False):
    """Yield (q,p,rows) for open-loop predictions from observed frames only.

    prefix is [B,K,D], K>=4; only its final four frames initialize velocity.
    One chart, selected by chart_at(prefix[b,-1]), maps those four complete
    frames to graph coordinates before native causal SG. Initial p=J SG(s),
    NEVER a projection of ambient SG. Later charts are selected at predicted
    q only: v=solve(J^T J,J^T p_old), and the head receives transferred Jv.
    No observations or SG derivatives are used after initialization.

    chart_at must be the authorized training bank's chart_at_point: fitting
    is anchored at the supplied current q, not at a nearest training frame.
    Each action supplies one fixed-head prediction and one dt=1 interval.
    Diagnostic prefix_reconstruction_rms measures ALL K observed frames in
    the initial chart and is repeated on later rows as an initialization
    diagnostic; velocity_removed_rms measures only subsequent LS transfer.
    max_coordinate_radius_ratio reports max ||s-c_train|| / R_train over the
    input, every RK stage and every substep endpoint in this interval. Here
    c_train and R_train are the selected TRAIN neighborhood's coordinate
    centroid and maximum centered radius, not refitted normalization. This
    dimensionless ratio is never clipped or reset at the query anchor; it
    measures local training support, not distance from the training manifold.
    """
    if prefix.ndim != 3 or prefix.shape[1] < 4:
        raise ValueError("prefix must contain at least four observed frames [B,K,D]")
    q = prefix[:, -1]
    prefix_errors = []
    p = None
    for step, action in enumerate(model.action_encoder(actions).unbind(dim=1)):
        contexts, momenta, transfers = [], [], []
        for batch_index, point in enumerate(q):
            chart = chart_at(point)
            if step == 0:
                observed = prefix[batch_index] if diagnose else prefix[batch_index, -4:]
                coordinates = _coordinates(chart, observed)
                s = coordinates[-1]
                v = _causal_velocity(coordinates, causal_velocity)
                if diagnose:
                    prefix_errors.append(_reconstruction_rms(chart, observed, coordinates).item())
            else:
                s = chart.coordinates(point)
                v = chart.coordinate_velocity(s, p[batch_index])
            transferred = chart.jacobian(s) @ v
            if diagnose:
                transfers.append(0.0 if step == 0 else
                                 (transferred - p[batch_index]).square().mean().sqrt().item())
            contexts.append((chart, s, v))
            momenta.append(transferred)
        p = torch.stack(momenta)
        predictions = model.predictor(q, p, action)
        states, rows = [], []
        for batch_index, ((chart, s, v), raw) in enumerate(zip(contexts, predictions, strict=True)):
            local_acceleration = chart.coordinate_velocity(s, raw)
            state = chart.integrate_intrinsic(s, v, local_acceleration, dt=1.0, substeps=substeps)
            states.append(state)
            if diagnose:
                fine = chart.integrate_intrinsic(s, v, local_acceleration, dt=1.0, substeps=2 * substeps)
                geometry = state.diagnostics
                fit = chart.fit_diagnostics
                rows.append({
                    "tangent_acceleration_rms": state.tangent_acceleration.square().mean().sqrt().item(),
                    "normal_acceleration_rms": state.normal_acceleration.square().mean().sqrt().item(),
                    "chart_reconstruction_rms": (chart.retract(s) - q[batch_index]).square().mean().sqrt().item(),
                    "prefix_reconstruction_rms": prefix_errors[batch_index],
                    "velocity_removed_rms": transfers[batch_index],
                    "dt_halving_rms": (fine.position - state.position).square().mean().sqrt().item(),
                    "metric_condition": geometry.metric_condition.item(),
                    "max_coordinate_radius_ratio": geometry.max_coordinate_radius_ratio.item(),
                    "tangent_normal_inner_product": geometry.tangent_normal_inner_product.item(),
                    "chart_fit_reconstruction_rms": fit.reconstruction_rms.item(),
                    "chart_fit_relative_reconstruction_rms": fit.relative_reconstruction_rms.item(),
                    "chart_design_condition": fit.design_condition.item(),
                })
        q = torch.stack([state.position for state in states])
        p = torch.stack([state.velocity for state in states])
        yield q, p, rows


def _teacher_errors(model, q, actions, causal_velocity, chart_at):
    """Share causal head features and same-chart labels across loss/diagnostics."""
    if q.shape[1] < 7:
        raise ValueError("teacher sequences need at least seven frames")
    anchors, momenta = [], []
    # Flattening order is batch-major, then increasing t=3..T-4, inclusive.
    for sequence in q:
        for t in range(3, q.shape[1] - 3):
            chart = chart_at(sequence[t])
            window = sequence[t-3:t+3]
            coordinates = _coordinates(chart, window)
            jacobian = chart.jacobian(coordinates[3])
            v = _causal_velocity(coordinates[:4], causal_velocity)
            momenta.append(jacobian @ v)
            anchors.append((chart, window, coordinates, jacobian))
    points = q[:, 3:-3].flatten(0, 1)
    encoded_actions = model.action_encoder(actions[:, 3:-3]).flatten(0, 1)
    raw_predictions = model.predictor(points, torch.stack(momenta), encoded_actions)
    for (chart, window, coordinates, jacobian), raw in zip(anchors, raw_predictions, strict=True):
        local_prediction = chart.coordinate_velocity(coordinates[3], raw)
        local_target = _target_local(chart, coordinates[1:])
        yield chart, window[:4], coordinates[:4], jacobian @ (local_prediction - local_target)


def intrinsic_acceleration_loss(model, q, actions, causal_velocity, chart_at):
    """Mean ambient covariant-acceleration MSE at teacher anchors 3..T-4.

    For each anchor, fit once at observed q[t]; coordinate SG over t-3..t
    supplies p=Jv to the same head, and centered coordinate SG over t-2..t+2
    supplies the label only. Error is J(LS(raw)-SG2(s)-Gamma(SG1(s),SG1(s))).
    All coordinates, including both label stencils, use the identical chart.
    """
    losses = [error.square().mean()
              for _, _, _, error in _teacher_errors(model, q, actions, causal_velocity, chart_at)]
    return torch.stack(losses).mean()


@torch.no_grad()
def intrinsic_teacher_geometry(model, q, actions, causal_velocity, chart_at):
    """Label-only teacher diagnostics, in batch-major anchor order 3..T-4.

    chart_heldout_rms reconstructs the entire CAUSAL four-frame observed
    window in the current chart; it is not the identically zero current-anchor
    error. tangential_prediction_rms uses the revised intrinsic teacher target.
    Both RMS values average over complete ambient frame components.
    """
    return [{
        "chart_heldout_rms": _reconstruction_rms(chart, observed, coordinates).item(),
        "tangential_prediction_rms": error.square().mean().sqrt().item(),
    } for chart, observed, coordinates, error
        in _teacher_errors(model, q, actions, causal_velocity, chart_at)]
