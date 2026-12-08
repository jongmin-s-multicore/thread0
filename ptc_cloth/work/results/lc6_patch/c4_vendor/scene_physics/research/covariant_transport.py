"""A geodesic residual update and parallel transport on one fixed TRAIN chart.

For g(z)=a+F z+B[z,z]/2, J=dg/dz and G=J.T J, use
    Gamma(z)[u,v] = solve(G, J.T B[u,v]).
The dimensionless path parameter lambda runs from 0 to 1, NOT physical time:
    z' = eta,  eta' = -Gamma(z)[eta,eta],
    w' = -Gamma(z)[eta,w].
The initial eta is a position residual; w is the independently corrected
state. In particular, neither Gamma[w,w] nor a path initialized with w is used.

Ambient indices d=0..D-1 retain native row-major patch/channel flattening;
coordinate indices i,j=0..r-1 use this chart's existing basis. z and eta have
latent chart units (lambda is dimensionless); w retains the independent state
units supplied by the caller, conventionally chart units/model-step after SG
initialization. There is no additional dt/model-time multiplier. These are not
positions in m, velocities in m/s, forces in N, or time in s; neither a world
z-up frame nor an OpenCV camera frame (x right, y down, z forward) is recovered.
No fitting, chart selection, future observations/labels, or ambient D-by-D
matrices are needed here. The existing chart and its TRAIN support stay fixed.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .covariant_geometry import QuadraticChart


@dataclass(frozen=True)
class ExpTransportResult:
    """Endpoint z, dz/dlambda and transported independent w, each shaped [r].

    When requested, max_coordinate_radius_ratio is a detached scalar Tensor:
    max ||z-center_TRAIN|| / radius_TRAIN over all RK stages and substep
    endpoints. Otherwise it is None and no support norms are computed. This
    sampled radial diagnostic neither bounds the continuous path between stages
    nor tests membership in the TRAIN convex hull. Extrapolation is not clipped.

    max_metric_condition is the largest spectral kappa_2(G)=sigma_max/sigma_min;
    min_metric_eigenvalue is the smallest eigenvalue of G, minimized separately.
    Both are detached scalars sampled on this SAME chart at all four stages
    and every actual RK4 substep endpoint (including the terminal endpoint).
    They are None when diagnostics are disabled. These are coordinate-dependent
    numerical diagnostics, not a conditioning bound between the sampled points.
    """

    coordinates: Tensor
    path_velocity: Tensor
    transported: Tensor
    max_coordinate_radius_ratio: Tensor | None = None
    max_metric_condition: Tensor | None = None
    min_metric_eigenvalue: Tensor | None = None


def _require_finite(name: str, *values: Tensor) -> None:
    if any(not bool(torch.isfinite(value).all()) for value in values):
        raise ValueError(f"{name} must be finite")


def exp_transport(chart: QuadraticChart, s: Tensor, eta: Tensor, w: Tensor,
                  substeps: int = 2, *, diagnose: bool = False) -> ExpTransportResult:
    """Integrate (z,eta,w) with SAME classical RK4 stages, h=1/substeps.

    s is the STARTING coordinate z(0), not the path parameter; all three inputs
    are [r] with chart dtype/device. eta(0)=xi_q comes only from the position
    residual; w(0)=w_current+xi_p is corrected BEFORE transport. Outputs retain
    gradients to both residuals, including dependence of transported w on the
    position residual through its actual geodesic path. The position path is
    independent of w. No projection or state correction is performed internally.

    Gamma's two contractions share a single r-by-r metric solve with two RHS
    columns. Singular solves propagate their error; nonfinite inputs, stages,
    geometry contractions and endpoints raise ValueError. No regularization,
    pseudoinverse, clipping, detached evolution or Euclidean fallback is used.
    """
    chart._coordinate(s, "starting coordinates")
    chart._coordinate(eta, "path velocity")
    chart._coordinate(w, "transported state")
    if isinstance(substeps, bool) or not isinstance(substeps, int) or substeps < 1:
        raise ValueError("substeps must be a positive integer")

    max_radius: Tensor | None = None
    max_condition: Tensor | None = None
    min_eigenvalue: Tensor | None = None
    radius: Tensor | None = None
    center: Tensor | None = None
    if diagnose:
        radius = chart.fit_diagnostics.training_radius.detach()
        _require_finite("training radius", radius)
        if not bool(radius > 0):
            raise ValueError("training radius must be positive")
        if chart.training_coordinate_center is not None:
            chart._coordinate(chart.training_coordinate_center, "training coordinate center")
            center = chart.training_coordinate_center.detach()

    def record(x: Tensor, metric: Tensor | None = None) -> None:
        nonlocal max_radius, max_condition, min_eigenvalue
        with torch.no_grad():
            x = x.detach()
            relative = x if center is None else x - center
            reached = relative.norm()
            _require_finite("support radius", reached)
            max_radius = reached if max_radius is None else torch.maximum(max_radius, reached)
            if metric is None:
                # An actual substep endpoint is not generally its k4 stage point.
                jacobian = chart.jacobian(x)
                metric = jacobian.T @ jacobian
            metric = metric.detach()
            _require_finite("diagnostic metric", metric)
            condition = torch.linalg.cond(metric)
            eigenvalues = torch.linalg.eigvalsh(metric)
            _require_finite("diagnostic metric spectrum", condition, eigenvalues)
            max_condition = condition if max_condition is None else torch.maximum(max_condition, condition)
            smallest = eigenvalues[0]
            min_eigenvalue = smallest if min_eigenvalue is None else torch.minimum(min_eigenvalue, smallest)

    def rhs(x: Tensor, v: Tensor, transported: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        _require_finite("RK4 stage state", v, transported)
        jacobian = chart.jacobian(x)  # Also validates finite stage coordinates.
        metric = jacobian.T @ jacobian
        # B[v,.] is shared by B[v,v] and B[v,w]; no Christoffel r^3 tensor.
        bending = (chart.quadratic @ v) @ torch.stack((v, transported), dim=1)
        _require_finite("RK4 stage geometry", jacobian, metric, bending)
        connections = torch.linalg.solve(metric, jacobian.T @ bending)
        _require_finite("RK4 stage connection", connections)
        if diagnose:
            record(x, metric)
        return v, -connections[:, 0], -connections[:, 1]

    x, v, transported = s, eta, w
    h = 1.0 / substeps
    for _ in range(substeps):
        k1x, k1v, k1w = rhs(x, v, transported)
        k2x, k2v, k2w = rhs(x + 0.5 * h * k1x,
                           v + 0.5 * h * k1v, transported + 0.5 * h * k1w)
        k3x, k3v, k3w = rhs(x + 0.5 * h * k2x,
                           v + 0.5 * h * k2v, transported + 0.5 * h * k2w)
        k4x, k4v, k4w = rhs(x + h * k3x, v + h * k3v, transported + h * k3w)
        x = x + (h / 6) * (k1x + 2 * k2x + 2 * k3x + k4x)
        v = v + (h / 6) * (k1v + 2 * k2v + 2 * k3v + k4v)
        transported = transported + (h / 6) * (k1w + 2 * k2w + 2 * k3w + k4w)
        _require_finite("RK4 endpoint", x, v, transported)
        if diagnose:
            record(x)

    ratio = None
    if diagnose:
        # Every positive-substep integration has recorded stages and endpoints.
        assert max_radius is not None and radius is not None
        ratio = max_radius / radius
        _require_finite("support radius ratio", ratio)
    return ExpTransportResult(x, v, transported, ratio,
                              max_metric_condition=max_condition,
                              min_metric_eigenvalue=min_eigenvalue)
