"""Train-only local graph geometry for complete native-normalized frame latents.

A frame is one row-major flattened vector q in R^D (all patches/channels, never
patch-pooled). This module does not normalize it. q is dimensionless, velocity
is latent units/model-step, acceleration is latent units/model-step^2, and the
native interval is dt=1 model-step, NOT one second. No positions in m, velocities
in m/s, forces in N, world z-up frame, or OpenCV camera frame (x right/y down/z
forward) are recovered from these coordinates. Synthetic tests use dimensionless
Euclidean coordinates and the same model-step convention.

For local PCA coordinates s=U^T(q-a), fit the anchored normal graph
    g(s) = a + F s + (1/2) B[s,s],   F = U + L,
where U^T U=I and U^T L=U^T B=0. The fitted normal linear correction L avoids
mistaking a PCA secant plane for the exact tangent at a. There is no intercept:
g(0)=a, and U^T(g(s)-a)=s. Indices i,j=0..r-1 are chart coordinates; ambient
indices d=0..D-1 preserve the caller's native flattening order.

J=dg/ds, G=J^T J, P(v)=J solve(G,J^T v). For w=ds/dt, b=B[w,w],
    Gamma(w,w) = solve(G,J^T b),
    d^2s/dt^2 = solve(G,J^T A) - Gamma(w,w),
    d^2q/dt^2 = P(A) + (b-P(b)).
RK4 integrates (s,w); retraction evaluates g at the PREDICTED s, never at a
nearest stored sample. A tensor A is held fixed in ambient coordinates during
the requested step; a callable A(q,p) is reevaluated at each RK stage instead.
Neither route accepts future outcomes. No D-by-D projector/covariance is formed:
PCA uses a neighbor-by-neighbor Gram matrix; chart storage is O(D*r^2).

The intrinsic API instead accepts s and v=ds/dt directly and holds coordinate
covariant acceleration A_local [r] fixed throughout one model step:
    s' = v,   v' = A_local - Gamma(s)[v,v],
    q' = J v, q'' = J A_local + B[v,v] - J Gamma(s)[v,v].
There is no initial velocity projection. Only an explicit chart transfer uses
coordinate_velocity(s,p)=solve(G,J^T p). chart_at_point(q) fixes g(0)=q exactly;
its K fitting samples still come exclusively from the frozen TRAIN bank.

Query charts alone use centered TRAIN PCA and fit a normal quadratic with a
free, unpenalized TRAIN intercept. With c the TRAIN neighborhood mean,
    t_n=U^T(x_n-c), h(t)=c+C+(U+L)t+(1/2)B[t,t],
    t_q=U^T(q-c), g_q(s)=q+(U+L+B*t_q)s+(1/2)B[s,s].
The intercept C is eliminated by centering regression features and targets;
g_q(s)=q+h(t_q+s)-h(t_q). Thus a pure normal query offset cannot bias tangent
or curvature for a fixed TRAIN neighborhood. Its normal displacement is
preserved, not inferred to lie on the training manifold.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import torch
from torch import Tensor


Acceleration = Tensor | Callable[[Tensor, Tensor], Tensor]


def _vector(value: Tensor, reference: Tensor, name: str) -> None:
    if (not isinstance(value, Tensor) or value.shape != reference.shape
            or value.device != reference.device or value.dtype != reference.dtype):
        raise ValueError(f"{name} must match the flattened frame shape, dtype and device")
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} must be finite")


@dataclass(frozen=True)
class FitDiagnostics:
    """Fit errors are Euclidean latent norms per complete frame, not per token."""

    sample_count: int
    rank: int
    reconstruction_rms: Tensor
    relative_reconstruction_rms: Tensor
    design_condition: Tensor
    training_radius: Tensor
    tangent_singular_values: Tensor


@dataclass(frozen=True)
class AccelerationComponents:
    """All ambient vectors are [D]; coordinate vectors are [r].

    tangent_acceleration is the covariant acceleration P(A); normal_acceleration
    is the second fundamental form b-P(b), not the discarded normal part of A.
    Their sum is the ambient acceleration of the constrained trajectory.
    """

    tangent_acceleration: Tensor
    normal_acceleration: Tensor
    coordinate_acceleration: Tensor
    christoffel: Tensor
    coordinate_velocity: Tensor
    projected_velocity: Tensor


@dataclass(frozen=True)
class ProjectionDiagnostics:
    """Input-state diagnostics, plus intrinsic RK-stage/endpoint support.

    reconstruction_error records chart approximation displacement, not snapping.
    coordinate_radius_ratio is the legacy INPUT ||s||/training_radius.
    max_coordinate_radius_ratio is intrinsic-only: the maximum radius ratio
    over input, all RK stages and all substep endpoints. Query charts measure
    this radius about the TRAIN centroid, not the query; other charts use s=0.
    Ratios > 1 flag radial extrapolation, not membership in the training convex
    hull. Coordinates are never clipped. metric_condition concerns r-by-r G.
    """

    reconstruction_error: Tensor
    removed_velocity_norm: Tensor
    removed_acceleration_norm: Tensor
    tangent_normal_inner_product: Tensor
    metric_condition: Tensor
    coordinate_radius_ratio: Tensor
    max_coordinate_radius_ratio: Tensor | None = None


@dataclass(frozen=True)
class IntegrationResult:
    """Updated ambient state; intrinsic calls also retain their exact RK endpoint.

    endpoint_coordinates is s [r] and endpoint_coordinate_velocity is ds/dt [r],
    in dimensionless chart units and chart units/model-step, respectively.
    Ambient integrate leaves them None; existing ambient outputs are unchanged.
    """

    position: Tensor
    velocity: Tensor
    tangent_acceleration: Tensor
    normal_acceleration: Tensor
    diagnostics: ProjectionDiagnostics
    endpoint_coordinates: Tensor | None = None
    endpoint_coordinate_velocity: Tensor | None = None


@dataclass(frozen=True)
class QuadraticChart:
    """Anchored quadratic graph; construct with fit using TRAINING neighbors.

    fit is the numerical primitive: raw tensors cannot prove split provenance.
    Use TrainingLatentGeometry at the data boundary to require an explicit train
    split and freeze a private training-only snapshot. Fitting is detached, but
    projection and integration retain gradients to predictor outputs and inputs.
    """

    anchor: Tensor                 # [D]
    basis: Tensor                  # [D,r], orthonormal coordinate frame U
    linear: Tensor                 # [D,r], graph derivative F at s=0
    quadratic: Tensor              # [D,r,r], symmetric Hessian B
    fit_diagnostics: FitDiagnostics
    training_coordinate_center: Tensor | None = None  # [r], query charts only

    @classmethod
    @torch.no_grad()
    def fit(cls, anchor: Tensor, neighbors: Tensor, rank: int,
            ridge: float) -> QuadraticChart:
        """Fit train-only, complete flattened frames [D], [N,D].

        ridge >= 0 is a dimensionless Tikhonov penalty on RMS-standardized graph
        design columns, after scaling s by its training RMS radius. It never
        regularizes G: the graph property makes G positive definite. ridge=0
        requires a numerically identifiable linear/quadratic design. PCA is the
        uncentered second moment of offsets about the supplied training anchor,
        not a mean-centered fit that silently moves the anchor.
        """
        if (not isinstance(anchor, Tensor) or anchor.ndim != 1
                or anchor.numel() < 1 or anchor.dtype not in (torch.float32, torch.float64)):
            raise ValueError("anchor must be a float32/float64 complete flattened frame [D]")
        if (not isinstance(neighbors, Tensor) or neighbors.ndim != 2
                or neighbors.shape[1] != anchor.numel() or neighbors.shape[0] < 1
                or neighbors.dtype != anchor.dtype or neighbors.device != anchor.device):
            raise ValueError("neighbors must be complete frames [N,D] matching anchor dtype/device")
        if (isinstance(rank, bool) or not isinstance(rank, int)
                or not 1 <= rank <= min(neighbors.shape)):
            raise ValueError("rank must be an integer in [1,min(N,D)]")
        if not math.isfinite(ridge) or ridge < 0:
            raise ValueError("ridge must be finite and nonnegative")
        if not bool(torch.isfinite(anchor).all() and torch.isfinite(neighbors).all()):
            raise ValueError("training anchor/neighbors must be finite")

        offsets = neighbors.detach() - anchor.detach()
        eigenvalues, eigenvectors = torch.linalg.eigh(offsets @ offsets.T)
        eigenvalues = eigenvalues[-rank:].flip(0)
        eigenvectors = eigenvectors[:, -rank:].flip(1)
        eps = torch.finfo(anchor.dtype).eps
        tolerance = eps * neighbors.shape[0] * eigenvalues[0]
        if bool((eigenvalues <= tolerance).any()):
            raise ValueError("training neighborhood has insufficient numerical tangent rank")
        singular = eigenvalues.sqrt()
        basis = offsets.T @ (eigenvectors / singular)
        # Reduced QR repairs snapshot-eigensolver roundoff without any D-by-D Q.
        basis = torch.linalg.qr(basis, mode="reduced").Q
        pivots = basis.abs().argmax(dim=0)
        signs = torch.sign(basis[pivots, torch.arange(rank, device=anchor.device)])
        basis = basis * signs
        coordinates = offsets @ basis
        radius = coordinates.square().sum(dim=1).mean().sqrt()
        normalized = coordinates / radius
        pairs = torch.triu_indices(rank, rank, device=anchor.device)
        i, j = pairs
        factors = torch.where(i == j, 0.5, 1.0).to(anchor.dtype)
        terms = normalized[:, i] * normalized[:, j] * factors
        design = torch.cat((normalized, terms), dim=1)
        scales = design.square().mean(dim=0).sqrt()
        scales = torch.where(scales > 0, scales, torch.ones_like(scales))
        design = design / scales
        design_singular = torch.linalg.svdvals(design)
        if ridge == 0 and (design.shape[0] < design.shape[1] or bool(
                design_singular[-1] <= eps * max(design.shape) * design_singular[0])):
            raise ValueError("quadratic design is rank deficient; use supported neighbors or positive ridge")
        # Fit all ambient residual channels together, then remove their U part.
        # No [N,D] normal-residual copy and no ambient projector are needed.
        gram = design.T @ design / neighbors.shape[0]
        gram.diagonal().add_(ridge)
        coefficients = torch.linalg.solve(gram, design.T @ offsets / neighbors.shape[0])
        coefficients = coefficients / scales[:, None]
        coefficients = coefficients - (coefficients @ basis) @ basis.T
        linear = basis + coefficients[:rank].T / radius
        quadratic = anchor.new_zeros((anchor.numel(), rank, rank))
        normal_quadratic = coefficients[rank:].T / radius.square()
        quadratic[:, i, j] = normal_quadratic
        quadratic[:, j, i] = normal_quadratic
        reconstructed_offsets = coordinates @ linear.T + 0.5 * torch.einsum(
            "ni,dij,nj->nd", coordinates, quadratic, coordinates)
        error = (reconstructed_offsets - offsets).square().sum(dim=1).mean().sqrt()
        rms = offsets.square().sum(dim=1).mean().sqrt()
        condition = (design_singular[0] / design_singular[-1]
                     if design.shape[0] >= design.shape[1] and bool(design_singular[-1] > 0)
                     else anchor.new_tensor(float("inf")))
        diagnostics = FitDiagnostics(neighbors.shape[0], rank, error, error / rms,
                                     condition, coordinates.norm(dim=1).max(), singular)
        return cls(anchor.detach().clone(), basis, linear, quadratic, diagnostics)

    @classmethod
    @torch.no_grad()
    def _fit_at_point(cls, q: Tensor, neighbors: Tensor, rank: int,
                      ridge: float) -> QuadraticChart:
        """Fit validated TRAIN neighbors with a free normal intercept, then q.

        c is the TRAIN mean, t=U^T(x-c), z=t/R_RMS. Centering both the target
        and phi(z)=[z_i, z_i*z_j*(1/2 if i=j else 1)] eliminates a free
        unpenalized normal intercept; ridge penalizes RMS-standardized centered
        columns only. This recovers quadratic curvature without fitting the
        query's normal displacement as a slope or Hessian. Translate derivatives
        to t_q=U^T(q-c), and replace ONLY the resulting intercept by exact q.
        Indices/units/frames are those in the module docstring; no future data.
        """
        # Subtract a TRAIN row before averaging to retain translated precision.
        offsets = neighbors - neighbors[0]
        mean_offset = offsets.mean(dim=0)
        offsets -= mean_offset
        eigenvalues, eigenvectors = torch.linalg.eigh(offsets @ offsets.T)
        eigenvalues = eigenvalues[-rank:].flip(0)
        eigenvectors = eigenvectors[:, -rank:].flip(1)
        eps = torch.finfo(q.dtype).eps
        if bool((eigenvalues <= eps * neighbors.shape[0] * eigenvalues[0]).any()):
            raise ValueError("training neighborhood has insufficient numerical tangent rank")
        singular = eigenvalues.sqrt()
        basis = offsets.T @ (eigenvectors / singular)
        basis = torch.linalg.qr(basis, mode="reduced").Q
        pivots = basis.abs().argmax(dim=0)
        signs = torch.sign(basis[pivots, torch.arange(rank, device=q.device)])
        basis = basis * signs
        coordinates = offsets @ basis
        radius = coordinates.square().sum(dim=1).mean().sqrt()
        normalized = coordinates / radius
        i, j = torch.triu_indices(rank, rank, device=q.device)
        factors = torch.where(i == j, 0.5, 1.0).to(q.dtype)
        terms = normalized[:, i] * normalized[:, j] * factors
        design = torch.cat((normalized, terms), dim=1)
        design -= design.mean(dim=0)
        scales = design.square().mean(dim=0).sqrt()
        scales = torch.where(scales > 0, scales, torch.ones_like(scales))
        design /= scales
        design_singular = torch.linalg.svdvals(design)
        if ridge == 0 and (design.shape[0] <= design.shape[1] or bool(
                design_singular[-1] <= eps * max(design.shape) * design_singular[0])):
            raise ValueError("quadratic design is rank deficient; use supported neighbors or positive ridge")
        gram = design.T @ design / neighbors.shape[0]
        gram.diagonal().add_(ridge)
        coefficients = torch.linalg.solve(gram, design.T @ offsets / neighbors.shape[0])
        coefficients /= scales[:, None]
        coefficients -= (coefficients @ basis) @ basis.T
        quadratic = q.new_zeros((q.numel(), rank, rank))
        normal_quadratic = coefficients[rank:].T / radius.square()
        quadratic[:, i, j] = normal_quadratic
        quadratic[:, j, i] = normal_quadratic
        query_offset = q - neighbors[0] - mean_offset
        query_coordinates = basis.T @ query_offset
        linear = basis + coefficients[:rank].T / radius + quadratic @ query_coordinates
        relative_coordinates = coordinates - query_coordinates
        reconstructed_offsets = relative_coordinates @ linear.T + 0.5 * torch.einsum(
            "ni,dij,nj->nd", relative_coordinates, quadratic, relative_coordinates)
        error = (reconstructed_offsets - offsets + query_offset).square().sum(dim=1).mean().sqrt()
        rms = (offsets - query_offset).square().sum(dim=1).mean().sqrt()
        condition = (design_singular[0] / design_singular[-1]
                     if design.shape[0] > design.shape[1] and bool(design_singular[-1] > 0)
                     else q.new_tensor(float("inf")))
        diagnostics = FitDiagnostics(neighbors.shape[0], rank, error, error / rms,
                                     condition, coordinates.norm(dim=1).max(), singular)
        return cls(q.detach().clone(), basis, linear, quadratic, diagnostics,
                   -query_coordinates)

    def coordinates(self, point: Tensor) -> Tensor:
        """Graph coordinate s=U^T(point-anchor), including off-graph points."""
        _vector(point, self.anchor, "point")
        return self.basis.T @ (point - self.anchor)

    def _coordinate(self, value: Tensor, name: str) -> None:
        if (not isinstance(value, Tensor) or value.shape != (self.basis.shape[1],)
                or value.dtype != self.anchor.dtype or value.device != self.anchor.device):
            raise ValueError(f"{name} must be a chart vector [r] with chart dtype/device")
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"{name} must be finite")

    def reconstruct(self, coordinates: Tensor) -> Tensor:
        """Evaluate g(s) continuously, NOT nearest-neighbor lookup."""
        self._coordinate(coordinates, "coordinates")
        return (self.anchor + self.linear @ coordinates
                + 0.5 * torch.einsum("dij,i,j->d", self.quadratic, coordinates, coordinates))

    def retract(self, coordinates: Tensor) -> Tensor:
        """Explicit coordinate retraction API: input is [r], not ambient [D]."""
        return self.reconstruct(coordinates)

    def jacobian(self, coordinates: Tensor) -> Tensor:
        self._coordinate(coordinates, "coordinates")
        return self.linear + torch.einsum("dij,j->di", self.quadratic, coordinates)

    def project_coordinates(self, coordinates: Tensor, vector: Tensor) -> Tensor:
        """Project ambient vector [D] at g(coordinates), without materializing P."""
        _vector(vector, self.anchor, "vector")
        jacobian = self.jacobian(coordinates)
        return jacobian @ torch.linalg.solve(jacobian.T @ jacobian, jacobian.T @ vector)

    def project(self, point: Tensor, vector: Tensor) -> Tensor:
        """Project at the graph coordinate of ambient point [D]."""
        return self.project_coordinates(self.coordinates(point), vector)

    def coordinate_velocity(self, s: Tensor, p: Tensor) -> Tensor:
        """Lift ambient p [D] to v [r] by least squares: v=(J^T J)^-1 J^T p.

        Use explicitly when transferring velocity between charts. J v is the
        tangent part of p, so J^T(J v-p)=0 even when the chart tangents differ.
        s is dimensionless; p and v use latent/chart units per model-step, not
        m/s. This operation does not change s or reconstruct/snap a position.
        """
        _vector(p, self.anchor, "velocity")
        jacobian = self.jacobian(s)
        return torch.linalg.solve(jacobian.T @ jacobian, jacobian.T @ p)

    def christoffel(self, s: Tensor, v: Tensor) -> Tensor:
        """Return Gamma(s)[v,v]=solve(J^T J,J^T B[v,v]), a vector [r].

        Indices i,j=0..r-1 contract the symmetric Hessian B[d,i,j]; d=0..D-1
        follows native flattening. v is the EXACT coordinate velocity ds/dt,
        not an ambient velocity to project. Output units are chart/model-step^2.
        """
        self._coordinate(v, "coordinate velocity")
        jacobian = self.jacobian(s)
        bending = (self.quadratic @ v) @ v
        return torch.linalg.solve(jacobian.T @ jacobian, jacobian.T @ bending)

    def _components(self, coordinates: Tensor, coordinate_velocity: Tensor,
                    acceleration: Tensor) -> AccelerationComponents:
        jacobian = self.jacobian(coordinates)
        metric = jacobian.T @ jacobian
        bending = torch.einsum("dij,i,j->d", self.quadratic,
                               coordinate_velocity, coordinate_velocity)
        covariant = torch.linalg.solve(metric, jacobian.T @ acceleration)
        christoffel = torch.linalg.solve(metric, jacobian.T @ bending)
        return AccelerationComponents(jacobian @ covariant, bending - jacobian @ christoffel,
                                      covariant - christoffel, christoffel,
                                      coordinate_velocity, jacobian @ coordinate_velocity)

    def acceleration_components(self, point: Tensor, velocity: Tensor,
                                acceleration: Tensor) -> AccelerationComponents:
        """Compute Gauss/Christoffel decomposition after tangent-projecting p,A."""
        _vector(velocity, self.anchor, "velocity")
        _vector(acceleration, self.anchor, "acceleration")
        coordinates = self.coordinates(point)
        jacobian = self.jacobian(coordinates)
        coordinate_velocity = torch.linalg.solve(jacobian.T @ jacobian, jacobian.T @ velocity)
        return self._components(coordinates, coordinate_velocity, acceleration)

    def integrate(self, point: Tensor, velocity: Tensor, acceleration: Acceleration,
                  dt: float = 1.0, substeps: int = 1) -> IntegrationResult:
        """Integrate s'=w, w'=G^-1 J^T A-Gamma(w,w) with classical RK4.

        Geometry stays fixed during this call. Moving charts are selected again
        by TrainingLatentGeometry.integrate at each model step. Off-graph input
        displacement and removed velocity are reported, never hidden as an exact
        manifold projection. Returned accelerations/diagnostics refer to the
        input coordinate. A callable receives reconstructed stage position and
        tangent stage velocity only; a tensor is held ambient-fixed for dt.
        """
        _vector(velocity, self.anchor, "velocity")
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive in model-step units")
        if isinstance(substeps, bool) or not isinstance(substeps, int) or substeps < 1:
            raise ValueError("substeps must be a positive integer")
        s = self.coordinates(point)
        jacobian = self.jacobian(s)
        metric = jacobian.T @ jacobian
        w = torch.linalg.solve(metric, jacobian.T @ velocity)
        if not callable(acceleration):
            _vector(acceleration, self.anchor, "acceleration")

        def evaluate(x: Tensor, v: Tensor) -> Tensor:
            if not callable(acceleration):
                return acceleration
            value = acceleration(self.reconstruct(x), self.jacobian(x) @ v)
            _vector(value, self.anchor, "callable acceleration")
            return value

        initial_acceleration = evaluate(s, w)
        components = self._components(s, w, initial_acceleration)
        diagnostics = ProjectionDiagnostics(
            (self.reconstruct(s) - point).norm(),
            (velocity - components.projected_velocity).norm(),
            (initial_acceleration - components.tangent_acceleration).norm(),
            torch.dot(components.tangent_acceleration, components.normal_acceleration),
            torch.linalg.cond(metric), s.norm() / self.fit_diagnostics.training_radius)

        def rhs(x: Tensor, v: Tensor) -> Tensor:
            j = self.jacobian(x)
            b = torch.einsum("dij,i,j->d", self.quadratic, v, v)
            return torch.linalg.solve(j.T @ j, j.T @ (evaluate(x, v) - b))

        h = dt / substeps
        for step in range(substeps):
            k1s = w
            k1w = components.coordinate_acceleration if step == 0 else rhs(s, w)
            k2s = w + 0.5 * h * k1w
            k2w = rhs(s + 0.5 * h * k1s, k2s)
            k3s = w + 0.5 * h * k2w
            k3w = rhs(s + 0.5 * h * k2s, k3s)
            k4s = w + h * k3w
            k4w = rhs(s + h * k3s, k4s)
            s = s + (h / 6) * (k1s + 2 * k2s + 2 * k3s + k4s)
            w = w + (h / 6) * (k1w + 2 * k2w + 2 * k3w + k4w)
        return IntegrationResult(self.reconstruct(s), self.jacobian(s) @ w,
                                 components.tangent_acceleration, components.normal_acceleration,
                                 diagnostics)

    def integrate_intrinsic(self, s: Tensor, v: Tensor, A_local: Tensor,
                            dt: float = 1.0, substeps: int = 2) -> IntegrationResult:
        """RK4 for s'=v, v'=A_local-Gamma(s)[v,v], using input v unchanged.

        s, v and A_local are [r], respectively chart units, chart/model-step
        and chart/model-step^2; dt is in model-steps, NOT seconds. A_local is
        covariant acceleration in this chart's coordinate basis and is held
        coordinate-constant at ALL RK stages, not ambient-constant. Thus its
        ambient tangent lift J(s) A_local generally varies during the step.

        Geometry is fixed for this call. No ambient initial state is projected:
        q=g(s), p=J(s)v by definition. Recharting is an explicit caller operation
        via coordinate_velocity. Returned position/velocity are ambient [D];
        input-time accelerations are J A_local and B[v,v]-J Gamma(s)[v,v].
        Reconstruction/removed-vector diagnostics are therefore exactly zero.
        No future observations, labels, parameters or force in N are accepted.
        The support maximum covers the input, every RK stage and each substep
        endpoint, relative to the centered TRAIN radius for query charts. It is
        not a bound on the continuous trajectory between stages. Monitoring uses
        only detached [r] coordinates/scalar norms, never ambient stage states.
        """
        self._coordinate(v, "coordinate velocity")
        self._coordinate(A_local, "coordinate acceleration")
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive in model-step units")
        if isinstance(substeps, bool) or not isinstance(substeps, int) or substeps < 1:
            raise ValueError("substeps must be a positive integer")
        jacobian = self.jacobian(s)
        metric = jacobian.T @ jacobian
        bending = (self.quadratic @ v) @ v
        gamma = torch.linalg.solve(metric, jacobian.T @ bending)
        tangent = jacobian @ A_local
        normal = bending - jacobian @ gamma
        zero = s.new_zeros(())
        radius = self.fit_diagnostics.training_radius
        support_center = self.training_coordinate_center

        def support_norm(x: Tensor) -> Tensor:
            coordinates = x.detach()
            if support_center is not None:
                coordinates = coordinates - support_center
            return coordinates.norm()

        max_radius = support_norm(s)

        def rhs(x: Tensor, w: Tensor) -> Tensor:
            nonlocal max_radius
            max_radius = torch.maximum(max_radius, support_norm(x))
            # Validate only public inputs, not each RK stage. No ambient q,p,
            # projection, diagnostic, or D-by-D matrix is needed in the stages.
            j = self.linear + self.quadratic @ x
            b = (self.quadratic @ w) @ w
            return A_local - torch.linalg.solve(j.T @ j, j.T @ b)

        x, w = s, v
        h = dt / substeps
        for step in range(substeps):
            k1s = w
            k1w = A_local - gamma if step == 0 else rhs(x, w)
            k2s = w + 0.5 * h * k1w
            k2w = rhs(x + 0.5 * h * k1s, k2s)
            k3s = w + 0.5 * h * k2w
            k3w = rhs(x + 0.5 * h * k2s, k3s)
            k4s = w + h * k3w
            k4w = rhs(x + h * k3s, k4s)
            x = x + (h / 6) * (k1s + 2 * k2s + 2 * k3s + k4s)
            w = w + (h / 6) * (k1w + 2 * k2w + 2 * k3w + k4w)
            max_radius = torch.maximum(max_radius, support_norm(x))
        diagnostics = ProjectionDiagnostics(
            zero, zero, zero, torch.dot(tangent, normal), torch.linalg.cond(metric),
            s.norm() / radius, max_radius / radius)
        return IntegrationResult(self.reconstruct(x), self.jacobian(x) @ w,
                                 tangent, normal, diagnostics, x, w)


class TrainingLatentGeometry:
    """Immutable train-bank boundary; select local charts using present q only.

    split must explicitly equal 'train'; raw labels cannot authenticate dataset
    provenance, so the caller must derive it from the actual dataset manifest.
    Rows must already contain the native normalization and COMPLETE flattened
    frames in chronological-index order chosen by the caller. The bank is never
    renormalized, extended or updated from future outcomes during rollout.
    Neighbor distance ties use the original training row index deterministically.
    """

    @torch.no_grad()
    def __init__(self, training_states: Tensor, *, split: str,
                 neighbor_count: int, rank: int, ridge: float):
        if split != "train":
            raise ValueError("geometry fitting permits the train split only")
        if (not isinstance(training_states, Tensor) or training_states.ndim != 2
                or min(training_states.shape) < 1
                or training_states.dtype not in (torch.float32, torch.float64)
                or not bool(torch.isfinite(training_states).all())):
            raise ValueError("training_states must be finite float32/float64 complete frames [N,D]")
        if (isinstance(neighbor_count, bool) or not isinstance(neighbor_count, int)
                or not 1 <= neighbor_count <= training_states.shape[0]):
            raise ValueError("neighbor_count must be in [1,N]")
        if (isinstance(rank, bool) or not isinstance(rank, int)
                or not 1 <= rank <= min(neighbor_count, training_states.shape[1])):
            raise ValueError("rank must be in [1,min(neighbor_count,D)]")
        if not math.isfinite(ridge) or ridge < 0:
            raise ValueError("ridge must be finite and nonnegative")
        self._states = training_states.detach().clone()
        self.neighbor_count = neighbor_count
        self.rank = rank
        self.ridge = ridge

    @torch.no_grad()
    def chart(self, point: Tensor) -> QuadraticChart:
        """Anchor at nearest train row; neighbors are nearest to that anchor.

        Only the chart ORIGIN is a sample. Prediction is never replaced with it.
        Direct cdist kernels avoid both a bank-sized [N,D] difference allocation
        and cancellation of squared norms for large translated latent vectors.
        """
        _vector(point, self._states[0], "point")
        distances = torch.cdist(point[None], self._states,
                                compute_mode="donot_use_mm_for_euclid_dist")[0]
        anchor_index = distances.argmin()
        anchor = self._states[anchor_index]
        distances = torch.cdist(anchor[None], self._states,
                                compute_mode="donot_use_mm_for_euclid_dist")[0]
        indices = torch.argsort(distances, stable=True)[:self.neighbor_count]
        return QuadraticChart.fit(anchor, self._states[indices], self.rank, self.ridge)

    @torch.no_grad()
    def chart_at_point(self, q: Tensor) -> QuadraticChart:
        """Fit a centered TRAIN neighborhood, then anchor at exact query q [D].

        PCA and free-intercept normal regression use only the K nearest TRAIN
        rows. The derivatives are evaluated at t_q=U^T(q-c), then the intercept
        is replaced by q: g(0)=q even off-manifold, without normal-offset bias.
        q is not appended to the fit. Distances are measured from q, NOT from
        its nearest row; ties retain TRAIN row order. The radial support center
        and radius remain those of the TRAIN neighborhood. This opt-in API
        leaves archived chart(), fit() and integrate() behavior unchanged.
        """
        _vector(q, self._states[0], "point")
        distances = torch.cdist(q[None], self._states,
                                compute_mode="donot_use_mm_for_euclid_dist")[0]
        indices = torch.argsort(distances, stable=True)[:self.neighbor_count]
        return QuadraticChart._fit_at_point(q, self._states[indices], self.rank, self.ridge)

    def integrate(self, point: Tensor, velocity: Tensor, acceleration: Acceleration,
                  dt: float = 1.0, substeps: int = 1) -> IntegrationResult:
        """Select a moving train chart, then retract at predicted coordinates."""
        return self.chart(point).integrate(point, velocity, acceleration, dt, substeps)
