"""Numerical C4 tests on dimensionless analytic graphs; no study data or labels.

The path parameter is lambda in [0,1], not seconds or model time. On a parabola
x -> (x,k*x*x/2), arc length F(x) satisfies F(x1)=F(x0)+eta0*sqrt(G(x0));
eta1 and a transported component both scale by sqrt(G(x0)/G(x1)). A rotated
parabolic cylinder extends this exact solution to independent rank-2 directions.
RK4 balance/convergence tolerances below allow O(h^4) global truncation error;
identity/linearity checks allow only floating-point roundoff.
"""
import math
from dataclasses import replace

import pytest
import torch
from torch import Tensor
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from scene_physics.research.covariant_geometry import (
    FitDiagnostics, QuadraticChart, TrainingLatentGeometry,
)
from scene_physics.research.covariant_transport import exp_transport


DTYPE = torch.float64


def vector(values, dtype=DTYPE):
    return torch.tensor(values, dtype=dtype)


def graph_chart(quadratic, *, basis=None, anchor=None, radius=1.0):
    """Construct exact synthetic g(z)=anchor+basis*z+B[z,z]/2, not a data fit."""
    dimension, rank, _ = quadratic.shape
    if basis is None:
        basis = torch.eye(dimension, rank, dtype=quadratic.dtype)
    if anchor is None:
        anchor = quadratic.new_zeros(dimension)
    zero = quadratic.new_zeros(())
    # No samples were fitted; the prescribed radius defines synthetic support.
    fit = FitDiagnostics(0, rank, zero, zero, quadratic.new_ones(()),
                         quadratic.new_tensor(radius), quadratic.new_ones(rank))
    return QuadraticChart(anchor, basis, basis, quadratic, fit)


def parabola_chart(k=1.4):
    quadratic = torch.zeros((2, 1, 1), dtype=DTYPE)
    quadratic[1, 0, 0] = k
    return graph_chart(quadratic)


def paraboloid_chart(k=1.0):
    quadratic = torch.zeros((3, 2, 2), dtype=DTYPE)
    quadratic[2] = k * torch.eye(2, dtype=DTYPE)
    return graph_chart(quadratic)


def mixed_chart():
    quadratic = torch.zeros((3, 2, 2), dtype=DTYPE)
    quadratic[2] = vector([[1, 1], [1, 3]])
    return graph_chart(quadratic)


def arc(x, k):
    return 0.5 * (x * math.sqrt(1 + k * k * x * x) + math.asinh(k * x) / k)


def exact_parabola(x0, eta0, w0, k):
    target = arc(x0, k) + eta0 * math.sqrt(1 + k * k * x0 * x0)
    x = x0 + eta0
    for _ in range(20):
        x -= (arc(x, k) - target) / math.sqrt(1 + k * k * x * x)
    scale = math.sqrt((1 + k * k * x0 * x0) / (1 + k * k * x * x))
    return x, eta0 * scale, w0 * scale


def metric_products(chart, s, eta, w):
    j = chart.jacobian(s)
    ambient_eta, ambient_w = j @ eta, j @ w
    return torch.stack((ambient_eta.square().sum(), ambient_w.square().sum(),
                        ambient_eta @ ambient_w))


def test_parabola_matches_analytic_arclength_and_fourth_order_convergence():
    k, x0, eta0, w0 = 1.4, 0.1, 0.455, -0.31
    chart = parabola_chart(k)
    expected = vector(exact_parabola(x0, eta0, w0, k))
    initial = metric_products(chart, vector([x0]), vector([eta0]), vector([w0]))
    errors, balance_errors = [], []
    for substeps in (4, 8, 16):
        result = exp_transport(chart, vector([x0]), vector([eta0]), vector([w0]), substeps)
        actual = torch.cat((result.coordinates, result.path_velocity, result.transported))
        errors.append((actual - expected).norm().item())
        balance_errors.append((metric_products(chart, result.coordinates, result.path_velocity,
                                               result.transported) - initial).abs().max().item())
    # Classical RK4 global error is O(h^4), approaching 16 under step halving.
    assert 10 < errors[0] / errors[1] < 22
    assert 10 < errors[1] / errors[2] < 22
    assert errors[-1] < 2e-7
    assert balance_errors[-1] < 2e-8


def test_rotated_cylinder_off_direction_transport_matches_exact_solution():
    k = 1.1
    curved, flat = vector([0.6, 0.8]), vector([-0.8, 0.6])
    quadratic = torch.zeros((3, 2, 2), dtype=DTYPE)
    quadratic[2] = k * torch.outer(curved, curved)  # Includes mixed B[0,1].
    chart = graph_chart(quadratic)
    x0, y0, eta_x, eta_y, w_x, w_y = 0.21, -0.12, 0.43, -0.31, -0.27, 0.62
    s = curved * x0 + flat * y0
    eta = curved * eta_x + flat * eta_y
    w = curved * w_x + flat * w_y
    x1, eta_x1, w_x1 = exact_parabola(x0, eta_x, w_x, k)
    result = exp_transport(chart, s, eta, w, substeps=16)
    assert torch.allclose(result.coordinates, curved * x1 + flat * (y0 + eta_y),
                          atol=2e-8, rtol=0)
    assert torch.allclose(result.path_velocity, curved * eta_x1 + flat * eta_y,
                          atol=2e-8, rtol=0)
    assert torch.allclose(result.transported, curved * w_x1 + flat * w_y,
                          atol=2e-8, rtol=0)
    assert torch.allclose(metric_products(chart, result.coordinates, result.path_velocity,
                                          result.transported),
                          metric_products(chart, s, eta, w), atol=2e-8, rtol=0)
    # eta_x*w_x < 0: correct transport increases w_x toward zero. Substituting
    # Gamma[w,w] gives the opposite sign on this same positive-x path.
    assert (curved @ result.transported).item() > w_x + 0.02
    # Transport along the independent w-initialized geodesic is a different
    # answer; it cannot stand in for transport along the actual eta path.
    separate_path = exp_transport(chart, s, w, w, substeps=16)
    assert (separate_path.transported - result.transported).norm().item() > 0.02


@pytest.mark.parametrize("substeps", [1, 2, 5])
def test_paraboloid_shared_rk_stages_keep_off_direction_transport_linear(substeps):
    chart = paraboloid_chart()
    s, eta, w = vector([0.2, 0]), vector([0.8, 0]), vector([-0.3, 0.65])
    result = exp_transport(chart, s, eta, w, substeps)
    # The radial geodesic stays at y=0. Its radial eta and w obey the same
    # linear transport equation at EVERY shared stage, even for coarse RK4.
    assert result.coordinates[1].item() == 0
    assert result.path_velocity[1].item() == 0
    assert result.transported[1].item() == w[1].item()
    assert result.transported[0].item() == pytest.approx(
        (w[0] / eta[0] * result.path_velocity[0]).item(), abs=2e-15)
    changed_w = exp_transport(chart, s, eta, vector([0.7, -0.4]), substeps)
    assert torch.equal(changed_w.coordinates, result.coordinates)
    assert torch.equal(changed_w.path_velocity, result.path_velocity)
    doubled = exp_transport(chart, s, eta, 2 * w, substeps)
    assert torch.allclose(doubled.transported, 2 * result.transported, atol=2e-15, rtol=0)


def test_nonradial_mixed_surface_preserves_metric_norms_and_pairing():
    chart = mixed_chart()
    s, eta, w = vector([0.2, -0.1]), vector([0.35, 0.25]), vector([-0.25, 0.6])
    result = exp_transport(chart, s, eta, w, substeps=32)
    # Metric compatibility preserves both norms and eta.w analytically.
    # RK4 does not conserve them exactly: h=1/32 permits global O(h^4) error.
    assert torch.allclose(metric_products(chart, result.coordinates, result.path_velocity,
                                          result.transported),
                          metric_products(chart, s, eta, w), atol=1e-7, rtol=0)


@pytest.mark.parametrize("dtype,atol", [(torch.float64, 2e-14), (torch.float32, 3e-7)])
def test_flat_full_dimensional_chart_is_original_residual_addition(dtype, atol):
    basis = vector([[0.6, -0.8], [0.8, 0.6]], dtype)
    chart = graph_chart(torch.zeros((2, 2, 2), dtype=dtype), basis=basis,
                        anchor=vector([0.3, -0.5], dtype))
    s, w = vector([0.15, -0.22], dtype), vector([0.4, -0.7], dtype)
    r_q, r_p = vector([-0.1, 0.5], dtype), vector([0.8, -0.2], dtype)
    xi_q = chart.coordinate_velocity(s, r_q)
    corrected = w + chart.coordinate_velocity(s, r_p)
    result = exp_transport(chart, s, xi_q, corrected)
    assert torch.allclose(chart.reconstruct(result.coordinates), chart.reconstruct(s) + r_q,
                          atol=atol, rtol=0)
    assert torch.allclose(chart.jacobian(result.coordinates) @ result.transported,
                          chart.jacobian(s) @ w + r_p, atol=atol, rtol=0)
    assert torch.equal(result.path_velocity, xi_q)
    assert torch.equal(result.transported, corrected)
    assert result.max_coordinate_radius_ratio is None


def test_flat_low_dimensional_chart_keeps_only_tangent_residuals():
    basis = vector([[0.6, 0], [0.8, 0], [0, 1]])
    chart = graph_chart(torch.zeros((3, 2, 2), dtype=DTYPE), basis=basis,
                        anchor=vector([0.3, 0.4, -0.5]))
    s, w = vector([0.1, -0.3]), vector([0.2, 0.5])
    r_q, r_p = vector([0.7, -0.2, 0.4]), vector([0.1, 0.8, -0.2])
    xi_q, xi_p = chart.coordinate_velocity(s, r_q), chart.coordinate_velocity(s, r_p)
    result = exp_transport(chart, s, xi_q, w + xi_p)
    next_q = chart.reconstruct(result.coordinates)
    next_p = chart.jacobian(result.coordinates) @ result.transported
    assert torch.allclose(next_q, chart.reconstruct(s) + basis @ xi_q, atol=2e-14, rtol=0)
    assert torch.allclose(next_p, basis @ (w + xi_p), atol=2e-14, rtol=0)
    assert (next_q - chart.reconstruct(s) - r_q).norm().item() > 0.1
    assert (next_p - basis @ w - r_p).norm().item() > 0.1


@pytest.mark.parametrize("correction", [[0, 0], [-0.17, 0.31]])
def test_zero_position_residual_and_both_zero_residuals_keep_position(correction):
    chart = mixed_chart()
    s, current_w = vector([0.23, -0.11]), vector([0.37, -0.42])
    corrected = current_w + vector(correction)
    result = exp_transport(chart, s, torch.zeros_like(s), corrected)
    assert torch.equal(result.coordinates, s)
    assert torch.equal(result.path_velocity, torch.zeros_like(s))
    assert torch.equal(result.transported, corrected)
    assert torch.equal(chart.reconstruct(result.coordinates), chart.reconstruct(s))
    assert torch.equal(chart.jacobian(result.coordinates) @ result.transported,
                       chart.jacobian(s) @ corrected)


def test_zero_independent_state_does_not_stop_position_residual_path():
    chart = paraboloid_chart()
    s, eta = vector([0.1, -0.2]), vector([0.35, 0.12])
    result = exp_transport(chart, s, eta, torch.zeros_like(s))
    assert (result.coordinates - s).norm().item() > 0.2
    assert torch.equal(result.transported, torch.zeros_like(s))


def test_both_residual_gradients_and_cross_path_gradient_match_finite_differences():
    chart = mixed_chart()
    s, current_w = vector([0.2, -0.1]), vector([0.3, 0.5])
    r_q = vector([0.22, -0.13, 0.08]).requires_grad_()
    r_p = vector([-0.06, 0.11, 0.07]).requires_grad_()
    target_p = vector([0.2, -0.4, 0.1])

    def predict(position_residual, state_residual):
        eta = chart.coordinate_velocity(s, position_residual)
        corrected = current_w + chart.coordinate_velocity(s, state_residual)
        result = exp_transport(chart, s, eta, corrected, diagnose=True)
        assert result.max_coordinate_radius_ratio is not None
        assert not result.max_coordinate_radius_ratio.requires_grad
        return (chart.reconstruct(result.coordinates),
                chart.jacobian(result.coordinates) @ result.transported)

    def loss(position_residual, state_residual):
        q, p = predict(position_residual, state_residual)
        return q.square().sum() + 0.7 * (p - target_p).square().sum()

    q, p = predict(r_q, r_p)
    # A nonzero target probes transported DIRECTION: ||p|| alone is preserved
    # along the path and therefore has zero exact cross-path gradient.
    cross, = torch.autograd.grad((p - target_p).square().sum(), r_q, retain_graph=True)
    assert torch.isfinite(cross).all() and cross.norm().item() > 1e-3
    no_path_from_p, = torch.autograd.grad(q.square().sum(), r_p,
                                         allow_unused=True, retain_graph=True)
    assert no_path_from_p is None or torch.equal(no_path_from_p, torch.zeros_like(r_p))
    gradients = torch.autograd.grad(loss(r_q, r_p), (r_q, r_p))
    for residual_index, gradient in enumerate(gradients):
        assert torch.isfinite(gradient).all() and gradient.norm().item() > 1e-3
        finite = []
        for index in range(3):
            direction = torch.zeros(3, dtype=DTYPE)
            direction[index] = 1e-6
            values = []
            for sign in (-1, 1):
                residuals = [r_q.detach(), r_p.detach()]
                residuals[residual_index] = residuals[residual_index] + sign * direction
                values.append(loss(*residuals))
            finite.append((values[1] - values[0]) / 2e-6)
        assert torch.allclose(gradient, torch.stack(finite), atol=1e-9, rtol=2e-6)


def test_initial_coordinates_and_both_states_pass_double_precision_gradcheck():
    chart = parabola_chart()
    inputs = tuple(vector([value]).requires_grad_() for value in (0.17, 0.32, -0.28))

    def endpoints(s, eta, w):
        result = exp_transport(chart, s, eta, w)
        return torch.cat((result.coordinates, result.path_velocity, result.transported))

    assert torch.autograd.gradcheck(endpoints, inputs, eps=1e-6, atol=1e-8, rtol=1e-6)


def test_support_uses_centered_training_coordinates_and_includes_initial_state():
    states = vector([[-1, 0], [0, 0], [1, 0]])
    geometry = TrainingLatentGeometry(states, split="train", neighbor_count=3, rank=1, ridge=0)
    chart = geometry.chart_at_point(vector([3.2, 2]))
    for eta, expected in ((0.3, 3.5), (-0.3, 3.2)):
        result = exp_transport(chart, vector([0]), vector([eta]), vector([-0.4]), diagnose=True)
        assert result.max_coordinate_radius_ratio.item() == pytest.approx(expected, abs=2e-14)
        assert torch.allclose(chart.reconstruct(result.coordinates), vector([3.2 + eta, 2]),
                              atol=2e-14, rtol=0)
        assert result.coordinates.item() == pytest.approx(eta, abs=2e-14)


def test_support_includes_curved_endpoint_beyond_every_stage_without_clipping():
    chart = parabola_chart(k=1)
    result = exp_transport(chart, vector([0]), vector([1]), vector([-0.3]),
                           substeps=1, diagnose=True)
    # Stages visit z=0,1/2,1/2,4/5; the weighted endpoint is 334/375.
    # This coarse case checks accounting, not continuous-trajectory accuracy.
    endpoint = 334 / 375
    assert result.coordinates.item() == pytest.approx(endpoint, abs=2e-14)
    assert result.max_coordinate_radius_ratio.item() == pytest.approx(endpoint, abs=2e-14)


def test_support_includes_stage_excursion_outside_endpoint():
    chart = parabola_chart(k=1)
    result = exp_transport(chart, vector([0.5]), vector([4]), vector([-0.3]),
                           substeps=1, diagnose=True)
    # Coarse RK4: z2=5/2, eta2=4/5, eta3=4-16/145. Stage four
    # z4=1/2+eta3=1273/290 exceeds both the initial and final coordinates.
    stage_radius = 1273 / 290
    assert abs(result.coordinates.item()) < stage_radius - 1
    assert result.max_coordinate_radius_ratio.item() == pytest.approx(stage_radius, abs=2e-14)
    assert result.max_coordinate_radius_ratio.item() > 1  # Flag, never clip.
    unmonitored = exp_transport(chart, vector([0.5]), vector([4]), vector([-0.3]), substeps=1)
    assert unmonitored.max_coordinate_radius_ratio is None
    assert torch.equal(unmonitored.coordinates, result.coordinates)
    assert torch.equal(unmonitored.path_velocity, result.path_velocity)
    assert torch.equal(unmonitored.transported, result.transported)


def test_frozen_training_chart_does_not_refit_or_read_mutated_source(monkeypatch):
    x = torch.linspace(-0.4, 0.4, 17, dtype=DTYPE)
    states = torch.stack((x, 0.7 * x.square()), dim=1)
    geometry = TrainingLatentGeometry(states, split="train", neighbor_count=17, rank=1, ridge=0)
    chart = geometry.chart_at_point(vector([0.1, 0.007]))
    inputs = vector([0]), vector([0.23]), vector([-0.31])
    expected = exp_transport(chart, *inputs, diagnose=True)

    def forbidden_fit(*args, **kwargs):
        pytest.fail("exp_transport must not fit or select a chart")

    monkeypatch.setattr(QuadraticChart, "fit", forbidden_fit)
    monkeypatch.setattr(QuadraticChart, "_fit_at_point", forbidden_fit)
    monkeypatch.setattr(TrainingLatentGeometry, "chart_at_point", forbidden_fit)
    # Reusing source storage for arbitrary future/other-split data cannot alter
    # the already frozen TRAIN geometry or this inference-only numerical map.
    states.fill_(float("nan"))
    actual = exp_transport(chart, *inputs, diagnose=True)
    for name in ("coordinates", "path_velocity", "transported", "max_coordinate_radius_ratio"):
        assert torch.equal(getattr(actual, name), getattr(expected, name))


def test_large_ambient_chart_has_no_ambient_square_and_batches_metric_rhs(monkeypatch):
    dimension, rank = 257, 2
    small = paraboloid_chart()
    quadratic = torch.zeros((dimension, rank, rank), dtype=DTYPE)
    quadratic[:3] = small.quadratic
    chart = graph_chart(quadratic)
    inputs = vector([0.2, -0.1]), vector([0.3, 0.15]), vector([-0.2, 0.4])
    expected = exp_transport(small, *inputs)
    solve = torch.linalg.solve
    shapes = set()

    def checked_solve(metric, rhs, *args, **kwargs):
        shapes.add((tuple(metric.shape), tuple(rhs.shape)))
        return solve(metric, rhs, *args, **kwargs)

    class NoAmbientSquare(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            for value in tree_leaves(result):
                if isinstance(value, Tensor):
                    assert tuple(value.shape) != (dimension, dimension)
            return result

    monkeypatch.setattr(torch.linalg, "solve", checked_solve)
    with NoAmbientSquare():
        actual = exp_transport(chart, *inputs)
    assert shapes == {((rank, rank), (rank, 2))}
    assert torch.allclose(actual.coordinates, expected.coordinates, atol=2e-15, rtol=0)
    assert torch.allclose(actual.path_velocity, expected.path_velocity, atol=2e-15, rtol=0)
    assert torch.allclose(actual.transported, expected.transported, atol=2e-15, rtol=0)


@pytest.mark.parametrize("index", [0, 1, 2])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_public_states_are_rejected(index, bad):
    inputs = [vector([0.1]), vector([0.2]), vector([-0.3])]
    inputs[index] = vector([bad])
    with pytest.raises(ValueError, match="finite"):
        exp_transport(parabola_chart(), *inputs)


@pytest.mark.parametrize("substeps", [0, -1, True, 1.5])
def test_invalid_substep_counts_are_rejected(substeps):
    with pytest.raises(ValueError, match="positive integer"):
        exp_transport(parabola_chart(), vector([0.1]), vector([0.2]), vector([-0.3]), substeps)


@pytest.mark.parametrize("index", [0, 1, 2])
def test_ambient_shaped_vectors_are_not_silently_projected(index):
    inputs = [vector([0.1]), vector([0.2]), vector([-0.3])]
    inputs[index] = vector([0.2, -0.3])
    with pytest.raises(ValueError, match="chart vector"):
        exp_transport(parabola_chart(), *inputs)


def test_nonfinite_stage_geometry_and_overflow_are_rejected_without_fallback():
    chart = parabola_chart()
    with pytest.raises(ValueError, match="finite"):
        exp_transport(chart, vector([0.1]), vector([1e200]), vector([-0.3]))
    invalid = replace(chart, linear=torch.full_like(chart.linear, float("nan")))
    with pytest.raises(ValueError, match="finite"):
        exp_transport(invalid, vector([0.1]), vector([0.2]), vector([-0.3]))
    flat = graph_chart(torch.zeros((2, 1, 1), dtype=DTYPE))
    with pytest.raises(ValueError, match="finite"):
        exp_transport(flat, vector([1e308]), vector([1e308]), vector([-0.3]))
    singular = replace(flat, linear=torch.zeros_like(flat.linear))
    with pytest.raises(torch.linalg.LinAlgError):
        exp_transport(singular, vector([0.1]), vector([0.2]), vector([-0.3]))


@pytest.mark.parametrize("radius", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_diagnostic_training_radius_is_rejected(radius):
    chart = parabola_chart()
    chart = replace(chart, fit_diagnostics=replace(chart.fit_diagnostics,
                                                  training_radius=vector(radius)))
    with pytest.raises(ValueError, match="radius"):
        exp_transport(chart, vector([0.1]), vector([0.2]), vector([-0.3]), diagnose=True)
