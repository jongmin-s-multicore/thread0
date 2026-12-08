"""Deterministic dimensionless geometry tests; no study data or future labels.

Circle q(t)=(cos(omega*t),sin(omega*t)) has A=0 and normal acceleration
-omega^2*q. Parabola g(s)=(s,k*s^2/2) has G=1+k^2*s^2 and
Gamma(w,w)=k^2*s*w^2/G. Its force-free exact solution is uniform arc length:
F(s(t))=F(s0)+c*t, F(s)=(s*sqrt(1+k^2*s^2)+asinh(k*s)/k)/2.
All calculations use float64 except the explicit float32 robustness case.
"""
import math
from dataclasses import replace

import pytest
import torch

from scene_physics.research.covariant_geometry import QuadraticChart, TrainingLatentGeometry


DTYPE = torch.float64


def vector(values):
    return torch.tensor(values, dtype=DTYPE)


def parabola_chart(k=1.4, radius=0.45, count=31, ridge=0.0):
    x = torch.linspace(-radius, radius, count, dtype=DTYPE)
    neighbors = torch.stack((x, 0.5 * k * x.square()), dim=1)
    return QuadraticChart.fit(vector([0, 0]), neighbors, rank=1, ridge=ridge)


def circle_chart(radius=0.03, count=41):
    angles = torch.linspace(-radius, radius, count, dtype=DTYPE)
    neighbors = torch.stack((angles.cos(), angles.sin()), dim=1)
    return QuadraticChart.fit(vector([1, 0]), neighbors, rank=1, ridge=0.0)


def arc(s, k):
    return 0.5 * (s * math.sqrt(1 + k * k * s * s) + math.asinh(k * s) / k)


def exact_parabola(s0, w0, k, dt):
    speed = math.sqrt(1 + k * k * s0 * s0) * w0
    target = arc(s0, k) + speed * dt
    s = s0 + w0 * dt
    for _ in range(20):
        s -= (arc(s, k) - target) / math.sqrt(1 + k * k * s * s)
    w = speed / math.sqrt(1 + k * k * s * s)
    return vector([s, 0.5 * k * s * s]), vector([w, k * s * w])


def test_parabola_exact_fit_projection_and_christoffel():
    k, s, w = 1.4, 0.27, 0.6
    chart = parabola_chart(k)
    point = vector([s, 0.5 * k * s * s])
    jacobian = vector([1, k * s])
    velocity = jacobian * w
    ambient = vector([0.3, -0.8])
    metric = jacobian.square().sum()
    expected_tangent = jacobian * (jacobian @ ambient) / metric
    expected_christoffel = k * k * s * w * w / metric
    bending = vector([0, k * w * w])
    expected_normal = bending - jacobian * (jacobian @ bending) / metric
    coordinates = chart.coordinates(point)
    assert torch.allclose(chart.reconstruct(coordinates), point, atol=2e-14, rtol=0)
    assert torch.allclose(chart.retract(coordinates), point, atol=2e-14, rtol=0)
    assert torch.allclose(chart.project(point, ambient), expected_tangent, atol=2e-13, rtol=0)
    assert torch.allclose(chart.project_coordinates(coordinates, ambient), expected_tangent,
                          atol=2e-13, rtol=0)
    components = chart.acceleration_components(point, velocity, ambient)
    assert torch.allclose(components.tangent_acceleration, expected_tangent, atol=2e-13, rtol=0)
    assert torch.allclose(components.normal_acceleration, expected_normal, atol=2e-13, rtol=0)
    assert components.christoffel.item() == pytest.approx(expected_christoffel.item(), abs=2e-13)
    coordinate_force = (jacobian @ ambient) / metric
    assert components.coordinate_acceleration.item() == pytest.approx(
        (coordinate_force - expected_christoffel).item(), abs=2e-13)
    assert abs(float(components.tangent_acceleration @ components.normal_acceleration)) < 2e-14
    # Gauss decomposition reconstructs g'' = J*s'' + B[w,w].
    graph_acceleration = chart.jacobian(coordinates) @ components.coordinate_acceleration + bending
    assert torch.allclose(graph_acceleration, expected_tangent + expected_normal, atol=2e-13, rtol=0)
    assert chart.fit_diagnostics.reconstruction_rms.item() < 2e-14


def test_parabola_rk4_convergence_and_speed_balance():
    k, s0, w0, dt = 1.4, 0.1, 0.65, 0.7
    chart = parabola_chart(k)
    point = vector([s0, 0.5 * k * s0 * s0])
    velocity = vector([w0, k * s0 * w0])
    exact_point, exact_velocity = exact_parabola(s0, w0, k, dt)
    errors, speed_errors = [], []
    for substeps in (4, 8, 16):
        result = chart.integrate(point, velocity, torch.zeros(2, dtype=DTYPE), dt, substeps)
        errors.append(float((result.position - exact_point).norm() +
                            (result.velocity - exact_velocity).norm()))
        speed_errors.append(float(abs(result.velocity.square().sum() - velocity.square().sum())))
    # Fixed-interval global RK4 error is O(h^4); factor 16 under halving.
    assert 10 < errors[0] / errors[1] < 22
    assert 10 < errors[1] / errors[2] < 22
    assert errors[2] < 2e-7
    # Geodesic speed is conserved analytically, not exactly by explicit RK4.
    assert speed_errors[2] < 2e-8
    print(f"parabola exact-solution RK4 errors (4,8,16 substeps): {errors}; "
          f"squared-speed balance errors: {speed_errors}")


def test_circle_tangent_normal_acceleration_and_evolution():
    chart = circle_chart()
    omega, dt = 0.7, 0.08
    point, velocity = vector([1, 0]), vector([0, omega])
    exact_ambient = vector([-omega * omega, 0])
    components = chart.acceleration_components(point, velocity, exact_ambient)
    assert components.tangent_acceleration.norm().item() < 2e-13
    # Quadratic circle approximation has curvature bias O(training_radius^2).
    assert (components.normal_acceleration - exact_ambient).norm().item() < 1e-4
    result = chart.integrate(point, velocity, torch.zeros(2, dtype=DTYPE), dt, substeps=4)
    exact_point = vector([math.cos(omega * dt), math.sin(omega * dt)])
    exact_velocity = vector([-omega * math.sin(omega * dt), omega * math.cos(omega * dt)])
    position_error = float((result.position - exact_point).norm())
    velocity_error = float((result.velocity - exact_velocity).norm())
    # These include the O(s^4) quadratic-graph truncation, not just RK4 error.
    assert position_error < 2e-6
    assert velocity_error < 6e-5
    assert abs(float(result.velocity.square().sum() - velocity.square().sum())) < 1e-10
    print(f"circle vs exact rotation: position={position_error}, velocity={velocity_error}")


def test_circle_curvature_fit_converges_quadratically():
    errors = []
    for radius in (0.2, 0.1, 0.05):
        chart = circle_chart(radius)
        components = chart.acceleration_components(vector([1, 0]), vector([0, 1]), vector([0, 0]))
        errors.append(float((components.normal_acceleration - vector([-1, 0])).norm()))
    assert 3.8 < errors[0] / errors[1] < 4.2
    assert 3.8 < errors[1] / errors[2] < 4.2
    assert errors[2] < 5e-4
    print(f"circle curvature errors for radius (0.2,0.1,0.05): {errors}")


def test_moving_circle_chart_evolves_without_sample_snapping():
    angles = torch.arange(256, dtype=DTYPE) * (2 * math.pi / 256)
    states = torch.stack((angles.cos(), angles.sin()), dim=1)
    geometry = TrainingLatentGeometry(states, split="train", neighbor_count=7, rank=1, ridge=0)
    point, velocity = vector([1, 0]), vector([0, 0.55])
    dt, steps = 0.04, 12
    anchors = []
    for _ in range(steps):
        anchors.append(geometry.chart(point).anchor)
        result = geometry.integrate(point, velocity, torch.zeros(2, dtype=DTYPE), dt, substeps=2)
        point, velocity = result.position, result.velocity
    angle = 0.55 * dt * steps
    error = float((point - vector([math.cos(angle), math.sin(angle)])).norm())
    assert error < 2e-4
    assert not torch.equal(anchors[0], anchors[-1])
    assert float(torch.cdist(point[None], states).min()) > 1e-4
    print(f"moving-circle 12-step error vs exact rotation: {error}")


def test_flat_constant_acceleration_and_no_snap_across_anchor_changes():
    states = torch.stack((torch.arange(-2, 3, dtype=DTYPE), torch.zeros(5, dtype=DTYPE)), dim=1)
    geometry = TrainingLatentGeometry(states, split="train", neighbor_count=3, rank=1, ridge=0)
    point, velocity, acceleration = vector([0.49, 0]), vector([0.02, 0]), vector([0, 0])
    first = geometry.integrate(point, velocity, acceleration)
    second = geometry.integrate(first.position, first.velocity, acceleration)
    assert geometry.chart(point).anchor[0].item() == 0
    assert geometry.chart(first.position).anchor[0].item() == 1
    assert torch.allclose(first.position, vector([0.51, 0]), atol=2e-14, rtol=0)
    assert torch.allclose(second.position, vector([0.53, 0]), atol=2e-14, rtol=0)
    assert float(torch.cdist(first.position[None], states).min()) > 0.4
    result = geometry.integrate(vector([0.37, 0.03]), vector([0.22, 0.2]), vector([0.08, 0.7]))
    assert torch.allclose(result.position, vector([0.63, 0]), atol=2e-14, rtol=0)
    assert torch.allclose(result.velocity, vector([0.30, 0]), atol=2e-14, rtol=0)
    assert result.diagnostics.reconstruction_error.item() == pytest.approx(0.03, abs=1e-14)
    assert result.diagnostics.removed_velocity_norm.item() == pytest.approx(0.2, abs=1e-14)
    assert result.diagnostics.removed_acceleration_norm.item() == pytest.approx(0.7, abs=1e-14)
    assert result.normal_acceleration.norm().item() < 1e-14


def test_rank_two_coupled_chart_matches_analytic_surface():
    # g(x,y)=(x,y,(x^2+2xy+3y^2)/2): mixed Hessian is essential.
    x, y = torch.meshgrid(torch.linspace(-0.15, 0.15, 7, dtype=DTYPE),
                          torch.linspace(-0.15, 0.15, 7, dtype=DTYPE), indexing="ij")
    states = torch.stack((x.flatten(), y.flatten(),
                          (0.5 * x.square() + x * y + 1.5 * y.square()).flatten()), dim=1)
    chart = QuadraticChart.fit(vector([0, 0, 0]), states, rank=2, ridge=0)
    point = vector([0.08, -0.03, 0.5 * 0.08**2 - 0.08 * 0.03 + 1.5 * 0.03**2])
    j = torch.tensor([[1, 0], [0, 1], [0.05, -0.01]], dtype=DTYPE)
    w = vector([0.4, -0.2])
    velocity = j @ w
    ambient = vector([0.2, -0.1, 0.7])
    projection = j @ torch.linalg.solve(j.T @ j, j.T @ ambient)
    bending = vector([0, 0, w[0]**2 + 2 * w[0] * w[1] + 3 * w[1]**2])
    normal = bending - j @ torch.linalg.solve(j.T @ j, j.T @ bending)
    assert torch.allclose(chart.reconstruct(chart.coordinates(point)), point, atol=1e-13, rtol=0)
    components = chart.acceleration_components(point, velocity, ambient)
    assert torch.allclose(components.tangent_acceleration, projection, atol=2e-12, rtol=0)
    assert torch.allclose(components.normal_acceleration, normal, atol=2e-12, rtol=0)


def test_rotation_translation_equivariance_and_repeated_fit_determinism():
    original = parabola_chart()
    rotation = torch.tensor([[0.6, -0.8], [0.8, 0.6]], dtype=DTYPE)
    translation = vector([5.2, -7.3])
    x = torch.linspace(-0.45, 0.45, 31, dtype=DTYPE)
    states = torch.stack((x, 0.7 * x.square()), dim=1) @ rotation.T + translation
    transformed = QuadraticChart.fit(translation, states, rank=1, ridge=0)
    repeated = QuadraticChart.fit(translation, states, rank=1, ridge=0)
    assert torch.equal(transformed.basis, repeated.basis)
    assert torch.equal(transformed.quadratic, repeated.quadratic)
    q, p, a = vector([0.18, 0.7 * 0.18**2]), vector([0.3, 1.4 * 0.18 * 0.3]), vector([0.1, -0.2])
    result = original.integrate(q, p, a, dt=0.2, substeps=2)
    moved = transformed.integrate(rotation @ q + translation, rotation @ p, rotation @ a,
                                  dt=0.2, substeps=2)
    assert torch.allclose(moved.position, rotation @ result.position + translation, atol=2e-12, rtol=0)
    assert torch.allclose(moved.velocity, rotation @ result.velocity, atol=2e-12, rtol=0)


def test_fitting_is_detached_but_prediction_and_evolution_are_differentiable():
    x = torch.linspace(-0.4, 0.4, 17, dtype=DTYPE)
    neighbors = torch.stack((x, 0.7 * x.square()), dim=1).requires_grad_()
    chart = QuadraticChart.fit(vector([0, 0]).requires_grad_(), neighbors, rank=1, ridge=0)
    assert not chart.anchor.requires_grad and not chart.quadratic.requires_grad
    q, p = vector([0.1, 0.007]), vector([0.2, 0.028])
    acceleration = vector([0.3, -0.2]).requires_grad_()
    result = chart.integrate(q, p, acceleration, dt=0.1, substeps=2)
    loss = result.position.square().sum() + result.velocity.square().sum()
    gradient, = torch.autograd.grad(loss, acceleration)
    assert torch.isfinite(gradient).all() and gradient.norm().item() > 1e-4
    # Compare the consumer-visible predictor gradient with central differences.
    finite = []
    for index in range(2):
        direction = torch.zeros(2, dtype=DTYPE)
        direction[index] = 1e-6
        values = []
        for sign in (-1, 1):
            value = chart.integrate(q, p, acceleration.detach() + sign * direction, dt=0.1, substeps=2)
            values.append(value.position.square().sum() + value.velocity.square().sum())
        finite.append((values[1] - values[0]) / 2e-6)
    assert torch.allclose(gradient, torch.stack(finite), atol=1e-9, rtol=1e-7)
    assert neighbors.grad is None


def test_stage_dependent_acceleration_matches_exact_flat_oscillator():
    x = torch.linspace(-1, 1, 9, dtype=DTYPE)
    chart = QuadraticChart.fit(vector([0, 0]), torch.stack((x, x * 0), dim=1), 1, 0)
    dt = 0.6
    result = chart.integrate(vector([0.3, 0]), vector([0.2, 0]),
                             lambda q, p: -q, dt, substeps=16)
    exact_q = 0.3 * math.cos(dt) + 0.2 * math.sin(dt)
    exact_p = -0.3 * math.sin(dt) + 0.2 * math.cos(dt)
    assert result.position[0].item() == pytest.approx(exact_q, abs=5e-8)
    assert result.velocity[0].item() == pytest.approx(exact_p, abs=5e-8)


@pytest.mark.parametrize("split", ["validation", "test", "ood", "Train", ""])
def test_nontraining_bank_is_rejected(split):
    with pytest.raises(ValueError, match="train split only"):
        TrainingLatentGeometry(torch.ones((5, 2), dtype=DTYPE), split=split,
                               neighbor_count=3, rank=1, ridge=0.01)


def test_private_train_snapshot_prevents_external_future_or_bank_mutations():
    states = torch.stack((torch.arange(-2, 3, dtype=DTYPE), torch.zeros(5, dtype=DTYPE)), dim=1)
    geometry = TrainingLatentGeometry(states, split="train", neighbor_count=3, rank=1, ridge=0)
    # A caller may reuse its source storage for other split/future data later.
    states.fill_(float("nan"))
    result = geometry.integrate(vector([0.1, 0]), vector([0.2, 0]), vector([0, 0]))
    assert torch.allclose(result.position, vector([0.3, 0]), atol=1e-14, rtol=0)
    with pytest.raises(ValueError, match="complete frames"):
        TrainingLatentGeometry(torch.ones((3, 4, 2), dtype=DTYPE), split="train",
                               neighbor_count=3, rank=1, ridge=0.01)


def test_high_dimensional_complete_frame_geometry_uses_low_rank_operations(monkeypatch):
    dimension, count = 2048, 17
    first = torch.ones(dimension, dtype=DTYPE) / math.sqrt(dimension)
    second = torch.arange(dimension, dtype=DTYPE)
    second -= second.mean()
    second /= second.norm()
    x = torch.linspace(-0.4, 0.4, count, dtype=DTYPE)
    states = x[:, None] * first + 0.5 * x[:, None].square() * second
    eigh = torch.linalg.eigh

    def neighborhood_eigh(matrix, *args, **kwargs):
        # This guards an actual allocation regression, not source spelling.
        assert matrix.shape == (count, count)
        return eigh(matrix, *args, **kwargs)

    monkeypatch.setattr(torch.linalg, "eigh", neighborhood_eigh)
    chart = QuadraticChart.fit(torch.zeros(dimension, dtype=DTYPE), states, rank=1, ridge=0)
    q, p = 0.1 * first + 0.005 * second, 0.2 * first + 0.02 * second
    result = chart.integrate(q, p, torch.zeros(dimension, dtype=DTYPE), dt=0.2, substeps=4)
    exact_q, exact_p = exact_parabola(0.1, 0.2, 1, 0.2)
    assert torch.allclose(result.position, exact_q[0] * first + exact_q[1] * second,
                          atol=2e-12, rtol=0)
    assert torch.allclose(result.velocity, exact_p[0] * first + exact_p[1] * second,
                          atol=2e-12, rtol=0)
    assert chart.quadratic.numel() == dimension


def test_sparse_neighborhood_positive_ridge_and_float32_remain_finite():
    neighbors = torch.tensor([[-1, 0, 0], [1, 0, 0]], dtype=torch.float32)
    chart = QuadraticChart.fit(torch.zeros(3), neighbors, rank=1, ridge=1e-4)
    result = chart.integrate(torch.tensor([0.13, 0, 0]), torch.tensor([0.07, 0, 0]), torch.zeros(3))
    assert torch.allclose(result.position, torch.tensor([0.2, 0, 0]), atol=2e-7, rtol=0)
    assert torch.isfinite(result.diagnostics.metric_condition)


@pytest.mark.parametrize("rank,ridge", [(0, 0), (3, 0), (True, 0), (1, -1), (1, float("nan"))])
def test_invalid_fit_hyperparameters_are_rejected(rank, ridge):
    with pytest.raises(ValueError):
        QuadraticChart.fit(vector([0, 0]), vector([[-1, 0], [0, 0], [1, 0]]), rank, ridge)


def test_degenerate_or_nonfinite_neighborhood_is_rejected():
    with pytest.raises(ValueError, match="tangent rank"):
        QuadraticChart.fit(vector([0, 0]), torch.zeros((5, 2), dtype=DTYPE), 1, 0)
    with pytest.raises(ValueError, match="rank deficient"):
        QuadraticChart.fit(vector([0, 0]), vector([[1, 0], [1, 0], [1, 0]]), 1, 0)
    with pytest.raises(ValueError, match="finite"):
        QuadraticChart.fit(vector([0, 0]), vector([[float("nan"), 0], [1, 0]]), 1, 0.01)


def test_projection_and_integrator_reject_ambiguous_shapes_and_intervals():
    chart = parabola_chart()
    with pytest.raises(ValueError, match="flattened frame"):
        chart.project(vector([[0, 0]]), vector([1, 0]))
    with pytest.raises(ValueError, match="chart vector"):
        chart.retract(vector([0, 0]))
    with pytest.raises(ValueError, match="dt"):
        chart.integrate(vector([0, 0]), vector([1, 0]), vector([0, 0]), dt=0)
    with pytest.raises(ValueError, match="substeps"):
        chart.integrate(vector([0, 0]), vector([1, 0]), vector([0, 0]), substeps=0)
    with pytest.raises(ValueError, match="finite"):
        chart.integrate(vector([0, 0]), vector([1, 0]), lambda q, p: vector([float("nan"), 0]))


def test_nearest_anchor_is_stable_under_large_translation_and_distance_ties():
    # Squared-norm subtraction loses these distances at this translation.
    states = vector([[1e8 - 2, -1e8], [1e8 - 1, -1e8], [1e8, -1e8],
                     [1e8 + 1, -1e8], [1e8 + 2, -1e8]])
    geometry = TrainingLatentGeometry(states, split="train", neighbor_count=3, rank=1, ridge=0)
    assert torch.equal(geometry.chart(vector([1e8 + 0.6, -1e8])).anchor, states[3])
    assert torch.equal(geometry.chart(vector([1e8 + 0.5, -1e8])).anchor, states[2])
    result = geometry.integrate(vector([1e8 + 0.6, -1e8]), vector([0.2, 0]), vector([0, 0]))
    assert torch.allclose(result.position, vector([1e8 + 0.8, -1e8]), atol=2e-8, rtol=0)


def test_extrapolation_is_reported_without_clipping_or_snapping():
    states = vector([[-1, 0], [0, 0], [1, 0]])
    geometry = TrainingLatentGeometry(states, split="train", neighbor_count=3, rank=1, ridge=0)
    result = geometry.integrate(vector([3.2, 0]), vector([0.3, 0]), vector([0, 0]))
    assert result.diagnostics.coordinate_radius_ratio.item() > 1
    assert torch.allclose(result.position, vector([3.5, 0]), atol=2e-14, rtol=0)
    assert result.diagnostics.max_coordinate_radius_ratio is None


def test_intrinsic_christoffel_cancels_analytic_coordinate_target():
    # For s(t)=s0+v*t+a*t^2/2 on g(s)=(s,k*s^2/2),
    # q''=J*a+B[v,v] and its covariant coordinate target is a+Gamma(v,v).
    k, s0, v0, a0 = 1.4, 0.27, 0.6, -0.13
    chart = parabola_chart(k)
    s, v = vector([s0]), vector([v0])
    j = vector([1, k * s0])
    metric = 1 + k * k * s0 * s0
    gamma = k * k * s0 * v0 * v0 / metric
    bending = vector([0, k * v0 * v0])
    ambient_target = j * a0 + bending
    target = vector([a0 + gamma])
    assert chart.christoffel(s, v).item() == pytest.approx(gamma, abs=2e-13)
    assert torch.allclose(chart.coordinate_velocity(s, ambient_target), target, atol=2e-13, rtol=0)
    assert torch.allclose(target - chart.christoffel(s, v), vector([a0]), atol=2e-13, rtol=0)
    result = chart.integrate_intrinsic(s, v, target, dt=0.01)
    assert torch.allclose(result.tangent_acceleration, j * target[0], atol=2e-13, rtol=0)
    assert torch.allclose(result.tangent_acceleration + result.normal_acceleration,
                          ambient_target, atol=2e-13, rtol=0)
    assert abs(float(result.tangent_acceleration @ result.normal_acceleration)) < 2e-14


def test_intrinsic_curved_geodesic_uses_exact_velocity_and_rk4_timestep_bounds():
    k, s0, v0, dt = 1.4, 0.1, 0.65, 0.7
    chart = parabola_chart(k)
    exact_q, exact_p = exact_parabola(s0, v0, k, dt)
    initial_speed_squared = (1 + k * k * s0 * s0) * v0 * v0
    errors, balance_errors = [], []
    for substeps in (4, 8, 16):
        result = chart.integrate_intrinsic(vector([s0]), vector([v0]), vector([0]),
                                           dt, substeps)
        errors.append(float((result.position - exact_q).norm() +
                            (result.velocity - exact_p).norm()))
        balance_errors.append(abs(float(result.velocity.square().sum()) - initial_speed_squared))
        assert result.diagnostics.reconstruction_error.item() == 0
        assert result.diagnostics.removed_velocity_norm.item() == 0
        assert result.diagnostics.removed_acceleration_norm.item() == 0
        expected_gamma = k * k * s0 * v0 * v0 / (1 + k * k * s0 * s0)
        expected_normal = vector([0, k * v0 * v0]) - vector([1, k * s0]) * expected_gamma
        assert torch.allclose(result.normal_acceleration, expected_normal, atol=2e-13, rtol=0)
    # Same fixed-interval O(h^4) bounds as the archived analytic parabola test.
    assert 10 < errors[0] / errors[1] < 22
    assert 10 < errors[1] / errors[2] < 22
    assert errors[2] < 2e-7
    assert balance_errors[2] < 2e-8


def test_intrinsic_constant_coordinate_acceleration_obeys_work_balance():
    # For constant A_local=a on the parabola, E=G*v^2/2-a*(s+k^2*s^3/3)
    # is invariant: E'=v*G*(v'+Gamma(v,v)-a)=0. Holding J(s0)*a ambient-
    # constant instead violates this balance as J(s) changes during the step.
    k, s0, v0, a = 1.4, 0.1, 0.65, 0.3
    chart = parabola_chart(k)
    result = chart.integrate_intrinsic(vector([s0]), vector([v0]), vector([a]),
                                       dt=0.7, substeps=16)
    initial = 0.5 * (1 + k * k * s0 * s0) * v0 * v0 - a * (s0 + k * k * s0**3 / 3)
    s1 = result.position[0].item()
    final = 0.5 * result.velocity.square().sum().item() - a * (s1 + k * k * s1**3 / 3)
    # Explicit RK4 conserves this only to integration error, not identically.
    assert abs(final - initial) < 2e-8


def test_intrinsic_flat_default_step_matches_constant_acceleration():
    x = torch.linspace(-1, 1, 9, dtype=DTYPE)
    chart = QuadraticChart.fit(vector([0, 0]), torch.stack((x, x * 0), dim=1), 1, 0)
    result = chart.integrate_intrinsic(vector([0.37]), vector([0.22]), vector([0.08]))
    assert torch.allclose(result.position, vector([0.63, 0]), atol=2e-14, rtol=0)
    assert torch.allclose(result.velocity, vector([0.30, 0]), atol=2e-14, rtol=0)
    assert torch.allclose(result.tangent_acceleration, vector([0.08, 0]), atol=2e-14, rtol=0)
    assert result.normal_acceleration.norm().item() < 1e-14


def test_query_anchored_chart_never_snaps_and_uses_only_nearest_training_samples():
    # The nearest-row chart would use rows 1,2, whereas the query's KNN are 1,0.
    states = vector([[0, 0], [0.4, 0.08], [0.75, 0.25], [3, 8]])
    q = vector([0.35, 0.07])
    geometry = TrainingLatentGeometry(states, split="train", neighbor_count=2, rank=1, ridge=0.01)
    chart = geometry.chart_at_point(q)
    direction = states[1] - states[0]
    direction /= direction.norm()
    assert torch.equal(chart.anchor, q)
    assert torch.equal(chart.reconstruct(vector([0])), q)
    assert torch.equal(chart.coordinates(q), vector([0]))
    assert chart.fit_diagnostics.sample_count == 2
    assert torch.allclose(chart.basis[:, 0], direction, atol=2e-14, rtol=0)
    assert torch.allclose(chart.linear[:, 0], direction, atol=2e-14, rtol=0)
    assert chart.quadratic.norm().item() < 2e-14
    assert float(torch.cdist(chart.anchor[None], states).min()) > 0.05
    # Arbitrarily changing unselected samples cannot alter the fitted trajectory.
    changed = states.clone()
    changed[2:] = vector([[40, -80], [-90, 70]])
    other = TrainingLatentGeometry(changed, split="train", neighbor_count=2, rank=1, ridge=0.01)
    first = chart.integrate_intrinsic(vector([0]), vector([0.02]), vector([0]), dt=0.1)
    second = other.chart_at_point(q).integrate_intrinsic(
        vector([0]), vector([0.02]), vector([0]), dt=0.1)
    assert torch.equal(first.position, second.position)
    assert torch.equal(first.velocity, second.velocity)
    # The geometry owns a detached snapshot, not mutable future/source storage.
    states.fill_(float("nan"))
    assert torch.equal(geometry.chart_at_point(q).quadratic, chart.quadratic)
    q.add_(1)
    assert not torch.equal(chart.anchor, q)


def test_query_anchored_chart_preserves_off_manifold_input_exactly():
    states = vector([[-1, 0], [0, 0], [1, 0]])
    q = vector([0.23, 0.17])
    geometry = TrainingLatentGeometry(states, split="train", neighbor_count=3, rank=1, ridge=0.01)
    chart = geometry.chart_at_point(q)
    result = chart.integrate_intrinsic(vector([0]), vector([0]), vector([0]))
    assert torch.equal(chart.anchor, q)
    assert torch.equal(result.position, q)
    assert torch.equal(result.velocity, torch.zeros_like(q))
    assert result.diagnostics.reconstruction_error.item() == 0


def test_normal_offset_query_preserves_horizontal_tangent_and_accelerated_motion():
    # Reviewer counterexample: query-normal offset must not replace TRAIN PCA.
    states = vector([[-1, 0], [0, 0], [1, 0]])
    q = vector([0, 2])
    geometry = TrainingLatentGeometry(states, split="train", neighbor_count=3, rank=1, ridge=0)
    chart = geometry.chart_at_point(q)
    assert torch.equal(chart.reconstruct(vector([0])), q)
    assert torch.allclose(chart.jacobian(vector([0])), vector([[1], [0]]), atol=2e-14, rtol=0)
    assert chart.quadratic.norm().item() < 2e-14
    v = chart.coordinate_velocity(vector([0]), vector([0.3, 0]))
    assert v.item() == pytest.approx(0.3, abs=2e-14)
    result = chart.integrate_intrinsic(vector([0]), v, vector([0.08]))
    assert torch.allclose(result.position, vector([0.34, 2]), atol=2e-14, rtol=0)
    assert torch.allclose(result.velocity, vector([0.38, 0]), atol=2e-14, rtol=0)
    # Flat constant-force work balance is exact up to float64 roundoff in RK4.
    work = 0.08 * (result.position[0] - q[0])
    assert abs(float(0.5 * (result.velocity.square().sum() - 0.3**2) - work)) < 2e-14


def test_query_normal_offset_does_not_bias_curved_tangent_or_hessian():
    k, xq = 1.4, 0.2
    x = torch.linspace(-0.45, 0.45, 31, dtype=DTYPE)
    states = torch.stack((x, 0.5 * k * x.square()), dim=1)
    geometry = TrainingLatentGeometry(states, split="train", neighbor_count=31, rank=1, ridge=0)
    q = vector([xq, 0.5 * k * xq**2])
    chart = geometry.chart_at_point(q)
    shifted = geometry.chart_at_point(q + vector([0, 2]))
    assert torch.allclose(chart.linear[:, 0], vector([1, k * xq]), atol=2e-13, rtol=0)
    assert torch.allclose(chart.quadratic[:, 0, 0], vector([0, k]), atol=2e-13, rtol=0)
    assert torch.allclose(shifted.basis, chart.basis, atol=2e-14, rtol=0)
    assert torch.allclose(shifted.linear, chart.linear, atol=2e-13, rtol=0)
    assert torch.allclose(shifted.quadratic, chart.quadratic, atol=2e-13, rtol=0)
    assert chart.fit_diagnostics.reconstruction_rms.item() < 2e-14
    first = chart.integrate_intrinsic(vector([0]), vector([0.3]), vector([0]), dt=0.1, substeps=4)
    second = shifted.integrate_intrinsic(vector([0]), vector([0.3]), vector([0]), dt=0.1, substeps=4)
    exact_q, exact_p = exact_parabola(xq, 0.3, k, 0.1)
    # Analytic geodesic comparison includes RK4 truncation at h=0.025.
    assert torch.allclose(first.position, exact_q, atol=2e-10, rtol=0)
    assert torch.allclose(first.velocity, exact_p, atol=2e-10, rtol=0)
    assert torch.allclose(second.position, first.position + vector([0, 2]), atol=2e-13, rtol=0)
    assert torch.allclose(second.velocity, first.velocity, atol=2e-13, rtol=0)
    assert abs(float(second.velocity.square().sum() - (1 + k * k * xq**2) * 0.3**2)) < 2e-10


def test_query_rank_two_free_intercept_recovers_mixed_curvature():
    x, y = torch.meshgrid(torch.linspace(-0.15, 0.15, 7, dtype=DTYPE),
                          torch.linspace(-0.15, 0.15, 7, dtype=DTYPE), indexing="ij")
    states = torch.stack((x.flatten(), y.flatten(),
                          (0.5 * x.square() + x * y + 1.5 * y.square()).flatten()), dim=1)
    geometry = TrainingLatentGeometry(states, split="train", neighbor_count=49, rank=2, ridge=0)
    q = vector([0.08, -0.03, 2 + 0.5 * 0.08**2 - 0.08 * 0.03 + 1.5 * 0.03**2])
    chart = geometry.chart_at_point(q)
    j = vector([[1, 0], [0, 1], [0.05, -0.01]])
    w = vector([0.4, -0.2])
    ambient = vector([0.2, -0.1, 0.7])
    projection = j @ torch.linalg.solve(j.T @ j, j.T @ ambient)
    bending = vector([0, 0, w[0]**2 + 2 * w[0] * w[1] + 3 * w[1]**2])
    normal = bending - j @ torch.linalg.solve(j.T @ j, j.T @ bending)
    components = chart.acceleration_components(q, j @ w, ambient)
    assert torch.equal(chart.reconstruct(vector([0, 0])), q)
    assert torch.allclose(components.tangent_acceleration, projection, atol=2e-12, rtol=0)
    assert torch.allclose(components.normal_acceleration, normal, atol=2e-12, rtol=0)


def test_query_offset_cannot_supply_missing_training_tangent_rank():
    geometry = TrainingLatentGeometry(torch.zeros((3, 2), dtype=DTYPE), split="train",
                                      neighbor_count=3, rank=1, ridge=0.01)
    with pytest.raises(ValueError, match="tangent rank"):
        geometry.chart_at_point(vector([0, 2]))


def test_intrinsic_support_reports_endpoint_extrapolation_without_clipping():
    states = vector([[-1, 0], [0, 0], [1, 0]])
    geometry = TrainingLatentGeometry(states, split="train", neighbor_count=3, rank=1, ridge=0)
    chart = geometry.chart_at_point(vector([0, 0]))
    result = chart.integrate_intrinsic(vector([0]), vector([100]), vector([0]))
    assert result.diagnostics.coordinate_radius_ratio.item() == 0
    assert result.diagnostics.max_coordinate_radius_ratio.item() == pytest.approx(100, abs=2e-12)
    assert torch.allclose(result.position, vector([100, 0]), atol=2e-12, rtol=0)
    assert torch.allclose(result.velocity, vector([100, 0]), atol=2e-12, rtol=0)


def test_intrinsic_support_includes_rk_stages_even_when_endpoint_returns_inside():
    states = vector([[-1, 0], [0, 0], [1, 0]])
    geometry = TrainingLatentGeometry(states, split="train", neighbor_count=3, rank=1, ridge=0)
    chart = geometry.chart_at_point(vector([0, 0]))
    result = chart.integrate_intrinsic(vector([0]), vector([4]), vector([-8]), substeps=1)
    # Constant acceleration returns s(1)=0; RK stage 2 evaluates at s=2.
    assert torch.allclose(result.position, vector([0, 0]), atol=2e-14, rtol=0)
    assert torch.allclose(result.velocity, vector([-4, 0]), atol=2e-14, rtol=0)
    assert result.diagnostics.coordinate_radius_ratio.item() == 0
    assert result.diagnostics.max_coordinate_radius_ratio.item() == pytest.approx(2, abs=2e-14)


def test_intrinsic_support_tracks_all_substep_endpoints():
    states = vector([[-1, 0], [0, 0], [1, 0]])
    geometry = TrainingLatentGeometry(states, split="train", neighbor_count=3, rank=1, ridge=0)
    chart = geometry.chart_at_point(vector([0, 0]))
    result = chart.integrate_intrinsic(vector([0]), vector([8]), vector([-16]), substeps=2)
    # The first endpoint s(0.5)=2 exceeds the final endpoint s(1)=0.
    assert torch.allclose(result.position, vector([0, 0]), atol=2e-14, rtol=0)
    assert result.diagnostics.max_coordinate_radius_ratio.item() == pytest.approx(2, abs=2e-14)


def test_intrinsic_support_uses_training_center_for_far_query():
    states = vector([[-1, 0], [0, 0], [1, 0]])
    geometry = TrainingLatentGeometry(states, split="train", neighbor_count=3, rank=1, ridge=0)
    chart = geometry.chart_at_point(vector([3.2, 2]))
    result = chart.integrate_intrinsic(vector([0]), vector([0.3]), vector([0]))
    assert result.diagnostics.coordinate_radius_ratio.item() == 0
    assert result.diagnostics.max_coordinate_radius_ratio.item() == pytest.approx(3.5, abs=2e-14)
    assert torch.allclose(result.position, vector([3.5, 2]), atol=2e-14, rtol=0)


def test_intrinsic_support_includes_initial_state_for_archived_origin():
    chart = QuadraticChart.fit(vector([0, 0]), vector([[-1, 0], [0, 0], [1, 0]]), 1, 0)
    result = chart.integrate_intrinsic(vector([3]), vector([-3]), vector([0]))
    assert result.diagnostics.coordinate_radius_ratio.item() == pytest.approx(3, abs=2e-14)
    assert result.diagnostics.max_coordinate_radius_ratio.item() == pytest.approx(3, abs=2e-14)
    assert torch.allclose(result.position, vector([0, 0]), atol=2e-14, rtol=0)


def test_intrinsic_support_includes_curved_endpoint_beyond_all_rk_stages():
    chart = parabola_chart(k=1)
    result = chart.integrate_intrinsic(vector([0]), vector([1]), vector([0]), substeps=1)
    # On g(s)=(s,s^2/2), Gamma=s*v^2/(1+s^2). One RK4 step visits
    # stage coordinates 0, 1/2, 1/2, 4/5, but its endpoint is 334/375.
    # This deliberately coarse step tests support accounting, not RK accuracy.
    endpoint = 334 / 375
    assert torch.allclose(result.position, vector([endpoint, 0.5 * endpoint**2]),
                          atol=2e-13, rtol=0)
    assert result.diagnostics.max_coordinate_radius_ratio.item() == pytest.approx(
        endpoint / 0.45, abs=2e-13)


def test_query_knn_is_stable_at_large_translation_and_distance_ties():
    states = vector([[1e8 - 2, -1e8], [1e8 - 1, -1e8], [1e8, -1e8],
                     [1e8 + 1, -1e8], [1e8 + 2, -1e8]])
    q = vector([1e8 + 0.5, -1e8])
    geometry = TrainingLatentGeometry(states, split="train", neighbor_count=3, rank=1, ridge=0)
    # Selected TRAIN rows are [2,3,1], centered at row 2 independently of q.
    chart = geometry.chart_at_point(q)
    assert torch.equal(chart.anchor, q)
    assert chart.fit_diagnostics.tangent_singular_values.item() == pytest.approx(math.sqrt(2), abs=2e-14)
    assert chart.fit_diagnostics.training_radius.item() == pytest.approx(1, abs=2e-14)
    result = chart.integrate_intrinsic(vector([0]), vector([0.2]), vector([0]))
    assert torch.allclose(result.position, vector([1e8 + 0.7, -1e8]), atol=2e-8, rtol=0)


def test_coordinate_velocity_is_least_squares_transfer_not_basis_projection():
    k, s0 = 1.4, 0.27
    chart = parabola_chart(k)
    s, p = vector([s0]), vector([0.2, 0.7])
    expected = (p[0] + k * s0 * p[1]) / (1 + k * k * s0 * s0)
    v = chart.coordinate_velocity(s, p)
    assert v.item() == pytest.approx(expected.item(), abs=2e-13)
    residual = chart.jacobian(s) @ v - p
    assert (chart.jacobian(s).T @ residual).norm().item() < 2e-14
    assert abs(v.item() - (chart.basis.T @ p).item()) > 0.1


def test_intrinsic_reanchoring_transfers_velocity_and_preserves_curved_motion():
    chart = parabola_chart()
    shift = vector([0.13])
    remapped = replace(chart, anchor=chart.reconstruct(shift), linear=chart.jacobian(shift))
    s, v, acceleration = vector([0.27]), vector([0.35]), vector([0.08])
    point, velocity = chart.reconstruct(s), chart.jacobian(s) @ v
    new_s = remapped.coordinates(point)
    new_v = remapped.coordinate_velocity(new_s, velocity)
    assert torch.allclose(new_s, s - shift, atol=2e-14, rtol=0)
    assert torch.allclose(new_v, v, atol=2e-14, rtol=0)
    assert torch.allclose(remapped.reconstruct(new_s), point, atol=2e-14, rtol=0)
    first = chart.integrate_intrinsic(s, v, acceleration, dt=0.3, substeps=4)
    second = remapped.integrate_intrinsic(new_s, new_v, acceleration, dt=0.3, substeps=4)
    assert torch.allclose(second.position, first.position, atol=2e-13, rtol=0)
    assert torch.allclose(second.velocity, first.velocity, atol=2e-13, rtol=0)


def test_intrinsic_rank_two_coordinate_rotation_and_shift_are_consistent():
    x, y = torch.meshgrid(torch.linspace(-0.15, 0.15, 7, dtype=DTYPE),
                          torch.linspace(-0.15, 0.15, 7, dtype=DTYPE), indexing="ij")
    states = torch.stack((x.flatten(), y.flatten(),
                          (0.5 * x.square() + x * y + 1.5 * y.square()).flatten()), dim=1)
    chart = QuadraticChart.fit(vector([0, 0, 0]), states, rank=2, ridge=0)
    # Original coordinate s=c+R*z; vectors and covariant acceleration transform
    # by R^T. An affine coordinate change makes constant A_local consistent.
    rotation = vector([[0.6, -0.8], [0.8, 0.6]])
    shift = vector([-0.04, 0.05])
    remapped = replace(chart, anchor=chart.reconstruct(shift), basis=chart.basis @ rotation,
                       linear=chart.jacobian(shift) @ rotation,
                       quadratic=torch.einsum("dij,ia,jb->dab", chart.quadratic,
                                              rotation, rotation))
    s, v, acceleration = vector([0.07, -0.11]), vector([0.23, -0.17]), vector([0.13, 0.08])
    new_s, new_v = rotation.T @ (s - shift), rotation.T @ v
    assert torch.allclose(remapped.coordinates(chart.reconstruct(s)), new_s, atol=2e-13, rtol=0)
    assert torch.allclose(remapped.coordinate_velocity(new_s, chart.jacobian(s) @ v),
                          new_v, atol=2e-13, rtol=0)
    assert torch.allclose(remapped.christoffel(new_s, new_v),
                          rotation.T @ chart.christoffel(s, v), atol=2e-13, rtol=0)
    first = chart.integrate_intrinsic(s, v, acceleration, dt=0.3, substeps=4)
    second = remapped.integrate_intrinsic(new_s, new_v, rotation.T @ acceleration,
                                         dt=0.3, substeps=4)
    for name in ("position", "velocity", "tangent_acceleration", "normal_acceleration"):
        assert torch.allclose(getattr(second, name), getattr(first, name), atol=2e-13, rtol=0)


def test_intrinsic_inputs_retain_predictor_gradients():
    chart = parabola_chart()
    inputs = [vector([0.12]).requires_grad_(), vector([0.2]).requires_grad_(),
              vector([0.07]).requires_grad_()]

    def objective(values):
        result = chart.integrate_intrinsic(*values, dt=0.2)
        return result.position.square().sum() + result.velocity.square().sum()

    gradients = torch.autograd.grad(objective(inputs), inputs)
    for index, gradient in enumerate(gradients):
        plus = [value.detach().clone() for value in inputs]
        minus = [value.detach().clone() for value in inputs]
        plus[index].add_(1e-6)
        minus[index].sub_(1e-6)
        finite = (objective(plus) - objective(minus)) / 2e-6
        assert torch.isfinite(gradient).all() and gradient.norm().item() > 1e-4
        assert gradient.item() == pytest.approx(finite.item(), abs=1e-9, rel=1e-7)


def test_intrinsic_api_rejects_ambient_coordinates_and_invalid_intervals():
    chart = parabola_chart()
    s, v, acceleration = vector([0.1]), vector([0.2]), vector([0.03])
    with pytest.raises(ValueError, match="chart vector"):
        chart.integrate_intrinsic(vector([0.1, 0]), v, acceleration)
    with pytest.raises(ValueError, match="chart vector"):
        chart.integrate_intrinsic(s, vector([0.2, 0]), acceleration)
    with pytest.raises(ValueError, match="chart vector"):
        chart.integrate_intrinsic(s, v, vector([0.03, 0]))
    with pytest.raises(ValueError, match="chart vector"):
        chart.christoffel(s, vector([0.2, 0]))
    with pytest.raises(ValueError, match="flattened frame"):
        chart.coordinate_velocity(s, vector([0.2]))
    with pytest.raises(ValueError, match="finite"):
        chart.integrate_intrinsic(s, vector([float("nan")]), acceleration)
    with pytest.raises(ValueError, match="dt"):
        chart.integrate_intrinsic(s, v, acceleration, dt=0)
    with pytest.raises(ValueError, match="substeps"):
        chart.integrate_intrinsic(s, v, acceleration, substeps=True)
