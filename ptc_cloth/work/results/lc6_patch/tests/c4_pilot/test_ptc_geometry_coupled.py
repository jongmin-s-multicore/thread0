"""Synthetic CPU C4 numerics; never Cloth study evidence.

Native latents and chart coordinates are dimensionless; p starts in latent/
model-step and then is independent of dq/dt. Path s in [0,1] is not time in s.
No m/m/s/N, world z-up or OpenCV camera coordinates are reconstructed. FP64
flat checks use 2e-13 roundoff tolerance; curved checks use RK4's O(h^4) global
error budget and an independent analytic arc/transport solution. Native adapter
checks retain the authenticated FP32 SG/loss/head and shrink only its backbone.
The coordinator runs these tests after all implementation files have landed.
"""
import math

import pytest
import torch
from torch import nn

from scene_physics.baselines import ptc_geometry_coupled as coupled
from scene_physics.baselines.ptc_geometry_free import GeometryNumericalError
from scene_physics.research.covariant_geometry import FitDiagnostics, QuadraticChart, TrainingLatentGeometry


DTYPE = torch.float64


def _sg4(prefix, dt):
    assert prefix.shape[1] == 4
    centered = prefix[:, :3] - prefix[:, -1:]
    return (9 * centered[:, 0] - 17 * centered[:, 1] - 13 * centered[:, 2]) / (20 * dt)


def _parabola(x, k=1.4):
    return torch.stack((x, .5 * k * x.square()), dim=-1)


def _chart(point, k=1.4, slope=None):
    anchor = point.detach().clone()
    zero, one = anchor.new_tensor(0.), anchor.new_tensor(1.)
    fit = FitDiagnostics(17, 1, zero, zero, one, anchor.new_tensor(5.), one[None])
    slope = k * anchor[0] if slope is None else slope
    linear = torch.stack((one, torch.as_tensor(slope, dtype=anchor.dtype))).reshape(2, 1)
    return QuadraticChart(anchor, anchor.new_tensor([[1.], [0.]]), linear,
                          anchor.new_tensor([[[0.]], [[k]]]), fit)


def _full_chart(point):
    anchor = point.detach().clone()
    d = point.numel()
    zero, one = anchor.new_tensor(0.), anchor.new_tensor(1.)
    identity = torch.eye(d, dtype=point.dtype, device=point.device)
    fit = FitDiagnostics(17, d, zero, zero, one, anchor.new_tensor(5.), anchor.new_ones(d))
    return QuadraticChart(anchor, identity, identity, anchor.new_zeros((d, d, d)), fit)


class _Head(nn.Module):
    def __init__(self, rq=(0., 0.), rp=(0., 0.), q_from_p=0., phase_from_p=0.):
        super().__init__()
        self.rq, self.rp = rq, rp
        self.q_from_p, self.phase_from_p = q_from_p, phase_from_p
        self.inputs = []

    def forward(self, q, p, action):
        self.inputs.append(tuple(x.detach().clone() for x in (q, p, action)))
        return (q.new_tensor(self.rq).expand_as(q) + self.q_from_p * p,
                p.new_tensor(self.rp).expand_as(p) + self.phase_from_p * p)


def _model(rq=(0., 0.), rp=(0., 0.), **kwargs):
    model = nn.Module()
    model.predictor, model.action_encoder = _Head(rq, rp, **kwargs), nn.Identity()
    return model


def _data():
    t = torch.arange(13, dtype=torch.float32)
    q = torch.stack((.1 + .012 * t + .001 * t.square(), .03 * t + .002 * t.square()), -1)[None]
    return q, (.02 * t)[None, :, None]


def _forbidden(*args, **kwargs):
    raise AssertionError("reference/future route must not enter C4 inference")


def test_reuses_every_seeded_native_parameter_and_both_raw_heads(native):
    bare = native.M.build("PT", "C", 11)
    rng = torch.random.get_rng_state()
    model = coupled.make_model(native, 11)
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert sum(p.numel() for p in model.parameters()) == sum(p.numel() for p in bare.parameters())
    assert bare.state_dict().keys() == model.state_dict().keys()
    for name, tensor in bare.state_dict().items():
        assert torch.equal(tensor, model.state_dict()[name]), name
    original_head = native.free_predictors[-1]
    assert model.predictor.inp is original_head.inp
    assert model.predictor.core is original_head.core
    assert model.predictor.out is original_head.out
    q, p, u = torch.tensor([[.2, -.1]]), torch.tensor([[.04, .02]]), torch.tensor([[[.3]]])
    encoded = model.action_encoder(u)
    rq, rp = model.predictor(q, p, encoded)
    expected = bare.predictor(torch.cat((q, p), -1)[:, None], encoded, None)[:, 0]
    assert torch.equal(q + rq, expected[:, :2])
    assert torch.equal(p + rp, expected[:, 2:])


@pytest.mark.parametrize("substeps", [1, 2, 5])
def test_flat_full_dimension_is_free_native_q_and_p_addition(substeps):
    t = torch.arange(-3, 1, dtype=DTYPE)
    prefix = torch.stack((.1 + .02 * t + .003 * t.square(), -.2 + .08 * t), -1)[None]
    model = _model(rq=(.12, -.07), rp=(-.04, .09))
    result = list(coupled.rollout(model, _full_chart, prefix, torch.zeros(1, 3, 1, dtype=DTYPE),
                                  _sg4, substeps=substeps))
    q, p = prefix[:, -1], _sg4(prefix, 1.)
    for index, (qi, pi, rows) in enumerate(result):
        torch.testing.assert_close(model.predictor.inputs[index][1], p, rtol=0, atol=2e-13)
        q, p = q + q.new_tensor([.12, -.07]), p + p.new_tensor([-.04, .09])
        torch.testing.assert_close(qi, q, rtol=0, atol=2e-13)
        torch.testing.assert_close(pi, p, rtol=0, atol=2e-13)
        assert rows == []
    assert not torch.allclose(result[-1][1], result[-1][0] - result[-2][0])
    assert not torch.allclose(result[-1][1], _sg4(prefix, 1.))


def test_rank_restriction_projects_both_residuals_and_initial_sg_not_query_position():
    t = torch.arange(-5, 1, dtype=DTYPE)
    prefix = torch.stack((.4 + .08 * t, 3. + .1 * t), -1)[None]
    model = _model(rq=(.12, .25), rp=(.02, -.4))
    q, p, rows = next(coupled.rollout(model, lambda point: _chart(point, k=0.), prefix,
                                     torch.zeros(1, 1, 1, dtype=DTYPE), _sg4, diagnose=True))
    torch.testing.assert_close(q, torch.tensor([[.52, 3.]], dtype=DTYPE), rtol=0, atol=2e-13)
    torch.testing.assert_close(p, torch.tensor([[.1, 0.]], dtype=DTYPE), rtol=0, atol=2e-13)
    torch.testing.assert_close(model.predictor.inputs[0][1], torch.tensor([[.08, 0.]], dtype=DTYPE),
                               rtol=0, atol=2e-13)
    row = rows[0]
    assert row["position_residual_removed_norm_fraction"] == pytest.approx(.25 / math.hypot(.12, .25))
    assert row["phase_residual_removed_norm_fraction"] == pytest.approx(.4 / math.hypot(.02, .4))
    assert row["initial_intrinsic_vs_native_sg_rms"] == pytest.approx(.1 / math.sqrt(2))
    assert row["initial_intrinsic_vs_native_sg_cosine"] == pytest.approx(.08 / math.hypot(.08, .1))
    expected_prefix_error = (.1 * t).square().mean().div(2).sqrt().item()
    assert row["prefix_reconstruction_rms"] == pytest.approx(expected_prefix_error)
    assert row["chart_reconstruction_rms"] == 0.
    assert row["prefix_reconstruction_frame_count"] == 6
    assert row["velocity_prefix_frame_count"] == 4
    assert row["learned_p_correction_rms"] == pytest.approx(.02 / math.sqrt(2))
    assert row["parallel_transport_ambient_change_rms"] == pytest.approx(0., abs=2e-14)


@pytest.mark.parametrize("rp", [(0., 0.), (.2, -.3)])
def test_zero_position_head_keeps_q_fixed_even_when_phase_changes_on_curved_chart(rp):
    x = .4 + .1 * torch.arange(-3, 1, dtype=DTYPE)
    prefix = _parabola(x)[None]
    model = _model(rp=rp)
    results = list(coupled.rollout(model, _chart, prefix, torch.zeros(1, 3, 1, dtype=DTYPE), _sg4))
    j = prefix.new_tensor([1., 1.4 * .4])
    initial_p = .1 * j
    correction = j * (torch.dot(j, j.new_tensor(rp)) / torch.dot(j, j))
    for step, (q, p, _) in enumerate(results):
        torch.testing.assert_close(q, prefix[:, -1], rtol=0, atol=2e-13)
        torch.testing.assert_close(p[0], initial_p + (step + 1) * correction, rtol=0, atol=2e-13)
        assert p.norm().item() > .01
    if any(rp):
        assert not torch.allclose(results[-1][1], initial_p[None])


def test_intrinsic_sg_is_in_one_initial_chart_and_all_observed_frames_are_reconstructed():
    t = torch.arange(-5, 1, dtype=DTYPE)
    prefix = _parabola(.3 + .03 * t + .003 * t.pow(3))[None]
    queries, calls = [], []

    def chart_at(point):
        queries.append(point.detach().clone())
        return _chart(point)

    def sg(frames, dt):
        calls.append(frames.detach().clone())
        return _sg4(frames, dt)

    model = _model(rq=(.02, .01), rp=(.01, -.005))
    result = list(coupled.rollout(model, chart_at, prefix, torch.zeros(1, 3, 1, dtype=DTYPE), sg))
    assert len(calls) == 1 and calls[0].shape == (1, 4, 1)
    chart = _chart(prefix[0, -1])
    coordinates = torch.stack([chart.coordinates(frame) for frame in prefix[0, -4:]])[None]
    assert torch.equal(calls[0], coordinates)
    expected_p = chart.jacobian(coordinates[0, -1]) @ _sg4(coordinates, 1.)[0]
    torch.testing.assert_close(model.predictor.inputs[0][1][0], expected_p, rtol=0, atol=2e-13)
    assert len(queries) == 3
    assert torch.equal(queries[0], prefix[0, -1])
    for step in range(1, 3):
        assert torch.equal(queries[step], result[step - 1][0][0])
    _, _, rows = next(coupled.rollout(_model(), _chart, prefix, torch.zeros(1, 1, 1, dtype=DTYPE),
                                     _sg4, diagnose=True))
    row = rows[0]
    ambient = _sg4(prefix[:, -4:], 1.)[0]
    assert row["initial_intrinsic_vs_native_sg_rms"] == pytest.approx(
        (expected_p - ambient).square().mean().sqrt().item())
    assert row["initial_intrinsic_vs_native_sg_rms"] > 1e-5
    assert row["prefix_reconstruction_rms"] == pytest.approx(0., abs=2e-14)


def test_rechart_converts_previous_phase_before_head_and_records_only_removed_component():
    t = torch.arange(-3, 1, dtype=DTYPE)
    prefix = torch.stack((.4 + .07 * t, -.2 + .03 * t), -1)[None]

    def chart_at(point):
        return _chart(point, k=0., slope=.7 + point[0])

    model = _model(rq=(.13, -.04), rp=(.03, .09))
    actions = torch.zeros(1, 3, 1, dtype=DTYPE)
    plain = list(coupled.rollout(model, chart_at, prefix, actions, _sg4))
    diagnosed = list(coupled.rollout(_model(rq=(.13, -.04), rp=(.03, .09)), chart_at,
                                    prefix, actions, _sg4, diagnose=True))
    q, previous_p = prefix[0, -1], None
    for step, ((qi, pi, _), (dq, dp, rows)) in enumerate(zip(plain, diagnosed, strict=True)):
        chart = chart_at(q)
        j = chart.jacobian(chart.coordinates(q))[:, 0]
        w = .07 if previous_p is None else torch.dot(j, previous_p) / torch.dot(j, j)
        tangent = j * w
        torch.testing.assert_close(model.predictor.inputs[step][1][0], tangent, rtol=0, atol=2e-13)
        expected_q = q + j * (torch.dot(j, j.new_tensor([.13, -.04])) / torch.dot(j, j))
        expected_p = tangent + j * (torch.dot(j, j.new_tensor([.03, .09])) / torch.dot(j, j))
        torch.testing.assert_close(qi[0], expected_q, rtol=0, atol=2e-13)
        torch.testing.assert_close(pi[0], expected_p, rtol=0, atol=2e-13)
        assert torch.equal(qi, dq) and torch.equal(pi, dp)
        row = rows[0]
        removed = torch.zeros_like(tangent) if previous_p is None else tangent - previous_p
        assert row["rechart_removed_rms"] == pytest.approx(removed.square().mean().sqrt().item(), abs=2e-14)
        if previous_p is None:
            assert row["rechart_removed_norm_fraction"] is None
        else:
            assert row["rechart_removed_norm_fraction"] == pytest.approx((removed.norm() / previous_p.norm()).item())
            assert row["rechart_removed_rms"] > 1e-5
        q, previous_p = qi[0], pi[0]


def _analytic_arc_transport(x0, eta, w, k):
    def arc(x):
        return .5 * (x * math.sqrt(1 + (k*x)**2) + math.asinh(k*x) / k)

    target = arc(x0) + math.sqrt(1 + (k*x0)**2) * eta
    lo, hi = x0 - 2., x0 + 2.
    for _ in range(80):
        middle = .5 * (lo + hi)
        if arc(middle) < target:
            lo = middle
        else:
            hi = middle
    x = .5 * (lo + hi)
    transported = w * math.sqrt(1 + (k*x0)**2) / math.sqrt(1 + (k*x)**2)
    return (_parabola(torch.tensor(x, dtype=DTYPE), k),
            torch.tensor([transported, k*x*transported], dtype=DTYPE))


def test_curved_exp_and_phase_transport_match_analytic_path_and_rk4_balance():
    x0, eta, k = .1, .455, 1.4
    # p points OPPOSITE the q path. Its independent learned correction remains
    # opposite too: the solver must not replace transported w with path eta.
    prefix = _parabola(x0 - .08 * torch.arange(-3, 1, dtype=DTYPE), k)[None]
    j = torch.tensor([1., k*x0], dtype=DTYPE)
    rq, rp = tuple((j * eta).tolist()), tuple((j * .015).tolist())
    exact_q, exact_p = _analytic_arc_transport(x0, eta, -.08 + .015, k)
    errors, balance = [], []
    outputs = []
    for substeps in (2, 4, 8, 16):
        qi, pi, rows = next(coupled.rollout(_model(rq, rp), _chart, prefix,
                                           torch.zeros(1, 1, 1, dtype=DTYPE), _sg4,
                                           substeps=substeps, diagnose=True))
        row = rows[0]
        errors.append((qi[0] - exact_q).norm().item() + (pi[0] - exact_p).norm().item())
        balance.append(row["metric_norm_relative_error"])
        outputs.append((qi, pi, row))
        assert row["metric_norm_before_transport"] == pytest.approx(.065 * j.norm().item())
        assert row["learned_p_correction_rms"] == pytest.approx(.015 * j.norm().item() / math.sqrt(2))
        assert row["parallel_transport_ambient_change_rms"] > 1e-3
        assert row["p_position_residual_cosine"] == pytest.approx(-1.)
        assert torch.dot(pi[0], qi[0] - prefix[0, -1]).item() < 0.
    # Halving RK4's path h should reduce its global truncation error by ~16;
    # factor 8 leaves room for the leading higher-order term at coarse h.
    assert all(fine < coarse / 8 for coarse, fine in zip(errors, errors[1:]))
    assert all(fine < coarse / 8 for coarse, fine in zip(balance, balance[1:]))
    assert errors[-1] < 2e-6 and balance[-1] < 2e-7
    fine_q, fine_p, _ = next(coupled.rollout(_model(rq, rp), _chart, prefix,
                                           torch.zeros(1, 1, 1, dtype=DTYPE), _sg4, substeps=32))
    qi, pi, row = outputs[-1]
    assert row["dt_halving_rms"] == pytest.approx((fine_q - qi).square().mean().sqrt().item())
    assert row["dt_halving_velocity_rms"] == pytest.approx((fine_p - pi).square().mean().sqrt().item())


@pytest.mark.parametrize("gain", [0., 2.5])
def test_directional_intervention_integrates_q_only_and_never_changes_rollout_state(gain):
    t = torch.arange(-3, 1, dtype=DTYPE)
    prefix = torch.stack((.2 + .04 * t, -.1 - .03 * t), -1)[None]
    actions = torch.zeros(1, 2, 1, dtype=DTYPE)
    plain = list(coupled.rollout(_model(q_from_p=gain, phase_from_p=100.), _full_chart,
                                 prefix, actions, _sg4))
    model = _model(q_from_p=gain, phase_from_p=100.)
    diagnosed = list(coupled.rollout(model, _full_chart, prefix, actions, _sg4, diagnose=True))
    assert len(model.predictor.inputs) == 6
    for step, ((q, p, _), (dq, dp, rows)) in enumerate(zip(plain, diagnosed, strict=True)):
        assert torch.equal(q, dq) and torch.equal(p, dp)
        assert rows[0]["p_to_q_directional_gain"] == pytest.approx(gain, rel=2e-11, abs=2e-11)
        base, plus, minus = model.predictor.inputs[3*step:3*step+3]
        assert torch.equal(base[0], plus[0]) and torch.equal(base[0], minus[0])
        assert torch.equal(base[2], plus[2]) and torch.equal(base[2], minus[2])
        torch.testing.assert_close(plus[1] - base[1], .01 * base[1], rtol=0, atol=2e-14)
        torch.testing.assert_close(base[1] - minus[1], .01 * base[1], rtol=0, atol=2e-14)


def test_curved_directional_gain_uses_integrated_endpoint_not_raw_head_difference():
    x0, eta, w0, gain, k = .1, .455, .3, 2.5, 1.4
    prefix = _parabola(x0 + w0 * torch.arange(-3, 1, dtype=DTYPE), k)[None]
    j = torch.tensor([1., k*x0], dtype=DTYPE)
    # Offset the q head so its unperturbed eta is fixed independently of p.
    # A large phase response cannot affect q or its directional intervention.
    rq = tuple((j * (eta - gain * w0)).tolist())
    q, p, rows = next(coupled.rollout(
        _model(rq=rq, q_from_p=gain, phase_from_p=100.), _chart, prefix,
        torch.zeros(1, 1, 1, dtype=DTYPE), _sg4, substeps=32, diagnose=True))
    plus, _ = _analytic_arc_transport(x0, eta + gain * .01 * w0, 0., k)
    minus, _ = _analytic_arc_transport(x0, eta - gain * .01 * w0, 0., k)
    expected = ((plus - minus).norm() / (2 * .01 * w0 * j.norm())).item()
    assert abs(expected - gain) > 1e-6  # the finite chord is not the head delta
    assert rows[0]["p_to_q_directional_gain"] == pytest.approx(expected, rel=2e-8, abs=2e-8)
    plain_q, plain_p, _ = next(coupled.rollout(
        _model(rq=rq, q_from_p=gain, phase_from_p=100.), _chart, prefix,
        torch.zeros(1, 1, 1, dtype=DTYPE), _sg4, substeps=32))
    assert torch.equal(q, plain_q) and torch.equal(p, plain_p)


def test_zero_states_have_defined_metric_error_and_undefined_directional_ratios():
    prefix = torch.zeros(1, 4, 2, dtype=DTYPE)
    model = _model()
    q, p, rows = next(coupled.rollout(model, _full_chart, prefix, torch.zeros(1, 1, 1, dtype=DTYPE),
                                     _sg4, diagnose=True))
    assert torch.equal(q, prefix[:, -1]) and torch.count_nonzero(p).item() == 0
    assert len(model.predictor.inputs) == 1
    row = rows[0]
    assert row["metric_norm_relative_error"] == 0.
    for key in ("p_position_residual_cosine", "p_displacement_cosine", "p_to_q_directional_gain",
                "position_residual_removed_norm_fraction", "phase_residual_removed_norm_fraction",
                "initial_intrinsic_vs_native_sg_cosine", "rechart_removed_norm_fraction"):
        assert row[key] is None
    assert row["metric_norm_before_transport"] == row["metric_norm_after_transport"] == 0.


def test_query_anchor_retains_off_training_position_and_centered_train_support_without_clipping():
    bank = TrainingLatentGeometry(torch.tensor([[-1., -3.], [0., -3.], [1., -3.]], dtype=DTYPE),
                                  split="train", neighbor_count=3, rank=1, ridge=1e-3)
    original = bank._states.clone()
    t = torch.arange(-3, 1, dtype=DTYPE)
    prefix = torch.stack((12. + .1 * t, torch.full_like(t, 4.)), -1)[None]
    q, p, rows = next(coupled.rollout(_model(rq=(.2, .7)), bank.chart_at_point, prefix,
                                     torch.zeros(1, 1, 1, dtype=DTYPE), _sg4, diagnose=True))
    torch.testing.assert_close(q, torch.tensor([[12.2, 4.]], dtype=DTYPE), rtol=0, atol=2e-13)
    torch.testing.assert_close(p, torch.tensor([[.1, 0.]], dtype=DTYPE), rtol=0, atol=2e-13)
    row = rows[0]
    assert row["max_coordinate_radius_ratio"] > 12.
    assert row["successor_coordinate_radius_ratio"] > 12.
    assert row["chart_radial_extrapolation"] is True
    assert row["chart_fit_reconstruction_rms"] > 6.
    assert row["chart_reconstruction_rms"] == 0.
    assert torch.equal(bank._states, original)


def test_native_loss_targets_are_original_ambient_next_states_with_exact_time_alignment(native):
    model = coupled.make_model(native, 11)
    q, u = _data()
    queries = []

    def chart_at(point):
        queries.append(point.detach().clone())
        return _chart(point)

    loss = coupled.training_losses(model, q, u, native.derivative.p_causal_last, _forbidden, chart_at)
    assert len(queries) == q.shape[1] - 6
    predictions = list(coupled.rollout(model, _chart, q[:, :4], u[:, 3:10], native.derivative.p_causal_last))
    reference = native.derivative.p_interp_series(q, 1.)
    pos, mom = 0., 0.
    for step, (qi, pi, _) in enumerate(predictions):
        pos = pos + torch.nn.functional.mse_loss(qi, q[:, 4+step])
        mom = mom + torch.nn.functional.mse_loss(pi, reference[:, 4+step])
    pos, mom = pos / 7, mom / 7
    assert set(loss) == {"loss", "pos", "mom", "acc"}
    assert torch.equal(loss["pos"], pos) and torch.equal(loss["mom"], mom)
    assert torch.equal(loss["loss"], pos + mom)
    assert loss["acc"].ndim == 0 and loss["acc"].item() == 0.
    assert native.loss_calls[-1]["momentum_weight"] == 1.
    assert native.loss_calls[-1]["sigreg_weight"] == 0.
    assert native.loss_calls[-1]["fd_dt"] == 1.


def test_future_labels_and_unused_actions_never_enter_any_head_or_chart(native):
    q, u = _data()

    def observe(frames, controls):
        model = coupled.make_model(native, 11)
        inputs, queries, sg_calls = [], [], []
        hook = model.predictor.register_forward_pre_hook(
            lambda module, args: inputs.append(tuple(x.detach().clone() for x in args)))

        def chart_at(point):
            queries.append(point.detach().clone())
            return _chart(point)

        def sg(observed, dt):
            sg_calls.append(observed.detach().clone())
            return native.derivative.p_causal_last(observed, dt)

        loss = coupled.training_losses(model, frames, controls, sg, _forbidden, chart_at)
        hook.remove()
        return loss, inputs, queries, sg_calls

    original, inputs, queries, calls = observe(q, u)
    changed_q, changed_u = q.clone(), u.clone()
    changed_q[:, 4:] += torch.tensor([1., -2.])
    changed_u[:, 10:] += 1000.
    changed, new_inputs, new_queries, new_calls = observe(changed_q, changed_u)
    assert len(inputs) == len(queries) == 7
    assert len(calls) == len(new_calls) == 1
    assert torch.equal(calls[0], new_calls[0]) and calls[0].shape == (1, 4, 1)
    for old, new in zip(inputs, new_inputs, strict=True):
        assert all(torch.equal(a, b) for a, b in zip(old, new, strict=True))
    assert all(torch.equal(a, b) for a, b in zip(queries, new_queries, strict=True))
    assert abs(changed["loss"].item() - original["loss"].item()) > .1
    _, altered_inputs, _, _ = observe(q, u + .2)
    assert torch.equal(inputs[0][1], altered_inputs[0][1])
    assert not torch.equal(inputs[0][2], altered_inputs[0][2])
    for step in range(7):
        assert torch.equal(queries[step][None], inputs[step][0])


def test_native_adapter_gradients_reach_both_heads_backbone_actions_and_later_endpoints(native, monkeypatch):
    model = coupled.make_model(native, 11)
    q, u = _data()
    results = []
    integrate = coupled.exp_transport

    def record(*args, **kwargs):
        result = integrate(*args, **kwargs)
        result.coordinates.retain_grad()
        result.transported.retain_grad()
        results.append(result)
        return result

    monkeypatch.setattr(coupled, "exp_transport", record)
    loss = coupled.training_losses(model, q, u, native.derivative.p_causal_last, _forbidden, _chart)["loss"]
    loss.backward()
    for module in (model.predictor.inp, model.predictor.core[0], model.predictor.out, model.action_encoder):
        assert module.weight.grad is not None and torch.isfinite(module.weight.grad).all()
        assert module.weight.grad.norm().item() > 1e-8
    assert model.predictor.out.weight.grad[:2].norm().item() > 1e-8
    assert model.predictor.out.weight.grad[2:].norm().item() > 1e-8
    assert results[1].coordinates.grad is not None and results[1].coordinates.grad.norm().item() > 1e-8
    assert results[1].transported.grad is not None and results[1].transported.grad.norm().item() > 1e-8


@pytest.mark.parametrize("phase", [False, True])
def test_nonfinite_heads_raise_contextual_rejection_without_fallback(phase):
    prefix = _parabola(.1 + .04 * torch.arange(-3, 1, dtype=DTYPE))[None]
    model = _model(rp=(float("inf"), 0.)) if phase else _model(rq=(float("inf"), 0.))
    with pytest.raises(GeometryNumericalError) as caught:
        next(coupled.rollout(model, _chart, prefix, torch.zeros(1, 1, 1, dtype=DTYPE), _sg4))
    record = caught.value.diagnostics
    assert record["arm"] == "C4" and record["rollout_step"] == 0
    assert record["numerical_status"] == "rejected" and record["numerical_fallback_count"] == 0
    assert record["nonfinite_count"] == 1
    assert record["failure_stage"] == ("raw_phase_residual" if phase else "raw_position_residual")


def test_failed_chart_or_integrator_never_substitutes_native_addition(monkeypatch):
    prefix = _parabola(.1 + .04 * torch.arange(-3, 1, dtype=DTYPE))[None]
    actions = torch.zeros(1, 1, 1, dtype=DTYPE)

    def bad_chart(point):
        raise ValueError("insufficient TRAIN tangent rank")

    with pytest.raises(GeometryNumericalError, match="TRAIN tangent rank") as caught:
        next(coupled.rollout(_model(rq=(.1, 0.)), bad_chart, prefix, actions, _sg4))
    assert caught.value.diagnostics["batch_index"] == 0
    assert caught.value.diagnostics["numerical_fallback_count"] == 0

    def failed_integrator(*args, **kwargs):
        raise FloatingPointError("rejected coupled RK stage")

    monkeypatch.setattr(coupled, "exp_transport", failed_integrator)
    with pytest.raises(GeometryNumericalError, match="coupled RK stage") as caught:
        next(coupled.rollout(_model(rq=(.1, 0.)), _chart, prefix, actions, _sg4))
    assert caught.value.diagnostics["batch_index"] == 0
    assert caught.value.diagnostics["failure_stage"] == "coupled_geometry"
    assert caught.value.diagnostics["numerical_fallback_count"] == 0
