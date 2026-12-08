"""Deterministic CPU-only numerical diagnostics; no data, training or jobs.

Run this file alone to authenticate the bundled scene_physics package. Analytic
charts below are numerical fixtures, NOT fitted cloth/train-bank measurements.
For g(z), J=dg/dz, G=J.T J and Gamma[u,v]=G^-1 J.T D²g[u,v], test
    z'=eta, eta'=-Gamma[eta,eta], w'=-Gamma[eta,w], lambda in [0,1].
Both ||J eta|| and ||J w|| are conserved within ONE chart, after correcting w.
Indices d=0..D-1 are flattened ambient latent channels; i,j=0..r-1 are chart
coordinates. Lambda is dimensionless; eta is latent/lambda, w is latent/model
step. No physical m, m/s, N, s, world z-up or OpenCV camera frame is recovered.
"""
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import lc6p_c4  # noqa: E402  authenticate the bundled package, never the main study
from scene_physics.baselines import ptc_geometry_coupled as C  # noqa: E402
from scene_physics.baselines.ptc_geometry_free import GeometryNumericalError  # noqa: E402
from scene_physics.research.covariant_geometry import (  # noqa: E402
    FitDiagnostics, QuadraticChart,
)
from scene_physics.research.covariant_transport import exp_transport  # noqa: E402


def _fit(anchor, rank, radius=5.):
    # Fixed finite metadata: the chart-design condition is deliberately not G's.
    return FitDiagnostics(24, rank, anchor.new_tensor(0.), anchor.new_tensor(0.),
                          anchor.new_tensor(7.), anchor.new_tensor(radius),
                          anchor.new_ones(rank))


def _chart(point=None, curvature=(1.2, .4), dtype=torch.float64):
    """Query-anchored g=(x,y,(a*x²+b*y²)/2), in translated local coordinates."""
    anchor = torch.zeros(3, dtype=dtype) if point is None else point.detach().clone()
    basis = torch.eye(3, dtype=anchor.dtype)[:, :2]
    linear = basis.clone()
    linear[2] = anchor[:2] * anchor.new_tensor(curvature)
    quadratic = anchor.new_zeros((3, 2, 2))
    quadratic[2, 0, 0], quadratic[2, 1, 1] = curvature
    return QuadraticChart(anchor, basis, linear, quadratic, _fit(anchor, 2),
                          -anchor[:2])


def _flat(rank=3, dtype=torch.float64):
    anchor = torch.zeros(3, dtype=dtype)
    basis = torch.eye(3, dtype=dtype)[:, :rank]
    return QuadraticChart(anchor, basis, basis.clone(), anchor.new_zeros((3, rank, rank)),
                          _fit(anchor, rank))


def _prefix(dtype=torch.float64):
    t = torch.arange(6, dtype=dtype) - 5
    x, y = .25 + .08 * t, .03 - .04 * t
    return torch.stack((x, y, .5 * (1.2 * x.square() + .4 * y.square())), dim=1).unsqueeze(0)


def _actions(dtype=torch.float64):
    return torch.tensor([[[.2, -.1, .05], [-.3, .2, .1]]], dtype=dtype)


def _sg(frames, dt):
    """Exact four-point degree-2 causal SG derivative at the last observed frame."""
    coefficients = frames.new_tensor([.45, -.85, -.65, 1.05])
    return torch.einsum("k,bkd->bd", coefficients, frames[:, -4:]) / dt


class _Heads(nn.Module):
    def __init__(self, dtype, feedback, rq, rp):
        super().__init__()
        self.rq = nn.Parameter(torch.tensor(rq, dtype=dtype))
        self.rp = nn.Parameter(torch.tensor(rp, dtype=dtype))
        self.feedback = feedback

    def forward(self, q, p, action):
        rq, rp = self.rq.expand_as(q), self.rp.expand_as(p)
        if self.feedback:
            control = action[:, 0]
            rq = rq + .04 * q + .03 * p + .02 * control
            rp = rp - .02 * q + .05 * p + .01 * control
        return rq, rp


class _Model(nn.Module):
    def __init__(self, dtype=torch.float64, feedback=True,
                 rq=(.28, -.12, .06), rp=(.06, .13, -.03)):
        super().__init__()
        self.action_encoder = nn.Identity()
        self.predictor = _Heads(dtype, feedback, rq, rp)


class StabilityTests(unittest.TestCase):
    def test_transport_diagnostics_preserve_outputs_and_gradients_bitwise(self):
        for dtype in (torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                chart = _chart(dtype=dtype)
                inputs = tuple(torch.tensor(v, dtype=dtype, requires_grad=True)
                               for v in ((.25, -.15), (.65, -.12), (-.23, .41)))
                off = exp_transport(chart, *inputs, substeps=2)
                on = exp_transport(chart, *inputs, substeps=2, diagnose=True)
                for key in ("coordinates", "path_velocity", "transported"):
                    torch.testing.assert_close(getattr(off, key), getattr(on, key), rtol=0, atol=0)
                def loss(result):
                    return (result.coordinates.square().sum() +
                            .3 * result.path_velocity.square().sum() +
                            .7 * result.transported.square().sum())
                off_grad = torch.autograd.grad(loss(off), inputs)
                on_grad = torch.autograd.grad(loss(on), inputs)
                for a, b in zip(off_grad, on_grad, strict=True):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                self.assertGreater(on_grad[1].norm().item(), 0.)
                self.assertGreater(on_grad[2].norm().item(), 0.)
                self.assertIsNone(off.max_coordinate_radius_ratio)
                self.assertIsNone(off.max_metric_condition)
                self.assertIsNone(off.min_metric_eigenvalue)
                self.assertFalse(on.max_metric_condition.requires_grad)
                self.assertFalse(on.min_metric_eigenvalue.requires_grad)

    def test_rollout_diagnostics_preserve_states_and_all_input_head_gradients(self):
        for dtype in (torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                model = _Model(dtype)
                prefix = _prefix(dtype).requires_grad_()
                actions = _actions(dtype).requires_grad_()
                # Disabled monitoring must not perform any metric decomposition.
                with patch.object(torch.linalg, "cond", side_effect=AssertionError("disabled cond")), \
                     patch.object(torch.linalg, "eigvalsh", side_effect=AssertionError("disabled eig")):
                    off = list(C.rollout(model, _chart, prefix, actions, _sg))
                on = list(C.rollout(model, _chart, prefix, actions, _sg, diagnose=True))
                for a, b in zip(off, on, strict=True):
                    self.assertEqual(a[2], [])
                    torch.testing.assert_close(a[0], b[0], rtol=0, atol=0)
                    torch.testing.assert_close(a[1], b[1], rtol=0, atol=0)
                    json.dumps(b[2], allow_nan=False)
                def loss(steps):
                    return sum((k + 1) * (q.square().sum() + .7 * p.square().sum())
                               for k, (q, p, _) in enumerate(steps))
                variables = (prefix, actions, *model.parameters())
                grads_off = torch.autograd.grad(loss(off), variables)
                grads_on = torch.autograd.grad(loss(on), variables)
                for a, b in zip(grads_off, grads_on, strict=True):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                for gradient in grads_on:
                    self.assertGreater(gradient.norm().item(), 0.)

    def test_flat_full_and_low_rank_limits(self):
        for rank in (2, 3):
            with self.subTest(rank=rank):
                template = _flat(rank)
                chart_at = lambda q: replace(template, anchor=q.detach().clone())
                model = _Model(feedback=False, rq=(.3, -.2, .4), rp=(-.06, .02, .1))
                prefix, actions = _prefix(), _actions()[:, :1]
                q, p, rows = next(C.rollout(model, chart_at, prefix, actions, _sg, diagnose=True))
                projection = template.basis @ template.basis.T
                rq, rp = model.predictor(prefix[:, -1], _sg(prefix, 1.), actions)
                expected_q = prefix[:, -1] + rq @ projection
                expected_p = (_sg(prefix, 1.) + rp) @ projection
                # Flat equations have zero RHS for eta,w; only FP64 additions round.
                torch.testing.assert_close(q, expected_q, rtol=0, atol=2e-15)
                torch.testing.assert_close(p, expected_p, rtol=0, atol=2e-15)
                row = rows[0]
                self.assertEqual(row["metric_condition"], 1.)
                self.assertEqual(row["max_metric_condition"], 1.)
                self.assertEqual(row["min_metric_eigenvalue"], 1.)
                self.assertEqual(row["chart_design_condition"], 7.)
                for key in ("metric_norm_relative_error", "geodesic_speed_relative_error",
                            "dt_halving_rms", "dt_halving_velocity_rms",
                            "dt_halving_path_velocity_rms"):
                    self.assertLessEqual(row[key], 2e-15)
                self.assertAlmostEqual(row["geodesic_speed_before"], (rq @ projection).norm().item())
                self.assertAlmostEqual(row["metric_norm_before_transport"], expected_p.norm().item())

    def test_metric_extrema_cover_every_stage_and_actual_terminal_endpoint_detached(self):
        # Separable parabola product: G=diag(1+1.44*x², 1+.49*y²).
        anchor = torch.zeros(4, dtype=torch.float64)
        basis = torch.eye(4, dtype=anchor.dtype)[:, :2]
        quadratic = anchor.new_zeros((4, 2, 2))
        quadratic[2, 0, 0], quadratic[3, 1, 1] = 1.2, .7
        chart = QuadraticChart(anchor, basis, basis.clone(), quadratic, _fit(anchor, 2),
                               anchor.new_tensor([.1, -.2]))
        s = anchor.new_tensor([.3, .8]).requires_grad_()
        eta, w = anchor.new_tensor([.65, -.65]), anchor.new_tensor([-.2, .7])
        sampled, metrics = [], []
        jacobian, cond, eigvalsh = QuadraticChart.jacobian, torch.linalg.cond, torch.linalg.eigvalsh
        def sample(self, x):
            j = jacobian(self, x)
            sampled.append(x.detach().clone())
            metrics.append((j.T @ j).detach())
            return j
        def checked(operation):
            def call(matrix):
                self.assertFalse(matrix.requires_grad)
                self.assertFalse(torch.is_grad_enabled())
                return operation(matrix)
            return call
        with patch.object(QuadraticChart, "jacobian", sample), \
             patch.object(torch.linalg, "cond", checked(cond)), \
             patch.object(torch.linalg, "eigvalsh", checked(eigvalsh)):
            result = exp_transport(chart, s, eta, w, substeps=2, diagnose=True)
        # Numerical extrema over the actual stage coordinates, NOT endpoint-only G.
        self.assertEqual(len(sampled), 10)  # 4 stages + actual endpoint, twice
        torch.testing.assert_close(sampled[-1], result.coordinates.detach(), rtol=0, atol=0)
        self.assertFalse(torch.equal(sampled[-2], sampled[-1]))  # k4 != RK endpoint
        expected_condition = torch.stack([cond(metric) for metric in metrics]).max()
        expected_minimum = torch.stack([eigvalsh(metric)[0] for metric in metrics]).min()
        torch.testing.assert_close(result.max_metric_condition, expected_condition, rtol=0, atol=0)
        torch.testing.assert_close(result.min_metric_eigenvalue, expected_minimum, rtol=0, atol=0)
        self.assertLess(result.min_metric_eigenvalue.item(), eigvalsh(metrics[0])[0].item())
        support = torch.stack([(x - chart.training_coordinate_center).norm() for x in sampled]).max()
        torch.testing.assert_close(result.max_coordinate_radius_ratio,
                                   support / chart.fit_diagnostics.training_radius, rtol=0, atol=0)

    def test_curved_analytic_solution_conservation_and_fourth_order_refinement(self):
        # Cylinder over a parabola: arc length makes x(lambda) analytic implicitly;
        # transverse y and w_y stay constant. No fine solver serves as ground truth.
        chart = _chart(curvature=(1.2, 0.))
        s = torch.tensor([.25, -.15], dtype=torch.float64)
        eta = s.new_tensor([.75, 0.])
        w = s.new_tensor([-.23, .41])
        a = 1.2
        def arc(x):
            return .5 * (x * math.sqrt(1 + a * a * x * x) + math.asinh(a * x) / a)
        scale0 = math.sqrt(1 + (a * s[0].item()) ** 2)
        speed = eta[0].item() * scale0
        target = arc(s[0].item()) + speed
        lo, hi = s[0].item(), s[0].item() + speed
        for _ in range(60):
            mid = .5 * (lo + hi)
            if arc(mid) < target:
                lo = mid
            else:
                hi = mid
        endpoint = .5 * (lo + hi)
        scale1 = math.sqrt(1 + (a * endpoint) ** 2)
        exact = torch.cat((s.new_tensor([endpoint, s[1]]),
                           s.new_tensor([speed / scale1, 0.]),
                           s.new_tensor([w[0] * scale0 / scale1, w[1]])))
        errors = []
        for n in (8, 16):
            result = exp_transport(chart, s, eta, w, n, diagnose=True)
            actual = torch.cat((result.coordinates, result.path_velocity, result.transported))
            errors.append((actual - exact).norm().item())
            if n == 16:
                j0, j1 = chart.jacobian(s), chart.jacobian(result.coordinates)
                self.assertLess(C._relative_norm_error((j0 @ eta).norm(),
                                                       (j1 @ result.path_velocity).norm()), 1e-6)
                self.assertLess(C._relative_norm_error((j0 @ w).norm(),
                                                       (j1 @ result.transported).norm()), 1e-6)
                # h=1/16 RK4: O(h^4) global error; smooth bounded curvature here.
                self.assertLess(errors[-1], 1e-6)
        self.assertGreater(errors[0] / errors[1], 10.)
        self.assertLess(errors[0] / errors[1], 22.)

    def test_row_step_halving_and_conservation_use_fixed_chart_and_corrected_state(self):
        model, prefix, actions = _Model(), _prefix(), _actions()[:, :1]
        chart = _chart(prefix[0, -1])
        q, p, rows = next(C.rollout(model, _chart, prefix, actions, _sg, substeps=2, diagnose=True))
        row = rows[0]
        z = chart.coordinates(prefix[0, -1])
        j = chart.jacobian(z)
        metric = j.T @ j
        coordinates = torch.stack([chart.coordinates(frame) for frame in prefix[0, -4:]])
        w = _sg(coordinates.unsqueeze(0), 1.)[0]
        rq, rp = model.predictor(prefix[:, -1], (j @ w).unsqueeze(0), actions)
        xi_q, xi_p = torch.linalg.solve(metric, j.T @ torch.stack((rq[0], rp[0]), dim=1)).unbind(1)
        coarse = exp_transport(chart, z, xi_q, w + xi_p, 2, diagnose=True)
        fine = exp_transport(chart, z, xi_q, w + xi_p, 4)
        jc, jf = chart.jacobian(coarse.coordinates), chart.jacobian(fine.coordinates)
        torch.testing.assert_close(q[0], chart.retract(coarse.coordinates), rtol=0, atol=0)
        torch.testing.assert_close(p[0], jc @ coarse.transported, rtol=0, atol=0)
        self.assertAlmostEqual(row["dt_halving_rms"], C._rms(chart.retract(fine.coordinates) - q[0]).item(), places=14)
        self.assertAlmostEqual(row["dt_halving_velocity_rms"], C._rms(jf @ fine.transported - p[0]).item(), places=14)
        self.assertAlmostEqual(row["dt_halving_path_velocity_rms"],
                               C._rms(jf @ fine.path_velocity - jc @ coarse.path_velocity).item(), places=14)
        self.assertEqual(row["max_metric_condition"], coarse.max_metric_condition.item())
        self.assertEqual(row["min_metric_eigenvalue"], coarse.min_metric_eigenvalue.item())
        self.assertAlmostEqual(row["metric_condition"], torch.linalg.cond(metric).item())
        self.assertEqual(row["chart_design_condition"], 7.)
        before = (j @ (w + xi_p)).norm()
        self.assertGreater(abs(before.item() - (j @ w).norm().item()), .01)
        self.assertAlmostEqual(row["metric_norm_before_transport"], before.item())
        self.assertAlmostEqual(row["metric_norm_after_transport"], p.norm().item())
        self.assertAlmostEqual(row["metric_norm_relative_error"], C._relative_norm_error(before, p.norm()))
        self.assertAlmostEqual(row["geodesic_speed_before"], (j @ xi_q).norm().item())
        self.assertAlmostEqual(row["geodesic_speed_after"], (jc @ coarse.path_velocity).norm().item())
        self.assertAlmostEqual(row["geodesic_speed_relative_error"],
                               C._relative_norm_error((j @ xi_q).norm(), (jc @ coarse.path_velocity).norm()))
        self.assertGreater(row["dt_halving_rms"], 0.)
        self.assertGreater(row["dt_halving_velocity_rms"], 0.)

    def test_stationary_position_transports_independent_nonzero_state(self):
        template = _chart()
        model = _Model(feedback=False, rq=(0., 0., 0.), rp=(.3, -.2, .1))
        prefix, actions = torch.zeros((1, 4, 3), dtype=torch.float64), _actions()[:, :1]
        q, p, rows = next(C.rollout(model, lambda _: template, prefix, actions, _sg, diagnose=True))
        torch.testing.assert_close(q, prefix[:, -1], rtol=0, atol=0)
        torch.testing.assert_close(p, torch.tensor([[.3, -.2, 0.]], dtype=q.dtype), rtol=0, atol=0)
        row = rows[0]
        self.assertEqual(row["geodesic_speed_before"], 0.)
        self.assertEqual(row["geodesic_speed_after"], 0.)
        self.assertEqual(row["geodesic_speed_relative_error"], 0.)
        self.assertEqual(row["metric_norm_relative_error"], 0.)
        self.assertGreater(row["metric_norm_before_transport"], 0.)

    def test_zero_norms_are_safe_without_epsilon_floor(self):
        for before, after, expected in ((0., 0., 0.), (0., 1., None),
                                         (2., 0., 1.), (2., 3., .5),
                                         (1e-100, 2e-100, 1.)):
            with self.subTest(before=before, after=after):
                self.assertEqual(C._relative_norm_error(torch.tensor(before, dtype=torch.float64),
                                                       torch.tensor(after, dtype=torch.float64)), expected)
        template = _chart()
        prefix = torch.zeros((1, 4, 3), dtype=torch.float64)
        model = _Model(feedback=False, rq=(0., 0., 0.), rp=(0., 0., 0.))
        q, p, rows = next(C.rollout(model, lambda _: template, prefix, _actions()[:, :1], _sg, diagnose=True))
        self.assertEqual(q.norm().item(), 0.)
        self.assertEqual(p.norm().item(), 0.)
        for key in ("metric_norm_relative_error", "geodesic_speed_relative_error"):
            self.assertEqual(rows[0][key], 0.)
        json.dumps(rows, allow_nan=False)

    def test_large_finite_condition_and_extrapolation_are_reported_not_clipped(self):
        template = _flat(2)
        linear = template.linear.clone()
        linear[2, 0] = 1000.
        template = replace(template, linear=linear,
                           fit_diagnostics=replace(template.fit_diagnostics, training_radius=torch.tensor(.01, dtype=torch.float64)))
        chart_at = lambda q: replace(template, anchor=q.detach().clone())
        prefix = torch.zeros((1, 4, 3), dtype=torch.float64)
        model = _Model(feedback=False, rq=(2., 0., 2000.), rp=(0., .3, 0.))
        q, p, rows = next(C.rollout(model, chart_at, prefix, _actions()[:, :1], _sg, diagnose=True))
        torch.testing.assert_close(q, torch.tensor([[2., 0., 2000.]], dtype=q.dtype), rtol=0, atol=1e-12)
        torch.testing.assert_close(p, torch.tensor([[0., .3, 0.]], dtype=q.dtype), rtol=0, atol=1e-15)
        self.assertAlmostEqual(rows[0]["max_metric_condition"], 1000001.)
        self.assertEqual(rows[0]["min_metric_eigenvalue"], 1.)
        self.assertGreaterEqual(rows[0]["max_coordinate_radius_ratio"], 199.)
        self.assertTrue(rows[0]["chart_radial_extrapolation"])
        self.assertEqual(rows[0]["numerical_fallback_count"], 0)

    def test_successor_chart_condition_and_rechart_loss_do_not_enter_fixed_chart_monitors(self):
        initial = _flat(2)
        successor_basis = torch.eye(3, dtype=torch.float64)[:, 1:]
        successor_linear = successor_basis.clone()
        successor_linear[0, 0] = 100.
        def chart_at(point):
            if not bool(point.norm() > 0):
                return initial
            return replace(initial, anchor=point.detach().clone(), basis=successor_basis,
                           linear=successor_linear)
        prefix = torch.zeros((1, 4, 3), dtype=torch.float64)
        model = _Model(feedback=False, rq=(.3, .2, 0.), rp=(.4, -.2, 0.))
        _, _, rows = next(C.rollout(model, chart_at, prefix, _actions()[:, :1], _sg, diagnose=True))
        row = rows[0]
        self.assertGreater(row["successor_metric_condition"], 1000.)
        self.assertGreater(row["successor_velocity_removed_rms"], 1e-6)
        self.assertEqual(row["metric_condition"], 1.)
        self.assertEqual(row["max_metric_condition"], 1.)
        self.assertEqual(row["min_metric_eigenvalue"], 1.)
        self.assertEqual(row["metric_norm_relative_error"], 0.)
        self.assertEqual(row["geodesic_speed_relative_error"], 0.)

    def test_position_path_and_speed_do_not_use_independent_w(self):
        chart = _chart()
        s, eta = torch.tensor([.2, -.1], dtype=torch.float64), torch.tensor([.5, .2], dtype=torch.float64)
        a = exp_transport(chart, s, eta, eta.new_tensor([-.3, .7]), diagnose=True)
        b = exp_transport(chart, s, eta, eta.new_tensor([1.4, -.2]), diagnose=True)
        for key in ("coordinates", "path_velocity", "max_metric_condition", "min_metric_eigenvalue"):
            torch.testing.assert_close(getattr(a, key), getattr(b, key), rtol=0, atol=0)
        self.assertFalse(torch.equal(a.transported, b.transported))

    def test_future_control_changes_cannot_reach_earlier_predictions_or_diagnostics(self):
        model, prefix, actions = _Model(), _prefix(), _actions()
        altered = actions.clone()
        altered[:, 1] += 3.
        a = list(C.rollout(model, _chart, prefix, actions, _sg, diagnose=True))
        b = list(C.rollout(model, _chart, prefix, altered, _sg, diagnose=True))
        torch.testing.assert_close(a[0][0], b[0][0], rtol=0, atol=0)
        torch.testing.assert_close(a[0][1], b[0][1], rtol=0, atol=0)
        self.assertEqual(a[0][2], b[0][2])
        self.assertFalse(torch.equal(a[1][0], b[1][0]))
        self.assertFalse(torch.equal(a[1][1], b[1][1]))

    def test_nonfinite_spectra_reject_the_transition_without_fallback(self):
        for operation, value in (("cond", torch.tensor(float("inf"), dtype=torch.float64)),
                                 ("eigvalsh", torch.tensor([float("nan"), 1.], dtype=torch.float64))):
            with self.subTest(operation=operation), patch.object(torch.linalg, operation, return_value=value):
                with self.assertRaises(GeometryNumericalError) as caught:
                    next(C.rollout(_Model(), _chart, _prefix(), _actions()[:, :1], _sg, diagnose=True))
                record = caught.exception.diagnostics
                self.assertEqual(record["numerical_status"], "rejected")
                self.assertEqual(record["numerical_fallback_count"], 0)
                self.assertEqual(record["rollout_step"], 0)
                self.assertEqual(record["batch_index"], 0)
                self.assertIn("diagnostic metric spectrum", record["failure_reason"])

    def test_nonfinite_evolution_is_rejected_with_or_without_diagnostics(self):
        chart = _chart()
        for diagnose in (False, True):
            with self.subTest(diagnose=diagnose), self.assertRaisesRegex(ValueError, "finite"):
                exp_transport(chart, torch.zeros(2, dtype=torch.float64),
                              torch.tensor([1e308, 1e308], dtype=torch.float64),
                              torch.ones(2, dtype=torch.float64), diagnose=diagnose)


if __name__ == "__main__":
    unittest.main()
