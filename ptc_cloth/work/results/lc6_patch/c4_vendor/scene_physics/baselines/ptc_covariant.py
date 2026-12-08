"""PT-C acceleration head; chart coordinates use the original unit model interval."""
from __future__ import annotations

import torch
from torch import nn


class CovariantHead(nn.Module):
    """Keep the native input and transformer; emit one ambient tangent candidate."""

    def __init__(self, free: nn.Module):
        super().__init__()
        self.n = free.n
        self.inp = free.inp
        self.core = free.core
        self.out = nn.Linear(free.out.in_features, free.out.out_features // 2)

    def forward(self, q: torch.Tensor, p: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        q = q.reshape(q.shape[0], self.n, -1)
        p = p.reshape_as(q)
        e = action.reshape(q.shape[0], 1, -1).expand(-1, self.n, -1)
        return self.out(self.core(self.inp(torch.cat((q, p, e), dim=-1)))).flatten(1)


def sg_acceleration(q: torch.Tensor) -> torch.Tensor:
    """Centered degree-2, width-5 SG second derivative, at indices 2 through T-3."""
    center = q[:, 2:-2]
    # Differences cancel static features exactly before applying the stencil.
    return (2 * ((q[:, :-4] - center) + (q[:, 4:] - center))
            - ((q[:, 1:-3] - center) + (q[:, 3:-1] - center))) / 7


def steps(model, baseline, chart_at, prefix, actions, causal_velocity, substeps=2, diagnose=False):
    """Shared causal initialization; actions are planned controls, not observations."""
    q, p = prefix[:, -1], causal_velocity(prefix.float(), 1.0)
    embeds = model.action_encoder(actions)
    for u in embeds.unbind(dim=1):
        if baseline:
            width = q.shape[1]
            q, p = model.predictor(torch.cat((q, p), -1)[:, None], u[:, None], None)[:, 0].split(width, -1)
            yield q, p, ()
        else:
            prediction = model.predictor(q, p, u)
            rows = []
            states = []
            for qi, pi, ai in zip(q, p, prediction, strict=True):
                chart = chart_at(qi)
                # Only the supervised tangent component may influence the future.
                tangent = chart.project(qi, ai)
                state = chart.integrate(qi, pi, tangent, substeps=substeps)
                states.append(state)
                if diagnose:
                    fine = chart.integrate(qi, pi, tangent, substeps=2 * substeps)
                    rows.append({
                        "tangent_acceleration_rms": state.tangent_acceleration.square().mean().sqrt().item(),
                        "normal_acceleration_rms": state.normal_acceleration.square().mean().sqrt().item(),
                        "chart_reconstruction_rms": (chart.retract(chart.coordinates(qi)) - qi).square().mean().sqrt().item(),
                        "velocity_removed_rms": (chart.project(qi, pi) - pi).square().mean().sqrt().item(),
                        "dt_halving_rms": (fine.position - state.position).square().mean().sqrt().item(),
                    })
            q, p = (torch.stack([getattr(state, key) for state in states]) for key in ("position", "velocity"))
            yield q, p, rows


def acceleration_loss(model, q, actions, causal_velocity, chart_at):
    """Teacher anchors use only their four-frame history; centered SG is a label only."""
    accelerations = sg_acceleration(q)
    time = range(3, q.shape[1] - 3)
    p = torch.stack([causal_velocity(q[:, t-3:t+1].float(), 1.0) for t in time], 1)
    z = q[:, 3:-3]
    action = model.action_encoder(actions[:, 3:-3])
    pred = model.predictor(z.flatten(0, 1), p.flatten(0, 1), action.flatten(0, 1))
    target = accelerations[:, 1:-1].flatten(0, 1)
    losses = []
    for qi, error in zip(z.flatten(0, 1), pred - target, strict=True):
        chart = chart_at(qi)
        # Linearity gives P(A_pred) - P(A_target) without a second projection.
        losses.append(chart.project(qi, error).square().mean())
    return torch.stack(losses).mean()
