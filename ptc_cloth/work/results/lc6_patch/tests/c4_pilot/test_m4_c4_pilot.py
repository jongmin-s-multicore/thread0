"""Standalone runner boundaries; the historical real-data replay is separate."""
import math
from pathlib import Path
import random
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "cloth_mid4"))
import m4_c4_pilot as pilot


def test_original_reference_rejects_one_changed_input_identity(tmp_path, monkeypatch):
    path = tmp_path / "legacy.pt"
    torch.save({"model": {"head": torch.ones(2)}, "updates": 128, "seed": 0}, path)
    with pytest.raises(ValueError, match="Unbound reference"):
        pilot.reference_checkpoint(path, {})
    monkeypatch.setattr(pilot, "PILOT_REFERENCE_SHA256", pilot.digest(path))
    saved, identity = pilot.reference_checkpoint(path, {})
    with pytest.raises(ValueError, match="exact ordered historical"):
        pilot.validate_reference_inputs(saved, identity, {"ordered_episode_tensors_sha256": "changed"}, "cohort")
    pilot.validate_reference_inputs(saved, identity,
                                    {"ordered_episode_tensors_sha256": pilot.PILOT_TENSORS_SHA256}, "cohort")


def test_new_reference_rejects_wrong_schedule_cohort_and_altered_head(tmp_path):
    path = tmp_path / "new.pt"
    state = {"head": torch.tensor([0., 1.])}
    torch.save({"model": state, "updates": 128, "seed": 0, "mode": "C4",
                "schedule": {"first_phase": 16}, "cohort_sha256": "admitted"}, path)
    with pytest.raises(ValueError, match="schedule mismatch"):
        pilot.reference_checkpoint(path, {"first_phase": 17})
    saved, identity = pilot.reference_checkpoint(path, {"first_phase": 16})
    with pytest.raises(ValueError, match="cohort mismatch"):
        pilot.validate_reference_inputs(saved, identity, {}, "other")
    matched = pilot.checkpoint_parity(state, saved)
    assert matched["bitwise_equal"] and matched["compared_tensor_count"] == 1
    changed = pilot.checkpoint_parity({"head": torch.tensor([-0., 1.])}, saved)
    assert not changed["bitwise_equal"] and changed["max_abs_diff"] == 0.
    assert not pilot.checkpoint_parity({"head": torch.tensor([0., 2.])}, saved)["bitwise_equal"]


def test_diagnostic_replay_leaves_all_three_rng_streams_and_optimizer_update_unchanged():
    model = torch.nn.Sequential(torch.nn.Linear(2, 1), torch.nn.Dropout(.2)).train()
    original = {k: v.clone() for k, v in model.state_dict().items()}
    start = random.getstate(), np.random.get_state(), torch.random.get_rng_state()

    def draw_update(diagnose):
        random.setstate(start[0]); np.random.set_state(start[1]); torch.random.set_rng_state(start[2])
        model.load_state_dict(original)
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
        for idx in range(17):
            if diagnose and idx == 16:
                with pilot.evaluation_state(model), torch.no_grad():
                    assert not model.training
                    random.random(); np.random.rand(); torch.rand(5)
                    model(torch.ones(1, 2))
                assert model.training
            x = torch.rand(1, 2) * (random.random() + np.random.rand())
            optimizer.zero_grad(set_to_none=True)
            model(x).square().sum().backward()
            optimizer.step()
        return {k: v.clone() for k, v in model.state_dict().items()}, optimizer

    try:
        off, _ = draw_update(False)
        on, optimizer = draw_update(True)
        assert all(torch.equal(value, on[key]) for key, value in off.items())
        assert all(math.isclose(state["step"].item(), 17) for state in optimizer.state.values())
    finally:
        random.setstate(start[0]); np.random.set_state(start[1]); torch.random.set_rng_state(start[2])


def test_diagnostic_cannot_silently_update_a_model_buffer():
    model = torch.nn.BatchNorm1d(2).train()
    with pytest.raises(RuntimeError, match="mutated a model"):
        with pilot.evaluation_state(model):
            model.running_mean.add_(1)
    assert model.training
