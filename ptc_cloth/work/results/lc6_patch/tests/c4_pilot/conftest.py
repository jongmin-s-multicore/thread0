import ast
import importlib.util
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch import nn

LC6 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LC6 / "c4_vendor"))


@pytest.fixture
def native(monkeypatch):
    """Actual pinned FreePredictor/lh_common/SG code, with a tiny tanh core.

    AST extraction follows the existing native-fit test convention; no equation
    is rewritten. Only token dimensions/backbone size shrink for CPU numerics.
    """
    results = LC6.parent
    common = results / "lehami_phyworld" / "lh_common.py"
    models = LC6 / "lc6p_models.py"
    lehami = os.environ.get("C4_SMOKE_LEHAMI")
    if not lehami:
        pytest.skip("set C4_SMOKE_LEHAMI to the pinned LeHami checkout for native loss tests")
    derivative = Path(lehami) / "lehami" / "models" / "lehami" / "derivative.py"
    if not derivative.is_file():
        pytest.fail("C4_SMOKE_LEHAMI does not identify the expected checkout layout")
    spec = importlib.util.spec_from_file_location("_geometry_residual_derivative", derivative)
    d = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(d)
    package = ModuleType("lehami")
    package.__path__ = []
    monkeypatch.setitem(sys.modules, "lehami", package)
    monkeypatch.setitem(sys.modules, "lehami.derivative", d)
    namespace = {"FD_DT": 1., "ANCHOR": 3, "MOMENTUM_WEIGHT": 1., "SIGREG_WEIGHT": 0.25}
    tree = ast.parse(common.read_text())
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef)
             and node.name in ("sg_momentum", "lehami_loss")]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(common), "exec"), namespace)
    model_namespace = {"nn": nn, "torch": torch, "VIS": 2, "ACT_EMB": 1, "DIM": 4}
    nodes = [node for node in ast.parse(models.read_text()).body
             if isinstance(node, ast.ClassDef) and node.name == "FreePredictor"]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(models), "exec"), model_namespace)
    built, free_predictors, loss_calls = [], [], []

    def build(kind, arm, seed):
        assert (kind, arm) == ("PT", "C")
        torch.manual_seed(seed)
        model = nn.Module()
        model.n, model.arm = 1, "C"
        model.action_encoder = nn.Linear(1, 1)
        core = nn.Sequential(nn.Linear(4, 4), nn.Tanh())
        model.predictor = model_namespace["FreePredictor"](1, core)
        model.projector = nn.Identity()
        built.append(model)
        free_predictors.append(model.predictor)
        return model

    def loss(*args, **kwargs):
        loss_calls.append(kwargs)
        return namespace["lehami_loss"](*args, **kwargs)

    rng = torch.random.get_rng_state()
    yield SimpleNamespace(M=SimpleNamespace(build=build), C=SimpleNamespace(lehami_loss=loss),
                          derivative=d, built=built, free_predictors=free_predictors, loss_calls=loss_calls)
    torch.random.set_rng_state(rng)
