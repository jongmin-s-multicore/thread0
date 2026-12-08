"""Native LC6-patch adapters for the validated C4 transition.

The native loader, loss (including its target SG), sampler, optimizer, and
checkpoint schedule remain the source of truth. Only the learned state update
and C4's causal observed-prefix initialization differ from native PT-C.
"""
from hashlib import sha256
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from torch import nn


_HERE = Path(__file__).resolve().parent
_VENDOR = _HERE / "c4_vendor"
_PACKAGE = _VENDOR / "scene_physics"
# Native scripts also run with python -I. Load exactly the bundled pilot files,
# never a similarly named module already imported from a study worktree.
for _name, _module in tuple(sys.modules.items()):
    if _name == "scene_physics" or _name.startswith("scene_physics."):
        _spec = getattr(_module, "__spec__", None)
        _origin = getattr(_spec, "origin", None)
        _locations = getattr(_spec, "submodule_search_locations", None)
        _paths = ([_origin] if _origin else []) + list(_locations or ())
        if not _paths or any(not Path(p).resolve().is_relative_to(_PACKAGE) for p in _paths):
            raise ImportError(f"C4 requires the bundled geometry package; {_name} is already loaded elsewhere")
if str(_VENDOR) not in sys.path:
    sys.path.insert(0, str(_VENDOR))

from scene_physics.baselines import ptc_geometry_coupled as _coupled  # noqa: E402
from scene_physics.baselines.ptc_geometry_residual import _RolloutPredictor  # noqa: E402


def source_identity():
    """Stable source fingerprint; independent from the checkout's absolute path."""
    h = sha256()
    paths = [Path(__file__).resolve(), _HERE / "lc6p_c4_bank.py", *sorted(_PACKAGE.rglob("*.py"))]
    for path in paths:
        h.update(path.relative_to(_HERE).as_posix().encode() + b"\0")
        h.update(sha256(path.read_bytes()).digest())
    return h.hexdigest()


def build(native, seed):
    return _coupled.make_model(native, seed)


def open_bank(native, dataset, train_indices, all_val_indices):
    from lc6p_c4_bank import open_bank as load
    return load(native, dataset, train_indices, all_val_indices)


def loss(native, model, x, actions, bank):
    """Compute the unmodified native objective, but consume one C4 step per target.

    The proxy's Identity action encoder intentionally forwards raw packed actions
    to the iterator, which encodes each real control through the native model.
    The native loss remains responsible for all SG targets, normalization, loss
    weights/scaling, and logging keys. No target can enter the C4 rollout.
    """
    from lehami.derivative import p_causal_last

    frames = x.flatten(2)
    predictions = _coupled.rollout(model, bank.chart_at_point, frames[:, :4],
                                    actions[:, 3:frames.shape[1] - 3], p_causal_last)
    proxy = SimpleNamespace(projector=nn.Identity(), action_encoder=nn.Identity(),
                            predictor=_RolloutPredictor(predictions))
    return native.C.lehami_loss(proxy, native.zero_sigreg, x, actions, encode=lambda z: z)


@torch.no_grad()
def predict(model, Z, actions, bank):
    """Native 13-frame eval: same h1–h9 q outputs for open and refreshed-prefix teacher modes."""
    from lehami.derivative import p_causal_last

    rollout = _coupled.rollout
    chart_at = bank.chart_at_point
    future = rollout(model, chart_at, Z[:, :4], actions[:, 3:12], p_causal_last)
    opened = torch.stack([step[0] for step in future], dim=1)
    teacher = [next(rollout(model, chart_at, Z[:, k - 4:k], actions[:, k - 1:k], p_causal_last))[0]
               for k in range(4, 13)]
    return opened, torch.stack(teacher, dim=1)
