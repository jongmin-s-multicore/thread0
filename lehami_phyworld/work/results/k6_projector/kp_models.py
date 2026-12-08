"""K6 projector arms (design results/lab/design/20261203_k6_projector/design.md 3, 10, 12 (4425a6af); Coder 2026-12-03). k6_common.py and lh_common.py (passed) are imported
unchanged; this file only builds the five models.

Build order of every arm (K6's, k6_common.build_model): torch.manual_seed(seed); ViT-tiny built (vit_hf, as there) and dropped; projector MLP(384 -> 2048 -> 96,
  BatchNorm1d); action encoder Embedder(1, 192); predictor. So the projector and action encoder initial weights of a seed are those of K6 (any arm) of the seed.
  REF  K6 mean-B: the projector trained, predictor make_predictor("B") (q 96), SIGReg 0.25
  NS   as REF, SIGReg weight 0
  RP   as REF, the projector frozen after it is built: requires_grad False, kept in eval mode (BatchNorm uses its initial running mean 0 and var 1), so the map
       q = projector(feature) is the same function in training and evaluation and the whole projector state dict stays bit-equal (RP_BN = "eval")
  NP   the projector is built (the random numbers are drawn) and replaced by Identity: q = the standardized token mean (384); predictor = make_predictor's
       HamiltonianPredictor with latent 384 (phase 768) and action_emb_dim 192, so the action encoder Embedder(1, 192) is the one of the other arms
       (ACT_NP = 192; make_predictor would tie it to the phase width 768); SIGReg 0.25 on q (384)
  LP   a trained linear projector nn.Linear(384, 96) (with bias; no hidden layer, no BatchNorm), SIGReg 0.25. K6's projector is built (drawn) and dropped;
       the Linear is drawn after the predictor, so the action encoder and the predictor initial weights of LP are those of REF (design 12.1: "K6 의
       projector 를 만든 뒤 쓰지 않고, 그 뒤에 LP 의 선형 층"; drawing it last keeps 12.5's "다섯 arm 의 action encoder 처음 weight 가 bit 같다")
  (NP0 of the first version is gone: with no trained projector SIGReg has no gradient, design 12)
KPModel = le-wm's JEPA with two changes: parameters() yields only the parameters with requires_grad (so train_k6's AdamW and grad clip never see RP's
  projector), and train() keeps a frozen projector in eval mode. The state dict keys are JEPA's (NP has no projector keys).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "results" / "lehami_phyworld"))
import k6_common as K  # noqa: E402
import lh_common as C  # noqa: E402

ARMS = ("REF", "NP", "NS", "RP", "LP")
SIGREG = {"REF": C.SIGREG_WEIGHT, "NP": C.SIGREG_WEIGHT, "NS": 0.0, "RP": C.SIGREG_WEIGHT, "LP": C.SIGREG_WEIGHT}
NO_PROJ = ("NP",)
RP_BN = "eval"
ACT_NP = 2 * C.LATENT   # 192, the action embedding width of K6


def latent_of(parm):
    return K.DIM if parm in NO_PROJ else C.LATENT


def make_predictor(parm):
    if parm not in NO_PROJ:
        return C.make_predictor("B", C.LATENT)
    from lehami.ham_flow import HamiltonianPredictor
    lat = K.DIM
    return HamiltonianPredictor(embed_dim=2 * lat, latent_dim=lat, action_emb_dim=ACT_NP, even_kinetic="quadratic", **C.HAM_KW)


def _jepa():
    from jepa import JEPA
    return JEPA


def KPModel(*a, **kw):
    """the JEPA subclass (built lazily, le-wm's jepa is on the path only after lh_common is imported)"""
    return _model_class()(*a, **kw)


_CLS = {}


def _model_class():
    if "c" in _CLS:
        return _CLS["c"]
    JEPA = _jepa()

    class _KPModel(JEPA):
        def __init__(self, *, parm, frozen_projector, **kw):
            super().__init__(**kw)
            self.parm, self.frozen_projector = parm, frozen_projector
            if frozen_projector:
                for p in self.projector.parameters():
                    p.requires_grad_(False)
                self.projector.eval()

        def train(self, mode=True):
            super().train(mode)
            if self.frozen_projector:
                self.projector.eval()
            return self

        def parameters(self, recurse=True):
            return (p for p in super().parameters(recurse) if p.requires_grad)

    _CLS["c"] = _KPModel
    return _KPModel


def build(parm, seed=None):
    """the model of an arm; with a seed in K6's order. Attributes: parm, frozen_projector, projector_built_sha256 (K6's projector as built, also for NP, LP)"""
    import torch
    from module import MLP, Embedder
    from stable_pretraining.backbone.utils import vit_hf

    assert parm in ARMS, parm
    if seed is not None:
        torch.manual_seed(seed)
    vit = vit_hf("tiny", patch_size=14, image_size=224, pretrained=False, use_mask_token=False)   # drawn, then dropped (K6's order)
    del vit
    projector = MLP(input_dim=K.DIM, hidden_dim=2048, output_dim=C.LATENT, norm_fn=torch.nn.BatchNorm1d)
    built_sha = K.state_sha256(projector.state_dict())
    action_encoder = Embedder(input_dim=1, emb_dim=2 * C.LATENT)
    predictor = make_predictor(parm)
    if parm in NO_PROJ:
        projector = torch.nn.Identity()
    if parm == "LP":
        projector = torch.nn.Linear(K.DIM, C.LATENT)
    m = KPModel(parm=parm, frozen_projector=parm == "RP", encoder=torch.nn.Identity(), predictor=predictor, action_encoder=action_encoder,
                projector=projector, pred_proj=None)
    m.projector_built_sha256 = built_sha
    return m


def parameters_total(model):
    import torch
    return sum(p.numel() for p in torch.nn.Module.parameters(model))
