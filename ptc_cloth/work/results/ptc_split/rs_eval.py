"""PT-C recipe split: evaluation of one R-TF or R-TF-q run-checkpoint (design results/lab/design/20261202_ptc_recipe_split/design.md 4, 10; Engineer criteria C6;
Coder 2026-12-02). dino_wm env, GPU of the card kind that trained the run (CPU for tests), cwd thread0-clothsize with repro/env.sh sourced.

lc6p_eval.py (passed, LC6-patch Stage 3 v3) is imported unchanged; its model module becomes a view of rs_models (build with TF and TFQ). Everything else is
lc6p_eval's: the evaluation tokens, the standardization, the actions, lc_eval.forward("lehami") for the rollout (from the real frames 0-3) and the one step (real
k - 4 .. k - 1 -> k), the shared decoder pair, the file layout (z1, z1/copy, roll_mean, one_mean, px/roll, px/one, video tokens), so lc6p_report's functions read it.
For R-TF-q the predictor reads q alone (rs_models.QPredictor): the rollout depends on the real frame 3 only and the one step on the real frame k - 1 only; z1 is in
the standardized 196-token latent (design 10).
usage: python results/ptc_split/rs_eval.py --run train_runs/ptc_split/PTTFQ_s1 --step 61170 [--out FILE] [--device cuda] (lc6p_eval's arguments)
"""
import os
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
sys.path.insert(0, str(ROOT / "results" / "lc6_patch"))
sys.path.insert(0, str(HERE))
import lc6p_eval as EV  # noqa: E402
import rs_models as R  # noqa: E402


def patch():
    v = types.ModuleType("lc6p_models_view")
    v.__dict__.update({k: getattr(EV.M, k) for k in dir(EV.M) if not k.startswith("__")})
    v.build, v.ARMS, v.__file__ = R.build, R.ARMS, EV.M.__file__
    EV.M = v
    return EV


def main(argv=None):
    """lc6p_eval.main with the default output runs/ptc_split/eval/<label>.npz (never LC6-patch's folder); then <out>.code.json with this code's sha256"""
    import json
    argv = list(sys.argv[1:] if argv is None else argv)
    patch()
    run = Path(argv[argv.index("--run") + 1])
    step = int(argv[argv.index("--step") + 1])
    if "--out" not in argv:
        cfg = json.load(open(run / "config.json"))
        argv += ["--out", str(EV.P.ROOT / "runs" / "ptc_split" / "eval" / f"{EV.label_of(cfg, step)}.npz")]
    out = Path(argv[argv.index("--out") + 1])
    out.parent.mkdir(parents=True, exist_ok=True)
    rc = EV.main(argv)
    side = Path(str(out).replace(".npz", ".code.json"))
    if not side.exists():
        side.write_text(json.dumps({"rs_eval.py": EV.P.sha256(__file__), "rs_models.py": EV.P.sha256(R.__file__), "lc6p_eval.py": EV.P.sha256(EV.__file__)}, indent=1))
    return rc


if __name__ == "__main__":
    sys.exit(main())
