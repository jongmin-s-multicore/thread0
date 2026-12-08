"""K6 projector arms: evaluation of one checkpoint (design results/lab/design/20261203_k6_projector/design.md 4, 12; Coder 2026-12-03). le-wm env.
eval_k6.py (passed) runs unchanged; only eval_k6.K.build_model is replaced for this process by kp_models.build(<kp_arm of the run's config.json>), so
load_run builds the arm's model and loads its state dict strictly, and the real q = model.projector(standardized stored feature) (k6_common.Features.q_embed):
for NP the projector is Identity, so q is the standardized token mean (V-np). The files are eval_k6's (eval_<tag>.npz, .json, _cf.npz, _cf.json) and
eval_<tag>_kp.json (kp_arm, the GPU name, the sha256 of the kp files).

  python -I results/k6_projector/kp_eval.py <run dir> <weights .pt> <out dir> [eval_k6 options: --tag, --fit-videos, --max-eval, --device, ...]
"""
import json
import socket
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kp_models as KM  # noqa: E402
import kp_train as KT  # noqa: E402

K, C = KM.K, KM.C
import eval_k6 as EV  # noqa: E402


def main(argv=None):
    import torch
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) < 3 or argv[0].startswith("-"):
        print(__doc__)
        return 2
    run, weights, out = argv[0], argv[1], argv[2]
    cfg = json.loads((Path(run) / "config.json").read_text())
    arm = cfg.get("kp_arm")
    if arm not in KM.ARMS:
        raise SystemExit(f"{run}: not a K6 projector run (kp_arm {arm!r})")
    tag = next((argv[i + 1] for i, x in enumerate(argv) if x == "--tag"), "") or Path(weights).stem
    kp_json = Path(out) / f"eval_{tag}_kp.json"
    for f in (kp_json, Path(out) / f"eval_{tag}.npz"):
        if f.exists():
            raise SystemExit(f"{f} exists: never overwritten")

    def build_model(arm_b, seed=None, **kw):
        assert arm_b == "B"
        return KM.build(arm, seed=seed)
    EV.K = KT.view(K, build_model=build_model)
    try:
        rc = EV.main(argv)
    finally:
        EV.K = K
    dev = next((argv[i + 1] for i, x in enumerate(argv) if x == "--device"), "cuda")
    meta = {"kp_arm": arm, "seed": cfg["seed"], "weights": str(Path(weights).resolve()), "weights_sha256": C.sha256_of(weights, 16), "host": socket.gethostname(),
            "gpu": torch.cuda.get_device_name(torch.device(dev)) if dev.startswith("cuda") else "cpu", "torch": torch.__version__,
            "code_sha256": {f: C.sha256_of(HERE / f, 16) for f in ("kp_models.py", "kp_train.py", "kp_eval.py")}}
    K.write_json(kp_json, meta)
    return rc


if __name__ == "__main__":
    sys.exit(main())
