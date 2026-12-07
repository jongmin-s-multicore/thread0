"""PT-C recipe split: training and bench of R-TF and R-TF-q (design results/lab/design/20261202_ptc_recipe_split/design.md 2, 3, 7; Engineer criteria C2-C5,
C7, C9; Coder 2026-12-02). dino_wm env, GPU (CPU for tests), cwd thread0-clothsize with repro/env.sh sourced.

lc6p_train.py (passed) is imported unchanged and run with three things swapped in:
  - its model module M becomes a view of rs_models (build and ARMS with TF and TFQ; every other name is lc6p_models')
  - its lh_common module C becomes a view whose lehami_loss sends the TF and TFQ models to tf_loss (A, B, C keep lh_common.lehami_loss); step_fn, validate and
    bench call C.lehami_loss, so the recipe (data, action, batch order of the seed, lr schedule, clip, checkpoints, NONFINITE stop, resume from last.pt) is
    lc6p_train's
  - the config record adds rs_models.py and this file to code_sha256 and the arm's loss
tf_loss (teacher forcing, design 2): z = the standardized tokens (B, T, 196 x 384), p_ref = lh_common.sg_momentum(z)[0] (PT-C's momentum targets). For frame
  k = 4 .. T - 1 - 2 (4..10 with clips of 13, PT-C's n_unroll frames): the input is the real frame k - 1: q = z[:, k - 1] and, for TF, p = the causal SG of the
  real frames k - 4 .. k - 1 (lehami.derivative.p_causal_last in float32, sg_momentum's anchor rule); the action embedding of step k - 1.
  TF: pos = mean_k MSE(q', z[:, k]), mom = mean_k MSE(p', p_ref[:, k]), loss = pos + lh_common.MOMENTUM_WEIGHT mom (PT-C's terms and weights).
  TFQ: loss = pos (q only); mom_loss is logged as 0. sigreg_loss 0 (PT-C's weight 0); std_p and std_q as lehami_loss.
usage: python results/ptc_split/rs_train.py train --kind PT --arm TF --seed 1 --batch 8 --clip 13 [--out DIR] [--resume]     (lc6p_train's train arguments)
       python results/ptc_split/rs_train.py bench --arm TFQ --batch 8 --clip 13 [--steps 100] --out bench.json
"""
import argparse
import json
import os
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
sys.path.insert(0, str(ROOT / "results" / "lc6_patch"))
sys.path.insert(0, str(HERE))
import lc6p_train as T1  # noqa: E402  (lc6p_common, lc6p_models, lh_common, torch)
import rs_models as R  # noqa: E402

torch, C0, M0 = T1.torch, T1.C, T1.M


def tf_loss(model, sigreg, pixels, action, encode=None, momentum_weight=None, **kw):
    """teacher forcing for the TF and TFQ models (see the module text); the same inputs and outputs as lh_common.lehami_loss"""
    import torch.nn.functional as F
    from lehami.derivative import ANCHOR_OFFSET, CENTERED_HALFWIDTH, p_causal_last
    mw = C0.MOMENTUM_WEIGHT if momentum_weight is None else momentum_weight
    B, T = pixels.shape[:2]
    A, HW = ANCHOR_OFFSET, CENTERED_HALFWIDTH
    n_unroll = T - 1 - HW - A
    flat = pixels.reshape(B * T, *pixels.shape[2:])
    enc = encode(flat) if encode is not None else flat
    z = model.projector(enc.reshape(B * T, -1)).view(B, T, -1)
    d = z.shape[-1]
    p_ref, _ = C0.sg_momentum(z)
    q_only = model.arm == "TFQ"
    pos = mom = 0.0
    for step in range(n_unroll):
        k = A + 1 + step
        a = action[:, k - 1: k].to(dtype=torch.float32)
        if a.dim() == 2:
            a = a.unsqueeze(-1)
        with torch.autocast(device_type=z.device.type, enabled=False):
            p_in = p_causal_last(z[:, k - 4: k].float(), C0.FD_DT)
        qp = model.predictor(torch.cat([z[:, k - 1].float(), p_in], -1).unsqueeze(1), model.action_encoder(a), None).squeeze(1)
        pos = pos + F.mse_loss(qp[..., :d], z[:, k])
        if not q_only:
            mom = mom + F.mse_loss(qp[..., d:], p_ref[:, k])
    pos = pos / n_unroll
    mom = (mom / n_unroll) if not q_only else z.new_zeros(())
    sreg = sigreg(z[:, HW: T - HW].transpose(0, 1))
    loss = pos + (0.0 if q_only else mw) * mom
    out = {"loss": loss, "pred_loss": pos + mom, "pos_loss": pos, "mom_loss": mom, "sigreg_loss": sreg}
    with torch.no_grad():
        out["std_p"] = p_ref.detach().float().std()
        out["std_q"] = z.detach().float().std()
    return out


def view(mod, **over):
    v = types.ModuleType(mod.__name__ + "_view")
    v.__dict__.update({k: getattr(mod, k) for k in dir(mod) if not k.startswith("__")})
    v.__dict__.update(over)
    v.__file__ = mod.__file__
    return v


def dispatch_loss(model, *a, **k):
    return tf_loss(model, *a, **k) if getattr(model, "arm", None) in ("TF", "TFQ") else C0.lehami_loss(model, *a, **k)


def patch():
    T1.M = view(M0, build=R.build, ARMS=R.ARMS)
    T1.C = view(C0, lehami_loss=dispatch_loss)
    base_write = T1.P.write_json

    def write_json(path, obj):
        if Path(path).name == "config.json" and isinstance(obj, dict) and "code_sha256" in obj:
            obj = dict(obj)
            obj["code_sha256"] = dict(obj["code_sha256"], **{"rs_models.py": T1.P.sha256(R.__file__), "rs_train.py": T1.P.sha256(__file__)})
            obj["split_arm"] = {"TF": "R-TF: PT-C network, teacher forcing (q, p)", "TFQ": "R-TF-q: q only, teacher forcing, q MSE"}.get(obj.get("arm"), "LC6-patch arm")
        return base_write(path, obj)
    T1.P = view(T1.P, write_json=write_json)
    return T1


def cmd_bench(a):
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    res = T1.bench(a.batch, a.clip, a.steps, torch.device(a.device), a.workers, kind="PT", arm=a.arm)
    res["code_sha256"] = {"rs_train.py": T1.P.sha256(__file__), "rs_models.py": T1.P.sha256(R.__file__), "lc6p_train.py": T1.P.sha256(T1.__file__)}
    T1.P.write_json(out, res)
    print(json.dumps(res), flush=True)
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    patch()
    if argv and argv[0] == "bench":
        ap = argparse.ArgumentParser(allow_abbrev=False)
        ap.add_argument("cmd")
        ap.add_argument("--arm", required=True, choices=("TF", "TFQ", "C"))
        ap.add_argument("--batch", type=int, required=True)
        ap.add_argument("--clip", type=int, required=True, choices=(13, 10))
        ap.add_argument("--steps", type=int, default=100)
        ap.add_argument("--out", required=True)
        ap.add_argument("--device", default="cuda")
        ap.add_argument("--workers", type=int, default=6)
        return cmd_bench(ap.parse_args(argv))
    if argv and argv[0] == "train" and "--out" not in argv:          # the new runs go to train_runs/ptc_split, never into LC6-patch's folder
        kind, arm, seed = (argv[argv.index(f) + 1] for f in ("--kind", "--arm", "--seed"))
        argv += ["--out", str(T1.P.ROOT / "train_runs" / "ptc_split" / f"{kind}{arm}_s{seed}")]
    return T1.main(argv)


if __name__ == "__main__":
    sys.exit(main())
