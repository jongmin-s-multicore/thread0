"""K6 projector arms: training (design results/lab/design/20261203_k6_projector/design.md 3, 10; Coder 2026-12-03). le-wm env.
train_k6.py (passed) runs unchanged; only the names it reads are replaced for this process:
  train_k6.K.build_model -> kp_models.build(arm, seed)   (the --arm B of train_k6 is fixed; the five arms differ only here)
  train_k6.C.lehami_loss -> lh_common.lehami_loss with sigreg_weight = kp_models.SIGREG[arm] (0.25 or 0)
  torch.optim.AdamW      -> the same class; the call records which projector parameters are in the optimizer (none may be for RP: it stops)
  (the names are set back after train_k6.main returns)
  train_k6.K.write_json  -> adds to config.json: kp_arm, optimizer_check, sigreg_weight_used, latent_q, projector_built_sha256, parameters_total, frozen projector parameter ids
                            check (none of them in the optimizer), recipe_vs_k6_meanB (k6_common.recipe_diff against train_runs/lehami_phyworld/k6_mean_armB_s<seed>),
                            code_sha256 of the kp files
So the recipe is K6 mean-B's: --input patchmean, zero action, AdamW 5e-5 / 1e-3, warmup 611 then cosine, 61,170 steps, batch 32 x clip 14, grad clip 1.0,
bf16 autocast, the clip split and StepBatchSampler of the seed (the batch order does not depend on the arm).
After training (TRAIN_DONE) the wrapper writes kp_done.json: for each saved weights file the projector state sha256, all finite, and for RP whether the
projector state dict is bit-equal to the one at step 0 (V-frozen).

  python -I results/k6_projector/kp_train.py --kp-arm REF|NP|NS|RP|LP --seed 0|1 [train_k6 options: --device, --resume, --bench N --bench-out F, ...]
Run folder (default): train_runs/k6_projector/kp_<arm>_s<seed>. A folder with a config.json is never overwritten (train_k6's rule).
"""
import argparse
import json
import sys
import types
from functools import partial
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kp_models as KM  # noqa: E402

K, C = KM.K, KM.C
import train_k6 as T6  # noqa: E402

TRAIN_RUNS = C.ROOT / "train_runs" / "k6_projector"
CODE = ("kp_models.py", "kp_train.py")


def run_name(arm, seed):
    return f"kp_{arm}_s{seed}"


def view(mod, **over):
    """a module stand-in: the given names replaced, every other name read from the module"""
    class _V(types.ModuleType):
        def __getattr__(self, k):
            return getattr(mod, k)
    m = _V(f"{mod.__name__}_kp")
    m.__dict__.update(over)
    return m


def sha16(p):
    return C.sha256_of(p, 16)


def k6_meanB_config(seed):
    p = C.TRAIN_RUNS / f"k6_mean_armB_s{seed}" / "config.json"
    return p, (json.loads(p.read_text()) if p.exists() else None)


class Hooks:
    def __init__(self, arm, seed):
        self.arm, self.seed, self.model, self.opt_check = arm, seed, None, {}

    def build_model(self, arm_b, seed=None, **kw):
        assert arm_b == "B", "train_k6 is run with --arm B"
        self.model = KM.build(self.arm, seed=seed)
        return self.model

    def write_json(self, path, obj):
        import torch
        if Path(path).name == "config.json" and isinstance(obj, dict) and obj.get("k6"):
            m = self.model
            obj = dict(obj)
            obj["kp_arm"] = self.arm
            obj["sigreg_weight_used"] = KM.SIGREG[self.arm]
            obj["latent_q"] = KM.latent_of(self.arm)
            obj["projector_built_sha256"] = m.projector_built_sha256
            obj["parameters_total"] = KM.parameters_total(m)
            obj["rp_bn"] = KM.RP_BN if self.arm == "RP" else None
            obj["act_emb_dim"] = int(m.action_encoder.embed[-1].out_features)
            obj["frozen_projector_parameters"] = sum(p.numel() for p in torch.nn.Module.parameters(m.projector) if not p.requires_grad)
            obj["optimizer_check"] = dict(self.opt_check)
            kp, kc = k6_meanB_config(self.seed)
            obj["recipe_vs_k6_meanB"] = {"k6_config": str(kp), "differences": K.recipe_diff(obj, kc)} if kc else {"k6_config": None}
            obj["code_sha256_kp"] = {f: sha16(HERE / f) for f in CODE}
        return K.write_json(path, obj)


def optimizer_check(model, opt):
    """ids of the projector parameters against every optimizer group (B4)"""
    import torch
    pid = {id(p) for p in torch.nn.Module.parameters(model.projector)}
    in_opt = {id(p) for g in opt.param_groups for p in g["params"]}
    return {"projector_parameters": len(pid), "projector_in_optimizer": len(pid & in_opt), "optimizer_parameters": len(in_opt)}


def done_check(out_dir, arm):
    """kp_done.json after TRAIN_DONE: projector sha per weights file, finite, RP bit-equal to step 0 (V-frozen)"""
    import torch
    cfg = json.loads((out_dir / "config.json").read_text())
    init = KM.build(arm, seed=cfg["seed"]).state_dict()
    rec = {"arm": arm, "weights": {}}
    for f in sorted(out_dir.glob("weights_step*.pt")):
        sd = torch.load(f, map_location="cpu", weights_only=True)
        proj = {k: v for k, v in sd.items() if k.startswith("projector.")}
        rec["weights"][f.name] = {"sha256": C.sha256_of(f, 16), "finite": bool(all(torch.isfinite(v).all() for v in sd.values() if v.is_floating_point())),
                                  "projector_sha256": K.state_sha256({k[len("projector."):]: v for k, v in proj.items()}) if proj else None,
                                  "projector_keys": len(proj)}
        if arm == "RP":
            rec["weights"][f.name]["projector_bit_equal_step0"] = bool(len(proj) > 0 and all(torch.equal(v, init[k]) for k, v in proj.items()))
    if arm == "RP":
        rec["V-frozen"] = bool(rec["weights"] and all(v["projector_bit_equal_step0"] for v in rec["weights"].values()))
    K.write_json(out_dir / "kp_done.json", rec)
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--kp-arm", required=True, choices=KM.ARMS)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--help", "-h", action="store_true")
    a, rest = ap.parse_known_args(argv)
    if a.help:
        print(__doc__)
        return 0
    for bad in ("--input", "--arm"):
        if bad in rest:
            raise SystemExit(f"{bad} is fixed by kp_train.py (patchmean, B)")
    out = Path(a.out) if a.out else TRAIN_RUNS / run_name(a.kp_arm, a.seed)
    h = Hooks(a.kp_arm, a.seed)
    T6.K = view(K, build_model=h.build_model, write_json=h.write_json)
    T6.C = view(C, lehami_loss=partial(C.lehami_loss, sigreg_weight=KM.SIGREG[a.kp_arm]))
    import torch
    real_adamw = torch.optim.AdamW

    def adamw(params, *x, **kw):
        o = real_adamw(params, *x, **kw)
        h.opt_check.update(optimizer_check(h.model, o))
        if h.opt_check["projector_in_optimizer"] and h.model.frozen_projector:
            raise SystemExit("a frozen projector parameter is in the optimizer")
        return o
    torch.optim.AdamW = adamw
    try:
        rc = T6.main(["--input", "patchmean", "--arm", "B", "--seed", str(a.seed), "--out", str(out)] + rest)
    finally:
        torch.optim.AdamW = real_adamw
        T6.K, T6.C = K, C   # train_k6's own names again (one process may call it more than once, as the tests do)
    if (out / "TRAIN_DONE").exists() and "--bench" not in rest:
        done_check(out, a.kp_arm)
    return rc


if __name__ == "__main__":
    sys.exit(main())
