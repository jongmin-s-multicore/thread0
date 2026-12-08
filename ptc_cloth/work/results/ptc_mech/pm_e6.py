"""PT-C mechanism, row E6: M with a delta output (design results/lab/design/20261208_ptc_mechanism/design.md 3.2, 6.1, 7 V-delta, V-one-change, 9e5a33c5;
Lab and Designer 2026-12-08; Coder). dino_wm env, GPU (CPU for tests and checks), cwd thread0-clothsize with repro/env.sh sourced.

M = DINO-WM's ViT predictor trained the PT-C way (cloth mid4 follow-up, version 2: m4_mmodel_v2.py, m4_mtrain_v2.py, passed, not changed;
train_runs/cloth_mid4/M_s<seed>). E6 is M with one change, the output:
  M   (vis', prop') = predictor(z)[:384], [384:394],               z = [vis (384), proprio_encoder(0) (10), action embedding (10)] per token
  E6  out = z + head(predictor(z)), (vis', prop') = out[:384], out[384:394]
head = Linear(404, 404), weight and bias 0 at first: the delta form of the October output study (thread0-predfno/models/pred_variants.py DeltaPredictor,
x + head(vit(x)) with a zero head). After torch.manual_seed(seed) MModel builds the proprio encoder, the action encoder and the predictor in its order; the head
is made after them, so everything but the head is bit-equal to M's of the seed (shared_state leaves the head out; config.json shared_tensors_sha256 equals M's).
The step works in M's space (tokens standardized with the mid4 statistics). The rest is M version 2's: every step's proprio input is proprio_encoder(0), the
predicted proprio channels are dropped, only the visual channels are fed back; m4_mmodel_v2.m_loss (7 self-fed steps from the real frame 3, visual MSE);
lc6p_train's recipe (mid4 list, clip 13, batch 8, 61,170 steps, AdamW lr 5e-5 wd 1e-3, warm-up then cosine, clip 1.0, fp32, the five checkpoints, NONFINITE
stop, resume). m4_mmodel_v2.run_batch evaluates E6 unchanged (it calls model.step).
Commands:
  train   lc6p_train train --kind PT --arm E6 --seed S --batch 8 --clip 13 --out train_runs/ptc_mech/E6_s<S> [--resume]; before it <out>/mid4_inputs.json and
          <out>/e6_inputs.json (parameters, code sha256, the clip numbers of the first three batches)
  bench   lc6p_train.bench with arm E6
  info    parameter counts of E6 and M; the shared tensors of E6 and M (seed) equal
  vdelta  V-delta (CPU, a real mid4 batch): E6's output equals z + head(predictor(z)); with the head 0 the visual output is bit-equal to the input (copy); every
          tensor but the head is bit-equal to M's of the seed; with a random head the output differs from the copy
  vone    V-one-change: E6's config.json against M's of the seed: only arm, parameters, code_sha256, row and the time and card keys may differ; shared tensors
          equal; mid4_inputs.json equal but utc; the first three batches equal M's
usage (cwd thread0-clothsize, env sourced):
  python results/ptc_mech/pm_e6.py train --seed 0 [--resume]
  python results/ptc_mech/pm_e6.py bench --batch 8 --clip 13 --steps 500 --out runs/ptc_mech/e6_s0/bench.json
  CUDA_VISIBLE_DEVICES= python results/ptc_mech/pm_e6.py info --seed 0 --out runs/ptc_mech/e6_s0/info.json
  CUDA_VISIBLE_DEVICES= python results/ptc_mech/pm_e6.py vdelta --out runs/ptc_mech/e6_s0/v_delta.json
  CUDA_VISIBLE_DEVICES= python results/ptc_mech/pm_e6.py vone --run train_runs/ptc_mech/E6_s0 --out runs/ptc_mech/e6_s0/v_one.json
"""
import argparse
import json
import os
import sys
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
sys.path.insert(0, str(ROOT / "results" / "cloth_mid4"))
import m4_mtrain_v2 as T2  # noqa: E402  (passed, SHA256SUMS_m4_m_v2 44b1964a)

ARM = "E6"
T1, MT = T2.T1, T2.MT
TRAIN_ROOT = Path(os.environ.get("PM_TRAIN_ROOT") or ROOT / "train_runs" / "ptc_mech")
M_ROOT = Path(os.environ.get("M4_TRAIN_ROOT") or ROOT / "train_runs" / "cloth_mid4")
ALLOWED = {"arm", "parameters", "code_sha256", "row", "started_utc", "device", "host"}
_S = {}


def view(mod, **over):
    v = types.ModuleType(mod.__name__ + "_view")
    v.__dict__.update({k: getattr(mod, k) for k in dir(mod) if not k.startswith("__")})
    v.__dict__.update(over)
    v.__file__ = mod.__file__
    return v


def emodel_class(MM):
    if "E" in _S:
        return _S["E"]
    import torch
    from torch import nn

    class EModel(MM.MModel):
        """M version 2's module with the delta head; m4_mmodel_v2.m_loss and run_batch use step"""

        def __init__(self, seed=None):
            super().__init__(seed)
            self.delta_head = nn.Linear(MM.V1.DIM, MM.V1.DIM)       # made after M's modules: M's part keeps M's initial weights
            with torch.no_grad():
                self.delta_head.weight.zero_()
                self.delta_head.bias.zero_()

        def shared_state(self):
            """M's tensors (the head left out): equal to M's of the seed at the start"""
            return {k: v for k, v in self.state_dict().items() if not k.startswith("delta_head.")}

        def step(self, vis, a_emb, prop):
            b = vis.shape[0]
            a = a_emb.reshape(b, 1, MM.V1.ACT_EMB).expand(b, MM.NP, MM.V1.ACT_EMB)
            z = torch.cat([vis, prop, a], -1)
            out = z + self.delta_head(self.predictor(z))
            return out[..., :MM.VIS], out[..., MM.VIS:MM.VIS + MM.V1.PROP_EMB]
    _S["E"] = EModel
    return EModel


def setup():
    """m4_mtrain_v2.setup (mid4 inputs; arm M and m_loss for MModel), then arm E6 = EModel (a subclass of MModel, so m_loss v2 trains it)"""
    if "LT" in _S:
        return _S["P"], _S["LT"], _S["MM"]
    P, LT, MM = T2.setup()
    E = emodel_class(MM)
    build0 = LT.M.build

    def build(kind, arm, seed):
        if arm == ARM:
            assert kind == "PT", "E6 is a PT row"
            return E(seed)
        return build0(kind, arm, seed)
    build.m4_patched = True
    LT.M.ARMS = tuple(LT.M.ARMS) + (ARM,)
    LT.M.build = build
    base_write = LT.P.write_json

    def write_json(path, obj):
        if Path(path).name == "config.json" and isinstance(obj, dict) and "code_sha256" in obj and obj.get("arm") == ARM:
            obj = dict(obj)
            obj["code_sha256"] = dict(obj["code_sha256"], **{"m4_mmodel.py": P.sha256(MM.V1.__file__), "m4_mmodel_v2.py": P.sha256(MM.__file__),
                                                            "m4_mtrain_v2.py": P.sha256(T2.__file__), "pm_e6.py": P.sha256(__file__)})
            obj["row"] = "E6: M (version 2) with a delta output z + head(predictor(z)), head 0 at first, C's recipe, mid4 list"
        return base_write(path, obj)
    LT.P = view(LT.P, write_json=write_json)
    _S.update(P=P, LT=LT, MM=MM)
    return P, LT, MM


def train_argv(seed, out, resume=False):
    return ["train", "--kind", "PT", "--arm", ARM, "--seed", str(seed), "--batch", "8", "--clip", "13", "--out", str(out)] + (["--resume"] if resume else [])


def cmd_train(a):
    out = Path(a.out) if a.out else TRAIN_ROOT / f"{ARM}_s{a.seed}"
    if not out.name.endswith(f"_s{a.seed}"):
        raise SystemExit(f"--out {out} must end with _s{a.seed}")
    P, LT, MM = setup()
    if not (out / "mid4_inputs.json").exists():
        P.write_json(out / "mid4_inputs.json", MT.inputs_record())
        m = emodel_class(MM)(a.seed)
        P.write_json(out / "e6_inputs.json", {"row": ARM, "seed": a.seed, "parameters": sum(p.numel() for p in m.parameters()),
                                              "code_sha256": dict(T2.code_record(), **{"pm_e6.py": P.sha256(__file__)}),
                                              "first_batches": T1.first_batches(LT, a.seed), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    elif not a.resume:
        raise SystemExit(f"{out / 'mid4_inputs.json'} exists: use --resume or another --out")
    return LT.main(train_argv(a.seed, out, a.resume))


def cmd_bench(a):
    import torch
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    P, LT, _ = setup()
    res = LT.bench(a.batch, a.clip, a.steps, torch.device(a.device), a.workers, kind="PT", arm=ARM)
    res["bench_of"] = "pm_e6.py bench (lc6p_train.bench with arm E6)"
    res["code_sha256"] = {"pm_e6.py": P.sha256(__file__)}
    P.write_json(out, res)
    print(json.dumps({k: res.get(k) for k in ("arm", "batch", "clip", "steps", "real_step_s", "peak_gib", "projected_hours")}), flush=True)
    return 0


def cmd_info(a):
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    P, LT, MM = setup()
    e, m = LT.M.build("PT", ARM, a.seed), LT.M.build("PT", "M", a.seed)
    sh = lambda x: LT.C.tensors_sha256({k: v.reshape(-1) for k, v in x.shared_state().items()})  # noqa: E731
    rec = {"seed": a.seed, "E6_parameters": sum(p.numel() for p in e.parameters()), "M_parameters": sum(p.numel() for p in m.parameters()),
           "head": [e.delta_head.in_features, e.delta_head.out_features], "shared_equal": sh(e) == sh(m)}
    rec["passed"] = rec["shared_equal"]
    P.write_json(out, rec)
    print(f"info: parameters E6 {rec['E6_parameters']}, M {rec['M_parameters']}; shared tensors equal {rec['shared_equal']}", flush=True)
    return 0 if rec["passed"] else 3


def cmd_vdelta(a):
    import torch
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    P, LT, MM = setup()
    dev = torch.device("cpu")
    ds = LT.Clips(13)
    tr, _ = LT.C.split_clips(len(ds), 0)
    batch = torch.utils.data.default_collate([ds[i] for i in tr[:2]])
    x, act = LT.prepare(batch, dev, LT.Standardize("PT", dev))
    e, m = LT.M.build("PT", ARM, 0), LT.M.build("PT", "M", 0)
    sm, se = m.state_dict(), e.state_dict()
    rest_equal = all(torch.equal(se[k], v) for k, v in sm.items()) and sorted(set(se) - set(sm)) == ["delta_head.bias", "delta_head.weight"]
    with torch.no_grad():
        b = x.shape[0]
        vis = x[:, 3].float()
        a_emb = e.action_encoder(act[:, 3:4])
        prop = e.prop0(b, dev)
        v0, p0 = e.step(vis, a_emb, prop)
        z = torch.cat([vis, prop, a_emb.reshape(b, 1, -1).expand(b, MM.NP, -1)], -1)
        g = torch.Generator().manual_seed(5)
        e.delta_head.weight.copy_(torch.randn(e.delta_head.weight.shape, generator=g) * 1e-3)
        e.delta_head.bias.copy_(torch.randn(e.delta_head.bias.shape, generator=g) * 1e-3)
        v1, _ = e.step(vis, a_emb, prop)
        manual = (z + e.delta_head(e.predictor(z)))[..., :MM.VIS]
        o = MM.m_loss(e, None, x, act, diag=True)
    rec = {"check": "V-delta (design 7)", "head_zero_visual_copy_bit_equal": bool(torch.equal(v0, vis)), "head_zero_proprio_copy_bit_equal": bool(torch.equal(p0, prop)),
           "output_is_z_plus_head_of_predictor": bool(torch.equal(v1, manual)), "random_head_differs_from_copy": bool(not torch.equal(v1, vis)),
           "everything_but_head_equal_M": rest_equal, "m_loss_terms": len(o["terms"]),
           "m_loss_proprio_inputs_equal_proprio_encoder_0": all(bool(torch.equal(p_, o["prop_inputs"][0])) for p_ in o["prop_inputs"])}
    rec["passed"] = all(v for k, v in rec.items() if k not in ("check", "m_loss_terms")) and rec["m_loss_terms"] == 7
    P.write_json(out, rec)
    print(f"V-delta: passed {rec['passed']}", flush=True)
    return 0 if rec["passed"] else 3


def cmd_vone(a):
    run, out = Path(a.run), Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    c = json.load(open(run / "config.json"))
    ref = Path(a.ref) if a.ref else M_ROOT / f"M_s{c.get('seed')}"
    for p in (run / "mid4_inputs.json", run / "e6_inputs.json", ref / "config.json", ref / "mid4_inputs.json", ref / "m_inputs.json"):
        if not p.exists():
            print(f"V-one-change E6: missing {p}", file=sys.stderr)
            return 2
    c0 = json.load(open(ref / "config.json"))
    diff = [k for k in sorted(set(c) | set(c0)) if c.get(k, "<missing>") != c0.get(k, "<missing>")]
    bad = [k for k in diff if k not in ALLOWED]
    i, i0 = json.load(open(run / "mid4_inputs.json")), json.load(open(ref / "mid4_inputs.json"))
    ibad = [k for k in sorted(set(i) | set(i0)) if i.get(k, "<missing>") != i0.get(k, "<missing>") and k not in ("utc", "m4_train_sha256", "lc6p_train_sha256")]
    order = json.load(open(run / "e6_inputs.json"))["first_batches"] == json.load(open(ref / "m_inputs.json"))["first_batches"]
    changed = sorted(k for k in c0.get("code_sha256", {}) if c.get("code_sha256", {}).get(k) != c0["code_sha256"][k])
    rec = {"check": "V-one-change (design 7), E6 against M", "run": str(run), "ref": str(ref), "config_keys_differing": diff, "config_keys_not_allowed": bad,
           "allowed": sorted(ALLOWED), "shared_tensors_equal": c.get("shared_tensors_sha256") == c0.get("shared_tensors_sha256"), "seed_equal": c.get("seed") == c0.get("seed"),
           "first_three_batches_equal": order, "code_files_changed_from_M": changed, "mid4_inputs_keys_not_allowed": ibad,
           "parameters": {"E6": c.get("parameters"), "M": c0.get("parameters")}}
    rec["passed"] = not bad and not ibad and rec["shared_tensors_equal"] and rec["seed_equal"] and order and c.get("arm") == ARM
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1))
    print(f"V-one-change E6: passed {rec['passed']}; keys differing {diff}; not allowed {bad + ibad}", flush=True)
    return 0 if rec["passed"] else 3


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--out", default=None)
    t.add_argument("--resume", action="store_true")
    b = sub.add_parser("bench")
    b.add_argument("--batch", type=int, required=True)
    b.add_argument("--clip", type=int, required=True, choices=(13, 10))
    b.add_argument("--steps", type=int, default=500)
    b.add_argument("--out", required=True)
    b.add_argument("--device", default="cuda")
    b.add_argument("--workers", type=int, default=6)
    i = sub.add_parser("info")
    i.add_argument("--seed", type=int, default=0)
    i.add_argument("--out", required=True)
    d = sub.add_parser("vdelta")
    d.add_argument("--out", required=True)
    o = sub.add_parser("vone")
    o.add_argument("--run", required=True)
    o.add_argument("--ref", default=None)
    o.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"train": cmd_train, "bench": cmd_bench, "info": cmd_info, "vdelta": cmd_vdelta, "vone": cmd_vone}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
