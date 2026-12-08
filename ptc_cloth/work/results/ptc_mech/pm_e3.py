"""PT-C mechanism, row E3: PT-C without p, trained as C (design results/lab/design/20261208_ptc_mechanism/design.md 3.2, 7 V-nop, V-one-change, 786b0fe2;
Lab and Designer 2026-12-08; Coder). dino_wm env, GPU (CPU for tests and checks), cwd thread0-clothsize with repro/env.sh sourced.

C = PT-C mid4 (train_runs/cloth_mid4/PTC_s<seed>, m4_train.py = lc6p_train.py on the mid4 list). E3 runs the same trainer the same way with two things swapped in:
  network  rs_models.QModel(196, seed) (recipe split R-TF-q, passed, not changed): [q_i, e(u)] (384 + 10 = 394) -> Linear(394, 394) -> core -> Linear(394, 384)
           = dq_i, q' = q + dq; p is carried through unread. After torch.manual_seed(seed) the action embedding and the core are built in lc6p_models' order, so
           they are bit-equal to C's of the seed (config.json shared_tensors_sha256).
  loss     lh_common.lehami_loss (C's self-fed 7-step loss from the anchor frames 0-3) with momentum_weight 0: loss = pos (the q MSE) + 0 x mom. mom_loss is
           still logged; with p carried through it is the anchor p against the targets and has no gradient.
Everything else is lc6p_train's as in C: the mid4 inputs (m4_train.swap), the clip and batch order of the seed, 61,170 steps, AdamW lr 5e-5 wd 1e-3, warm-up 1 %
then cosine, clip 1.0, fp32, the five checkpoints 53,014 ... 61,170, NONFINITE stop, resume from last.pt. config.json adds the row, the loss and the sha256 of
rs_models.py, m4_train.py and this file; momentum_weight is recorded as 0.
Commands:
  train   lc6p_train train --kind PT --arm E3 --seed S --batch 8 --clip 13 --out train_runs/ptc_mech/E3_s<S> [--resume] (C's command line, the arm and the folder
          changed); <out>/mid4_inputs.json as m4_train.py writes it
  bench   lc6p_train.bench with arm E3 (AGENTS.md 3.4's three speeds and the peak memory; throwaway weights, lc6p_train's seed 12345)
  info    the parameter counts of E3 and C and the sha256 of the shared tensors of both for the seed (CPU, no data)
  vnop    V-nop on one real mid4 batch (CPU): the predictor's input width is 394 and has no p; q' is bit-equal when p is replaced; lehami_loss of E3 equals its
          pos_loss bit for bit, and C's default call on the same model would add mom_loss
  vone    V-one-change: E3's config.json against C's of the seed: only arm, parameters, momentum_weight, code_sha256, row, loss and the keys of the time and
          card (started_utc, device, host) may differ; shared_tensors_sha256 must be equal; mid4_inputs.json equal but utc and the code sha256
usage (cwd thread0-clothsize, env sourced):
  python results/ptc_mech/pm_e3.py train --seed 0 [--resume]
  python results/ptc_mech/pm_e3.py bench --batch 8 --clip 13 --steps 500 --out runs/ptc_mech/e3/bench.json
  CUDA_VISIBLE_DEVICES= python results/ptc_mech/pm_e3.py info --seed 0 --out runs/ptc_mech/e3/info.json
  CUDA_VISIBLE_DEVICES= python results/ptc_mech/pm_e3.py vnop --out runs/ptc_mech/e3/v_nop.json
  CUDA_VISIBLE_DEVICES= python results/ptc_mech/pm_e3.py vone --run train_runs/ptc_mech/E3_s0 --out runs/ptc_mech/e3/v_one.json
"""
import argparse
import json
import os
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
sys.path.insert(0, str(ROOT / "results" / "cloth_mid4"))
import m4_train as MT  # noqa: E402  (passed, SHA256SUMS_m4_stage1; only swap and inputs_record are used)

ARM = "E3"
TRAIN_ROOT = Path(os.environ.get("PM_TRAIN_ROOT") or ROOT / "train_runs" / "ptc_mech")
C_ROOT = Path(os.environ.get("M4_TRAIN_ROOT") or ROOT / "train_runs" / "cloth_mid4")
ALLOWED = {"arm", "parameters", "momentum_weight", "code_sha256", "row", "loss", "started_utc", "device", "host"}
_STATE = {}


def view(mod, **over):
    v = types.ModuleType(mod.__name__ + "_view")
    v.__dict__.update({k: getattr(mod, k) for k in dir(mod) if not k.startswith("__")})
    v.__dict__.update(over)
    v.__file__ = mod.__file__
    return v


def setup():
    """m4_train.swap (mid4 inputs), then lc6p_train's model module gains arm E3 and its loss module sends E3 models to lehami_loss with momentum_weight 0"""
    if _STATE:
        return _STATE["P"], _STATE["LT"], _STATE["R"]
    P, LT = MT.swap()
    sys.path.insert(0, str(ROOT / "results" / "ptc_split"))
    import rs_models as R
    M0, C0 = LT.M, LT.C

    def build(kind, arm, seed):
        if arm != ARM:
            return M0.build(kind, arm, seed)
        assert kind == "PT", "E3 is a PT row"
        m = R.QModel(196, seed)
        m.arm = ARM
        return m

    def loss(model, *a, **k):
        if getattr(model, "arm", None) == ARM:
            k["momentum_weight"] = 0.0
        return C0.lehami_loss(model, *a, **k)
    LT.M = view(M0, build=build, ARMS=tuple(M0.ARMS) + (ARM,))
    LT.C = view(C0, lehami_loss=loss)
    base_write = LT.P.write_json

    def write_json(path, obj):
        if Path(path).name == "config.json" and isinstance(obj, dict) and "code_sha256" in obj and obj.get("arm") == ARM:
            obj = dict(obj)
            obj["code_sha256"] = dict(obj["code_sha256"], **{"rs_models.py": P.sha256(R.__file__), "m4_train.py": P.sha256(MT.__file__),
                                                            "pm_e3.py": P.sha256(__file__)})
            obj["momentum_weight"] = 0.0
            obj["row"] = "E3: PT-C without p (rs_models.QModel), C's self-fed loss, mid4 list"
            obj["loss"] = "lh_common.lehami_loss with momentum_weight 0 (q MSE only)"
        return base_write(path, obj)
    LT.P = view(LT.P, write_json=write_json)
    _STATE.update(P=P, LT=LT, R=R, C0=C0)
    return P, LT, R


def train_argv(seed, out, resume=False):
    """C's line (m4_train_v2.train_argv) with the arm: train --kind PT --arm E3 --seed S --batch 8 --clip 13 --out OUT [--resume]"""
    return ["train", "--kind", "PT", "--arm", ARM, "--seed", str(seed), "--batch", "8", "--clip", "13", "--out", str(out)] + (["--resume"] if resume else [])


def cmd_train(a):
    out = Path(a.out) if a.out else TRAIN_ROOT / f"{ARM}_s{a.seed}"
    if not out.name.endswith(f"_s{a.seed}"):
        raise SystemExit(f"--out {out} must end with _s{a.seed}")
    P, LT, _ = setup()
    rec = out / "mid4_inputs.json"
    if not rec.exists():
        P.write_json(rec, MT.inputs_record())
    elif not a.resume:
        raise SystemExit(f"{rec} exists: use --resume or another --out")
    return LT.main(train_argv(a.seed, out, a.resume))


def cmd_bench(a):
    import torch
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    P, LT, R = setup()
    res = LT.bench(a.batch, a.clip, a.steps, torch.device(a.device), a.workers, kind="PT", arm=ARM)
    res["bench_of"] = "pm_e3.py bench (lc6p_train.bench with arm E3)"
    res["code_sha256"] = {"pm_e3.py": P.sha256(__file__), "rs_models.py": P.sha256(R.__file__), "lc6p_train.py": P.sha256(LT.__file__)}
    P.write_json(out, res)
    print(json.dumps({k: res.get(k) for k in ("kind", "arm", "batch", "clip", "steps")}), flush=True)
    return 0


def cmd_info(a):
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    P, LT, _ = setup()
    rec = {"seed": a.seed}
    for arm in (ARM, "C"):
        m = LT.M.build("PT", arm, a.seed)
        rec[arm] = {"parameters": sum(p.numel() for p in m.parameters()),
                    "shared_tensors_sha256": LT.C.tensors_sha256({k: v.reshape(-1) for k, v in m.shared_state().items()})}
        if arm == ARM:
            rec[arm]["input_linear"] = [m.predictor.inp.in_features, m.predictor.inp.out_features]
            rec[arm]["output_linear"] = [m.predictor.out.in_features, m.predictor.out.out_features]
    rec["shared_equal"] = rec[ARM]["shared_tensors_sha256"] == rec["C"]["shared_tensors_sha256"]
    P.write_json(out, rec)
    print(f"info: parameters E3 {rec[ARM]['parameters']}, C {rec['C']['parameters']}; shared tensors equal {rec['shared_equal']}", flush=True)
    return 0 if rec["shared_equal"] else 3


def cmd_vnop(a):
    import torch
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    P, LT, _ = setup()
    dev = torch.device("cpu")
    ds = LT.Clips(13)
    tr, _ = LT.C.split_clips(len(ds), 0)
    batch = torch.utils.data.default_collate([ds[i] for i in tr[: a.batch]])
    x, act = LT.prepare(batch, dev, LT.Standardize("PT", dev))
    m = LT.M.build("PT", ARM, 0).train()
    d = 196 * 384
    with torch.no_grad():
        q = x[:, 3].reshape(x.shape[0], -1)
        e = m.action_encoder(act[:, 3:4])
        p1 = torch.randn(q.shape, generator=torch.Generator().manual_seed(1))
        p2 = torch.randn(q.shape, generator=torch.Generator().manual_seed(2)) * 10.0
        y1 = m.predictor(torch.cat([q, p1], -1).unsqueeze(1), e, None).squeeze(1)
        y2 = m.predictor(torch.cat([q, p2], -1).unsqueeze(1), e, None).squeeze(1)
        o = LT.C.lehami_loss(m, LT.zero_sigreg, x, act, encode=lambda f: f)                    # the E3 path: momentum_weight 0
        CC = _STATE["C0"]
        o_def = CC.lehami_loss(m, LT.zero_sigreg, x, act, encode=lambda f: f)                  # C's default call (momentum_weight 1) on the same model
    rec = {"check": "V-nop (design 7)", "batch": a.batch, "input_width": m.predictor.inp.in_features, "input_width_is_394": m.predictor.inp.in_features == 384 + 10,
           "q_prime_bit_equal_when_p_replaced": bool(torch.equal(y1[:, :d], y2[:, :d])), "p_carried_through": bool(torch.equal(y2[:, d:], p2)),
           "loss_bit_equal_pos_loss": bool(torch.equal(o["loss"], o["pos_loss"])), "pos_loss_same_as_default_call": bool(torch.equal(o["pos_loss"], o_def["pos_loss"])),
           "default_call_adds_mom": bool(torch.equal(o_def["loss"], o_def["pos_loss"] + CC.MOMENTUM_WEIGHT * o_def["mom_loss"]) and float(o_def["mom_loss"]) > 0),
           "parameters_taking_p": [n for n, p in m.named_parameters() if p.dim() >= 2 and n.endswith("inp.weight") and p.shape[1] != 394]}
    rec["passed"] = all(v for k, v in rec.items() if k not in ("check", "batch", "input_width", "parameters_taking_p")) and not rec["parameters_taking_p"]
    P.write_json(out, rec)
    print(f"V-nop: passed {rec['passed']}", flush=True)
    return 0 if rec["passed"] else 3


def cmd_vone(a):
    run = Path(a.run)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    c = json.load(open(run / "config.json"))
    ref = Path(a.ref) if a.ref else C_ROOT / f"PTC_s{c.get('seed')}"
    for p in (run / "mid4_inputs.json", ref / "config.json", ref / "mid4_inputs.json"):
        if not p.exists():
            print(f"V-one-change: missing {p}", file=sys.stderr)
            return 2
    c0 = json.load(open(ref / "config.json"))
    keys = sorted(set(c) | set(c0))
    diff = [k for k in keys if c.get(k, "<missing>") != c0.get(k, "<missing>")]
    bad = [k for k in diff if k not in ALLOWED]
    i, i0 = json.load(open(run / "mid4_inputs.json")), json.load(open(ref / "mid4_inputs.json"))
    idiff = [k for k in sorted(set(i) | set(i0)) if i.get(k, "<missing>") != i0.get(k, "<missing>")]
    ibad = [k for k in idiff if k not in ("utc", "m4_train_sha256", "lc6p_train_sha256")]
    code_extra = sorted(set(c.get("code_sha256", {})) - set(c0.get("code_sha256", {})))
    code_changed = sorted(k for k in c0.get("code_sha256", {}) if c["code_sha256"].get(k) != c0["code_sha256"][k])
    rec = {"check": "V-one-change (design 7), E3 against C", "run": str(run), "ref": str(ref), "config_keys_differing": diff, "config_keys_not_allowed": bad,
           "allowed": sorted(ALLOWED), "shared_tensors_equal": c.get("shared_tensors_sha256") == c0.get("shared_tensors_sha256"), "seed_equal": c.get("seed") == c0.get("seed"),
           "code_files_added": code_extra, "code_files_changed_from_C": code_changed, "mid4_inputs_keys_differing": idiff, "mid4_inputs_keys_not_allowed": ibad,
           "parameters": {"E3": c.get("parameters"), "C": c0.get("parameters")}}
    rec["passed"] = not bad and not ibad and rec["shared_tensors_equal"] and rec["seed_equal"] and c.get("arm") == ARM and c.get("momentum_weight") == 0.0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1))
    print(f"V-one-change: passed {rec['passed']}; keys differing {diff}; not allowed {bad + ibad}; code files changed from C {code_changed}", flush=True)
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
    v = sub.add_parser("vnop")
    v.add_argument("--batch", type=int, default=2)
    v.add_argument("--out", required=True)
    o = sub.add_parser("vone")
    o.add_argument("--run", required=True)
    o.add_argument("--ref", default=None)
    o.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"train": cmd_train, "bench": cmd_bench, "info": cmd_info, "vnop": cmd_vnop, "vone": cmd_vone}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
