"""PT-C mechanism, rows R1 and R1b: teacher forcing on the mid4 list (design results/lab/design/20261208_ptc_mechanism/design.md 27.1, 27.6, 93670f55;
Lab and Designer 2026-12-08; Coder). dino_wm env, GPU (CPU for tests and checks), cwd thread0-clothsize with repro/env.sh sourced.

  R1   recipe split's R-TF (results/ptc_split/rs_train.py, arm TF: PT-C's network, teacher forcing on (q, p), PT-C's terms and weights) on the mid4 list
  R1b  recipe split's R-TF-q (arm TFQ: rs_models.QModel, the network of E3, teacher forcing, the q MSE) on the mid4 list
rs_train.py and rs_models.py (passed, SHA256SUMS of results/ptc_split) are run unchanged after m4_train.swap (the mid4 cache, statistics and actions):
rs_train.patch() points lc6p_train's model module at rs_models and its loss at rs_train.tf_loss for TF and TFQ; everything else is lc6p_train's as in C
(clip 13, k = 4..10, 61,170 steps, batch 8, AdamW lr 5e-5 wd 1e-3, warm-up then cosine, clip 1.0, fp32, the five checkpoints). Initial weights and batch order
are the seed's: R1's network is bit-equal to C's of the seed (every tensor), R1b's to E3's (rs_models.QModel, every tensor). config.json adds the row and the
sha256 of m4_train.py and this file (rs_train adds its own and rs_models').
Commands:
  train   --row R1|R1b --seed S [--resume]     -> train_runs/ptc_mech/<row>_s<S>; <out>/mid4_inputs.json
  bench   --row R1|R1b --out FILE               (lc6p_train.bench with the arm)
  info    parameter counts; R1's weights equal C's (lc6p_models PT-C) and R1b's equal E3's (pm_e3) of the seed, every tensor
  vtf     V-tf (27.6, recipe split 10.1): on one real mid4 batch and the same weights, the first predictor input of tf_loss equals lehami_loss's (frame 4's term
          from the real frames 0-3), and from frame 5 on tf_loss feeds the real frame k - 1 (and, for TF, the causal SG of the real frames k - 4 .. k - 1)
          while lehami_loss feeds its own prediction; R1b's loss has no p term
  vpair   --run RUN: V-pair (27.6): R1 against C mid4 of the seed, R1b against E3 of the seed: only arm, split_arm, row, loss, momentum_weight, code_sha256 and
          the time and card keys differ; shared tensors equal; mid4_inputs.json equal but utc and the trainer sha
usage (cwd thread0-clothsize, env sourced):
  python results/ptc_mech/pm_r1.py train --row R1 --seed 0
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
sys.path.insert(0, str(HERE))
import m4_train as MT  # noqa: E402

ARM = {"R1": "TF", "R1b": "TFQ"}
TRAIN_ROOT = Path(os.environ.get("PM_TRAIN_ROOT") or ROOT / "train_runs" / "ptc_mech")
PAIR_ALLOWED = {"arm", "split_arm", "row", "loss", "momentum_weight", "code_sha256", "started_utc", "device", "host"}
_S = {}


def view(mod, **over):
    v = types.ModuleType(mod.__name__ + "_view")
    v.__dict__.update({k: getattr(mod, k) for k in dir(mod) if not k.startswith("__")})
    v.__dict__.update(over)
    v.__file__ = mod.__file__
    return v


def setup():
    """m4_train.swap, then rs_train.patch (lc6p_train's model module = rs_models, the loss of TF/TFQ = tf_loss); config.json records the row"""
    if "LT" in _S:
        return _S["P"], _S["LT"], _S["RT"]
    P, LT = MT.swap()
    sys.path.insert(0, str(ROOT / "results" / "ptc_split"))
    import rs_train as RT
    assert RT.T1 is LT, "rs_train must use the swapped lc6p_train"
    RT.patch()
    base_write = LT.P.write_json
    rows_of = {v: k for k, v in ARM.items()}

    def write_json(path, obj):
        if Path(path).name == "config.json" and isinstance(obj, dict) and "code_sha256" in obj and obj.get("arm") in rows_of:
            obj = dict(obj)
            obj["code_sha256"] = dict(obj["code_sha256"], **{"m4_train.py": P.sha256(MT.__file__), "pm_r1.py": P.sha256(__file__)})
            obj["row"] = f"{rows_of[obj['arm']]}: recipe split's {'R-TF' if obj['arm'] == 'TF' else 'R-TF-q'} on the mid4 list (teacher forcing)"
        return base_write(path, obj)
    LT.P = view(LT.P, write_json=write_json)
    _S.update(P=P, LT=LT, RT=RT)
    return P, LT, RT


def train_argv(row, seed, out, resume=False):
    return ["train", "--kind", "PT", "--arm", ARM[row], "--seed", str(seed), "--batch", "8", "--clip", "13", "--out", str(out)] + (["--resume"] if resume else [])


def cmd_train(a):
    out = Path(a.out) if a.out else TRAIN_ROOT / f"{a.row}_s{a.seed}"
    if not out.name.endswith(f"_s{a.seed}"):
        raise SystemExit(f"--out {out} must end with _s{a.seed}")
    P, LT, _ = setup()
    rec = out / "mid4_inputs.json"
    if not rec.exists():
        P.write_json(rec, MT.inputs_record())
    elif not a.resume:
        raise SystemExit(f"{rec} exists: use --resume or another --out")
    return LT.main(train_argv(a.row, a.seed, out, a.resume))


def cmd_bench(a):
    import torch
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    P, LT, RT = setup()
    res = LT.bench(a.batch, a.clip, a.steps, torch.device(a.device), a.workers, kind="PT", arm=ARM[a.row])
    res.update(bench_of=f"pm_r1.py bench (lc6p_train.bench with arm {ARM[a.row]}, mid4)", row=a.row,
               code_sha256={"pm_r1.py": P.sha256(__file__), "rs_train.py": P.sha256(RT.__file__)})
    P.write_json(out, res)
    print(json.dumps({k: res.get(k) for k in ("row", "arm", "real_step_s", "peak_gib", "projected_hours")}), flush=True)
    return 0


def cmd_info(a):
    import torch
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    P, LT, RT = setup()
    rec = {"seed": a.seed}
    pairs = {"R1": RT.M0.build("PT", "C", a.seed), "R1b": RT.R.QModel(196, a.seed)}       # E3's network is rs_models.QModel (pm_e3.build)
    ok = True
    for row, ref in pairs.items():
        m = LT.M.build("PT", ARM[row], a.seed)
        sm, sr = m.state_dict(), ref.state_dict()
        eq = sorted(sm) == sorted(sr) and all(torch.equal(sm[k], sr[k]) for k in sr)
        rec[row] = {"arm": ARM[row], "parameters": sum(p.numel() for p in m.parameters()), "weights_equal": eq, "against": "C (PT-C)" if row == "R1" else "E3 (QModel)"}
        ok = ok and eq
    rec["passed"] = ok
    P.write_json(out, rec)
    print(f"info: R1 {rec['R1']['parameters']}, R1b {rec['R1b']['parameters']}; weights equal C / E3: {ok}", flush=True)
    return 0 if ok else 3


def cmd_vtf(a):
    import torch
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    P, LT, RT = setup()
    from lehami.derivative import p_causal_last
    dev = torch.device("cpu")
    ds = LT.Clips(13)
    tr, _ = LT.C.split_clips(len(ds), 0)
    batch = torch.utils.data.default_collate([ds[i] for i in tr[:2]])
    x, act = LT.prepare(batch, dev, LT.Standardize("PT", dev))
    B, T = x.shape[:2]
    z = x.reshape(B, T, -1)
    d = z.shape[-1]
    rec = {"check": "V-tf (design 27.6, recipe split 10.1)"}
    ok = True
    for row in ("R1", "R1b"):
        m = LT.M.build("PT", ARM[row], 0).train()
        calls = {"tf": [], "self": []}
        orig = m.predictor.forward

        def hook(xx, c, h=None, _key=None):
            calls[_key].append(xx.detach().clone())
            return orig(xx, c, h)
        with torch.no_grad():
            m.predictor.forward = lambda xx, c, h=None: hook(xx, c, h, _key="tf")
            o_tf = RT.tf_loss(m, LT.zero_sigreg, x, act, encode=lambda f: f)
            m.predictor.forward = lambda xx, c, h=None: hook(xx, c, h, _key="self")
            RT.C0.lehami_loss(m, LT.zero_sigreg, x, act, encode=lambda f: f)
            m.predictor.forward = orig
        first_equal = bool(torch.equal(calls["tf"][0], calls["self"][0]))
        real_in = []
        for i, xx in enumerate(calls["tf"]):
            k = 4 + i
            q_ok = bool(torch.equal(xx[:, 0, :d], z[:, k - 1].float()))
            p_ok = True
            if row == "R1":
                p_ok = bool(torch.equal(xx[:, 0, d:], p_causal_last(z[:, k - 4: k].float(), RT.C0.FD_DT)))
            real_in.append(q_ok and p_ok)
        self_own = all(not torch.equal(calls["self"][i][:, 0, :d], z[:, 3 + i].float()) for i in range(1, len(calls["self"])))
        r = {"terms": len(calls["tf"]), "frame4_input_equal_self_fed": first_equal, "tf_inputs_real_frames": all(real_in) and len(real_in) == 7,
             "self_fed_inputs_own_prediction_from_frame5": self_own}
        if row == "R1b":
            r["no_p_term"] = bool(float(o_tf["mom_loss"]) == 0.0 and torch.equal(o_tf["loss"], o_tf["pos_loss"]))
        rec[row] = r
        ok = ok and all(v for k, v in r.items() if k != "terms")
    rec["passed"] = ok
    P.write_json(out, rec)
    print(f"V-tf: passed {ok}", flush=True)
    return 0 if ok else 3


def cmd_vpair(a):
    run = Path(a.run)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    c = json.load(open(run / "config.json"))
    row = {v: k for k, v in ARM.items()}[c["arm"]]
    ref = Path(a.ref) if a.ref else (ROOT / "train_runs" / "cloth_mid4" / f"PTC_s{c['seed']}" if row == "R1" else TRAIN_ROOT / f"E3_s{c['seed']}")
    for p in (run / "mid4_inputs.json", ref / "config.json", ref / "mid4_inputs.json"):
        if not p.exists():
            print(f"V-pair: missing {p}", file=sys.stderr)
            return 2
    c0 = json.load(open(ref / "config.json"))
    diff = [k for k in sorted(set(c) | set(c0)) if c.get(k, "<missing>") != c0.get(k, "<missing>")]
    bad = [k for k in diff if k not in PAIR_ALLOWED]
    i, i0 = json.load(open(run / "mid4_inputs.json")), json.load(open(ref / "mid4_inputs.json"))
    ibad = [k for k in sorted(set(i) | set(i0)) if i.get(k) != i0.get(k) and k not in ("utc", "m4_train_sha256", "lc6p_train_sha256")]
    rec = {"check": "V-pair (design 27.6)", "row": row, "run": str(run), "ref": str(ref), "config_keys_differing": diff, "config_keys_not_allowed": bad,
           "shared_tensors_equal": c.get("shared_tensors_sha256") == c0.get("shared_tensors_sha256"), "seed_equal": c.get("seed") == c0.get("seed"),
           "parameters": [c.get("parameters"), c0.get("parameters")], "mid4_inputs_keys_not_allowed": ibad}
    rec["passed"] = not bad and not ibad and rec["shared_tensors_equal"] and rec["seed_equal"] and c.get("parameters") == c0.get("parameters")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1))
    print(f"V-pair {row}: passed {rec['passed']}; keys differing {diff}; not allowed {bad + ibad}", flush=True)
    return 0 if rec["passed"] else 3


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    sub = ap.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--row", required=True, choices=sorted(ARM))
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--out", default=None)
    t.add_argument("--resume", action="store_true")
    b = sub.add_parser("bench")
    b.add_argument("--row", required=True, choices=sorted(ARM))
    b.add_argument("--batch", type=int, default=8)
    b.add_argument("--clip", type=int, default=13, choices=(13, 10))
    b.add_argument("--steps", type=int, default=500)
    b.add_argument("--out", required=True)
    b.add_argument("--device", default="cuda")
    b.add_argument("--workers", type=int, default=6)
    i = sub.add_parser("info")
    i.add_argument("--seed", type=int, default=0)
    i.add_argument("--out", required=True)
    v = sub.add_parser("vtf")
    v.add_argument("--out", required=True)
    p = sub.add_parser("vpair")
    p.add_argument("--run", required=True)
    p.add_argument("--ref", default=None)
    p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"train": cmd_train, "bench": cmd_bench, "info": cmd_info, "vtf": cmd_vtf, "vpair": cmd_vpair}[a.command](a)


if __name__ == "__main__":
    sys.exit(main())
