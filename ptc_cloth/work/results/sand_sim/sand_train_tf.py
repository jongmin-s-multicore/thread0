"""sand_sim: the row PT-C-TF, PT-C's network trained with teacher forcing (Lab 2026-12-09, the user's request; design
results/lab/design/20261209_multi_amount 38; Coder0). dino_wm env, GPU (CPU for tests and checks).

The cloth row R1's way (results/ptc_mech/pm_r1.py; recipe split design 2, R-TF): results/ptc_split/rs_train.py and rs_models.py (passed) are run unchanged after
sand_train.swap(row) (the row's cache, token statistics and actions, ACT_IN 15):
  rs_train.patch() points lc6p_train's model module at rs_models and the loss of arm TF at rs_train.tf_loss. For frame k = 4..10 the input is the real frame k - 1
  (q, and p = the causal SG of the real frames k - 4 .. k - 1) and the target is frame k; the terms and weights are PT-C's. Everything else is lc6p_train's as in
  the sand PT-C: clip 13, 61,170 steps, batch 8, AdamW 5e-5 wd 1e-3, warm-up then cosine, clip 1.0, fp32, the five checkpoints. The network is
  lc6p_models.build("PT", "C", seed) itself, so the initial weights and the batch order of a seed are the sand PT-C's.
config.json: arm "TF", split_arm and code_sha256 as rs_train writes them, plus row and the sha256 of this file, sand_train.py and sand_prep.py.
Commands:
  train --row single|multi --kind PT --arm TF --seed S --batch 8 --clip 13 --out DIR [--resume]   (lc6p_train's train arguments; kind PT and arm TF only)
  bench --row R --arm TF --batch 8 --clip 13 --steps 500 --out FILE
  info  --row R --seed S --out FILE     the parameter count; the initial weights equal PT-C's of the seed, every tensor
  vtf   --row R --out FILE              on one real batch of the row's cache and the same weights: the first predictor input of tf_loss equals lehami_loss's (frame 4
                                        from the real frames 0-3); from frame 5 on tf_loss feeds the real frame k - 1 and the causal SG of the real frames k - 4 .. k - 1
                                        while lehami_loss feeds its own prediction; the first step's q and p terms (the first two mse_loss values of each loss) are
                                        bit-equal (V-pair-TF, 38.2)
  vpair --run RUN --ref PTC_RUN --out FILE   RUN against the sand PT-C run of the same row and seed: config.json differs only in arm, split_arm, row, momentum_weight,
                                        code_sha256, the time, device and host; the shared tensors, seed and parameter count are equal; sand_inputs.json is equal but
                                        utc and code_sha256
usage (cwd thread0-clothsize, env sourced; SAND_STORE): python results/sand_sim/sand_train_tf.py <cmd> ...
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sand_prep as SP  # noqa: E402  (paths, sha256)
import sand_train as ST  # noqa: E402

PAIR_ALLOWED = {"arm", "split_arm", "row", "momentum_weight", "code_sha256", "started_utc", "device", "host"}
INPUT_ALLOWED = {"utc", "code_sha256"}
_S = {}


def setup(row):
    """sand_train.swap(row), then rs_train.patch(); config.json also records the row and this package's files -> (P, LT, RT)"""
    if "LT" in _S:
        assert _S["row"] == row
        return _S["P"], _S["LT"], _S["RT"]
    P, LT, M = ST.swap(row)
    sys.path.insert(0, str(SP.ROOT / "results" / "ptc_split"))
    import rs_train as RT
    assert RT.T1 is LT and RT.M0 is M, "rs_train must use the swapped lc6p_train"
    RT.patch()
    base_write = LT.P.write_json

    def write_json(path, obj):
        if Path(path).name == "config.json" and isinstance(obj, dict) and "code_sha256" in obj:
            obj = dict(obj)
            obj["code_sha256"] = dict(obj["code_sha256"], **{"sand_train_tf.py": SP.sha256(__file__), "sand_train.py": SP.sha256(ST.__file__),
                                                            "sand_prep.py": SP.sha256(SP.__file__)})
            obj["row"] = f"PT-C-TF: sand_sim {row}, recipe split's R-TF (teacher forcing)"
        return base_write(path, obj)
    LT.P = RT.view(LT.P, write_json=write_json)
    _S.update(row=row, P=P, LT=LT, RT=RT)
    return P, LT, RT


def value_of(argv, flag):
    return argv[argv.index(flag) + 1] if flag in argv[:-1] else None


def cmd_train(row, argv):
    if value_of(argv, "--kind") != "PT" or value_of(argv, "--arm") != "TF":
        raise SystemExit("this file trains --kind PT --arm TF only")
    if value_of(argv, "--out") is None:
        raise SystemExit("--out is required")
    out = Path(value_of(argv, "--out"))
    P, LT, _ = setup(row)
    rec = out / "sand_inputs.json"
    if not rec.exists():
        P.write_json(rec, ST.inputs_record(row))
    return LT.main(argv)


def fresh(p):
    p = Path(p)
    if p.exists():
        raise SystemExit(f"{p} exists: never overwritten")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def cmd_bench(a):
    import torch
    out = fresh(a.out)
    P, LT, RT = setup(a.row)
    res = LT.bench(a.batch, a.clip, a.steps, torch.device(a.device), a.workers, kind="PT", arm="TF")
    res.update(bench_of="sand_train_tf.py bench (lc6p_train.bench with arm TF)", row=a.row,
               code_sha256={"sand_train_tf.py": SP.sha256(__file__), "rs_train.py": SP.sha256(RT.__file__)})
    P.write_json(out, res)
    print(json.dumps({k: res.get(k) for k in ("row", "arm", "real_step_s", "peak_gib", "projected_hours")}), flush=True)
    return 0


def cmd_info(a):
    import torch
    out = fresh(a.out)
    P, LT, RT = setup(a.row)
    m, ref = LT.M.build("PT", "TF", a.seed), RT.M0.build("PT", "C", a.seed)
    sm, sr = m.state_dict(), ref.state_dict()
    eq = sorted(sm) == sorted(sr) and all(torch.equal(sm[k], sr[k]) for k in sr)
    P.write_json(out, {"row": a.row, "seed": a.seed, "arm": m.arm, "parameters": sum(p.numel() for p in m.parameters()), "weights_equal_PTC": eq, "passed": eq})
    print(f"info: initial weights equal PT-C's of seed {a.seed}: {eq}", flush=True)
    return 0 if eq else 3


def cmd_vtf(a):
    import torch
    out = fresh(a.out)
    P, LT, RT = setup(a.row)
    from lehami.derivative import p_causal_last
    dev = torch.device("cpu")
    ds = LT.Clips(13)
    tr, _ = LT.C.split_clips(len(ds), 0)
    batch = torch.utils.data.default_collate([ds[i] for i in tr[:2]])
    x, act = LT.prepare(batch, dev, LT.Standardize("PT", dev))
    B, T = x.shape[:2]
    z = x.reshape(B, T, -1)
    d = z.shape[-1]
    m = LT.M.build("PT", "TF", 0).train()
    calls, terms = {"tf": [], "self": []}, {"tf": [], "self": []}
    orig = m.predictor.forward
    import torch.nn.functional as F
    mse = F.mse_loss

    def mse_hook(key):
        def f(*args, **kw):
            v = mse(*args, **kw)
            terms[key].append(v.detach().clone())
            return v
        return f

    def hook(key):
        def f(xx, c, h=None):
            calls[key].append(xx.detach().clone())
            return orig(xx, c, h)
        return f
    try:
        with torch.no_grad():
            for key, loss in (("tf", RT.tf_loss), ("self", RT.C0.lehami_loss)):
                m.predictor.forward, F.mse_loss = hook(key), mse_hook(key)
                loss(m, LT.zero_sigreg, x, act, encode=lambda f: f)
    finally:
        m.predictor.forward, F.mse_loss = orig, mse
    real_in = [bool(torch.equal(xx[:, 0, :d], z[:, 3 + i].float()) and torch.equal(xx[:, 0, d:], p_causal_last(z[:, i: i + 4].float(), RT.C0.FD_DT)))
               for i, xx in enumerate(calls["tf"])]
    r = {"check": "V-tf (as design 20261208_ptc_mechanism 27.6)", "row": a.row, "terms": len(calls["tf"]),
         "frame4_input_equal_self_fed": bool(torch.equal(calls["tf"][0], calls["self"][0])), "tf_inputs_real_frames": all(real_in) and len(real_in) == 7,
         "self_fed_inputs_own_prediction_from_frame5": all(not torch.equal(calls["self"][i][:, 0, :d], z[:, 3 + i].float()) for i in range(1, len(calls["self"]))),
         "first_step_terms_equal": len(terms["tf"]) == len(terms["self"]) == 14 and all(bool(torch.equal(terms["tf"][i], terms["self"][i])) for i in (0, 1))}
    r["passed"] = bool(r["frame4_input_equal_self_fed"] and r["tf_inputs_real_frames"] and r["self_fed_inputs_own_prediction_from_frame5"] and r["first_step_terms_equal"]
                       and r["terms"] == 7)
    P.write_json(out, r)
    print(f"V-tf: passed {r['passed']}", flush=True)
    return 0 if r["passed"] else 3


def cmd_vpair(a):
    run, ref = Path(a.run), Path(a.ref)
    out = fresh(a.out)
    for p in (run / "config.json", run / "sand_inputs.json", ref / "config.json", ref / "sand_inputs.json"):
        if not p.exists():
            print(f"V-pair: missing {p}", file=sys.stderr)
            return 2
    c, c0 = json.load(open(run / "config.json")), json.load(open(ref / "config.json"))
    i, i0 = json.load(open(run / "sand_inputs.json")), json.load(open(ref / "sand_inputs.json"))
    diff = [k for k in sorted(set(c) | set(c0)) if c.get(k, "<missing>") != c0.get(k, "<missing>")]
    bad = [k for k in diff if k not in PAIR_ALLOWED]
    ibad = [k for k in sorted(set(i) | set(i0)) if i.get(k) != i0.get(k) and k not in INPUT_ALLOWED]
    rec = {"check": "V-pair (TF against the sand PT-C of the same row and seed)", "run": str(run), "ref": str(ref), "config_keys_differing": diff,
           "config_keys_not_allowed": bad, "sand_inputs_keys_not_allowed": ibad, "arms": [c.get("arm"), c0.get("arm")],
           "shared_tensors_equal": c.get("shared_tensors_sha256") is not None and c.get("shared_tensors_sha256") == c0.get("shared_tensors_sha256")}
    rec["passed"] = bool(not bad and not ibad and rec["shared_tensors_equal"] and rec["arms"] == ["TF", "C"])
    out.write_text(json.dumps(rec, indent=1))
    print(f"V-pair: passed {rec['passed']}; keys differing {diff}; not allowed {bad + ibad}", flush=True)
    return 0 if rec["passed"] else 3


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv[0] if argv else ""
    if cmd == "train":
        if value_of(argv, "--row") not in SP.ROWS:
            raise SystemExit("--row single|multi is required")
        k = argv.index("--row")
        row = argv[k + 1]
        return cmd_train(row, argv[:k] + argv[k + 2:])
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    sub = ap.add_subparsers(dest="command", required=True)
    b = sub.add_parser("bench")
    b.add_argument("--row", required=True, choices=tuple(SP.ROWS))
    b.add_argument("--arm", default="TF", choices=("TF",))
    b.add_argument("--batch", type=int, default=8)
    b.add_argument("--clip", type=int, default=13, choices=(13, 10))
    b.add_argument("--steps", type=int, default=500)
    b.add_argument("--out", required=True)
    b.add_argument("--device", default="cuda")
    b.add_argument("--workers", type=int, default=6)
    i = sub.add_parser("info")
    i.add_argument("--row", required=True, choices=tuple(SP.ROWS))
    i.add_argument("--seed", type=int, required=True)
    i.add_argument("--out", required=True)
    v = sub.add_parser("vtf")
    v.add_argument("--row", required=True, choices=tuple(SP.ROWS))
    v.add_argument("--out", required=True)
    p = sub.add_parser("vpair")
    p.add_argument("--run", required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"bench": cmd_bench, "info": cmd_info, "vtf": cmd_vtf, "vpair": cmd_vpair}[a.command](a)


if __name__ == "__main__":
    sys.exit(main())
