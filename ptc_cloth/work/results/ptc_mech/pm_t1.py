"""PT-C mechanism, rows T1q1, T1q8, T1p8: force against time evolution (design results/lab/design/20261208_ptc_mechanism/design.md 16.1, 16.3, 16.6, 9e5a33c5
and later; Lab and Designer 2026-12-08; Coder). dino_wm env, GPU (CPU for tests and checks), cwd thread0-clothsize with repro/env.sh sourced.

The 2 x 2 of 16.1 (F2a, the fourth cell, is pm_f2.py's run):
  T1q1  position-only force, 1 step:  the dissipative design's F arm (results/lehami_diss/dh_models.build("PT", "F"): PT-B with f_i(q, u) = Linear(394, 384)(h_i)
        added to both kicks, the Linear 0 at first), one leapfrog step per frame
  T1q8  the same model, m substeps per frame
  T1p8  F2a's model (pm_f2.build("PT", "F2a"): f_i = MLP([h_i, p_i])), m substeps per frame
A substep is PT-B's leapfrog with the time step dt / m (dt = 1): kick 1/2 dt/m, drift dt/m, kick 1/2 dt/m, f made at each kick's own (q, p) (the code of
dh_models.step / pm_f2.step with the step size as an argument). m substeps in a row cross one frame interval; lehami_loss sees only the state at the frame
(the states between substeps enter no loss). With m = 1 a step equals dh_models.step (T1q1's model) and pm_f2.step (F2a's model) bit for bit (V-substep).
m (16.3): T1q8's 500-step bench decides: m = 8 when 61,170 steps take <= 48 hours, else m = 4, else m = 2, else the two substep cells are not run. The chosen m
is written to runs/ptc_mech/t1q8_s0/m.json and both T1q8 and T1p8 (training and evaluation) read it (PM_T1_M overrides, for benches and tests).
Gradient checkpointing (--ckpt): each substep runs under torch.utils.checkpoint (use_reentrant False) in training, so the graph of a substep is made again in
the backward pass instead of being kept; the values are the same (the test trains a few steps with and without it and compares the weights). Used only when
the bench runs out of GPU memory without it.
Training: lc6p_train as C (m4_train.swap: mid4 list; clip 13, self-fed 7 steps, lehami_loss with the q and p terms, 61,170 steps, batch 8, AdamW lr 5e-5,
warm-up then cosine, clip 1.0, fp32, the five checkpoints, NONFINITE stop, --resume). Initial weights: PT-B's of the seed and the head as in its base
(T1q1/T1q8: dh_models' F; T1p8: pm_f2's F2a), so T1q1 and T1q8 (and F2a and T1p8) start from the same weights with the same batch order (V-pair).
config.json adds the row, the substeps m, dt / m, checkpointing and the code sha256.
Commands:
  train   --row R --seed S [--m M] [--ckpt] [--resume]
  bench   --row R [--m M] [--ckpt] --out FILE (lc6p_train.bench: three speeds, peak memory, projected hours)
  info    parameter counts of the three rows; the weights equal their base's (dh_models F, pm_f2 F2a) of the seed
  vsub    V-substep (16.6): on a smooth hand-written H (PT-B form on 2 tokens, float64, the force 0) the errors of m = 1, 2, 4, 8 against m = 256 fall by a factor
          near 4 per halving (second order); with m = 1 a step equals dh_models.step (T1q1) and pm_f2.step (F2a) bit for bit on real weights and a real batch
  vpair   --a RUN --b RUN: V-pair (16.6): the two configs differ only in arm, row, substeps, dt, checkpointing, time and card; the initial weights
          (shared_tensors_sha256) are equal; the first three batches equal
usage (cwd thread0-clothsize, env sourced):
  python results/ptc_mech/pm_t1.py train --row T1q8 --seed 0 [--ckpt] [--resume]
  python results/ptc_mech/pm_t1.py bench --row T1q8 --m 8 --batch 8 --clip 13 --steps 500 --out runs/ptc_mech/t1q8_s0/bench_m8.json
"""
import argparse
import json
import os
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
sys.path.insert(0, str(HERE))
ROWS = ("T1q1", "T1q8", "T1p8")
BASE = {"T1q1": "F", "T1q8": "F", "T1p8": "F2a"}
TRAIN_ROOT = Path(os.environ.get("PM_TRAIN_ROOT") or ROOT / "train_runs" / "ptc_mech")
M_FILE = Path(os.environ.get("PM_T1_M_FILE") or ROOT / "runs" / "ptc_mech" / "t1q8_s0" / "m.json")
_S = {"ckpt": False}


def view(mod, **over):
    v = types.ModuleType(mod.__name__ + "_view")
    v.__dict__.update({k: getattr(mod, k) for k in dir(mod) if not k.startswith("__")})
    v.__dict__.update(over)
    v.__file__ = mod.__file__
    return v


def substeps(row):
    """1 for T1q1; for T1q8 and T1p8 PM_T1_M, else the chosen m of m.json, else 8"""
    if row == "T1q1":
        return 1
    if os.environ.get("PM_T1_M"):
        return int(os.environ["PM_T1_M"])
    if M_FILE.exists():
        return int(json.load(open(M_FILE))["m"])
    return 8


def base_modules():
    """pm_f2's mid4 setup (m4_train.swap) and dh_models"""
    import pm_f2
    torch, nn, M, DM = pm_f2.modules()
    return pm_f2, torch, M, DM


def force_of(pr, H, h, q, p, create_graph):
    """the kick's force: dh_models' F (Linear of h) or pm_f2's F2a (MLP of [h, p])"""
    import pm_f2
    if getattr(pr, "f2_arm", None) == "F2a":
        return pm_f2.force(pr, H, h, q, p, create_graph)
    return pr.force(h).reshape(q.shape)


def substep(pr, q, p, u, dt):
    """one leapfrog substep of size dt: dh_models.step / pm_f2.step's lines with dt as an argument and the row's force"""
    pm_f2, torch, M, DM = base_modules()
    from lehami.ham_flow import _ensure_grad
    flow = pr.flow
    scale = flow._get_p_scale()
    H = flow.H_net
    create_graph = torch.is_grad_enabled()
    device_type = "cuda" if q.is_cuda else "cpu"
    with torch.autocast(device_type=device_type, enabled=False):
        with torch.enable_grad():
            q32 = _ensure_grad(q.float() if q.dtype != torch.float64 else q)
            p32 = _ensure_grad(p.float() if p.dtype != torch.float64 else p)
            u32 = u.float() if u.dtype != torch.float64 else u
            V1, h1 = DM.v_and_core(H, q32, u32)
            (dVdq1,) = torch.autograd.grad(V1.sum(), [q32], create_graph=create_graph, retain_graph=True)
            dVdq1 = dVdq1 - force_of(pr, H, h1, q32, p32, create_graph)
            p_half = p32 - 0.5 * dt * dVdq1
            K1 = H.K(p_half / scale.to(p_half.dtype))
            (dKdp,) = torch.autograd.grad(K1.sum(), [p_half], create_graph=create_graph, retain_graph=True)
            q_next = q32 + dt * dKdp
            V2, h2 = DM.v_and_core(H, q_next, u32)
            (dVdq2,) = torch.autograd.grad(V2.sum(), [q_next], create_graph=create_graph, retain_graph=True)
            dVdq2 = dVdq2 - force_of(pr, H, h2, q_next, p_half, create_graph)
            p_next = p_half - 0.5 * dt * dVdq2
    return q_next.to(q.dtype), p_next.to(q.dtype)


def evolve(pr, q, p, u, m, ckpt=False):
    """m substeps of size dt / m across one frame interval (dt = the flow's step, 1)"""
    _, torch, _, _ = base_modules()
    dt = pr.flow._resolve_dt(None, q) / m
    for _ in range(m):
        if ckpt and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint
            q, p = checkpoint(lambda a, b, c: substep(pr, a, b, c, dt), q, p, u, use_reentrant=False)
        else:
            q, p = substep(pr, q, p, u, dt)
    return q, p


def predictor_class():
    pm_f2, torch, M, DM = base_modules()
    if "T1P" not in _S:
        class T1Predictor(M.HamPredictor):
            """PT-B's predictor with the row's force and m substeps per frame (the class of a built HamPredictor is swapped to this one)"""

            def forward(self, x, c, h=None):
                B, T, D = x.shape
                d = self.n * M.VIS
                xf, cf = x.reshape(B * T, D), c.reshape(B * T, -1)
                q, p = evolve(self, xf[:, :d], xf[:, d:], cf, self.t1_m, _S["ckpt"])
                return torch.cat([q, p], -1).reshape(B, T, D)
        _S["T1P"] = T1Predictor
    return _S["T1P"]


def build(kind, arm, seed, M0=None):
    pm_f2, torch, M, DM = base_modules()
    if arm not in ROWS:
        return (M0 or M).build(kind, arm, seed)
    assert kind == "PT", "T1 rows are PT rows"
    m = DM.build("PT", "F", seed) if BASE[arm] == "F" else pm_f2.build("PT", "F2a", seed, M0)
    pr = m.predictor
    pr.__class__ = predictor_class()
    pr.t1_m = substeps(arm)
    m.t1_row = arm
    return m


def setup(ckpt=False):
    """pm_f2.setup (mid4 swap, F2a and F2b), then lc6p_train's model module gains T1q1, T1q8, T1p8; config.json records the row, m, dt and checkpointing"""
    _S["ckpt"] = bool(ckpt)
    if "setup" in _S:
        return _S["P"], _S["LT"]
    import pm_f2
    P, LT = pm_f2.setup()
    M0 = LT.M
    LT.M = view(M0, build=lambda kind, arm, seed: build(kind, arm, seed, M0), ARMS=tuple(M0.ARMS) + ROWS)
    base_write = LT.P.write_json
    DM = base_modules()[3]

    def write_json(path, obj):
        if Path(path).name == "config.json" and isinstance(obj, dict) and "code_sha256" in obj and obj.get("arm") in ROWS:
            obj = dict(obj)
            r = obj["arm"]
            m = substeps(r)
            obj["code_sha256"] = dict(obj["code_sha256"], **{"pm_t1.py": P.sha256(__file__), "pm_f2.py": P.sha256(pm_f2.__file__),
                                                            "dh_models.py": P.sha256(DM.__file__)})
            obj["row"] = f"{r}: {'position-only force f(q, u)' if BASE[r] == 'F' else 'force f(q, p, u) (F2a)'}, {m} substep(s) per frame, C's recipe, mid4 list"
            obj["substeps"] = m
            obj["substep_dt"] = 1.0 / m
            obj["checkpointing"] = _S["ckpt"]
        return base_write(path, obj)
    LT.P = view(LT.P, write_json=write_json)
    _S.update(setup=True, P=P, LT=LT)
    return P, LT


def train_argv(row, seed, out, resume=False):
    return ["train", "--kind", "PT", "--arm", row, "--seed", str(seed), "--batch", "8", "--clip", "13", "--out", str(out)] + (["--resume"] if resume else [])


def cmd_train(a):
    if a.m:
        os.environ["PM_T1_M"] = str(a.m)
    out = Path(a.out) if a.out else TRAIN_ROOT / f"{a.row}_s{a.seed}"
    if not out.name.endswith(f"_s{a.seed}"):
        raise SystemExit(f"--out {out} must end with _s{a.seed}")
    P, LT = setup(a.ckpt)
    import pm_f2
    rec = out / "mid4_inputs.json"
    if not rec.exists():
        P.write_json(rec, pm_f2.MT.inputs_record())
    elif not a.resume:
        raise SystemExit(f"{rec} exists: use --resume or another --out")
    return LT.main(train_argv(a.row, a.seed, out, a.resume))


def cmd_bench(a):
    if a.m:
        os.environ["PM_T1_M"] = str(a.m)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    P, LT = setup(a.ckpt)
    import torch
    res = LT.bench(a.batch, a.clip, a.steps, torch.device(a.device), a.workers, kind="PT", arm=a.row)
    res.update(bench_of=f"pm_t1.py bench (lc6p_train.bench with arm {a.row})", substeps=substeps(a.row), checkpointing=bool(a.ckpt),
               code_sha256={"pm_t1.py": P.sha256(__file__)})
    P.write_json(out, res)
    print(json.dumps({k: res.get(k) for k in ("arm", "substeps", "checkpointing", "real_step_s", "peak_gib", "projected_hours")}), flush=True)
    return 0


def cmd_info(a):
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    P, LT = setup()
    pm_f2, torch, M, DM = base_modules()
    rec = {"seed": a.seed}
    ok = True
    for r in ROWS:
        m = LT.M.build("PT", r, a.seed)
        b = DM.build("PT", "F", a.seed) if BASE[r] == "F" else pm_f2.build("PT", "F2a", a.seed)
        sm, sb = m.state_dict(), b.state_dict()
        eq = sorted(sm) == sorted(sb) and all(torch.equal(sm[k], sb[k]) for k in sb)
        rec[r] = {"parameters": sum(p.numel() for p in m.parameters()), "base": BASE[r], "weights_equal_base": eq, "substeps": m.predictor.t1_m}
        ok = ok and eq
    rec["passed"] = ok
    P.write_json(out, rec)
    print(f"info: {[(r, rec[r]['parameters'], rec[r]['substeps']) for r in ROWS]}; weights equal base {ok}", flush=True)
    return 0 if ok else 3


def cmd_vsub(a):
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    P, LT = setup()
    pm_f2, torch, M, DM = base_modules()
    from torch import nn
    # (1) convergence on a smooth hand-written H: PT-B form on 2 tokens, float64, no force
    torch.manual_seed(0)
    n = 2
    core = nn.Sequential(nn.Linear(M.DIM, M.DIM), nn.Tanh()).double()
    pr = M.HamPredictor(n, "B", core).double()
    pr.force = nn.Linear(M.DIM, M.VIS).double()
    with torch.no_grad():
        pr.force.weight.zero_()
        pr.force.bias.zero_()
        pr.flow.H_net.head.weight.mul_(0.1)
    q0 = torch.randn(3, n * M.VIS, dtype=torch.float64) * 0.5
    p0 = torch.randn(3, n * M.VIS, dtype=torch.float64) * 0.5
    u0 = torch.randn(3, M.ACT_EMB, dtype=torch.float64)
    with torch.no_grad():
        qr, pr_ = evolve(pr, q0, p0, u0, 256)
        errs = {}
        for m in (1, 2, 4, 8):
            q, p = evolve(pr, q0, p0, u0, m)
            errs[m] = float(torch.sqrt(((q - qr) ** 2).sum() + ((p - pr_) ** 2).sum()))
    ratios = {f"{m}/{2 * m}": errs[m] / errs[2 * m] for m in (1, 2, 4)}
    conv_ok = all(3.0 <= r <= 5.0 for r in ratios.values())
    # (2) m = 1 bit-equal to the base steps on real weights and a real batch
    x, act = pm_f2.real_batch(LT)
    bit = {}
    for r, base in (("T1q1", "F"), ("T1p8", "F2a")):
        os.environ["PM_T1_M"] = "1"
        m_ = LT.M.build("PT", r, 0)
        g = torch.Generator().manual_seed(3)
        with torch.no_grad():
            for k, v in m_.state_dict().items():
                if k.startswith(("predictor.force.", "predictor.f2_mlp.2.")):
                    v.copy_(torch.randn(v.shape, generator=g) * 1e-3)
            xin, e = pm_f2.phase_in(LT, x, act, m_)
            d = 196 * M.VIS
            q, p, uu = xin[:, 0, :d], xin[:, 0, d:], e.reshape(e.shape[0], -1)
            mine = evolve(m_.predictor, q, p, uu, 1)
            if base == "F":
                ref = DM.step(m_.predictor.flow, q, p, uu, None, m_.predictor.force)
            else:
                ref = pm_f2.step(m_.predictor, q, p, uu)
        bit[r] = bool(torch.equal(mine[0], ref[0]) and torch.equal(mine[1], ref[1]))
    os.environ.pop("PM_T1_M", None)
    rec = {"check": "V-substep (design 16.6)", "errors_vs_m256": errs, "ratios": ratios, "second_order": conv_ok, "m1_bit_equal_base_step": bit,
           "rule": "ratios within 3-5 (near 4); m = 1 equals dh_models.step (T1q1) and pm_f2.step (F2a) bit for bit"}
    rec["passed"] = conv_ok and all(bit.values())
    P.write_json(out, rec)
    print(f"V-substep: passed {rec['passed']}; ratios {', '.join(f'{k} {v:.2f}' for k, v in ratios.items())}", flush=True)
    return 0 if rec["passed"] else 3


VPAIR_ALLOWED = {"arm", "row", "substeps", "substep_dt", "checkpointing", "started_utc", "device", "host", "code_sha256", "head", "parameters"}


def cmd_vpair(a):
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    ca, cb = (json.load(open(Path(r) / "config.json")) for r in (a.a, a.b))
    diff = [k for k in sorted(set(ca) | set(cb)) if ca.get(k, "<missing>") != cb.get(k, "<missing>")]
    bad = [k for k in diff if k not in VPAIR_ALLOWED]
    ia, ib = (json.load(open(Path(r) / "mid4_inputs.json")) for r in (a.a, a.b))
    ibad = [k for k in sorted(set(ia) | set(ib)) if ia.get(k) != ib.get(k) and k != "utc"]
    rec = {"check": "V-pair (design 16.6)", "a": str(a.a), "b": str(a.b), "config_keys_differing": diff, "config_keys_not_allowed": bad,
           "shared_tensors_equal": ca.get("shared_tensors_sha256") == cb.get("shared_tensors_sha256"), "seed_equal": ca.get("seed") == cb.get("seed"),
           "parameters": [ca.get("parameters"), cb.get("parameters")], "mid4_inputs_keys_not_allowed": ibad,
           "note": "the batch order follows from the seed and the clip list (lc6p_train's sampler), equal when the seed and mid4_inputs are equal"}
    rec["passed"] = not bad and not ibad and rec["shared_tensors_equal"] and rec["seed_equal"] and ca.get("parameters") == cb.get("parameters")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1))
    print(f"V-pair: passed {rec['passed']}; keys differing {diff}; not allowed {bad + ibad}", flush=True)
    return 0 if rec["passed"] else 3


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    sub = ap.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--row", required=True, choices=ROWS)
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--m", type=int, default=0)
    t.add_argument("--ckpt", action="store_true")
    t.add_argument("--out", default=None)
    t.add_argument("--resume", action="store_true")
    b = sub.add_parser("bench")
    b.add_argument("--row", required=True, choices=ROWS)
    b.add_argument("--m", type=int, default=0)
    b.add_argument("--ckpt", action="store_true")
    b.add_argument("--batch", type=int, default=8)
    b.add_argument("--clip", type=int, default=13, choices=(13, 10))
    b.add_argument("--steps", type=int, default=500)
    b.add_argument("--out", required=True)
    b.add_argument("--device", default="cuda")
    b.add_argument("--workers", type=int, default=6)
    i = sub.add_parser("info")
    i.add_argument("--seed", type=int, default=0)
    i.add_argument("--out", required=True)
    v = sub.add_parser("vsub")
    v.add_argument("--out", required=True)
    pr = sub.add_parser("vpair")
    pr.add_argument("--a", required=True)
    pr.add_argument("--b", required=True)
    pr.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"train": cmd_train, "bench": cmd_bench, "info": cmd_info, "vsub": cmd_vsub, "vpair": cmd_vpair}[a.command](a)


if __name__ == "__main__":
    sys.exit(main())
