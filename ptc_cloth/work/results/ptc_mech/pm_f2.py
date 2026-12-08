"""PT-C mechanism, rows F2a and F2b: PT-B with a force that depends on the velocity, trained as C (design results/lab/design/20261208_ptc_mechanism/design.md 14.3,
14.6, 9e5a33c5; Lab and Designer 2026-12-08; Coder). dino_wm env, GPU (CPU for tests and checks), cwd thread0-clothsize with repro/env.sh sourced.

The dissipative design's code (results/lehami_diss/dh_models.py, passed, not changed) is the base: v_and_core (V and the V transformer's output tokens h from one
pass) and the leapfrog lines of its step. lc6p_models.py, LeHami's ham_flow.py, lc6p_train.py and m4_train.py are imported unchanged.

Model (PT only): lc6p_models.build("PT", "B", seed) first (every PT-B parameter bit-equal to PT-B's of the seed), then the head, then the predictor's class is
swapped to F2Predictor. The two kicks of PT-B's leapfrog get a force f_i made at the kick's own (q, p):
    p_half = p - 1/2 dt (dV/dq(q) - f(q, p));  q' = q + dt dK/dp(p_half);  p' = p_half - 1/2 dt (dV/dq(q') - f(q', p_half))
(explicit; a velocity-dependent force makes the step non-symplectic). f is per token, 384, and uses h_i, the V transformer's output token i (394) at that q.
  F2a  f_i = MLP([h_i, p_i]): Linear(778, 1024) -> tanh -> Linear(1024, 384); the last Linear's weight and bias are 0 at first (the first Linear has torch's
       default initialisation, drawn after PT-B's parameters).
  F2b  f_i = g_i - Gamma_i[v_i, v_i]; v_i = dK/dp_i at the kick's p (PT-B's quadratic T: the velocity), g_i = Linear(394, 384)(h_i),
       Gamma_i[v, v] = C_i . (W v)^2 with W = Linear(384, 64, no bias) shared by every token, (W v)^2 per component (64), C_i = Linear(394, 384 x 64)(h_i) as a
       384 x 64 matrix. g and C are 0 at first; W has torch's default initialisation (with W = 0 the head would get no gradient), drawn after PT-B's parameters.
With the head at 0, f = 0 and the step equals PT-B's bit for bit (V-reduce-F2).
Training: lc6p_train as C (m4_train.swap: the mid4 list; clip 13, self-fed 7 steps, lh_common.lehami_loss with the q and p terms, 61,170 steps, batch 8, AdamW
lr 5e-5 wd 1e-3 one parameter group, warm-up then cosine, clip 1.0, fp32, the five checkpoints, NONFINITE stop, --resume). config.json adds the row, the
head and the sha256 of dh_models.py, m4_train.py and this file.
Commands:
  train    lc6p_train train --kind PT --arm F2a|F2b --seed S --batch 8 --clip 13 --out train_runs/ptc_mech/<arm>_s<S> [--resume]; <out>/mid4_inputs.json
  bench    lc6p_train.bench with the arm (three speeds, peak memory, projected hours)
  info     parameter counts of F2a, F2b and PT-B for the seed; the PT-B part of each F2 model is bit-equal to PT-B's (every tensor)
  vreduce  V-reduce-F2 (CPU, one real mid4 batch): one step of F2a and F2b with the head at 0 equals PT-B's (same weights) bit for bit, and dh_models.step
           without force; with the head set to random values the step differs
  vgamma   V-gamma (CPU): with random heads, Gamma[2v] = 4 Gamma[v] (relative 1e-6); g does not depend on p (f(q, p1) - f(q, p2) = -(Gamma[v1] - Gamma[v2]))
  vone     the run's config.json against C mid4's of the seed (train_runs/cloth_mid4/PTC_s<S>): only arm, parameters, code_sha256, row, head and the time and card
           keys may differ; the shared tensors (action embedding and core, built first for every arm of a seed) are equal; mid4_inputs.json equal but utc
usage (cwd thread0-clothsize, env sourced):
  python results/ptc_mech/pm_f2.py train --arm F2b --seed 0 [--resume]
  python results/ptc_mech/pm_f2.py bench --arm F2b --batch 8 --clip 13 --steps 200 --out runs/ptc_mech/f2b_s0/bench.json
  CUDA_VISIBLE_DEVICES= python results/ptc_mech/pm_f2.py info --seed 0 --out runs/ptc_mech/f2/info.json
  CUDA_VISIBLE_DEVICES= python results/ptc_mech/pm_f2.py vreduce --out runs/ptc_mech/f2/v_reduce.json
  CUDA_VISIBLE_DEVICES= python results/ptc_mech/pm_f2.py vgamma --out runs/ptc_mech/f2/v_gamma.json
  CUDA_VISIBLE_DEVICES= python results/ptc_mech/pm_f2.py vone --run train_runs/ptc_mech/F2b_s0 --out runs/ptc_mech/f2b_s0/v_one.json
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
import m4_train as MT  # noqa: E402

ARMS2 = ("F2a", "F2b")
RANK = 64
TRAIN_ROOT = Path(os.environ.get("PM_TRAIN_ROOT") or ROOT / "train_runs" / "ptc_mech")
HEAD = {"F2a": "f_i = MLP([h_i, p_i]) 778 -> 1024 (tanh) -> 384, last Linear 0 at first; added to both kicks",
        "F2b": "f_i = g(h_i) - C(h_i) . (W v_i)^2, v = dK/dp, W 64 x 384 shared, g and C 0 at first; added to both kicks"}
_S = {}


def view(mod, **over):
    v = types.ModuleType(mod.__name__ + "_view")
    v.__dict__.update({k: getattr(mod, k) for k in dir(mod) if not k.startswith("__")})
    v.__dict__.update(over)
    v.__file__ = mod.__file__
    return v


def modules():
    """(torch, nn, lc6p_models, dh_models) after the mid4 swap"""
    if "DM" not in _S:
        P, LT = MT.swap()
        sys.path.insert(0, str(ROOT / "results" / "lehami_diss"))
        import dh_models as DM
        import torch
        from torch import nn
        _S.update(P=P, LT=LT, DM=DM, torch=torch, nn=nn, M=LT.M)
    return _S["torch"], _S["nn"], _S["M"], _S["DM"]


def velocity(H, p, create_graph):
    """v = dK/dp at p (B, n 384), PT-B's quadratic T through autograd"""
    torch = _S["torch"]
    (v,) = torch.autograd.grad(H.K(p).sum(), [p], create_graph=create_graph, retain_graph=True)
    return v


def force(pr, H, h, q, p, create_graph):
    """f (B, n 384) at the kick's (q, p); h = the V transformer's output at q (B, n, 394)"""
    torch = _S["torch"]
    B, n = h.shape[0], h.shape[1]
    if pr.f2_arm == "F2a":
        return pr.f2_mlp(torch.cat([h, p.reshape(B, n, -1)], -1)).reshape(q.shape)
    g = pr.f2_g(h)
    return (g - gamma(pr, h, velocity(H, p, create_graph).reshape(B, n, -1))).reshape(q.shape)


def gamma(pr, h, v):
    """Gamma_i[v_i, v_i] = C_i . (W v_i)^2; h (B, n, 394), v (B, n, 384) -> (B, n, 384)"""
    torch = _S["torch"]
    B, n = h.shape[0], h.shape[1]
    Cm = pr.f2_C(h).reshape(B, n, h.shape[-1] - 10, RANK)
    return torch.einsum("bnir,bnr->bni", Cm, pr.f2_W(v).pow(2))


def step(pr, q, p, u):
    """dh_models.step's leapfrog lines (float32, autocast off, create_graph = grad enabled) with f made at each kick's (q, p)"""
    torch, _, _, DM = modules()
    from lehami.ham_flow import _ensure_grad
    flow = pr.flow
    dt = flow._resolve_dt(None, q)
    scale = flow._get_p_scale()
    H = flow.H_net
    create_graph = torch.is_grad_enabled()
    device_type = "cuda" if q.is_cuda else "cpu"
    with torch.autocast(device_type=device_type, enabled=False):
        with torch.enable_grad():
            q32 = _ensure_grad(q.float())
            p32 = _ensure_grad(p.float())
            u32 = u.float()
            V1, h1 = DM.v_and_core(H, q32, u32)
            (dVdq1,) = torch.autograd.grad(V1.sum(), [q32], create_graph=create_graph, retain_graph=True)
            dVdq1 = dVdq1 - force(pr, H, h1, q32, p32 / scale.to(p32.dtype) if False else p32, create_graph)
            p_half = p32 - 0.5 * dt * dVdq1
            K1 = H.K(p_half / scale.to(p_half.dtype))
            (dKdp,) = torch.autograd.grad(K1.sum(), [p_half], create_graph=create_graph, retain_graph=True)
            q_next = q32 + dt * dKdp
            V2, h2 = DM.v_and_core(H, q_next, u32)
            (dVdq2,) = torch.autograd.grad(V2.sum(), [q_next], create_graph=create_graph, retain_graph=True)
            dVdq2 = dVdq2 - force(pr, H, h2, q_next, p_half, create_graph)
            p_next = p_half - 0.5 * dt * dVdq2
    return q_next.to(q.dtype), p_next.to(q.dtype)


def predictor_class():
    _, _, M, _ = modules()
    if "F2P" not in _S:
        class F2Predictor(M.HamPredictor):
            """PT-B's predictor with the F2 force (the class of a built HamPredictor is swapped to this one)"""

            def forward(self, x, c, h=None):
                B, T, D = x.shape
                d = self.n * M.VIS
                xf, cf = x.reshape(B * T, D), c.reshape(B * T, -1)
                q, p = step(self, xf[:, :d], xf[:, d:], cf)
                return _S["torch"].cat([q, p], -1).reshape(B, T, D)
        _S["F2P"] = F2Predictor
    return _S["F2P"]


def build(kind, arm, seed, M0=None):
    torch, nn, M, _ = modules()
    M0 = M0 or M
    if arm not in ARMS2:
        return M0.build(kind, arm, seed)
    assert kind == "PT", "F2 rows are PT rows"
    m = M0.build("PT", "B", seed)
    pr = m.predictor
    pr.__class__ = predictor_class()
    pr.f2_arm = arm
    if arm == "F2a":
        pr.f2_mlp = nn.Sequential(nn.Linear(M.DIM + M.VIS, 1024), nn.Tanh(), nn.Linear(1024, M.VIS))
        with torch.no_grad():
            pr.f2_mlp[2].weight.zero_()
            pr.f2_mlp[2].bias.zero_()
    else:
        pr.f2_g = nn.Linear(M.DIM, M.VIS)
        pr.f2_C = nn.Linear(M.DIM, M.VIS * RANK)
        pr.f2_W = nn.Linear(M.VIS, RANK, bias=False)
        with torch.no_grad():
            for lin in (pr.f2_g, pr.f2_C):
                lin.weight.zero_()
                lin.bias.zero_()
    m.f2_arm = arm                    # m.arm stays "B": lc6p_models.TokenModel.shared_state reads it
    return m


def setup():
    """lc6p_train's model module gains F2a and F2b; config.json records the row"""
    if "setup" in _S:
        return _S["P"], _S["LT"]
    modules()
    P, LT, M0 = _S["P"], _S["LT"], _S["M"]
    LT.M = view(M0, build=lambda kind, arm, seed: build(kind, arm, seed, M0), ARMS=tuple(M0.ARMS) + ARMS2)
    base_write = LT.P.write_json

    def write_json(path, obj):
        if Path(path).name == "config.json" and isinstance(obj, dict) and "code_sha256" in obj and obj.get("arm") in ARMS2:
            obj = dict(obj)
            obj["code_sha256"] = dict(obj["code_sha256"], **{"dh_models.py": P.sha256(_S["DM"].__file__), "m4_train.py": P.sha256(MT.__file__),
                                                            "pm_f2.py": P.sha256(__file__)})
            obj["row"] = f"{obj['arm']}: PT-B with a velocity-dependent force, C's recipe, mid4 list"
            obj["head"] = HEAD[obj["arm"]]
        return base_write(path, obj)
    LT.P = view(LT.P, write_json=write_json)
    _S["setup"] = True
    return P, LT


def train_argv(arm, seed, out, resume=False):
    return ["train", "--kind", "PT", "--arm", arm, "--seed", str(seed), "--batch", "8", "--clip", "13", "--out", str(out)] + (["--resume"] if resume else [])


def cmd_train(a):
    out = Path(a.out) if a.out else TRAIN_ROOT / f"{a.arm}_s{a.seed}"
    if not out.name.endswith(f"_s{a.seed}"):
        raise SystemExit(f"--out {out} must end with _s{a.seed}")
    P, LT = setup()
    rec = out / "mid4_inputs.json"
    if not rec.exists():
        P.write_json(rec, MT.inputs_record())
    elif not a.resume:
        raise SystemExit(f"{rec} exists: use --resume or another --out")
    return LT.main(train_argv(a.arm, a.seed, out, a.resume))


def cmd_bench(a):
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    P, LT = setup()
    torch = _S["torch"]
    res = LT.bench(a.batch, a.clip, a.steps, torch.device(a.device), a.workers, kind="PT", arm=a.arm)
    res["bench_of"] = f"pm_f2.py bench (lc6p_train.bench with arm {a.arm})"
    res["code_sha256"] = {"pm_f2.py": P.sha256(__file__), "dh_models.py": P.sha256(_S["DM"].__file__), "lc6p_train.py": P.sha256(LT.__file__)}
    P.write_json(out, res)
    print(json.dumps({k: res.get(k) for k in ("arm", "batch", "clip", "steps", "real_step_s", "peak_gib", "projected_hours")}), flush=True)
    return 0


def pt_b_equal(m, mb):
    torch = _S["torch"]
    sb = mb.state_dict()
    sm = m.state_dict()
    return all(k in sm and torch.equal(sm[k], v) for k, v in sb.items()), sorted(k for k in sm if k not in sb)


def cmd_info(a):
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    P, LT = setup()
    rec = {"seed": a.seed}
    mb = LT.M.build("PT", "B", a.seed)
    rec["PT-B"] = {"parameters": sum(p.numel() for p in mb.parameters())}
    ok = True
    for arm in ARMS2:
        m = LT.M.build("PT", arm, a.seed)
        eq, added = pt_b_equal(m, mb)
        n_add = sum(v.numel() for k, v in m.state_dict().items() if k in added)
        rec[arm] = {"parameters": sum(p.numel() for p in m.parameters()), "added_parameters": n_add, "added_keys": added, "pt_b_part_bit_equal": eq,
                    "head_zero": all(bool((v == 0).all()) for k, v in m.state_dict().items() if k in added and not k.endswith(("f2_mlp.0.weight", "f2_mlp.0.bias", "f2_W.weight")))}
        ok = ok and eq and rec[arm]["head_zero"]
    rec["passed"] = ok
    P.write_json(out, rec)
    print(f"info: parameters PT-B {rec['PT-B']['parameters']}, F2a {rec['F2a']['parameters']}, F2b {rec['F2b']['parameters']}; PT-B parts equal and heads 0: {ok}", flush=True)
    return 0 if ok else 3


def real_batch(LT, n=2):
    torch = _S["torch"]
    dev = torch.device("cpu")
    ds = LT.Clips(13)
    tr, _ = LT.C.split_clips(len(ds), 0)
    batch = torch.utils.data.default_collate([ds[i] for i in tr[:n]])
    return LT.prepare(batch, dev, LT.Standardize("PT", dev))


def phase_in(LT, x, act, m):
    """the first step's input of lehami_loss: [q = z[:, 3], p = the causal SG anchor] and the action embedding of step 3"""
    torch = _S["torch"]
    B, T = x.shape[:2]
    z = x.reshape(B, T, -1)
    _, p_anchor = LT.C.sg_momentum(z, LT.C.FD_DT, 3)
    return torch.cat([z[:, 3].float(), p_anchor], -1).unsqueeze(1), m.action_encoder(act[:, 3:4])


def cmd_vreduce(a):
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    P, LT = setup()
    torch, _, M, DM = modules()
    x, act = real_batch(LT)
    mb = LT.M.build("PT", "B", 0)
    rec = {"check": "V-reduce-F2 (design 14.6)"}
    ok = True
    for arm in ARMS2:
        m = LT.M.build("PT", arm, 0)
        with torch.no_grad():
            xin, e = phase_in(LT, x, act, m)
            yb = mb.predictor(xin, e, None)
            y = m.predictor(xin, e, None)
            d = 196 * M.VIS
            qd, pd_ = DM.step(mb.predictor.flow, xin[:, 0, :d], xin[:, 0, d:], e.reshape(e.shape[0], -1))
            y_dh = torch.cat([qd, pd_], -1).unsqueeze(1)
            g = torch.Generator().manual_seed(7)
            for k, v in m.state_dict().items():
                if k.startswith("predictor.f2_") and not k.endswith(("f2_mlp.0.weight", "f2_mlp.0.bias", "f2_W.weight")):
                    v.copy_(torch.randn(v.shape, generator=g) * 1e-3)
            y_rand = m.predictor(xin, e, None)
        r = {"step_bit_equal_pt_b": bool(torch.equal(y, yb)), "pt_b_equal_dh_step_without_force": bool(torch.equal(yb, y_dh)),
             "random_head_differs": bool(not torch.equal(y_rand, yb))}
        rec[arm] = r
        ok = ok and all(r.values())
    rec["passed"] = ok
    P.write_json(out, rec)
    print(f"V-reduce-F2: passed {ok}", flush=True)
    return 0 if ok else 3


def cmd_vgamma(a):
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    P, LT = setup()
    torch, _, M, _ = modules()
    m = LT.M.build("PT", "F2b", 0)
    pr, H = m.predictor, m.predictor.flow.H_net
    g = torch.Generator().manual_seed(11)
    with torch.no_grad():
        for lin in (pr.f2_g, pr.f2_C):
            lin.weight.copy_(torch.randn(lin.weight.shape, generator=g) * 1e-2)
            lin.bias.copy_(torch.randn(lin.bias.shape, generator=g) * 1e-2)
    B, n = 2, 196
    q = torch.randn(B, n * M.VIS, generator=g)
    u = torch.randn(B, M.ACT_EMB, generator=g)
    with torch.no_grad():
        _, h = _S["DM"].v_and_core(H, q, u)
        v = torch.randn(B, n, M.VIS, generator=g, dtype=torch.float64).float()
        G1 = gamma(pr, h, v)
        G2 = gamma(pr, h, 2 * v)
        rel = float(((G2 - 4 * G1).abs().max() / G1.abs().max().clamp_min(1e-30)))
    p1 = torch.randn(B, n * M.VIS, generator=g).requires_grad_(True)
    p2 = (torch.randn(B, n * M.VIS, generator=g) * 3).requires_grad_(True)
    f1 = force(pr, H, h, q, p1, False).detach()
    f2 = force(pr, H, h, q, p2, False).detach()
    with torch.no_grad():
        v1 = velocity(H, p1, False).reshape(B, n, -1) if False else None
    v1 = velocity(H, p1, False).reshape(B, n, -1).detach()
    v2 = velocity(H, p2, False).reshape(B, n, -1).detach()
    with torch.no_grad():
        dG = (gamma(pr, h, v1) - gamma(pr, h, v2)).reshape(B, -1)
    rel_p = float(((f1 - f2) + dG).abs().max() / dG.abs().max().clamp_min(1e-30))
    rec = {"check": "V-gamma (design 14.6)", "gamma_2v_vs_4gamma_v_rel": rel, "gamma_quadratic": rel <= 1e-6,
           "f_p_dependence_only_through_gamma_rel": rel_p, "g_independent_of_p": rel_p <= 1e-6, "rank": RANK}
    rec["passed"] = rec["gamma_quadratic"] and rec["g_independent_of_p"]
    P.write_json(out, rec)
    print(f"V-gamma: passed {rec['passed']}", flush=True)
    return 0 if rec["passed"] else 3


ALLOWED = {"arm", "parameters", "code_sha256", "row", "head", "started_utc", "device", "host"}


def cmd_vone(a):
    run, out = Path(a.run), Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    c = json.load(open(run / "config.json"))
    ref = Path(a.ref) if a.ref else ROOT / "train_runs" / "cloth_mid4" / f"PTC_s{c.get('seed')}"
    for p in (run / "mid4_inputs.json", ref / "config.json", ref / "mid4_inputs.json"):
        if not p.exists():
            print(f"V-one-change F2: missing {p}", file=sys.stderr)
            return 2
    c0 = json.load(open(ref / "config.json"))
    diff = [k for k in sorted(set(c) | set(c0)) if c.get(k, "<missing>") != c0.get(k, "<missing>")]
    bad = [k for k in diff if k not in ALLOWED]
    i, i0 = json.load(open(run / "mid4_inputs.json")), json.load(open(ref / "mid4_inputs.json"))
    idiff = [k for k in sorted(set(i) | set(i0)) if i.get(k, "<missing>") != i0.get(k, "<missing>")]
    ibad = [k for k in idiff if k not in ("utc", "m4_train_sha256", "lc6p_train_sha256")]
    changed = sorted(k for k in c0.get("code_sha256", {}) if c.get("code_sha256", {}).get(k) != c0["code_sha256"][k])
    rec = {"check": "V-one-change for F2 (config against C mid4 of the seed)", "run": str(run), "ref": str(ref), "config_keys_differing": diff,
           "config_keys_not_allowed": bad, "allowed": sorted(ALLOWED), "shared_tensors_equal": c.get("shared_tensors_sha256") == c0.get("shared_tensors_sha256"),
           "seed_equal": c.get("seed") == c0.get("seed"), "code_files_changed_from_C": changed, "mid4_inputs_keys_not_allowed": ibad,
           "parameters": {c.get("arm"): c.get("parameters"), "C": c0.get("parameters")}}
    rec["passed"] = not bad and not ibad and rec["shared_tensors_equal"] and rec["seed_equal"] and c.get("arm") in ARMS2
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1))
    print(f"V-one-change F2: passed {rec['passed']}; keys differing {diff}; not allowed {bad + ibad}", flush=True)
    return 0 if rec["passed"] else 3


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--arm", required=True, choices=ARMS2)
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--out", default=None)
    t.add_argument("--resume", action="store_true")
    b = sub.add_parser("bench")
    b.add_argument("--arm", required=True, choices=ARMS2)
    b.add_argument("--batch", type=int, required=True)
    b.add_argument("--clip", type=int, required=True, choices=(13, 10))
    b.add_argument("--steps", type=int, default=200)
    b.add_argument("--out", required=True)
    b.add_argument("--device", default="cuda")
    b.add_argument("--workers", type=int, default=6)
    for name in ("info", "vreduce", "vgamma"):
        s = sub.add_parser(name)
        s.add_argument("--out", required=True)
        if name == "info":
            s.add_argument("--seed", type=int, default=0)
    o = sub.add_parser("vone")
    o.add_argument("--run", required=True)
    o.add_argument("--ref", default=None)
    o.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"train": cmd_train, "bench": cmd_bench, "info": cmd_info, "vreduce": cmd_vreduce, "vgamma": cmd_vgamma, "vone": cmd_vone}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
