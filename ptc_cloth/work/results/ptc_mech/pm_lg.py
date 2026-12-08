"""PT-C mechanism, row LG: a DeLaN-form Lagrangian step on the token state, trained as C (design results/lab/design/20261208_ptc_mechanism/design.md 34, 35,
852c5338 and later; Lab, Designer 2026-12-08; Coder). dino_wm env, GPU (CPU for tests and checks), cwd thread0-clothsize with repro/env.sh sourced.

The dissipative design's dh_models.py (v_and_core: V and the V transformer's output tokens h from one pass) and pm_f2.py (the mid4 setup and the model module of
lc6p_train) are imported unchanged; lc6p_models.py, LeHami's ham_flow.py, lc6p_train.py and m4_train.py too.

State (34.1): q_i (C's standardized token, 384), qd_i = p_i (the causal SG velocity of lehami_loss, as C). L = sum_i 1/2 qd_i^T M_i(q) qd_i - V(q, u).
  V, h        PT-B's V (lc6p_models.build("PT", "B", seed) first: every PT-B parameter bit-equal to PT-B's of the seed; PT-B's kinetic parameters log_s and L_kin
              are built and kept but unused by LG)
  M_i(q)      diag(softplus(d_i)) + U_i U_i^T + 1e-3 I; d_i = Linear(394, 384)(h_i), U_i = Linear(394, 384 r)(h_i) as 384 x r (r = 16, 4 or 0: no U)
  tau_i       g_i(h_i) - gamma . qd_i; g = Linear(394, 384), gamma = softplus(theta) (384, shared by every token); no free function of qd
  q''_i       M_i^-1 (tau_i - dV/dq_i - (Mdot qd)_i + 1/2 d/dq_i sum_j qd_j^T M_j qd_j)    (Euler-Lagrange; el_accel)
              Mdot qd = the derivative of q -> M(q) qd (qd held) in the direction qd: a Jacobian-vector product by the double-backward rule (J^T w by autograd,
              then its derivative in w along qd), every token's q moving together; the second term is the reverse-mode gradient of the scalar; the inverse by
              Woodbury per token (D^-1 - D^-1 U (I_r + U^T D^-1 U)^-1 U^T D^-1)
  step        velocity Verlet, one step per frame interval (dt 1): qd_h = qd + 1/2 dt a(q, qd); q' = q + dt qd_h; qd' = qd_h + 1/2 dt a(q', qd_h) (float32,
              autocast off, create_graph = grad enabled; explicit, as F2's kicks: the acceleration depends on the velocity)
Initial values (34.1): d's bias = ln(e - 1) (softplus 1) and weight 0; g 0; theta with softplus(theta) = 0.01; U's bias 0 and weight U_INIT_SCALE x torch's
  default initialisation (with U = 0 exactly, U U^T has zero gradient in U and U could never move; told to the Designer before any value). At the start M_i is
  (1 + 1e-3) I plus a small U U^T. The added parameters are drawn after every PT-B parameter, in the order d, U, g, theta.
r: PM_LG_R, else runs/ptc_mech/lg_s<S>/r.json ("r"; PM_LG_R_FILE overrides the path), else 16. Training: lc6p_train as C (pm_f2.setup: the mid4 list; clip 13,
  self-fed 7 steps, lehami_loss with the q and p terms, 61,170 steps, batch 8, AdamW lr 5e-5 wd 1e-3, warm-up then cosine, clip 1.0, fp32, five checkpoints,
  NONFINITE stop, --resume). config.json adds the row, r, the mass, tau and integration and the sha256 of pm_lg.py, pm_f2.py and dh_models.py.
Commands:
  train    lc6p_train train --kind PT --arm LG --seed S --batch 8 --clip 13 --out train_runs/ptc_mech/LG_s<S> [--resume]; <out>/mid4_inputs.json
  bench    lc6p_train.bench with arm LG and --r (three speeds, peak memory, projected hours)
  info     parameter counts of LG at r = 16, 4, 0 and PT-B; the PT-B part bit-equal to PT-B's; the initial values
  vreduce  V-reduce-LG (34.1, CPU, one real mid4 batch): with U = 0, d constant (softplus 1), gamma = 0, g = 0, one LG step from (q, qd) equals dh_models.step
           of PT-B with L_kin = (1 + 1e-3)^-1/2 I from (q, p = (1 + 1e-3) qd), qd' = p' / (1 + 1e-3), relative 1e-6
  vel      V-EL (34.5, CPU, float64): el_accel on hand-written two-dimensional Lagrangians against their analytic accelerations, relative 1e-6: (a) M(q) =
           diag(1 + q0^2, 2 + sin q1) + u u^T, u = (0.3 q1, 0.2 q0), quadratic V with a cross term, g(q), gamma; (b) M and V constant / quadratic (Lab)
  vspd     V-spd (34.5): the smallest eigenvalue of every M_i on 100 sample frames (the first 100 training clips of mid4, frame 3 and its action) >= 1e-3,
           for a checkpoint (--run, --step) or the initial model (--init)
  vpair    V-pair-LG (34.5): the run's config against C mid4 seed S's (there is no PT-B run on the mid4 list): only arm, parameters, code_sha256, row, r, mass,
           tau, integration and the time and card keys may differ; the shared tensors equal; mid4_inputs.json equal but utc
usage (cwd thread0-clothsize, env sourced):
  PM_LG_R=16 python results/ptc_mech/pm_lg.py bench --steps 500 --out runs/ptc_mech/lg_s0/bench_r16.json
  python results/ptc_mech/pm_lg.py train --seed 0 [--resume]
  CUDA_VISIBLE_DEVICES= python results/ptc_mech/pm_lg.py {info|vreduce|vel} --out F ;  python results/ptc_mech/pm_lg.py vspd --run DIR --step N --out F
"""
import argparse
import json
import math
import os
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
sys.path.insert(0, str(HERE))
import pm_f2 as F2  # noqa: E402

ROW = "LG"
EPS = 1e-3
GAMMA0 = 0.01
U_INIT_SCALE = 0.01
RS = (16, 4, 0)
TRAIN_ROOT = Path(os.environ.get("PM_TRAIN_ROOT") or ROOT / "train_runs" / "ptc_mech")
_S = {}


def r_of(seed=0):
    if os.environ.get("PM_LG_R") not in (None, ""):
        return int(os.environ["PM_LG_R"])
    f = Path(os.environ.get("PM_LG_R_FILE") or ROOT / "runs" / "ptc_mech" / f"lg_s{seed}" / "r.json")
    if f.exists():
        r = json.load(open(f)).get("r")
        if r is None:
            raise SystemExit(f"{f}: LG was skipped (34.4), no r")
        return int(r)
    return 16


def modules():
    torch, nn, M, DM = F2.modules()
    return torch, nn, M, DM


def mv(D, U, v):
    """M v per token: D (B, n, k), U (B, n, k, r) or None, v (B, n, k)"""
    out = D * v
    if U is not None:
        out = out + (U @ (U.transpose(-1, -2) @ v.unsqueeze(-1))).squeeze(-1)
    return out


def solve(D, U, x):
    """M^-1 x per token by Woodbury"""
    torch = _S.get("torch") or __import__("torch")
    y = x / D
    if U is None or U.shape[-1] == 0:
        return y
    DU = U / D.unsqueeze(-1)
    S = torch.eye(U.shape[-1], dtype=U.dtype, device=U.device) + U.transpose(-1, -2) @ DU
    t = (U.transpose(-1, -2) @ y.unsqueeze(-1))
    return y - (DU @ torch.linalg.solve(S, t)).squeeze(-1)


def el_accel(q, qd, fn, gamma, n, k, create_graph):
    """Euler-Lagrange acceleration (B, n k) at (q, qd); fn(q) -> (V (B,), D (B, n, k), U (B, n, k, r) or None, g (B, n, k) or None) from one pass"""
    import torch
    B = q.shape[0]
    V, D, U, g = fn(q)
    v = qd.reshape(B, n, k)
    Mv = mv(D, U, v)
    E = 0.5 * (v * Mv).sum()
    (gVE,) = torch.autograd.grad(V.sum() - E, [q], create_graph=create_graph, retain_graph=True)
    w = torch.zeros_like(Mv, requires_grad=True)
    (JTw,) = torch.autograd.grad(Mv, [q], grad_outputs=w, create_graph=True, retain_graph=True, allow_unused=True)
    if JTw is None:
        Jv = torch.zeros_like(q)
    else:
        (Jv,) = torch.autograd.grad(JTw, [w], grad_outputs=qd, create_graph=create_graph, retain_graph=True, allow_unused=True)
        Jv = torch.zeros_like(q) if Jv is None else Jv.reshape(q.shape)      # J qd lives in M qd's shape (B, n, k)
    rhs = -(gVE + Jv).reshape(B, n, k)
    if g is not None:
        rhs = rhs + g
    if gamma is not None:
        rhs = rhs - gamma * v
    return solve(D, U, rhs).reshape(q.shape)


def mass(pr, h):
    """D (B, n, 384) = softplus(d) + 1e-3, U (B, n, 384, r) or None"""
    torch = _S["torch"]
    B, n = h.shape[0], h.shape[1]
    D = torch.nn.functional.softplus(pr.lg_d(h)) + EPS
    U = pr.lg_U(h).reshape(B, n, -1, pr.lg_r) if pr.lg_r > 0 else None
    return D, U


def gamma(pr):
    return _S["torch"].nn.functional.softplus(pr.lg_theta)


def step(pr, q, qd, u):
    """one velocity Verlet step of the token Lagrangian (float32, autocast off, create_graph = grad enabled)"""
    torch, _, M, DM = modules()
    from lehami.ham_flow import _ensure_grad
    flow = pr.flow
    dt = flow._resolve_dt(None, q)
    H = flow.H_net
    n, k = H.n, M.VIS
    create_graph = torch.is_grad_enabled()
    device_type = "cuda" if q.is_cuda else "cpu"
    with torch.autocast(device_type=device_type, enabled=False):
        with torch.enable_grad():
            q32 = _ensure_grad(q.float())
            qd32 = _ensure_grad(qd.float())
            u32 = u.float()

            def fn(x):
                V, h = DM.v_and_core(H, x, u32)
                D, U = mass(pr, h)
                return V, D, U, pr.lg_g(h)
            ga = gamma(pr)
            a1 = el_accel(q32, qd32, fn, ga, n, k, create_graph)
            qd_h = qd32 + 0.5 * dt * a1
            q_next = q32 + dt * qd_h
            a2 = el_accel(q_next, qd_h, fn, ga, n, k, create_graph)
            qd_next = qd_h + 0.5 * dt * a2
    return q_next.to(q.dtype), qd_next.to(q.dtype)


def predictor_class():
    _, _, M, _ = modules()
    if "LGP" not in _S:
        class LGPredictor(M.HamPredictor):
            """PT-B's predictor turned into the token Lagrangian step (the class of a built HamPredictor is swapped to this one)"""

            def forward(self, x, c, h=None):
                B, T, D = x.shape
                d = self.n * M.VIS
                xf, cf = x.reshape(B * T, D), c.reshape(B * T, -1)
                q, qd = step(self, xf[:, :d], xf[:, d:], cf)
                return _S["torch"].cat([q, qd], -1).reshape(B, T, D)
        _S["LGP"] = LGPredictor
    return _S["LGP"]


def build(kind, arm, seed, M0=None, r=None):
    torch, nn, M, _ = modules()
    _S["torch"] = torch
    M0 = M0 or M
    if arm != ROW:
        return M0.build(kind, arm, seed)
    assert kind == "PT", "LG is a PT row"
    r = r_of(seed or 0) if r is None else r
    m = M0.build("PT", "B", seed)
    pr = m.predictor
    pr.__class__ = predictor_class()
    pr.lg_r = r
    pr.lg_d = nn.Linear(M.DIM, M.VIS)
    pr.lg_U = nn.Linear(M.DIM, M.VIS * r) if r > 0 else None
    pr.lg_g = nn.Linear(M.DIM, M.VIS)
    pr.lg_theta = nn.Parameter(torch.full((M.VIS,), math.log(math.expm1(GAMMA0))))
    with torch.no_grad():
        pr.lg_d.weight.zero_()
        pr.lg_d.bias.fill_(math.log(math.e - 1.0))
        if pr.lg_U is not None:
            pr.lg_U.weight.mul_(U_INIT_SCALE)
            pr.lg_U.bias.zero_()
        pr.lg_g.weight.zero_()
        pr.lg_g.bias.zero_()
    m.lg_row = ROW                    # m.arm stays "B": lc6p_models.TokenModel.shared_state reads it
    return m


def setup():
    """pm_f2.setup (mid4 swap, F2a and F2b), then lc6p_train's model module gains LG; config.json records the row, r and the form"""
    if "setup" in _S:
        return _S["P"], _S["LT"]
    P, LT = F2.setup()
    M0 = LT.M
    LT.M = F2.view(M0, build=lambda kind, arm, seed: build(kind, arm, seed, M0), ARMS=tuple(M0.ARMS) + (ROW,))
    base_write = LT.P.write_json
    DM = modules()[3]

    def write_json(path, obj):
        if Path(path).name == "config.json" and isinstance(obj, dict) and "code_sha256" in obj and obj.get("arm") == ROW:
            obj = dict(obj)
            obj["code_sha256"] = dict(obj["code_sha256"], **{"pm_lg.py": P.sha256(__file__), "pm_f2.py": P.sha256(F2.__file__), "dh_models.py": P.sha256(DM.__file__)})
            obj["row"] = "LG: token Lagrangian (DeLaN form), C's recipe, mid4 list"
            obj["r"] = r_of(obj.get("seed") or 0)
            obj["mass"] = f"M_i = diag(softplus(Linear(394, 384)(h_i))) + U_i U_i^T + {EPS} I, U_i = Linear(394, 384 x r)(h_i); U weight {U_INIT_SCALE} x default init"
            obj["tau"] = f"g_i(h_i) - softplus(theta) . qd_i, g = Linear(394, 384) 0 at first, softplus(theta) = {GAMMA0} at first"
            obj["integration"] = "velocity Verlet, one step per frame interval (dt 1); Euler-Lagrange acceleration with Mdot qd by a JVP and M^-1 by Woodbury"
        return base_write(path, obj)
    LT.P = F2.view(LT.P, write_json=write_json)
    _S.update(P=P, LT=LT, setup=True)
    return P, LT


def train_argv(seed, out, resume=False):
    return ["train", "--kind", "PT", "--arm", ROW, "--seed", str(seed), "--batch", "8", "--clip", "13", "--out", str(out)] + (["--resume"] if resume else [])


def fresh(p):
    p = Path(p)
    if p.exists():
        raise SystemExit(f"{p} exists: never overwritten")
    return p


def cmd_train(a):
    out = Path(a.out) if a.out else TRAIN_ROOT / f"{ROW}_s{a.seed}"
    if not out.name.endswith(f"_s{a.seed}"):
        raise SystemExit(f"--out {out} must end with _s{a.seed}")
    P, LT = setup()
    rec = out / "mid4_inputs.json"
    if not rec.exists():
        P.write_json(rec, F2.MT.inputs_record())
    elif not a.resume:
        raise SystemExit(f"{rec} exists: use --resume or another --out")
    return LT.main(train_argv(a.seed, out, a.resume))


def cmd_bench(a):
    out = fresh(a.out)
    P, LT = setup()
    torch = _S["torch"] if "torch" in _S else modules()[0]
    res = LT.bench(a.batch, a.clip, a.steps, torch.device(a.device), a.workers, kind="PT", arm=ROW)
    res["bench_of"] = f"pm_lg.py bench (lc6p_train.bench with arm LG, r {r_of(0)})"
    res["r"] = r_of(0)
    res["code_sha256"] = {"pm_lg.py": P.sha256(__file__), "pm_f2.py": P.sha256(F2.__file__), "lc6p_train.py": P.sha256(LT.__file__)}
    P.write_json(out, res)
    print(json.dumps({k: res.get(k) for k in ("arm", "r", "batch", "clip", "steps", "real_step_s", "peak_gib", "projected_hours")}), flush=True)
    return 0


def cmd_info(a):
    out = fresh(a.out)
    P, LT = setup()
    torch = modules()[0]
    mb = LT.M.build("PT", "B", a.seed)
    sb = mb.state_dict()
    rec = {"seed": a.seed, "PT-B": {"parameters": sum(p.numel() for p in mb.parameters())}}
    ok = True
    for r in RS:
        m = build("PT", ROW, a.seed, r=r)
        sm = m.state_dict()
        eq = all(k in sm and torch.equal(sm[k], v) for k, v in sb.items())
        added = sorted(k for k in sm if k not in sb)
        pr = m.predictor
        init = {"d_weight_zero": bool((pr.lg_d.weight == 0).all()), "softplus_d_bias_is_1": bool(torch.allclose(torch.nn.functional.softplus(pr.lg_d.bias), torch.ones(1), atol=1e-6)),
                "g_zero": bool((pr.lg_g.weight == 0).all() and (pr.lg_g.bias == 0).all()),
                "gamma_is_0.01": bool(torch.allclose(torch.nn.functional.softplus(pr.lg_theta), torch.full((1,), GAMMA0), atol=1e-7)),
                "U_bias_zero": bool(pr.lg_U is None or (pr.lg_U.bias == 0).all()), "U_weight_abs_max": None if pr.lg_U is None else float(pr.lg_U.weight.abs().max())}
        rec[f"r{r}"] = {"parameters": sum(p.numel() for p in m.parameters()), "added_parameters": sum(sm[k].numel() for k in added), "added_keys": added,
                        "pt_b_part_bit_equal": eq, "init": init}
        ok = ok and eq and all(v for kk, v in init.items() if kk != "U_weight_abs_max")
    rec["passed"] = ok
    P.write_json(out, rec)
    print(f"info: PT-B {rec['PT-B']['parameters']}; LG r16 {rec['r16']['parameters']}, r4 {rec['r4']['parameters']}, r0 {rec['r0']['parameters']}; passed {ok}", flush=True)
    return 0 if ok else 3


def cmd_vreduce(a):
    out = fresh(a.out)
    P, LT = setup()
    torch, _, M, DM = modules()
    x, act = F2.real_batch(LT)
    mb = LT.M.build("PT", "B", 0)
    m = build("PT", ROW, 0, r=a.r)
    pr = m.predictor
    mass0 = 1.0 + EPS
    with torch.no_grad():
        if pr.lg_U is not None:
            pr.lg_U.weight.zero_()
        pr.lg_theta.fill_(-1e4)                                   # softplus -> 0 (exp(-1e4) underflows to 0 in float32)
        mb.predictor.flow.H_net.L_kin.copy_(torch.eye(M.VIS) / math.sqrt(mass0))
        xin, e = F2.phase_in(LT, x, act, m)
        d = 196 * M.VIS
        q, qd = xin[:, 0, :d], xin[:, 0, d:]
        q1, qd1 = step(pr, q, qd, e.reshape(e.shape[0], -1))
        qb, pb = DM.step(mb.predictor.flow, q, mass0 * qd, e.reshape(e.shape[0], -1))
        rel_q = float((q1 - qb).abs().max() / qb.abs().max())
        rel_v = float((qd1 - pb / mass0).abs().max() / (pb / mass0).abs().max())
        gm = float(gamma(pr).max())
    rec = {"check": "V-reduce-LG (34.1)", "r": a.r, "rel_q": rel_q, "rel_qd": rel_v, "gamma_max": gm,
           "rule": "U = 0, d constant (softplus 1), gamma = 0, g = 0: LG's step = PT-B's leapfrog with T = 1/2 (1 + 1e-3)^-1 |p|^2 at p = (1 + 1e-3) qd, relative 1e-6"}
    rec["passed"] = bool(rel_q <= 1e-6 and rel_v <= 1e-6 and gm == 0.0)
    P.write_json(out, rec)
    print(f"V-reduce-LG: passed {rec['passed']}", flush=True)
    return 0 if rec["passed"] else 3


def hand_case_a(torch, q, qd):
    """the analytic acceleration of case (a) in float64 (by hand, no autograd)"""
    q0, q1 = q[0], q[1]
    v0, v1 = qd[0], qd[1]
    D0, D1 = 1 + q0 ** 2, 2 + math.sin(q1)
    M_ = torch.tensor([[D0 + 0.09 * q1 ** 2, 0.06 * q0 * q1], [0.06 * q0 * q1, D1 + 0.04 * q0 ** 2]], dtype=torch.float64)
    dM0 = torch.tensor([[2 * q0, 0.06 * q1], [0.06 * q1, 0.08 * q0]], dtype=torch.float64)
    dM1 = torch.tensor([[0.18 * q1, 0.06 * q0], [0.06 * q0, math.cos(q1)]], dtype=torch.float64)
    v = torch.tensor([v0, v1], dtype=torch.float64)
    Mdot = dM0 * v0 + dM1 * v1
    term = torch.tensor([v @ dM0 @ v, v @ dM1 @ v], dtype=torch.float64)
    gradV = torch.tensor([1.5 * q0 + 0.4 * q1, 0.7 * q1 + 0.4 * q0], dtype=torch.float64)
    g = torch.tensor([0.1 * q1, -0.2 * q0], dtype=torch.float64)
    gam = torch.tensor([0.05, 0.02], dtype=torch.float64)
    rhs = g - gam * v - gradV - Mdot @ v + 0.5 * term
    return torch.linalg.solve(M_, rhs)


def cmd_vel(a):
    out = fresh(a.out)
    import torch
    _S["torch"] = torch
    rel = {}
    gam = torch.tensor([0.05, 0.02], dtype=torch.float64)

    def fn_a(x):
        q0, q1 = x[:, 0], x[:, 1]
        D = torch.stack([1 + q0 ** 2, 2 + torch.sin(q1)], -1).reshape(-1, 1, 2)
        U = torch.stack([0.3 * q1, 0.2 * q0], -1).reshape(-1, 1, 2, 1)
        V = 0.5 * (1.5 * q0 ** 2 + 0.7 * q1 ** 2) + 0.4 * q0 * q1
        g = torch.stack([0.1 * q1, -0.2 * q0], -1).reshape(-1, 1, 2)
        return V, D, U, g
    Kc = torch.tensor([[1.2, 0.2], [0.2, 0.8]], dtype=torch.float64)
    uc = torch.tensor([[0.5], [0.4]], dtype=torch.float64)
    Dc = torch.tensor([1.5, 1.2], dtype=torch.float64)
    Mc = torch.diag(Dc) + uc @ uc.T

    def fn_b(x):
        B = x.shape[0]
        V = 0.5 * ((x @ Kc) * x).sum(-1)
        return V, Dc.expand(B, 1, 2), uc.expand(B, 1, 2, 1), None
    g = torch.Generator().manual_seed(3)
    worst_a = worst_b = 0.0
    for _ in range(20):
        qv = torch.randn(2, generator=g, dtype=torch.float64)
        vv = torch.randn(2, generator=g, dtype=torch.float64)
        q = qv.clone().reshape(1, 2).requires_grad_(True)
        qd = vv.clone().reshape(1, 2).requires_grad_(True)
        acc = el_accel(q, qd, fn_a, gam, 1, 2, False).detach().reshape(2)
        ref = hand_case_a(torch, qv.tolist(), vv.tolist())
        worst_a = max(worst_a, float((acc - ref).abs().max() / ref.abs().max()))
        q = qv.clone().reshape(1, 2).requires_grad_(True)
        acc_b = el_accel(q, qd, fn_b, None, 1, 2, False).detach().reshape(2)
        ref_b = torch.linalg.solve(Mc, -(Kc @ qv))
        worst_b = max(worst_b, float((acc_b - ref_b).abs().max() / ref_b.abs().max()))
    rel = {"case_a_rel_max": worst_a, "case_b_rel_max": worst_b}
    rec = {"check": "V-EL (34.5)", "cases": {"a": "M(q) = diag(1 + q0^2, 2 + sin q1) + u u^T, u = (0.3 q1, 0.2 q0); V = (1.5 q0^2 + 0.7 q1^2) / 2 + 0.4 q0 q1; "
                                             "g = (0.1 q1, -0.2 q0); gamma = (0.05, 0.02)", "b": "M constant (Woodbury form), V = q^T K q / 2"},
           "points": 20, "dtype": "float64", **rel}
    rec["passed"] = bool(worst_a <= 1e-6 and worst_b <= 1e-6)
    fresh_dir = out.parent
    fresh_dir.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1) + "\n")
    print(f"V-EL: passed {rec['passed']}", flush=True)
    return 0 if rec["passed"] else 3


def cmd_vspd(a):
    out = fresh(a.out)
    P, LT = setup()
    torch, _, M, DM = modules()
    dev = torch.device(a.device)
    if a.init:
        m = build("PT", ROW, 0, r=a.r)
        label = f"initial model, r {a.r}"
    else:
        run = Path(a.run)
        cfg = json.load(open(run / "config.json"))
        m = build("PT", ROW, None, r=cfg["r"])
        m.load_state_dict(torch.load(run / f"weights_step{a.step}.pt", map_location="cpu", weights_only=True), strict=True)
        label = f"{run.name} step {a.step}"
    m = m.to(dev).eval()
    ds = LT.Clips(13)
    tr, _ = LT.C.split_clips(len(ds), 0)
    st = LT.Standardize("PT", dev)
    H, pr = m.predictor.flow.H_net, m.predictor
    lo_eig, lo_D, frames = float("inf"), float("inf"), 0
    idx = tr[: a.frames]
    with torch.no_grad():
        for s in range(0, len(idx), a.bs):
            batch = torch.utils.data.default_collate([ds[i] for i in idx[s: s + a.bs]])
            x, act = LT.prepare(batch, dev, st)
            B = x.shape[0]
            q = x[:, 3].reshape(B, -1)
            u = m.action_encoder(act[:, 3:4]).reshape(B, -1)
            _, h = DM.v_and_core(H, q, u)
            D, U = mass(pr, h)
            Mm = torch.diag_embed(D.double())
            if U is not None:
                Mm = Mm + U.double() @ U.double().transpose(-1, -2)
            lo_eig = min(lo_eig, float(torch.linalg.eigvalsh(Mm.reshape(-1, M.VIS, M.VIS)).min()))
            lo_D = min(lo_D, float(D.min()))
            frames += B
    rec = {"check": "V-spd (34.5)", "of": label, "frames": frames, "tokens_per_frame": 196, "min_eigenvalue": lo_eig, "min_D": lo_D, "bound": EPS,
           "rule": "the smallest eigenvalue of every M_i (float64 eigvalsh) on the sample frames >= 1e-3 (1e-12 rounding allowed)", "device": str(dev)}
    rec["passed"] = bool(lo_eig >= EPS - 1e-12)
    P.write_json(out, rec)
    print(f"V-spd: passed {rec['passed']}", flush=True)
    return 0 if rec["passed"] else 3


ALLOWED = {"arm", "parameters", "code_sha256", "row", "r", "mass", "tau", "integration", "started_utc", "device", "host"}


def cmd_vpair(a):
    run, out = Path(a.run), fresh(a.out)
    c = json.load(open(run / "config.json"))
    ref = Path(a.ref) if a.ref else ROOT / "train_runs" / "cloth_mid4" / f"PTC_s{c.get('seed')}"
    for p in (run / "mid4_inputs.json", ref / "config.json", ref / "mid4_inputs.json"):
        if not p.exists():
            print(f"V-pair-LG: missing {p}", file=sys.stderr)
            return 2
    c0 = json.load(open(ref / "config.json"))
    diff = [k for k in sorted(set(c) | set(c0)) if c.get(k, "<missing>") != c0.get(k, "<missing>")]
    bad = [k for k in diff if k not in ALLOWED]
    i, i0 = json.load(open(run / "mid4_inputs.json")), json.load(open(ref / "mid4_inputs.json"))
    idiff = [k for k in sorted(set(i) | set(i0)) if i.get(k, "<missing>") != i0.get(k, "<missing>")]
    ibad = [k for k in idiff if k not in ("utc", "m4_train_sha256", "lc6p_train_sha256")]
    changed = sorted(k for k in c0.get("code_sha256", {}) if c.get("code_sha256", {}).get(k) != c0["code_sha256"][k])
    rec = {"check": "V-pair-LG (34.5; against C mid4 of the seed: no PT-B run on the mid4 list)", "run": str(run), "ref": str(ref), "config_keys_differing": diff,
           "config_keys_not_allowed": bad, "allowed": sorted(ALLOWED), "shared_tensors_equal": c.get("shared_tensors_sha256") == c0.get("shared_tensors_sha256"),
           "seed_equal": c.get("seed") == c0.get("seed"), "code_files_changed_from_C": changed, "mid4_inputs_keys_not_allowed": ibad,
           "parameters": {ROW: c.get("parameters"), "C": c0.get("parameters")}, "r": c.get("r")}
    rec["passed"] = bool(not bad and not ibad and rec["shared_tensors_equal"] and rec["seed_equal"] and c.get("arm") == ROW and not changed)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1))
    print(f"V-pair-LG: passed {rec['passed']}; keys differing {diff}; not allowed {bad + ibad}", flush=True)
    return 0 if rec["passed"] else 3


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--out", default=None)
    t.add_argument("--resume", action="store_true")
    b = sub.add_parser("bench")
    b.add_argument("--batch", type=int, default=8)
    b.add_argument("--clip", type=int, default=13)
    b.add_argument("--steps", type=int, default=500)
    b.add_argument("--out", required=True)
    b.add_argument("--device", default="cuda")
    b.add_argument("--workers", type=int, default=6)
    i = sub.add_parser("info")
    i.add_argument("--seed", type=int, default=0)
    i.add_argument("--out", required=True)
    v = sub.add_parser("vreduce")
    v.add_argument("--r", type=int, default=16)
    v.add_argument("--out", required=True)
    e = sub.add_parser("vel")
    e.add_argument("--out", required=True)
    s = sub.add_parser("vspd")
    s.add_argument("--run", default=None)
    s.add_argument("--step", type=int, default=61170)
    s.add_argument("--init", action="store_true")
    s.add_argument("--r", type=int, default=16)
    s.add_argument("--frames", type=int, default=100)
    s.add_argument("--bs", type=int, default=4)
    s.add_argument("--device", default="cuda")
    s.add_argument("--out", required=True)
    p = sub.add_parser("vpair")
    p.add_argument("--run", required=True)
    p.add_argument("--ref", default=None)
    p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"train": cmd_train, "bench": cmd_bench, "info": cmd_info, "vreduce": cmd_vreduce, "vel": cmd_vel, "vspd": cmd_vspd, "vpair": cmd_vpair}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
