"""PT-C mechanism, row F2c: the F2b form with the size of the Gamma term limited (design results/lab/design/20261208_ptc_mechanism/design.md 37, de14bab1;
Lab and Designer 2026-12-08; Coder). dino_wm env, GPU (CPU for tests, c.json and checks), cwd thread0-clothsize with repro/env.sh sourced.

pm_f2.py (passed, not changed) is the base: the mid4 setup, F2b's model (PT-B of the seed, then g and C at 0 and W by torch's default init, in that order),
velocity, gamma and the leapfrog lines of its step. F2c's step is that step with the F2b force f = g - Gamma replaced by
    f = g - lambda(t) * D1(Gamma_raw),   Gamma_raw = C(h) . (W v~)^2
Devices (37.1; PM_F2C_DEVICES, default "1,2"; device 3 is chosen by Lab with the F2b diagnosis rule of 37.2, so it is an argument only):
  1  D1(x) = c tanh(x / c) per component (else D1(x) = x); c from c.json (below)
  2  lambda(t) = clip((t - 611) / (12,234 - 611), 0, 1): 0 up to the end of the warm-up, 1 from step 12,234 (else lambda = 1). t = the optimizer steps done,
     kept in the model as the buffer predictor.f2c_t (saved with the weights and restored on --resume); lc6p_train's step_fn is wrapped to count.
  3  v~ = v / sigma_v (sigma_v per component from c.json); W and C get weight / max(sigma, 1) with sigma from one power iteration per training forward (SNCap,
     design 39; u and v random buffers, W's drawn before C's; design 40: an update that would make u or v zero keeps the previous ones, sigma 0 then). Without device 3, v~ = v and no
     parametrization (no random draw: the weights equal F2b's of the seed).
  PM_F2C_LAMBDA1=1 holds lambda at 1 (V-bench-F2c, 37.2).
c.json (37.1 device 1, V-c; CPU): 2,000 clips drawn by default_rng(0) from the training clips of seed 0's split (lh_common.split_clips on the mid4 cache),
  their standardized tokens, the real p = lh_common.sg_momentum's p_interp_series; c = the 99.9th percentile of |p_{t+1} - p_t| over every component, token
  and t (a log-spaced histogram of 400,000 bins from 1e-7 to 1e3, the bin's upper edge; the bins' relative width is written); sigma_v = the per-component
  standard deviation of p over the same clips, tokens and t (float64 sums); the clip list's sha256; overlap with the evaluation sets (names) must be 0.
Recorded about the limit (37.3, command gstats, per checkpoint): the evaluation rollouts and one steps (lc6p_eval's run_batch on the first 10 episodes of
  nine/ind, nine/a060, nine/a160 (in range) and pr420/a420 (4.2x)) with every kick's Gamma_raw, g and dV/dq kept as histograms: |Gamma_raw| / c (median, q99),
  s = the share of components with |Gamma_raw| > 2c, the Gamma term's share of the force |lambda D1| / (|dV/dq| + |g| + |lambda D1|) (median).
Commands:
  train, bench (lambda held at 1), c (c.json), info, vreduce (V-reduce-F2c), vramp (V-ramp), vc (V-c), vpair (V-pair-F2c), vcap (V-cap), gstats
usage (cwd thread0-clothsize, env sourced):
  CUDA_VISIBLE_DEVICES= python results/ptc_mech/pm_f2c.py c --out runs/ptc_mech/f2c_s0/c.json
  PM_F2C_DEVICES=1,2 python results/ptc_mech/pm_f2c.py bench --steps 500 --out runs/ptc_mech/f2c_s0/bench.json
  PM_F2C_DEVICES=1,2 python results/ptc_mech/pm_f2c.py train --seed 0 [--resume]
"""
import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
sys.path.insert(0, str(HERE))
import pm_f2 as F2  # noqa: E402

ROW = "F2c"
RAMP0, RAMP1 = 611, 12234
N_CLIPS = 2000
Q = 99.9
HBINS, HLO, HHI = 400_000, 1e-7, 1e3
TRAIN_ROOT = Path(os.environ.get("PM_TRAIN_ROOT") or ROOT / "train_runs" / "ptc_mech")
C_FILE = Path(os.environ.get("PM_F2C_C_FILE") or ROOT / "runs" / "ptc_mech" / "f2c_s0" / "c.json")
IN_RANGE = {"ind": "nine/ind", "a060": "nine/a060", "a160": "nine/a160"}
OUT_SET = {"a420": "pr420/a420"}
_S = {}


def devices():
    d = {int(x) for x in os.environ.get("PM_F2C_DEVICES", "1,2").replace(" ", "").split(",") if x}
    assert d <= {1, 2, 3} and {1, 2} <= d | {1, 2}, d
    return d


def lam(t):
    if 2 not in devices() or os.environ.get("PM_F2C_LAMBDA1") == "1":
        return 1.0
    return min(1.0, max(0.0, (float(t) - RAMP0) / (RAMP1 - RAMP0)))


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def load_c():
    j = json.load(open(C_FILE))
    return float(j["c"]), j["sigma_v"]


class SNCap:
    """design 39: weight / max(sigma, 1); sigma = u . (W v) from one power iteration per training forward (buffers u, v drawn at random). When an update would
    make u or v the zero vector (|W^T u| or |W v| <= 1e-12, e.g. C at its start), the previous u and v are kept and sigma is 0 in that forward (design 40;
    Engineer 2026-12-08: a zero u would stay zero and the cap would never act once W grows). Written here for W and C alike (torch's spectral_norm sets sigma to exactly 1 and would change W's start and divide C = 0 by 0)."""

    EPS = 1e-12

    @staticmethod
    def make(torch, nn, weight):
        F = nn.functional

        class _SNCap(nn.Module):
            def __init__(self, w):
                super().__init__()
                h, wd = w.shape
                self.register_buffer("_u", F.normalize(w.new_empty(h).normal_(0, 1), dim=0, eps=SNCap.EPS))
                self.register_buffer("_v", F.normalize(w.new_empty(wd).normal_(0, 1), dim=0, eps=SNCap.EPS))

            def forward(self, w):
                ok = None
                if self.training:
                    with torch.no_grad():
                        wv = w.t() @ self._u
                        nv = wv.norm()
                        v_new = torch.where(nv > SNCap.EPS, wv / nv.clamp_min(SNCap.EPS), self._v)
                        wu = w @ v_new
                        nu = wu.norm()
                        ok = (nv > SNCap.EPS) & (nu > SNCap.EPS)
                        self._u.copy_(torch.where(ok, wu / nu.clamp_min(SNCap.EPS), self._u))
                        self._v.copy_(torch.where(ok, v_new, self._v))
                sigma = torch.dot(self._u.clone(memory_format=torch.contiguous_format), w @ self._v.clone(memory_format=torch.contiguous_format))
                if ok is not None:
                    sigma = torch.where(ok, sigma, torch.zeros_like(sigma))          # design 40: no update -> sigma 0 in that forward -> the weight itself
                return w / torch.clamp(sigma, min=1.0)
        return _SNCap(weight)


def modules():
    return F2.modules()


def gamma_raw(pr, h, v):
    """Gamma_raw_i = C_i . (W v~_i)^2; h (B, n, 394), v (B, n, 384)"""
    torch = F2._S["torch"]
    if 3 in pr.f2c_dev:
        v = v / pr.f2c_sigma_v
    B, n = h.shape[0], h.shape[1]
    Cm = pr.f2_C(h).reshape(B, n, h.shape[-1] - 10, F2.RANK)
    return torch.einsum("bnir,bnr->bni", Cm, pr.f2_W(v).pow(2))


def force(pr, H, h, q, p, create_graph, dVdq=None):
    torch = F2._S["torch"]
    B, n = h.shape[0], h.shape[1]
    g = pr.f2_g(h)
    G = gamma_raw(pr, h, F2.velocity(H, p, create_graph).reshape(B, n, -1))
    term = pr.f2c_c * torch.tanh(G / pr.f2c_c) if 1 in pr.f2c_dev else G
    lt = lam(int(pr.f2c_t))
    if getattr(pr, "_f2c_rec", None) is not None and dVdq is not None:
        rec = pr._f2c_rec
        with torch.no_grad():
            a = (G.abs() / pr.f2c_c).reshape(-1).float().cpu()
            t_ = (lt * term).abs().reshape(-1).float()
            share = (t_ / (dVdq.abs().reshape(-1).float() + g.abs().reshape(-1).float() + t_).clamp_min(1e-30)).cpu()
            rec["ratio"] += torch.histc(torch.log10(a.clamp_min(1e-12)), bins=rec["nb"], min=-12.0, max=4.0).double()
            rec["share"] += torch.histc(share, bins=1000, min=0.0, max=1.0).double()
            rec["over2"] += int((a > 2.0).sum())
            rec["n"] += int(a.numel())
    return (g - lt * term).reshape(q.shape)


def step(pr, q, p, u):
    """pm_f2.step's leapfrog lines with F2c's force (float32, autocast off, create_graph = grad enabled)"""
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
            dVdq1 = dVdq1 - force(pr, H, h1, q32, p32, create_graph, dVdq1)
            p_half = p32 - 0.5 * dt * dVdq1
            K1 = H.K(p_half / scale.to(p_half.dtype))
            (dKdp,) = torch.autograd.grad(K1.sum(), [p_half], create_graph=create_graph, retain_graph=True)
            q_next = q32 + dt * dKdp
            V2, h2 = DM.v_and_core(H, q_next, u32)
            (dVdq2,) = torch.autograd.grad(V2.sum(), [q_next], create_graph=create_graph, retain_graph=True)
            dVdq2 = dVdq2 - force(pr, H, h2, q_next, p_half, create_graph, dVdq2)
            p_next = p_half - 0.5 * dt * dVdq2
    return q_next.to(q.dtype), p_next.to(q.dtype)


def predictor_class():
    _, _, M, _ = modules()
    if "F2cP" not in _S:
        base = F2.predictor_class()

        class F2cPredictor(base):
            """F2b's predictor with the limited Gamma term (the class of a built F2b predictor is swapped to this one)"""

            def forward(self, x, c, h=None):
                B, T, D = x.shape
                d = self.n * M.VIS
                xf, cf = x.reshape(B * T, D), c.reshape(B * T, -1)
                q, p = step(self, xf[:, :d], xf[:, d:], cf)
                return F2._S["torch"].cat([q, p], -1).reshape(B, T, D)
        _S["F2cP"] = F2cPredictor
    return _S["F2cP"]


def build(kind, arm, seed, M0=None, c=None, sigma_v=None, dev=None):
    torch, nn, M, _ = modules()
    if arm != ROW:
        return F2.build(kind, arm, seed, M0)
    m = F2.build("PT", "F2b", seed, M0)
    pr = m.predictor
    pr.__class__ = predictor_class()
    pr.f2c_dev = sorted(devices() if dev is None else dev)
    if c is None or sigma_v is None:
        c0, s0 = load_c() if C_FILE.exists() else (1.0, [1.0] * M.VIS)
        c = c0 if c is None else c
        sigma_v = s0 if sigma_v is None else sigma_v
    pr.f2c_c = float(c)
    pr.register_buffer("f2c_sigma_v", torch.tensor(sigma_v, dtype=torch.float32), persistent=True)
    pr.register_buffer("f2c_t", torch.zeros((), dtype=torch.long), persistent=True)
    if 3 in pr.f2c_dev:
        from torch.nn.utils import parametrize
        parametrize.register_parametrization(pr.f2_W, "weight", SNCap.make(torch, nn, pr.f2_W.weight))      # u, v of W drawn first (design 39)
        parametrize.register_parametrization(pr.f2_C, "weight", SNCap.make(torch, nn, pr.f2_C.weight))
    m.f2_arm = ROW
    return m


def setup():
    """pm_f2.setup (mid4 swap, F2a and F2b), then lc6p_train's model module gains F2c; step_fn counts the steps; config.json records the row and devices"""
    if "setup" in _S:
        return _S["P"], _S["LT"]
    P, LT = F2.setup()
    M0 = LT.M
    LT.M = F2.view(M0, build=lambda kind, arm, seed: build(kind, arm, seed, M0), ARMS=tuple(M0.ARMS) + (ROW,))
    base_step = LT.step_fn

    def step_fn(model, opt, x, act):
        r = base_step(model, opt, x, act)
        if hasattr(model.predictor, "f2c_t"):
            model.predictor.f2c_t += 1
        return r
    LT.step_fn = step_fn
    base_write = LT.P.write_json
    DM = modules()[3]

    def write_json(path, obj):
        if Path(path).name == "config.json" and isinstance(obj, dict) and "code_sha256" in obj and obj.get("arm") == ROW:
            obj = dict(obj)
            obj["code_sha256"] = dict(obj["code_sha256"], **{"pm_f2c.py": sha256(__file__), "pm_f2.py": sha256(F2.__file__), "dh_models.py": sha256(DM.__file__),
                                                            "m4_train.py": sha256(F2.MT.__file__)})
            obj["row"] = "F2c: F2b with the Gamma term limited (design 37), C's recipe, mid4 list"
            obj["head"] = F2.HEAD["F2b"]
            obj["devices"] = sorted(devices())
            obj["lambda"] = (f"clip((t - {RAMP0}) / ({RAMP1} - {RAMP0}), 0, 1)" if 2 in devices() else "1") + (" (held at 1: PM_F2C_LAMBDA1)" if os.environ.get("PM_F2C_LAMBDA1") == "1" else "")
            obj["c_file"] = {"path": str(C_FILE), "sha256": sha256(C_FILE) if C_FILE.exists() else None}
            obj["device3"] = "v / sigma_v; W and C: weight / max(sigma, 1), sigma by one power iteration per training forward (SNCap, design 39)" if 3 in devices() else None
        return base_write(path, obj)
    LT.P = F2.view(LT.P, write_json=write_json)
    _S.update(P=P, LT=LT, setup=True)
    return P, LT


def fresh(p):
    p = Path(p)
    if p.exists():
        raise SystemExit(f"{p} exists: never overwritten")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def cmd_train(a):
    if not C_FILE.exists():
        raise SystemExit(f"{C_FILE} is not there (device 1 needs c; make it first with the command c)")
    out = Path(a.out) if a.out else TRAIN_ROOT / f"{ROW}_s{a.seed}"
    if not out.name.endswith(f"_s{a.seed}"):
        raise SystemExit(f"--out {out} must end with _s{a.seed}")
    P, LT = setup()
    rec = out / "mid4_inputs.json"
    if not rec.exists():
        P.write_json(rec, F2.MT.inputs_record())
    elif not a.resume:
        raise SystemExit(f"{rec} exists: use --resume or another --out")
    argv = ["train", "--kind", "PT", "--arm", ROW, "--seed", str(a.seed), "--batch", "8", "--clip", "13", "--out", str(out)] + (["--resume"] if a.resume else [])
    return LT.main(argv)


def cmd_bench(a):
    out = fresh(a.out)
    os.environ["PM_F2C_LAMBDA1"] = "1"
    P, LT = setup()
    torch = F2._S["torch"]
    res = LT.bench(a.batch, a.clip, a.steps, torch.device(a.device), a.workers, kind="PT", arm=ROW)
    res.update(bench_of=f"pm_f2c.py bench (lc6p_train.bench with arm F2c, devices {sorted(devices())}, lambda held at 1: V-bench-F2c, 37.2)",
               devices=sorted(devices()), lambda_held=1.0, c_file_sha256=sha256(C_FILE) if C_FILE.exists() else None,
               code_sha256={"pm_f2c.py": sha256(__file__), "pm_f2.py": sha256(F2.__file__), "lc6p_train.py": sha256(LT.__file__)})
    P.write_json(out, res)
    print(json.dumps({k: res.get(k) for k in ("arm", "devices", "steps", "real_step_s", "peak_gib", "projected_hours", "finite")}), flush=True)
    return 0


def cmd_c(a):
    import numpy as np
    out = fresh(a.out)
    P, LT = setup()
    torch, _, M, _ = modules()
    torch.set_num_threads(a.threads)
    dev = torch.device("cpu")
    ds = LT.Clips(13)
    tr, _ = LT.C.split_clips(len(ds), 0)
    rng = np.random.default_rng(0)
    pick = sorted(int(i) for i in rng.choice(np.asarray(tr), size=min(a.clips, len(tr)), replace=False))
    st = LT.Standardize("PT", dev)
    edges = np.logspace(math.log10(HLO), math.log10(HHI), HBINS + 1)
    hist = np.zeros(HBINS + 2, np.int64)                       # [below HLO, bins..., above HHI]
    s1, s2, cnt, nvals = np.zeros(M.VIS), np.zeros(M.VIS), 0, 0
    for s in range(0, len(pick), a.bs):
        batch = torch.utils.data.default_collate([ds[i] for i in pick[s: s + a.bs]])
        x, _ = LT.prepare(batch, dev, st)
        B, T = x.shape[:2]
        p, _ = LT.C.sg_momentum(x.reshape(B, T, -1))
        p = p.double().reshape(B, T, -1, M.VIS)
        d = (p[:, 1:] - p[:, :-1]).abs().reshape(-1).numpy()
        hist += np.concatenate([[int((d < HLO).sum())], np.histogram(d, bins=edges)[0], [int((d >= HHI).sum())]])
        nvals += d.size
        pv = p.reshape(-1, M.VIS).numpy()
        s1 += pv.sum(0)
        s2 += (pv * pv).sum(0)
        cnt += pv.shape[0]
    cum = np.cumsum(hist)
    j = int(np.searchsorted(cum, Q / 100.0 * nvals))
    c = float(edges[min(max(j - 1, 0) + 1, HBINS)]) if 1 <= j <= HBINS else float("nan")
    mean = s1 / cnt
    sigma = np.sqrt(np.maximum(s2 / cnt - mean ** 2, 0.0))
    ev = json.load(open(P.EVTOK / "index.json"))
    names = [(ds.eps[ds.clips[i][0]]["split"], ds.eps[ds.clips[i][0]]["name"]) for i in pick]
    lst = json.dumps(pick)
    rec = {"what": "F2c device 1 and 3 statistics (design 37.1): |p_{t+1} - p_t| and p of the real p (sg_momentum's p_interp_series) in the standardized token space",
           "clips": len(pick), "drawn_from": "lh_common.split_clips(len(Clips(13)), 0) training clips of the mid4 cache, default_rng(0).choice without replacement",
           "clip_list_sha256": hashlib.sha256(lst.encode()).hexdigest(), "clip_list": pick, "values": int(nvals), "quantile": Q, "c": c,
           "histogram": {"bins": HBINS, "lo": HLO, "hi": HHI, "relative_bin_width": float(edges[1] / edges[0] - 1), "below_lo": int(hist[0]), "above_hi": int(hist[-1])},
           "sigma_v": sigma.tolist(), "sigma_v_min": float(sigma.min()), "sigma_v_max": float(sigma.max()), "p_rows": int(cnt),
           "episodes_n": len(set(names)), "stats_sha256": sha256(P.STATS), "cache_index_sha256": sha256(P.CACHE / "index.json"), "code_sha256": sha256(__file__)}
    rec["eval_overlap"] = overlap_check(names, ev)
    rec["passed"] = bool(math.isfinite(c) and c > 0 and rec["eval_overlap"]["overlap"] == 0 and hist[-1] == 0)
    P.write_json(out, rec)
    print(f"c.json: c {'set' if math.isfinite(c) else 'NaN'}, clips {len(pick)}, passed {rec['passed']}", flush=True)
    return 0 if rec["passed"] else 3


def overlap_check(names, ev):
    """V-c: every drawn clip's episode is from a training split of the mid4 cache (split name ending in _train); the evaluation sets are other splits"""
    bad = [f"{sp}/{nm}" for sp, nm in names if not sp.endswith("_train")]
    return {"rule": "every drawn clip comes from a training split (<size>_train) of the mid4 training list; the evaluation sets (lc6p evaluation tokens) are "
                    "test / out-of-range splits and are not read", "evaluation_sets": sorted(ev["sets"]), "overlap": len(bad), "not_training": bad[:5]}


def info_record(seed):
    torch, _, _, _ = modules()
    P, LT = setup()
    mb = F2.build("PT", "F2b", seed)
    out = {"F2b": sum(p.numel() for p in mb.parameters())}
    sb = mb.state_dict()
    for dv in ({1, 2}, {1, 2, 3}):
        m = build("PT", ROW, seed, dev=dv, c=1.0, sigma_v=[1.0] * 384)
        sm = m.state_dict()
        eq = all((k in sm and torch.equal(sm[k], v)) or (k.endswith((".weight",)) and k.replace(".weight", ".parametrizations.weight.original") in sm
                 and torch.equal(sm[k.replace(".weight", ".parametrizations.weight.original")], v)) for k, v in sb.items())
        out[f"F2c devices {sorted(dv)}"] = {"parameters": sum(p.numel() for p in m.parameters()), "f2b_weights_bit_equal": eq,
                                             "added_buffers": sorted(k for k in sm if k not in sb and "original" not in k)}
    return out


def cmd_info(a):
    out = fresh(a.out)
    rec = {"seed": a.seed, **info_record(a.seed)}
    rec["passed"] = all(v["f2b_weights_bit_equal"] for k, v in rec.items() if k.startswith("F2c"))
    setup()[0].write_json(out, rec)
    print(f"info: passed {rec['passed']}", flush=True)
    return 0 if rec["passed"] else 3


def cmd_vreduce(a):
    out = fresh(a.out)
    P, LT = setup()
    torch, _, M, _ = modules()
    x, act = F2.real_batch(LT)
    g = torch.Generator().manual_seed(7)
    mb = F2.build("PT", "F2b", 0)
    with torch.no_grad():
        mb.predictor.f2_g.weight.copy_(torch.randn(mb.predictor.f2_g.weight.shape, generator=g) * 1e-3)
        mb.predictor.f2_g.bias.copy_(torch.randn(mb.predictor.f2_g.bias.shape, generator=g) * 1e-3)
    Crand = (torch.randn(mb.predictor.f2_C.weight.shape, generator=g) * 1e-3, torch.randn(mb.predictor.f2_C.bias.shape, generator=g) * 1e-3)
    rec = {"check": "V-reduce-F2c (37.5)"}

    def run(m):
        with torch.no_grad():
            xin, e = F2.phase_in(LT, x, act, m)
            return m.predictor(xin, e, None)

    def f2c(dv, c, t, C):
        m = build("PT", ROW, 0, dev=dv, c=c, sigma_v=[1.0] * 384)
        m.load_state_dict({**mb.state_dict(), "predictor.f2c_sigma_v": torch.ones(384), "predictor.f2c_t": torch.tensor(t)}, strict=True)
        with torch.no_grad():
            if C is not None:
                m.predictor.f2_C.weight.copy_(C[0])
                m.predictor.f2_C.bias.copy_(C[1])
        return m
    yb0 = run(mb)                                                     # F2b, C = 0
    rec["a_C0_bit_equal"] = bool(torch.equal(run(f2c({1, 2}, 1.0, 20000, None)), yb0))
    rec["a_lambda0_bit_equal"] = bool(torch.equal(run(f2c({1, 2}, 1.0, 0, Crand)), yb0))
    with torch.no_grad():
        mb.predictor.f2_C.weight.copy_(Crand[0])
        mb.predictor.f2_C.bias.copy_(Crand[1])
    yb = run(mb)                                                      # F2b with C random
    yc = run(f2c({1, 2}, 1e6, 20000, Crand))
    rec["b_rel_c_1e6"] = float((yc - yb).abs().max() / yb.abs().max())
    rec["b_within_1e-6"] = rec["b_rel_c_1e6"] <= 1e-6
    rec["b_C_random_differs_from_C0"] = bool(not torch.equal(yb, yb0))
    rec["passed"] = bool(rec["a_C0_bit_equal"] and rec["a_lambda0_bit_equal"] and rec["b_within_1e-6"] and rec["b_C_random_differs_from_C0"])
    P.write_json(out, rec)
    print(f"V-reduce-F2c: passed {rec['passed']}", flush=True)
    return 0 if rec["passed"] else 3


def cmd_vramp(a):
    out = fresh(a.out)
    os.environ.pop("PM_F2C_LAMBDA1", None)
    os.environ["PM_F2C_DEVICES"] = "1,2"
    want = {0: 0.0, 611: 0.0, 6422: 0.5, 12234: 1.0, 61170: 1.0}
    got = {t: lam(t) for t in want}
    rec = {"check": "V-ramp (37.5)", "lambda": got, "want": want, "passed": all(abs(got[t] - want[t]) <= 1e-3 * max(want[t], 1e-3) or (want[t] == 0 and got[t] == 0) for t in want)}
    rec["passed"] = bool(rec["passed"] and abs(got[6422] - 0.5) <= 5e-4)
    Path(out).write_text(json.dumps(rec, indent=1))
    print(f"V-ramp: passed {rec['passed']}", flush=True)
    return 0 if rec["passed"] else 3


def cmd_vc(a):
    out = fresh(a.out)
    j = json.load(open(C_FILE))
    P, LT = setup()
    ds = LT.Clips(13)
    tr, _ = LT.C.split_clips(len(ds), 0)
    lst = j["clip_list"]
    rec = {"check": "V-c (37.5)", "c_file": str(C_FILE), "c_file_sha256": sha256(C_FILE),
           "list_sha_matches": hashlib.sha256(json.dumps(lst).encode()).hexdigest() == j["clip_list_sha256"],
           "all_in_training_clips": set(lst) <= {int(i) for i in tr}, "clips": len(lst), "eval_overlap": j["eval_overlap"]["overlap"]}
    rec["passed"] = bool(rec["list_sha_matches"] and rec["all_in_training_clips"] and rec["clips"] == N_CLIPS and rec["eval_overlap"] == 0)
    P.write_json(out, rec)
    print(f"V-c: passed {rec['passed']}", flush=True)
    return 0 if rec["passed"] else 3


ALLOWED = {"arm", "code_sha256", "row", "head", "devices", "lambda", "c_file", "device3", "started_utc", "device", "host"}


def cmd_vpair(a):
    run, out = Path(a.run), fresh(a.out)
    c = json.load(open(run / "config.json"))
    ref = Path(a.ref) if a.ref else TRAIN_ROOT / f"F2b_s{c.get('seed')}"
    c0 = json.load(open(ref / "config.json"))
    diff = [k for k in sorted(set(c) | set(c0)) if c.get(k, "<missing>") != c0.get(k, "<missing>")]
    bad = [k for k in diff if k not in ALLOWED]
    torch, _, _, _ = modules()
    setup()
    mb = F2.build("PT", "F2b", c.get("seed"))
    m = build("PT", ROW, c.get("seed"), dev=set(c.get("devices", [1, 2])), c=1.0, sigma_v=[1.0] * 384)
    sb, sm = mb.state_dict(), m.state_dict()
    neq = [k for k, v in sb.items() if not (torch.equal(sm.get(k, torch.empty(0)), v)
                                            or torch.equal(sm.get(k.replace(".weight", ".parametrizations.weight.original"), torch.empty(0)), v))]
    changed = sorted(k for k in c0.get("code_sha256", {}) if c.get("code_sha256", {}).get(k) != c0["code_sha256"][k])
    rec = {"check": "V-pair-F2c (37.5; against F2b of the seed)", "run": str(run), "ref": str(ref), "config_keys_differing": diff, "config_keys_not_allowed": bad,
           "allowed": sorted(ALLOWED), "initial_weights_unequal_keys": neq, "code_files_changed_from_F2b": changed, "devices": c.get("devices")}
    rec["passed"] = bool(not bad and not neq and not changed and c.get("arm") == ROW)
    out.write_text(json.dumps(rec, indent=1))
    print(f"V-pair-F2c: passed {rec['passed']}; not allowed {bad}; weights unequal {neq[:3]}", flush=True)
    return 0 if rec["passed"] else 3


def cmd_gstats(a):
    import numpy as np
    out = fresh(a.out)
    P, LT = setup()
    import pm_eval as V1
    V1.ROWS[ROW] = "pm_f2c"
    E = V1.setup(ROW)
    torch, _, M, _ = modules()
    run = Path(a.run)
    cfg = json.load(open(run / "config.json"))
    dev = torch.device(a.device)
    os.environ["PM_F2C_DEVICES"] = ",".join(str(x) for x in cfg["devices"])
    model = build("PT", ROW, None, dev=set(cfg["devices"]))
    model.load_state_dict(torch.load(run / f"weights_step{a.step}.pt", map_location="cpu", weights_only=True), strict=True)
    model = model.to(dev).eval()
    _, _, arec = LT.action_table()
    mean, std = torch.tensor(arec["mean"]), torch.tensor(arec["std"])
    st = LT.Standardize("PT", dev)
    pr = model.predictor
    res = {}
    for group, sets in (("in_range", IN_RANGE), ("x4.2", OUT_SET)):
        pr._f2c_rec = {"nb": 3200, "ratio": torch.zeros(3200, dtype=torch.float64), "share": torch.zeros(1000, dtype=torch.float64), "over2": 0, "n": 0}
        for key in sets.values():
            tok, Z, A, num = V1.load_frames(E, key, a.eps, dev, st, model, mean, std)
            with torch.no_grad():
                E.run_batch(model, Z, A)
        r = pr._f2c_rec
        lo = np.linspace(-12, 4, r["nb"] + 1)
        cum = np.cumsum(r["ratio"].numpy())
        qv = lambda q: float(10 ** lo[min(int(np.searchsorted(cum, q * cum[-1])) + 1, r["nb"])]) if cum[-1] else None
        cs = np.cumsum(r["share"].numpy())
        res[group] = {"sets": sets, "components": r["n"], "ratio_median": qv(0.5), "ratio_q99": qv(0.99), "s_over_2c": r["over2"] / r["n"] if r["n"] else None,
                      "gamma_share_of_force_median": float((np.searchsorted(cs, 0.5 * cs[-1]) + 1) / 1000) if cs[-1] else None}
        pr._f2c_rec = None
    rec = {"what": "F2c limit statistics (design 37.3) of one checkpoint", "run": str(run.resolve()), "step": a.step, "devices": cfg["devices"], "c": pr.f2c_c,
           "lambda_at_checkpoint": lam(int(pr.f2c_t)), "episodes_per_set": a.eps, "groups": res,
           "rule": "|Gamma_raw| / c median and q99 (log10 histogram, 3,200 bins over 1e-12 .. 1e4, the bin's upper edge); s = share of components with |Gamma_raw| > 2c; "
                   "the Gamma term's share |lambda D1(Gamma_raw)| / (|dV/dq| + |g| + |lambda D1(Gamma_raw)|) median (1,000 bins); every kick of the rollouts and one steps",
           "code_sha256": sha256(__file__), "device": str(dev)}
    out.write_text(json.dumps(rec, indent=1))
    print(f"gstats: {out}", flush=True)
    return 0


def cmd_vcap(a):
    """V-cap (design 39, 40, 41). M = U diag(3, 1, 0.5, 0.25, ...) V^T, 64 x 48, U and V orthogonal from QR of default_rng(0) Gaussians (41).
    (가) W = 0: finite and 0; u and v unchanged over five forwards. (나) W = M: after ten forwards the output's spectral norm within 1e-3 of 1.
    (라) W = 0 for five forwards, then M: u norm 1 and within ten forwards within 1e-2 of 1. (다) a matrix with sigma 0.5: the output equals the input bit for
    bit. Printed without a threshold (41): random Gaussian matrices of F2b's shapes, C (24,576 x 394) and W (64 x 384), after ten forwards."""
    out = fresh(a.out)
    import numpy as np
    import torch
    from torch import nn
    from torch.nn.utils import parametrize
    rng = np.random.default_rng(0)
    qu, _ = np.linalg.qr(rng.standard_normal((64, 64)))
    qv, _ = np.linalg.qr(rng.standard_normal((48, 48)))
    sv = np.array([3.0, 1.0] + [0.5 ** k for k in range(1, 47)])
    M = torch.tensor(qu[:, :48] @ np.diag(sv) @ qv.T, dtype=torch.float32)
    rec = {"check": "V-cap (design 39-41)", "matrix": "U diag(3, 1, 0.5, 0.25, ...) V^T, 64 x 48, U, V from QR of default_rng(0) Gaussians",
           "matrix_sigma_max": float(torch.linalg.matrix_norm(M, ord=2))}

    def capped(w0):
        lin = nn.Linear(w0.shape[1], w0.shape[0])
        with torch.no_grad():
            lin.weight.copy_(w0)
        parametrize.register_parametrization(lin, "weight", SNCap.make(torch, nn, lin.weight))
        lin.train()
        return lin
    sn = lambda w: float(torch.linalg.matrix_norm(w.detach(), ord=2))
    lin = capped(torch.zeros(64, 48))
    pz = lin.parametrizations.weight[0]
    ui, vi = pz._u.clone(), pz._v.clone()
    zs = [lin.weight for _ in range(5)]
    rec["a"] = {"finite_and_zero": bool(all(torch.isfinite(z).all() and (z == 0).all() for z in zs)),
                "u_v_unchanged": bool(torch.equal(ui, pz._u) and torch.equal(vi, pz._v))}
    with torch.no_grad():
        lin.parametrizations.weight.original.copy_(M)
    nd = [sn(lin.weight) for _ in range(10)]
    rec["d"] = {"u_norm": float(pz._u.norm()), "norms": nd, "first_within_1e-2": next((i + 1 for i, x in enumerate(nd) if abs(x - 1) <= 1e-2), None)}
    rec["d"]["passed"] = bool(abs(rec["d"]["u_norm"] - 1) <= 1e-5 and rec["d"]["first_within_1e-2"] is not None)
    lb = capped(M)
    nb = [sn(lb.weight) for _ in range(10)]
    rec["b"] = {"norms": nb, "rel_after_10": abs(nb[-1] - 1), "passed": bool(abs(nb[-1] - 1) <= 1e-3)}
    m5 = M / rec["matrix_sigma_max"] * 0.5
    lc = capped(m5)
    wc = [lc.weight for _ in range(10)][-1]
    rec["c"] = {"passed": bool(torch.equal(wc, lc.parametrizations.weight.original))}
    g = torch.Generator().manual_seed(0)
    printed = {}
    for name, shape in (("C 24576 x 394", (24576, 394)), ("W 64 x 384", (64, 384))):
        w = torch.randn(shape, generator=g) * 0.05
        l_ = capped(w)
        printed[name] = {"sigma_in": sn(w), "norm_after_10": [sn(l_.weight) for _ in range(10)][-1]}
    rec["printed_random_shapes"] = printed
    rec["passed"] = bool(rec["a"]["finite_and_zero"] and rec["a"]["u_v_unchanged"] and rec["d"]["passed"] and rec["b"]["passed"] and rec["c"]["passed"])
    out.write_text(json.dumps(rec, indent=1))
    print(f"V-cap: passed {rec['passed']}", flush=True)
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
    c = sub.add_parser("c")
    c.add_argument("--out", required=True)
    c.add_argument("--clips", type=int, default=N_CLIPS)
    c.add_argument("--bs", type=int, default=8)
    c.add_argument("--threads", type=int, default=4)
    for name in ("info", "vreduce", "vramp", "vc"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True)
        if name == "info":
            p.add_argument("--seed", type=int, default=0)
    v = sub.add_parser("vpair")
    v.add_argument("--run", required=True)
    v.add_argument("--ref", default=None)
    v.add_argument("--out", required=True)
    vc_ = sub.add_parser("vcap")
    vc_.add_argument("--out", required=True)
    g = sub.add_parser("gstats")
    g.add_argument("--run", required=True)
    g.add_argument("--step", type=int, required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--eps", type=int, default=10)
    g.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    return {"train": cmd_train, "bench": cmd_bench, "c": cmd_c, "info": cmd_info, "vreduce": cmd_vreduce, "vramp": cmd_vramp, "vc": cmd_vc,
            "vpair": cmd_vpair, "gstats": cmd_gstats, "vcap": cmd_vcap}[a.cmd](a)


if __name__ == "__main__":
    import pm_f2c as _self       # one module object for pm_eval's importlib and this run
    sys.exit(_self.main())
