"""LDR on frozen DINOv2, rows D2, D2-TF and D2-raw on PhyWorld: LDR's integrator with PT-C's network on the standardized DINOv2 tokens (design
results/lab/design/20261208_ldr_dinov2/design.md 3.1, 3.3, 3.5, 9, 15, 88ce5eb2; Lab and Designer 2026-12-08; Coder). dino_wm env, GPU (CPU for tests and the
units), PW-patch's paths (pw_common: PW_ROOT, PW_STORE, PW_RUNS, PW_TRAIN_RUNS, LH_ROOT, ...).

Written from the design's equations (12.3: no LDR code is copied here). PW-patch's trainer (results/pw_patch/pw_train.py, passed, not changed) is run with its
own commands; before it runs, three of its module names are bound to views (as pm_f2 does for lc6p_train):
  pw_train.M  -> pw_models with build() also making D2, D2TF, D2raw (and ARMS listing them)
  pw_train.C  -> lh_common with lehami_loss() replaced by d2_loss() (the train step and the validation both call C.lehami_loss); everything else is lh_common's
  pw_train.P  -> pw_common with write_json() adding the row's fields to config.json
so the data, the split (split_clips(570,000, seed)), the batch order (StepBatchSampler(seed)), the standardization (PW_STORE/token_stats.npz: host4's), AdamW
lr 5e-5 wd 1e-3, warm-up then cosine, clip 1.0, fp32, 61,170 steps and the five checkpoints are PT-C's (tier 2: batch 4, clip 14).
Model (3.1): torch.manual_seed(seed), then in PT-C's order the action embedding (pw_models.make_action_embed) and the core (lc6p_models.make_core(196)), then
  f's input Linear(778, 394) (PT-C's first Linear, the same draw), then f's output Linear(394, 384) (weight and bias 0: f = 0 at the start), then log_kappa.
  f_i = out(core(inp([s_i, v_i, e(u)]))) per token. log_kappa is a scalar (code fact 15.5), kappa = softplus(log_kappa), learned with the rest.
State and step (3.1, 15.2): from the conditioning frames t-3, t-2, t-1: s = q_{t-1}, v = q_{t-1} - q_{t-2}, a0_raw = q_{t-1} - 2 q_{t-2} + q_{t-3},
  a0 = (a0_raw a0_raw) / (a0_raw a0_raw + kappa kappa) a0_raw per component (fixed over the rollout); one step: v <- v + a0 + width tanh(f(s, v)), s <- s + v.
  D2: width = A, kappa_0 = 0.3 A (A from d2_units.json, 15.2); D2-raw: width 0.5, kappa_0 0.15 (15.3); D2-TF: D2's A and kappa_0.
Loss (3.1, 3.3), clips of 14 frames, frames 4-11: D2 / D2-raw: the 8-step self-fed rollout from frames 1, 2, 3, the token MSE to frames 4..11, averaged;
  D2-TF: for each frame f = 4..11 the state reset from the real frames f-3, f-2, f-1 and one step, the token MSE to frame f, averaged. No momentum term.
  The returned dict has lh_common.LOG_KEYS (loss = pred_loss = pos_loss; mom_loss and sigreg_loss 0; std_q, std_p = the standard deviations of s and v).
Commands:
  units    (CPU) 15.2: 2,000 training clips (split_clips(len, seed)'s training side, default_rng(0)) of the stored tokens, standardized; |q_t - 2 q_{t-1} + q_{t-2}|
           over every component, token and t of the clip; A = the 99th percentile (log histogram, 400,000 bins over 1e-7 .. 1e3, the bin's upper edge),
           kappa_0 = 0.3 A, the shares above 0.5 and 0.15, the list's sha256 -> runs/ldr/d2_units.json
  train, bench   pw_train's, with --arm D2 | D2TF | D2raw
  vinit    V-init-D2 (3.1): at the initial weights the D2 rollout equals the two lines with f = 0 computed apart (relative 1e-6)
  vfd      V-fd (9): s, v, a0_raw of the rollout start and of every one-step start equal finite differences computed apart, bit for bit
  vtf      V-tf (9): D2-TF's inputs at every step are the real frames' differences, and its first loss term equals D2's first term bit for bit (same weights)
  vrecipe  V-recipe-D2 (9): the run's config against PT-C seed S's: only the row's fields, arm, parameters, code and time keys differ; the shared tensors
           (action embedding, core) and f's input Linear are bit-equal to PT-C's of the seed
usage (cwd results/pw_patch's root env, PW_* set):
  CUDA_VISIBLE_DEVICES= python results/ldr_dinov2/ldr_d2.py units --seed 2 --out runs/ldr/d2_units.json
  python results/ldr_dinov2/ldr_d2.py train --kind PT --arm D2 --seed 2 --batch 4 --clip 14 --tokens stored --out <train_runs>/D2_s2 [--resume]
"""
import hashlib
import json
import math
import os
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
PWC = Path(os.environ.get("PO_PW_CODE") or HERE.parent / "pw_patch")
sys.path.insert(0, str(PWC))
ROWS = ("D2", "D2TF", "D2raw")
UNITS = Path(os.environ.get("LDR_D2_UNITS") or Path(os.environ.get("PW_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1]) / "runs" / "ldr" / "d2_units.json")
RAW_WIDTH, RAW_KAPPA = 0.5, 0.15                  # 15.3 (the code's constants)
KAPPA_RATIO = 0.3                                 # 15.2: kappa_0 = 0.3 A
N_UNITS, Q_UNITS = 2000, 99.0
HBINS, HLO, HHI = 400_000, 1e-7, 1e3
_S = {}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def view(mod, **over):
    v = types.ModuleType(mod.__name__ + "_view")
    v.__dict__.update({k: getattr(mod, k) for k in dir(mod) if not k.startswith("__")})
    v.__dict__.update(over)
    v.__file__ = mod.__file__
    return v


def row_params(row):
    """(width, kappa_0, units record) of a row"""
    if row == "D2raw":
        return RAW_WIDTH, RAW_KAPPA, None
    j = json.load(open(UNITS))
    return float(j["A"]), float(j["kappa_0"]), {"path": str(UNITS), "sha256": sha256(UNITS)}


def gate(a0_raw, kappa):
    return (a0_raw * a0_raw) / (a0_raw * a0_raw + kappa * kappa) * a0_raw


def start_state(q, t):
    """s, v, a0_raw from the real frames t-3, t-2, t-1 of q (B, T, n, 384)"""
    return q[:, t - 1], q[:, t - 1] - q[:, t - 2], q[:, t - 1] - 2 * q[:, t - 2] + q[:, t - 3]


def modules():
    if "torch" not in _S:
        import torch
        from torch import nn
        import pw_models as PM
        _S.update(torch=torch, nn=nn, PM=PM, M=PM.M)
    return _S["torch"], _S["nn"], _S["PM"], _S["M"]


def model_class():
    torch, nn, PM, M = modules()
    if "D2M" not in _S:
        class D2Net(nn.Module):
            def __init__(self, core):
                super().__init__()
                self.core = core
                self.inp = nn.Linear(2 * M.VIS + M.ACT_EMB, M.DIM)
                self.out = nn.Linear(M.DIM, M.VIS)
                with torch.no_grad():
                    self.out.weight.zero_()
                    self.out.bias.zero_()

            def forward(self, s, v, e):
                return self.out(self.core(self.inp(torch.cat([s, v, e.expand(-1, s.shape[1], -1)], -1))))

        class D2Model(nn.Module):
            """LDR's integrator with PT-C's network; what d2_loss reads"""

            def __init__(self, row, seed, width, kappa0):
                super().__init__()
                if seed is not None:
                    torch.manual_seed(seed)
                self.action_encoder = PM.make_action_embed()
                core = M.make_core(196)
                self.projector = nn.Identity()
                self.n, self.arm, self.row = 196, row, row
                self.predictor = D2Net(core)
                self.log_kappa = nn.Parameter(torch.tensor(math.log(math.expm1(kappa0))))
                self.width = float(width)
                self.mode = "tf" if row == "D2TF" else "roll"

            def kappa(self):
                return torch.nn.functional.softplus(self.log_kappa)

            def embed(self, a):
                """the action embedding of one step (B, 1, 10) from the actions (B, 1, 1)"""
                return self.action_encoder(a.float())

            def step(self, s, v, a0, e):
                v = v + a0 + self.width * torch.tanh(self.predictor(s, v, e))
                return s + v, v

            def shared_state(self):
                out = {f"action_encoder.{k}": t for k, t in self.action_encoder.state_dict().items()}
                out.update({f"core.{k}": t for k, t in self.predictor.core.state_dict().items()})
                return out
        _S["D2M"] = D2Model
    return _S["D2M"]


def build(kind, arm, seed, M0=None):
    torch, nn, PM, M = modules()
    if arm not in ROWS:
        return (M0 or PM).build(kind, arm, seed)
    assert kind == "PT", "D2 rows are PT rows"
    width, kappa0, _ = row_params(arm)
    return model_class()(arm, seed, width, kappa0)


def rollout(model, q, action, t0, n):
    """n self-fed steps from the real frames t0-3, t0-2, t0-1 -> predicted frames t0 .. t0+n-1 (B, n, 196, 384)"""
    torch = _S["torch"]
    s, v, a0r = start_state(q, t0)
    a0 = gate(a0r, model.kappa())
    out = []
    for k in range(n):
        s, v = model.step(s, v, a0, model.embed(action[:, t0 - 1 + k: t0 + k]))
        out.append(s)
    return torch.stack(out, 1), v


def one_step(model, q, action, t):
    s, v, a0r = start_state(q, t)
    return model.step(s, v, gate(a0r, model.kappa()), model.embed(action[:, t - 1: t]))[0]


def d2_loss(model, sigreg, x, action, encode=None, **kw):
    """lehami_loss's place: x (B, T, 196, 384) standardized tokens (encode is the identity here), action (B, T, 1); frames 4..11"""
    torch = _S["torch"]
    F = torch.nn.functional
    if not hasattr(model, "mode"):
        return _S["lehami_loss"](model, sigreg, x, action, encode=encode, **kw)
    B, T = x.shape[:2]
    q = x.reshape(B, T, model.n, -1).float()
    if model.mode == "roll":
        pred, v = rollout(model, q, action, 4, 8)
        terms = [F.mse_loss(pred[:, k], q[:, 4 + k]) for k in range(8)]
        s_last = pred[:, -1]
    else:
        terms, preds = [], []
        for f in range(4, 12):
            preds.append(one_step(model, q, action, f))
            terms.append(F.mse_loss(preds[-1], q[:, f]))
        s_last = preds[-1]
        v = q[:, 11] - q[:, 10]
    loss = torch.stack(terms).mean()
    z = loss.new_zeros(())
    return {"loss": loss, "pred_loss": loss, "pos_loss": loss, "mom_loss": z, "sigreg_loss": z, "std_p": v.detach().float().std(), "std_q": s_last.detach().float().std(),
            "terms": terms}


def setup():
    """pw_train with the views; returns (pw_common, pw_train)"""
    if "setup" in _S:
        return _S["P"], _S["TR"]
    torch, nn, PM, M = modules()
    import pw_train as TR
    import pw_common as P
    _S["lehami_loss"] = TR.C.lehami_loss
    TR.C = view(TR.C, lehami_loss=d2_loss)
    TR.M = view(PM, build=lambda kind, arm, seed: build(kind, arm, seed, PM), ARMS=tuple(PM.ARMS) + ROWS, M=PM.M)
    base_write = TR.P.write_json

    def write_json(path, obj):
        if Path(path).name == "config.json" and isinstance(obj, dict) and "code_sha256" in obj and obj.get("arm") in ROWS:
            obj = dict(obj)
            width, kappa0, units = row_params(obj["arm"])
            obj["code_sha256"] = dict(obj["code_sha256"], **{"ldr_d2.py": sha256(__file__)})
            obj["row"] = {"D2": "D2: LDR's integrator (A, 0.3 A) with PT-C's network, rollout loss", "D2TF": "D2-TF: D2 with teacher forcing (3.3)",
                          "D2raw": "D2-raw: D2 with the code's 0.5 and 0.15 (15.3)"}[obj["arm"]]
            obj["ldr"] = {"width": width, "kappa_0": kappa0, "units": units, "mode": "tf" if obj["arm"] == "D2TF" else "roll",
                          "state": "s = q_{t-1}, v = q_{t-1} - q_{t-2}, a0_raw = q_{t-1} - 2 q_{t-2} + q_{t-3}; a0 = a0_raw^3 / (a0_raw^2 + kappa^2)",
                          "step": "v <- v + a0 + width tanh(f(s, v)), s <- s + v", "loss": "token MSE, frames 4-11, averaged", "f": "PT-C's input Linear, core, output Linear(394, 384) at 0"}
        return base_write(path, obj)
    TR.P = view(TR.P, write_json=write_json)
    _S.update(P=P, TR=TR, setup=True)
    return P, TR


def fresh(p):
    p = Path(p)
    if p.exists():
        raise SystemExit(f"{p} exists: never overwritten")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def write(path, rec):
    path = fresh(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    print(f"{path}: passed {rec.get('passed')}", flush=True)
    return 0 if rec.get("passed", True) else 3


def cmd_units(a):
    import numpy as np
    P, TR = setup()
    torch = _S["torch"]
    torch.set_num_threads(a.threads)
    dev = torch.device("cpu")
    ds = TR.Clips(14, "PT", "stored", a.max_videos or P.N_TRAIN)
    tr, _ = TR.C.split_clips(len(ds), a.seed)
    rng = np.random.default_rng(0)
    pick = sorted(int(i) for i in rng.choice(np.asarray(tr), size=min(a.clips, len(tr)), replace=False))
    std = TR.Standardize("PT", dev)
    edges = np.logspace(math.log10(HLO), math.log10(HHI), HBINS + 1)
    hist = np.zeros(HBINS + 2, np.int64)
    n, over05, over015 = 0, 0, 0
    for s0 in range(0, len(pick), a.bs):
        batch = torch.utils.data.default_collate([ds[i] for i in pick[s0: s0 + a.bs]])
        q = std(batch["tok"]).double()
        d = (q[:, 2:] - 2 * q[:, 1:-1] + q[:, :-2]).abs().reshape(-1).numpy()
        hist += np.concatenate([[int((d < HLO).sum())], np.histogram(d, bins=edges)[0], [int((d >= HHI).sum())]])
        n += d.size
        over05 += int((d > 0.5).sum())
        over015 += int((d > 0.15).sum())
    cum = np.cumsum(hist)
    j = int(np.searchsorted(cum, Q_UNITS / 100.0 * n))
    A = float(edges[min(j, HBINS)]) if 1 <= j <= HBINS else float("nan")
    lst = json.dumps(pick)
    rec = {"what": "D2's width and kappa_0 (design 15.2): |q_t - 2 q_{t-1} + q_{t-2}| of the standardized tokens of training clips", "seed_of_split": a.seed,
           "clips": len(pick), "clip_list": pick, "clip_list_sha256": hashlib.sha256(lst.encode()).hexdigest(),
           "drawn_from": "lh_common.split_clips(len(Clips(14, PT, stored)), seed)'s training side, default_rng(0).choice without replacement", "values": int(n),
           "quantile": Q_UNITS, "A": A, "kappa_0": KAPPA_RATIO * A, "share_above_0.5": over05 / n if n else None, "share_above_0.15": over015 / n if n else None,
           "histogram": {"bins": HBINS, "lo": HLO, "hi": HHI, "relative_bin_width": float(edges[1] / edges[0] - 1), "below_lo": int(hist[0]), "above_hi": int(hist[-1])},
           "tokens": TR.file_record(P.STORE / "train_tokens.npy", sha=not a.no_sha), "stats": TR.file_record(P.STORE / "token_stats.npz"),
           "max_videos": a.max_videos, "code_sha256": sha256(__file__)}
    rec["passed"] = bool(math.isfinite(A) and A > 0 and hist[-1] == 0)
    return write(a.out, rec)


def real_batch(TR, P, n=2, max_videos=0):
    torch = _S["torch"]
    dev = torch.device("cpu")
    ds = TR.Clips(14, "PT", "stored", max_videos or P.N_TRAIN)
    tr, _ = TR.C.split_clips(len(ds), 2)
    batch = torch.utils.data.default_collate([ds[i] for i in tr[:n]])
    return TR.prepare(batch, dev, TR.Standardize("PT", dev))


def cmd_vinit(a):
    P, TR = setup()
    torch = _S["torch"]
    x, act = real_batch(TR, P, max_videos=a.max_videos)
    m = build("PT", "D2", 2)
    B, T = x.shape[:2]
    q = x.reshape(B, T, 196, -1).double().float()
    with torch.no_grad():
        pred, _ = rollout(m, q, act, 4, 8)
        s, v, a0r = (t.clone() for t in start_state(q, 4))
        a0 = gate(a0r, torch.nn.functional.softplus(m.log_kappa))
        ref = []
        for _ in range(8):
            v = v + a0
            s = s + v
            ref.append(s)
        ref = torch.stack(ref, 1)
        rel = float((pred - ref).abs().max() / ref.abs().max())
    return write(a.out, {"check": "V-init-D2 (3.1)", "rel": rel, "rule": "initial weights: the rollout = s <- s + (v <- v + a0) computed apart, relative 1e-6",
                         "passed": bool(rel <= 1e-6)})


def cmd_vfd(a):
    import numpy as np
    P, TR = setup()
    x, _ = real_batch(TR, P, max_videos=a.max_videos)
    B, T = x.shape[:2]
    q = x.reshape(B, T, 196, -1).float()
    qn = q.numpy()
    ok = True
    for t in range(3, T):
        s, v, a0r = start_state(q, t)
        ok = ok and np.array_equal(s.numpy(), qn[:, t - 1]) and np.array_equal(v.numpy(), qn[:, t - 1] - qn[:, t - 2]) \
            and np.array_equal(a0r.numpy(), qn[:, t - 1] - 2 * qn[:, t - 2] + qn[:, t - 3])
    return write(a.out, {"check": "V-fd (9)", "starts": list(range(3, T)), "rule": "s, v, a0_raw = the finite differences of the real frames, bit for bit (numpy)",
                         "passed": bool(ok)})


def cmd_vtf(a):
    P, TR = setup()
    torch = _S["torch"]
    x, act = real_batch(TR, P, max_videos=a.max_videos)
    m2 = build("PT", "D2", 2)
    mt = build("PT", "D2TF", 2)
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        w = {k: (t + 1e-3 * torch.randn(t.shape, generator=g) if t.is_floating_point() else t) for k, t in m2.state_dict().items()}
        m2.load_state_dict(w)
        mt.load_state_dict(w)
        o2 = d2_loss(m2, None, x, act)
        ot = d2_loss(mt, None, x, act)
        B, T = x.shape[:2]
        q = x.reshape(B, T, 196, -1).float()
        inputs_ok = all(torch.equal(start_state(q, f)[1], q[:, f - 1] - q[:, f - 2]) for f in range(4, 12))
    rec = {"check": "V-tf (9)", "first_term_bit_equal": bool(torch.equal(o2["terms"][0], ot["terms"][0])), "later_terms_differ": bool(not torch.equal(o2["terms"][3], ot["terms"][3])),
           "inputs_are_real_differences": bool(inputs_ok), "rule": "D2-TF's step inputs are the real differences; its first loss term = D2's first term (same weights)"}
    rec["passed"] = rec["first_term_bit_equal"] and rec["inputs_are_real_differences"] and rec["later_terms_differ"]
    return write(a.out, rec)


ALLOWED = {"arm", "parameters", "code_sha256", "row", "ldr", "started_utc", "device"}


def cmd_vrecipe(a):
    run = Path(a.run)
    c, r = json.load(open(run / "config.json")), json.load(open(a.ref_config))
    diff = sorted(k for k in set(c) | set(r) if c.get(k) != r.get(k))
    bad = [k for k in diff if k not in ALLOWED]
    torch, _, PM, _ = modules()
    setup()
    mc = PM.build("PT", "C", c["seed"])
    md = build("PT", c["arm"], c["seed"])
    sc, sd = mc.state_dict(), md.state_dict()
    keys = [k for k in sc if k.startswith(("action_encoder.", "predictor.core.", "predictor.inp."))]
    neq = [k for k in keys if not torch.equal(sc[k], sd.get(k, torch.empty(0)))]
    changed = sorted(k for k in r.get("code_sha256", {}) if c.get("code_sha256", {}).get(k) != r["code_sha256"][k])
    rec = {"check": "V-recipe-D2 (9)", "run": str(run.resolve()), "ref_config": str(a.ref_config), "keys_differing": diff, "not_allowed": bad, "allowed": sorted(ALLOWED),
           "shared_tensors_equal": c.get("shared_tensors_sha256") == r.get("shared_tensors_sha256"), "initial_weights_unequal_vs_ptc": neq,
           "tensors_compared": len(keys), "code_files_changed_from_ptc": changed, "seed": c.get("seed")}
    rec["passed"] = bool(not bad and rec["shared_tensors_equal"] and not neq and not changed and c.get("arm") in ROWS)
    return write(a.out, rec)


def main(argv=None):
    import argparse
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("train", "bench"):
        _, TR = setup()
        if argv[0] == "bench":
            raise SystemExit("bench: use 'ldr_d2.py dbench' (pw_train's bench measures PT-A)")
        return TR.main(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("units")
    u.add_argument("--seed", type=int, required=True)
    u.add_argument("--out", required=True)
    u.add_argument("--clips", type=int, default=N_UNITS)
    u.add_argument("--bs", type=int, default=8)
    u.add_argument("--threads", type=int, default=4)
    u.add_argument("--max_videos", type=int, default=0)
    u.add_argument("--no_sha", action="store_true")
    for name in ("vinit", "vfd", "vtf"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True)
        p.add_argument("--max_videos", type=int, default=0)
    r = sub.add_parser("vrecipe")
    r.add_argument("--run", required=True)
    r.add_argument("--ref-config", dest="ref_config", required=True)
    r.add_argument("--out", required=True)
    b = sub.add_parser("dbench")
    b.add_argument("--arm", required=True, choices=ROWS)
    b.add_argument("--batch", type=int, default=4)
    b.add_argument("--clip", type=int, default=14)
    b.add_argument("--steps", type=int, default=500)
    b.add_argument("--out", required=True)
    b.add_argument("--device", default="cuda")
    b.add_argument("--workers", type=int, default=6)
    b.add_argument("--max_videos", type=int, default=0)
    a = ap.parse_args(argv)
    if a.cmd == "dbench":
        P, TR = setup()
        torch = _S["torch"]
        out = fresh(a.out)
        res = TR.bench(a.batch, a.clip, a.steps, torch.device(a.device), a.workers, "stored", kind="PT", arm=a.arm, n_videos=a.max_videos or P.N_TRAIN)
        res.update(bench_of=f"ldr_d2.py dbench (pw_train.bench with arm {a.arm}: the trained arm)", code_sha256={"ldr_d2.py": sha256(__file__), "pw_train.py": sha256(TR.__file__)})
        P.write_json(out, res)
        print(json.dumps({k: res.get(k) for k in ("arm", "batch", "clip", "steps", "real_step_s", "peak_gib", "projected_hours", "finite")}), flush=True)
        return 0
    return {"units": cmd_units, "vinit": cmd_vinit, "vfd": cmd_vfd, "vtf": cmd_vtf, "vrecipe": cmd_vrecipe}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
