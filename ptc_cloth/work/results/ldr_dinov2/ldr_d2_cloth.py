"""LDR on frozen DINOv2, row D2-cloth: LDR's integrator with PT-C's network on the mid4 cloth tokens (design results/lab/design/20261208_ldr_dinov2/design.md
2, 3.1, 3.5, 4.3, 15.2; the user's request for the cloth baseline, Lab 2026-12-08; Coder2). dino_wm env, GPU (CPU for tests, units and checks), cwd
thread0-clothsize with repro/env.sh sourced.

The dynamics are LDR's public code itself (the user's word in the Coder2 session, 2026-12-08 ~16:0xZ, "LDR 써"): every rollout and one step here calls
LDR.rollout of the public repository <LDR_REPO>/ldr/model.py unchanged (Adobe Research License, noncommercial research only; no line of it is copied, bytecode
is not written into it), as the passed V-code (ldr_vcode.py, design 15.6) does: LDR.rollout runs on a holder object with n_kp = 196, cdim = 384, this model's
log_kappa and a _residual that is A tanh(f) with PT-C's network and the step's action (LDR.rollout calls _residual once per step, in order). The model.py
sha256 must equal the one the passed V-code recorded (<DINO_WORK>/runs/ldr/pw/v_code.json). ldr_d2.py's gate and start_state (passed) are used only in the
independent check (vinit). The PT-C cloth trainer lc6p_train.py (passed) is run on the mid4 inputs (m4_train.swap) with views, as pm_f2:
  lc6p_train.M -> lc6p_models with build() also making D2c (ARMS listing it)
  lc6p_train.C -> lh_common with lehami_loss() replaced by d2c_loss() for D2c models (train step and validation)
  lc6p_train.P -> lc6p_common with write_json() adding the row's fields to config.json
so the data, split (split_clips(n, seed)), batch order, standardization, AdamW lr 5e-5 wd 1e-3, warm-up then cosine, clip 1.0, fp32, 61,170 steps, batch 8,
clip 13 and the five checkpoints are PT-C mid4's. The only changed cells are the dynamics and the loss.
Model: lc6p_models.build("PT", "C", seed) (action embedding, core, input Linear: bit-equal to C's of the seed), then the output Linear is replaced by
  Linear(394, 384) with weight and bias 0, and log_kappa (a scalar, softplus) is added. f_i = out(core(inp([s_i, v_i, e(u)]))).
Dynamics (3.1, computed inside LDR.rollout): from frames t-3, t-2, t-1: s = q_{t-1}, v = q_{t-1} - q_{t-2}, a0_raw = q_{t-1} - 2 q_{t-2} + q_{t-3},
  a0 = a0_raw^3 / (a0_raw^2 + kappa^2) (fixed over the rollout); step: v <- v + a0 + A tanh(f(s, v)), s <- s + v. The action of the step into frame f is a_{f-1}.
  A = the 99th percentile of |q_t - 2 q_{t-1} + q_{t-2}| of the mid4 training tokens (15.2: units, <runs>/d2_cloth_units.json), kappa_0 = 0.3 A.
Loss: the self-fed rollout from the real frames 1, 2, 3 to frames 4..10 (7 steps: the target frames of C's q term), token MSE per frame, averaged. No
  momentum term (the returned dict has lh_common.LOG_KEYS; loss = pred_loss = pos_loss; mom_loss and sigreg_loss 0).
Evaluation (4.3): the C evaluation (lc6p_eval, passed) through pm_eval (passed) with the row D2c added and lc6p_eval.run_batch replaced by d2c_run_batch:
  rollout from the real frames 1-3 to frames 4..12, one step of frame k from the real frames k-3..k-1; the same tokens, decoder pair and measure as C.
  Files <runs>/eval/D2c_s0_e26..e30.npz (pm_report reads them with --pm_runs <runs>, the row patched in as for R1).
Commands:
  units    (CPU) 15.2 on the mid4 cache: 2,000 training clips (split_clips(len, 0)'s training side, default_rng(0)) -> <runs>/d2_cloth_units.json
  vinit    V-init: at the initial weights the LDR rollout equals the two lines with f = 0 computed apart (relative 1e-6); with a small random output Linear
           it equals ldr_d2's equations computed apart (relative 1e-5) and the evaluation's run_batch equals the training rollout
  train    the lc6p_train command for D2c (and <out>/mid4_inputs.json as m4_train)
  vrecipe  the run's config.json against C mid4 seed 0's: only the row's fields differ; action embedding, core and the input Linear bit-equal to C's
  eval     --step S: pm_eval eval of one checkpoint;  vframe --step S [--png DIR]: pm_eval vframe;  vframe_eye --step S: pm_eval_v3 vframe_eye
usage (cwd thread0-clothsize, env sourced):
  CUDA_VISIBLE_DEVICES= python results/ldr_dinov2/ldr_d2_cloth.py units
  python results/ldr_dinov2/ldr_d2_cloth.py train --seed 0 [--resume]
  python results/ldr_dinov2/ldr_d2_cloth.py eval --step 61170
"""
import hashlib
import json
import math
import os
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "results" / "cloth_mid4"))
import ldr_d2 as D2  # noqa: E402  (passed, unchanged: gate, start_state)

ARM = "D2c"
RUNS = Path(os.environ.get("LDR_CLOTH_RUNS") or ROOT / "runs" / "ldr" / "d2_cloth")
UNITS = Path(os.environ.get("LDR_CLOTH_UNITS") or RUNS / "d2_cloth_units.json")
TRAIN = Path(os.environ.get("LDR_CLOTH_TRAIN") or ROOT / "train_runs" / "ldr" / "D2c_s0")
C_REF = Path(os.environ.get("LDR_CLOTH_CREF") or ROOT / "train_runs" / "cloth_mid4" / "PTC_s0" / "config.json")
N_UNITS, Q_UNITS = 2000, 99.0
HBINS, HLO, HHI = 400_000, 1e-7, 1e3
KAPPA_RATIO = 0.3
T_LOSS = (4, 7)                                    # first predicted frame, number of self-fed steps (frames 4..10)
_S = {}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def view(mod, **over):
    return D2.view(mod, **over)


def modules():
    """(torch, nn, lc6p_common, lc6p_train, lc6p_models) after the mid4 swap"""
    if "M" not in _S:
        import m4_train as MT
        P, LT = MT.swap()
        import torch
        from torch import nn
        _S.update(torch=torch, nn=nn, P=P, LT=LT, M=LT.M, MT=MT, lehami_loss=LT.C.lehami_loss)
    return _S["torch"], _S["nn"], _S["P"], _S["LT"], _S["M"]


def units_values():
    j = json.load(open(UNITS))
    return float(j["A"]), float(j["kappa_0"]), {"path": str(UNITS), "sha256": sha256(UNITS)}


LDR_REPO = Path(os.environ.get("LDR_REPO") or ROOT / "LDR")
V_CODE = Path(os.environ.get("LDR_VCODE") or ROOT / "runs" / "ldr" / "pw" / "v_code.json")


def ldr_class():
    """LDR of the public repository (unchanged), only if its model.py is the one the passed V-code checked"""
    if "LDR" not in _S:
        model_py = LDR_REPO / "ldr" / "model.py"
        want = json.load(open(V_CODE))
        if not want.get("passed") or sha256(model_py) != want["ldr_model_sha256"]:
            raise SystemExit(f"{model_py}: not the file the passed V-code ({V_CODE}) checked")
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(LDR_REPO))
        from ldr.model import LDR
        assert Path(sys.modules["ldr.model"].__file__).resolve() == model_py.resolve()
        _S.update(LDR=LDR, ldr_record={"repo": str(LDR_REPO), "commit": want.get("ldr_commit"), "model_py_sha256": want["ldr_model_sha256"]})
    return _S["LDR"]


class Holder:
    """what LDR.rollout reads from self: num_pred, n_kp, cdim, log_kappa, _residual"""

    def __init__(self, model, actions):
        self.num_pred, self.n_kp, self.cdim = actions.shape[1], 196, 384
        self.log_kappa = model.log_kappa
        self.model, self.actions, self.k = model, actions, 0

    def _residual(self, s, v):
        torch = _S["torch"]
        B = s.shape[0]
        e = self.actions[:, self.k: self.k + 1]
        self.k += 1
        f = self.model.predictor(s.view(B, 196, 384), v.view(B, 196, 384), e)
        return (self.model.width * torch.tanh(f)).reshape(B, -1)


def model_classes():
    torch, nn, P, LT, M = modules()
    if "Net" not in _S:
        class D2cNet(nn.Module):
            """PT-C's input Linear and core with a 384-wide output Linear (0 at first)"""

            def __init__(self, core, inp):
                super().__init__()
                self.core, self.inp = core, inp
                self.out = nn.Linear(M.DIM, M.VIS)
                with torch.no_grad():
                    self.out.weight.zero_()
                    self.out.bias.zero_()

            def forward(self, s, v, e):
                return self.out(self.core(self.inp(torch.cat([s, v, e.expand(-1, s.shape[1], -1)], -1))))
        _S["Net"] = D2cNet
    return _S["Net"]


def build(kind, arm, seed, M0=None):
    torch, nn, P, LT, M = modules()
    M0 = M0 or M
    if arm != ARM:
        return M0.build(kind, arm, seed)
    assert kind == "PT", "D2c is a PT row"
    width, kappa0, _ = units_values()
    Net = model_classes()
    m = M0.build("PT", "C", seed)                  # action embedding, core, input Linear as C's of the seed (m.arm stays "C": shared_state)
    pr = m.predictor
    m.predictor = Net(pr.core, pr.inp)
    m.log_kappa = nn.Parameter(torch.tensor(math.log(math.expm1(kappa0))))
    m.width = float(width)
    m.mode = "d2c"
    return m


def rollout(model, q, emb, t0, n):
    """LDR.rollout, n self-fed steps from the real frames t0-3, t0-2, t0-1 -> frames t0..t0+n-1 (B, n, 196, 384); emb (B, T, 10) embedded actions"""
    h = Holder(model, emb[:, t0 - 1: t0 - 1 + n])
    out = ldr_class().rollout(h, q[:, t0 - 3: t0], n)
    assert h.k == n
    return out


def d2c_loss(model, sigreg, x, action, encode=None, **kw):
    """lehami_loss's place: x (B, T, 196, 384) standardized tokens, action (B, T, 30)"""
    torch = _S["torch"]
    if not hasattr(model, "mode"):
        return _S["lehami_loss"](model, sigreg, x, action, encode=encode, **kw)
    B, T = x.shape[:2]
    q = x.reshape(B, T, 196, -1).float()
    emb = model.action_encoder(action.float())          # (B, T, 10)
    t0, n = T_LOSS
    assert T >= t0 + n
    pred = rollout(model, q, emb, t0, n)
    loss = torch.stack([torch.nn.functional.mse_loss(pred[:, k], q[:, t0 + k]) for k in range(n)]).mean()
    z = loss.new_zeros(())
    return {"loss": loss, "pred_loss": loss, "pos_loss": loss, "mom_loss": z, "sigreg_loss": z, "std_p": (pred[:, -1] - pred[:, -2]).detach().float().std(),
            "std_q": pred[:, -1].detach().float().std()}


def d2c_run_batch(model, Z, A):
    """lc6p_eval.run_batch's place: Z (b, 13, 196 x 384) standardized, A (b, 13, 10) action embeddings -> rollout (b, 9, D) and one step (b, 9, D) of frames 4..12"""
    torch = _S["torch"]
    with torch.no_grad():
        b = Z.shape[0]
        q = Z.reshape(b, Z.shape[1], 196, -1)
        roll = rollout(model, q, A, 4, 9)
        one = [rollout(model, q, A, k, 1)[:, 0] for k in range(4, 13)]
        return roll.reshape(b, 9, -1), torch.stack(one, 1).reshape(b, 9, -1)


def setup():
    """lc6p_train's modules with D2c; returns (lc6p_common, lc6p_train)"""
    torch, nn, P, LT, M = modules()
    if "setup" in _S:
        return P, LT
    LT.M = view(M, build=lambda kind, arm, seed: build(kind, arm, seed, M), ARMS=tuple(M.ARMS) + (ARM,))
    LT.C = view(LT.C, lehami_loss=d2c_loss)
    base_write = LT.P.write_json

    def write_json(path, obj):
        if Path(path).name == "config.json" and isinstance(obj, dict) and "code_sha256" in obj and obj.get("arm") == ARM:
            obj = dict(obj)
            width, kappa0, units = units_values()
            obj["code_sha256"] = dict(obj["code_sha256"], **{"ldr_d2_cloth.py": sha256(__file__), "ldr_d2.py": sha256(D2.__file__), "m4_train.py": sha256(_S["MT"].__file__)})
            obj["row"] = "D2-cloth: LDR's integrator (A, 0.3 A) with PT-C's network on the mid4 tokens, rollout loss; C mid4's recipe"
            obj["ldr"] = {"width": width, "kappa_0": kappa0, "units": units, "loss": "token MSE, rollout from frames 1-3 to frames 4-10, averaged",
                          "step": "LDR.rollout: v <- v + a0 + width tanh(f(s, v)), s <- s + v", "public_code": (ldr_class(), _S["ldr_record"])[1]}
        return base_write(path, obj)
    LT.P = view(LT.P, write_json=write_json)
    _S["setup"] = True
    return P, LT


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
    torch, nn, P, LT, M = modules()
    torch.set_num_threads(a.threads)
    ds = LT.Clips(13)
    tr, _ = LT.C.split_clips(len(ds), 0)
    rng = np.random.default_rng(0)
    pick = sorted(int(i) for i in rng.choice(np.asarray(tr), size=min(a.clips, len(tr)), replace=False))
    std = LT.Standardize("PT", torch.device("cpu"))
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
        if s0 % (a.bs * 25) == 0:
            print(f"units {s0 + a.bs}/{len(pick)}", flush=True)
    cum = np.cumsum(hist)
    j = int(np.searchsorted(cum, Q_UNITS / 100.0 * n))
    A = float(edges[min(j, HBINS)]) if 1 <= j <= HBINS else float("nan")
    rec = {"what": "D2-cloth's width and kappa_0 (design 15.2) on the mid4 training tokens", "clips": len(pick), "clip_list": pick,
           "clip_list_sha256": hashlib.sha256(json.dumps(pick).encode()).hexdigest(),
           "drawn_from": "lh_common.split_clips(len(lc6p_train.Clips(13)), 0)'s training side (mid4 cache), default_rng(0).choice without replacement",
           "values": int(n), "quantile": Q_UNITS, "A": A, "kappa_0": KAPPA_RATIO * A, "share_above_0.5": over05 / n if n else None,
           "share_above_0.15": over015 / n if n else None,
           "histogram": {"bins": HBINS, "lo": HLO, "hi": HHI, "relative_bin_width": float(edges[1] / edges[0] - 1), "below_lo": int(hist[0]), "above_hi": int(hist[-1])},
           "cache_index_sha256": sha256(P.CACHE / "index.json"), "stats_sha256": sha256(P.STATS), "code_sha256": sha256(__file__)}
    rec["passed"] = bool(math.isfinite(A) and A > 0 and hist[-1] == 0)
    return write(a.out or UNITS, rec)


def real_batch(n=2):
    torch, nn, P, LT, M = modules()
    ds = LT.Clips(13)
    tr, _ = LT.C.split_clips(len(ds), 0)
    batch = torch.utils.data.default_collate([ds[i] for i in tr[:n]])
    return LT.prepare(batch, torch.device("cpu"), LT.Standardize("PT", torch.device("cpu")))


def reference(model, q, emb, n):
    """the design's two lines computed apart (ldr_d2's gate and start_state), from frames 1-3"""
    torch = _S["torch"]
    s, v, a0r = (t.clone() for t in D2.start_state(q, 4))
    a0 = D2.gate(a0r, torch.nn.functional.softplus(model.log_kappa))
    out = []
    for k in range(n):
        v = v + a0 + model.width * torch.tanh(model.predictor(s, v, emb[:, 3 + k: 4 + k]))
        s = s + v
        out.append(s)
    return torch.stack(out, 1)


def cmd_vinit(a):
    P, LT = setup()
    torch = _S["torch"]
    x, act = real_batch()
    m = build("PT", ARM, 0)
    m.eval()
    B, T = x.shape[:2]
    q = x.reshape(B, T, 196, -1).float()
    rel = lambda a_, b_: float((a_ - b_).abs().max() / b_.abs().max())
    with torch.no_grad():
        emb = m.action_encoder(act.float())
        r0 = rel(rollout(m, q, emb, 4, 9), reference(m, q, emb, 9))
        g = torch.Generator().manual_seed(7)
        m.predictor.out.weight.copy_(torch.randn(m.predictor.out.weight.shape, generator=g) * 1e-2)
        pred = rollout(m, q, emb, 4, 9)
        r1 = rel(pred, reference(m, q, emb, 9))
        r2, one = d2c_run_batch(m, x.reshape(B, T, -1), emb)
        eval_same = bool(torch.equal(r2.reshape(B, 9, 196, -1), pred) and torch.equal(one[:, 0], r2[:, 0]))
    return write(a.out or RUNS / "v_init.json", {"check": "V-init (3.1) on mid4 with LDR's rollout", "rel_f0": r0, "rel_nonzero_f": r1,
                                                 "evaluation_rollout_equals_training_rollout": eval_same, "public_code": _S["ldr_record"],
                                                 "passed": bool(r0 <= 1e-6 and r1 <= 1e-5 and eval_same)})


def train_argv(seed, out, resume=False, extra=()):
    return ["train", "--kind", "PT", "--arm", ARM, "--seed", str(seed), "--batch", "8", "--clip", "13", "--out", str(out)] + (["--resume"] if resume else []) + list(extra)


def cmd_train(a):
    P, LT = setup()
    out = Path(a.out or TRAIN)
    rec = out / "mid4_inputs.json"
    if not rec.exists():
        P.write_json(rec, _S["MT"].inputs_record())
    elif not a.resume:
        raise SystemExit(f"{rec} exists: use --resume or another --out")
    return LT.main(train_argv(a.seed, out, a.resume, a.rest))


ALLOWED = {"arm", "parameters", "code_sha256", "row", "ldr", "started_utc", "device", "host"}


def cmd_vrecipe(a):
    P, LT = setup()
    torch = _S["torch"]
    run = Path(a.run or TRAIN)
    c, r = json.load(open(run / "config.json")), json.load(open(a.ref_config or C_REF))
    diff = sorted(k for k in set(c) | set(r) if c.get(k) != r.get(k))
    bad = [k for k in diff if k not in ALLOWED]
    mc = _S["M"].build("PT", "C", c["seed"])
    md = build("PT", ARM, c["seed"])
    sc, sd = mc.state_dict(), md.state_dict()
    keys = [k for k in sc if k.startswith(("action_encoder.", "predictor.core.", "predictor.inp."))]
    neq = [k for k in keys if not torch.equal(sc[k], sd.get(k, torch.empty(0)))]
    changed = sorted(k for k in r.get("code_sha256", {}) if c.get("code_sha256", {}).get(k) != r["code_sha256"][k])
    rec = {"check": "V-recipe: D2-cloth against C mid4 seed 0", "run": str(run.resolve()), "keys_differing": diff, "not_allowed": bad,
           "shared_tensors_equal": c.get("shared_tensors_sha256") == r.get("shared_tensors_sha256"), "initial_weights_unequal_vs_c": neq, "tensors_compared": len(keys),
           "code_files_changed_from_c": changed, "seed": c.get("seed")}
    rec["passed"] = bool(not bad and rec["shared_tensors_equal"] and keys and not neq and not changed and c.get("arm") == ARM)
    return write(a.out or RUNS / "v_recipe.json", rec)


def eval_module():
    """pm_eval (passed) with the row D2c: its setup imports this module and lc6p_eval, whose run_batch becomes d2c_run_batch"""
    sys.path.insert(0, str(ROOT / "results" / "ptc_mech"))
    import pm_eval_v3 as V3                       # eval, vframe (pm_eval's) and vframe_eye
    V1 = V3.V1
    V1.ROWS[ARM] = "ldr_d2_cloth"
    orig = V1.setup

    def setup_row(row):
        E = orig(row)
        if row == ARM:
            mod = sys.modules["ldr_d2_cloth"]
            E.run_batch = mod.d2c_run_batch
        return E
    V1.setup = setup_row
    return V3


def check_units(run):
    """the evaluation's width must be the training's: the units file here is the one config.json records"""
    cfg = json.load(open(Path(run) / "config.json"))
    if cfg.get("arm") != ARM or cfg["ldr"]["units"]["sha256"] != sha256(UNITS):
        raise SystemExit(f"{run}: not a {ARM} run made with {UNITS}")


def cmd_eval(a):
    run = Path(a.run or TRAIN)
    check_units(run)
    V3 = eval_module()
    k = V1_KS[a.step]
    out = a.out or {"eval": RUNS / "eval" / f"{ARM}_s0_e{k}.npz", "vframe": RUNS / "vframe", "vframe_eye": RUNS / "vframe_eye"}[a.cmd]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    argv = [a.cmd, "--row", ARM, "--run", str(run), "--step", str(a.step), "--device", a.device, "--out_dir" if a.cmd == "vframe" else "--out", str(out)]
    if a.max_eps and a.cmd != "vframe_eye":
        argv += ["--max_eps", str(a.max_eps)]
    if a.cmd == "vframe" and a.png:
        argv += ["--png", a.png]
    return V3.main(argv)


V1_KS = {53014: 26, 55053: 27, 57092: 28, 59131: 29, 61170: 30}


def main(argv=None):
    import argparse
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("units")
    u.add_argument("--out", default="")
    u.add_argument("--clips", type=int, default=N_UNITS)
    u.add_argument("--bs", type=int, default=8)
    u.add_argument("--threads", type=int, default=4)
    vi = sub.add_parser("vinit")
    vi.add_argument("--out", default="")
    t = sub.add_parser("train")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--out", default="")
    t.add_argument("--resume", action="store_true")
    r = sub.add_parser("vrecipe")
    r.add_argument("--run", default="")
    r.add_argument("--ref-config", dest="ref_config", default="")
    r.add_argument("--out", default="")
    for name in ("eval", "vframe", "vframe_eye"):
        e = sub.add_parser(name)
        e.add_argument("--run", default="")
        e.add_argument("--step", type=int, required=True, choices=sorted(V1_KS))
        e.add_argument("--out", default="")
        e.add_argument("--device", default="cuda")
        e.add_argument("--max_eps", type=int, default=0)
        e.add_argument("--png", default="")
    a, rest = ap.parse_known_args(argv)
    if a.cmd == "train":
        a.rest = rest
    elif rest:
        raise SystemExit(f"unknown arguments {rest}")
    return {"units": cmd_units, "vinit": cmd_vinit, "train": cmd_train, "vrecipe": cmd_vrecipe, "eval": cmd_eval, "vframe": cmd_eval, "vframe_eye": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
