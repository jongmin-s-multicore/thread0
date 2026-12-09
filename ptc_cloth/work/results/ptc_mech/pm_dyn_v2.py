"""Version 2 of pm_dyn.py (sent for V, not changed; Designer 2026-12-08 ~13:25Z, plan 3 read as meant: velocities of the same frame are compared):
  p_int(f) is now the model's p state at frame f, the p' = p + dp of the step that made f (OL and TF); it is compared with v_pred(f) and v_GT(f) and is
  the p of the fit. The p that entered that step (version 1's p_int, the velocity at f - 1) is kept as p_in and compared with v_GT(f - 1)
  (= p_causal_last(x_{f-4..f-1})) as a narrative quantity. Outputs go to runs/ptc_mech/dyn_v2. The rest is version 1; its description follows (where it
  says "p_int(f) = the p that entered the step into f", read "p_in").
The learned dynamics of the fully trained PT-C (inference only): E1 velocities, E2 removing p, E3 scaling p, E4 SG reset, E5 persistence (plan
results/lab/design/20261208_ptc_dynamics/plan.md, ebdc8fa8, sections 1-5, 9, 12; Lab and Designer 2026-12-08; Coder1). dino_wm env, CPU
(CUDA_VISIBLE_DEVICES=), cwd thread0-clothsize with repro/env.sh sourced; eight torch threads. The passed pm_p_roll.py (setup("mid4"), load_set, Row, rollout,
draw_px; SHA256SUMS_pm_p) and pm_p.py (d_of, VREAD) are imported unchanged.

Names: q = the visual latent (the standardized DINOv2 patch tokens, C's mid4 statistics), p = the dynamic latent. PT-C's step (lc6p_models.FreePredictor):
  [q_i, p_i, e(u)] -> (dq, dp), q' = q + dq, p' = p + dp. p is not standardized apart: training (lh_common.sg_momentum, FD_DT 1.0) and evaluation
  (lc_eval.forward) both feed lehami p_causal_last of the standardized q (fd_dt 1) as it is, so p = 0 is a zero velocity of this space (plan 2).
Rows: C_s0..2 (train_runs/cloth_mid4/PTC_s<k>, step 61,170); for E5 / the MSE table B_s2, B_s3 (DINO-WM mid4 epoch 15) and M_s0..2.
Sets (plan 2): ID = nine/ind, nine/a060, nine/a160; OOD = ln1/a010, nine/a026, nine/a248, pr420/a420; rows 0-19. Step k = 1..9 is frame f = 3 + k
  (frames 0-3 real; the action of the step into frame f is step f - 1's, as pm_p_roll.rollout). Arrays below are (20, 13) or (20, 13, 196) by frame; frames 0-3 NaN.
Conditions of the open-loop (OL) rollout (one pre-step hook p_in = f(k, z, q, p); q' and p' are the model's; the model's p' is the next state):
  orig      p_in = p                                        (the hook-free rollout: V-hook = pm_p_roll.rollout and the stored P tokens, bit equal)
  init0     the start p (p_causal_last of real frames 0-3) set to 0; then the model's p
  pers0     p_in = 0 at every step (the model's dp is computed and not used as the next input)
  ainit_<a> the start p times a, a in -1, 0.5, 2 (a = 0 is init0, a = 1 is orig)
  astep5_<a> p_in of step 5 only times a, a in -1, 0, 0.5, 2
  sg        p_in = p_causal_last(z_{f-4 .. f-1}) at every step (observed or predicted q; the real frames in the window: 4, 3, 2, 1, 0, .. for k = 1, 2, ..)
  E5 persistence: q_hat(f) = q(frame 3), no model.
Teacher-forced (TF) one step into frame f from the real frames: q = x_{f-1}, p_in = p_causal_last(x_{f-4..f-1}) (tf orig) or 0 (tf zero).
Velocities (plan 3, per token, 384-d): v_GT(f) = p_causal_last(x_{f-3..f}); v_pred(f) = p_causal_last of the predicted q column: OL z_{f-3..f}
  (real frames mixed in early), TF [x_{f-3}, x_{f-2}, x_{f-1}, q_hat(f)]; p_int(f) = the p that entered the step into f (OL: p_in; TF: the real p input).
Output per row (runs/ptc_mech/dyn/<row>.npz, never overwritten) for every set <s>:
  mse/<cond>/<s>, mse_tf/<orig|zero>/<s>        (20, 13) mean over tokens and dims of (q_hat - x)^2
  copy3/<s>, copy1/<s>                          (20, 13) (x_3 - x_f)^2 (E5 persistence) and (x_{f-1} - x_f)^2 (the stored z1/copy's quantity)
  vsum/<mode>/<cond>/<s>                         (20, 13, 3) per frame the sums over tokens of |p_int|, |v_pred|, |v_GT| (mode ol for every condition, tf for orig, zero)
  e1/<ol|tf>/<s>/{np,nvp,nvg,dpvp,dpvg,dvpvg}    (20, 13, 196) float32 norms and dot products per token (orig only)
  fit/<s>                                        [S_vp, S_pp, S_vv, N] float64 and fitsum/<s> (384,) the sum of v_pred: v_pred ~ c p_int over OL orig steps 1-9
  e3/<cond>/<s>/{disp,cosd,dev}                 (20, 13): |q_hat(f) - q_hat(f-1)| (frame vector), cos with orig's displacement, |q_hat - q_hat_orig| (orig: disp only)
  px/<orig|pers0|sg>/a420                       (20, 13) cloth pixels of the de-standardized OL tokens (pm_p_roll.draw_px: decoder pair D_(n mod 2))
  sgreal                                         (13,) the real frames in E4's window per frame
  B and M rows: mse/orig/<s>, copy3/<s>, copy1/<s>.
Checks (plan 9, 12): V-hook (orig OL q and p = pm_p_roll.rollout, bit equal, and = runs/ptc_mech/p/tokens, pmom of the same row where the set is stored);
  V-orig (roll_mean of the stored GPU evaluation runs/cloth_mid4/eval/<PTC|M>_s<k>_e30.npz, rows 0-19, frames 4-12, de-standardized: max |diff| / max |stored|
  <= 1e-3 per set where stored); V-zero (every p_in of pers0 is exactly 0); V-sg (the SG of this file = lc_eval / pm_p_roll's p function on the same input,
  bit equal); V-copy (copy1 = the stored z1/copy, frames 4-12, relative 1e-4). All in the row's json; a failed check stops before the npz is written.
summary  reads every row's npz -> runs/ptc_mech/dyn/summary.json: per seed and the seed mean / range, the plan's quantities (E1 six by OL/TF, ID/OOD/set,
  early 1-3 / middle 4-6 / late 7-9, cos without the tokens whose |v_GT| is below the 10th percentile of the ID real samples (one threshold, the excluded
  fraction written), c and R^2 of the ID OL fit and R^2 on OOD with the ID c; E2 / E4 one-step and 9-step MSE (mean and step 9), divided by the copy MSE,
  sum |v_pred| / sum |v_GT|; E3 displacement ratio, cos, deviation by step; E5 persistence MSE beside the OL MSE of C, B, M; u(4.2x) of orig, pers0, sg
  (pm_p's u = -ln(sum px / sum px_pair) / d, frames 4-12).
Nothing but paths, keys and pass flags is printed.
usage (cwd thread0-clothsize, env sourced):
  CUDA_VISIBLE_DEVICES= python results/ptc_mech/pm_dyn_v2.py roll --row C_s0 [--threads 8] [--workers 4] [--max_eps N --sets ind,a420 --out DIR]
  (V-hook against the stored P tokens is a pass condition only with all 20 episodes; with --max_eps it is recorded)
  CUDA_VISIBLE_DEVICES= python results/ptc_mech/pm_dyn_v2.py summary [--out DIR]
"""
import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pm_p_roll as PR  # noqa: E402

ROOT = PR.ROOT
OUT = Path(os.environ.get("PM_DYN_OUT") or ROOT / "runs" / "ptc_mech" / "dyn_v2")
SETS = {"ind": "nine/ind", "a060": "nine/a060", "a160": "nine/a160", "a010": "ln1/a010", "a026": "nine/a026", "a248": "nine/a248", "a420": "pr420/a420"}
ID, OOD = ("ind", "a060", "a160"), ("a010", "a026", "a248", "a420")
ROWS_C = ("C_s0", "C_s1", "C_s2")
ROWS_BM = ("B_s2", "B_s3", "M_s0", "M_s1", "M_s2")
ALPHAS = (-1.0, 0.5, 2.0)                  # ainit: a = 0 is init0, a = 1 is orig
ALPHAS5 = (-1.0, 0.0, 0.5, 2.0)            # astep5
STEP5 = 5
T13, C4, NP, VIS = PR.T13, PR.C4, PR.NP, PR.VIS
PX_CONDS = ("orig", "pers0", "sg")
STORED_EVAL = {"C": ROOT / "runs/cloth_mid4/eval/PTC_s{k}_e30.npz", "M": ROOT / "runs/cloth_mid4/eval/M_s{k}_e30.npz"}
P_TOK = ROOT / "runs" / "ptc_mech" / "p"
P_SETS = {"ind": "ind", "a248": "a248", "a420": "a420"}   # sets of this file that P stored (mid4: ind, a200, a248, a420)
VORIG_REL, VCOPY_REL = 1e-3, 1e-4
PHASES = {"early": (1, 2, 3), "middle": (4, 5, 6), "late": (7, 8, 9)}


def akey(a):
    return {-1.0: "m1", 0.0: "0", 0.5: "0p5", 2.0: "2"}[a]


def conds():
    return ["orig", "init0", "pers0"] + [f"ainit_{akey(a)}" for a in ALPHAS] + [f"astep5_{akey(a)}" for a in ALPHAS5] + ["sg"]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write_json(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    os.replace(tmp, p)


def sg(xs):
    """(b, 4, 196, 384) -> (b, 196, 384): lehami p_causal_last of the four frames, float32 (= pm_p_roll.Row.p_ctx's expression)"""
    b = xs.shape[0]
    return PR._S["pcl"](xs.reshape(b, 4, -1).float()).reshape(b, NP, VIS)


def make_hook(cond):
    """p_in = hook(k, f, z, q, p); k = 1..9 the step, f = 3 + k the frame it makes, z the (b, 13, ...) column so far"""
    torch = PR._S["torch"]
    if cond in ("orig", "init0") or cond.startswith("ainit_"):
        return lambda k, f, z, q, p: p
    if cond == "pers0":
        return lambda k, f, z, q, p: torch.zeros_like(p)
    if cond.startswith("astep5_"):
        a = {akey(v): v for v in ALPHAS5}[cond.split("_", 1)[1]]
        return lambda k, f, z, q, p: p * a if k == STEP5 else p
    if cond == "sg":
        return lambda k, f, z, q, p: sg(z[:, f - 4: f])
    raise SystemExit(f"unknown condition {cond}")


def start_p(cond, p0):
    if cond == "init0":
        return p0 * 0.0
    if cond.startswith("ainit_"):
        return p0 * {akey(v): v for v in ALPHAS}[cond.split("_", 1)[1]]
    return p0


def roll(row, x, A, cond):
    """OL rollout of a C-kind row under a condition -> z (b, 13, 196, 384) [0-3 real], pin (b, 13, ...) the p that entered the step into frame f [4-12],
    pout (b, 13, ...) the model's p state [3: the start p, 4-12: p']"""
    torch = PR._S["torch"]
    b = x.shape[0]
    z = torch.full((b, T13, NP, VIS), float("nan"))
    z[:, :C4] = x[:, :C4]
    pin = torch.full_like(z, float("nan"))
    pout = torch.full_like(z, float("nan"))
    hook = make_hook(cond)
    q = x[:, C4 - 1]
    p = start_p(cond, row.p_ctx(x[:, :C4]))
    pout[:, C4 - 1] = p
    with torch.no_grad():
        for k in range(1, T13 - C4 + 1):
            f = C4 - 1 + k
            p_in = hook(k, f, z, q, p)
            q2, p2 = row.step(q, p_in, A[:, f - 1])
            z[:, f], pin[:, f], pout[:, f] = q2, p_in, p2
            q, p = q2, p2
    return z, pin, pout


def tf_steps(row, x, A, zero):
    """TF one step into frames 4..12 -> q_hat (b, 13, ...) [4-12], p_in (b, 13, ...) [4-12], p_out (b, 13, ...) [4-12] (the step's p')"""
    torch = PR._S["torch"]
    b = x.shape[0]
    qh = torch.full((b, T13, NP, VIS), float("nan"))
    pin = torch.full_like(qh, float("nan"))
    pout = torch.full_like(qh, float("nan"))
    with torch.no_grad():
        for f in range(C4, T13):
            p = row.p_ctx(x[:, f - 4: f])
            p = torch.zeros_like(p) if zero else p
            qh[:, f], pout[:, f] = row.step(x[:, f - 1], p, A[:, f - 1])
            pin[:, f] = p
    return qh, pin, pout


def mse(a, x):
    out = np.full((a.shape[0], T13), np.nan)
    out[:, C4:] = ((a[:, C4:] - x[:, C4:]) ** 2).mean((-2, -1)).double().numpy()
    return out


def vel_cols(zcol, x, tf_qh=None):
    """v_pred (b, 13, 196, 384) [4-12] from the predicted column (OL: zcol; TF: [x_{f-3..f-1}, q_hat_f]) and v_GT [4-12]"""
    torch = PR._S["torch"]
    vp = torch.full_like(x, float("nan"))
    vg = torch.full_like(x, float("nan"))
    for f in range(C4, T13):
        if tf_qh is None:
            w = zcol[:, f - 3: f + 1]
        else:
            w = torch.cat([x[:, f - 3: f], tf_qh[:, f: f + 1]], 1)
        vp[:, f] = sg(w)
        vg[:, f] = sg(x[:, f - 3: f + 1])
    return vp, vg


def vsum(pint, vp, vg, pin):
    """per frame the sums over tokens of |p_int| (the step's p'), |v_pred|, |v_GT|, |p_in| -> (b, 13, 4)"""
    out = np.full((pint.shape[0], T13, 4), np.nan)
    for j, v in enumerate((pint, vp, vg, pin)):
        out[:, C4:, j] = v[:, C4:].norm(dim=-1).sum(-1).double().numpy()
    return out


def e1_arrays(pint, vp, vg):
    o = {}
    sl = slice(C4, T13)
    for name, a, b in (("dpvp", pint, vp), ("dpvg", pint, vg), ("dvpvg", vp, vg)):
        arr = np.full((pint.shape[0], T13, NP), np.nan, np.float32)
        arr[:, sl] = (a[:, sl] * b[:, sl]).sum(-1).numpy()
        o[name] = arr
    for name, a in (("np", pint), ("nvp", vp), ("nvg", vg)):
        arr = np.full((pint.shape[0], T13, NP), np.nan, np.float32)
        arr[:, sl] = a[:, sl].norm(dim=-1).numpy()
        o[name] = arr
    return o


def e1_prev(pin, x):
    """p_in (the p that entered the step into f, the velocity at f - 1) against v_GT(f - 1) = p_causal_last(x_{f-4..f-1}): npin, nvgprev, dpinvgprev"""
    sl = slice(C4, T13)
    vgp = PR._S["torch"].full_like(x, float("nan"))
    for f in range(C4, T13):
        vgp[:, f] = sg(x[:, f - 4: f])
    o = {}
    arr = np.full((pin.shape[0], T13, NP), np.nan, np.float32)
    arr[:, sl] = (pin[:, sl] * vgp[:, sl]).sum(-1).numpy()
    o["dpinvgprev"] = arr
    for name, a in (("npin", pin), ("nvgprev", vgp)):
        arr = np.full((pin.shape[0], T13, NP), np.nan, np.float32)
        arr[:, sl] = a[:, sl].norm(dim=-1).numpy()
        o[name] = arr
    return o


def disp(z):
    torch = PR._S["torch"]
    d = torch.full((z.shape[0], T13), float("nan"), dtype=torch.float64)
    d[:, C4:] = (z[:, C4:] - z[:, C4 - 1: -1]).flatten(2).double().norm(dim=-1)
    return d


def check_vorig(fam, seed, lab, key, z, n):
    """roll_mean of the stored GPU evaluation (de-standardized mean over tokens) against this rollout, frames 4-12"""
    f = Path(str(STORED_EVAL[fam]).format(k=seed))
    zz = np.load(f)
    k = f"roll_mean/{key}"
    if k not in zz.files:
        return {"stored": False}
    st = np.asarray(zz[k], np.float64)[:n, C4:]
    here = (z[:, C4:] * PR._S["sd"] + PR._S["mu"]).mean(2).double().numpy()
    rel = float(np.abs(here - st).max() / np.abs(st).max())
    return {"stored": True, "file": str(f), "rel_max": rel, "passed": bool(rel <= VORIG_REL)}


def check_vcopy(fam, seed, key, copy1, n):
    f = Path(str(STORED_EVAL[fam]).format(k=seed))
    zz = np.load(f)
    k = f"z1/copy/{key}"
    if k not in zz.files:
        return {"stored": False}
    st = np.asarray(zz[k], np.float64)[:n, C4:]
    rel = float(np.abs(copy1[:, C4:] - st).max() / np.abs(st).max())
    return {"stored": True, "rel_max": rel, "passed": bool(rel <= VCOPY_REL)}


def cmd_roll(a):
    PR.setup("mid4")
    torch = PR._S["torch"]
    torch.set_num_threads(a.threads)
    if a.row not in ROWS_C + ROWS_BM:
        raise SystemExit(f"rows: {ROWS_C + ROWS_BM}")
    out = Path(a.out) if a.out else OUT
    fz, fj = out / f"{a.row}.npz", out / f"{a.row}.json"
    out.mkdir(parents=True, exist_ok=True)
    for f in (fz, fj):
        if f.exists():
            raise SystemExit(f"{f} exists: never overwritten")
    t0 = time.time()
    row = PR.Row(a.row)
    n = a.max_eps or PR.NEPS
    ck = row.ckind
    arr, checks = {}, {"vhook": {}, "vhook_p": {}, "vorig": {}, "vzero": {}, "vsg": None, "vcopy": {}}
    pool = ProcessPoolExecutor(a.workers) if (a.workers > 1 and ck) else None
    sgreal = np.full(T13, np.nan)
    for f in range(C4, T13):
        sgreal[f] = max(0, C4 - (f - 4))       # frames f-4..f-1 that are < 4
    try:
        for lab, key in SETS.items():
            if a.sets and lab not in a.sets.split(","):
                continue
            x, raw, names, num = PR.load_set(key, n)
            A = row.actions(key, names, raw)
            x3 = x[:, C4 - 1: C4].expand(-1, T13, -1, -1)
            arr[f"copy3/{lab}"] = mse(x3, x)
            c1 = np.full((x.shape[0], T13), np.nan)
            c1[:, 1:] = ((x[:, :-1] - x[:, 1:]) ** 2).mean((-2, -1)).double().numpy()
            arr[f"copy1/{lab}"] = c1
            fam, seed = PR.family(a.row), PR.seed_of(a.row)
            if fam in STORED_EVAL:
                checks["vcopy"][lab] = check_vcopy(fam, seed, key, c1, x.shape[0])
            if not ck:
                z, _ = PR.rollout(row, x, A)
                arr[f"mse/orig/{lab}"] = mse(z, x)
                if fam in STORED_EVAL:
                    checks["vorig"][lab] = check_vorig(fam, seed, lab, key, z, x.shape[0])
                print(f"dyn {a.row} {lab}", flush=True)
                continue
            # V-sg once: this file's SG = pm_p_roll.Row.p_ctx on the same input
            if checks["vsg"] is None:
                checks["vsg"] = {"bit_equal": bool(torch.equal(sg(x[:, :C4]), row.p_ctx(x[:, :C4])))}
            zs = {}
            for cond in conds():
                z, pin, pout = roll(row, x, A, cond)
                zs[cond] = z
                arr[f"mse/{cond}/{lab}"] = mse(z, x)
                vp, vg = vel_cols(z, x)
                arr[f"vsum/ol/{cond}/{lab}"] = vsum(pout, vp, vg, pin)
                if cond == "orig":
                    z0, pm0 = PR.rollout(row, x, A)
                    checks["vhook"][lab] = bool(torch.equal(z, z0) and torch.equal(pout[:, C4 - 1:], pm0[:, C4 - 1:]))
                    if lab in P_SETS:
                        st = np.load(P_TOK / "tokens" / a.row / f"{P_SETS[lab]}.npy", mmap_mode="r")
                        sp = np.load(P_TOK / "pmom" / a.row / f"{P_SETS[lab]}.npy", mmap_mode="r")
                        checks["vhook_p"][lab] = bool(np.array_equal(z.numpy(), st[: z.shape[0]])
                                                      and np.array_equal(pout[:, C4 - 1:].numpy(), sp[: z.shape[0], C4 - 1:]))
                    checks["vorig"][lab] = check_vorig("C", seed, lab, key, z, x.shape[0])
                    for nm, v in {**e1_arrays(pout, vp, vg), **e1_prev(pin, x)}.items():
                        arr[f"e1/ol/{lab}/{nm}"] = v
                    sl = slice(C4, T13)
                    V, Pp = vp[:, sl].double(), pout[:, sl].double()
                    arr[f"fit/{lab}"] = np.array([float((V * Pp).sum()), float((Pp * Pp).sum()), float((V * V).sum()), float(V[..., 0].numel())])
                    arr[f"fitsum/{lab}"] = V.sum((0, 1, 2)).numpy()
                if cond == "pers0":
                    checks["vzero"][lab] = bool((pin[:, C4:] == 0).all())
                del pin, pout, vp, vg
            for cond in conds():
                d = disp(zs[cond])
                arr[f"e3/{cond}/{lab}/disp"] = d.numpy()
                if cond != "orig":
                    do = zs["orig"][:, C4:] - zs["orig"][:, C4 - 1: -1]
                    dc = zs[cond][:, C4:] - zs[cond][:, C4 - 1: -1]
                    cs = np.full((x.shape[0], T13), np.nan)
                    cs[:, C4:] = torch.nn.functional.cosine_similarity(dc.flatten(2).double(), do.flatten(2).double(), dim=-1).numpy()
                    dev = np.full((x.shape[0], T13), np.nan)
                    dev[:, C4:] = (zs[cond][:, C4:] - zs["orig"][:, C4:]).flatten(2).double().norm(dim=-1).numpy()
                    arr[f"e3/{cond}/{lab}/cosd"], arr[f"e3/{cond}/{lab}/dev"] = cs, dev
            if lab == "a420":
                for cond in PX_CONDS:
                    arr[f"px/{cond}/a420"] = PR.draw_px(zs[cond], num, pool)
            del zs
            for zero in (False, True):
                qh, pin, pout_tf = tf_steps(row, x, A, zero)
                m = "zero" if zero else "orig"
                arr[f"mse_tf/{m}/{lab}"] = mse(qh, x)
                vp, vg = vel_cols(None, x, tf_qh=qh)
                arr[f"vsum/tf/{m}/{lab}"] = vsum(pout_tf, vp, vg, pin)
                if not zero:
                    for nm, v in {**e1_arrays(pout_tf, vp, vg), **e1_prev(pin, x)}.items():
                        arr[f"e1/tf/{lab}/{nm}"] = v
            print(f"dyn {a.row} {lab}", flush=True)
    finally:
        if pool is not None:
            pool.shutdown()
    arr["sgreal"] = sgreal
    full = n == PR.NEPS        # P stored its tokens with batches of 20: the bit comparison with them is a pass condition only for full runs
    passed = {"vhook": all(checks["vhook"].values()) if ck else None, "vhook_p": (all(checks["vhook_p"].values()) if full else None) if ck else None,
              "vzero": all(checks["vzero"].values()) if ck else None, "vsg": checks["vsg"]["bit_equal"] if ck else None,
              "vorig": all(v["passed"] for v in checks["vorig"].values() if v.get("stored")),
              "vcopy": all(v["passed"] for v in checks["vcopy"].values() if v.get("stored"))}
    rec = {"what": "PT-C dynamics (plan ebdc8fa8; pm_dyn_v2: p_int = the step's p')", "row": a.row, "checkpoint": row.ckpt, "stats_sha256": PR._S["stats_sha256"], "episodes": n,
           "sets": SETS, "conditions": conds() if ck else ["orig"], "checks": checks, "passed": passed, "device": "cpu", "threads": a.threads, "utc": utc(),
           "code_sha256": {"pm_dyn_v2.py": sha256(__file__), "pm_p_roll.py": sha256(PR.__file__)}}
    bad = [k for k, v in passed.items() if v is False]
    if bad:
        rec["stopped"] = f"checks failed: {bad}; the npz was not written"
        write_json(fj, rec)
        print(f"{fj}: FAILED {bad}", flush=True)
        return 3
    tmp = fz.with_suffix(".tmp.npz")
    np.savez(tmp, **arr)
    os.replace(tmp, fz)
    rec["npz_sha256"] = sha256(fz)
    rec["seconds"] = round(time.time() - t0, 1)
    write_json(fj, rec)
    print(f"wrote {fz}: checks {passed}", flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ summary
def frames(steps):
    return [C4 - 1 + k for k in steps]


def ratio_sum(v, j_num, j_den, fr):
    return float(np.nansum(v[:, fr, j_num]) / np.nansum(v[:, fr, j_den]))


def cmd_summary(a):
    out = Path(a.out) if a.out else OUT
    fo = out / "summary.json"
    if fo.exists():
        raise SystemExit(f"{fo} exists: never overwritten")
    Z = {r: np.load(out / f"{r}.npz") for r in ROWS_C + ROWS_BM if (out / f"{r}.npz").exists()}
    J = {r: json.load(open(out / f"{r}.json")) for r in Z}
    allf = frames(range(1, 10))
    # the near-zero threshold: 10th percentile of |v_GT| over the ID real samples (seed free: v_GT is the same in every C row; taken from the first)
    r0 = [r for r in ROWS_C if r in Z][0]
    nvg_id = np.concatenate([Z[r0][f"e1/ol/{s}/nvg"][:, allf].ravel() for s in ID])
    thr = float(np.percentile(nvg_id, 10))
    res = {"what": "PT-C dynamics summary (plan ebdc8fa8; pm_dyn_v2: p_int = the step's p')", "rows": list(Z), "row_sha256": {r: J[r]["npz_sha256"] for r in Z},
           "checks_passed": {r: J[r]["passed"] for r in Z}, "near_zero_threshold": thr, "utc": utc(), "code_sha256": sha256(__file__)}
    groups = {**{s: (s,) for s in SETS}, "ID": ID, "OOD": OOD}
    phases = {"all": tuple(range(1, 10)), **PHASES}
    e1 = {}
    for r in ROWS_C:
        if r not in Z:
            continue
        z = Z[r]
        e1[r] = {}
        for mode in ("ol", "tf"):
            e1[r][mode] = {}
            for g, sets in groups.items():
                for ph, steps in phases.items():
                    fr = frames(steps)
                    cat = lambda nm: np.concatenate([z[f"e1/{mode}/{s}/{nm}"][:, fr].ravel() for s in sets]).astype(np.float64)
                    nvg, keep = cat("nvg"), None
                    keep = nvg >= thr
                    q = {"excluded_fraction": float(1 - keep.mean())}
                    for pair, dn, n1, n2 in (("p_int-v_pred", "dpvp", "np", "nvp"), ("p_int-v_GT", "dpvg", "np", "nvg"), ("v_pred-v_GT", "dvpvg", "nvp", "nvg")):
                        a1, a2, dd = cat(n1), cat(n2), cat(dn)
                        cs = dd[keep] / np.maximum(a1[keep] * a2[keep], 1e-30)
                        q[pair] = {"cos_median": float(np.median(cs)), "cos_mean": float(cs.mean()), "norm_ratio_sum": float(a1.sum() / a2.sum())}
                    keep_p = cat("nvgprev") >= thr        # narrative: p_in against v_GT(f - 1), the same threshold on that |v_GT|
                    a1, a2, dd = cat("npin"), cat("nvgprev"), cat("dpinvgprev")
                    cs = dd[keep_p] / np.maximum(a1[keep_p] * a2[keep_p], 1e-30)
                    q["p_in-v_GT_prev"] = {"cos_median": float(np.median(cs)), "cos_mean": float(cs.mean()), "norm_ratio_sum": float(a1.sum() / a2.sum()),
                                           "excluded_fraction": float(1 - keep_p.mean()), "note": "p_in = the p entering the step into f; v_GT(f - 1)"}
                    e1[r][mode][f"{g}/{ph}"] = q
        # c and R^2: ID OL fit, then OOD with the ID c
        f = {s: z[f"fit/{s}"] for s in SETS}
        S = lambda sets: np.sum([f[s] for s in sets], 0)
        m = lambda sets: np.sum([z[f"fitsum/{s}"] for s in sets], 0) / S(sets)[3]
        sid = S(ID)
        c = sid[0] / sid[1]

        def r2(sets):
            s, mu = S(sets), m(sets)
            sse = s[2] - 2 * c * s[0] + c * c * s[1]
            sst = s[2] - s[3] * float((mu * mu).sum())
            return float(1 - sse / sst)
        e1[r]["fit"] = {"c": float(c), "R2_ID": r2(ID), "R2_OOD_with_ID_c": r2(OOD), "per_set_R2_with_ID_c": {s: r2((s,)) for s in SETS},
                        "rule": "v_pred ~ c p_int (p_int = the step's p') over OL orig steps 1-9 (every token and dim), least squares through 0; R2 = 1 - SSE / sum |v - mean v|^2"}
    res["E1"] = e1
    # E2 / E4 / E3 / E5
    e2 = {}
    for r in ROWS_C:
        if r not in Z:
            continue
        z = Z[r]
        e2[r] = {}
        for g, sets in groups.items():
            cp = np.concatenate([z[f"copy3/{s}"][:, allf] for s in sets])
            cp1 = np.concatenate([z[f"copy1/{s}"][:, allf] for s in sets])
            row_g = {}
            for cond in conds():
                ms = np.concatenate([z[f"mse/{cond}/{s}"][:, allf] for s in sets])
                vs = np.concatenate([z[f"vsum/ol/{cond}/{s}"][:, allf] for s in sets])
                row_g[cond] = {"mse9_mean": float(ms.mean()), "mse9_step9": float(ms[:, -1].mean()), "mse9_over_copy": float(ms.mean() / cp.mean()),
                               "step9_over_copy": float(ms[:, -1].mean() / cp[:, -1].mean()), "vpred_over_vgt": float(vs[..., 1].sum() / vs[..., 2].sum())}
            for m_ in ("orig", "zero"):
                ms = np.concatenate([z[f"mse_tf/{m_}/{s}"][:, allf] for s in sets])
                vs = np.concatenate([z[f"vsum/tf/{m_}/{s}"][:, allf] for s in sets])
                row_g[f"tf_{m_}"] = {"one_step_mse": float(ms.mean()), "one_step_over_copy1": float(ms.mean() / cp1.mean()),
                                     "vpred_over_vgt": float(vs[..., 1].sum() / vs[..., 2].sum())}
            row_g["persistence"] = {"mse9_mean": float(cp.mean()), "mse9_step9": float(cp[:, -1].mean())}
            e2[r][g] = row_g
        e3 = {}
        for cond in [c_ for c_ in conds() if c_.startswith("ainit_") or c_.startswith("astep5_")] + ["init0"]:
            k0 = 1 if not cond.startswith("astep5_") else STEP5
            f0 = C4 - 1 + k0
            e3[cond] = {}
            for g, sets in groups.items():
                d = np.concatenate([z[f"e3/{cond}/{s}/disp"] for s in sets])
                do = np.concatenate([z[f"e3/orig/{s}/disp"] for s in sets])
                cs = np.concatenate([z[f"e3/{cond}/{s}/cosd"] for s in sets])
                dv = np.concatenate([z[f"e3/{cond}/{s}/dev"] for s in sets])
                e3[cond][g] = {"step": k0, "disp_ratio": float(d[:, f0].sum() / do[:, f0].sum()), "cos_with_orig_disp": float(cs[:, f0].mean()),
                               "dev_after": {str(k): float(dv[:, C4 - 1 + k].mean()) for k in range(k0, 10)}}
        e2[r]["E3"] = e3
        e2[r]["E4_real_frames_in_window"] = {str(k): int(z["sgreal"][C4 - 1 + k]) for k in range(1, 10)}
        sys.path.insert(0, str(HERE))
        import pm_p as PP
        pair = np.asarray(np.load(PP.VREAD)["px_pair/pr420/a420"], np.float64)
        d = PP.d_of("pr420/a420")
        e2[r]["u_a420"] = {cond: float(-np.log(z[f"px/{cond}/a420"][:, C4:].sum() / pair[: z[f"px/{cond}/a420"].shape[0], C4:].sum()) / d) for cond in PX_CONDS}
    res["E2_E3_E4"] = e2
    e5 = {}
    for r in Z:
        z = Z[r]
        e5[r] = {g: {"ol_mse9_mean": float(np.concatenate([z[f"mse/orig/{s}"][:, allf] for s in sets]).mean()),
                     "persistence_mse9_mean": float(np.concatenate([z[f"copy3/{s}"][:, allf] for s in sets]).mean())} for g, sets in groups.items()}
    res["E5"] = e5
    # seed mean and range of every number under E1 / E2_E3_E4 over C_s0..2
    def agg(objs):
        if isinstance(objs[0], dict):
            return {k: agg([o[k] for o in objs]) for k in objs[0] if all(k in o for o in objs)}
        if isinstance(objs[0], (int, float)):
            v = np.array(objs, np.float64)
            return {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max())}
        return objs[0]
    cs_ = [r for r in ROWS_C if r in Z]
    res["C_seed_mean_range"] = {"E1": agg([e1[r] for r in cs_]), "E2_E3_E4": agg([e2[r] for r in cs_])}
    write_json(fo, res)
    print(f"wrote {fo}", flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("roll")
    r.add_argument("--row", required=True)
    r.add_argument("--threads", type=int, default=8)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--max_eps", type=int, default=0)
    r.add_argument("--out", default="")
    r.add_argument("--sets", default="", help="tests: a comma list of set labels (default every set)")
    s = sub.add_parser("summary")
    s.add_argument("--out", default="")
    a = ap.parse_args(argv)
    return {"roll": cmd_roll, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
