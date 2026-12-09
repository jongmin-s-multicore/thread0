"""PT-C mechanism, CPU rows on stored checkpoints: E1 (which input tokens the one step depends on), E7 (does Δq follow p; does a step continue the previous one),
T2 (one step composed into two) (design results/lab/design/20261208_ptc_mechanism/design.md 3.3, 4.2, 4.4, 13.2-13.4, 16.4, 17.2, 17.4; Lab 2026-12-08; Coder).
dino_wm env, CPU (CUDA_VISIBLE_DEVICES=), cwd thread0-clothsize with repro/env.sh sourced; four to eight torch threads (shared CPU).

Rows (13.4, one checkpoint each, 6.3's count "checkpoint 아홉"): C = PT-C mid4 seeds 0-2 (train_runs/cloth_mid4/PTC_s<S>, step 61,170); M = seeds 0-2
(train_runs/cloth_mid4/M_s<S>, 61,170); B = DINO-WM mid4 seeds 1-3 (train_runs/outputs/train_cloth_sim_h1f5_mid4_s<S>, epoch 15).
Space (13.3): every quantity in C's standardized space (the mid4 token statistics, P.STATS after m4_train.swap): x_std = (token - mean) / std per dimension.
  C and M work in that space. B works on raw tokens: its step is wrapped as x_std -> raw -> B -> raw' -> (raw' - mean) / std, so its Jacobian is S^-1 J S.
Frames: the evaluation tokens of LC6-patch (lc6p_evaltok, the counts.npz episodes in order, model frames raw 0, 5, .., 60), rows 0.. of each set. Sets (mid4):
  1.00x = nine/ind, 2.48x = nine/a248, 4.2x = pr420/a420. Actions: C and M: lc6p_eval.fs_actions of eval_sets.h5 with lc6p_train.action_table's statistics
  (the mid4 swap, as their evaluation), embedded by the model's action_encoder; B: the dataset's actions (ACWMPhysDataset with B's cfg and its ind_train
  statistics, the 30-d step actions as m4_dino_eval / eval_acwm_phys.Episode), embedded by B's encode_act. The action of the step into frame k is step k - 1's.
One step into frame k from the real frames (the row's context):
  C  q = x_{k-1}, p = lehami.derivative.p_causal_last of x_{k-4..k-1} (float32, as lc_eval.forward); predictor([q, p], a_{k-1}) -> (q', p')
  M  m4_mmodel.MModel.step(x_{k-1}, a_{k-1}, prop0) (m4_mmodel_v2's rule: proprio_encoder(0) every step)
  B  VWorldModel's first predict of its rollout (encode with proprio 0 and the action, predict, the visual channels), history 1
Commands (outputs never overwritten; runs/ptc_mech/cpu/<cmd>/):
  e1    4.2: the one step into frame 4; output Δ_i (C: Δq_i = q'_i - q_i; B, M: next token minus input token) for the 49 outputs of the 7 x 7 sub-grid (rows and
        columns 0, 2, .., 12), the Jacobian blocks J_ij to every input token j (C: q_j and p_j apart) by vector-Jacobian products: four directions r per
        output token (standard normal, default_rng(0), (49, 4, 384), the same for every row), J_ij^2 ~ mean_r |r^T dΔ_i/dx_j|^2.
        LS = sum over the 3 x 3 neighbours of i (clipped at the border) of J_ij^2 / sum_j J_ij^2 (C: q and p together); P (C) = sum_j J_ij(p)^2 / (sum_j J_ij(q)^2
        + sum_j J_ij(p)^2). Episodes rows 0-7 of 1.00x, 2.48x, 4.2x. -> e1/<row>_s<S>.npz (J2q/<set>, J2p/<set> (episodes, 49, 196); LS/<set>, P/<set> (episodes,))
  e7    4.4, 17.2: rollouts from the real frames (C from 0-3, B and M from 3) to frames 4..12; C: cos(Δq_i, p_i) with p_i the state's p entering the step and
        |Δq_i| / |p_i|, steps 4-12; every row: cos(Δz_k,i, Δz_k-1,i), steps 5-12 (Δz_4 = z_4 - real z_3). R (the real trajectory) through the same functions:
        Δq = x_k - x_{k-1}, p = lehami.derivative.p_interp_series of the real episode at frame k - 1, continuity of the real differences. Episodes rows 0-19.
        -> e7/<row>_s<S>.npz and e7/R.npz: per set, per episode the medians (over tokens and steps) of each quantity, and the seed value = the median over all
  t2    16.4: starts t = 3..10: one step from the real context into t + 1, then the prediction fed back (C its (q, p); B, M their own token) into t + 2;
        e1 = |ẑ_{t+1} - z_{t+1}|^2 / |z_t - z_{t+1}|^2, e2 = |ẑ_{t+2} - z_{t+2}|^2 / |z_t - z_{t+2}|^2 over the visual 196 x 384 tokens; rows 0-19 of 1.00x, 4.2x,
        2.48x. -> t2/<row>_s<S>.npz (e1/<set>, e2/<set> (episodes, 8)); rho = mean(e2) / mean(e1) per seed is in the json
  vjac  V-jac (7): a small random token model (9 tokens, 6 dims, float64): the vector-Jacobian products equal central finite differences (relative 1e-3);
        two runs of e1's estimator are bit-equal
Low RAM: the evaluation tokens are read from their memmap per batch; --bs episodes at a time (e1 runs one episode, its 49 outputs per direction in chunks of
  --chunk). A run's peak RSS is recorded.
usage (cwd thread0-clothsize, env sourced):
  CUDA_VISIBLE_DEVICES= python results/ptc_mech/pm_cpu.py e1 --row C --seed 0 [--threads 8] [--chunk 49] [--max_eps N]
  CUDA_VISIBLE_DEVICES= python results/ptc_mech/pm_cpu.py e7 --row B --seed 1 ;  ... e7 --row R ;  ... t2 --row M --seed 0
"""
import argparse
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
sys.path.insert(0, str(ROOT / "results" / "cloth_mid4"))
OUT = Path(os.environ.get("PM_CPU_OUT") or ROOT / "runs" / "ptc_mech" / "cpu")
SETS = {"x1.00": "nine/ind", "x2.48": "nine/a248", "x4.2": "pr420/a420"}
SEEDS = {"C": (0, 1, 2), "M": (0, 1, 2), "B": (1, 2, 3)}
STEP_CM, EPOCH_B = 61170, 15
B_RUN = "train_cloth_sim_h1f5_mid4_s{}"
G, NP, VIS = 14, 196, 384
OUTS = [r * G + c for r in range(0, G, 2) for c in range(0, G, 2)]          # 49 outputs of the 7 x 7 sub-grid
NDIR = 4
_S = {}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def setup():
    if "P" in _S:
        return _S["P"], _S["LT"], _S["MM"], _S["E"]
    import m4_mtrain_v2 as T
    P, LT, MM = T.setup()                     # m4_train.swap: the mid4 statistics and actions; MModel for arm M
    import lc6p_eval as E                     # fs_actions, LE (lc_eval: p_causal_last)
    _S.update(P=P, LT=LT, MM=MM, E=E, torch=LT.torch)
    return P, LT, MM, E


def neighbours(i):
    r, c = divmod(i, G)
    return [rr * G + cc for rr in range(max(0, r - 1), min(G, r + 2)) for cc in range(max(0, c - 1), min(G, c + 2))]


# ------------------------------------------------------------------------------------------------ data
def load_set(key, n):
    """standardized tokens (n, 13, 196, 384) float32 and raw actions (n, 65, 6) and names of the first n episodes of a set"""
    import h5py
    P, LT, _, _ = setup()
    torch = _S["torch"]
    ev = json.load(open(P.EVTOK / "index.json"))
    counts = np.load(P.COUNTS, allow_pickle=False)
    names = [str(x) for x in counts[f"names/{key}"]][:n]
    with h5py.File(P.EVAL_H5, "r") as f:
        g = f[key]
        h5n = [x.decode() if isinstance(x, bytes) else str(x) for x in g["names"][:]]
        if ev["sets"][key]["names"][: len(names)] != names or h5n[: len(names)] != names:
            raise SystemExit(f"{key}: the episode names differ between counts.npz, the token index and eval_sets.h5")
        raw_act = g["action"][: len(names) * P.T_RAW].reshape(len(names), P.T_RAW, -1)
    tokf = np.load(P.EVTOK / ev["sets"][key]["file"], mmap_mode="r")
    st = LT.Standardize("PT", torch.device("cpu"))
    tok = torch.from_numpy(np.ascontiguousarray(tokf[: len(names)][:, P.L.RAW5])).float()
    x = (tok - st.mu) / st.sd
    return x, raw_act, names


def b_actions(model_cfg, key, names):
    """B's step actions (n, 12, 30): the dataset's normalized actions (B's ind_train statistics), raw 5t .. 5t + 4 joined (m4_dino_eval / Episode)"""
    import hydra
    import torch
    from datasets.acwm_phys_dset import ACWMPhysDataset
    P = _S["P"]
    ds = model_cfg.env.dataset
    kw = dict(normalize_action=model_cfg.normalize_action, action_dims=list(ds.action_dims), action_format=ds.action_format)
    train = ACWMPhysDataset(ds.data_path, "ind_train", **kw)
    root, split = P.L.SETS[key]
    d = ACWMPhysDataset(root, split, action_stats=(train.action_mean, train.action_std), **kw)
    return torch.stack([d.actions[d.video_names.index(nm)][: 5 * 12].reshape(12, -1).float() for nm in names])


# ------------------------------------------------------------------------------------------------ models
class Row:
    """one model with a one-step function in C's standardized space"""

    def __init__(self, row, seed):
        P, LT, MM, E = setup()
        torch = _S["torch"]
        self.row, self.seed, self.torch = row, seed, torch
        st = LT.Standardize("PT", torch.device("cpu"))
        self.mu, self.sd = st.mu, st.sd
        if row in ("C", "M"):
            run = ROOT / "train_runs" / "cloth_mid4" / (f"PTC_s{seed}" if row == "C" else f"M_s{seed}")
            cfg = json.load(open(run / "config.json"))
            m = LT.M.build("PT", cfg["arm"], None)
            w = run / f"weights_step{STEP_CM}.pt"
            m.load_state_dict(torch.load(w, map_location="cpu", weights_only=True), strict=True)
            self.model = m.eval()
            _, _, rec = LT.action_table()
            if not (rec["mean"] == cfg["action"]["mean"] and rec["std"] == cfg["action"]["std"]):
                raise SystemExit("the action statistics differ from the run's config.json record")
            self.amean, self.astd = torch.tensor(rec["mean"]), torch.tensor(rec["std"])
            self.ckpt = {"path": str(w), "sha256": sha256(w)}
        else:
            P.dino_env()
            from cloth_size_eval import load_model
            self.model, self.cfg = load_model(B_RUN.format(seed), EPOCH_B, "cpu")
            assert self.cfg.num_hist == 1 and self.cfg.frameskip == 5
            w = Path(os.environ["DINO_TRAIN"]) / "outputs" / B_RUN.format(seed) / "checkpoints" / f"model_{EPOCH_B}.pth"
            self.ckpt = {"path": str(w), "sha256": sha256(w)}
        for p_ in self.model.parameters():
            p_.requires_grad_(False)

    def actions(self, key, names, raw_act):
        """(n, 13 or 12, E) action inputs: C, M embedded step actions; B the 30-d step actions (embedded in step())"""
        torch = self.torch
        if self.row == "B":
            return b_actions(self.cfg, key, names)
        with torch.no_grad():
            return self.model.action_encoder(_S["E"].fs_actions(raw_act, self.amean, self.astd))

    def step(self, x, p, a):
        """x (b, 196, 384) std tokens, p (b, 196, 384) or None (C), a (b, E) the step's action -> (x', p' or None)"""
        torch = self.torch
        b = x.shape[0]
        if self.row == "C":
            o = self.model.predictor(torch.cat([x.reshape(b, -1), p.reshape(b, -1)], -1).unsqueeze(1), a.reshape(b, 1, -1), None)[:, 0]
            d = NP * VIS
            return o[:, :d].reshape(b, NP, VIS), o[:, d:].reshape(b, NP, VIS)
        if self.row == "M":
            return self.model.step(x, a.reshape(b, 1, -1), self.model.prop0(b, x.device))[0], None
        m = self.model
        raw = x * self.sd + self.mu
        prop = m.encode_proprio(torch.zeros(b, 1, 1))
        act = m.encode_act(a.reshape(b, 1, -1))
        # VWorldModel.encode's concat_dim 1 lines: proprio and action embeddings tiled over the 196 tokens
        pt = prop.unsqueeze(2).expand(b, 1, NP, prop.shape[-1]).repeat(1, 1, 1, m.num_proprio_repeat)
        at = act.unsqueeze(2).expand(b, 1, NP, act.shape[-1]).repeat(1, 1, 1, m.num_action_repeat)
        zz = torch.cat([raw.unsqueeze(1), pt, at], 3)
        out = m.predict(zz)[:, 0, :, :VIS]
        return (out - self.mu) / self.sd, None

    def p_ctx(self, xs):
        """C's p from the real context xs (b, 4, 196, 384)"""
        b = xs.shape[0]
        return _S["E"].LE.p_causal_last(xs.reshape(b, 4, -1).float()).reshape(b, NP, VIS)


def peak_rss_gib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20


def write(out, arrays, rec):
    out = Path(out)
    if out.exists() or out.with_suffix(".json").exists():
        raise SystemExit(f"{out} exists: never overwritten")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(out) + ".tmp.npz", **arrays)
    os.replace(str(out) + ".tmp.npz", out)
    rec.update(npz=str(out), npz_sha256=sha256(out), peak_rss_gib=round(peak_rss_gib(), 2), seconds=round(time.time() - _S.get("t0", time.time()), 1), utc=now(),
               threads=_S["torch"].get_num_threads() if "torch" in _S else None, code_sha256={"pm_cpu.py": sha256(__file__)})
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n")
    os.replace(tmp, out.with_suffix(".json"))
    print(f"wrote {out}", flush=True)


def directions():
    return np.random.default_rng(0).standard_normal((len(OUTS), NDIR, VIS))


# ------------------------------------------------------------------------------------------------ E1
def j2_episode(rowm, xs, a, dirs, chunk):
    """J_ij^2 estimates (49, 196) for q (and p for C) of one episode: xs (4, 196, 384) real context frames 0-3 (std), a (E,) step 3's action"""
    torch = rowm.torch
    q0 = xs[3]
    p0 = rowm.p_ctx(xs[None])[0] if rowm.row == "C" else None
    J2q = np.zeros((len(OUTS), NP))
    J2p = np.zeros((len(OUTS), NP)) if rowm.row == "C" else None
    R = torch.as_tensor(dirs, dtype=torch.float32)
    for d in range(NDIR):
        for s in range(0, len(OUTS), chunk):
            idx = OUTS[s: s + chunk]
            b = len(idx)
            q = q0.expand(b, NP, VIS).clone().requires_grad_(True)
            p = p0.expand(b, NP, VIS).clone().requires_grad_(True) if p0 is not None else None
            with torch.enable_grad():
                nq, _ = rowm.step(q, p, a.expand(b, *a.shape))
                delta = nq - q
                sel = delta[torch.arange(b), torch.as_tensor(idx)]                   # (b, 384): output token i of copy b
                obj = (sel * R[s: s + b, d]).sum()
                grads = torch.autograd.grad(obj, [q] if p is None else [q, p])
            gq, gp = grads[0], (grads[1] if p is not None else None)
            J2q[s: s + b] += (gq.double() ** 2).sum(-1).numpy() / NDIR
            if p is not None:
                J2p[s: s + b] += (gp.double() ** 2).sum(-1).numpy() / NDIR
    return J2q, J2p


def ls_and_p(J2q, J2p):
    tot = J2q + (J2p if J2p is not None else 0)
    nb = np.array([[1.0 if j in set(neighbours(i)) else 0.0 for j in range(NP)] for i in OUTS])
    ls = (tot * nb).sum(1) / tot.sum(1)
    pshare = (J2p.sum(1) / (J2q.sum(1) + J2p.sum(1))) if J2p is not None else None
    return ls, pshare


def cmd_e1(a):
    setup()
    torch = _S["torch"]
    torch.set_num_threads(a.threads)
    rowm = Row(a.row, a.seed)
    dirs = directions()
    arr, rec = {}, {"what": "E1 (design 4.2, 13.3)", "row": a.row, "seed": a.seed, "checkpoint": rowm.ckpt, "outputs": OUTS, "directions": [len(OUTS), NDIR, VIS],
                    "directions_sha256": hashlib.sha256(dirs.tobytes()).hexdigest(), "sets": {}, "neighbourhood": "3 x 3 around the output token, clipped at the border"}
    n = a.max_eps or 8
    for lab, key in SETS.items():
        x, raw_act, names = load_set(key, n)
        A = rowm.actions(key, names, raw_act)
        J2q, J2p, LS, PS = [], [], [], []
        for i in range(len(names)):
            jq, jp = j2_episode(rowm, x[i, :4], A[i, 3], dirs, a.chunk)
            ls, ps = ls_and_p(jq, jp)
            J2q.append(jq)
            LS.append(ls.mean())
            if jp is not None:
                J2p.append(jp)
                PS.append(ps.mean())
        arr[f"J2q/{lab}"] = np.stack(J2q).astype(np.float32)
        arr[f"LS/{lab}"] = np.array(LS)
        if J2p:
            arr[f"J2p/{lab}"] = np.stack(J2p).astype(np.float32)
            arr[f"P/{lab}"] = np.array(PS)
        rec["sets"][lab] = {"set": key, "episodes": len(names), "LS_seed": float(np.mean(LS)), "P_seed": float(np.mean(PS)) if PS else None}
        print(f"E1 {a.row} s{a.seed} {lab}: {len(names)} episodes", flush=True)
    write(OUT / "e1" / f"{a.row}_s{a.seed}.npz", arr, rec)
    return 0


# ------------------------------------------------------------------------------------------------ rollouts (E7, T2)
def rollout(rowm, x, A, start=3, n=9):
    """from the real frames up to `start` into frames start+1 .. start+n: z (b, n, 196, 384) and, for C, the p entering each step (b, n, 196, 384)"""
    torch = rowm.torch
    q = x[:, start]
    p = rowm.p_ctx(x[:, start - 3: start + 1]) if rowm.row == "C" else None
    zs, ps = [], []
    with torch.no_grad():
        for k in range(n):
            if p is not None:
                ps.append(p)
            q, p = rowm.step(q, p, A[:, start + k])
            zs.append(q)
    return torch.stack(zs, 1), (torch.stack(ps, 1) if ps else None)


def cos_last(a, b):
    """cosine over the last axis (384) per token"""
    num = (a * b).sum(-1)
    return num / (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-12)


def e7_quantities(z_prev_real, z, p_in):
    """z_prev_real (b, 196, 384) the real frame 3; z (b, 9, 196, 384) frames 4..12; p_in (b, 9, ...) or None -> per-episode medians"""
    torch = _S["torch"]
    full = torch.cat([z_prev_real[:, None], z], 1)
    dz = full[:, 1:] - full[:, :-1]                                       # steps 4..12
    out = {"cont": cos_last(dz[:, 1:], dz[:, :-1]).flatten(1)}            # steps 5..12
    if p_in is not None:
        out["cos_qp"] = cos_last(dz, p_in).flatten(1)
        out["ratio"] = (dz.norm(dim=-1) / p_in.norm(dim=-1).clamp_min(1e-12)).flatten(1)
    return out


def cmd_e7(a):
    setup()
    torch = _S["torch"]
    torch.set_num_threads(a.threads)
    n = a.max_eps or 20
    arr, rec = {}, {"what": "E7 (design 4.4, 13.2, 17.2)", "row": a.row, "seed": a.seed, "sets": {}}
    rowm = None if a.row == "R" else Row(a.row, a.seed)
    if rowm is not None:
        rec["checkpoint"] = rowm.ckpt
    for lab, key in SETS.items():
        x, raw_act, names = load_set(key, n)
        if rowm is None:
            from lehami.derivative import p_interp_series
            b = x.shape[0]
            p_all = p_interp_series(x.reshape(b, 13, -1).float(), 1.0).reshape(b, 13, NP, VIS)
            qd = e7_quantities(x[:, 3], x[:, 4:], p_all[:, 3:12])
        else:
            A = rowm.actions(key, names, raw_act)
            vals = {"cont": [], "cos_qp": [], "ratio": []}
            for s in range(0, len(names), a.bs):
                z, p_in = rollout(rowm, x[s: s + a.bs], A[s: s + a.bs])
                for k, v in e7_quantities(x[s: s + a.bs, 3], z, p_in).items():
                    vals[k].append(v)
            qd = {k: torch.cat(v) for k, v in vals.items() if v}
        rec["sets"][lab] = {"set": key, "episodes": len(names)}
        for k, v in qd.items():
            arr[f"{k}/{lab}"] = v.median(1).values.numpy()                  # per episode
            rec["sets"][lab][f"{k}_seed"] = float(v.flatten().median())     # 13.2: the median over tokens, steps and episodes
        print(f"E7 {a.row} {lab}", flush=True)
    rec["p_rule"] = "C: the state's p entering the step; R: lehami.derivative.p_interp_series of the real episode (fd_dt 1) at frame k - 1"
    write(OUT / "e7" / (f"{a.row}_s{a.seed}.npz" if a.row != "R" else "R.npz"), arr, rec)
    return 0


def cmd_t2(a):
    setup()
    torch = _S["torch"]
    torch.set_num_threads(a.threads)
    n = a.max_eps or 20
    rowm = Row(a.row, a.seed)
    arr, rec = {}, {"what": "T2 (design 16.4)", "row": a.row, "seed": a.seed, "checkpoint": rowm.ckpt, "starts": list(range(3, 11)), "sets": {}}
    sets = {"x1.00": SETS["x1.00"], "x4.2": SETS["x4.2"], "x2.48": SETS["x2.48"]}
    for lab, key in sets.items():
        x, raw_act, names = load_set(key, n)
        A = rowm.actions(key, names, raw_act)
        e1 = np.zeros((len(names), 8))
        e2 = np.zeros((len(names), 8))
        with torch.no_grad():
            for j, t in enumerate(range(3, 11)):
                q = x[:, t]
                p = rowm.p_ctx(x[:, t - 3: t + 1]) if rowm.row == "C" else None
                q1, p1 = rowm.step(q, p, A[:, t])
                q2, _ = rowm.step(q1, p1, A[:, t + 1])
                sq = lambda d: (d.double() ** 2).sum((1, 2))
                e1[:, j] = (sq(q1 - x[:, t + 1]) / sq(x[:, t] - x[:, t + 1])).numpy()
                e2[:, j] = (sq(q2 - x[:, t + 2]) / sq(x[:, t] - x[:, t + 2])).numpy()
        arr[f"e1/{lab}"], arr[f"e2/{lab}"] = e1, e2
        rec["sets"][lab] = {"set": key, "episodes": len(names), "e1_mean": float(e1.mean()), "e2_mean": float(e2.mean()), "rho": float(e2.mean() / e1.mean())}
        print(f"T2 {a.row} s{a.seed} {lab}", flush=True)
    write(OUT / "t2" / f"{a.row}_s{a.seed}.npz", arr, rec)
    return 0


# ------------------------------------------------------------------------------------------------ V-jac
def cmd_vjac(a):
    import torch
    torch.manual_seed(0)
    n, d = 9, 6
    W1, W2 = torch.randn(n * d, 32, dtype=torch.float64), torch.randn(32, n * d, dtype=torch.float64)
    f = lambda x: (torch.tanh(x.reshape(-1, n * d) @ W1) @ W2).reshape(-1, n, d)
    x0 = torch.randn(1, n, d, dtype=torch.float64)
    r = torch.as_tensor(np.random.default_rng(0).standard_normal(d), dtype=torch.float64)
    worst = 0.0
    for i in range(n):
        x = x0.clone().requires_grad_(True)
        (g,) = torch.autograd.grad(((f(x) - x)[0, i] * r).sum(), [x])
        fd = torch.zeros(n, d, dtype=torch.float64)
        h = 1e-6
        for j in range(n):
            for k in range(d):
                e = torch.zeros(1, n, d, dtype=torch.float64)
                e[0, j, k] = h
                fd[j, k] = ((((f(x0 + e) - (x0 + e)) - (f(x0 - e) - (x0 - e)))[0, i] * r).sum() / (2 * h))
        worst = max(worst, float((g[0] - fd).abs().max() / fd.abs().max()))
    rec = {"check": "V-jac (design 7): vector-Jacobian products of a small float64 token model against central finite differences", "vjp_vs_finite_difference_rel": worst,
           "passed_vjp": worst <= 1e-3, "note": "the bit-equality of two e1 runs is checked by the test (two runs of the same episode)"}
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    out.parent.mkdir(parents=True, exist_ok=True)
    rec["passed"] = rec["passed_vjp"]
    out.write_text(json.dumps(rec, indent=1))
    print(f"V-jac: passed {rec['passed']}", flush=True)
    return 0 if rec["passed"] else 3


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("e1", "e7", "t2"):
        p = sub.add_parser(name)
        p.add_argument("--row", required=True, choices=("C", "M", "B") + (("R",) if name == "e7" else ()))
        p.add_argument("--seed", type=int, default=None)
        p.add_argument("--threads", type=int, default=8)
        p.add_argument("--bs", type=int, default=4)
        p.add_argument("--chunk", type=int, default=49)
        p.add_argument("--max_eps", type=int, default=0)
    v = sub.add_parser("vjac")
    v.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    _S["t0"] = time.time()
    if a.cmd in ("e1", "e7", "t2") and a.row != "R":
        if a.seed not in SEEDS[a.row]:
            raise SystemExit(f"--seed of {a.row} is one of {SEEDS[a.row]}")
    return {"e1": cmd_e1, "e7": cmd_e7, "t2": cmd_t2, "vjac": cmd_vjac}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
