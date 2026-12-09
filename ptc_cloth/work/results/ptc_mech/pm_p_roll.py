"""PT-C mechanism, candidate P: the rollouts again with their tokens, V-rerun, and M3's oracle rollouts (design
results/lab/design/20261208_ptc_mechanism/design.md 29.1, 29.5, 29.7, 51; Lab's order 2026-12-08; Coder). dino_wm env, CPU, one condition per process
(mid4 runs under m4_mtrain_v2's mid4 swap; nine does not).

Rows (29.1, 51.11): label -> checkpoint
  mid4 (C's standardized space = the mid4 statistics; pm_cpu.Row, passed, imported unchanged):
    B_s1..3   DINO-WM mid4 train_cloth_sim_h1f5_mid4_s<k> epoch 15 (one step = pm_cpu.Row "B": history 1, proprio 0, de-/re-standardized)
    M_s0..2   train_runs/cloth_mid4/M_s<k> weights_step61170 (m4_mmodel step)
    C_s0..2   train_runs/cloth_mid4/PTC_s<k> weights_step61170 (lehami step on [q, p])
  nine (LC6-patch statistics; lc6p_train without the swap):
    all9lr_s1, s2  DINO-WM train_cloth_sim_h1f5_all9lr_s<k> epoch 30 (the same one step as pm_cpu's B, with the LC6-patch statistics)
    PTC9_s0, s1    train_runs/lc6_patch/PTC_s<k> weights_step61170
    RTF_s0..2      recipe split PTTF_s<k> weights_step61170 (seed 0: the Colab fetch copy, its sha256 list checked; seeds 1, 2: train_runs/ptc_split)
    RTFq_s1        train_runs/ptc_split/PTTFQ_s1 (rs_models.QModel: p passes through unchanged)
Sets (row 0-19 of each): mid4 ind = nine/ind, a200 = nine/a200, a248 = nine/a248, a420 = pr420/a420; nine ind, a420, a010 = ln1/a010.
Rollout (lc_eval.forward's rule): from the real model frames 0-3 (C-kind: q = real frame 3, p = lehami p_causal_last of frames 0-3), nine steps with the actions
  of model steps 3..11 -> frames 4..12. Stored, in the condition's standardized space:
    p/tokens/<row>/<set>.npy (20, 13, 196, 384) float32: frames 0-3 real, 4-12 the rollout (float32: M1 takes second differences of these)
    p/pmom/<row>/<set>.npy   (20, 13, 196, 384) float32, C-kind rows (C, PTC9, RTF) only: p_3 (the context p) and p_4..p_12 after each step; frames 0-2 NaN
    p/px/<row>/<set>.npy     (20, 13): the rollout's cloth pixels, de-standardized tokens drawn by the shared decoder D_(n mod 2) (lc6p_vread.draw, count); 0-3 NaN
    p/roll_<row>.json        checkpoint path and sha256, statistics sha256, device, seconds
Commands:
  roll    --cond mid4|nine --row <label>   the rollout of every set of the row (outputs never overwritten)
  vrerun  V-rerun (29.7, 51.11): every row's px against its stored evaluation of the same checkpoint (rows 0-19, steps 4-12); per (episode, step) relative
          difference |px - stored| / stored; passed when the maximum <= 1e-3; -> p/v_rerun.json {rows: {row: {set: {rel_max, passed}}}, passed, cards}
  oracle  --row B_s1|M_s*|C_s* --w p/probe_mid4_w.npy   M3 (29.5, 51.8) on a420 and ind: the rollout again with, at every step k = 4..12, the w-component of the
          model's acceleration replaced by the real one (second-difference rows: z_k <- z_k - <a_model,k - a_real,k, w> w; C: p_k <- p_k - <dp_model,k -
          dp_real,k, w> w, q_k the model's), and the same with five random unit directions r (default_rng(0) normal, Gram-Schmidt against w and each other).
          Also the one step into frames 4..12 from the real context with the same replacement (z1 for E1). The real acceleration: second differences of the
          real tokens; C: differences of lehami p_interp_series (fd_dt 1) of the real frames (51.1, 51.2). -> p/m3/<row>.npz (px/<variant>/<set> (20, 13),
          z1/<variant>/ind and z1/copy/ind (20, 13); variants orig, w, r0..r4) and p/m3/<row>.json (random_dirs_sha256, w sha256)
  voracle V-oracle (29.7): with the replacement's real value set to the model's own value, the oracle rollout is bit-equal to the plain rollout (one row, a420)
usage: CUDA_VISIBLE_DEVICES= python results/ptc_mech/pm_p_roll.py roll --cond mid4 --row C_s0 [--threads 8] [--workers 4] [--max_eps N --out DIR]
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
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
OUT = Path(os.environ.get("PM_P_OUT") or ROOT / "runs" / "ptc_mech" / "p")
NEPS, T13, C4 = 20, 13, 4
NP, VIS = 196, 384
SETS = {"mid4": {"ind": "nine/ind", "a200": "nine/a200", "a248": "nine/a248", "a420": "pr420/a420"},
        "nine": {"ind": "nine/ind", "a420": "pr420/a420", "a010": "ln1/a010"}}
ROWS = {"mid4": [f"B_s{k}" for k in (1, 2, 3)] + [f"M_s{k}" for k in (0, 1, 2)] + [f"C_s{k}" for k in (0, 1, 2)],
        "nine": ["all9lr_s1", "all9lr_s2", "PTC9_s0", "PTC9_s1", "RTF_s0", "RTF_s1", "RTF_s2", "RTFq_s1"]}
CKIND = ("C", "PTC9", "RTF")                        # rows whose acceleration is the step's change of p (51.1)
RTF0 = ROOT / "runs/lab/hardware/colab/ss/out_ptc_s0_20261203T204218Z"
RTF0_RUN = RTF0 / "tree$DINO_WORK/train_runs/ptc_split/PTTF_s0"
RTF0_SUMS = ROOT / "runs/lab/hardware/hf_ptc/ptc_split_s0_weights.sha256"   # 59856cf7 (Lab 2026-12-08)
STEP, EPOCH_ALL9 = 61170, 30
DEC_DIR = ROOT / "train_runs" / "lc6_patch" / "decoders"
STORED = {  # V-rerun: the stored evaluation of the same checkpoint (51.11): (file, key template)
    "B": (ROOT / "runs/cloth_mid4/eval/dino_mid4.npz", "px/roll_shared/mid4_s{k}_e15/{key}"),
    "M": (ROOT / "runs/cloth_mid4/eval/M_s{k}_e30.npz", "px/roll/{key}"),
    "C": (ROOT / "runs/cloth_mid4/eval/PTC_s{k}_e30.npz", "px/roll/{key}"),
    "all9lr": (ROOT / "runs/lc6_patch/stage0/dino_c4.npz", "px/roll_shared/all9lr_s{k}_e30/{key}"),
    "PTC9": (ROOT / "runs/lc6_patch/eval/PTC_s{k}_e30.npz", "px/roll/{key}"),
    "RTF": (ROOT / "runs/ptc_split/eval/PTTF_s{k}_e30.npz", "px/roll/{key}"),
    "RTFq": (ROOT / "runs/ptc_split/eval/PTTFQ_s{k}_e30.npz", "px/roll/{key}"),
}
STORED_RTF0 = ROOT / "runs/ptc_split/report_v4_roots/s0_runs_rtf_only/eval/PTTF_s0_e30.npz"
_S = {}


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


def save_npy(p, arr):
    p = Path(p)
    if p.exists():
        raise SystemExit(f"{p} exists: never overwritten")
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.stem + ".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, p)


def family(row):
    return row.rsplit("_s", 1)[0]


def seed_of(row):
    return int(row.rsplit("_s", 1)[1])


def cond_of(row):
    return "mid4" if row in ROWS["mid4"] else "nine"


# ------------------------------------------------------------------------------------------------ setup per condition
def setup(cond):
    """mid4: pm_cpu.setup (m4_mtrain_v2's swap); nine: lc6p_train as it is. Returns a namespace dict."""
    if "cond" in _S:
        if _S["cond"] != cond:
            raise SystemExit("one condition per process")
        return _S
    sys.path.insert(0, str(ROOT / "results" / "lc6_patch"))
    sys.path.insert(0, str(ROOT / "results" / "cloth_mid4"))
    sys.path.insert(0, str(ROOT / "results" / "ptc_split"))
    sys.path.insert(0, str(HERE))
    if cond == "mid4":
        import pm_cpu as PC
        P, LT, MM, E = PC.setup()
        _S.update(PC=PC, MM=MM)
    else:
        import lc6p_train as LT
        P = LT.P
        import lc6p_eval as E
    torch = LT.torch
    sys.path.insert(0, str(P.ROOT))
    st = LT.Standardize("PT", torch.device("cpu"))
    P.dino_env()
    import lc6p_decoder as D
    import lc6p_vread as VR
    from lehami.derivative import p_causal_last, p_interp_series
    decs = {p: D.load_decoder(DEC_DIR / f"D{p}" / "decoder.pt", "cpu") for p in (0, 1)}
    _S.update(cond=cond, P=P, LT=LT, E=E, torch=torch, mu=st.mu, sd=st.sd, VR=VR, decs=decs, pcl=p_causal_last, pis=p_interp_series,
              stats_sha256=sha256(P.STATS if cond == "nine" else Path(os.environ.get("M4_DATA") or ROOT / "data_ssd/cloth_mid4") / "token_stats.npz"))
    return _S


def load_set(key, n):
    """standardized real tokens (n, 13, 196, 384) float32, raw actions (n, 65, 6), names and episode numbers of rows 0..n-1"""
    import h5py
    P, torch = _S["P"], _S["torch"]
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
    tok = torch.from_numpy(np.ascontiguousarray(tokf[: len(names)][:, P.L.RAW5])).float()
    num = np.array(ev["sets"][key]["numbers"][: len(names)])
    return (tok - _S["mu"]) / _S["sd"], raw_act, names, num


# ------------------------------------------------------------------------------------------------ rows
class DinoStep:
    """DINO-WM one step in the condition's standardized space (pm_cpu.Row "B"'s lines, with a run name and epoch)"""

    def __init__(self, run, epoch):
        from cloth_size_eval import load_model
        self.model, self.cfg = load_model(run, epoch, "cpu")
        assert self.cfg.num_hist == 1 and self.cfg.frameskip == 5
        w = Path(os.environ["DINO_TRAIN"]) / "outputs" / run / "checkpoints" / f"model_{epoch}.pth"
        self.ckpt = {"path": str(w), "sha256": sha256(w)}

    def actions(self, key, names):
        import torch
        from datasets.acwm_phys_dset import ACWMPhysDataset
        ds = self.cfg.env.dataset
        kw = dict(normalize_action=self.cfg.normalize_action, action_dims=list(ds.action_dims), action_format=ds.action_format)
        train = ACWMPhysDataset(ds.data_path, "ind_train", **kw)
        root, split = _S["P"].L.SETS[key]
        d = ACWMPhysDataset(root, split, action_stats=(train.action_mean, train.action_std), **kw)
        return torch.stack([d.actions[d.video_names.index(nm)][: 5 * 12].reshape(12, -1).float() for nm in names])

    def step(self, x, p, a):
        torch = _S["torch"]
        m, b = self.model, x.shape[0]
        raw = x * _S["sd"] + _S["mu"]
        prop = m.encode_proprio(torch.zeros(b, 1, 1))
        act = m.encode_act(a.reshape(b, 1, -1))
        pt = prop.unsqueeze(2).expand(b, 1, NP, prop.shape[-1]).repeat(1, 1, 1, m.num_proprio_repeat)
        at = act.unsqueeze(2).expand(b, 1, NP, act.shape[-1]).repeat(1, 1, 1, m.num_action_repeat)
        out = m.predict(torch.cat([raw.unsqueeze(1), pt, at], 3))[:, 0, :, :VIS]
        return (out - _S["mu"]) / _S["sd"], None


class LehamiStep:
    """lc_eval.forward's step: predictor([q, p], a) -> (q', p') for lc6p / rs models (nine) on the LC6-patch statistics"""

    def __init__(self, run):
        torch, LT = _S["torch"], _S["LT"]
        cfg = json.load(open(run / "config.json"))
        if cfg["arm"] in ("TF", "TFQ"):
            import rs_models as RM
            m = RM.build(cfg["kind"], cfg["arm"], None)
        else:
            m = LT.M.build(cfg["kind"], cfg["arm"], None)
        w = run / f"weights_step{STEP}.pt"
        m.load_state_dict(torch.load(w, map_location="cpu", weights_only=True), strict=True)
        self.model = m.eval()
        _, _, rec = LT.action_table()
        if not (rec["mean"] == cfg["action"]["mean"] and rec["std"] == cfg["action"]["std"]):
            raise SystemExit("the action statistics differ from the run's config.json record")
        self.amean, self.astd = torch.tensor(rec["mean"]), torch.tensor(rec["std"])
        self.ckpt = {"path": str(w), "sha256": sha256(w)}

    def actions(self, key, names, raw):
        with _S["torch"].no_grad():
            return self.model.action_encoder(_S["E"].fs_actions(raw, self.amean, self.astd))

    def step(self, x, p, a):
        b = x.shape[0]
        o = self.model.predictor(_S["torch"].cat([x.reshape(b, -1), p.reshape(b, -1)], -1).unsqueeze(1), a.reshape(b, 1, -1), None)[:, 0]
        d = NP * VIS
        return o[:, :d].reshape(b, NP, VIS), o[:, d:].reshape(b, NP, VIS)


class Row:
    def __init__(self, row):
        self.row, self.fam, self.seed = row, family(row), seed_of(row)
        torch = _S["torch"]
        if self.fam in ("B", "M", "C"):
            r = _S["PC"].Row(self.fam, self.seed)
            self.impl, self.ckpt = r, r.ckpt
            self._act = lambda key, names, raw: r.actions(key, names, raw)
            self._step = r.step
        elif self.fam == "all9lr":
            r = DinoStep(f"train_cloth_sim_h1f5_all9lr_s{self.seed}", EPOCH_ALL9)
            self.impl, self.ckpt = r, r.ckpt
            self._act = lambda key, names, raw: r.actions(key, names)
            self._step = r.step
        else:
            if self.fam == "RTF" and self.seed == 0:
                bad = [l for l in check_sums(RTF0_SUMS, RTF0_RUN) if not l[1]]
                if bad:
                    raise SystemExit(f"PTTF_s0 copy: sha256 differs for {bad[:2]}")
                run = RTF0_RUN
            else:
                run = {"PTC9": ROOT / "train_runs/lc6_patch" / f"PTC_s{self.seed}", "RTF": ROOT / "train_runs/ptc_split" / f"PTTF_s{self.seed}",
                       "RTFq": ROOT / "train_runs/ptc_split" / f"PTTFQ_s{self.seed}"}[self.fam]
            r = LehamiStep(run)
            self.impl, self.ckpt = r, r.ckpt
            self._act = r.actions
            self._step = r.step
        for p_ in self.impl.model.parameters():
            p_.requires_grad_(False)
        self.ckind = self.fam in CKIND
        self.torch = torch

    def actions(self, key, names, raw):
        return self._act(key, names, raw)

    def step(self, x, p, a):
        return self._step(x, p, a)

    def p_ctx(self, xs):
        b = xs.shape[0]
        return _S["pcl"](xs.reshape(b, 4, -1).float()).reshape(b, NP, VIS)


def check_sums(sums_file, run_dir, used=("config.json", f"weights_step{STEP}.pt")):
    """[(name, ok)] for the files of run_dir that the rollout uses, against the sha256 list (lines "<sha>  <run name>/<file>")"""
    want = {}
    for line in open(sums_file):
        if line.strip():
            h, name = line.split(None, 1)
            want[name.strip().lstrip("*")] = h
    out = []
    for f in used:
        name = f"{run_dir.name}/{f}"
        out.append((name, name in want and (run_dir / f).exists() and sha256(run_dir / f) == want[name]))
    return out


# ------------------------------------------------------------------------------------------------ rollout, oracle
def rollout(row, x, A, repl=None):
    """x (b, 13, 196, 384) real standardized, A step actions -> z (b, 13, ...) [0-3 real], pm (b, 13, ...) [C-kind: 3..12] ;
    repl(k, z_hist, z_k, p_prev, p_k) -> (z_k, p_k) replaces the step's output (oracle)"""
    torch = row.torch
    b = x.shape[0]
    z = torch.full((b, T13, NP, VIS), float("nan"))
    z[:, :C4] = x[:, :C4]
    pm = torch.full((b, T13, NP, VIS), float("nan")) if row.ckind else None
    q = x[:, C4 - 1]
    p = row.p_ctx(x[:, :C4]) if (row.ckind or row.fam == "RTFq") else None
    if pm is not None:
        pm[:, C4 - 1] = p
    with torch.no_grad():
        for k in range(C4, T13):
            q2, p2 = row.step(q, p, A[:, k - 1])
            if repl is not None:
                q2, p2 = repl(k, z, q2, p, p2)
            z[:, k] = q2
            if pm is not None:
                pm[:, k] = p2
            q, p = q2, (p2 if p2 is not None else p)
    return z, pm


def real_accel(row, x):
    """(b, 13, 196, 384): the real acceleration of step k (51.1, 51.2), NaN at k < 4: C-kind p_interp(k) - p_interp(k-1), else x_k - 2 x_{k-1} + x_{k-2}"""
    torch = row.torch
    a = torch.full_like(x, float("nan"))
    if row.ckind:
        b = x.shape[0]
        pr = _S["pis"](x.reshape(b, T13, -1).float(), 1.0).reshape(b, T13, NP, VIS)
        a[:, C4:] = pr[:, C4:] - pr[:, C4 - 1: -1]
    else:
        a[:, C4:] = x[:, C4:] - 2 * x[:, C4 - 1: -1] + x[:, C4 - 2: -2]
    return a


def make_repl(row, w, a_real, own=False):
    """the oracle's replacement along the unit direction w (196, 384) at every step k = 4..12"""
    torch = row.torch
    W = torch.as_tensor(w, dtype=torch.float32)

    def comp(v):
        return (v * W).sum((-2, -1))[:, None, None]

    def repl(k, z, q2, p_prev, p2):
        if row.ckind:
            dpm = p2 - p_prev
            target = dpm if own else a_real[:, k]
            return q2, p2 - comp(dpm - target) * W
        am = q2 - 2 * z[:, k - 1] + z[:, k - 2]
        target = am if own else a_real[:, k]
        return q2 - comp(am - target) * W, p2
    return repl


def one_steps(row, x, A, repl_w=None):
    """z1 (b, 13): mean over tokens and dims of (one step - real)^2 into frames 4..12 from the real context; with the replacement when given"""
    torch = row.torch
    b = x.shape[0]
    z1 = np.full((b, T13), np.nan)
    with torch.no_grad():
        for k in range(C4, T13):
            q = x[:, k - 1]
            p = row.p_ctx(x[:, k - 4: k]) if (row.ckind or row.fam == "RTFq") else None
            q2, p2 = row.step(q, p, A[:, k - 1])
            if repl_w is not None:
                zz = x.clone()
                q2, p2 = repl_w(k, zz, q2, p, p2)
            z1[:, k] = ((q2 - x[:, k]) ** 2).mean((-2, -1)).double().numpy()
    return z1


def draw_px(tok_std, num, pool):
    """standardized tokens (b, 13, 196, 384) -> cloth pixels (b, 13), frames 4..12 (NaN before)"""
    VR = _S["VR"]
    b = tok_std.shape[0]
    raw = (tok_std[:, C4:] * _S["sd"] + _S["mu"]).float().numpy()
    u8 = np.concatenate([VR.draw(_S["decs"][int(num[i]) % 2], raw[i], "cpu") for i in range(b)])
    px = np.full((b, T13), np.nan)
    px[:, C4:] = VR.count(u8, pool).reshape(b, T13 - C4)
    return px


# ------------------------------------------------------------------------------------------------ commands
def cmd_roll(a):
    setup(a.cond)
    torch = _S["torch"]
    torch.set_num_threads(a.threads)
    if a.row not in ROWS[a.cond]:
        raise SystemExit(f"{a.row} is not a {a.cond} row")
    out = Path(a.out) if a.out else OUT
    meta_p = out / f"roll_{a.row}.json"
    if meta_p.exists():
        raise SystemExit(f"{meta_p} exists: never overwritten")
    t0 = time.time()
    row = Row(a.row)
    n = a.max_eps or NEPS
    pool = ProcessPoolExecutor(a.workers) if a.workers > 1 else None
    rec = {"what": "P rollout tokens (design 29.1, 51)", "row": a.row, "cond": a.cond, "checkpoint": row.ckpt, "stats_sha256": _S["stats_sha256"],
           "decoders_sha256": {p: sha256(DEC_DIR / f"D{p}" / "decoder.pt") for p in (0, 1)}, "episodes": n, "sets": {}, "utc": utc(),
           "device": "cpu", "threads": a.threads, "code_sha256": {"pm_p_roll.py": sha256(__file__)}}
    try:
        for lab, key in SETS[a.cond].items():
            x, raw, names, num = load_set(key, n)
            A = row.actions(key, names, raw)
            z, pm = rollout(row, x, A)
            px = draw_px(z, num, pool)
            save_npy(out / "tokens" / a.row / f"{lab}.npy", z.float().numpy())
            if pm is not None:
                save_npy(out / "pmom" / a.row / f"{lab}.npy", pm.float().numpy())
            save_npy(out / "px" / a.row / f"{lab}.npy", px)
            rec["sets"][lab] = {"key": key, "names": names, "numbers": [int(v) for v in num]}
            print(f"P roll {a.row} {lab}", flush=True)
    finally:
        if pool is not None:
            pool.shutdown()
    rec["seconds"] = round(time.time() - t0, 1)
    write_json(meta_p, rec)
    return 0


def stored_px(row, key):
    fam, k = family(row), seed_of(row)
    f, tmpl = STORED[fam]
    f = STORED_RTF0 if (fam == "RTF" and k == 0) else Path(str(f).format(k=k))
    return np.load(f)[tmpl.format(k=k, key=key)], f


def cmd_vrerun(a):
    out = Path(a.out) if a.out else OUT
    res = {"check": "V-rerun (29.7, 51.11): rollout px against the stored evaluation of the same checkpoint, rows 0-19, steps 4-12, relative 1e-3",
           "rows": {}, "files": {}, "utc": utc()}
    ok_all = True
    for cond, rows in ROWS.items():
        for row in rows:
            if not (out / f"roll_{row}.json").exists():
                res["rows"][row] = {"missing": True}
                ok_all = False
                continue
            res["rows"][row] = {}
            for lab, key in SETS[cond].items():
                px = np.load(out / "px" / row / f"{lab}.npy")
                old, f = stored_px(row, key)
                n = px.shape[0]
                o = np.asarray(old, np.float64)[:n, C4:]
                r = np.abs(px[:, C4:] - o) / np.maximum(o, 1.0)
                rm = float(np.nanmax(r)) if np.isfinite(r).any() else float("nan")
                passed = bool(np.isfinite(r).all() and rm <= 1e-3)
                res["rows"][row][lab] = {"rel_max": rm, "passed": passed, "n_cells": int(r.size), "n_over": int((r > 1e-3).sum())}
                res["files"][f"{row}/{lab}"] = {"file": str(f), "sha256": sha256(f)}
                ok_all &= passed
    res["passed"] = bool(ok_all)
    write_json(out / "v_rerun.json", res)
    print(f"V-rerun passed {res['passed']}", flush=True)
    return 0 if res["passed"] else 3


def random_dirs(w, k=5):
    rng = np.random.default_rng(0)
    R = rng.normal(size=(k, w.size))
    basis = [w.reshape(-1) / np.linalg.norm(w)]
    out = []
    for r in R:
        for b_ in basis:
            r = r - (r @ b_) * b_
        r = r / np.linalg.norm(r)
        basis.append(r)
        out.append(r.reshape(w.shape))
    return np.stack(out)


def cmd_oracle(a):
    setup("mid4")
    torch = _S["torch"]
    torch.set_num_threads(a.threads)
    if family(a.row) not in ("B", "M", "C"):
        raise SystemExit("M3 is for the mid4 rows B, M, C (29.5)")
    out = Path(a.out) if a.out else OUT
    fn, fj = out / "m3" / f"{a.row}.npz", out / "m3" / f"{a.row}.json"
    if fn.exists():
        raise SystemExit(f"{fn} exists: never overwritten")
    w = np.load(a.w).astype(np.float64)
    w = w / np.linalg.norm(w)
    R = random_dirs(w)
    t0 = time.time()
    row = Row(a.row)
    n = a.max_eps or NEPS
    pool = ProcessPoolExecutor(a.workers) if a.workers > 1 else None
    arr = {}
    variants = {"orig": None, "w": w, **{f"r{i}": R[i] for i in range(len(R))}}
    try:
        for lab in ("a420", "ind"):
            key = SETS["mid4"][lab]
            x, raw, names, num = load_set(key, n)
            A = row.actions(key, names, raw)
            ar = real_accel(row, x)
            for vn, d in variants.items():
                repl = None if d is None else make_repl(row, d.astype(np.float32), ar)
                z, _ = rollout(row, x, A, repl)
                arr[f"px/{vn}/{lab}"] = draw_px(z, num, pool)
                if lab == "ind" and vn in ("orig", "w"):
                    arr[f"z1/{vn}/ind"] = one_steps(row, x, A, repl)
            if lab == "ind":
                zc = np.full((x.shape[0], T13), np.nan)
                zc[:, 1:] = ((x[:, :-1] - x[:, 1:]) ** 2).mean((-2, -1)).double().numpy()
                arr["z1/copy/ind"] = zc
            print(f"P oracle {a.row} {lab}", flush=True)
    finally:
        if pool is not None:
            pool.shutdown()
    fn.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(fn) + ".tmp.npz", **arr)
    os.replace(str(fn) + ".tmp.npz", fn)
    write_json(fj, {"what": "M3 oracle (design 29.5, 51.8)", "row": a.row, "checkpoint": row.ckpt, "w": str(a.w), "w_sha256": sha256(a.w),
                    "random_dirs_sha256": hashlib.sha256(R.astype(np.float64).tobytes()).hexdigest(), "random_dirs": "default_rng(0) normal (5, 75264), "
                    "Gram-Schmidt against w and each other", "variants": list(variants), "episodes": n, "seconds": round(time.time() - t0, 1),
                    "utc": utc(), "code_sha256": {"pm_p_roll.py": sha256(__file__)}})
    return 0


def cmd_voracle(a):
    setup("mid4")
    torch = _S["torch"]
    torch.set_num_threads(a.threads)
    res = {"check": "V-oracle (29.7): the replacement with the model's own value gives the plain rollout bit for bit", "rows": {}, "utc": utc()}
    rng = np.random.default_rng(1)
    w = rng.normal(size=(NP, VIS))
    w = (w / np.linalg.norm(w)).astype(np.float32)
    for r in a.rows:
        row = Row(r)
        x, raw, names, num = load_set(SETS["mid4"]["a420"], a.max_eps or 2)
        A = row.actions(SETS["mid4"]["a420"], names, raw)
        z0, p0 = rollout(row, x, A)
        z1, p1 = rollout(row, x, A, make_repl(row, w, real_accel(row, x), own=True))
        eq = bool(torch.equal(z0, z1) or torch.allclose(z0, z1, rtol=0, atol=0, equal_nan=True))
        if p0 is not None:
            eq &= bool(torch.allclose(p0, p1, rtol=0, atol=0, equal_nan=True))
        res["rows"][r] = {"bit_equal": eq}
    res["passed"] = all(v["bit_equal"] for v in res["rows"].values())
    write_json(Path(a.out), res)
    print(f"V-oracle passed {res['passed']}", flush=True)
    return 0 if res["passed"] else 3


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("roll")
    r.add_argument("--cond", required=True, choices=("mid4", "nine"))
    r.add_argument("--row", required=True)
    for q in (r,):
        q.add_argument("--threads", type=int, default=8)
        q.add_argument("--workers", type=int, default=4)
        q.add_argument("--max_eps", type=int, default=0)
        q.add_argument("--out", default="")
    v = sub.add_parser("vrerun")
    v.add_argument("--out", default="")
    o = sub.add_parser("oracle")
    o.add_argument("--row", required=True)
    o.add_argument("--w", required=True)
    o.add_argument("--threads", type=int, default=8)
    o.add_argument("--workers", type=int, default=4)
    o.add_argument("--max_eps", type=int, default=0)
    o.add_argument("--out", default="")
    vo = sub.add_parser("voracle")
    vo.add_argument("--rows", nargs="+", default=["B_s1", "M_s0", "C_s0"])
    vo.add_argument("--threads", type=int, default=8)
    vo.add_argument("--max_eps", type=int, default=2)
    vo.add_argument("--out", default=str(OUT / "v_oracle.json"))
    a = ap.parse_args(argv)
    return {"roll": cmd_roll, "vrerun": cmd_vrerun, "oracle": cmd_oracle, "voracle": cmd_voracle}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
