"""H-pview: is the token velocity p a second observation of the cloth's extent? (design results/lab/design/20261208_ptc_pview/design.md, 2-4, 6, 12;
Lab 2026-12-08; Coder). dino_wm env, CPU only (cwd thread0-clothsize, repro/env.sh sourced). Reads; never writes into another experiment's folder.

Data (2, 12): model frames raw 0, 5, .., 60; standardized with the mid4 statistics (data_ssd/cloth_mid4/token_stats.npz, 29ad454f) as C; p = lehami
  p_causal_last of the standardized frames t-3 .. t (PT-C's p), t = 3..12; every input uses frames 3..12.
  read sets (eleven): nine/a060, a080, ind, a125, a160 (in range); nine/a040, nine/a026, ln1/a010 (small side); nine/a200, nine/a248, pr420/a420 (large
    side); 100 episodes each; tokens = the LC6-patch evaluation tokens (evaltok); Real px = counts.npz px/<set> (13 model frames).
  fit episodes: the mid4 training list, per size a060, a080, a125, a160 the first 100 by episode number (400); unshifted tokens = the mid4 cache (C's
    training tokens); shifted frames (0, -16), (0, 16), (-16, 0), (16, 0) (lehami_cloth lc_common.shift: rows then columns, the emptied lines repeat the
    nearest line): the dataset frames (train_cloth.make_dataset of the split) shifted and encoded here on the CPU with the cache's token path
    (lc6p_common.encoder_and_resize, encode); px of every fit frame counted again from the frame (cloth_size_eval.to_u8, cloth_size_eval2.objects), the
    shifted from the shifted frame. Frames with px < 6 are left out (lc_common.MIN_PX).
  V-pos frames: ln1/a010, all 100 episodes, unshifted and moved up 8 and 16 pixels, all encoded here on the CPU; px counted from each frame.
Inputs (3.1): (a) the mean over the 196 standardized tokens of q (384); (a2) q (196 x 384 flattened) on 64 principal axes; (b) p on 64 principal axes;
  (c) |p_i| over the 196 tokens; (d) (a2) and (b) joined (128). The principal axes of q and of p are computed apart on the fit frames (shifted ones
  included), by subspace iteration on the centred data (80 vectors, default_rng(0) start, 6 passes, Rayleigh-Ritz; the change of the 64 Ritz values in the
  last pass is recorded). The probe is lehami_cloth lc_common.Ridge(alpha=1) on the input (standardized inside), target a = ln px; px_hat = exp(probe).
Commands (outputs never overwritten):
  prep    the fit episodes' shifted tokens and px, V-token (65 unshifted frames of the first 5 fit episodes encoded here against the mid4 cache, relative
          max |a - b| / max |b| <= 1e-2, design 12), the V-pos frames -> data_ssd/ptc_pview/{fit_shift.npy, fit_px.npy, vpos.npy, vpos_px.npy, prep.json}
  fit     the probes, the read sets, 3.2's quantities with the bootstrap (default_rng(0), 10,000; per out-of-range set the set's draws first, then its edge
          set's, m4_report.weights_pair; the same draws for every input), V-read, V-pos, V-leak, V-p, V-token's record, Q4 -> runs/ptc_mech/pview/
          probe.npz, probe.json, q4.npz, q4.json (written together at the end)
  roll    3.5: C mid4 s0..2's rollout tokens and p stored by P (runs/ptc_mech/p/tokens, pmom; read only; only the seeds that V-rerun v2 reads) read by (a2)
          and (b), with the real frames of the same rows -> rollout.npz, rollout.json
  video   6: |p_i| on the cloth frame, nine/ind, nine/a248, pr420/a420, nine/a026, row 0, frames 6, 9, 12 -> runs/ptc_mech/pview/video/*.png, frames.json
usage (cwd thread0-clothsize, env sourced): CUDA_VISIBLE_DEVICES= python results/ptc_mech/pm_pview.py prep [--threads 8] [--max_fit N --max_eps N]
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
OUT = Path(os.environ.get("PM_PVIEW_OUT") or ROOT / "runs" / "ptc_mech" / "pview")
STORE = Path(os.environ.get("PM_PVIEW_STORE") or ROOT / "data_ssd" / "ptc_pview")
M4 = ROOT / "data_ssd" / "cloth_mid4"
EVTOK = ROOT / "data_ssd" / "lc6_patch" / "evaltok"
COUNTS = ROOT / "runs" / "lehami_cloth" / "prep" / "counts.npz"
EVAL_H5 = ROOT / "data_ssd" / "lehami_cloth" / "eval_sets.h5"
P_RUNS = ROOT / "runs" / "ptc_mech" / "p"
RAW5 = list(range(0, 65, 5))
FR = list(range(3, 13))
SIZES_FIT = ("a060", "a080", "a125", "a160")
IN = {"a060": "nine/a060", "a080": "nine/a080", "ind": "nine/ind", "a125": "nine/a125", "a160": "nine/a160"}
SMALL = {"a040": "nine/a040", "a026": "nine/a026", "a010": "ln1/a010"}
LARGE = {"a200": "nine/a200", "a248": "nine/a248", "a420": "pr420/a420"}
SETS = {**IN, **SMALL, **LARGE}
EDGE = {"small": "a060", "large": "a160"}
SHIFTS = ((0, -16), (0, 16), (-16, 0), (16, 0))
VPOS = ((0, -8), (0, -16))
NINE_SLOPE = ("a026", "a040", "a060", "a080", "ind", "a125", "a160", "a200", "a248")
INPUTS = ("a", "a2", "b", "c", "d")
K, L_ITER, PASSES = 64, 80, 6
BOOT = 10000
MIN_PX = 6
NP, VIS = 196, 384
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


def fresh(p):
    if Path(p).exists():
        raise SystemExit(f"{p} exists: never overwritten")
    return Path(p)


def number(name):
    return int("".join(ch for ch in Path(name).stem if ch.isdigit()))


def setup():
    if "P" in _S:
        return _S
    sys.path.insert(0, str(ROOT / "results" / "lc6_patch"))
    sys.path.insert(0, str(ROOT / "results" / "lehami_cloth"))
    import lc6p_common as P
    TC = P.dino_env()
    import torch
    import lc_common as L
    import lc_eval as LE                     # lh_common's paths, then lehami.derivative.p_causal_last: the function PT-C's evaluation calls
    p_causal_last = LE.p_causal_last
    s = np.load(M4 / "token_stats.npz")
    _S.update(P=P, TC=TC, torch=torch, L=L, pcl=p_causal_last, mu=s["token_mean"].astype(np.float32), sd=s["token_std"].astype(np.float32))
    return _S


def std(tok):
    """raw tokens (..., 196, 384) -> standardized float32 (the mid4 statistics; lc6p_train.Standardize's expression in numpy)"""
    return (np.asarray(tok, np.float32) - _S["mu"]) / _S["sd"]


def p_of(x):
    """standardized frames (..., 13, 196, 384) -> p (..., 10, 196, 384) at t = 3..12 (p_causal_last of t-3..t, float32)"""
    torch = _S["torch"]
    t = torch.from_numpy(np.ascontiguousarray(x, np.float32))
    sh = t.shape
    flat = t.reshape(-1, sh[-3], sh[-2] * sh[-1])
    out = torch.stack([_S["pcl"](flat[:, k - 3: k + 1]) for k in FR], 1)
    return out.reshape(*sh[:-3], len(FR), sh[-2], sh[-1]).numpy()


def px_of(u8):
    from cloth_size_eval2 import objects
    return np.asarray(objects(np.ascontiguousarray(u8))[0]["px"], np.float64)


# ------------------------------------------------------------------------------------------------ episodes
def fit_list(max_fit=0):
    ix = json.load(open(M4 / "cache" / "index.json"))
    eps = ix["sets"]["train"]["episodes"]
    out = []
    for s in SIZES_FIT:
        mine = sorted((e for e in eps if e["size"] == s), key=lambda e: number(e["name"]))[:100]
        out += mine[: max_fit] if max_fit else mine
    return out, ix


def cache_tokens(e):
    t = _S.setdefault("cache", np.load(M4 / "cache" / "train_tokens.npy", mmap_mode="r"))
    return np.asarray(t[e["offset"] + np.array(RAW5)])


def eval_tokens(key, n):
    ev = _S.setdefault("ev", json.load(open(EVTOK / "index.json")))
    t = np.load(EVTOK / ev["sets"][key]["file"], mmap_mode="r")
    return t[:n], ev["sets"][key]


def encoder():
    if "enc" not in _S:
        S, cfg = _S["TC"].load_cfg()
        enc, resize = _S["P"].encoder_and_resize(cfg, _S["torch"].device("cpu"))
        _S.update(enc=enc, resize=resize, cfg=cfg)
    return _S["enc"], _S["resize"]


def frames_of(ds, name):
    """the dataset's 65 frames of an episode in [-1, 1], (65, 3, 224, 224)"""
    i = ds.video_names.index(name)
    return ds.get_frames(i, range(65))[0]["visual"]


# ------------------------------------------------------------------------------------------------ prep
def cmd_prep(a):
    S = setup()
    torch, P, L = S["torch"], S["P"], S["L"]
    torch.set_num_threads(a.threads)
    from cloth_size_eval import to_u8
    STORE.mkdir(parents=True, exist_ok=True)
    pj = fresh(STORE / "prep.json")
    enc, resize = encoder()
    eps, ix = fit_list(a.max_fit)
    n = len(eps)
    sh = np.lib.format.open_memmap(str(STORE / "fit_shift.tmp.npy"), mode="w+", dtype=np.float16, shape=(n, len(SHIFTS), 13, NP, VIS))
    fpx = np.zeros((n, 1 + len(SHIFTS), 13))
    dsc = {}
    vt = []
    t0 = time.time()
    for i, e in enumerate(eps):
        ds = dsc.setdefault(e["split"], S["TC"].make_dataset(S["cfg"], e["split"]))
        vis = frames_of(ds, e["name"])[RAW5]
        fpx[i, 0] = px_of(to_u8(vis))
        for j, (dx, dy) in enumerate(SHIFTS):
            v = L.shift(vis, dx, dy)
            fpx[i, 1 + j] = px_of(to_u8(v))
            sh[i, j] = P.encode(enc, resize, v, torch.device("cpu")).numpy()
        if i < 5:
            mine = P.encode(enc, resize, vis, torch.device("cpu")).numpy().astype(np.float64)
            ref = cache_tokens(e).astype(np.float64)
            vt.append(float(np.abs(mine - ref).max() / np.abs(ref).max()))
        if i % 20 == 0:
            print(f"pview prep fit {i}/{n} ({time.time() - t0:.0f} s)", flush=True)
    sh.flush()
    del sh
    os.replace(STORE / "fit_shift.tmp.npy", STORE / "fit_shift.npy")
    np.save(STORE / "fit_px.npy", fpx)
    # V-pos frames: ln1/a010, unshifted and up 8, 16, all encoded here
    stats = None
    d = P.eval_dataset(S["cfg"], "ln1/a010", stats)
    names = [str(x) for x in np.load(COUNTS)["names/ln1/a010"]][: (a.max_eps or 100)]
    vp = np.lib.format.open_memmap(str(STORE / "vpos.tmp.npy"), mode="w+", dtype=np.float16, shape=(len(names), 1 + len(VPOS), 13, NP, VIS))
    vpx = np.zeros((len(names), 1 + len(VPOS), 13))
    for i, nm in enumerate(names):
        vis = frames_of(d, nm)[RAW5]
        for j, (dx, dy) in enumerate(((0, 0),) + VPOS):
            v = L.shift(vis, dx, dy)
            vpx[i, j] = px_of(to_u8(v))
            vp[i, j] = P.encode(enc, resize, v, torch.device("cpu")).numpy()
    vp.flush()
    del vp
    os.replace(STORE / "vpos.tmp.npy", STORE / "vpos.npy")
    np.save(STORE / "vpos_px.npy", vpx)
    rec = {"what": "H-pview prep (design 2, 3.3, 12)", "fit_episodes": [f"{e['split']}/{e['name']}" for e in eps], "shifts": SHIFTS, "vpos_shifts": VPOS,
           "vpos_episodes": names, "v_token": {"frames": 13 * len(vt), "rel_max_per_episode": vt, "rel_max": max(vt) if vt else None,
                                               "passed": bool(vt and max(vt) <= 1e-2), "rule": "max |CPU - cache| / max |cache| <= 1e-2 (design 12)"},
           "cache_index_sha256": sha256(M4 / "cache" / "index.json"), "token_path": ix.get("token_path"), "device": "cpu", "threads": a.threads,
           "seconds": round(time.time() - t0, 1), "utc": utc(), "code_sha256": {"pm_pview.py": sha256(__file__)}}
    write_json(pj, rec)
    print(f"pview prep: written ({n} fit episodes)", flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ fit
def fit_blocks(eps, use_shift):
    """per fit episode: (q (V, 10, 196, 384) standardized, p (V, 10, 196, 384), px (V, 10)); V = 1 + 4 shifted when used"""
    sh = np.load(STORE / "fit_shift.npy", mmap_mode="r")
    fpx = np.load(STORE / "fit_px.npy")
    for i, e in enumerate(eps):
        x = [std(cache_tokens(e))]
        if use_shift:
            x += [std(sh[i, j]) for j in range(len(SHIFTS))]
        x = np.stack(x)
        yield x[:, 3:13], p_of(x), fpx[i, : x.shape[0], 3:13]


def subspace(blocks, D, seed=0):
    """top-K principal axes of the rows yielded by blocks() (a callable giving (rows, D) float32 arrays), by subspace iteration; (mean, axes (D, K), conv)"""
    n, s = 0, np.zeros(D)
    for X in blocks():
        s += X.sum(0)
        n += X.shape[0]
    mean = s / n
    Q = np.linalg.qr(np.random.default_rng(seed).normal(size=(D, L_ITER)))[0]
    prev = None
    conv = None
    for it in range(PASSES):
        Z = np.zeros((D, L_ITER))
        for X in blocks():
            Xc = X.astype(np.float64) - mean
            Z += Xc.T @ (Xc @ Q)
        B = Q.T @ Z
        val, U = np.linalg.eigh((B + B.T) / 2)
        order = np.argsort(val)[::-1]
        val = val[order][:K]
        if prev is not None:
            conv = float(np.abs(val - prev).max() / max(abs(val[0]), 1e-300))
        prev = val
        Q = np.linalg.qr(Z)[0]
    axes = (Q @ U[:, order])[:, :K]
    return mean, axes, {"passes": PASSES, "vectors": L_ITER, "ritz_change_last": conv}


def features(q, p, pca):
    """q, p (rows, 196, 384) -> dict of the five inputs (rows, dims)"""
    r = q.shape[0]
    qf, pf = q.reshape(r, -1).astype(np.float64), p.reshape(r, -1).astype(np.float64)
    a2 = (qf - pca["q"][0]) @ pca["q"][1]
    b = (pf - pca["p"][0]) @ pca["p"][1]
    return {"a": q.mean(1).astype(np.float64), "a2": a2, "b": b, "c": np.linalg.norm(p.astype(np.float64), axis=-1), "d": np.concatenate([a2, b], 1)}


def weights_pair(n_s, n_e):
    rng = np.random.default_rng(0)
    Ws = rng.multinomial(n_s, np.full(n_s, 1.0 / n_s), size=BOOT).astype(np.float64)
    We = rng.multinomial(n_e, np.full(n_e, 1.0 / n_e), size=BOOT).astype(np.float64)
    return Ws, We


def cmd_fit(a):
    S = setup()
    S["torch"].set_num_threads(a.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    for f in ("probe.npz", "probe.json", "q4.npz", "q4.json"):
        fresh(OUT / f)
    prep = json.load(open(STORE / "prep.json"))
    use_shift = bool(prep["v_token"]["passed"])
    eps, _ = fit_list(a.max_fit)
    t0 = time.time()
    # principal axes of q and p on the fit frames
    def qblocks():
        for q, p, _ in fit_blocks(eps, use_shift):
            yield q.reshape(-1, NP * VIS)

    def pblocks():
        for q, p, _ in fit_blocks(eps, use_shift):
            yield p.reshape(-1, NP * VIS)
    pca = {"q": subspace(qblocks, NP * VIS), "p": subspace(pblocks, NP * VIS)}
    Xs, ys, taus = {k: [] for k in INPUTS}, [], []
    for j, (q, p, px) in enumerate(fit_blocks(eps, use_shift)):
        V = q.shape[0]
        f = features(q.reshape(-1, NP, VIS), p.reshape(-1, NP, VIS), pca)
        keep = (px.reshape(-1) >= MIN_PX) & np.isfinite(px.reshape(-1))
        for k in INPUTS:
            Xs[k].append(f[k][keep])
        ys.append(np.log(px.reshape(-1)[keep]))
        taus.append(np.linalg.norm(p[0].astype(np.float64), axis=-1).reshape(-1))          # unshifted only
    y = np.concatenate(ys)
    probes = {k: S["L"].Ridge(alpha=1.0).fit(np.concatenate(Xs[k]), y) for k in INPUTS}
    tau = float(np.percentile(np.concatenate(taus), 90))
    del Xs
    # the read sets
    arr = {}
    c = np.load(COUNTS)
    names_read = {}
    q4 = {}
    import h5py
    from eval_acwm_phys_quant import measure
    with h5py.File(EVAL_H5, "r") as h5:
        for lab, key in SETS.items():
            tok, meta = eval_tokens(key, a.max_eps or 100)
            n = tok.shape[0]
            names_read[lab] = [f"{key}/{x}" for x in meta["names"][:n]]
            px = np.asarray(c[f"px/{key}"], np.float64)[:n][:, FR]
            keep = np.isfinite(px) & (px >= MIN_PX)
            arr[f"px/{lab}"], arr[f"keep/{lab}"] = px, keep
            pred = {k: np.zeros((n, len(FR))) for k in INPUTS}
            ein, eout, nin, nout, ntau = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n), np.zeros(n), np.zeros((n, len(FR)))
            pix = h5[key]["pixels"]
            for i in range(n):
                x = std(np.asarray(tok[i][RAW5]))
                p = p_of(x[None])[0]
                f = features(x[3:13], p, pca)
                for k in INPUTS:
                    pred[k][i] = np.exp(probes[k].predict(f[k]))
                pn = np.linalg.norm(p.astype(np.float64), axis=-1)                              # (10, 196)
                ntau[i] = (pn > tau).sum(1)
                e_i, e_o = [], []
                for jj, t in enumerate(FR):
                    rgb = np.asarray(pix[i * 65 + RAW5[t]])
                    m = measure("cloth_sim", rgb)[1]["cloth"].astype(np.float64)
                    fi = m.reshape(14, 16, 14, 16).mean((1, 3)).reshape(-1)
                    ins, edg, out_ = fi >= 0.9, (fi > 0.1) & (fi < 0.9), fi <= 0.1
                    if edg.any() and ins.any():
                        e_i.append(pn[jj][edg].mean() / pn[jj][ins].mean())
                    if edg.any() and out_.any():
                        e_o.append(pn[jj][edg].mean() / pn[jj][out_].mean())
                ein[i] = np.mean(e_i) if e_i else np.nan
                eout[i] = np.mean(e_o) if e_o else np.nan
                nin[i], nout[i] = len(e_i), len(e_o)
            for k in INPUTS:
                arr[f"pxhat/{k}/{lab}"] = pred[k]
            q4[lab] = {"E_in": ein, "E_out": eout, "nframes_in": nin, "nframes_out": nout, "n_tau": ntau}
            print(f"pview fit {lab} ({time.time() - t0:.0f} s)", flush=True)
    # V-pos on ln1/a010 (CPU-encoded frames)
    vp = np.load(STORE / "vpos.npy", mmap_mode="r")
    vpx = np.load(STORE / "vpos_px.npy")
    nv = vp.shape[0]
    vpred = {k: np.zeros((nv, 1 + len(VPOS), len(FR))) for k in INPUTS}
    for i in range(nv):
        for j in range(1 + len(VPOS)):
            x = std(vp[i, j])
            p = p_of(x[None])[0]
            f = features(x[3:13], p, pca)
            for k in INPUTS:
                vpred[k][i, j] = np.exp(probes[k].predict(f[k]))
    dropped = {str(abs(dy)): np.any(vpx[:, 1 + j, 3:13] != vpx[:, 0, 3:13], axis=1) for j, (_, dy) in enumerate(VPOS)}
    for j, (_, dy) in enumerate(VPOS):
        arr[f"vpos/px/{abs(dy)}"] = vpx[:, 1 + j, 3:13]
        arr[f"vpos/dropped/{abs(dy)}"] = dropped[str(abs(dy))]
        for k in INPUTS:
            arr[f"vpos/pxhat/{k}/{abs(dy)}"] = vpred[k][:, 1 + j]
    for k in INPUTS:
        arr[f"vpos/pxhat/{k}/0"] = vpred[k][:, 0]
    arr["vpos/px/0"] = vpx[:, 0, 3:13]
    # quantities
    R = {lab: arr[f"px/{lab}"] for lab in SETS}
    vals, D = {k: {} for k in INPUTS}, {"qp": {}, "qd": {}}
    for k in INPUTS:
        for lab in SETS:
            ph, px, kp = arr[f"pxhat/{k}/{lab}"], R[lab], arr[f"keep/{lab}"]
            vals[k].setdefault("P_X", {})[lab] = float(ph[kp].sum() / px[kp].sum())
        a_all = np.concatenate([np.log(R[l][arr[f"keep/{l}"]]) for l in IN])
        ah = np.concatenate([np.log(arr[f"pxhat/{k}/{l}"][arr[f"keep/{l}"]]) for l in IN])
        vals[k]["R2_in"] = float(1 - ((a_all - ah) ** 2).sum() / ((a_all - a_all.mean()) ** 2).sum())
    draws_u = {k: {} for k in INPUTS}
    dd = {}
    for side, sets in (("small", SMALL), ("large", LARGE)):
        e = EDGE[side]
        sgn = 1.0 if side == "small" else -1.0
        for lab in sets:
            n_s, n_e = R[lab].shape[0], R[e].shape[0]
            Ws, We = weights_pair(n_s, n_e)
            rs = lambda W, x: W @ np.nansum(x, 1)
            d_pt = abs(np.log(np.nansum(R[lab]) / n_s / (np.nansum(R[e]) / n_e)))
            d_dr = np.abs(np.log((rs(Ws, R[lab]) / Ws.sum(1)) / (rs(We, R[e]) / We.sum(1))))
            dd[lab] = d_pt
            for k in INPUTS:
                kp = arr[f"keep/{lab}"]
                ph = np.where(kp, arr[f"pxhat/{k}/{lab}"], 0.0)
                pxk = np.where(kp, R[lab], 0.0)
                g_pt = sgn * np.log(ph.sum() / pxk.sum())
                g_dr = sgn * np.log((Ws @ ph.sum(1)) / (Ws @ pxk.sum(1)))
                vals[k].setdefault("d", {})[lab] = d_pt
                vals[k].setdefault("g", {})[lab] = float(g_pt)
                vals[k].setdefault("u", {})[lab] = float(g_pt / d_pt)
                draws_u[k][lab] = g_dr / d_dr
            for name, (x1, x2) in (("qp", ("a2", "b")), ("qd", ("a2", "d"))):
                dr = draws_u[x1][lab] - draws_u[x2][lab]
                D[name][lab] = {"value": vals[x1]["u"][lab] - vals[x2]["u"][lab], "ci": [float(np.percentile(dr, 2.5)), float(np.percentile(dr, 97.5))]}
    v_read = {k: {"P_X": {l: vals[k]["P_X"][l] for l in IN}, "passed": all(0.90 <= vals[k]["P_X"][l] <= 1.10 for l in IN)} for k in INPUTS}
    v_pos = {}
    for k in INPUTS:
        rec = {}
        for j, (_, dy) in enumerate(VPOS):
            keep_ep = ~dropped[str(abs(dy))]
            s0 = vpred[k][keep_ep, 0].sum()
            s1 = vpred[k][keep_ep, 1 + j].sum()
            rec[str(abs(dy))] = {"abs_ln_ratio": float(abs(np.log(s1 / s0))) if keep_ep.any() else None, "episodes_used": int(keep_ep.sum())}
        ok = all(v["abs_ln_ratio"] is not None and v["abs_ln_ratio"] <= 0.10 for v in rec.values())
        v_pos[k] = {**rec, "passed": bool(ok and use_shift), "read": "읽지 않음 (V-token)" if not use_shift else None}
    fit_names = {f"{e['split']}/{e['name']}" for e in eps}
    read_names = {f"{S['L'].SETS[SETS[l]][1]}/{n.split('/')[-1]}" for l in SETS for n in names_read[l]}        # (split, name) of lc_common.SETS
    v_leak = {"overlap": sorted(fit_names & read_names), "fit_splits": sorted({e["split"] for e in eps}),
              "passed": not (fit_names & read_names) and all(e["split"].split("_")[0] in SIZES_FIT for e in eps)}
    v_p = vp_check()
    rec = {"what": "H-pview probes (design 3, 12)", "fit_episodes": len(eps), "fit_frames": int(len(y)), "shifted_in_fit": use_shift, "pca_k": K,
           "pca": {k: v[2] for k, v in pca.items()}, "alpha": 1.0, "inputs": list(INPUTS), "sets": SETS, "v_read": v_read, "v_pos": v_pos,
           "v_leak": v_leak, "v_p": v_p, "v_token": prep["v_token"], "values": vals, "D": D, "d": dd,
           "prep_sha256": sha256(STORE / "prep.json"), "utc": utc(), "code_sha256": {"pm_pview.py": sha256(__file__)}, "max_eps": a.max_eps, "max_fit": a.max_fit}
    q4arr = {f"{k}/{lab}": v for lab, d_ in q4.items() for k, v in d_.items()}
    # Q4 quantities
    q4j = {"what": "H-pview Q4 (design 4)", "tau": tau, "tau_rule": "the 90th percentile of |p_i| over the unshifted fit frames 3..12", "sets": {}}
    rng_sets = {}
    for lab in SETS:
        for k in ("E_in", "E_out"):
            v = q4[lab][k]
            ok = np.isfinite(v)
            rng = np.random.default_rng(0)
            idx = rng.integers(0, ok.sum(), size=(BOOT, ok.sum())) if ok.sum() else None
            dr = v[ok][idx].mean(1) if idx is not None else np.array([np.nan])
            rng_sets.setdefault(lab, {})[k] = {"mean": float(np.nanmean(v)) if ok.any() else None, "ci": [float(np.percentile(dr, 2.5)), float(np.percentile(dr, 97.5))],
                                              "episodes_used": int(ok.sum())}
        rng_sets[lab]["frames_excluded_in"] = int(len(FR) * len(q4[lab]["E_in"]) - q4[lab]["nframes_in"].sum())
        rng_sets[lab]["frames_excluded_out"] = int(len(FR) * len(q4[lab]["E_out"]) - q4[lab]["nframes_out"].sum())
        rng_sets[lab]["mean_n_tau"] = float(q4[lab]["n_tau"].mean())
        rng_sets[lab]["mean_px"] = float(np.nanmean(R[lab]))
    q4j["sets"] = rng_sets
    pts = [(np.log(rng_sets[l]["mean_px"]), np.log(rng_sets[l]["mean_n_tau"])) for l in NINE_SLOPE if rng_sets[l]["mean_n_tau"] >= 1]
    used = [l for l in NINE_SLOPE if rng_sets[l]["mean_n_tau"] >= 1]
    if len(pts) >= 2:
        xs, ys_ = np.array(pts).T
        sl, ic = np.polyfit(xs, ys_, 1)
        r2 = 1 - ((ys_ - (sl * xs + ic)) ** 2).sum() / ((ys_ - ys_.mean()) ** 2).sum()
        q4j.update(slope=float(sl), r2=float(r2), sets_used=used, sets_excluded=[l for l in NINE_SLOPE if l not in used])
    q4j.update(utc=utc(), code_sha256={"pm_pview.py": sha256(__file__)})
    np.savez(str(OUT / "probe.tmp.npz"), **arr)
    np.savez(str(OUT / "q4.tmp.npz"), **q4arr)
    os.replace(OUT / "probe.tmp.npz", OUT / "probe.npz")
    os.replace(OUT / "q4.tmp.npz", OUT / "q4.npz")
    write_json(OUT / "q4.json", q4j)
    write_json(OUT / "probe.json", rec)
    np.savez(str(STORE / "probes.npz"), **{f"pca/{k}/mean": v[0] for k, v in pca.items()}, **{f"pca/{k}/axes": v[1] for k, v in pca.items()},
             **{f"ridge/{k}/{f}": getattr(probes[k], f) for k in INPUTS for f in ("mu", "sd", "w", "b0")}, tau=np.array(tau))
    print("pview fit: written", flush=True)
    return 0


def vp_check():
    """V-p (3.3): this file's p (numpy standardization, then p_causal_last) equals the p of PT-C's evaluation path: lc6p_train.Standardize's expression
    ((tok.float() - token_mean) / token_std, torch float32, the mid4 statistics as m4_train.swap sets them) and lc_eval.p_causal_last of frames t-3..t
    (nine/ind rows 0-1, t = 3..12), bit for bit"""
    torch = _S["torch"]
    tok, _ = eval_tokens("nine/ind", 2)
    t = torch.from_numpy(np.ascontiguousarray(tok[:, RAW5])).float()
    mu, sd = torch.as_tensor(_S["mu"], dtype=torch.float32), torch.as_tensor(_S["sd"], dtype=torch.float32)
    Z = ((t - mu) / sd).reshape(2, 13, -1)
    theirs = torch.stack([_S["pcl"](Z[:, k - 3: k + 1].float()) for k in FR], 1).numpy()
    mine = p_of(std(np.asarray(tok[:, RAW5])))
    eq = bool(np.array_equal(theirs.reshape(mine.shape), mine))
    return {"frames_checked": 2 * len(FR), "bit_equal": eq, "passed": eq,
            "rule": "this file's p = lc_eval.p_causal_last of lc6p_train.Standardize's expression with the mid4 statistics (torch float32)"}


# ------------------------------------------------------------------------------------------------ 3.5 and 6
def cmd_roll(a):
    setup()
    OUT.mkdir(parents=True, exist_ok=True)
    fn, fj = fresh(OUT / "rollout.npz"), fresh(OUT / "rollout.json")
    pr = np.load(STORE / "probes.npz")
    L = _S["L"]
    probes = {}
    for k in ("a2", "b"):
        r = L.Ridge(alpha=1.0)
        r.mu, r.sd, r.w, r.b0 = (pr[f"ridge/{k}/{f}"] for f in ("mu", "sd", "w", "b0"))
        r.zero = np.zeros_like(r.mu, bool)
        probes[k] = r
    pca = {k: (pr[f"pca/{k}/mean"], pr[f"pca/{k}/axes"]) for k in ("q", "p")}
    vr = json.load(open(P_RUNS / "v_rerun_v2.json"))
    readable = set(vr["readable_rows"])
    arr, rec = {}, {"what": "H-pview 3.5 (descriptive)", "rows": {}, "v_rerun_sha256": sha256(P_RUNS / "v_rerun_v2.json"), "sets": ["ind", "a200", "a248", "a420"]}
    c = np.load(COUNTS)
    sets = {"ind": "nine/ind", "a200": "nine/a200", "a248": "nine/a248", "a420": "pr420/a420"}
    for lab, key in sets.items():
        tok, _ = eval_tokens(key, 20)
        x = std(np.asarray(tok[:, RAW5]))
        p = p_of(x)
        q = x[:, 4:13]
        for k, src in (("a2", "q"), ("b", "p")):
            v = (q if src == "q" else p[:, 1:]).reshape(-1, NP * VIS).astype(np.float64)
            sc = (v - pca[src][0]) @ pca[src][1]
            arr[f"real/pxhat/{k}/{lab}"] = np.exp(probes[k].predict(sc)).reshape(20, 9)
        arr[f"real/px/{lab}"] = np.asarray(c[f"px/{key}"], np.float64)[:20, 4:13]
    for s in (0, 1, 2):
        row = f"C_s{s}"
        if row not in readable:
            rec["rows"][row] = "읽지 못함 (check: V-rerun)"
            continue
        rec["rows"][row] = {}
        for lab in sets:
            tf, pf = P_RUNS / "tokens" / row / f"{lab}.npy", P_RUNS / "pmom" / row / f"{lab}.npy"
            q = np.load(tf, mmap_mode="r")[:, 4:13].reshape(-1, NP * VIS).astype(np.float64)
            p = np.load(pf, mmap_mode="r")[:, 4:13].reshape(-1, NP * VIS).astype(np.float64)
            arr[f"roll/pxhat/a2/{row}/{lab}"] = np.exp(probes["a2"].predict((q - pca["q"][0]) @ pca["q"][1])).reshape(20, 9)
            arr[f"roll/pxhat/b/{row}/{lab}"] = np.exp(probes["b"].predict((p - pca["p"][0]) @ pca["p"][1])).reshape(20, 9)
            rec["rows"][row][lab] = {"tokens_sha256": sha256(tf), "pmom_sha256": sha256(pf)}
    np.savez(str(fn) + ".tmp.npz", **arr)
    os.replace(str(fn) + ".tmp.npz", fn)
    rec.update(utc=utc(), code_sha256={"pm_pview.py": sha256(__file__)}, note="the u of 3.5 is the Analyst's from these arrays and probe.json's d")
    write_json(fj, rec)
    print("pview roll: written", flush=True)
    return 0


def cmd_video(a):
    setup()
    from PIL import Image
    import h5py
    od = OUT / "video"
    if (od / "frames.json").exists():
        raise SystemExit(f"{od}/frames.json exists: never overwritten")
    od.mkdir(parents=True, exist_ok=True)
    rec = {"what": "H-pview 6: |p_i| over the cloth frame (red, alpha by |p_i| / the frame's max)", "frames": {}}
    with h5py.File(EVAL_H5, "r") as h5:
        for lab, key in (("ind", "nine/ind"), ("a248", "nine/a248"), ("a420", "pr420/a420"), ("a026", "nine/a026")):
            tok, _ = eval_tokens(key, 1)
            x = std(np.asarray(tok[:, RAW5]))
            pn = np.linalg.norm(p_of(x)[0].astype(np.float64), axis=-1)                     # (10, 196)
            for t in (6, 9, 12):
                rgb = np.asarray(h5[key]["pixels"][RAW5[t]]).astype(np.float64)
                m = pn[FR.index(t)].reshape(14, 14)
                m = np.kron(m / max(m.max(), 1e-12), np.ones((16, 16)))
                over = rgb * (1 - 0.6 * m[..., None]) + np.array([255.0, 0, 0]) * 0.6 * m[..., None]
                f = od / f"{lab}_row0_frame{t:02d}.png"
                Image.fromarray(np.clip(over, 0, 255).astype(np.uint8)).save(f)
                rec["frames"][f.name] = sha256(f)
    rec["utc"] = utc()
    write_json(od / "frames.json", rec)
    print("pview video: written", flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("prep", "fit", "roll", "video"):
        q = sub.add_parser(name)
        q.add_argument("--threads", type=int, default=8)
        q.add_argument("--max_fit", type=int, default=0, help="tests: fit episodes per size")
        q.add_argument("--max_eps", type=int, default=0, help="tests: episodes per read set")
    a = ap.parse_args(argv)
    return {"prep": cmd_prep, "fit": cmd_fit, "roll": cmd_roll, "video": cmd_video}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
