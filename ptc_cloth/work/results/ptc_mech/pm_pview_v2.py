"""H-pview v2 (design results/lab/design/20261208_ptc_pview/design.md 2-4, 12; Engineer's record results/lab/shared/engineer/20261208_ptc_pview.md 5;
Coder 2026-12-08). pm_pview.py (SHA256SUMS_pm_pview ed5f0dd5, not passed, not changed) is imported for every helper; prep, roll and video are its commands.
fit is rewritten here with three changes:
  1 the principal axes (subspace2): subspace iteration with Rayleigh-Ritz on the same basis. Each pass: Z = C Q over the data, B = Q^T Z, the Ritz pairs of
    B, axes = Q @ (the top 64 eigenvectors of B), then Q <- qr(Z) for the next pass (v1 multiplied the eigenvectors of B by the new Q: not the principal
    axes). 128 vectors, default_rng(0) start. Stop rule fixed before the values: the smallest cosine of the principal angles between the 64-axis subspaces of
    two passes in a row >= 0.999 and every Ritz value's relative change <= 1e-3; at most 40 passes (then converged false). The record has the passes, the
    smallest cosine, the largest Ritz change and converged.
  2 the principal axes and tau use the kept fit frames only (px >= 6, as the probes; design 2); the excluded counts are written ("excluded").
  3 the kept rows of q and p (float32) are written once to data_ssd/ptc_pview/rows_q.npy, rows_p.npy and every pass reads them in blocks of 1,000 rows
    (the rows are what v1 computed; only the reading changes).
  4 code_sha256 holds pm_pview.py and pm_pview_v2.py.
Keys and files are v1's (probe.npz/json, q4.npz/json; data_ssd/ptc_pview/probes.npz).
usage (cwd thread0-clothsize, env sourced): CUDA_VISIBLE_DEVICES= python results/ptc_mech/pm_pview_v2.py fit [--threads 8]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pm_pview as V1  # noqa: E402
from pm_pview import *  # noqa: E402,F401,F403  (the helpers and constants of v1)

L_VEC, MAX_PASSES, TOL_COS, TOL_RITZ = 128, 40, 0.999, 1e-3
ROW_BLOCK = 1000


def subspace2(blocks, D, k=K, l=L_VEC, max_passes=MAX_PASSES, seed=0):
    """top-k principal axes of the rows of blocks() (a callable giving (rows, D) arrays): (mean, axes (D, k), record)"""
    n, s = 0, np.zeros(D)
    for X in blocks():
        s += np.asarray(X, np.float64).sum(0)
        n += X.shape[0]
    mean = s / n
    Q = np.linalg.qr(np.random.default_rng(seed).normal(size=(D, l)))[0]
    prev_axes, prev_val = None, None
    rec = {"vectors": l, "max_passes": max_passes, "rule": f"min cos of the principal angles between two passes' {k}-axis subspaces >= {TOL_COS} and every "
           f"Ritz value's relative change <= {TOL_RITZ}", "rows": int(n)}
    for it in range(1, max_passes + 1):
        Z = np.zeros((D, l))
        for X in blocks():
            Xc = np.asarray(X, np.float64) - mean
            Z += Xc.T @ (Xc @ Q)
        B = Q.T @ Z
        val, U = np.linalg.eigh((B + B.T) / 2)
        order = np.argsort(val)[::-1][:k]
        val, axes = val[order], Q @ U[:, order]
        done = False
        if prev_axes is not None:
            cos_min = float(np.linalg.svd(prev_axes.T @ axes, compute_uv=False).min())
            ritz = float((np.abs(val - prev_val) / np.maximum(np.abs(val), 1e-300)).max())
            rec.update(passes=it, min_cos=cos_min, max_ritz_change=ritz)
            done = cos_min >= TOL_COS and ritz <= TOL_RITZ
        prev_axes, prev_val = axes, val
        if done:
            break
        Q = np.linalg.qr(Z)[0]
    rec["converged"] = bool(done)
    rec.setdefault("passes", 1)
    return mean, axes, rec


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
    # principal axes of q and p on the kept fit frames (px >= 6, design 2), and tau on the kept unshifted frames (Engineer, record 5)
    ex = {"fit_rows": 0, "fit_rows_excluded_px": 0, "tau_frames_excluded_px": 0}

    def kept(px):
        return (px.reshape(-1) >= MIN_PX) & np.isfinite(px.reshape(-1))

    # the kept rows of q and p written once (float32, data_ssd/ptc_pview/rows_{q,p}.npy), so a pass reads them instead of computing p again
    n_rows = 0
    for q, p, px in fit_blocks(eps, use_shift):
        n_rows += int(kept(px).sum())
    mm = {k: np.lib.format.open_memmap(str(STORE / f"rows_{k}.tmp.npy"), mode="w+", dtype=np.float32, shape=(n_rows, NP * VIS)) for k in ("q", "p")}
    at = 0
    for q, p, px in fit_blocks(eps, use_shift):
        kp = kept(px)
        m = int(kp.sum())
        mm["q"][at: at + m] = q.reshape(-1, NP * VIS)[kp]
        mm["p"][at: at + m] = p.reshape(-1, NP * VIS)[kp]
        at += m
    for k in mm:
        mm[k].flush()
    del mm
    for k in ("q", "p"):
        os.replace(STORE / f"rows_{k}.tmp.npy", STORE / f"rows_{k}.npy")

    def blocks_of(k):
        def gen():
            R = np.load(STORE / f"rows_{k}.npy", mmap_mode="r")
            for s0 in range(0, R.shape[0], ROW_BLOCK):
                yield np.asarray(R[s0: s0 + ROW_BLOCK])
        return gen
    pca = {"q": subspace2(blocks_of("q"), NP * VIS), "p": subspace2(blocks_of("p"), NP * VIS)}
    Xs, ys, taus = {k: [] for k in INPUTS}, [], []
    for j, (q, p, px) in enumerate(fit_blocks(eps, use_shift)):
        f = features(q.reshape(-1, NP, VIS), p.reshape(-1, NP, VIS), pca)
        keep = kept(px)
        ex["fit_rows"] += int(keep.size)
        ex["fit_rows_excluded_px"] += int((~keep).sum())
        for k in INPUTS:
            Xs[k].append(f[k][keep])
        ys.append(np.log(px.reshape(-1)[keep]))
        k0 = kept(px[0])
        ex["tau_frames_excluded_px"] += int((~k0).sum())
        taus.append(np.linalg.norm(p[0][k0].astype(np.float64), axis=-1).reshape(-1))          # unshifted, kept frames only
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
           "pca": {k: v[2] for k, v in pca.items()}, "excluded": ex, "alpha": 1.0, "inputs": list(INPUTS), "sets": SETS, "v_read": v_read, "v_pos": v_pos,
           "v_leak": v_leak, "v_p": v_p, "v_token": prep["v_token"], "values": vals, "D": D, "d": dd,
           "prep_sha256": sha256(STORE / "prep.json"), "utc": utc(), "code_sha256": {"pm_pview.py": sha256(V1.__file__), "pm_pview_v2.py": sha256(__file__)}, "max_eps": a.max_eps, "max_fit": a.max_fit}
    q4arr = {f"{k}/{lab}": v for lab, d_ in q4.items() for k, v in d_.items()}
    # Q4 quantities
    q4j = {"what": "H-pview Q4 (design 4)", "tau": tau, "tau_rule": "the 90th percentile of |p_i| over the unshifted fit frames 3..12 with px >= 6",
           "tau_frames_excluded_px": ex["tau_frames_excluded_px"], "sets": {}}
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
    q4j.update(utc=utc(), code_sha256={"pm_pview.py": sha256(V1.__file__), "pm_pview_v2.py": sha256(__file__)})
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




def main(argv=None):
    import argparse
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["fit"]:
        ap = argparse.ArgumentParser(prog="pm_pview_v2.py fit")
        ap.add_argument("--threads", type=int, default=8)
        ap.add_argument("--max_fit", type=int, default=0)
        ap.add_argument("--max_eps", type=int, default=0)
        return cmd_fit(ap.parse_args(argv[1:]))
    return V1.main(argv)


if __name__ == "__main__":
    sys.exit(main())
