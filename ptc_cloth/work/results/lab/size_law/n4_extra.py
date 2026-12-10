"""n4_extra.py: the values that design 20261124_size_law_next 7 and 9.2 ("판정과 함께 적는 값") list and that the first version of analyze_n3.py did not write (Engineer's V check, 2026-11-25 08:40Z; Coder 2026-11-25). They are NEW keys under
the top-level key `extra` of the values json; no existing value is touched. The definitions are the first round's (ANALYSIS_SPEC.md 3.2-3.4, 4, 6, 8, 11), written on the measure kernel n3_stats.py.
extra.A.<arm>.<cond>.<size>   (arm all9lr and all9; cond ln1 ln3 ln1s4 lg1 lg1s4 bn1 bn1s4 bn3; the sizes of the parts)
    sgn, d (point), start_step
    P_k              per label, seed and arm: the band of P_k = (W @ roll[:, k]) / (W @ real[:, k]) for the steps k (1..12; start 4: 5..12); seed value = the draw mean over the epochs, arm = the mean over the seeds
    drift_slope      the least-squares slope over k of g_k = sgn ln(P_k / PE_k) (per draw), per label, seed and arm
    PE_k, PE_1, PE_roll   Enc->Dec of the arm's first part of that condition: P of the encoder -> decoder frames (PE_1 over the steps 2..12, start 0 only)
    real, enc_dec, copy   the rows of ANALYSIS_SPEC 3.4: real (P_roll 1, P_1 1, E1 0, g 0, u 0; start 4: P_roll, g, u), enc_dec (P_roll = PE_roll, P_1 = PE_1, P_k = PE_k), copy (start 0: P_k = (W @ real[:, 0]) / (W @ real[:, k]), E1 1;
                     start 4: copy.P_k = (W @ real[:, 4]) / (W @ real[:, k]), copy_from0.P_k = (W @ real[:, 0]) / (W @ real[:, k]))
    class_one        (ln1, ln3, small and large rungs) the class of u_one = g_one / d of the ten run-checkpoints and the two seed bands (the rule of the rollout class), and the u_one bands (label, seed, arm)
    spec31           (baseline rows bn1, bn3, bn1s4 only) side, edge, sgn, d (d4 with R4 for bn1s4), R_s, R_edge, R_edge_kind, u_roll, u_one (not bn1s4) of ANALYSIS_SPEC 3.1: the nearer end of the range, d 0 for a026 and a248 -> null bands
extra.conditions.<arm>   n3_minus_n1 (sizes of ln3 and the baseline), start4_minus_start0 (first8, same_steps, full), delta0 (ANALYSIS_SPEC 8): per seed and arm bands, the flags of delta0 (10 % of the n3 - n1 difference)
extra.C.<arm>.<size>   the nine-size sets: real (P_roll 1, P_1 1, g 0, e 0, E1 0), enc_dec (P_roll, P_1, P_k), copy (E1 1, P_k = R(0) / R(k)), per arm (the first part of the arm)
extra.D.<variant>.<cond>.<size>   the PC g_roll per label (run-checkpoint), per seed (the mean of the two renderer steps) and arm
extra.training_place   per run: the GPU, torch, precision and the source file and its sha256 (the place json of the chain, longer.json for the Colab runs); extra.eval_place: the GPU and torch of every part
"""
import glob
import hashlib
import json
import os
import re

import numpy as np

import n3_stats as S
import n4_core as C

ROOT = os.environ.get("DINO_WORK", "<ROOT>")
fl, bnd = S.fl, S.band


def div(a, b):
    return S.div(a, b)


def side_sgn(P, size):
    """+1 below 0.26, -1 above 2.48; an in-range size takes the sign of its nearer end (ANALYSIS_SPEC 3.1, the Real pixel sums of kind n1, a tie goes to the small end)"""
    a = S.area(size)
    if a < 0.26:
        return 1.0
    if a > 2.48:
        return -1.0
    dl, dh = P.dist(size, "a026", "n1", 0), P.dist(size, "a248", "n1", 0)
    return 1.0 if (np.isfinite(dl) and (not np.isfinite(dh) or dl <= dh)) else -1.0


def steps_of(start):
    return list(S.ROLL) if start == 0 else list(S.S4)


def g_over(z, size, label, sgn, ks):
    """g = sgn ln(P / PE) over the steps ks (draws)"""
    W = S.weights(z["%s/px/real" % size].shape[0], size)
    roll, real, recon = z["%s/px/%s" % (size, label)], z["%s/px/real" % size], z["%s/px/recon" % size]
    P, PE = div(S.sw(W, roll, ks), S.sw(W, real, ks)), div(S.sw(W, recon, ks), S.sw(W, real, ks))
    return sgn * S.ln(div(P, PE))


def per_step(z, size, label, sgn, ks):
    """the draws of P_k and g_k for every step and the slope of g_k over the steps"""
    W = S.weights(z["%s/px/real" % size].shape[0], size)
    roll, real, recon = z["%s/px/%s" % (size, label)], z["%s/px/real" % size], z["%s/px/recon" % size]
    Pk, gk = {}, {}
    for k in ks:
        r = W @ real[:, k]
        Pk[k] = div(W @ roll[:, k], r)
        gk[k] = sgn * S.ln(div(Pk[k], div(W @ recon[:, k], r)))
    kb = float(np.mean(ks))
    g = np.stack([gk[k] for k in ks])                                    # (steps, draws)
    gbar = g.mean(0)
    slope = sum((k - kb) * (gk[k] - gbar) for k in ks) / sum((k - kb) ** 2 for k in ks)
    return Pk, slope


def enc_dec_real_copy(z, size, ks, start):
    W = S.weights(z["%s/px/real" % size].shape[0], size)
    real, recon = z["%s/px/real" % size], z["%s/px/recon" % size]
    PEk = {k: div(W @ recon[:, k], W @ real[:, k]) for k in ks}
    out = {"PE_k": {str(k): bnd(PEk[k]) for k in ks}, "PE_roll": bnd(div(S.sw(W, recon, ks), S.sw(W, real, ks)))}
    if start == 0:
        out["PE_1"] = bnd(div(S.sw(W, recon, S.ONE), S.sw(W, real, S.ONE)))
        out["real"] = {"P_roll": S.const_band(1.0), "P_1": S.const_band(1.0), "E1": S.const_band(0.0), "g": S.const_band(0.0), "u": S.const_band(0.0)}
        out["enc_dec"] = {"P_roll": out["PE_roll"], "P_1": out["PE_1"], "P_k": out["PE_k"]}
        out["copy"] = {"P_k": {str(k): bnd(div(W @ real[:, 0], W @ real[:, k])) for k in ks}, "E1": S.const_band(1.0)}
    else:
        out["real"] = {"P_roll": S.const_band(1.0), "g": S.const_band(0.0), "u": S.const_band(0.0)}
        out["enc_dec"] = {"P_roll": out["PE_roll"], "P_k": out["PE_k"]}
        out["copy"] = {"P_k": {str(k): bnd(div(W @ real[:, 4], W @ real[:, k])) for k in ks}}
        out["copy_from0"] = {"P_k": {str(k): bnd(div(W @ real[:, 0], W @ real[:, k])) for k in ks}}
    return out


def mean_of(draws):
    return S.mean_draws(list(draws))


def row_extra(P, arm, cond, size, sgn, start, d):
    """label, seed and arm bands of P_k and the drift slope, the Enc->Dec, Real and copy rows, and for start 0 the u_one class"""
    ks = steps_of(start)
    labels, seed_P, seed_slope = {}, {}, {}
    first = None
    for sd in P.seeds(arm, cond):
        got = P.get(arm, sd, cond)
        if got is None or ("%s/px/real" % size) not in got[0]:
            continue
        z, meta = got
        first = first or (z, meta)
        Pks, sls = {k: [] for k in ks}, []
        for label in sorted(meta["models"], key=lambda x: int(x.rsplit("_e", 1)[1])):
            if ("%s/px/%s" % (size, label)) not in z:
                continue
            Pk, slope = per_step(z, size, label, sgn, ks)
            labels["s%d_e%s" % (sd, label.rsplit("_e", 1)[1])] = {"P_k": {str(k): bnd(Pk[k]) for k in ks}, "drift_slope": bnd(slope)}
            for k in ks:
                Pks[k].append(Pk[k])
            sls.append(slope)
        if sls:
            seed_P[sd] = {k: mean_of(Pks[k]) for k in ks}
            seed_slope[sd] = mean_of(sls)
    if first is None:
        return None
    out = {"sgn": sgn, "d": fl(d), "start_step": start, "labels": labels, "seeds": {str(sd): {"P_k": {str(k): bnd(seed_P[sd][k]) for k in ks}, "drift_slope": bnd(seed_slope[sd])} for sd in seed_P},
           "arm": {"P_k": {str(k): bnd(mean_of(seed_P[sd][k] for sd in seed_P)) for k in ks}, "drift_slope": bnd(mean_of(seed_slope[sd] for sd in seed_slope))}}
    out.update(enc_dec_real_copy(first[0], size, ks, start))
    return out


def class_one(P, A, arm, cond, size, sgn, edge):
    """the one-step class: u_one = g_one / d of the ten run-checkpoints and the two seed bands, and the u_one bands"""
    m = A.measure_block(P, arm, cond, size, sgn, edge)
    d, blk = m["d"], m["blk"]
    u = {sd: {ep: div(v["g_one"], d) for ep, v in e.items()} for sd, e in blk.items()}
    seed_u = {sd: mean_of(list(e.values())) for sd, e in u.items() if e}
    vals = [float(x[0]) for sd in sorted(u) for _, x in sorted(u[sd].items())]
    bands = [A.pair(bnd(seed_u[sd])) for sd in sorted(seed_u)]
    return {"class": C.classify_u([fl(v) for v in vals], bands), "u_one": {"labels": {"s%d_e%d" % (sd, ep): bnd(x) for sd in sorted(u) for ep, x in sorted(u[sd].items())},
                                                                           "seeds": {str(sd): bnd(seed_u[sd]) for sd in sorted(seed_u)}, "arm": bnd(mean_of(list(seed_u.values())))}}


# ------------------------------------------------------------------------------------------------------------------------------ the sizes of the range: d and u of ANALYSIS_SPEC 3.1 (key `spec31`)
def nearest_end(P, size, kind):
    """ANALYSIS_SPEC 3.1 (choice C4) for a size of the range: the nearer end by |ln(R(size) / R(end))| of the Real pixel sums of the kind (steps 1-12, start 0), a tie goes to the small end -> (side, edge, sgn)"""
    dl, dh = P.dist(size, "a026", kind, 0), P.dist(size, "a248", kind, 0)
    if np.isfinite(dl) and (not np.isfinite(dh) or dl <= dh):
        return "small", "a026", 1.0
    return "large", "a248", -1.0


def u_bands(blk, d, key):
    """label, seed and arm bands of u = g / d (g = the draws of `key`, g_roll or g_one); the null band when d is 0 or not a number (S.div gives NaN draws)"""
    u = {sd: {ep: div(v[key], d) for ep, v in e.items()} for sd, e in blk.items() if e}
    seed_u = {sd: mean_of(list(e.values())) for sd, e in u.items() if e}
    return {"labels": {"s%d_e%d" % (sd, ep): bnd(x) for sd in sorted(u) for ep, x in sorted(u[sd].items())}, "seeds": {str(sd): bnd(x) for sd, x in sorted(seed_u.items())},
            "arm": bnd(mean_of(list(seed_u.values()))) if seed_u else bnd(S.nan_draws())}


def spec31_block(P, A, arm, cond, size):
    """the key `spec31` of a row of a size of the range (a026, ind, a248; cond bn1, bn3, bn1s4): side, edge and sign of the nearer end (3.1: the kind of the row's own start-0 condition; a start-4 row has those of the same arm's and size's
    n1 row, choice C2b), d = |ln(R_kind(s) / R_kind(edge))| (a start-4 row d4 with R4: the Real sums of the steps 5-12), and u_roll = g_roll / d (bn1s4: d4), u_one = g_one / d (bn1 and bn3) with the sign of the nearer end.
    d is 0 for a026 and a248 (they are their own end): u is the null band (3.1)."""
    start = 4 if cond.endswith("s4") else 0
    kind = A.KIND[cond]
    side, edge, sgn = nearest_end(P, size, "n1" if start == 4 else kind)
    pre = "R4" if start == 4 else "R"
    d = P.dist(size, edge, kind, start)
    out = {"inside": True, "side": side, "edge": edge, "sgn": sgn, "kind": kind, ("d4" if start == 4 else "d"): fl(d), pre + "_s": fl(P.R(size, kind, start)), pre + "_edge": fl(P.R(edge, kind, start)), pre + "_edge_kind": kind}
    blk = A.block(P, arm, cond, size, sgn, start)
    out["u_roll"] = u_bands(blk, d, "g_roll")
    if start == 0:
        out["u_one"] = u_bands(blk, d, "g_one")
    return out


# ------------------------------------------------------------------------------------------------------------------------------ the condition differences (ANALYSIS_SPEC 8)
def seed_g(P, arm, cond, size, sgn, ks):
    """{seed: the draw mean over the epochs of g over the steps ks}"""
    out = {}
    for sd in P.seeds(arm, cond):
        got = P.get(arm, sd, cond)
        if got is None or ("%s/px/real" % size) not in got[0]:
            continue
        z, meta = got
        gs = [g_over(z, size, label, sgn, ks) for label in sorted(meta["models"]) if ("%s/px/%s" % (size, label)) in z]
        if gs:
            out[sd] = mean_of(gs)
    return out


def diff_block(a, b):
    """per seed band of a[sd] - b[sd] and the arm band (the mean of the seed differences, draw by draw)"""
    sds = sorted(set(a) & set(b))
    if not sds:
        return None
    dd = {sd: a[sd] - b[sd] for sd in sds}
    return {"seeds": {str(sd): bnd(dd[sd]) for sd in sds}, "arm": bnd(mean_of(dd.values()))}


def delta0_block(P, arm, c1, c3, size, n3_arm_value):
    p1, p3 = P.get(arm, (P.seeds(arm, c1) or [None])[0], c1), P.get(arm, (P.seeds(arm, c3) or [None])[0], c3)
    if p1 is None or p3 is None:
        return None
    r1, r3 = p1[0].get("%s/px/recon" % size), p3[0].get("%s/px/recon" % size)
    if r1 is None or r3 is None or r1.shape[0] != r3.shape[0]:
        return {"delta0": bnd(S.nan_draws()), "mean_abs_delta0": bnd(S.nan_draws()), "abs_mean_delta0": None, "n_valid_pairs": 0, "flag_mean_abs": None, "flag_abs_mean": None, "note": "no pairs: the n1 and n3 sets differ in length"}
    a, b = r1[:, 0], r3[:, 0]
    valid = ((a > 0) & (b > 0)).astype(np.float64)
    d0 = np.where(valid > 0, np.log(np.where(valid > 0, b, 1.0) / np.where(valid > 0, a, 1.0)), 0.0)
    W = S.weights(len(a), size)
    den = W @ valid
    dm = div(W @ (valid * d0), den)
    ma = div(W @ (valid * np.abs(d0)), den)
    out = {"delta0": bnd(dm), "mean_abs_delta0": bnd(ma), "abs_mean_delta0": fl(abs(float(dm[0]))), "n_valid_pairs": int(valid.sum())}
    if n3_arm_value is not None and np.isfinite(n3_arm_value):
        out["flag_mean_abs"] = bool(ma[0] > 0.10 * abs(n3_arm_value))
        out["flag_abs_mean"] = bool(abs(float(dm[0])) > 0.10 * abs(n3_arm_value))
    else:
        out["flag_mean_abs"] = out["flag_abs_mean"] = None
    return out


def conditions(P, arm, small, n3_sizes):
    base = ("a026", "ind", "a248")
    res = {"n3_minus_n1": {}, "start4_minus_start0": {}, "delta0": {}}
    for size in list(n3_sizes) + list(base):
        small_side = size in n3_sizes
        c1, c3 = ("ln1", "ln3") if small_side else ("bn1", "bn3")
        if not (P.has(arm, c1) and P.has(arm, c3) and size in P.sizes_of(arm, c3) and size in P.sizes_of(arm, c1)):
            continue
        sgn = side_sgn(P, size)
        df = diff_block(seed_g(P, arm, c3, size, sgn, S.ROLL), seed_g(P, arm, c1, size, sgn, S.ROLL))
        res["n3_minus_n1"][size] = df
        res["delta0"][size] = delta0_block(P, arm, c1, c3, size, None if df is None else df["arm"]["value"])
    for size in list(small) + list(base):
        small_side = size in small
        c1, c4 = ("ln1", "ln1s4") if small_side else ("bn1", "bn1s4")
        if not (P.has(arm, c1) and P.has(arm, c4) and size in P.sizes_of(arm, c4) and size in P.sizes_of(arm, c1)):
            continue
        sgn = side_sgn(P, size)
        g4 = seed_g(P, arm, c4, size, sgn, S.S4)
        res["start4_minus_start0"][size] = {"first8": diff_block(g4, seed_g(P, arm, c1, size, sgn, list(range(1, 9)))), "same_steps": diff_block(g4, seed_g(P, arm, c1, size, sgn, S.S4)),
                                            "full": diff_block(g4, seed_g(P, arm, c1, size, sgn, S.ROLL))}
    return res


# ------------------------------------------------------------------------------------------------------------------------------ C, D, places
def nine_rows(P, arm):
    """the Real, Enc->Dec and copy rows of the nine-size sets of an arm (the first part by file order, ANALYSIS_SPEC 3.4)"""
    seeds = P.seeds(arm, "nine")
    got = P.get(arm, seeds[0], "nine") if seeds else None
    if got is None:
        return None
    z, meta = got
    out = {}
    for size in meta.get("sizes", []):
        if ("%s/px/real" % size) in z:
            r = enc_dec_real_copy(z, size, list(S.ROLL), 0)
            r["real"]["e"] = S.const_band(0.0)
            r["enc_dec"]["e"] = S.const_band(0.0)
            out[size] = {k: r[k] for k in ("real", "enc_dec", "copy", "PE_roll", "PE_1")}
    return out


def pc_g(P, A):
    out = {}
    for variant in ("pctrue", "pcread"):
        for cond in ("ln1", "bn1", "lg1"):
            if not P.has(variant, cond):
                continue
            for size in P.sizes_of(variant, cond):
                sgn = side_sgn(P, size)
                blk = A.block(P, variant, cond, size, sgn, 0)
                if not blk:
                    continue
                seed_g_ = {sd: mean_of([v["g_roll"] for v in e.values()]) for sd, e in blk.items() if e}
                out.setdefault(variant, {}).setdefault(cond, {})[size] = {"labels": {"s%d_e%d" % (sd, ep): bnd(v["g_roll"]) for sd in sorted(blk) for ep, v in sorted(blk[sd].items())},
                                                                              "seeds": {str(sd): bnd(x) for sd, x in sorted(seed_g_.items())}, "arm": bnd(mean_of(seed_g_.values()))}
    return out


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()


def gpu_of_index(tdir, idx):
    """the name of the GPU with this index (CUDA_DEVICE_ORDER=PCI_BUS_ID on this machine) as a place json of the chain recorded it: (name, pci bus id, the json's name) or None"""
    for f in sorted(glob.glob(os.path.join(tdir, "place_*.json"))):
        tg = json.load(open(f)).get("training_gpu", {})
        if tg.get("gpu_index") == idx and tg.get("name"):
            return tg["name"], tg.get("pci_bus_id"), os.path.basename(f)
    return None


def pc_train_lines(root):
    """the last start of the stage train in Hardware's runner log of D1 that ended with rc 0: (start line, end line, the log path); the earlier failed start is not used"""
    f = os.path.join(root, "runs/lab/hardware/size_law/d1_runner.log")
    if not os.path.exists(f):
        return None
    start = done = None
    for line in open(f, encoding="utf-8", errors="replace"):
        line = line.rstrip("\n")
        if re.search(r"stage train: start, GPU \d+", line):
            start, done = line, None
        elif start is not None and done is None and re.search(r"stage train: rc 0 after", line):
            done = line
    return (start, done, f) if start and done else None


def pc_place(root, tdir, ep):
    """the two PC runs (the renderer seeds 0 and 1 are trained one after the other in the one stage `train` of run_pc.sh): the GPU index is the runner log's, its name the place json's of the same index, torch the one of the PC eval parts (same run_pc.sh and
    repro/env.sh; the train stage wrote no software record), the precision the code's (pc_*.py set neither tf32 nor autocast, so the PyTorch defaults apply)"""
    got = pc_train_lines(root)
    if got is None:
        return {}
    start, done, logf = got
    idx = int(re.search(r"GPU (\d+)", start).group(1))
    gname = gpu_of_index(tdir, idx)
    torches = sorted({v.get("torch") for k, v in ep.items() if k.startswith(("pctrue_", "pcread_")) and v.get("torch")})
    out = {}
    for sd in (0, 1):
        f = os.path.join(root, "runs/lab/size_law/pc/parts/render_s%d.json" % sd)
        if not os.path.exists(f):
            continue
        j = json.load(open(f))
        out["pc_s%d" % sd] = {"where": "local, run_pc.sh stage train (Hardware's runner; seeds 0 and 1 one after the other in the one stage)", "gpu_index": idx, "gpu_name": gname[0] if gname else None,
                              "gpu_name_source": ("%s: training_gpu with gpu_index %d (pci %s)" % (gname[2], idx, gname[1])) if gname else None, "torch": torches[0] if len(torches) == 1 else None,
                              "torch_source": "the torch of the PC eval parts (eval_place), the same run_pc.sh and repro/env.sh" if len(torches) == 1 else None,
                              "precision": {"tf32": None, "tf32_matmul": False, "tf32_cudnn": True, "bf16_autocast": False}, "precision_source": "pc_train.py, pc_model.py, pc_eval.py, pc_cache.py set no tf32, no autocast and no float32_matmul_precision (grep); the defaults of torch 2.3.0+cu121 "
                              "(read 2026-11-25 in the repro/env.sh environment): torch.backends.cuda.matmul.allow_tf32 False, torch.backends.cudnn.allow_tf32 True, float32_matmul_precision highest",
                              "stage_start_line": start, "stage_end_line": done, "source": os.path.relpath(logf, root), "steps": j.get("steps"),
                              "render_json": os.path.relpath(f, root), "render_json_sha256": sha(f)}
    return out


def training_place(root=ROOT, ep=None):
    """per run: the GPU, torch and precision with their source (the place json of the chain; longer.json for the Colab runs; the runner log for the PC runs)"""
    ep = ep or {}
    out = {}
    tdir = os.path.join(root, "runs/lab/size_law/train")
    for arm in ("all9lr", "ends2k400", "ends2lr", "ends2k100", "ends2"):
        for sd in (1, 2):
            f = os.path.join(tdir, "place_%s_s%d.json" % (arm, sd))
            if os.path.exists(f):
                j = json.load(open(f))
                tg, kg, sw, pr = j.get("training_gpu", {}), j.get("token_gpu", {}), j.get("software", {}), j.get("precision", {})
                out["%s_s%d" % (arm, sd)] = {"where": "local (%s), chain %s" % (j.get("host"), os.path.basename(j.get("chain", {}).get("path", "?"))), "gpu_name": tg.get("name"), "gpu_index": tg.get("gpu_index"), "pci_bus_id": tg.get("pci_bus_id"),
                                             "driver_version": tg.get("driver_version"), "token_gpu_name": kg.get("name"), "token_gpu_index": kg.get("gpu_index"), "torch": sw.get("torch"), "torchvision": sw.get("torchvision"),
                                             "cuda": sw.get("cuda"), "cudnn": sw.get("cudnn"), "python": sw.get("python"), "tf32": pr.get("tf32"), "bf16_autocast": pr.get("bf16_autocast"), "precision_source": pr.get("source"),
                                             "made_utc": j.get("made_utc"), "chain_sha256": j.get("chain", {}).get("sha256"), "trainer_sha256": j.get("trainer", {}).get("sha256"), "source": os.path.relpath(f, root), "source_sha256": sha(f)}
    lf = os.path.join(root, "results/lab/cloth_mid4_longer/values/longer.json")
    if os.path.exists(lf):
        tp = json.load(open(lf)).get("training_place", {})
        for key in ("all9_s1", "all9_s2"):
            if key in tp.get("runs", {}):
                out[key] = dict(tp["runs"][key], source=os.path.relpath(lf, root) + ":training_place.runs." + key, source_sha256=sha(lf))
        for sd, v in tp.get("first_version_arms", {}).get("ind_only", {}).items():
            out["ind_s%s" % sd] = dict(v, source=os.path.relpath(lf, root) + ":training_place.first_version_arms.ind_only." + str(sd), source_sha256=sha(lf))
    out.update(pc_place(root, tdir, ep))
    return out


def eval_place(P):
    out = {}
    for (arm, sd, cond), _ in sorted(P.index.items()):
        got = P.get(arm, sd, cond)
        if got:
            m = got[1]
            out["%s_s%d_%s" % (arm, sd, cond)] = {"gpu_name": m.get("gpu_name"), "torch": m.get("torch"), "script_sha256": (m.get("script_sha256") or "")[:12]}
    return out


def compute_extra(P, A, large_sizes):
    small = list(A.SMALL)
    ep = eval_place(P)
    res = {"A": {}, "conditions": {}, "C": {}, "D": pc_g(P, A), "training_place": training_place(ep=ep), "eval_place": ep}
    for arm in ("all9lr", "all9"):
        arm_rows = {}
        for cond in ("ln1", "ln3", "ln1s4", "lg1", "lg1s4", "bn1", "bn1s4", "bn3"):
            if not P.has(arm, cond):
                continue
            start = 4 if cond.endswith("s4") else 0
            for size in P.sizes_of(arm, cond):
                if cond in ("ln1", "ln3", "ln1s4") and size not in small:
                    continue
                sgn = side_sgn(P, size)
                side, _, edge = A.side_of(size)
                d = P.dist(size, edge, A.KIND[cond], start) if edge else float("nan")
                r = row_extra(P, arm, cond, size, sgn, start, d)
                if r is None:
                    continue
                if side == "inside" and cond in ("bn1", "bn3", "bn1s4"):
                    r["spec31"] = spec31_block(P, A, arm, cond, size)          # new key: d and u of ANALYSIS_SPEC 3.1 for the sizes of the range (Lab's decision 2026-11-25 08:54Z); `d` above stays null
                if start == 0 and cond in ("ln1", "ln3", "lg1") and side != "inside":
                    r["class_one"] = class_one(P, A, arm, cond, size, sgn, edge)
                arm_rows.setdefault(cond, {})[size] = r
        res["A"][arm] = arm_rows
        res["conditions"][arm] = conditions(P, arm, small, P.sizes_of(arm, "ln3"))
    for arm in ("all9lr", "ends2k400", "ends2lr", "ends2k100", "ends2"):
        r = nine_rows(P, arm)
        if r:
            res["C"][arm] = r
    return res
