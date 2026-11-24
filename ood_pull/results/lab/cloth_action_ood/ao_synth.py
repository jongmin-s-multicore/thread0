"""Synthetic inputs with known answers for analyze_a.py (CA4) and its self test (python analyze_a.py --selftest). CPU only. Nothing here is a result.

The fake data: four splits <size>_n<k>_test (sizes ind and a125, k = 1 and 3; ind_n1 100, ind_n3 200, a125_n1 100, a125_n3 300 episodes as in the design of 2026-11-12 18:03:22 UTC; the episodes 0-99 of
n1 and n3 have the same seeds) made with the real sampler (actions_ood.py, the commanded steps are stored too), a fake a0.json (the ranges are the 99th percentile of the window displacements of 400 k = 1
episodes, so that the n3 splits have plenty of M-out pairs) and evaluation parts with the keys analyze_a.py reads. The real
displacement of the blue centre in a pair is X = PX * |d_b| * u (u a fixed random unit vector, so |X| is exactly proportional to the world displacement of the ball); the prediction of a label
answers with Y = h(X) u, h following the label's behaviour:
  follow     h(x) = x                      saturate   h(x) = min(x, cap)                partial   h(x) = x up to cap, then cap + 0.5 (x - cap)            cap = PX * A_b of the arm's range
  by_clip    saturate in the pairs in which a blue step was clipped, follow in the others (to see the clipped split of the M-out pairs: rho_b 0 and 1)
so that rho_b is 1, 0 and 0.5 exactly (M-in and M-hi pairs have |X| <= cap, M-out pairs |X| > cap). Behaviour "slope65 + noise" (slope 0.65 beyond the cap, Gaussian noise of 1 px on Y_par; the cap is only about 8-12 px) gives an interval that
straddles 2/3. The Enc->Dec frames equal the real frames; z1 depends on the pair (0.3 + 0.1 * min(r_b of the existing range, 3)), z1/copy is 1, ahead1 900 and the real cloth pixels 1000.
"""
import json
import os
import shutil
import sys
import tempfile
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ao_lib as L  # noqa: E402

PX = 40.0
KS = (1.0, 3.0)
COUNTS = {("ind", 1.0): 100, ("ind", 3.0): 200, ("a125", 1.0): 100, ("a125", 3.0): 300}
SEED_DATA, SEED_TRAIN = 60_000_000, 61_000_000


def parts_def():
    """part name -> run names and epochs"""
    ep = (10, 15)
    return {"part_ind_only": ([("s0", ep), ("s1", ep), ("s2", ep)], ("ind",)), "part_ind_a026": ([("a026", ep), ("a026_s1", ep), ("a026_s2", ep)], ("ind",)),
            "part_ind_a248": ([("a248", ep), ("a248_s1", ep), ("a248_s2", ep)], ("ind",)), "part_ref": ([("a026a248", ep), ("a026a248_s1", ep), ("a026a248_s2", ep)], ("ind",)),
            "part_mid4": ([("mid4_s1", ep), ("mid4_s2", ep)], ("ind", "a125")), "part_mid4_b03": ([("mid4_s0", (14, 15)), ("mid4_s3", (14, 15))], ("ind", "a125"))}


def default_behaviour(label, run, arm, epoch):
    """label -> (kind, slope, noise sd in px)"""
    if arm == "ind_only" or arm == "ref":
        return ("saturate", 0.0, 0.0)
    if arm == "ind_a026":
        return ("follow", 1.0, 0.0)
    if arm == "ind_a248":
        return ("slope", 0.5, 0.0)
    if label == "mid4_s3_e14":
        return ("by_clip", 0.0, 0.0)
    if arm == "mid4" and run == "mid4_s1":
        return ("slope", 0.65, 1.0)
    return ("follow", 1.0, 0.0)


def make_data(root):
    """metadata.pt of the six fake splits; returns {split name (ind_n2): load_split dict}"""
    import torch
    O, cloth_env = L.cloth_modules()[1], L.cloth_modules()[2]
    out = {}
    for size in ("ind", "a125"):
        for k in KS:
            split = f"{size}_n{O.k_name(k)}_test"
            recs = []
            for i in range(COUNTS[(size, k)]):
                seed = SEED_DATA + i
                rng = np.random.default_rng(seed)
                x0 = float(rng.uniform(*cloth_env.SIZES[size]["x0"]))
                p = O.sample_parts(rng, k, *cloth_env.ball_start(size), x0=x0)
                recs.append(dict(video_path=f"episode_{i:05d}.mp4", actions=torch.tensor(p["actions"]), length=65, seed=seed, cloth_dimx=98, cloth_dimy=94, x0=round(x0, 5), n_attempts=1,
                                 commanded_actions=p["commanded"].tolist(), size=size, noise_scale=float(k), n_clipped_steps=int(O.clipped_steps(p).sum())))
            os.makedirs(os.path.join(root, split), exist_ok=True)
            torch.save(recs, os.path.join(root, split, "metadata.pt"))
            out[split[:-5]] = L.load_split(root, split)
    return out


def fake_ranges():
    """{"existing": ..., "mid4": ...}: 99th percentile of the window displacement of 400 k = 1 episodes as A, the min/max box"""
    O, cloth_env = L.cloth_modules()[1], L.cloth_modules()[2]
    ranges = {}
    for arm, size in (("existing", "ind"), ("mid4", "a125")):
        a, x0 = [], []
        for i in range(400):
            rng = np.random.default_rng(SEED_TRAIN + i)
            x = float(rng.uniform(*cloth_env.SIZES[size]["x0"]))
            a.append(O.sample_actions_ood(rng, 1.0, *cloth_env.ball_start(size), x0=x))
            x0.append(round(x, 5))
        train = [{"size": size, "actions": np.stack(a), "x0": np.array(x0)}]
        r = L.arm_range(train)
        nrm = np.linalg.norm(L.window_disp(train[0]["actions"]), axis=-1).reshape(-1, 2)
        r["A"] = np.quantile(nrm, 0.99, axis=0)
        r["A_aligned"] = np.quantile(np.linalg.norm(L.aligned_disp(train[0]["actions"]), axis=-1).reshape(-1, 2), 0.99, axis=0)
        ranges[arm] = r
    return ranges


def write_a0(path, ranges, labels_by_part, va2_overrides=None):
    arms = {}
    for arm, r in ranges.items():
        arms[arm] = {"A_b": float(r["A"][L.BLUE]), "A_r": float(r["A"][L.RED]), "A_b_aligned": float(r["A_aligned"][L.BLUE]), "A_r_aligned": float(r["A_aligned"][L.RED]),
                     "position_box": {"red": dict(zip("xyz", r["box"][L.RED].tolist())), "blue": dict(zip("xyz", r["box"][L.BLUE].tolist()))}}
    rows, extra = [], []
    for part, labs in labels_by_part.items():
        for lab, run, arm, epoch in labs:
            if arm in ("mid4",):
                extra += [{"label": lab, "size": s, "s_b_m_in": 1.0} for s in ("ind", "a125")]
            elif arm != "mid4_b":
                rows.append({"label": lab, "size": "ind", "s_b_m_in": 1.0})
    for (lab, size), v in (va2_overrides or {}).items():
        for r in rows + extra:
            if r["label"] == lab and r["size"] == size:
                r["s_b_m_in"] = v
    L.jdump({"arms": arms, "a0b": {"rows": rows, "extra_rows_mid4_stage2": extra}, "primary_range": "synthetic"}, path)


def make_parts(out_dir, data, ranges, behaviour=default_behaviour, recon_scale=None, seed=7, hide=None):
    """the six fake parts; returns {part: [(label, run, arm, epoch)]} and writes the npz files. recon_scale: {part name: factor} makes the Enc->Dec blue displacement that fraction of the real one;
    hide: {(label, split): n} sets the one-step blue centres of the episodes from n on to NaN (the pairs of those episodes do not enter the slope of that label)"""
    import analyze_a as A
    os.makedirs(out_dir, exist_ok=True)
    res = {}
    for pname, (runs, sizes) in parts_def().items():
        labels = [(f"{run}_e{e}", run, A.RUNS_A[run][0], e) for run, eps in runs for e in eps]
        res[pname] = labels
        z, models = {}, {lab: [f"fake_{lab}", ep] for lab, _, _, ep in labels}
        rng = np.random.default_rng(seed)
        for size in sizes:
            for k in KS:
                sp = f"{size}_n{format(k, 'g')}"
                m = data[sp]
                n = len(m["names"])
                d = L.aligned_disp(m["actions"])  # (n, 12, 2, 3)
                nb = np.linalg.norm(d[..., L.BLUE, :], axis=-1)  # (n, 12)
                theta = rng.uniform(0, 2 * np.pi, (n, 12))
                u = np.stack([np.cos(theta), np.sin(theta)], -1)
                Xb = PX * nb[..., None] * u
                st = np.stack([100.0 + np.arange(n) % 7, 100.0 + np.arange(n) % 5], -1)[:, None]
                path = lambda X: np.concatenate([st, st + np.cumsum(X, axis=1)], axis=1)  # (n, 13, 2)
                real_b, real_c = path(Xb), path(0.5 * Xb)
                z[f"{sp}/names"], z[f"{sp}/kf"] = np.array(m["names"]), np.full(n, 13)
                scale = (recon_scale or {}).get(pname, 1.0)
                recon_b = path(Xb * scale)
                for kind, arr in (("real", real_b), ("recon", recon_b)):
                    z[f"{sp}/bx/{kind}"], z[f"{sp}/by/{kind}"] = arr[..., 0], arr[..., 1]
                for kind, arr in (("real", real_c), ("recon", 0.5 * recon_b)):
                    z[f"{sp}/cx/{kind}"], z[f"{sp}/cy/{kind}"] = arr[..., 0], arr[..., 1]
                for key in ("px/real", "px/recon"):
                    z[f"{sp}/{key}"] = np.full((n, 13), 1000.0)
                z[f"{sp}/z1/copy"] = np.concatenate([np.full((n, 1), np.nan), np.ones((n, 12))], 1)
                rb_exist = nb / ranges["existing"]["A"][L.BLUE]
                for lab, run, arm, epoch in labels:
                    kind, slope, noise = behaviour(lab, run, arm, epoch)
                    cap = PX * ranges["mid4" if arm in ("mid4", "mid4_b") else "existing"]["A"][L.BLUE]
                    nx = np.linalg.norm(Xb, axis=-1)
                    h = nx if kind == "follow" else (np.minimum(nx, cap) if kind in ("saturate", "by_clip") else np.where(nx <= cap, nx, cap + slope * (nx - cap)))
                    if kind == "by_clip":  # the steps 1-12 of the model; the pairs are the steps 2-12 (index 1-11)
                        clipped_b, _ = L.clipped_pairs(m["actions"], m["commanded"])
                        h = np.concatenate([nx[:, :1], np.where(clipped_b, np.minimum(nx, cap)[:, 1:], nx[:, 1:])], axis=1)
                    if noise:
                        h = h + np.random.default_rng(zlib.crc32(f"{lab}/{sp}".encode())).normal(0, noise, h.shape)
                    Yb = h[..., None] * u
                    pred_b = np.concatenate([np.full((n, 1, 2), np.nan), real_b[:, :-1] + Yb], axis=1)
                    if (lab, sp) in (hide or {}):
                        pred_b[hide[(lab, sp)]:] = np.nan
                    pred_c = np.concatenate([np.full((n, 1, 2), np.nan), real_c[:, :-1] + 0.5 * Yb], axis=1)
                    z[f"{sp}/bx1/{lab}"], z[f"{sp}/by1/{lab}"] = pred_b[..., 0], pred_b[..., 1]
                    z[f"{sp}/cx1/{lab}"], z[f"{sp}/cy1/{lab}"] = pred_c[..., 0], pred_c[..., 1]
                    z[f"{sp}/z1/{lab}"] = np.concatenate([np.full((n, 1), np.nan), 0.3 + 0.1 * np.minimum(rb_exist, 3.0)], 1)
                    z[f"{sp}/ahead1/{lab}"] = np.concatenate([np.full((n, 1), np.nan), np.full((n, 12), 900.0)], 1)
        meta = {"models": models, "checkpoints": {lab: {"path": "synthetic", "bytes": 0, "sha256": "synthetic"} for lab in models}, "H": 1, "frameskip": 5, "hw": [224, 224], "device": "cpu",
                "gpu_name": "synthetic", "script": "cloth_size_eval2.py", "script_sha256": "synthetic", "no_ahead5": True, "sizes": [f"{s}_n{format(k, 'g')}" for s in sizes for k in KS]}
        np.savez_compressed(os.path.join(out_dir, pname + ".npz"), meta=np.array(json.dumps(meta)), **z)
    return res


def build(scratch, behaviour=default_behaviour, recon_scale=None, va2_overrides=None, hide=None):
    """everything the analysis needs in scratch/: data/, eval/, a0.json -> paths"""
    shutil.rmtree(scratch, ignore_errors=True)
    os.makedirs(scratch)
    data = make_data(os.path.join(scratch, "data"))
    ranges = fake_ranges()
    labels = make_parts(os.path.join(scratch, "eval"), data, ranges, behaviour, recon_scale, hide=hide)
    write_a0(os.path.join(scratch, "a0.json"), ranges, labels, va2_overrides)
    return {"data": os.path.join(scratch, "data"), "parts": sorted(os.path.join(scratch, "eval", p + ".npz") for p in labels), "a0": os.path.join(scratch, "a0.json"), "ranges": ranges, "labels": labels}


# ------------------------------------------------------------------ the self test -----------------------------------------------------------------
def selftest(scratch=None, keep=False):
    import analyze_a as A
    bad = []

    def chk(name, ok, detail=None):
        print(("PASS  " if ok else "FAIL  ") + name + (f"   {detail}" if detail is not None else ""), flush=True)
        if not ok:
            bad.append(name)
    scratch = scratch or tempfile.mkdtemp(prefix="ao_synth_")
    b = build(os.path.join(scratch, "mixed"))
    out = os.path.join(scratch, "mixed", "out")
    res = A.analyze(b["parts"], b["a0"], b["data"], out, None, draws=300)
    rc = {(e["label"], e["size"]): e for e in res["run_checkpoints"]}
    close = lambda v, t, tol=1e-9: v is not None and abs(v - t) <= tol
    sat = [rc[(f"{r}_e{e}", "ind")] for r in ("s0", "s1", "s2", "a026a248", "a026a248_s1", "a026a248_s2") for e in (10, 15)]
    fol = [rc[(f"{r}_e{e}", "ind")] for r in ("a026", "a026_s1", "a026_s2") for e in (10, 15)]
    par = [rc[(f"{r}_e{e}", "ind")] for r in ("a248", "a248_s1", "a248_s2") for e in (10, 15)]
    chk("saturate labels: rho_b = 0 and rho_c in [0, 1)", all(close(e["blue"]["rho"]["value"], 0.0) for e in sat), [round(e["blue"]["rho"]["value"], 12) for e in sat[:3]])
    chk("follow labels: rho_b = 1, gamma_b = 1", all(close(e["blue"]["rho"]["value"], 1.0) and close(e["blue"]["gamma"]["value"], 1.0) for e in fol))
    chk("partial labels: rho_b = 0.5", all(close(e["blue"]["rho"]["value"], 0.5) for e in par))
    chk("classes: saturates / follows / partial, also for ep15 (zero-width interval inside the class range)",
        all(e["class_blue"]["class"] == "saturates" for e in sat) and all(e["class_blue"]["class"] == "follows" for e in fol) and all(e["class_blue"]["class"] == "partial" for e in par), [e["class_blue"] for e in (sat[1], fol[1], par[1])])
    m10, m15 = rc[("mid4_s1_e10", "a125")], rc[("mid4_s1_e15", "a125")]
    chk("noisy slope 0.65: ep10 is partial at the point value, ep15 is indeterminate because its interval straddles 2/3", m10["class_blue"]["class"] == "partial" and m15["class_blue"]["class"] == "indeterminate"
        and "interval" in m15["class_blue"]["reason"] and m15["blue"]["rho"]["lo"] < 2 / 3 < m15["blue"]["rho"]["hi"], (m10["class_blue"], m15["class_blue"], round(m15["blue"]["rho"]["lo"], 3), round(m15["blue"]["rho"]["hi"], 3)))
    chk("VA1 passes (Enc->Dec = real: s_b(M-out) = 1, all visible) for existing/ind, mid4/a125, mid4/ind", all(res["checks"]["VA1"][k]["pass"] and close(res["checks"]["VA1"][k]["s_b_M_out_enc_dec"], 1.0) for k in ("existing/ind", "mid4/a125", "mid4/ind")))
    chk("VA2 passes where A0b has a value (slope of M-in of the n1 split = 1); not applicable for the test B labels", all(v["pass"] for k, v in res["checks"]["VA2"].items() if "mid4_s0" not in k and "mid4_s3" not in k)
        and all(v["pass"] is None for k, v in res["checks"]["VA2"].items() if "mid4_s0" in k or "mid4_s3" in k))
    chk("VA3 counts the M-out pairs that enter the slope (used, clipped pairs included; at most the pairs in the box, both in the json) and passes with >= 300; VA4 passes (episodes 0-99 of n1 and n3, no seed overlap with cloth_sim)",
        all(v["pass"] and v["used_M_out_pairs_blue"] <= v["m_out_pairs_in_box_clipped_included"] and v["used_M_out_pairs_blue"] == rc[tuple(k.split("/"))]["blue"]["used_pairs"]["out"] for k, v in res["checks"]["VA3"].items())
        and all(v["pass"] for v in res["checks"]["VA4"].values()) and all(v["seeds_overlapping_cloth_sim"] == 0 for v in res["checks"]["VA4"].values()),
        {"VA3 used / in the box": {k: (v["used_M_out_pairs_blue"], v["m_out_pairs_in_box_clipped_included"]) for k, v in list(res["checks"]["VA3"].items())[:3]}, "VA4": {k: (v["n_episodes"], v["shared_episodes"]) for k, v in res["checks"]["VA4"].items()}})
    nb = {sp: n for sp, n in res["bootstrap"]["episodes_resampled"]["ind"].items()}
    chk("a.json records the bootstrap: draws, seed, and the episodes resampled per split (ind_n3 200, a125_n3 300, n1 100) at the top and in every run-checkpoint", res["bootstrap"]["draws"] == 300 and res["bootstrap"]["boot_seed"] == 0
        and nb == {"ind_n1": 100, "ind_n3": 200} and res["bootstrap"]["episodes_resampled"]["a125"] == {"a125_n1": 100, "a125_n3": 300}
        and all(e["bootstrap"]["draws"] == 300 and e["bootstrap"]["episodes_resampled_high"] == (300 if e["size"] == "a125" else 200) and e["bootstrap"]["episodes_resampled_n1"] == 100 for e in res["run_checkpoints"]), res["bootstrap"])
    cs = [rc[(f"{r}_e{e}", "ind")] for r in ("s0", "a026", "a248") for e in (10, 15)]
    chk("the clipped split of the M-out pairs: for labels whose answer does not depend on clipping rho_b of both subsets is the rho_b of the label, and the pairs of the two subsets add up to the used M-out pairs",
        all(all(close(x["blue"]["clipped_split"][n]["rho"]["value"], x["blue"]["rho"]["value"]) for n in ("clipped", "unclipped")) and x["blue"]["clipped_split"]["clipped"]["used_pairs"] + x["blue"]["clipped_split"]["unclipped"]["used_pairs"] == x["blue"]["used_pairs"]["out"] for x in cs),
        {x["label"]: (x["blue"]["clipped_split"]["clipped"]["used_pairs"], x["blue"]["clipped_split"]["unclipped"]["used_pairs"]) for x in cs[:2]})
    bc = rc[("mid4_s3_e14", "a125")]["blue"]["clipped_split"]
    chk("a label that saturates only in the clipped pairs: rho_b 0 for the clipped pairs, 1 for the unclipped pairs (and a value in between for all M-out pairs)", close(bc["clipped"]["rho"]["value"], 0.0) and close(bc["unclipped"]["rho"]["value"], 1.0)
        and 0 < rc[("mid4_s3_e14", "a125")]["blue"]["rho"]["value"] < 1, (bc["clipped"]["rho"]["value"], bc["unclipped"]["rho"]["value"], rc[("mid4_s3_e14", "a125")]["blue"]["rho"]["value"]))
    rows = res["rows"]["existing/ind"]["rows"]
    chk("Real row: s = gain = rho = gamma = 1, E1 0, P_1 1", all(close(rows["real"]["blue"][k]["value"], 1.0) for k in ("s_in", "s_out", "rho", "gain_hi", "gain_out", "gamma")) and close(rows["real"]["E1"]["r"]["out"]["value"], 0.0)
        and close(rows["real"]["P_1"]["r"]["out"]["value"], 1.0))
    chk("Enc->Dec row: the same values as Real (Enc->Dec = real in this input)", all(close(rows["recon"]["blue"][k]["value"], 1.0) for k in ("s_in", "s_out", "rho")))
    chk("copy row: s = 0, gain = 0, rho undefined, E1 = 1", close(rows["copy"]["blue"]["s_in"]["value"], 0.0) and close(rows["copy"]["blue"]["gain_out"]["value"], 0.0) and rows["copy"]["blue"]["rho"]["value"] != rows["copy"]["blue"]["rho"]["value"]
        and close(rows["copy"]["E1"]["r"]["out"]["value"], 1.0))
    h = res["hypotheses"]
    chk("arm classes: ind only saturates, ind + a026 follows, ind + a248 partial, ref saturates; the conditions of the hypotheses", h["existing_arm_classes"] == {"ind_only": "saturates", "ind_a026": "follows", "ind_a248": "partial", "ref": "saturates"}
        and not h["H_follow"]["condition_true"] and not h["H_follow"]["condition_false"] and not h["H_saturate"]["condition_true"] and not h["H_saturate"]["condition_false"] and not h["all_four_partial"]
        and h["H_arm_same"]["condition_false"] and not h["H_arm_same"]["condition_true"] and close(h["H_arm_same"]["max_minus_min"], 1.0), h)
    chk("test B seeds are in seed03_b only: no arm entry, no hypothesis input", not any(a["arm"] == "mid4_b" for a in res["arms"].values()) and len(res["seed03_b"]["run_checkpoints"]) == 8, len(res["seed03_b"]["run_checkpoints"]))
    chk("mid4 arm classes are given per size (a125 T, ind I) and are not in the hypotheses", "mid4/a125" in res["arms"] and "mid4/ind" in res["arms"] and rc[("mid4_s2_e15", "ind")]["case"] == "I" and rc[("mid4_s2_e15", "a125")]["case"] == "T")
    chk("cases of the existing arms: T at ind", all(e["case"] == "T" for e in res["run_checkpoints"] if e["arm"] in A.EXISTING_ARMS))
    again = json.load(open(os.path.join(out, "values", "a.json")))
    chk("a.json has no NaN (null instead) and tables_a.md is a function of a.json (re-made from the file: same text)", "NaN" not in open(os.path.join(out, "values", "a.json")).read() and A.tables(again) == open(os.path.join(out, "tables_a.md")).read())
    chk("rho by bin and E1 / P_1 by group are in the json", all(n in rc[("s0_e15", "ind")]["blue"]["rho_by_bin"] for n in ("1-1.5", "1.5-2", ">2")) and all(g in rc[("s0_e15", "ind")]["E1"]["r"] for g in ("in", "hi", "out")))
    # failure injection: Enc->Dec of the mid4 part at half the real displacement (VA1), a wrong A0b baseline (VA2), a threshold of pairs that nothing reaches (VA3)
    b2 = build(os.path.join(scratch, "fail"), recon_scale={"part_mid4": 0.5}, va2_overrides={("s0_e10", "ind"): 0.8})
    r2 = A.analyze(b2["parts"], b2["a0"], b2["data"], os.path.join(scratch, "fail", "out"), None, draws=100)
    rc2 = {(e["label"], e["size"]): e for e in r2["run_checkpoints"]}
    chk("VA1 fails when Enc->Dec moves half as far: mid4 classes are indeterminate (VA1), ind-only classes are unaffected", not r2["checks"]["VA1"]["mid4/a125"]["pass"] and rc2[("mid4_s2_e15", "a125")]["class_blue"]["reason"] == "VA1 not passed"
        and r2["checks"]["VA1"]["existing/ind"]["pass"] and rc2[("s0_e15", "ind")]["class_blue"]["class"] == "saturates")
    chk("VA2 fails for the label whose baseline is 0.8 off: its class is indeterminate (VA2), the other labels are not", r2["checks"]["VA2"]["s0_e10/ind"]["pass"] is False and rc2[("s0_e10", "ind")]["class_blue"]["reason"] == "VA2 not passed"
        and rc2[("s1_e10", "ind")]["class_blue"]["class"] == "saturates")
    old = A.VA["m_out_min_pairs"]
    A.VA["m_out_min_pairs"] = 10 ** 6
    r3 = A.analyze(b["parts"], b["a0"], b["data"], os.path.join(scratch, "mixed", "out3"), None, draws=50)
    A.VA["m_out_min_pairs"] = old
    chk("VA3: fewer M-out pairs than the minimum make every class indeterminate", all(e["class_blue"]["class"] == "indeterminate" and e["class_blue"]["reason"].startswith("VA3") for e in r3["run_checkpoints"]))
    # VA3 counts the pairs that enter the slope: one label has the one-step blue centres of the episodes from 20 on missing in ind_n3 (200 episodes)
    b4 = build(os.path.join(scratch, "hidden"), hide={("s0_e10", "ind_n3"): 20})
    r4 = A.analyze(b4["parts"], b4["a0"], b4["data"], os.path.join(scratch, "hidden", "out"), None, draws=50)
    rc4 = {(e["label"], e["size"]): e for e in r4["run_checkpoints"]}
    m4 = L.load_split(b4["data"], "ind_n3_test")
    g4 = L.pair_groups(m4["actions"][:20], m4["x0"][:20], "ind", b4["ranges"]["existing"], "A", commanded=m4["commanded"][:20])
    hid, other = rc4[("s0_e10", "ind")], rc4[("s0_e15", "ind")]
    chk("VA3 counts only the pairs that enter the slope: a label with the one-step centres missing from episode 20 on has used pairs = the M-out pairs of episodes 0-19 (independent count), the pairs in the box stay, the VA3 flag follows the used pairs",
        hid["blue"]["used_pairs"]["out"] == int(g4["b_out"].sum()) and hid["VA3"]["used_M_out_pairs_blue"] == int(g4["b_out"].sum()) and hid["VA3"]["m_out_pairs_in_box_clipped_included"] == other["VA3"]["m_out_pairs_in_box_clipped_included"] > hid["VA3"]["used_M_out_pairs_blue"]
        and hid["VA3"]["pass"] == (int(g4["b_out"].sum()) >= A.VA["m_out_min_pairs"]) and other["VA3"]["pass"] and other["VA3"]["used_M_out_pairs_blue"] == other["VA3"]["m_out_pairs_in_box_clipped_included"],
        (hid["VA3"]["used_M_out_pairs_blue"], hid["VA3"]["m_out_pairs_in_box_clipped_included"], int(g4["b_out"].sum()), hid["VA3"]["pass"], hid["class_blue"]))
    chk("the label under 300 used pairs is indeterminate by VA3 although the pairs in the box are over 300; the other labels are not affected", hid["class_blue"]["class"] == "indeterminate" and hid["class_blue"]["reason"].startswith("VA3") and not hid["VA3"]["pass"]
        and other["class_blue"]["class"] == "saturates" and rc4[("s1_e10", "ind")]["class_blue"]["class"] == "saturates")
    print(f"selftest: {'all pass' if not bad else 'FAILED: ' + ', '.join(bad)}  (scratch {scratch})")
    if not keep and not bad:
        shutil.rmtree(scratch, ignore_errors=True)
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(selftest(keep=True))
