"""Synthetic inputs with known answers for analyze_ap.py (CP3) and its self test (python analyze_ap.py --selftest). CPU only. Nothing here is a result.

Data: four splits <size>_n<k>_test (ind and a125, k = 1 and 3; --counts of the build, default ind 100 / 300 and a125 100 / 300 episodes) made with the real sampler (actions_ood.py), seeds 44,000,000 + i (ind) and
45,000,000 + i (a125) as in A' (the episodes 0-99 of n1 and n3 share them), a fake a0.json (ao_synth.fake_ranges: the 99th percentile of 400 k = 1 episodes) and evaluation parts with the keys analyze_ap.py reads.
In a part with the range arm R (existing for the four existing arms, mid4 for mid4 and the seeds 0 and 3), the real displacement of the blue centre in the pair of model step k is |X_b| = PX r_b and that of the cloth
centre |X_c| = PX r (r_b, r from the groups of R, a fixed random direction per pair), so the group of a pair (M-in r <= 1, M-out r > 1) decides |X| / PX <= 1 or > 1 exactly. A label answers with
Y = PX g(r) in the direction of X: follow g(r) = r; saturate g(r) = min(r, 1); slope s: g(r) = r for r <= 1 and 1 + s (r - 1) beyond; mixture: a random half of the pairs saturate, the others follow.
So rho is 1, 0, s (0.5 for "partial") exactly. Optional per label and object: noise (Gaussian, px) on Y_par, drops of the predicted centre (random with a fraction, only in M-out pairs, or the saturating pairs of the mixture),
z1 of the saturating pairs of the mixture twice that of the others. Per part and object: drops of the Real centres and of the Enc->Dec centres (fractions for M-in and M-out frames), a scale of the Enc->Dec displacement.
The Enc->Dec frames otherwise equal the real frames; z1 = 0.3 + 0.1 min(r_b, 3), z1/copy 1, ahead1 900, real cloth pixels 1000.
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
import ao_synth as S  # noqa: E402  (fake_ranges, write_a0, parts_def, PX)

PX = S.PX
KS = (1.0, 3.0)
COUNTS = {("ind", 1.0): 100, ("ind", 3.0): 300, ("a125", 1.0): 100, ("a125", 3.0): 300}
SEED_OF = {"ind": 44_000_000, "a125": 45_000_000}
EXISTING_PARTS = ("part_ind_only", "part_ind_a026", "part_ind_a248", "part_ref")


def make_data(root, counts=None):
    """metadata.pt of the four fake splits; returns {split name (ind_n3): load_split dict}"""
    import torch
    O, cloth_env = L.cloth_modules()[1], L.cloth_modules()[2]
    counts = counts or COUNTS
    out = {}
    for size in ("ind", "a125"):
        for k in KS:
            split = f"{size}_n{O.k_name(k)}_test"
            recs = []
            for i in range(counts[(size, k)]):
                seed = SEED_OF[size] + i
                rng = np.random.default_rng(seed)
                x0 = float(rng.uniform(*cloth_env.SIZES[size]["x0"]))
                p = O.sample_parts(rng, k, *cloth_env.ball_start(size), x0=x0)
                recs.append(dict(video_path=f"episode_{i:05d}.mp4", actions=torch.tensor(p["actions"]), length=65, seed=seed, cloth_dimx=98, cloth_dimy=94, x0=round(x0, 5), n_attempts=1,
                                 commanded_actions=p["commanded"].tolist(), size=size, noise_scale=float(k), n_clipped_steps=int(O.clipped_steps(p).sum())))
            os.makedirs(os.path.join(root, split), exist_ok=True)
            torch.save(recs, os.path.join(root, split, "metadata.pt"))
            out[split[:-5]] = L.load_split(root, split)
    return out


def make_old_roots(scratch, overlap=False, data=None):
    """two folders standing in for cloth_sim and the data of test A: splits with seeds that overlap none of the seeds of the fake data (or, with overlap, one that is stored in the fake ind_n3 split)"""
    import torch
    roots = []
    for j, base in enumerate((10_000_000, 34_000_000)):
        root = os.path.join(scratch, f"old{j}")
        recs = [dict(seed=base + i) for i in range(50)]
        if overlap and j == 1:
            recs[-1] = dict(seed=int(data["ind_n3"]["seed"][7]))
        os.makedirs(os.path.join(root, "x_test"), exist_ok=True)
        torch.save(recs, os.path.join(root, "x_test", "metadata.pt"))
        roots.append(root)
    return roots


def behaviour_default(label, run, arm, epoch):
    """label -> dict(cloth=(kind, slope, noise), blue=(kind, slope, noise), drop_blue=None|("random", f)|("random_out", f)|("mix", 0), drop_cloth=same, z1_mix=1.0)"""
    kinds = {"ind_only": ("saturate", 0.0), "ref": ("saturate", 0.0), "ind_a026": ("follow", 1.0), "ind_a248": ("slope", 0.5)}
    kind = kinds.get(arm, ("follow", 1.0))
    if arm == "mid4" and run == "mid4_s1":
        kind = ("slope", 0.65)
    d = {"cloth": (kind[0], kind[1], 3.0 if (arm == "mid4" and run == "mid4_s1") else 0.0), "blue": (kind[0], kind[1], 0.0), "drop_blue": None, "drop_cloth": None, "z1_mix": 1.0}
    if label == "s1_e10":
        d.update(blue=("mixture", 0.0, 0.0), drop_blue=("mix", 0.0), z1_mix=2.0)  # the saturating pairs lose the blue ball and have twice the z1
    if label == "a026_s1_e10":
        d["drop_blue"] = ("random", 0.3)
    if label == "a248_s1_e10":
        d["drop_blue"] = ("random_out", 0.4)  # the ball is lost in 40 % of the M-out pairs only
    if label == "mid4_s3_e14":
        d["drop_cloth"] = ("random_out", 0.4)
    if label == "s1_e15":
        d.update(blue=("mixture", 0.0, 0.0))  # the same mixture without the drop (same part and range as s1_e10): the rho_b of all pairs that s1_e10 would have without the drop
    return d


def make_parts(out_dir, data, ranges, behaviour=behaviour_default, recon_scale=None, real_drop=None, enc_drop=None, zero_x=None, seed=7):
    """the six fake parts; returns {part: [(label, run, arm, epoch)]}. recon_scale: {(part, obj): factor} scales the Enc->Dec displacement; real_drop, enc_drop: {(part, obj): (p_M-in frames, p_M-out frames)}
    set the Real / Enc->Dec centre of the frame that ends a pair to NaN with that probability (obj b or c); zero_x: {(part, obj): fraction} makes the real displacement of that fraction of the pairs exactly 0 (the centres
    are present and |X| = 0: the pairs are left out of the keep counts (2)-(4), design 7.2)"""
    import analyze_a as A
    os.makedirs(out_dir, exist_ok=True)
    res = {}
    for pname, (runs, sizes) in S.parts_def().items():
        rng_name = "existing" if pname in EXISTING_PARTS else "mid4"
        A_b, A_r = ranges[rng_name]["A"][L.BLUE], ranges[rng_name]["A"][L.RED]
        labels = [(f"{run}_e{e}", run, A.RUNS_A[run][0], e) for run, eps in runs for e in eps]
        res[pname] = labels
        z, models = {}, {lab: [f"fake_{lab}", ep] for lab, _, _, ep in labels}
        rng = np.random.default_rng(seed)
        for size in sizes:
            for k in KS:
                sp = f"{size}_n{format(k, 'g')}"
                m = data[sp]
                n = len(m["names"])
                d = L.aligned_disp(m["actions"])  # (n, 12, 2, 3): the displacement over the model steps 1..12
                r_b, r_r = np.linalg.norm(d[..., L.BLUE, :], axis=-1) / A_b, np.linalg.norm(d[..., L.RED, :], axis=-1) / A_r
                r = np.maximum(r_b, r_r)
                u = {key: np.stack([np.cos(th), np.sin(th)], -1) for key, th in (("b", rng.uniform(0, 2 * np.pi, (n, 12))), ("c", rng.uniform(0, 2 * np.pi, (n, 12))))}
                rv = {"b": r_b, "c": r}
                X = {key: (PX * rv[key])[..., None] * u[key] for key in "bc"}
                for key in "bc":
                    zf = (zero_x or {}).get((pname, key))
                    if zf:
                        X[key] = np.where((np.random.default_rng(zlib.crc32(f"{pname}/{sp}/{key}/zero".encode())).random((n, 12)) < zf)[..., None], 0.0, X[key])
                st = np.stack([100.0 + np.arange(n) % 7, 100.0 + np.arange(n) % 5], -1)[:, None]
                path = lambda Xo: np.concatenate([st, st + np.cumsum(Xo, axis=1)], axis=1)  # (n, 13, 2)
                z[f"{sp}/names"], z[f"{sp}/kf"] = np.array(m["names"]), np.full(n, 13)
                for key, obj in (("b", "b"), ("c", "c")):
                    real, recon = path(X[key]), path(X[key] * (recon_scale or {}).get((pname, key), 1.0))
                    for tag, arr, drops in (("real", real, (real_drop or {}).get((pname, key))), ("recon", recon, (enc_drop or {}).get((pname, key)))):
                        arr = arr.copy()
                        if drops:  # the frame that ends the pair of model step k (frame k, k = 2..12): probability by the group of that pair
                            pm = np.where(rv[key] > 1, drops[1], drops[0])  # (n, 12), index = model step - 1
                            gone = np.random.default_rng(zlib.crc32(f"{pname}/{sp}/{key}/{tag}".encode())).random((n, 12)) < pm
                            arr[:, 1:][gone] = np.nan
                        z[f"{sp}/{obj}x/{tag}"], z[f"{sp}/{obj}y/{tag}"] = arr[..., 0], arr[..., 1]
                for key_ in ("px/real", "px/recon"):
                    z[f"{sp}/{key_}"] = np.full((n, 13), 1000.0)
                z[f"{sp}/z1/copy"] = np.concatenate([np.full((n, 1), np.nan), np.ones((n, 12))], 1)
                mix = np.random.default_rng(zlib.crc32(f"{pname}/{sp}/mix".encode())).random((n, 12)) < 0.5  # the saturating pairs of the mixture
                real_c_clean = {key: path(X[key]) for key in "bc"}
                for lab, run, arm, epoch in labels:
                    bh = behaviour(lab, run, arm, epoch)
                    pred, y = {}, {}
                    for key in "bc":
                        kind, slope, noise = bh["blue" if key == "b" else "cloth"]
                        g = {"follow": rv[key], "saturate": np.minimum(rv[key], 1.0), "slope": np.where(rv[key] <= 1, rv[key], 1 + slope * (rv[key] - 1)), "mixture": np.where(mix, np.minimum(rv[key], 1.0), rv[key])}[kind]
                        h = PX * g + (np.random.default_rng(zlib.crc32(f"{lab}/{sp}/{key}".encode())).normal(0, noise, g.shape) if noise else 0.0)
                        pr = np.concatenate([np.full((n, 1, 2), np.nan), (real_c_clean[key][:, :-1] + h[..., None] * u[key])], axis=1)
                        dr = bh["drop_blue" if key == "b" else "drop_cloth"]
                        if dr:
                            how, frac = dr
                            gone = {"random": np.random.default_rng(zlib.crc32(f"{lab}/{sp}/{key}/drop".encode())).random((n, 12)) < frac,
                                    "random_out": (np.random.default_rng(zlib.crc32(f"{lab}/{sp}/{key}/drop".encode())).random((n, 12)) < frac) & (rv[key] > 1), "mix": mix}[how]
                            pr[:, 1:][gone] = np.nan
                        pred[key], y[key] = pr, h
                    z[f"{sp}/bx1/{lab}"], z[f"{sp}/by1/{lab}"] = pred["b"][..., 0], pred["b"][..., 1]
                    z[f"{sp}/cx1/{lab}"], z[f"{sp}/cy1/{lab}"] = pred["c"][..., 0], pred["c"][..., 1]
                    z1 = 0.3 + 0.1 * np.minimum(r_b, 3.0)
                    z1 = np.where(mix, z1 * bh["z1_mix"], z1)
                    z[f"{sp}/z1/{lab}"] = np.concatenate([np.full((n, 1), np.nan), z1], 1)
                    z[f"{sp}/ahead1/{lab}"] = np.concatenate([np.full((n, 1), np.nan), np.full((n, 12), 900.0)], 1)
        meta = {"models": models, "checkpoints": {lab: {"path": "synthetic", "bytes": 0, "sha256": "synthetic"} for lab in models}, "H": 1, "frameskip": 5, "hw": [224, 224], "device": "cpu",
                "gpu_name": "synthetic", "script": "cloth_size_eval2.py", "script_sha256": "synthetic", "no_ahead5": True, "sizes": [f"{s}_n{format(k, 'g')}" for s in sizes for k in KS]}
        np.savez_compressed(os.path.join(out_dir, pname + ".npz"), meta=np.array(json.dumps(meta)), **z)
    return res


def build(scratch, behaviour=behaviour_default, counts=None, overlap=False, va2_overrides=None, **kw):
    """everything the analysis needs under scratch/: data/, eval/, a0.json, old0/, old1/ -> paths"""
    shutil.rmtree(scratch, ignore_errors=True)
    os.makedirs(scratch)
    data = make_data(os.path.join(scratch, "data"), counts)
    ranges = S.fake_ranges()
    labels = make_parts(os.path.join(scratch, "eval"), data, ranges, behaviour, **kw)
    S.write_a0(os.path.join(scratch, "a0.json"), ranges, labels, va2_overrides)
    return {"data": os.path.join(scratch, "data"), "parts": sorted(os.path.join(scratch, "eval", p + ".npz") for p in labels), "a0": os.path.join(scratch, "a0.json"), "ranges": ranges, "labels": labels,
            "old_roots": make_old_roots(scratch, overlap, data), "scratch": scratch}


# ------------------------------------------------------------------ the self test -----------------------------------------------------------------
def selftest(scratch=None, keep=False):
    import analyze_ap as P
    bad = []

    def chk(name, ok, detail=None):
        print(("PASS  " if ok else "FAIL  ") + name + (f"   {detail}" if detail is not None else ""), flush=True)
        if not ok:
            bad.append(name)
    scratch = scratch or tempfile.mkdtemp(prefix="ap_synth_")
    close = lambda v, t, tol=1e-9: v is not None and abs(v - t) <= tol

    def run(b, name, draws=200, **kw):
        out = os.path.join(scratch, name + "_out")
        return P.analyze(b["parts"], b["a0"], b["data"], out, None, draws=draws, old_roots=b["old_roots"], **kw), out
    # ---- build 1: mixed arms, drops, mixtures
    b = build(os.path.join(scratch, "mixed"), real_drop={("part_mid4", "b"): (0.0, 0.10)})
    res, out = run(b, "mixed")
    rc = {(e["label"], e["size"]): e for e in res["run_checkpoints"]}
    sat = [rc[(f"{r}_e{e}", "ind")] for r in ("s0", "s2", "a026a248", "a026a248_s1", "a026a248_s2") for e in (10, 15)] + [rc[("s1_e15", "ind")]]
    fol = [rc[(f"{r}_e{e}", "ind")] for r in ("a026", "a026_s2") for e in (10, 15)] + [rc[("a026_s1_e15", "ind")]]
    par = [rc[(f"{r}_e{e}", "ind")] for r in ("a248", "a248_s1", "a248_s2") for e in (10, 15)]
    chk("Y = X: follow labels have rho_c = rho_b = 1 and gamma 1; saturate (Y constant above the range) 0; slope 0.5 gives 0.5 (cloth and blue, exactly)",
        all(close(e["cloth"]["rho"]["value"], 1.0) and close(e["blue"]["rho"]["value"], 1.0) and close(e["cloth"]["gamma"]["value"], 1.0) for e in fol)
        and all(close(e["cloth"]["rho"]["value"], 0.0) and close(e["blue"]["rho"]["value"], 0.0) for e in sat if e["label"] not in ("s1_e10", "s1_e15")) and all(close(e["cloth"]["rho"]["value"], 0.5) and close(e["blue"]["rho"]["value"], 0.5) for e in par),
        {"follow": [round(e["cloth"]["rho"]["value"], 9) for e in fol[:3]], "saturate": [round(e["cloth"]["rho"]["value"], 9) for e in sat[:3]], "slope": [round(e["cloth"]["rho"]["value"], 9) for e in par[:3]]})
    chk("cloth classes: saturates / follows / partial, also for ep15 (zero-width interval inside the class range)",
        all(e["class_cloth"]["class"] == "saturates" for e in sat) and all(e["class_cloth"]["class"] == "follows" for e in fol) and all(e["class_cloth"]["class"] == "partial" for e in par), [e["class_cloth"] for e in (sat[1], fol[1], par[1])])
    m10, m15 = rc[("mid4_s1_e10", "a125")], rc[("mid4_s1_e15", "a125")]
    chk("noisy slope 0.65 (cloth): ep10 is partial at the point value, ep15 is indeterminate because its interval straddles 2/3", m10["class_cloth"]["class"] == "partial" and m15["class_cloth"]["class"] == "indeterminate"
        and "interval" in m15["class_cloth"]["reason"] and m15["cloth"]["rho"]["lo"] < 2 / 3 < m15["cloth"]["rho"]["hi"], (m10["class_cloth"], m15["class_cloth"], round(m15["cloth"]["rho"]["lo"], 3), round(m15["cloth"]["rho"]["hi"], 3)))
    chk("VA1c passes (Enc->Dec = real: s_c(M-out) = 1, all centres present) in every range; VA1b fails for mid4 on a125 (10 % of the Real blue centres of M-out frames of part_mid4 are missing: (2)/(1) < 0.95; the reference part of a125 is part_mid4) and passes for existing/ind and mid4/ind (their reference part has no drop)",
        all(res["checks"]["VA1c"][k]["pass"] and close(res["checks"]["VA1c"][k]["s_c_M_out_enc_dec"], 1.0) for k in ("existing/ind", "mid4/a125", "mid4/ind")) and res["checks"]["VA1b"]["existing/ind"]["pass"] and res["checks"]["VA1b"]["mid4/ind"]["pass"]
        and not res["checks"]["VA1b"]["mid4/a125"]["pass"] and res["checks"]["VA1b"]["mid4/a125"]["real_present_fraction_M_out"] < 0.95, {k: (round(v["real_present_fraction_M_out"], 4), v["pass"]) for k, v in res["checks"]["VA1b"].items()})
    chk("the blue class is not written for the run-checkpoints of mid4 on a125 (VA1b failed) and the cloth class of mid4 on a125 is not affected by it", all(e["class_blue"]["class"] is None and "VA1b" in e["class_blue"]["reason"] for e in res["run_checkpoints"] if e["arm"] in ("mid4", "mid4_b") and e["size"] == "a125")
        and rc[("mid4_s2_e15", "a125")]["class_cloth"]["class"] == "follows" and rc[("mid4_s2_e15", "ind")]["class_blue"]["class"] == "follows", [(e["label"], e["size"], e["class_blue"]["class"]) for e in res["run_checkpoints"] if e["arm"] == "mid4"][:4])
    # keep counts against a count by hand: Real present (2), M-out of the blue ball in part_mid4, a125_n3
    z = np.load(os.path.join(scratch, "mixed", "eval", "part_mid4.npz"))
    import analyze_a as A
    a0, ranges = A.load_a0(b["a0"])
    meta = L.load_split(b["data"], "a125_n3_test")
    g = L.pair_groups(meta["actions"], meta["x0"], "a125", ranges["mid4"], "A", commanded=meta["commanded"])
    bx, by = z["a125_n3/bx/real"], z["a125_n3/by/real"]
    hand = int(sum(1 for e in range(len(bx)) for j in range(11) if g["b_out"][e, j] and np.isfinite(bx[e, j + 1]) and np.isfinite(by[e, j + 1]) and np.isfinite(bx[e, j + 2]) and np.isfinite(by[e, j + 2])
                   and np.hypot(bx[e, j + 2] - bx[e, j + 1], by[e, j + 2] - by[e, j + 1]) > 0))
    kref = res["rows"]["mid4/a125"]["keep_counts_reference"]["blue"]["out"]
    chk("keep counts of the reference: (1) = the blue M-out pairs in the box and (2) = those with both Real centres present and |X| > 0, counted by hand (plain loops)", kref["n1_in_the_box"] == int(g["b_out"].sum()) and kref["n2_real_centres"] == hand and kref["n3_real_and_enc_dec"] == hand,
        {"(1)": kref["n1_in_the_box"], "(2) by hand": hand, "(2)": kref["n2_real_centres"], "(3)": kref["n3_real_and_enc_dec"]})
    # VA5b: random 30 % drop and the biased drop
    r30, mixd, mixn = rc[("a026_s1_e10", "ind")], rc[("s1_e10", "ind")], rc[("s1_e15", "ind")]
    n_in, n_out = r30["keep_counts"]["blue"]["in"]["n2_real_centres"], r30["keep_counts"]["blue"]["out"]["n2_real_centres"]
    se30 = float(np.sqrt(0.3 * 0.7 * (1 / n_in + 1 / n_out)))
    d30 = abs(r30["VA5b"]["M_in_minus_M_out"])
    chk("a random 30 % drop of the predicted blue centre: the remaining fraction is about 0.7 in M-in and in M-out, |M-in - M-out| is at most 3 standard errors sqrt(0.3 x 0.7 x (1/n_M-in + 1/n_M-out)) and below 0.05 (VA5b (a) passes), the E1 ratio of the dropped pairs is near 1 (VA5b (b) passes), the blue class is written",
        abs(r30["VA5b"]["remaining_fraction_M_out"] - 0.7) < 0.05 and d30 <= 3 * se30 and d30 < 0.05 and r30["VA5b"]["pass_a"] and r30["VA5b"]["pass_b"] and r30["class_blue"]["class"] == "follows",
        {"remaining M-in": round(r30["VA5b"]["remaining_fraction_M_in"], 4), "remaining M-out": round(r30["VA5b"]["remaining_fraction_M_out"], 4), "|M-in - M-out|": round(d30, 5), "3 standard errors": round(3 * se30, 5), "n_M-in (2)": n_in, "n_M-out (2)": n_out,
         "E1 ratio": round(r30["VA5b"]["E1_ratio_dropped_over_kept"], 3)})
    chk("the ball is dropped only in the saturating pairs (a mixture of following and saturating pairs; the saturating ones have twice the z1, in M-in and in M-out): rho_b of the remaining pairs (1) is above the rho_b of the same mixture without the drop (0.5), VA5b (a) passes (the same share is dropped in M-in and M-out) and (b) fails (E1 ratio 2), the blue class is not written, the cloth class is not affected",
        close(mixd["blue"]["rho"]["value"], 1.0) and mixn["blue"]["rho"]["value"] < 0.9 and mixd["blue"]["rho"]["value"] > mixn["blue"]["rho"]["value"] and mixd["VA5b"]["pass_a"] and not mixd["VA5b"]["pass_b"] and 1.9 < mixd["VA5b"]["E1_ratio_dropped_over_kept"] < 2.1
        and mixd["class_blue"]["class"] is None and mixd["class_cloth"]["class"] == "saturates" and mixd["cloth_checks_all_pass"],
        {"rho_b with the drop": round(mixd["blue"]["rho"]["value"], 4), "rho_b of the mixture without it (s1_e15, same part)": round(mixn["blue"]["rho"]["value"], 4), "E1 ratio": round(mixd["VA5b"]["E1_ratio_dropped_over_kept"], 3),
         "VA5b (a), (b)": (mixd["VA5b"]["pass_a"], mixd["VA5b"]["pass_b"]), "cloth class": mixd["class_cloth"]})
    lo4 = rc[("a248_s1_e10", "ind")]
    chk("a drop of the predicted blue centre in M-out pairs only (40 %): the remaining fraction is about 0.6 in M-out and exactly 1 in M-in (the few pairs with X = 0 are not in (2)), VA5b (a) fails (M-in - M-out about 0.4), the blue class is not written, the cloth class (partial) is not affected",
        abs(lo4["VA5b"]["remaining_fraction_M_out"] - 0.6) < 0.05 and close(lo4["VA5b"]["remaining_fraction_M_in"], 1.0) and not lo4["VA5b"]["pass_a"] and lo4["class_blue"]["class"] is None and lo4["class_cloth"]["class"] == "partial",
        {"M-in": lo4["VA5b"]["remaining_fraction_M_in"], "M-out": round(lo4["VA5b"]["remaining_fraction_M_out"], 3), "blue": lo4["class_blue"], "cloth": lo4["class_cloth"]})
    chk("a drop of the predicted cloth centre in M-out pairs only (40 %): VA5c fails (remaining < 0.95) and the cloth class is indeterminate by VA5c; a label without the drop passes VA5c", not rc[("mid4_s3_e14", "a125")]["VA5c"]["pass"]
        and rc[("mid4_s3_e14", "a125")]["class_cloth"] == {"class": "indeterminate", "reason": "VA5c not passed"} and rc[("mid4_s0_e14", "a125")]["VA5c"]["pass"], rc[("mid4_s3_e14", "a125")]["VA5c"])
    # real cloth step against n1: the 99th percentile by hand
    zi = np.load(os.path.join(scratch, "mixed", "eval", "part_ind_a026.npz"))  # the reference part of the existing range on ind (the first part with ind splits)
    cx, cy = zi["ind_n1/cx/real"], zi["ind_n1/cy/real"]
    xn1 = np.hypot(cx[:, 2:13] - cx[:, 1:12], cy[:, 2:13] - cy[:, 1:12]).ravel()
    q = float(np.percentile(xn1[np.isfinite(xn1)], 99))
    s3 = L.load_split(b["data"], "ind_n3_test")
    z3 = zi
    g3 = L.pair_groups(s3["actions"], s3["x0"], "ind", ranges["existing"], "A")
    xs = np.hypot(z3["ind_n3/cx/real"][:, 2:13] - z3["ind_n3/cx/real"][:, 1:12], z3["ind_n3/cy/real"][:, 2:13] - z3["ind_n3/cy/real"][:, 1:12])[g3["c_out"]]
    got = res["rows"]["existing/ind"]["real_cloth_step_vs_n1"]
    chk("Real cloth step against n1: the 99th percentile of the Real |X_c| of the n1 pairs and the share of the cloth M-out pairs above it equal a count by hand", close(got["n1_threshold_px"], q, 1e-9) and got["above_threshold"] == int((xs > q).sum())
        and got["cloth_M_out_pairs"] == len(xs), {"threshold": round(q, 4), "above": int((xs > q).sum()), "of": len(xs)})
    chk("VA2 passes for the existing arms and mid4 seeds 1, 2 (slope of M-in of n1 = 1) and is not applicable for the seeds 0 and 3; VA3 (>= 300 pairs), VA4 (seeds, no overlap with the fake cloth_sim and data of test A folders) pass",
        all(v["pass"] for k, v in res["checks"]["VA2"].items() if "mid4_s0" not in k and "mid4_s3" not in k) and all(v["pass"] is None for k, v in res["checks"]["VA2"].items() if "mid4_s0" in k or "mid4_s3" in k)
        and all(v["pass"] for v in res["checks"]["VA3c"].values()) and all(v["pass"] for v in res["checks"]["VA3b"].values()) and all(v["pass"] for v in res["checks"]["VA4"].values())
        and all(all(x == 0 for x in v["seeds_overlapping"].values()) and all(v["existing_folders_read"].values()) for v in res["checks"]["VA4"].values()),
        {"VA3c used": {k: v["used_M_out_pairs_cloth"] for k, v in list(res["checks"]["VA3c"].items())[:2]}, "VA3b used": {k: v["used_M_out_pairs_blue"] for k, v in list(res["checks"]["VA3b"].items())[:2]}})
    h = res["hypotheses"]
    chk("arm classes (cloth): ind only saturates, ind + a026 follows, ind + a248 partial, ref saturates; H-follow and H-saturate conditions both false and not true, not all partial; H-arm-same judged and its condition false (spread 1)",
        h["existing_arm_classes_cloth"] == {"ind_only": "saturates", "ind_a026": "follows", "ind_a248": "partial", "ref": "saturates"} and not h["H_follow"]["condition_true"] and not h["H_follow"]["condition_false"] and not h["H_saturate"]["condition_true"]
        and not h["H_saturate"]["condition_false"] and not h["all_four_partial"] and h["H_arm_same"]["judged"] and h["H_arm_same"]["condition_false"] and close(h["H_arm_same"]["max_minus_min"], 1.0), h["H_arm_same"])
    chk("the blue arm class of ind only and of ind + a248 is not written (one run-checkpoint of each, s1_e10 and a248_s1_e10, has no blue class) and that of ind + a026 (a random 30 % drop, class follows) is follows",
        res["arms"]["ind_only/ind"]["arm_class_blue"] is None and not res["arms"]["ind_only/ind"]["blue_class_written_for_all"] and res["arms"]["ind_a248/ind"]["arm_class_blue"] is None and res["arms"]["ind_a026/ind"]["arm_class_blue"] == "follows")
    chk("mid4 seeds 0 and 3 are in seed03_b only: no arm entry, no hypothesis input", not any(a["arm"] == "mid4_b" for a in res["arms"].values()) and len(res["seed03_b"]["run_checkpoints"]) == 8, len(res["seed03_b"]["run_checkpoints"]))
    kall = [(e, o, g) for e in res["run_checkpoints"] for o in ("cloth", "blue") for g in ("in", "hi", "out")]
    chk("keep counts of every run-checkpoint: (1) >= (2) >= (3), (2) >= (4), the fractions (3)/(2) and (4)/(2) are those of the counts; VA3 numbers equal the keep counts (4) of M-out and the pairs of the slope; dropped + kept pairs of the blue M-out = (2)",
        all(e["keep_counts"][o][g]["n1_in_the_box"] >= e["keep_counts"][o][g]["n2_real_centres"] >= e["keep_counts"][o][g]["n3_real_and_enc_dec"] and e["keep_counts"][o][g]["n2_real_centres"] >= e["keep_counts"][o][g]["n4_in_the_slope"]
            and close(e["keep_counts"][o][g]["remaining_fraction"], e["keep_counts"][o][g]["n4_in_the_slope"] / e["keep_counts"][o][g]["n2_real_centres"]) and close(e["keep_counts"][o][g]["enc_dec_remaining_fraction"], e["keep_counts"][o][g]["n3_real_and_enc_dec"] / e["keep_counts"][o][g]["n2_real_centres"])
            for e, o, g in kall)
        and all(e["VA3c"]["used_M_out_pairs_cloth"] == e["keep_counts"]["cloth"]["out"]["n4_in_the_slope"] == e["cloth"]["used_pairs"]["out"] and e["VA3c"]["equals_pairs_of_the_slope"] and e["VA3b"]["equals_pairs_of_the_slope"]
                and e["VA3b"]["used_M_out_pairs_blue"] == e["keep_counts"]["blue"]["out"]["n4_in_the_slope"] == e["blue"]["used_pairs"]["out"] and e["dropped_blue_pairs"]["dropped_plus_kept_equals_n2_of_blue_M_out"] for e in res["run_checkpoints"]),
        {"run-checkpoints": len(res["run_checkpoints"]), "cells": len(kall)})
    chk("no dropped blue pair: the E1 ratio is not defined and the json says so (E1_ratio_note), VA5b (b) is true and marked vacuous; with dropped pairs there is no note",
        all((e["dropped_blue_pairs"]["E1_ratio_note"] is not None and e["VA5b"]["vacuous_no_dropped_pair"] and e["VA5b"]["pass_b"]) if e["dropped_blue_pairs"]["dropped_pairs"] == 0 else (e["dropped_blue_pairs"]["E1_ratio_note"] is None and not e["VA5b"]["vacuous_no_dropped_pair"]) for e in res["run_checkpoints"])
        and any(e["dropped_blue_pairs"]["dropped_pairs"] == 0 for e in res["run_checkpoints"]) and any(e["dropped_blue_pairs"]["dropped_pairs"] > 0 for e in res["run_checkpoints"]))
    chk("the Enc->Dec part of every range is named (reference_part) in VA1c, VA1b and the rows; VA2 of mid4 seeds 0 and 3 says it is not applicable; the hypotheses have an arithmetic status (condition_true / condition_false / cannot_decide: here H-follow and H-saturate cannot be decided because one arm follows and two saturate, H-arm-same is false)",
        all(v["reference_part"] == res["rows"][k]["reference_part"] for c_ in ("VA1c", "VA1b") for k, v in res["checks"][c_].items()) and all(e["VA2"]["note"] and e["VA2"]["pass"] is None for e in res["run_checkpoints"] if not e["verdict_column"])
        and all(e["VA2"]["note"] is None for e in res["run_checkpoints"] if e["verdict_column"]) and res["hypotheses"]["H_follow"]["arithmetic_status"] == "cannot_decide" and res["hypotheses"]["H_saturate"]["arithmetic_status"] == "cannot_decide" and res["hypotheses"]["H_arm_same"]["arithmetic_status"] == "condition_false",
        {k: res["hypotheses"][k]["arithmetic_status"] for k in ("H_follow", "H_saturate", "H_arm_same")})
    # the list of pairs: its flags give the keep counts of the table
    prows, peps = P.pair_list([os.path.join(scratch, "mixed", "eval", "part_ind_only.npz")], "s1_e10", "ind", b["a0"], b["data"], None, 0)
    kk = rc[("s1_e10", "ind")]["keep_counts"]
    pl = {(o, g): [r for r in prows if (r[f"{o}_group"] if False else True)] for o in ("blue", "cloth") for g in ("M-in", "M-hi", "M-out")}
    def count_rows(o, g, field):
        key = "blue_group" if o == "blue" else "cloth_group"
        pick = {"M-in": ("M-in", "M-in+M-hi"), "M-hi": ("M-in+M-hi",), "M-out": ("M-out",)}[g]
        return sum(1 for r in prows if r[key] in pick and (field is None or r[f"{o}_{field}"]))
    ok_pl = all(count_rows(o, g, None) == kk[o][{"M-in": "in", "M-hi": "hi", "M-out": "out"}[g]]["n1_in_the_box"] and count_rows(o, g, "n2") == kk[o][{"M-in": "in", "M-hi": "hi", "M-out": "out"}[g]]["n2_real_centres"]
                and count_rows(o, g, "n3") == kk[o][{"M-in": "in", "M-hi": "hi", "M-out": "out"}[g]]["n3_real_and_enc_dec"] and count_rows(o, g, "n4") == kk[o][{"M-in": "in", "M-hi": "hi", "M-out": "out"}[g]]["n4_in_the_slope"]
                and count_rows(o, g, "x_zero") == kk[o][{"M-in": "in", "M-hi": "hi", "M-out": "out"}[g]]["n2_excluded_zero_x"]
                for o in ("blue", "cloth") for g in ("M-in", "M-hi", "M-out"))
    prows2, peps2 = P.pair_list([os.path.join(scratch, "mixed", "eval", "part_ind_only.npz")], "s1_e10", "ind", b["a0"], b["data"], None, 2)
    chk("the list of pairs (every pair of the n3 split of s1_e10 on ind): the pairs per group with (2), (3), (4) and with |X| = 0 equal the keep counts; --pairs_find_dropped 2 lists two episodes that have a blue M-out pair in (2) that is not in the slope, 22 rows",
        ok_pl and len(prows) == 11 * 300 and len(prows2) == 22 and len(peps2) == 2 and all(any(r["episode"] == e and r["blue_group"] == "M-out" and r["blue_n2"] and not r["blue_n4"] for r in prows2) for e in peps2),
        {"rows": len(prows), "episodes with a dropped blue M-out pair": peps2})
    again = json.load(open(os.path.join(out, "values", "ap.json")))
    chk("ap.json has no NaN (null instead) and tables_ap.md is a function of ap.json (re-made from the file: same text)", "NaN" not in open(os.path.join(out, "values", "ap.json")).read() and P.tables(again) == open(os.path.join(out, "tables_ap.md")).read())
    chk("ap.json records the bootstrap (draws, seed, episodes resampled 300 and 100) at the top and in every run-checkpoint", res["bootstrap"]["draws"] == 200 and res["bootstrap"]["episodes_resampled"]["ind"] == {"ind_n1": 100, "ind_n3": 300}
        and all(e["bootstrap"]["episodes_resampled_high"] == 300 and e["bootstrap"]["episodes_resampled_n1"] == 100 and e["bootstrap"]["draws"] == 200 for e in res["run_checkpoints"]))
    # ---- build 2: all four existing arms follow -> H-follow true, H-arm-same true; one failed check among the 24 makes H-arm-same undecided
    allfol = lambda lab, run, arm, ep: dict(behaviour_default(lab, run, arm, ep), cloth=("follow", 1.0, 0.0), blue=("follow", 1.0, 0.0), drop_blue=None, drop_cloth=None, z1_mix=1.0)
    b2 = build(os.path.join(scratch, "follow"), behaviour=allfol)
    r2, _ = run(b2, "follow")
    h2 = r2["hypotheses"]
    chk("all existing arms follow: H-follow condition true, H-saturate false, H-arm-same judged and true (spread 0), blue arm classes follows", h2["H_follow"]["condition_true"] and not h2["H_follow"]["condition_false"] and h2["H_saturate"]["condition_false"]
        and h2["H_arm_same"]["judged"] and h2["H_arm_same"]["condition_true"] and close(h2["H_arm_same"]["max_minus_min"], 0.0) and all(v == "follows" for v in h2["existing_arm_classes_blue"].values()), h2["H_arm_same"])
    b3 = build(os.path.join(scratch, "va2"), behaviour=allfol, va2_overrides={("s0_e10", "ind"): 0.8})
    r3, _ = run(b3, "va2")
    h3 = r3["hypotheses"]
    c3 = {(e["label"], e["size"]): e for e in r3["run_checkpoints"]}
    chk("VA2 fails for one label (A0b baseline 0.8 off): its cloth and blue classes are indeterminate / not written by VA2, H-follow is neither true nor false (an arm class is indeterminate), H-arm-same is not judged",
        c3[("s0_e10", "ind")]["class_cloth"] == {"class": "indeterminate", "reason": "VA2 not passed"} and c3[("s0_e10", "ind")]["class_blue"]["class"] is None and not h3["H_follow"]["condition_true"] and not h3["H_follow"]["condition_false"]
        and not h3["H_arm_same"]["judged"] and not h3["H_arm_same"]["condition_true"] and not h3["H_arm_same"]["condition_false"] and not h3["H_arm_same"]["all_24_pass_VA1c_VA2_VA3c_VA4_VA5c"], h3["H_arm_same"])
    # ---- build 3: failures of the readout of the cloth (Enc->Dec at half the displacement in part_mid4) and a seed overlap
    b4 = build(os.path.join(scratch, "fail"), recon_scale={("part_mid4", "c"): 0.5}, overlap=True)
    r4, _ = run(b4, "fail")
    c4 = {(e["label"], e["size"]): e for e in r4["run_checkpoints"]}
    chk("VA1c fails for the mid4 ranges when the Enc->Dec cloth centre moves half as far (the check of those ranges only); VA4 fails when a seed of the new data is stored in a fake data folder of test A: every class is indeterminate by VA1c or VA4",
        not r4["checks"]["VA1c"]["mid4/a125"]["pass"] and r4["checks"]["VA1c"]["existing/ind"]["pass"] and not r4["checks"]["VA4"]["ind"]["pass"] and r4["checks"]["VA4"]["a125"]["pass"]
        and c4[("mid4_s2_e15", "a125")]["class_cloth"] == {"class": "indeterminate", "reason": "VA1c not passed"} and c4[("s0_e15", "ind")]["class_cloth"] == {"class": "indeterminate", "reason": "VA4 not passed"}
        and r4["checks"]["VA4"]["ind"]["seeds_overlapping"][b4["old_roots"][1]] == 1, {"VA4 ind": r4["checks"]["VA4"]["ind"]["seeds_overlapping"], "classes": [c4[("mid4_s2_e15", "a125")]["class_cloth"], c4[("s0_e15", "ind")]["class_cloth"]]})
    old = dict(P.TH)
    P.TH["min_pairs"] = 10 ** 6
    r5, _ = run(b, "min")
    P.TH.update(old)
    chk("VA3: fewer used M-out pairs than the minimum make every cloth class indeterminate (VA3c) and every blue class not written (VA3b)",
        all(e["class_cloth"]["class"] == "indeterminate" and e["class_cloth"]["reason"] == "VA3c not passed" for e in r5["run_checkpoints"] if e["VA1c"] and e["VA2"]["pass"] is not False and e["VA4"])
        and all(e["class_blue"]["class"] is None for e in r5["run_checkpoints"]))
    # ---- one check at a time (Engineer): the blue checks alone change no cloth class; each cloth check alone makes the cloth class indeterminate
    def behaviour_oat(label, run, arm, epoch):
        d = dict(behaviour_default(label, run, arm, epoch), cloth=("follow", 1.0, 0.0), blue=("follow", 1.0, 0.0), drop_blue=None, drop_cloth=None, z1_mix=1.0)
        if label == "s1_e10":
            d["drop_blue"] = ("random", 0.9)  # VA3b: fewer than 300 pairs in the slope; the drop is the same in M-in and M-out: VA5b passes
        if label == "s1_e15":
            d.update(drop_blue=("mix", 0.0), z1_mix=2.0)  # VA5b (b): the dropped pairs have twice the E1; (a) passes
        if label == "s2_e10":
            d["drop_blue"] = ("random_out", 0.4)  # VA5b (a): the ball is lost in M-out pairs only
        if label == "s2_e15":
            d["drop_cloth"] = ("random_out", 0.4)  # VA5c: the cloth centre is lost in M-out pairs only
        return d
    b6 = build(os.path.join(scratch, "oat"), behaviour=behaviour_oat, enc_drop={("part_ind_only", "b"): (0.04, 0.04), ("part_ind_only", "c"): (0.02, 0.02)})
    r6, _ = run(b6, "oat")
    c6 = {(e["label"], e["size"]): e for e in r6["run_checkpoints"]}
    base = c6[("s0_e15", "ind")]
    chk("baseline of the one-at-a-time tests: no check fails, the cloth class and the blue class are follows", base["cloth_checks_all_pass"] and base["blue_checks_all_pass"] and base["class_cloth"]["class"] == "follows" and base["class_blue"]["class"] == "follows"
        and base["VA5b"]["pass_a"] and base["VA5b"]["pass_b"] and base["VA3b"]["pass"] and base["VA3c"]["pass"], (base["class_cloth"], base["class_blue"]))
    only = lambda e, names: [n for n in ("VA1c", "VA1b", "VA3c", "VA3b", "VA5c", "VA5b") if not (e[n]["pass"] if isinstance(e[n], dict) else e[n])] == names
    chk("blue checks only: VA3b fails alone (s1_e10), VA5b (b) fails alone (s1_e15), VA5b (a) fails alone (s2_e10): the blue class is not written (reason named), the cloth class is the baseline class (follows) and its checks all pass",
        only(c6[("s1_e10", "ind")], ["VA3b"]) and only(c6[("s1_e15", "ind")], ["VA5b"]) and not c6[("s1_e15", "ind")]["VA5b"]["pass_b"] and c6[("s1_e15", "ind")]["VA5b"]["pass_a"]
        and only(c6[("s2_e10", "ind")], ["VA5b"]) and not c6[("s2_e10", "ind")]["VA5b"]["pass_a"]
        and all(c6[(l, "ind")]["class_blue"]["class"] is None and c6[(l, "ind")]["class_cloth"]["class"] == base["class_cloth"]["class"] and c6[(l, "ind")]["cloth_checks_all_pass"] for l in ("s1_e10", "s1_e15", "s2_e10"))
        and [c6[(l, "ind")]["class_blue"]["reason"] for l in ("s1_e10", "s1_e15", "s2_e10")] == ["VA3b not passed", "VA5b not passed", "VA5b not passed"],
        {l: (c6[(l, "ind")]["class_cloth"]["class"], c6[(l, "ind")]["class_blue"]["reason"]) for l in ("s1_e10", "s1_e15", "s2_e10")})
    chk("cloth check VA5c alone (s2_e15): the cloth class is indeterminate (VA5c not passed) while VA3c, VA1c, VA2, VA4 pass and the blue class is the baseline (follows)", only(c6[("s2_e15", "ind")], ["VA5c"]) and c6[("s2_e15", "ind")]["class_cloth"] == {"class": "indeterminate", "reason": "VA5c not passed"}
        and c6[("s2_e15", "ind")]["class_blue"] == base["class_blue"], c6[("s2_e15", "ind")]["class_cloth"])
    ckeys = [(l, "ind") for l in ("s0_e10", "s1_e10", "s1_e15", "s2_e10", "s2_e15", "s0_e15")]
    n3_by_hand = None
    z6 = np.load(os.path.join(scratch, "oat", "eval", "part_ind_only.npz"))
    meta6 = L.load_split(b6["data"], "ind_n3_test")
    a0_, ranges6 = A.load_a0(b6["a0"])
    g6 = L.pair_groups(meta6["actions"], meta6["x0"], "ind", ranges6["existing"], "A", commanded=meta6["commanded"])
    fin = lambda key, k: np.isfinite(z6[f"ind_n3/{key}"][:, k])
    kk_ = lambda o: np.arange(2, 13)
    both = lambda o: (fin(f"{o}x/real", slice(1, 12)) & fin(f"{o}y/real", slice(1, 12)) & fin(f"{o}x/real", slice(2, 13)) & fin(f"{o}y/real", slice(2, 13))
                      & (np.hypot(z6[f"ind_n3/{o}x/real"][:, 2:13] - z6[f"ind_n3/{o}x/real"][:, 1:12], z6[f"ind_n3/{o}y/real"][:, 2:13] - z6[f"ind_n3/{o}y/real"][:, 1:12]) > 0))
    enc = lambda o: (fin(f"{o}x/recon", slice(1, 12)) & fin(f"{o}y/recon", slice(1, 12)) & fin(f"{o}x/recon", slice(2, 13)) & fin(f"{o}y/recon", slice(2, 13)))
    n3_cloth = int((g6["c_out"] & both("c") & enc("c")).sum())
    n3_blue = int((g6["b_out"] & both("b") & enc("b")).sum())
    chk("keep counts (3) of a run-checkpoint with Enc->Dec centres missing (4 % blue, 2 % cloth of the frames of part_ind_only): (3) of the M-out pairs (Real centres present, |X| > 0, Enc->Dec centres present) equals a count by hand of the part's arrays (plain numpy on the npz), (3) < (2) there", c6[("s0_e15", "ind")]["keep_counts"]["cloth"]["out"]["n3_real_and_enc_dec"] == n3_cloth
        and c6[("s0_e15", "ind")]["keep_counts"]["blue"]["out"]["n3_real_and_enc_dec"] == n3_blue and n3_cloth < c6[("s0_e15", "ind")]["keep_counts"]["cloth"]["out"]["n2_real_centres"], {"cloth (3) by hand": n3_cloth, "blue (3) by hand": n3_blue})
    b7 = build(os.path.join(scratch, "oat_b"), behaviour=behaviour_oat, real_drop={("part_ind_a026", "b"): (0.0, 0.10)})
    r7, _ = run(b7, "oat_b")
    c7 = {(e["label"], e["size"]): e for e in r7["run_checkpoints"]}
    chk("VA1b alone (10 % of the Real blue centres of M-out frames missing in the reference part of ind): the blue class is not written (VA1b not passed), the cloth class of every label on ind is unchanged from the baseline run", not r7["checks"]["VA1b"]["existing/ind"]["pass"] and r7["checks"]["VA1c"]["existing/ind"]["pass"]
        and all(c7[(l, "ind")]["class_blue"] == {"class": None, "reason": "VA1b not passed"} and c7[(l, "ind")]["class_cloth"] == c6[(l, "ind")]["class_cloth"] for l in ("s0_e10", "s0_e15", "s1_e10", "s1_e15", "s2_e10", "s2_e15")),
        {l: (c7[(l, "ind")]["class_cloth"]["class"], c7[(l, "ind")]["class_blue"]["reason"]) for l in ("s0_e15", "s2_e15")})
    b8 = build(os.path.join(scratch, "oat_c"), behaviour=behaviour_oat, recon_scale={("part_ind_a026", "c"): 0.5})
    r8, _ = run(b8, "oat_c")
    c8 = {(e["label"], e["size"]): e for e in r8["run_checkpoints"]}
    chk("VA1c alone (Enc->Dec cloth centre at half the displacement in the reference part of ind): every cloth class on ind is indeterminate (VA1c not passed), VA1b passes and the blue classes are unchanged from the baseline run",
        not r8["checks"]["VA1c"]["existing/ind"]["pass"] and r8["checks"]["VA1b"]["existing/ind"]["pass"] and all(c8[(l, "ind")]["class_cloth"] == {"class": "indeterminate", "reason": "VA1c not passed"} and c8[(l, "ind")]["class_blue"] == c6[(l, "ind")]["class_blue"]
                                                                                                                  for l in ("s0_e10", "s0_e15", "s1_e10", "s1_e15", "s2_e10", "s2_e15")), {l: (c8[(l, "ind")]["class_cloth"], c8[(l, "ind")]["class_blue"]["class"]) for l in ("s0_e15", "s1_e10")})
    b9 = build(os.path.join(scratch, "oat_small"), behaviour=behaviour_oat, counts={("ind", 1.0): 100, ("ind", 3.0): 25, ("a125", 1.0): 100, ("a125", 3.0): 25})
    r9, _ = run(b9, "oat_small")
    c9 = {(e["label"], e["size"]): e for e in r9["run_checkpoints"]}
    chk("VA3c alone for the cloth class (only 25 episodes in the n3 split: fewer than 300 pairs in the slope): the cloth class is indeterminate (VA3c not passed) for the labels whose other cloth checks pass, VA1c, VA2, VA4 pass",
        all(c9[(l, "ind")]["VA3c"]["used_M_out_pairs_cloth"] < 300 and not c9[(l, "ind")]["VA3c"]["pass"] and c9[(l, "ind")]["class_cloth"] == {"class": "indeterminate", "reason": "VA3c not passed"} and c9[(l, "ind")]["VA1c"] and c9[(l, "ind")]["VA2"]["pass"] and c9[(l, "ind")]["VA4"]
            for l in ("s0_e10", "s0_e15", "s1_e10", "s1_e15", "s2_e10")), {l: c9[(l, "ind")]["VA3c"]["used_M_out_pairs_cloth"] for l in ("s0_e15", "s1_e15")})
    # ---- pairs with the centres present and |X| = 0 (design 7.2, added 2026-11-12 20:54:45 UTC): left out of (2)-(4), counted apart, not "dropped"
    b12 = build(os.path.join(scratch, "zerox"), behaviour=allfol, zero_x={("part_ind_only", "b"): 0.05, ("part_ind_only", "c"): 0.03})
    r12, _ = run(b12, "zerox")
    c12 = {(e["label"], e["size"]): e for e in r12["run_checkpoints"]}
    z12 = np.load(os.path.join(scratch, "zerox", "eval", "part_ind_only.npz"))
    meta12 = L.load_split(b12["data"], "ind_n3_test")
    a0_12, ranges12 = A.load_a0(b12["a0"])
    g12 = L.pair_groups(meta12["actions"], meta12["x0"], "ind", ranges12["existing"], "A", commanded=meta12["commanded"])
    def hand12(o, grp):
        xs, ys = z12[f"ind_n3/{o}x/real"], z12[f"ind_n3/{o}y/real"]
        pres = np.isfinite(xs[:, 1:12]) & np.isfinite(ys[:, 1:12]) & np.isfinite(xs[:, 2:13]) & np.isfinite(ys[:, 2:13])
        zero = np.hypot(xs[:, 2:13] - xs[:, 1:12], ys[:, 2:13] - ys[:, 1:12]) == 0
        gm = g12[f"{'b' if o == 'b' else 'c'}_{grp}"]
        return int((gm & pres & ~zero).sum()), int((gm & pres & zero).sum())
    k12 = c12[("s0_e15", "ind")]["keep_counts"]
    h_b, h_c = hand12("b", "out"), hand12("c", "out")
    chk("pairs with the centres present and |X| = 0 (5 % of the blue and 3 % of the cloth pairs of part_ind_only): (2) = (4) = the pairs with |X| > 0 and the pairs with |X| = 0 are in n2_excluded_zero_x and n4_present_with_zero_x (counts by hand), the remaining fraction is exactly 1, "
        "no blue pair is dropped (the E1 ratio is not defined and says so) and VA5b (b) is vacuous",
        h_b[1] > 0 and h_c[1] > 0 and k12["blue"]["out"]["n2_real_centres"] == k12["blue"]["out"]["n4_in_the_slope"] == h_b[0] and k12["cloth"]["out"]["n2_real_centres"] == k12["cloth"]["out"]["n4_in_the_slope"] == h_c[0]
        and k12["blue"]["out"]["n2_excluded_zero_x"] == k12["blue"]["out"]["n4_present_with_zero_x"] == h_b[1] and k12["cloth"]["out"]["n2_excluded_zero_x"] == k12["cloth"]["out"]["n4_present_with_zero_x"] == h_c[1]
        and close(k12["blue"]["out"]["remaining_fraction"], 1.0) and close(k12["cloth"]["in"]["remaining_fraction"], 1.0) and c12[("s0_e15", "ind")]["dropped_blue_pairs"]["dropped_pairs"] == 0
        and c12[("s0_e15", "ind")]["dropped_blue_pairs"]["E1_ratio_note"] is not None and c12[("s0_e15", "ind")]["VA5b"]["vacuous_no_dropped_pair"] and c12[("s0_e15", "ind")]["class_cloth"]["class"] == "follows",
        {"blue M-out (2) = (4), |X| = 0": h_b, "cloth M-out (2) = (4), |X| = 0": h_c, "dropped": c12[("s0_e15", "ind")]["dropped_blue_pairs"]["dropped_pairs"]})
    # ---- the field of mid4 seeds 0 and 3: the checkpoints and the VB1 result of test B
    fake_b = os.path.join(scratch, "b.json")
    json.dump({"vb1": {"mid4_s0_e15": {"pass": False}, "mid4_s0_e14": {"pass": True}}}, open(fake_b, "w"))
    r10, _ = run(b, "mixed_b", b_json=fake_b)
    s03 = r10["seed03_b"]
    chk("seed03_b names the checkpoint of every run-checkpoint (model name, epoch, path, bytes, sha256 from the part's meta) and carries the VB1 result of test B (path, sha256, the vb1 field)", len(s03["run_checkpoints"]) == 8 and all(e["checkpoint"] and e["checkpoint"]["sha256"] == "synthetic" and e["checkpoint"]["model"][1] == e["epoch"] for e in s03["run_checkpoints"])
        and s03["vb1_from_b_json"]["vb1"] == {"mid4_s0_e15": {"pass": False}, "mid4_s0_e14": {"pass": True}} and len(s03["vb1_from_b_json"]["sha256"]) == 64 and r10["inputs"]["parts"][0]["checkpoints"] is not None)
    print(f"selftest: {'all pass' if not bad else 'FAILED: ' + ', '.join(bad)}  (scratch {scratch})")
    if not keep and not bad:
        shutil.rmtree(scratch, ignore_errors=True)
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(selftest(keep=True))
