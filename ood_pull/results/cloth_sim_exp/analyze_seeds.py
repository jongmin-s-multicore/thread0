"""Tables with three runs per configuration (cloth-size experiment): eval_all_seeds.npz = eval_all.npz + eval_seeds.npz.

Configurations and runs (labels in the npz):
  ind only            s0, s1, s2
  ind + a026          a026 (seed 0), a026_s1, a026_s2
  ind + a248          a248, a248_s1, a248_s2
  ind + a026 + a248   a026a248, a026a248_s1, a026a248_s2
Seed k of every configuration starts from the same initial weights (seed 0 of the mixed runs = s0, and so on).
Metrics as analyze.py: size ratio (predicted / Real cloth pixels, rollout steps 1-12; one step steps 2-12), pooled retention,
r(5), one-step retention, M-MSE, one-step latent MSE / copy, and the pull toward the neighbouring trained sizes
(ln(pred / Real) / ln(px of the trained size / px of this size); 0 = real size kept, 1 = drawn at the trained size).
For every configuration and size: the three run values, their mean, and the configuration mean minus the ind-only mean with a
95 % bootstrap interval over episodes (the same draws for all runs). "separated" means that the three runs of the
configuration all lie on one side of the three ind-only runs; "same-seed" counts how many of the three seed pairs
(configuration seed k vs ind only seed k) differ in the same direction as the means.

usage: python3 -I analyze_seeds.py <eval_all_seeds.npz> <out dir> [<runs dir>]   ->  results_seeds.json, tables_seeds.md
"""
import json, os, sys, glob
import numpy as np

SIZES = ["a026", "a040", "a060", "a080", "ind", "a125", "a160", "a200", "a248"]
AREA = {"a026": 0.26, "a040": 0.40, "a060": 0.60, "a080": 0.80, "ind": 1.00, "a125": 1.25, "a160": 1.60, "a200": 2.00, "a248": 2.48}
CONF = {"ctrl": ["s0", "s1", "s2"], "a026": ["a026", "a026_s1", "a026_s2"], "a248": ["a248", "a248_s1", "a248_s2"],
        "a026a248": ["a026a248", "a026a248_s1", "a026a248_s2"]}
NAME = {"ctrl": "ind only", "a026": "ind + a026", "a248": "ind + a248", "a026a248": "ind + a026 + a248"}
TRAINED = {"ctrl": ["ind"], "a026": ["a026", "ind"], "a248": ["ind", "a248"], "a026a248": ["a026", "ind", "a248"]}
B = 2000


def gmean(a, idx):
    with np.errstate(all="ignore"):
        return np.nanmean(a[idx], -2)


def main():
    z = np.load(sys.argv[1])
    out_dir = sys.argv[2]
    runs_dir = sys.argv[3] if len(sys.argv) > 3 else None
    meta = json.loads(str(z["meta"]))
    have = set(meta["models"])
    conf = {c: [m for m in ms if m in have] for c, ms in CONF.items()}
    conf = {c: ms for c, ms in conf.items() if ms}
    runs = [m for ms in conf.values() for m in ms]
    sizes = [s for s in SIZES if f"{s}/kf" in z.files]
    rng = np.random.default_rng(0)
    arr = lambda s, k: z[f"{s}/{k}"].astype(float)
    ni = len(z["ind/kf"])
    real_sum = {s: np.nanmean(arr(s, "px/real"), 0)[1:13].sum() for s in sizes}
    R = {"meta": meta, "configs": conf, "sizes": sizes, "area": AREA, "names": NAME, "trained": TRAINED, "per_size": {}, "curves": {}}

    for s in sizes:
        ns = len(z[f"{s}/kf"])
        i_s = np.concatenate([np.arange(ns)[None], rng.integers(0, ns, (B, ns))])  # draw 0 = the point estimate
        i_i = np.concatenate([np.arange(ni)[None], rng.integers(0, ni, (B, ni))])
        T = gmean(arr(s, "px/real"), i_s)
        Rs = gmean(arr(s, "px/recon"), i_s)
        Ri = gmean(arr("ind", "px/recon"), i_i) if s != "ind" else None
        vals = {}
        for m in runs:
            G = {k: gmean(arr(s, f"{k}/{m}"), i_s) for k in ("px", "ahead1", "ahead5")}
            with np.errstate(all="ignore"):
                v = {"size_ratio": G["px"][:, 1:13].sum(-1) / T[:, 1:13].sum(-1), "size_ratio_1": G["ahead1"][:, 2:13].sum(-1) / T[:, 2:13].sum(-1),
                     "mmse": 1e3 * np.nanmean(arr(s, f"mmse/{m}")[:, 1:13], 1)[i_s].mean(-1),
                     "z1_rel": (np.nanmean(arr(s, f"z1/{m}")[:, 1:13], 1) / np.nanmean(arr(s, "z1/copy")[:, 1:13], 1))[i_s].mean(-1)}
                if Ri is not None:
                    I = {k: gmean(arr("ind", f"{k}/{m}"), i_i) for k in ("px", "ahead1")}
                    dr = Rs - Ri
                    v["r5"] = (G["px"][:, 5] - I["px"][:, 5]) / dr[:, 5]
                    v["r_pool"] = (G["px"][:, 1:13] - I["px"][:, 1:13]).sum(-1) / dr[:, 1:13].sum(-1)
                    v["one_step"] = (G["ahead1"][:, 2:13] - I["ahead1"][:, 2:13]).sum(-1) / dr[:, 2:13].sum(-1)
            vals[m] = v
        P = R["per_size"][s] = {"recon_size_ratio": float(Rs[0, 1:13].sum() / T[0, 1:13].sum()), "configs": {}}
        for c, ms in conf.items():
            row = {}
            for k in vals[ms[0]]:
                runs_k = np.stack([vals[m][k] for m in ms])  # (runs, B + 1)
                row[k] = {"runs": [float(x) for x in runs_k[:, 0]], "mean": float(runs_k[:, 0].mean())}
                if c != "ctrl" and "ctrl" in conf:
                    ctrl_k = np.stack([vals[m][k] for m in conf["ctrl"]])
                    d = runs_k.mean(0) - ctrl_k.mean(0)
                    row[k]["minus_ctrl"] = {"mean": float(d[0]), "ci": [float(x) for x in np.nanpercentile(d[1:], [2.5, 97.5])]}
                    lo_c, hi_c = ctrl_k[:, 0].min(), ctrl_k[:, 0].max()
                    row[k]["separated"] = bool(runs_k[:, 0].min() > hi_c or runs_k[:, 0].max() < lo_c)
                    pair = [np.sign(vals[m][k][0] - vals[cm][k][0]) for m, cm in zip(ms, conf["ctrl"])]
                    row[k]["same_seed_same_sign"] = int(sum(p == np.sign(d[0]) for p in pair))
            # pull toward the neighbouring trained sizes
            if s not in TRAINED[c]:
                pulls = {}
                lo = [t for t in TRAINED[c] if AREA[t] < AREA[s]]
                hi = [t for t in TRAINED[c] if AREA[t] > AREA[s]]
                for side, cand in (("down", lo), ("up", hi)):
                    if cand:
                        t = max(cand, key=lambda t: AREA[t]) if side == "down" else min(cand, key=lambda t: AREA[t])
                        ref = real_sum[t] / real_sum[s]
                        pulls[t] = [float(np.log(r) / np.log(ref)) for r in row["size_ratio"]["runs"]]
                row["pull"] = pulls
            P["configs"][c] = row
        R["curves"][s] = {"real": [float(x) for x in np.nanmean(arr(s, "px/real"), 0)], "recon": [float(x) for x in np.nanmean(arr(s, "px/recon"), 0)]}
        R["curves"][s].update({m: [float(x) for x in np.nanmean(arr(s, f"px/{m}"), 0)] for m in runs})
    if runs_dir:
        R["train_logs"] = {os.path.relpath(f, runs_dir): [json.loads(l) for l in open(f) if l.strip()]
                           for f in sorted(glob.glob(os.path.join(runs_dir, "*", "out", "*.jsonl")))}
    json.dump(R, open(os.path.join(out_dir, "results_seeds.json"), "w"), indent=1)
    write_tables(R, os.path.join(out_dir, "tables_seeds.md"))


def write_tables(R, path):
    sizes, conf, P = R["sizes"], R["configs"], R["per_size"]
    head = "| configuration | " + " | ".join(f"{R['area'][s]:g}" for s in sizes) + " |"
    sep = "|---|" + "---:|" * len(sizes)
    L = ["Three runs per configuration (seeds 0, 1, 2; seed k of every configuration starts from the same weights). Columns are the test sizes "
         "(area / ind). `*` marks a size in the configuration's training data. 100 test episodes per size.", ""]

    def cell(c, s, k, f):
        r = P[s]["configs"].get(c, {}).get(k)
        if r is None:
            return "–"
        star = "*" if s in TRAINED[c] else ""
        return f"{f(r['mean'])}{star} ({', '.join(f(x) for x in r['runs'])})"
    f2, f1 = (lambda x: f"{x:.2f}"), (lambda x: f"{x:.1f}")
    for key, title, f in (("size_ratio", "Predicted / Real cloth pixels, rollout steps 1-12: mean (three runs)", f2),
                          ("size_ratio_1", "Predicted / Real cloth pixels, one step (steps 2-12)", f2),
                          ("r_pool", "Retention pooled over rollout steps 1-12", f2), ("r5", "Retention r(5), rollout", f2),
                          ("one_step", "Retention, one step (pooled over steps 2-12)", f2),
                          ("mmse", "Rollout M-MSE (x1e-3)", f1), ("z1_rel", "One-step latent MSE / copy", f2)):
        L += [f"### {title}", "", head, sep]
        for c in conf:
            L.append(f"| {NAME[c]} | " + " | ".join(cell(c, s, key, f) for s in sizes) + " |")
        L.append("")
        if key in ("size_ratio", "r_pool", "one_step", "mmse", "z1_rel", "size_ratio_1"):
            L += [f"#### {title}: configuration mean minus ind-only mean [95 % bootstrap over episodes]; S = all three runs on one side of the three "
                  "ind-only runs; k/3 = same-seed pairs with the same sign", "", head, sep]
            for c in conf:
                if c == "ctrl":
                    continue
                cells = []
                for s in sizes:
                    r = P[s]["configs"][c].get(key)
                    if r is None or "minus_ctrl" not in r or np.isnan(r["minus_ctrl"]["mean"]):
                        cells.append("–")
                        continue
                    d = r["minus_ctrl"]
                    sg = lambda x: ("+" if x >= 0 else "−") + f(abs(x))
                    cells.append(f"{sg(d['mean'])} [{sg(d['ci'][0])}, {sg(d['ci'][1])}]{' S' if r['separated'] else ''} {r['same_seed_same_sign']}/3")
                L.append(f"| {NAME[c]} | " + " | ".join(cells) + " |")
            L.append("")
    L += ["### Pull toward the neighbouring trained size (rollout; 0 = real size kept, 1 = drawn at that trained size), three runs", "", head, sep]
    for c in conf:
        cells = []
        for s in sizes:
            pl = P[s]["configs"][c].get("pull")
            if not pl:
                cells.append("trained")
                continue
            cells.append("; ".join(f"{t}: {', '.join(f'{x:+.2f}' for x in v)}" for t, v in pl.items()))
        L.append(f"| {NAME[c]} | " + " | ".join(cells) + " |")
    L.append("")
    open(path, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
