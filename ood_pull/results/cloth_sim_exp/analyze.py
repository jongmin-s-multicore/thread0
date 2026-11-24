"""Tables from cloth_size_eval.py (thread0 repro/eval): cloth-size experiment on cloth_sim, nine test sizes x six predictors.

Models (all share the DINOv2 encoder and the decoder trained on ind frames; 61,875 optimizer steps each):
  s0, s1, s2   ind_train only, seeds 0, 1, 2 (s0 is the predictor of the base model train_cloth_sim_h1f5)
  a026         ind_train + a026_train (2,000)
  a248         ind_train + a248_train (2,000)
  a026a248     ind_train + a026_train even 1,000 + a248_train even 1,000
Every test episode (100 per size) is new to every model. Metrics per size (model step k = 5 frames, 13 steps):
  last        cloth pixels of the last rollout frame (224x224), mean over episodes; also as % of Real
  r5, r12     retention of the size difference to ind in the rollout: (mean pred_size(k) - mean pred_ind(k)) / (same for Enc->Dec),
              the definition of results/predparam and results/acwm_phys/ood_small (1 = kept, 0 = drawn at the ind size); not defined for ind
  r_pool      the same ratio with numerator and denominator summed over k = 1..12 before dividing (stable when the size difference
              to ind is small at single steps, as for 1.25 and 1.60)
  one_step    pooled ratio for frames predicted from the real frame one step earlier, k = 2..12 (k = 1 starts from frame 0, which is
              rendered brighter)
  f25         pooled ratio for frames predicted from the real frame five steps (25 frames) earlier, k = 5..12
  size_ratio  predicted / Real cloth pixels, both summed over k = 1..12 of the rollout (1 = Real; defined for ind too);
              size_ratio_1 the same for the one-step predictions (k = 2..12)
  mmse, mse   motion-masked and plain pixel MSE of the rollout (240x240, [0, 1]), mean over k = 1..12, x1e3
  z1          latent MSE of the one-step prediction against the encoder tokens of the real frame, mean over k = 1..12 (no decoder)
  zr12        latent MSE of the rollout at the last step
  iou_last    cloth-mask IoU of the last rollout frame against Real
Differences: each model minus the mean of the three ind-only runs and minus s0 (same seed, so the same initial weights), and the
ind-only runs against each other (run-to-run spread),
paired over the same episodes, 95 % bootstrap intervals (10,000 draws for episode means, 2,000 for the ratios, which also redraw
the ind episodes).

usage: python3 -I analyze.py <eval.npz> <out dir> [<runs dir>]   ->  results.json, tables.md
"""
import json, os, sys, glob
import numpy as np

SIZES = ["a026", "a040", "a060", "a080", "ind", "a125", "a160", "a200", "a248"]
AREA = {"a026": 0.26, "a040": 0.40, "a060": 0.60, "a080": 0.80, "ind": 1.00, "a125": 1.25, "a160": 1.60, "a200": 2.00, "a248": 2.48}
CTRL = ["s0", "s1", "s2"]
MIX = ["a026", "a248", "a026a248"]
NAME = {"s0": "ind only, seed 0", "s1": "ind only, seed 1", "s2": "ind only, seed 2", "ctrl": "ind only (mean of 3)",
        "a026": "ind + a026", "a248": "ind + a248", "a026a248": "ind + a026 + a248"}
TRAINED = {"s0": ["ind"], "s1": ["ind"], "s2": ["ind"], "a026": ["ind", "a026"], "a248": ["ind", "a248"], "a026a248": ["ind", "a026", "a248"]}
B_MEAN, B_RATIO = 10000, 2000


def ratio_k(pred_s, pred_i, rec_s, rec_i):
    """retention at every step: arrays (..., n, K) -> (..., K)"""
    with np.errstate(all="ignore"):
        return (np.nanmean(pred_s, -2) - np.nanmean(pred_i, -2)) / (np.nanmean(rec_s, -2) - np.nanmean(rec_i, -2))


def gmean(a, idx):
    """group mean over episodes at every step: a (n, K), idx (..., n) -> (..., K)"""
    with np.errstate(all="ignore"):
        return np.nanmean(a[idx], -2)


def summaries(G, I, Rs, Ri, Ts):
    """G, I: {kind: (..., K)} group means of one model on the size and on ind (None for ind itself); Rs, Ri: Enc->Dec group means;
    Ts: Real group means of the size. -> dict of (...) arrays. Pooled ratios sum numerator and denominator over the steps first."""
    with np.errstate(all="ignore"):
        out = {"size_ratio": G["px"][..., 1:13].sum(-1) / Ts[..., 1:13].sum(-1),
               "size_ratio_1": G["ahead1"][..., 2:13].sum(-1) / Ts[..., 2:13].sum(-1)}
        if I is not None:
            dr = Rs - Ri
            out.update(r5=(G["px"][..., 5] - I["px"][..., 5]) / dr[..., 5], r12=(G["px"][..., 12] - I["px"][..., 12]) / dr[..., 12],
                       r_pool=(G["px"][..., 1:13] - I["px"][..., 1:13]).sum(-1) / dr[..., 1:13].sum(-1),
                       one_step=(G["ahead1"][..., 2:13] - I["ahead1"][..., 2:13]).sum(-1) / dr[..., 2:13].sum(-1),
                       f25=(G["ahead5"][..., 5:13] - I["ahead5"][..., 5:13]).sum(-1) / dr[..., 5:13].sum(-1))
    return out


def main():
    z = np.load(sys.argv[1])
    out_dir = sys.argv[2]
    runs = sys.argv[3] if len(sys.argv) > 3 else None
    meta = json.loads(str(z["meta"]))
    models = [m for m in CTRL + MIX if m in meta["models"]]
    ctrl = [m for m in CTRL if m in models]
    sizes = [s for s in SIZES if f"{s}/kf" in z.files]
    rng = np.random.default_rng(0)
    R = {"meta": meta, "models": models, "sizes": sizes, "area": AREA, "per_size": {}, "curves": {}, "diff": {}, "spread": {}}

    def arr(s, key):
        return z[f"{s}/{key}"].astype(float)

    # ---------------- per-episode scalars
    def scalars(s, m):
        n = len(z[f"{s}/kf"])
        last = arr(s, f"px/{m}")[np.arange(n), z[f"{s}/kf"] - 1]
        iou = arr(s, f"iou/{m}")[np.arange(n), z[f"{s}/kf"] - 1] if f"{s}/iou/{m}" in z.files else np.full(n, np.nan)
        d = {"last": last, "iou_last": iou}
        if m not in ("real", "recon"):
            with np.errstate(all="ignore"):
                d.update(mmse=1e3 * np.nanmean(arr(s, f"mmse/{m}")[:, 1:13], 1), mse=1e3 * np.nanmean(arr(s, f"mse/{m}")[:, 1:13], 1),
                         z1=np.nanmean(arr(s, f"z1/{m}")[:, 1:13], 1), zr12=arr(s, f"zr/{m}")[:, 12])
        return d
    S = {s: {m: scalars(s, m) for m in ["real", "recon"] + models} for s in sizes}
    for s in sizes:  # one-step latent MSE relative to copying the previous frame's tokens (same copy error for every model)
        if f"{s}/z1/copy" in z.files:
            copy = np.nanmean(arr(s, "z1/copy")[:, 1:13], 1)
            S[s]["copy"] = {"z1": copy}
            for m in models:
                S[s][m]["z1_rel"] = S[s][m]["z1"] / copy
    for s in sizes:  # the mean of the ind-only runs, per episode
        S[s]["ctrl"] = {k: np.mean([S[s][m][k] for m in ctrl], 0) for k in S[s][ctrl[0]]}

    def boot_mean(v):
        i = rng.integers(0, len(v), (B_MEAN, len(v)))
        return [float(x) for x in np.percentile(np.nanmean(v[i], 1), [2.5, 97.5])]

    for s in sizes:
        P = R["per_size"][s] = {}
        real_last = S[s]["real"]["last"]
        if "copy" in S[s]:
            P["copy"] = {"z1": float(np.nanmean(S[s]["copy"]["z1"]))}
        for m in ["real", "recon", "ctrl"] + models:
            row = {}
            for k, v in S[s][m].items():
                row[k] = float(np.nanmean(v))
            row["last_ci"] = boot_mean(S[s][m]["last"])
            if m != "real":
                row["last_pct_real"] = 100 * row["last"] / float(real_last.mean())
            P[m] = row
        R["curves"][s] = {m: [float(x) for x in np.nanmean(arr(s, f"px/{m}"), 0)] for m in ["real", "recon"] + models}
        R["curves"][s].update({f"ahead1/{m}": [float(x) for x in np.nanmean(arr(s, f"ahead1/{m}"), 0)] for m in models})
        # paired differences of the episode scalars
        D = R["diff"][s] = {}
        pairs = [(m, "ctrl") for m in MIX if m in models] + [(m, "s0") for m in MIX if m in models and "s0" in models] + \
                [(a, b) for i, a in enumerate(ctrl) for b in ctrl[i + 1:]]
        for a, b in pairs:
            D[f"{a}-{b}"] = {}
            for k in ("last", "mmse", "mse", "z1", "z1_rel", "zr12", "iou_last"):
                if k not in S[s][a]:
                    continue
                d = S[s][a][k] - S[s][b][k]
                D[f"{a}-{b}"][k] = {"mean": float(np.nanmean(d)), "ci": boot_mean(d)}

    # ---------------- size ratio and retention (ratios of group means; the bootstrap redraws the size episodes and the ind episodes)
    ni = len(z["ind/kf"]) if "ind" in sizes else 0
    kinds = ["px", "ahead1", "ahead5"]
    pairs_all = [(m, "ctrl") for m in MIX if m in models] + [(m, "s0") for m in MIX if m in models and "s0" in models] + \
                [(a, b) for i, a in enumerate(ctrl) for b in ctrl[i + 1:]]
    for s in sizes:
        ns = len(z[f"{s}/kf"])
        A = {m: {k: arr(s, f"{k}/{m}") for k in kinds} for m in models}
        Ai = {m: {k: arr("ind", f"{k}/{m}") for k in kinds} for m in models} if ni and s != "ind" else None
        rec_s, real_s = arr(s, "px/recon"), arr(s, "px/real")
        rec_i = arr("ind", "px/recon") if ni else None

        def r_all(i_s, i_i):
            """-> {model: dict of summaries}; i_s, i_i are index arrays (..., n)"""
            Rs, Ts = gmean(rec_s, i_s), gmean(real_s, i_s)
            Ri = gmean(rec_i, i_i) if Ai is not None else None
            res = {m: summaries({k: gmean(A[m][k], i_s) for k in kinds}, None if Ai is None else {k: gmean(Ai[m][k], i_i) for k in kinds}, Rs, Ri, Ts)
                   for m in models}
            res["ctrl"] = {k: np.mean([res[m][k] for m in ctrl], 0) for k in res[ctrl[0]]}
            with np.errstate(all="ignore"):
                res["recon"] = {"size_ratio": Rs[..., 1:13].sum(-1) / Ts[..., 1:13].sum(-1)}
            return res
        point = r_all(np.arange(ns), np.arange(ni))
        draws = r_all(rng.integers(0, ns, (B_RATIO, ns)), rng.integers(0, max(ni, 1), (B_RATIO, max(ni, 1))))
        for m in ["recon", "ctrl"] + models:
            for k, v in point[m].items():
                R["per_size"][s][m][k] = float(v)
                R["per_size"][s][m][k + "_ci"] = [float(x) for x in np.nanpercentile(draws[m][k], [2.5, 97.5])]
        for a, b in pairs_all:
            for k in point[a]:
                d = draws[a][k] - draws[b][k]
                R["diff"][s][f"{a}-{b}"][k] = {"mean": float(point[a][k] - point[b][k]), "ci": [float(x) for x in np.nanpercentile(d, [2.5, 97.5])]}
        if Ai is not None:
            R["per_size"][s]["recon"]["r_denominator_px_k5"] = float(np.nanmean(rec_s[:, 5]) - np.nanmean(rec_i[:, 5]))
            R["per_size"][s]["recon"]["r_denominator_px_k1_12"] = float(np.nanmean(rec_s[:, 1:13]) - np.nanmean(rec_i[:, 1:13]))
    # run-to-run spread: the largest |difference| between two ind-only runs, per size and metric
    for s in sizes:
        R["spread"][s] = {}
        for k in ("last", "mmse", "z1", "z1_rel", "size_ratio", "size_ratio_1", "r5", "r12", "r_pool", "one_step", "f25"):
            v = [abs(d[k]["mean"]) for p, d in R["diff"][s].items() if p.split("-")[0] in CTRL and k in d]
            if v:
                R["spread"][s][k] = float(max(v))

    # ---------------- training logs (validation losses)
    if runs:
        logs = {}
        for f in sorted(glob.glob(os.path.join(runs, "*", "out", "*.jsonl"))):
            job = f.split(os.sep)[-3]
            logs[job] = [json.loads(l) for l in open(f) if l.strip()]
        R["train_logs"] = logs
    json.dump(R, open(os.path.join(out_dir, "results.json"), "w"), indent=1)
    write_tables(R, os.path.join(out_dir, "tables.md"))


def write_tables(R, path):
    models, sizes = R["models"], R["sizes"]
    P, D = R["per_size"], R["diff"]
    cols = ["real", "recon"] + models
    head = lambda first: f"| {first} | " + " | ".join(f"{s} ({R['area'][s]:.2f})" for s in sizes) + " |"
    sep = "|---|" + "---:|" * len(sizes)
    L = []

    def mark(m, s):
        return "*" if s in TRAINED.get(m, []) else ""

    def table(title, key, fmt, rows, ci=False, pct=False):
        L.extend([f"### {title}", "", head("model"), sep])
        for m in rows:
            cells = []
            for s in sizes:
                v = P[s].get(m, {}).get(key)
                if v is None or (isinstance(v, float) and np.isnan(v)):
                    cells.append("–")
                    continue
                c = fmt(v) + mark(m, s)
                if pct and m not in ("real",):
                    c += f" ({P[s][m]['last_pct_real']:.0f} %)"
                if ci and f"{key}_ci" in P[s][m]:
                    lo, hi = P[s][m][f"{key}_ci"]
                    c += f" [{fmt(lo)}, {fmt(hi)}]"
                cells.append(c)
            L.append(f"| {NAME.get(m, {'real': 'Real', 'recon': 'Enc→Dec', 'copy': 'copy previous frame'}.get(m, m))} | " + " | ".join(cells) + " |")
        L.append("")
    f0, f2, f1 = (lambda x: f"{x:,.0f}"), (lambda x: f"{x:.2f}"), (lambda x: f"{x:.1f}")
    L += ["Columns are the test sizes (area ratio to ind). `*` marks a size that is in the model's training data. 100 test episodes per size.", ""]
    table("Cloth pixels in the last rollout frame (224x224), mean over episodes (% of Real)", "last", f0, cols, pct=True)
    table("Predicted / Real cloth pixels, rollout steps 1..12 (1 = Real), 95 % bootstrap interval", "size_ratio", f2, ["recon", "ctrl"] + models, ci=True)
    table("Predicted / Real cloth pixels, one-step predictions (steps 2..12)", "size_ratio_1", f2, ["ctrl"] + models, ci=True)
    table("Retention of the size difference to ind, rollout pooled over steps 1..12 (1 = kept, 0 = ind size)", "r_pool", f2, ["ctrl"] + models, ci=True)
    table("Retention r(5) of the size difference to ind, rollout (1 = kept, 0 = ind size), 95 % bootstrap interval", "r5", f2, ["ctrl"] + models, ci=True)
    table("Retention r(12), rollout", "r12", f2, ["ctrl"] + models)
    table("Retention, one step from the real frame (pooled over steps 2..12)", "one_step", f2, ["ctrl"] + models, ci=True)
    table("Retention, 25 frames from the real frame (pooled over steps 5..12)", "f25", f2, ["ctrl"] + models)
    table("Rollout M-MSE (x1e-3, 240x240, mean over steps 1..12)", "mmse", f1, models)
    table("Rollout MSE (x1e-3)", "mse", f2, models)
    table("One-step latent MSE against the encoder tokens of the real frame (mean over steps 1..12)", "z1", lambda x: f"{x:.3f}", ["copy"] + models)
    table("One-step latent MSE / copy of the previous frame (1 = no better than copying)", "z1_rel", lambda x: f"{x:.2f}", models)
    table("Cloth-mask IoU of the last rollout frame against Real", "iou_last", lambda x: f"{x:.2f}", ["recon"] + models)
    # differences
    for key, title, fmt in (("size_ratio", "predicted / Real cloth pixels (rollout)", f2), ("r_pool", "pooled rollout retention", f2), ("r5", "r(5)", f2),
                            ("one_step", "one-step retention", f2), ("last", "last-frame cloth pixels", f0),
                            ("mmse", "M-MSE (x1e-3)", f1), ("z1_rel", "one-step latent MSE / copy", f2)):
        L += [f"### Paired difference in {title}: model minus the mean of the three ind-only runs, model minus s0 (same initial weights), ind-only runs against each other (95 % bootstrap interval)", "",
              head("pair"), sep]
        pairs = [p for p in D[sizes[0]]] if sizes else []
        pairs = sorted({p for s in sizes for p in D[s]}, key=lambda p: (p.split("-")[1] != "ctrl", p.split("-")[1] != "s0", p))
        for p in pairs:
            cells = []
            for s in sizes:
                d = D[s].get(p, {}).get(key)
                if d is None or np.isnan(d["mean"]):
                    cells.append("–")
                else:
                    sgn = lambda x: ("+" if x >= 0 else "−") + fmt(abs(x))
                    cells.append(f"{sgn(d['mean'])} [{sgn(d['ci'][0])}, {sgn(d['ci'][1])}]")
            a, b = p.split("-")
            L.append(f"| {NAME.get(a, a)} − {NAME.get(b, b)} | " + " | ".join(cells) + " |")
        L.append("")
    open(path, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
