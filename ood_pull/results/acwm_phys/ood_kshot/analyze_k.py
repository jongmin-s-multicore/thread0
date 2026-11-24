"""curves.py 의 npz 에서 smaller 를 k 개 섞었을 때 smaller 의 정확도가 얼마나 오르는지 표로 만든다 (Cloth Move, InD + larger 25 + smaller k).

모델 (encoder 와 decoder 는 모두 원래 모델의 것)
  k=0          large (seed 0), large_s1 (seed 1)   InD + larger 25
  k=1,2,4,8,16 kshot<k>                            InD + larger 25 + smaller k (번호가 작은 짝수부터: 00000, 00002, ...). kshot4_s1 은 k=4 를 seed 1 로 다시 학습한 것
  k=25         prev                                InD + larger 25 + smaller 25 (짝수 전부)
  참고         orig, ctrl (InD 만), small (InD + smaller 25, larger 없음)
평가 episode 는 모든 모델에게 학습에 없던 것이다: smaller 홀수 25 (주 평가), 부작용 확인용 larger 홀수 25 와 InD test 100.
k=0 의 large 를 기준으로 같은 episode 끼리 짝지어 비교하고, episode 를 다시 뽑는 bootstrap 으로 95 % 구간을 낸다 (마지막 프레임 px 10,000 회, retention 2,000 회).
retention r(k) 의 정의는 ../ood_small/analyze.py 와 같다.

usage: python3 -I analyze_k.py <curves.npz> <out dir>   ->  kshot.json, tables.md
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "ood_large"))
import analyze as A  # last_and_late, ci, r_summary, eval_sets

B = 2000
KOF = {"large": 0, "large_s1": 0, "kshot1": 1, "kshot2": 2, "kshot4": 4, "kshot4_s1": 4, "kshot8": 8, "kshot16": 16, "kshot16_s1": 16, "kshot25": 25, "prev": 25}
REFS = ["orig", "ctrl", "small"]
LABEL = {"orig": "InD only (train.py, fp32)", "ctrl": "InD only (bf16)", "small": "InD + smaller 25 (no larger)",
         "large": "k=0", "large_s1": "k=0, seed 1"}
LABEL.update({f"kshot{k}": f"k={k}" for k in (1, 2, 4, 8, 16)})
LABEL["kshot4_s1"] = "k=4, seed 1"
LABEL["kshot16_s1"] = "k=16, seed 1"
LABEL["kshot25"] = "k=25"
LABEL["prev"] = "k=25, Colab run (prev)"
METRICS = ("r5", "r12", "one_step", "f25")


def main():
    z = np.load(sys.argv[1])
    out_dir = sys.argv[2]
    rng = np.random.default_rng(0)
    models = [m for m in list(KOF) + REFS if f"ood_test/px/{m}" in z.files]
    sets = A.eval_sets(z)
    S = {"smaller": sets["OoD smaller, odd 25"], "larger": sets["OoD larger, odd 25"]}
    ind_idx = sets["InD"][1]
    rec = (z["ood_test/px/recon"], z["ind_test/px/recon"])

    def arrays(m):
        g = {"rollout": z[f"ood_test/px/{m}"], "ahead1": z[f"ood_test/ahead1/{m}"], "ahead5": z[f"ood_test/ahead5/{m}"]}
        i = {"rollout": z[f"ind_test/px/{m}"], "ahead1": z[f"ind_test/ahead1/{m}"], "ahead5": z[f"ind_test/ahead5/{m}"]}
        return g, i
    AR = {m: arrays(m) for m in models}

    # retention: point values and paired bootstrap draws (the same resampled episodes for every model)
    point = {s: {m: A.r_summary(AR[m], S[s][1], ind_idx, rec) for m in models} for s in S}
    draws = {s: {m: {k: [] for k in METRICS} for m in models} for s in S}
    for _ in range(B):
        i_s = rng.integers(0, len(ind_idx), len(ind_idx))
        for s in S:
            gi = S[s][1]
            g_s = rng.integers(0, len(gi), len(gi))
            for m in models:
                r = A.r_summary(AR[m], gi[g_s], ind_idx[i_s], rec)
                for k in METRICS:
                    draws[s][m][k].append(r[k])
    pct = lambda v: [float(x) for x in np.nanpercentile(np.array(v), [2.5, 97.5])]

    res = {"order": models, "baseline": "large", "models": {}, "real": {}, "diff_vs_k0": {}, "curves_px_by_model_step": {}}
    per = {}  # per-episode arrays
    for s, (sp, idx) in list(S.items()) + [("ind", ("ind_test", ind_idx))]:
        kf = z[f"{sp}/kf"][idx]
        real_last, real_late = A.last_and_late(z[f"{sp}/px/real"][idx], kf)
        rec_last, _ = A.last_and_late(z[f"{sp}/px/recon"][idx], kf)
        res["real"][s] = {"n": int(len(idx)), "last": float(real_last.mean()), "late": float(real_late.mean()), "recon_last": float(rec_last.mean())}
        res["curves_px_by_model_step"][s] = {k: [float(x) for x in np.nanmean(z[f"{sp}/px/{k}"][idx], axis=0)] for k in ["real", "recon"] + models}
        for m in models:
            last, late = A.last_and_late(z[f"{sp}/px/{m}"][idx], kf)
            R = res["models"].setdefault(m, {"k": KOF.get(m), "label": LABEL[m]}).setdefault(s, {})
            R.update(last=float(last.mean()), last_ci=A.ci(last, rng), last_pct=float(100 * last.mean() / real_last.mean()),
                     late_pct=float(100 * late.mean() / real_late.mean()), iou_last=float(np.nanmean(z[f"{sp}/iou/{m}"][idx][np.arange(len(idx)), kf - 1])))
            if f"{sp}/mse/{m}" in z.files:
                mse, mmse = np.nanmean(z[f"{sp}/mse/{m}"][idx], axis=1), np.nanmean(z[f"{sp}/mmse/{m}"][idx], axis=1)
                R.update(mse_x1e3=float(mse.mean() * 1e3), mmse_x1e3=float(mmse.mean() * 1e3))
                per[(s, m, "mmse")] = mmse
            per[(s, m, "last")] = last
            if s in S:
                R.update({k: float(point[s][m][k]) for k in METRICS})
                R.update({k + "_ci": pct(draws[s][m][k]) for k in METRICS})
    for s in S:
        for m in models:
            if m == "large":
                continue
            D = res["diff_vs_k0"].setdefault(m, {}).setdefault(s, {})
            d = per[(s, m, "last")] - per[(s, "large", "last")]
            D["last"] = {"mean": float(d.mean()), "ci": A.ci(d, rng)}
            for k in METRICS:
                dd = np.array(draws[s][m][k]) - np.array(draws[s]["large"][k])
                D[k] = {"mean": float(point[s][m][k] - point[s]["large"][k]), "ci": pct(dd)}
            if (s, m, "mmse") in per:
                dm = (per[(s, m, "mmse")] - per[(s, "large", "mmse")]) * 1e3
                D["mmse_x1e3"] = {"mean": float(dm.mean()), "ci": A.ci(dm, rng)}
    json.dump(res, open(os.path.join(out_dir, "kshot.json"), "w"), indent=1)

    # ---------------- markdown
    f0 = lambda x: f"{x:,.0f}"
    sg = lambda d, nd=2: f"{d['mean']:+.{nd}f} [{d['ci'][0]:+.{nd}f}, {d['ci'][1]:+.{nd}f}]"
    order = [m for m in ["orig", "ctrl", "small", "large", "large_s1", "kshot1", "kshot2", "kshot4", "kshot4_s1", "kshot8", "kshot16", "kshot16_s1", "kshot25", "prev"] if m in models]
    L = ["### Smaller (OoD, odd 25, never trained on by any model): last-frame cloth pixels and retention, rollout", "",
         "| Model | smaller in training | last-frame px [95 % CI] (% of Real) | r(5) | r(12) | one step | 25 frames | MSE | M-MSE |", "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    r0 = res["real"]["smaller"]
    L.append(f"| Real | | {f0(r0['last'])} | | | | | | |")
    L.append(f"| Enc→Dec | | {f0(r0['recon_last'])} ({100 * r0['recon_last'] / r0['last']:.0f} %) | | | | | | |")
    for m in order:
        R = res["models"][m]["smaller"]
        kk = {"orig": "0", "ctrl": "0", "small": "25"}.get(m, str(KOF.get(m)))
        L.append(f"| {LABEL[m]} | {kk} | {f0(R['last'])} [{f0(R['last_ci'][0])}, {f0(R['last_ci'][1])}] ({R['last_pct']:.0f} %) | {R['r5']:.2f} [{R['r5_ci'][0]:.2f}, {R['r5_ci'][1]:.2f}] | "
                 f"{R['r12']:.2f} | {R['one_step']:.2f} | {R['f25']:.2f} | {R['mse_x1e3']:.2f} | {R['mmse_x1e3']:.1f} |")
    L += ["", "### Smaller: difference from k=0 (large, seed 0), paired over episodes, 95 % bootstrap interval", "",
          "| Model | last-frame px | r(5) | r(12) | one step | 25 frames | M-MSE (x1e-3) |", "|---|---:|---:|---:|---:|---:|---:|"]
    for m in [m for m in order if m != "large"]:
        D = res["diff_vs_k0"][m]["smaller"]
        L.append(f"| {LABEL[m]} | {D['last']['mean']:+,.0f} [{D['last']['ci'][0]:+,.0f}, {D['last']['ci'][1]:+,.0f}] | {sg(D['r5'])} | {sg(D['r12'])} | {sg(D['one_step'])} | {sg(D['f25'])} | "
                 + (f"{D['mmse_x1e3']['mean']:+.2f} [{D['mmse_x1e3']['ci'][0]:+.2f}, {D['mmse_x1e3']['ci'][1]:+.2f}]" if "mmse_x1e3" in D else "–") + " |")
    L += ["", "### Side effects: larger (odd 25) and InD (test 100)", "",
          "| Model | larger last-frame px (% of Real) | larger r(5) | larger one step | InD last-frame px (% of Real) | InD MSE | InD M-MSE |", "|---|---|---:|---:|---|---:|---:|"]
    rl, ri = res["real"]["larger"], res["real"]["ind"]
    L.append(f"| Real | {f0(rl['last'])} | | | {f0(ri['last'])} | | |")
    for m in order:
        Rl, Ri = res["models"][m]["larger"], res["models"][m]["ind"]
        L.append(f"| {LABEL[m]} | {f0(Rl['last'])} ({Rl['last_pct']:.0f} %) | {Rl['r5']:.2f} | {Rl['one_step']:.2f} | {f0(Ri['last'])} ({Ri['last_pct']:.0f} %) | {Ri['mse_x1e3']:.2f} | {Ri['mmse_x1e3']:.1f} |")
    open(os.path.join(out_dir, "tables.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
