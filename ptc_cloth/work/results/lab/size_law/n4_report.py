"""n4_report.py: the tables (tables_n.md) and the figures of the second round of the size conservation law test (design 7, request N4; Coder 2026-11-24). tables(V) reads only the values dict of analyze_n3.py;
figures(V, P, out_dir) also reads the parts for the step curve of the fourth figure. Numbers and marks, no verdict sentences. Matplotlib only in figures().
Every cell with an interval is `value [lo, hi]` (the 95 % interval of 2,000 episode draws); a missing value is `–`.
"""
import os

import numpy as np

import n3_stats as S

GROUPS_ORDER = ["a020", "a015", "a010"]


def b3(b, nd=3):
    if not isinstance(b, dict) or b.get("value") is None:
        return "–"
    if b.get("lo") is None:
        return "%.*f" % (nd, b["value"])
    return "%.*f [%.*f, %.*f]" % (nd, b["value"], nd, b["lo"], nd, b["hi"])


def md(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def f3(x, nd=3):
    return "–" if x is None else "%.*f" % (nd, x)


def tables(V):
    L = ["# Tables: the size conservation law test, second round (n_values.json)", "",
         "Made by analyze_n3.py (script sha256 %s). Values with the 95 %% bootstrap interval of 2,000 episode draws (first round's definitions, n3_stats.py). Classes: kept / partial / clamped by u (1/3, 2/3); "
         "filled / partial / not_filled by e (0.10, 0.20); kept / not_kept for the explicit-state model by |u| <= 1/3. No verdict sentence is written here; the marks are arithmetic." % V["script_sha256"][:12], "",
         "## Checks", "", "```", str(V["checks"]), "```", ""]
    A = V["A"]
    L += ["## A and B: the ladder (all9-lr, new training; all9, constant learning rate: the first round's model)", ""]
    for arm in ("all9lr", "all9"):
        rows = []
        for cond in ("ln1", "ln3", "ln1s4", "lg1", "lg1s4"):
            for size, r in sorted(A[arm]["rows"].get(cond, {}).items(), key=lambda kv: (kv[1]["sgn"] < 0, kv[1]["d"] or 0)):
                c = A[arm]["classes"][cond][size]
                a = r["arm"]
                rows.append([cond, size, f3(r["d"]), b3(a.get("g_roll")), b3(a.get("u_edge")), c["u_edge"], b3(a.get("g_rel")), b3(a.get("u_rel")), c["u_rel"], b3(a.get("E1")) if "E1" in a else "–"])
        L += ["### %s" % arm, "", md(["cond", "size", "d", "g_roll", "u_edge", "class (u_edge)", "g_rel", "u_rel", "class (u_rel)", "E1"], rows), ""]
    vn = A["V-neg"]
    L += ["### V-neg (ind only, rollout u_edge from its own end 1.00 ×; pass = value > 1/3)", "", md(["size", "u_ind", "d (to ind)", "pass"], [[s, b3(v.get("u_ind")), f3(v.get("d_ind")), v.get("pass")] for s, v in vn.items()]), ""]
    fo = A["F_out"]
    rows = []
    for s, t in fo.items():
        rows.append([s, f3(t["g_roll"]["F_out_old"]), f3(t["g_roll"]["F_out_new"]), f3(t["g_roll"]["q_out"]), f3(t["g_rel"]["F_out_old"]), f3(t["g_rel"]["F_out_new"]), f3(t["g_rel"]["q_out"]), " / ".join(f3(v) for v in (t.get("u_edge_sd_per_seed_old") or {}).values()) or "–", " / ".join(f3(v) for v in (t.get("u_edge_sd_per_seed_new") or {}).values()) or "–",
                     f3(t.get("u_edge_sd_within_seed_old")), f3(t.get("u_edge_sd_within_seed_new"))])
    L += ["### F_out (mean |g(e + 1) - g(e)| over the neighbour epochs 26-30) and q_out = F_out(all9-lr) / F_out(all9); u_edge standard deviation inside a seed", "",
          md(["size", "F_out g all9", "F_out g all9-lr", "q_out g", "F_out g_rel all9", "F_out g_rel all9-lr", "q_out g_rel", "sd u_edge all9 (seed 1 / seed 2)", "sd u_edge all9-lr (seed 1 / seed 2)", "sd u_edge all9, mean of the seeds", "sd u_edge all9-lr, mean of the seeds"], rows), ""]
    rows = []
    for s, t in fo.items():
        sv = lambda d: " / ".join(f3(v) for v in (d or {}).values()) or "–"
        rows.append([s, sv(t["g_roll"].get("per_seed_old")), sv(t["g_roll"].get("per_seed_new")), sv(t["g_rel"].get("per_seed_old")), sv(t["g_rel"].get("per_seed_new"))])
    L += ["### F_out per seed (seed 1 / seed 2; design 9.5 choice 4: H-swing needs F_out smaller in both seeds)", "", md(["size", "g, all9", "g, all9-lr", "g_rel, all9", "g_rel, all9-lr"], rows), ""]
    h = A["hypotheses"]
    L += ["### Hypotheses of A and B (marks)", ""]
    rows = [["H-law", h["H-law"]["mark"], "true_part per side: %s" % {k: v["true_part"] for k, v in h["H-law"]["per_side"].items()}, "false_part per side: %s" % {k: v["false_part"] for k, v in h["H-law"]["per_side"].items()}, "stage: %s" % h.get("verdict_stage")],
            ["H-range", h["H-range"]["mark"], str({k: v["diff"] for k, v in h["H-range"]["per_side"].items()}), "", ""],
            ["H-motion", h["H-motion"]["mark"], "variant (V-neg sizes only): %s" % h["H-motion"].get("variant_vneg_pass_sizes_only", {}).get("mark"), "", ""],
            ["H-swing", h["H-swing"]["mark"], "q_out %s, reduced in both seeds %s" % (f3(h["H-swing"].get("q_out")), h["H-swing"].get("reduced_in_both_seeds")), "", ""],
            ["H-large-toward", h["H-large-toward"].get("mark"), "size %s, d %s" % (h["H-large-toward"].get("size"), f3(h["H-large-toward"].get("d"))), "", ""]]
    L += [md(["hypothesis", "mark", "detail", "detail", "detail"], rows), ""]
    for side, info in h["sides"].items():
        L += ["Side %s: sizes %s, V-neg %s, used %s, farthest %s, classes by u_edge %s, by u_rel %s, stage %s." % (side, info["sizes"], info["vneg_pass"], info["used"], info.get("farthest"), info.get("classes_u_edge"), info.get("classes_u_rel"), info.get("stage")), ""]
    vt = A["V-trained"]
    rows = []
    for arm, per in vt["bn1"].items():
        for s, r in per.items():
            for sd, v in r["seeds"].items():
                rows.append([arm, s, "seed " + sd, b3(v.get("P_roll")), b3(v.get("P_1")), b3(v.get("E1"))])
    L += ["### V-trained (in-range sizes, epochs 26-30)", "", md(["model", "size", "seed", "P_roll", "P_1", "E1"], rows), ""]
    if "C" in V:
        Cc = V["C"]
        L += ["## C: filling the middle (e = |ln(P_roll / Enc→Dec's P_roll)|, nine-size test, epochs 26-30)", ""]
        for arm in ("ends2lr", "ends2k100", "ends2k400", "all9lr", "ends2"):
            rows = []
            for s, r in Cc["arms"].get(arm, {}).items():
                rows.append([s, b3(r["seeds"].get("1", {}).get("e")), b3(r["seeds"].get("2", {}).get("e")), r["class"], b3(r["seeds"].get("1", {}).get("L_roll")), b3(r["seeds"].get("2", {}).get("L_roll")),
                             b3(r.get("u_end", {}).get("1")), b3(r.get("u_end", {}).get("2")), b3(r["seeds"].get("1", {}).get("E1")), b3(r["seeds"].get("2", {}).get("E1"))])
            note = ["", Cc["notes"]["u_end_ends2lr"]] if arm == "ends2lr" and "notes" in Cc else []
            L += ["### %s%s" % (arm, " (constant learning rate: another recipe, a reference row)" if arm == "ends2" else ""), "",
                  md(["size", "e seed 1", "e seed 2", "class", "L_roll seed 1", "L_roll seed 2", "u_end seed 1", "u_end seed 2", "E1 seed 1", "E1 seed 2"], rows)] + note + [""]
        rows = []
        for arm, per in Cc["delta_e"].items():
            for s, d in per.items():
                c = (Cc["c"].get(arm) or {}).get(s)
                rows.append([arm, s, b3(d.get("1")), b3(d.get("2")), "–" if not c else b3(c.get("1")), "–" if not c else b3(c.get("2"))])
        L += ["### Δe = e(ends2-lr) - e(arm) and c = 1 - e(arm) / e(ends2-lr) (c only where e(ends2-lr) >= 0.20 in both seeds)", "", md(["arm", "size", "Δe seed 1", "Δe seed 2", "c seed 1", "c seed 2"], rows), ""]
        L += ["### V-fill-ref, V-zero, H-fill", "", "V-fill-ref (all9-lr filled): %s" % Cc["V-fill-ref"], "", "V-zero: %s" % Cc["V-zero"], "", "H-fill: %s" % {k: {"mark": v["mark"], "used": v.get("used")} for k, v in Cc["H-fill"].items()}, ""]
    if "D" in V:
        D = V["D"]
        L += ["## D: the explicit-state model (PC-true, PC-read; seed value = mean of the renderer steps 16,000 and 20,000)", ""]
        rows = []
        for variant, per in D["classes"].items():
            for s, c in per.items():
                rows.append([variant, s, f3(c["d"]), " / ".join(f3(x) for x in c["u_edge_points"]), c["class"], c["used_by_AB"]])
        L += [md(["model", "size", "d", "u_edge of the four run-checkpoints", "class", "used by A and B"], rows), "", "H-pc: %s. Positive control: %s" % (D["H-pc"].get("mark"), D.get("positive_control")), ""]
        rows = []
        for variant, per in D["v_pc_in"].items():
            for s, r in per.items():
                rows.append([variant, s, " / ".join(f3(x["abs_g_roll"]) for x in r["labels"].values()), " / ".join(f3(x["E1"]) for x in r["labels"].values()), r["abs_g_roll_above_0.10"]])
        L += ["### V-pc-in (|g_roll| and E1 at the in-range sizes; the flag is |g_roll| > 0.10)", "", md(["model", "size", "|g_roll| (run-checkpoints)", "E1", "above 0.10"], rows), ""]
        rows = []
        for cond, per in D["sigma"].items():
            for s, r in per.items():
                same = [r.get(sd, {}).get("sigma_hat_same_in_the_renderer_steps", {}) for sd in ("0", "1")]
                rows.append([cond, s] + [b3(r.get(sd, {}).get("mean")) for sd in ("0", "1")] + [f3(r.get(sd, {}).get("std_over_episodes")) for sd in ("0", "1")] +
                            [" / ".join("–" if x.get("max_abs_diff_between_labels") is None else "%.1e" % x["max_abs_diff_between_labels"] for x in same)])
        L += ["### σ̂ ÷ σ of the first frame (fixed readout): mean over the 100 episodes with its interval, and the standard deviation over the episodes. Last column: the largest |difference| of the σ the two renderer steps (16,000 and 20,000) of a seed used at frame 0 (seed 0 / seed 1); it must be 0", "",
              md(["set", "size", "mean seed 0", "mean seed 1", "sd seed 0", "sd seed 1", "σ the two steps used, max abs diff"], rows), "", "H-read: %s" % {"mark": D["H-read"].get("mark"), "per_size": {s: v["ratio"] for s, v in D["H-read"].get("per_size", {}).items()}}, ""]
    ex = V.get("extra")
    if ex:
        L += ["## Extra values (design 7 and 9.2: step curves, drift slopes, one-step classes, condition differences, Real, Enc→Dec and copy rows, PC g, training place)", ""]
        rows = []
        for arm, conds in ex["A"].items():
            for cond, per in conds.items():
                for size, r in per.items():
                    co = r.get("class_one")
                    rows.append([arm, cond, size, b3(r["arm"]["drift_slope"]), b3(r["arm"]["P_k"].get("12")), b3(r.get("PE_roll")), b3(r.get("PE_1")), co["class"] if co else "–", b3(co["u_one"]["arm"]) if co else "–"])
        L += ["### Drift slope, P(12), Enc→Dec P_roll and P_1, class of u_one (arm values)", "", md(["arm", "cond", "size", "drift slope", "P(12)", "PE_roll", "PE_1", "class u_one", "u_one"], rows), ""]
        rows = []
        for arm, cd in ex["conditions"].items():
            for size, v in cd["n3_minus_n1"].items():
                dz = cd["delta0"].get(size) or {}
                rows.append([arm, "n3 − n1", size, b3(v["arm"]) if v else "–", b3(dz.get("delta0")), b3(dz.get("mean_abs_delta0")), dz.get("n_valid_pairs"), dz.get("flag_mean_abs"), dz.get("flag_abs_mean")])
            for size, v in cd["start4_minus_start0"].items():
                rows.append([arm, "start 4 − start 0 (first8 / same_steps / full)", size, " / ".join(b3((v[k] or {}).get("arm")) for k in ("first8", "same_steps", "full")), "", "", "", "", ""])
        L += ["### Condition differences and δ0 (ANALYSIS_SPEC 8)", "", md(["arm", "difference", "size", "arm value", "δ0", "mean |δ0|", "valid pairs", "flag mean |δ0|", "flag |mean δ0|"], rows), ""]
        def prec(v):                                     # flat (the chain's place json) or a precision object (longer.json, the PC runs)
            pr = v.get("precision") if isinstance(v.get("precision"), dict) else {}
            return v.get("tf32", pr.get("tf32")), v.get("bf16_autocast", pr.get("bf16_autocast"))

        def tokgpu(v):
            t = v.get("token_gpu_name") or v.get("token_gpu")
            return t.get("name") or t.get("gpu_name") if isinstance(t, dict) else t
        rows = [[k, v.get("gpu_name"), v.get("gpu_index"), tokgpu(v), v.get("torch"), prec(v)[0], prec(v)[1], v.get("where"), v.get("source", "")] for k, v in ex["training_place"].items()]
        L += ["### Training place of every run (a blank is a value the source does not have; the PC runs: tf32 is not set by the code, see the json)", "", md(["run", "GPU", "GPU index", "token GPU", "torch", "tf32", "bf16 autocast", "where", "source"], rows), ""]
        rows = []
        for variant, conds in ex["D"].items():
            for cond, per in conds.items():
                for size, r in per.items():
                    rows.append([variant, cond, size, b3(r["arm"])])
        L += ["### PC: g_roll (arm value, the mean of the seeds' mean of the renderer steps)", "", md(["model", "cond", "size", "g_roll"], rows), ""]
    return "\n".join(L) + "\n"


def figures(V, P, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(out_dir, exist_ok=True)
    A = V["A"]
    colors = {"all9lr": "#3b6ea5", "all9": "#b5523b", "pctrue": "#4a8f5b", "pcread": "#8a6bb0"}
    # (1) g against the distance, rollout and one step, all9-lr and all9
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.8))
    for j, key in enumerate(("g_roll", "g_one")):
        for arm in ("all9lr", "all9"):
            xs, ys, lo, hi = [], [], [], []
            for cond in ("ln1", "lg1"):
                for s, r in A[arm]["rows"].get(cond, {}).items():
                    b = r["arm"].get(key)
                    if b and b.get("value") is not None and r["d"] is not None:
                        xs.append(r["d"] * (1 if r["sgn"] > 0 else -1)); ys.append(b["value"]); lo.append(b["lo"]); hi.append(b["hi"])
            if xs:
                o = np.argsort(xs)
                xs, ys, lo, hi = (np.array(v)[o] for v in (xs, ys, lo, hi))
                ax[j].errorbar(xs, ys, yerr=[ys - lo, hi - ys], marker="o", ms=4, lw=1.2, color=colors[arm], label=arm, capsize=2)
        xx = np.linspace(-0.6, 1.2, 50)
        for frac, ls in ((0, "-"), (1 / 3, "--"), (2 / 3, ":")):
            ax[j].plot(xx, frac * np.abs(xx), color="#888888", lw=0.8, ls=ls)                # u = g / d = frac, with x the signed distance
        ax[j].axhline(0, color="#444444", lw=0.8)
        ax[j].set_xlabel("distance d (signed: large side negative)")
        ax[j].set_ylabel(key)
        ax[j].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_n_g_distance.png"), dpi=140)
    plt.close(fig)
    # (2) u_edge of the farthest small size against the epoch, two models
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for arm in ("all9lr", "all9"):
        r = A[arm]["rows"].get("ln1", {}).get("a010")
        if not r:
            continue
        for sd in (1, 2):
            ep = sorted(int(k.split("_e")[1]) for k in r["labels"] if k.startswith("s%d_" % sd))
            ys = [r["labels"]["s%d_e%d" % (sd, e)]["u_edge"]["value"] for e in ep]
            ax.plot(ep, ys, marker="o", ms=3, lw=1.1, color=colors[arm], ls="-" if sd == 1 else "--", label="%s seed %d" % (arm, sd))
    ax.axhline(0, color="#444444", lw=0.8)
    ax.axhline(1 / 3, color="#888888", lw=0.8, ls="--")
    ax.axhline(2 / 3, color="#888888", lw=0.8, ls=":")
    ax.set_xlabel("epoch")
    ax.set_ylabel("u_edge at 0.10 ×")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_n_u_edge_epochs.png"), dpi=140)
    plt.close(fig)
    # (3) e against the dose K per size (C)
    if "C" in V:
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        sizes = ["a040", "a060", "a080", "ind", "a125", "a160", "a200"]
        for s in sizes:
            ys, ks = [], []
            for arm, K in (("ends2lr", 0), ("ends2k100", 100), ("ends2k400", 400)):
                r = V["C"]["arms"].get(arm, {}).get(s)
                if r:
                    v = [r["seeds"][sd]["e"]["value"] for sd in ("1", "2") if sd in r["seeds"] and r["seeds"][sd]["e"]["value"] is not None]
                    if v:
                        ks.append(K); ys.append(float(np.mean(v)))
            if ks:
                ax.plot(ks, ys, marker="o", ms=3, lw=1.1, label=s)
            r9 = V["C"]["arms"].get("all9lr", {}).get(s)
            if r9:
                v = [r9["seeds"][sd]["e"]["value"] for sd in ("1", "2") if sd in r9["seeds"] and r9["seeds"][sd]["e"]["value"] is not None]
                if v:
                    ax.plot([800], [float(np.mean(v))], marker="s", ms=4, color="#3b6ea5")
        ax.axhline(0, color="#444444", lw=0.8)
        ax.axhline(0.10, color="#888888", lw=0.8, ls="--")
        ax.axhline(0.20, color="#888888", lw=0.8, ls=":")
        ax.set_xlabel("1.00 × episodes in training K (800 = all9-lr)")
        ax.set_ylabel("e (mean of the two seeds)")
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "fig_n_e_dose.png"), dpi=140)
        plt.close(fig)
    # (4) P(k) of the farthest small size: Real = 1 is the scale, Enc→Dec, all9-lr, PC-true, PC-read
    size = V["A"]["hypotheses"]["sides"]["small"].get("farthest") or "a010"
    fig, ax = plt.subplots(figsize=(5.4, 3.7))
    ks = np.arange(1, 13)
    drawn = False
    for arm, color, name in (("all9lr", colors["all9lr"], "all9-lr"), ("pctrue", colors["pctrue"], "PC-true"), ("pcread", colors["pcread"], "PC-read")):
        curves = []
        for sd in P.seeds(arm, "ln1"):
            got = P.get(arm, sd, "ln1")
            if not got or ("%s/px/real" % size) not in got[0]:
                continue
            z, meta = got
            W = S.weights(z["%s/px/real" % size].shape[0], size)
            real = (W[0] @ z["%s/px/real" % size])
            for label in meta["models"]:
                curves.append((W[0] @ z["%s/px/%s" % (size, label)])[ks] / real[ks])
            if arm == "all9lr" and not drawn:
                ax.plot(ks, ((W[0] @ z["%s/px/recon" % size])[ks] / real[ks]), color="#444444", lw=1.2, label="Enc→Dec")
                drawn = True
        if curves:
            ax.plot(ks, np.mean(curves, 0), color=color, lw=1.3, label=name)
    ax.axhline(1, color="#888888", lw=0.8)
    ax.set_xlabel("model step k")
    ax.set_ylabel("P(k) = predicted / real cloth pixels (%s)" % size)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_n_pk_farthest.png"), dpi=140)
    plt.close(fig)
    # (5) sigma-hat / sigma per size
    if "D" in V:
        fig, ax = plt.subplots(figsize=(6.0, 3.6))
        pts = {}
        for cond, per in V["D"]["sigma"].items():
            for s, r in per.items():
                for sd, v in r.items():
                    if v["mean"]["value"] is not None:
                        pts.setdefault(s, []).append(v["mean"]["value"])
        order = sorted(pts, key=lambda s: S.area(s))
        ax.plot([S.area(s) for s in order], [float(np.mean(pts[s])) for s in order], marker="o", ms=4, lw=1.1, color=colors["pcread"])
        ax.axhline(1, color="#444444", lw=0.8)
        ax.axhline(0.9, color="#888888", lw=0.8, ls="--")
        ax.axhline(1.1, color="#888888", lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.set_xlabel("size (area, × the 1.00 cloth)")
        ax.set_ylabel("σ̂ / σ (first frame)")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "fig_n_sigma_ratio.png"), dpi=140)
        plt.close(fig)
