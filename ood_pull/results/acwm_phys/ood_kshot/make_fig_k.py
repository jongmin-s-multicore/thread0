"""Two figures from kshot.json (analyze_k.py): smaller accuracy against the number k of smaller episodes in training, and the cloth curves of every k.
Real is drawn in both. Computer Modern type (bundled with matplotlib), muted colors, no title; the caption goes into the document.

usage: python3 -I make_fig_k.py <kshot.json> <out dir>   ->  fig_kshot.png, fig_curves_k.png
"""
import json, os, sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.unicode_minus": False, "axes.formatter.use_mathtext": True})
J = json.load(open(sys.argv[1]))
OUT = sys.argv[2]
M = J["models"]
GREY, TEAL, INDIGO, ORANGE = "#8c857b", "#2f7f7b", "#43538f", "#c26a2b"
KS = [(0, "large"), (1, "kshot1"), (2, "kshot2"), (4, "kshot4"), (8, "kshot8"), (16, "kshot16"), (25, "kshot25" if "kshot25" in M else "prev")]
KS = [(k, m) for k, m in KS if m in M]
XPOS = {k: i for i, (k, _) in enumerate(KS)}
SECOND = [("large_s1", 0), ("kshot4_s1", 4), ("kshot16_s1", 16), ("prev", 25)]  # prev is the Colab run of k=25


def style(ax, ylabel, name):
    ax.set_xlabel("smaller episodes in training", fontsize=22, labelpad=14)
    ax.set_ylabel(ylabel, fontsize=22, labelpad=14)
    ax.tick_params(labelsize=19, length=6, width=1.2, pad=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(1.3)
    ax.text(0.03, 0.96, name, transform=ax.transAxes, fontsize=24, va="top", ha="left")


def dose(ax, key, real, ci_key=None, ymax=None):
    xs = [XPOS[k] for k, _ in KS]
    for m, ls, lw in (("orig", "-", 4.2), ("ctrl", (0, (4, 2.5)), 3.2)):
        if m in M:
            ax.axhline(M[m]["smaller"][key], color=GREY, linestyle=ls, linewidth=lw, zorder=1)
    if "small" in M:
        ax.axhline(M["small"]["smaller"][key], color=TEAL, linestyle=(0, (1, 2)), linewidth=3, zorder=1)
    if real is not None:
        ax.axhline(real, color="#222222", linewidth=2.6, zorder=1)
    ys = [M[m]["smaller"][key] for _, m in KS]
    ax.plot(xs, ys, color=INDIGO, linewidth=2.6, zorder=2)
    for (k, m), x in zip(KS, xs):
        r = M[m]["smaller"]
        ci = r[ci_key] if ci_key else r["last_ci"]
        ax.errorbar([x], [r[key]], yerr=[[r[key] - ci[0]], [ci[1] - r[key]]], fmt="o", color=INDIGO, markersize=9, capsize=5, linewidth=1.8, zorder=3)
    for m, k in SECOND:  # second runs
        if m in M and k in XPOS:
            r = M[m]["smaller"]
            ci = r[ci_key] if ci_key else r["last_ci"]
            ax.errorbar([XPOS[k] + 0.18], [r[key]], yerr=[[r[key] - ci[0]], [ci[1] - r[key]]], fmt="o", mfc="white", color=INDIGO, markersize=9, capsize=5, linewidth=1.8, zorder=3)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(k) for k, _ in KS])
    ax.set_xlim(-0.5, len(KS) - 0.5)


fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), dpi=100, gridspec_kw={"wspace": 0.28})
dose(axes[0], "last", J["real"]["smaller"]["last"])
axes[0].set_ylim(0, 1.1 * max(M[m]["smaller"]["last_ci"][1] for m in M))
style(axes[0], "cloth pixels, last frame", "OoD smaller")
dose(axes[1], "r5", 1.0, "r5_ci")
axes[1].set_ylim(0, 1.18)
style(axes[1], "retention $r(5)$", "OoD smaller")
handles = [plt.Line2D([], [], color="#222222", linewidth=2.6, label="Real"),
           plt.Line2D([], [], color=GREY, linewidth=4.2, label="InD only"),
           plt.Line2D([], [], color=GREY, linewidth=3.2, linestyle=(0, (4, 2.5)), label="InD only, same code"),
           plt.Line2D([], [], color=TEAL, linewidth=3, linestyle=(0, (1, 2)), label="InD + smaller 25, no larger"),
           plt.Line2D([], [], color=INDIGO, marker="o", markersize=9, linewidth=2.6, label="InD + larger 25 + smaller $k$"),
           plt.Line2D([], [], color=INDIGO, marker="o", markersize=9, mfc="white", linewidth=0, label="second run (k=25: Colab run)")]
fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=18, frameon=False, bbox_to_anchor=(0.5, 0.0), handlelength=2.6, columnspacing=2.2, labelspacing=0.7)
fig.subplots_adjust(left=0.085, right=0.985, top=0.96, bottom=0.34)
fig.savefig(os.path.join(OUT, "fig_kshot.png"), dpi=100)
plt.close(fig)

# ---- cloth pixels along the rollout, smaller (odd 25)
C = J["curves_px_by_model_step"]["smaller"]
SHADE = {0: "#c4c9e0", 1: "#a2abd2", 2: "#8290c4", 4: "#6272b5", 8: "#43538f", 16: "#2a3770"}
fig, ax = plt.subplots(1, 1, figsize=(12.0, 6.2), dpi=100)
ax.plot([5 * i for i in range(len(C["real"]))], C["real"], color="#222222", linewidth=2.6, label="Real")
ax.plot([5 * i for i in range(len(C["recon"]))], C["recon"], color="#222222", linewidth=2.0, linestyle=(0, (1, 2)), label="Enc$\\to$Dec")
if "orig" in C:
    ax.plot([5 * i for i in range(len(C["orig"]))], C["orig"], color=GREY, linewidth=4.2, label="InD only")
for k, m in KS:
    col = ORANGE if k == 25 else SHADE[k]
    ax.plot([5 * i for i in range(len(C[m]))], C[m], color=col, linewidth=2.6, label=f"$k={k}$")
for m, k in SECOND:
    if m in C and not (m == "prev" and KS[-1][1] == "prev"):
        ax.plot([5 * i for i in range(len(C[m]))], C[m], color=ORANGE if k == 25 else SHADE[k], linewidth=2.6, linestyle=(0, (4, 2.5)))
ax.set_xlim(0, 60)
ax.set_ylim(0, 1.15 * max(max(v) for v in C.values()))
ax.set_xlabel("frame", fontsize=22, labelpad=14)
ax.set_ylabel("cloth pixels", fontsize=22, labelpad=14)
ax.tick_params(labelsize=19, length=6, width=1.2, pad=8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_linewidth(1.3)
ax.text(0.03, 0.96, "OoD smaller", transform=ax.transAxes, fontsize=24, va="top", ha="left")
ax.legend(loc="center left", fontsize=18, frameon=False, handlelength=2.4, bbox_to_anchor=(1.02, 0.5), labelspacing=0.6)
fig.subplots_adjust(left=0.1, right=0.80, top=0.96, bottom=0.16)
fig.savefig(os.path.join(OUT, "fig_curves_k.png"), dpi=100)
print("wrote", os.path.join(OUT, "fig_kshot.png"), os.path.join(OUT, "fig_curves_k.png"))
