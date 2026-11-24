"""Figures from results.json (analyze.py).

fig_sizes.png   x = cloth area relative to ind (log), five panels: predicted / Real cloth pixels of the rollout and of the one-step
                predictions (Real = 1, Enc->Dec dashed), rollout retention r(5) (Real keeps the size difference: 1), rollout M-MSE and
                one-step latent MSE / copying the previous frame (no Real line: the error of Real is 0).
                Filled markers: the size is in the model's training data. The three ind-only runs are drawn separately.
fig_curves.png  one panel per test size: cloth pixels per model step (5 frames) for Real, Enc->Dec and every model.
Computer Modern type, muted colors, no title; the caption goes into the document.

usage: python3 -I make_fig.py <results.json> <out dir>
"""
import json, os, sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter

plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.unicode_minus": False,
                     "axes.formatter.use_mathtext": True})
R = json.load(open(sys.argv[1]))
OUT = sys.argv[2]
SIZES = R["sizes"]
X = np.array([R["area"][s] for s in SIZES])
REAL, GREY, TEAL, ORANGE, INDIGO = "#222222", "#8c857b", "#2f7f7b", "#c26a2b", "#43538f"
STYLE = {"s0": (GREY, "-"), "s1": (GREY, (0, (5, 2.5))), "s2": (GREY, (0, (1.5, 2))),
         "a026": (TEAL, "-"), "a248": (ORANGE, "-"), "a026a248": (INDIGO, "-")}
LABEL = {"s0": "ind only", "a026": "ind + a026", "a248": "ind + a248", "a026a248": "ind + a026 + a248"}
TRAINED = {"s0": ["ind"], "s1": ["ind"], "s2": ["ind"], "a026": ["ind", "a026"], "a248": ["ind", "a248"], "a026a248": ["ind", "a026", "a248"]}
models = [m for m in ["s0", "s1", "s2", "a026", "a248", "a026a248"] if m in R["models"]]
P = R["per_size"]


def style(ax, ylabel, logy=False):
    ax.set_xscale("log")
    ax.set_xticks(X)
    ax.set_xticklabels([f"{x:g}" for x in X])
    if logy:
        ax.set_yscale("log")
    ax.minorticks_off()
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("cloth area / ind area", fontsize=19, labelpad=10)
    ax.set_ylabel(ylabel, fontsize=19, labelpad=10)
    ax.tick_params(labelsize=15, length=5, width=1.1, pad=6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(1.2)


def model_line(ax, m, key, ci=False):
    c, ls = STYLE[m]
    ys = np.array([P[s].get(m, {}).get(key, np.nan) if key in P[s].get(m, {}) else np.nan for s in SIZES], float)
    lw = 2.4 if m in ("a026", "a248", "a026a248") else 1.8
    ax.plot(X, ys, color=c, linestyle=ls, linewidth=lw, zorder=3)
    for x, y, s in zip(X, ys, SIZES):
        if np.isnan(y):
            continue
        filled = s in TRAINED[m]
        ax.plot([x], [y], marker="o", markersize=8 if filled else 7, color=c, markerfacecolor=c if filled else "white",
                markeredgewidth=1.6, zorder=4)
        if ci and f"{key}_ci" in P[s][m] and m in ("a026", "a248", "a026a248"):
            lo, hi = P[s][m][f"{key}_ci"]
            ax.plot([x, x], [lo, hi], color=c, linewidth=1.3, zorder=2)


fig, axes = plt.subplots(2, 3, figsize=(21, 12), dpi=100, gridspec_kw={"wspace": 0.32, "hspace": 0.34})
RATIO_TICKS = [0.5, 0.7, 1.0, 1.4, 2.0]
for ax, key, lab in ((axes[0, 0], "size_ratio", "predicted / Real cloth pixels, rollout"), (axes[0, 1], "size_ratio_1", "predicted / Real cloth pixels, one step")):
    ax.axhline(1.0, color=REAL, linewidth=2.6, zorder=1)
    if key == "size_ratio":
        ax.plot(X, [P[s]["recon"].get(key, np.nan) for s in SIZES], color=REAL, linewidth=1.6, linestyle=(0, (4, 2.5)), zorder=5)
    for m in models:
        model_line(ax, m, key, ci=True)
    style(ax, lab, logy=True)
    ax.set_yticks(RATIO_TICKS)
    ax.set_yticklabels([f"{t:g}" for t in RATIO_TICKS])
    ax.set_ylim(0.42, 2.4)
ax = axes[0, 2]
ax.axhline(1.0, color=REAL, linewidth=2.6, zorder=1)
ax.axhline(0.0, color="#bbbbbb", linewidth=1.0, zorder=0)
for m in models:
    model_line(ax, m, "r5", ci=True)
style(ax, "retention $r(5)$, rollout")
lo = min([P[s][m].get("r5_ci", [0, 0])[0] for s in SIZES for m in models if m in P[s]] + [-0.2])
ax.set_ylim(max(lo, -1.0) - 0.05, None)
ax = axes[1, 0]
for m in models:
    model_line(ax, m, "mmse")
style(ax, r"M-MSE of the rollout ($\times 10^{-3}$)")
ax = axes[1, 1]
ax.axhline(1.0, color="#bbbbbb", linewidth=1.0, zorder=0)
for m in models:
    model_line(ax, m, "z1_rel")
style(ax, "one-step latent MSE / copy")
axes[1, 2].axis("off")
h = [Line2D([], [], color=REAL, linewidth=2.8, label="Real"), Line2D([], [], color=REAL, linewidth=1.6, linestyle=(0, (4, 2.5)), label=r"Enc$\to$Dec")]
for m in models:
    if m in ("s1", "s2"):
        continue
    c, ls = STYLE[m]
    h.append(Line2D([], [], color=c, linestyle=ls, linewidth=2.2, marker="o", markersize=7, label=LABEL[m] + (" (3 runs)" if m == "s0" and "s2" in models else "")))
h.append(Line2D([], [], color="#555555", linestyle="none", marker="o", markersize=8, label="size in training"))
h.append(Line2D([], [], color="#555555", linestyle="none", marker="o", markersize=8, markerfacecolor="white", label="size not in training"))
axes[1, 2].legend(handles=h, loc="center left", fontsize=17, frameon=False, borderaxespad=0, handlelength=2.6, labelspacing=0.9)
fig.subplots_adjust(bottom=0.08, top=0.98, left=0.06, right=0.99)
fig.savefig(os.path.join(OUT, "fig_sizes.png"))
plt.close(fig)

# ---------------- per-step curves
n = len(SIZES)
cols = 3
rows = (n + cols - 1) // cols
fig, axes = plt.subplots(rows, cols, figsize=(15, 4.1 * rows + 1.2), dpi=110, gridspec_kw={"wspace": 0.28, "hspace": 0.42}, squeeze=False)
for i, s in enumerate(SIZES):
    ax = axes[i // cols, i % cols]
    C = R["curves"][s]
    k = np.arange(len(C["real"]))
    ax.plot(k, C["real"], color=REAL, linewidth=2.6, zorder=5)
    ax.plot(k, C["recon"], color=REAL, linewidth=1.4, linestyle=(0, (4, 2.5)), zorder=5)
    for m in models:
        c, ls = STYLE[m]
        ax.plot(k, C[m], color=c, linestyle=ls, linewidth=2.2 if m in ("a026", "a248", "a026a248") else 1.6, zorder=3)
    ax.text(0.0, 1.03, f"{R['area'][s]:g}" + (" (ind)" if s == "ind" else ""), transform=ax.transAxes, fontsize=17, va="bottom", ha="left")
    ax.set_xticks([0, 4, 8, 12])
    ax.tick_params(labelsize=13, length=4, pad=5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    if i % cols == 0:
        ax.set_ylabel("cloth pixels", fontsize=16, labelpad=8)
    if i // cols == rows - 1:
        ax.set_xlabel("model step (5 frames)", fontsize=16, labelpad=8)
for j in range(n, rows * cols):
    axes[j // cols, j % cols].axis("off")
fig.legend(handles=h[:-2], loc="lower center", ncol=len(h) - 2, fontsize=15, frameon=False, bbox_to_anchor=(0.5, -0.003))
fig.subplots_adjust(bottom=0.09, top=0.955, left=0.08, right=0.98)
fig.savefig(os.path.join(OUT, "fig_curves.png"))
plt.close(fig)
print("wrote", os.path.join(OUT, "fig_sizes.png"), os.path.join(OUT, "fig_curves.png"))
