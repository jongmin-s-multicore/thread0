"""Figure from results_seeds.json (analyze_seeds.py): three runs per configuration.

fig_sizes_seeds.png  x = cloth area relative to ind (log). Lines = mean of the three runs of a configuration, vertical bars = lowest
                     to highest run. Panels: predicted / Real cloth pixels of the rollout and of the one-step predictions (Real = 1,
                     Enc->Dec dashed), pooled rollout retention (Real keeps the size difference: 1), rollout M-MSE, one-step latent
                     MSE / copy (no Real line: the error of Real is 0). Filled markers: the size is in the configuration's training data.
Computer Modern type, muted colors, no title; the caption goes into the document.

usage: python3 -I make_fig_seeds.py <results_seeds.json> <out dir>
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
COLOR = {"ctrl": GREY, "a026": TEAL, "a248": ORANGE, "a026a248": INDIGO}
OFF = {"ctrl": 0.97, "a026": 0.99, "a248": 1.01, "a026a248": 1.03}  # small x offsets so the bars do not overlap
P = R["per_size"]
confs = [c for c in ["ctrl", "a026", "a248", "a026a248"] if c in R["configs"]]


def style(ax, ylabel, logy=False):
    ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.set_xticks(X)
    ax.set_xticklabels([f"{x:g}" for x in X])
    ax.minorticks_off()
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("cloth area / ind area", fontsize=19, labelpad=10)
    ax.set_ylabel(ylabel, fontsize=19, labelpad=10)
    ax.tick_params(labelsize=15, length=5, width=1.1, pad=6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_linewidth(1.2)


def conf_line(ax, c, key):
    col = COLOR[c]
    xs, ms, lo, hi, filled = [], [], [], [], []
    for x, s in zip(X, SIZES):
        r = P[s]["configs"].get(c, {}).get(key)
        if r is None or np.isnan(r["mean"]):
            xs.append(x); ms.append(np.nan); lo.append(np.nan); hi.append(np.nan); filled.append(False)
            continue
        xs.append(x * OFF[c]); ms.append(r["mean"]); lo.append(min(r["runs"])); hi.append(max(r["runs"]))
        filled.append(s in R["trained"][c])
    ax.plot(xs, ms, color=col, linewidth=2.4 if c != "ctrl" else 2.0, zorder=3)
    for x, m, a, b, f in zip(xs, ms, lo, hi, filled):
        if np.isnan(m):
            continue
        ax.plot([x, x], [a, b], color=col, linewidth=2.2, solid_capstyle="butt", zorder=2)
        ax.plot([x], [m], marker="o", markersize=8, color=col, markerfacecolor=col if f else "white", markeredgewidth=1.6, zorder=4)


fig, axes = plt.subplots(2, 3, figsize=(21, 12), dpi=100, gridspec_kw={"wspace": 0.32, "hspace": 0.34})
TICKS = [0.5, 0.7, 1.0, 1.4, 2.0]
for ax, key, lab in ((axes[0, 0], "size_ratio", "predicted / Real cloth pixels, rollout"), (axes[0, 1], "size_ratio_1", "predicted / Real cloth pixels, one step")):
    ax.axhline(1.0, color=REAL, linewidth=2.6, zorder=1)
    if key == "size_ratio":
        ax.plot(X, [P[s]["recon_size_ratio"] for s in SIZES], color=REAL, linewidth=1.6, linestyle=(0, (4, 2.5)), zorder=5)
    for c in confs:
        conf_line(ax, c, key)
    style(ax, lab, logy=True)
    ax.set_yticks(TICKS)
    ax.set_yticklabels([f"{t:g}" for t in TICKS])
    ax.set_ylim(0.42, 2.4)
ax = axes[0, 2]
ax.axhline(1.0, color=REAL, linewidth=2.6, zorder=1)
ax.axhline(0.0, color="#bbbbbb", linewidth=1.0, zorder=0)
for c in confs:
    conf_line(ax, c, "r_pool")
style(ax, "retention, rollout (pooled)")
ax = axes[1, 0]
for c in confs:
    conf_line(ax, c, "mmse")
style(ax, r"M-MSE of the rollout ($\times 10^{-3}$)")
ax = axes[1, 1]
ax.axhline(1.0, color="#bbbbbb", linewidth=1.0, zorder=0)
for c in confs:
    conf_line(ax, c, "z1_rel")
style(ax, "one-step latent MSE / copy")
axes[1, 2].axis("off")
h = [Line2D([], [], color=REAL, linewidth=2.8, label="Real"), Line2D([], [], color=REAL, linewidth=1.6, linestyle=(0, (4, 2.5)), label=r"Enc$\to$Dec")]
for c in confs:
    h.append(Line2D([], [], color=COLOR[c], linewidth=2.2, marker="o", markersize=7, label=R["names"][c] + " (3 runs)"))
h.append(Line2D([], [], color="#555555", linestyle="none", marker="o", markersize=8, label="size in training"))
h.append(Line2D([], [], color="#555555", linestyle="none", marker="o", markersize=8, markerfacecolor="white", label="size not in training"))
axes[1, 2].legend(handles=h, loc="center left", fontsize=17, frameon=False, borderaxespad=0, handlelength=2.6, labelspacing=0.9)
fig.subplots_adjust(bottom=0.08, top=0.98, left=0.06, right=0.99)
fig.savefig(os.path.join(OUT, "fig_sizes_seeds.png"))
plt.close(fig)
print("wrote", os.path.join(OUT, "fig_sizes_seeds.png"))
