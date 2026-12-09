"""Paper figure 1 (section 2, claim 3): the cloth size read from the rollout against the cloth size, cloth mid4 (Paper's request through Lab 2026-12-08;
Coder2). numpy + matplotlib, CPU.

Values are read only from the passed follow-up report runs/cloth_mid4/report_f/m4f_values.json (m4_report_f.py, SHA256SUMS_m4_f; design
results/lab/design/20261207_cloth_mid4_followup), whose sha256 goes into the figure's json. Nothing is recomputed from the evaluation files.
  y = P_roll / P_EncDec, the quantity of the mid4 verdicts (m4_report.py: P_roll = Sw(roll) / Sw(real), P_EncDec = Sw(enc-dec) / Sw(real), both over the
      steps 4-12; dividing by P_EncDec removes the decoder's own bias). Real = 1.
  Out-of-range sizes 0.10, 0.26, 0.40 (small) and 2.00, 2.48, 4.2 (large): the stored g_roll = +ln(P_roll / P_EncDec) (small) or -ln(...) (large), so
      y = exp(+g) or exp(-g); its stored bootstrap interval (design 14.2) is turned the same way (lo and hi swap on the large side).
      Per seed: PT-C and M from sizes/<s>/seeds/<k>/{C,M}_g_roll (seeds 0-2, those whose rows are read: per_seed/<k>/<row>/unread is None);
      DINO-WM from sizes/<s>/base_g_roll/"DINO-WM seeds"/<k> for k in base_seeds.
      Row value: the mean of the read seeds' g (the report's rule "value = mean of seed values"), y = exp(+-mean g); the DINO-WM mean is checked against the
      stored "DINO-WM mid4" value (|difference| <= 1e-9, else the script stops).
  In-range sets 0.60, 0.80, 1.00, 1.25, 1.60 (the grey band): the gate's per run-checkpoint P_roll and P_EncDec; per seed y = exp(mean over its checkpoints
      of ln(P_roll / P_EncDec)) (PT-C, M: e26-e30; DINO-WM: its stored mid4_s<k>_e14 / e15 labels); no interval (the gate stores point values).
  --extra <json> (more than once) adds a row, e.g. R-TF when R1 comes in: {"label": "...", "points": {"<size>": {"value": y, "lo": y or null, "hi": y or null}},
      "source": {"path": "...", "sha256": "..."}}; the source file's sha256 must match, and y must already be P_roll / P_EncDec.
Drawn: seed values as small open markers with their intervals (slightly shifted in x per row), the row mean as a line with filled markers, Real = 1.
Outputs <out>.png, <out>.pdf, <out>.json (never overwritten). Only paths are printed.
usage: python results/paper_figures/mid4/fig_size_readout.py --out results/paper_figures/mid4/out/fig_size_readout [--values ...] [--extra r_tf.json]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figcommon as F  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

VALUES = F.ROOT / "runs" / "cloth_mid4" / "report_f" / "m4f_values.json"
IN_SIZES = {"nine/a060": 0.60, "nine/a080": 0.80, "nine/ind": 1.00, "nine/a125": 1.25, "nine/a160": 1.60}
SEEDS = ("0", "1", "2")
SHIFT = {"B": 1 / 1.035, "M": 1.0, "C": 1.035}
TICKS = [0.10, 0.26, 0.40, 0.60, 1.00, 1.60, 2.00, 2.48, 4.2]


def turn(g, side):
    """g (log size moved toward the range) -> y = P_roll / P_EncDec"""
    return float(np.exp(g if side == "small" else -g))


def seed_point(band, side):
    v, lo, hi = band["value"], band["lo"], band["hi"]
    a, b = turn(lo, side), turn(hi, side)
    return {"value": turn(v, side), "lo": min(a, b), "hi": max(a, b), "g": v}


def collect(V):
    seeds_read = {r: [k for k in SEEDS if V["per_seed"][k][r]["unread"] is None and not V["per_seed"][k][r]["diverged"]] for r in ("C", "M")}
    base_seeds = [str(k) for k in V["base_seeds"]]
    out = {"B": {}, "M": {}, "C": {}}
    for name, rec in V["sizes"].items():
        x, side = float(rec["size"]), rec["side"]
        if not rec["V-read-D"]:
            continue
        per = {"B": {k: seed_point(rec["base_g_roll"]["DINO-WM seeds"][k], side) for k in base_seeds}}
        for r in ("C", "M"):
            per[r] = {k: seed_point(rec["seeds"][k][f"{r}_g_roll"], side) for k in seeds_read[r]}
        for r in ("B", "M", "C"):
            gm = float(np.mean([p["g"] for p in per[r].values()]))
            out[r][x] = {"set": name, "side": side, "mean": turn(gm, side), "mean_g": gm, "seeds": per[r]}
        stored = rec["base_g_roll"]["DINO-WM mid4"]["value"]
        if abs(out["B"][x]["mean_g"] - stored) > 1e-9:
            raise SystemExit(f"{name}: the DINO-WM mean of the seed values differs from the stored DINO-WM mid4 value")
    gate = V["gate"]
    labs = {"B": {k: [l for l in gate if l.startswith(f"mid4_s{k}_")] for k in base_seeds},
            "C": {k: [l for l in gate if l.startswith(f"C_s{k}_")] for k in seeds_read["C"]},
            "M": {k: [l for l in gate if l.startswith(f"M_s{k}_")] for k in seeds_read["M"]}}
    for name, x in IN_SIZES.items():
        for r in ("B", "M", "C"):
            per = {}
            for k, ls in labs[r].items():
                assert ls, f"{r} seed {k}: no gate labels"
                lv = [np.log(gate[l]["sets"][name]["P_roll"] / gate[l]["sets"][name]["P_EncDec"]) for l in ls]
                per[k] = {"value": float(np.exp(np.mean(lv))), "lo": None, "hi": None, "labels": ls}
            m = float(np.exp(np.mean([np.log(p["value"]) for p in per.values()])))
            out[r][x] = {"set": name, "side": "in", "mean": m, "seeds": per}
    return out, seeds_read, base_seeds


def load_extra(path):
    e = json.load(open(path))
    src = e["source"]
    if F.sha256(src["path"]) != src["sha256"]:
        raise SystemExit(f"--extra {path}: the sha256 of {src['path']} does not match")
    pts = {float(k): v for k, v in e["points"].items()}
    return {"label": e["label"], "points": pts, "source": src, "file": str(path), "file_sha256": F.sha256(path)}


def draw(out, extras):
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    ax.axvspan(0.60, 1.60, color=F.BAND_GREY, lw=0, zorder=0)
    ax.text(0.98, 0.04, "training sizes", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=6.5, color="#555555")
    ax.axhline(1.0, color=F.ROWS["Real"]["color"], lw=0.9, zorder=1, label="Real")
    for r in ("B", "M", "C"):
        st = F.ROWS[r]
        xs = sorted(out[r])
        for x in xs:
            for p in out[r][x]["seeds"].values():
                xx = x * SHIFT[r]
                if p["lo"] is not None:
                    ax.plot([xx, xx], [p["lo"], p["hi"]], color=st["color"], lw=0.5, alpha=0.8, zorder=2)
                ax.plot(xx, p["value"], marker=st["marker"], ms=2.6, mfc="white", mec=st["color"], mew=0.6, ls="none", zorder=3)
        ax.plot(xs, [out[r][x]["mean"] for x in xs], color=st["color"], lw=1.0, marker=st["marker"], ms=3.4, mec=st["color"], zorder=4, label=st["name"])
    for i, e in enumerate(extras):
        c = F.EXTRA_COLORS[i % len(F.EXTRA_COLORS)]
        xs = sorted(e["points"])
        for x in xs:
            p = e["points"][x]
            if p.get("lo") is not None and p.get("hi") is not None:
                ax.plot([x, x], [p["lo"], p["hi"]], color=c, lw=0.5, zorder=2)
        ax.plot(xs, [e["points"][x]["value"] for x in xs], color=c, lw=1.0, marker="D", ms=3.0, zorder=4, label=e["label"])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(TICKS)
    ax.set_xticklabels([f"{t:g}" for t in TICKS])
    ax.minorticks_off()
    ax.set_xlim(0.085, 5.0)
    ax.set_xlabel("cloth size (scale)")
    ax.set_ylabel("rollout cloth px / enc-dec cloth px (Real = 1)")
    yt = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.4, 1.7, 2.0, 2.5, 3.0]
    lo_y, hi_y = ax.get_ylim()
    ax.set_yticks([t for t in yt if lo_y <= t <= hi_y])
    ax.set_yticklabels([f"{t:g}" for t in yt if lo_y <= t <= hi_y])
    ax.legend(loc="lower left", handlelength=1.6, borderaxespad=0.4)
    return fig


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output stem (no suffix)")
    ap.add_argument("--values", default=str(VALUES))
    ap.add_argument("--extra", action="append", default=[])
    a = ap.parse_args(argv)
    V = json.load(open(a.values))
    out, seeds_read, base_seeds = collect(V)
    extras = [load_extra(p) for p in a.extra]
    fig = draw(out, extras)
    rec = {"figure": "cloth mid4: cloth size read from the rollout (paper section 2, claim 3)", "script": str(Path(__file__).resolve()),
           "script_sha256": F.sha256(__file__), "figcommon_sha256": F.sha256(F.__file__),
           "y": "P_roll / P_EncDec over steps 4-12 (Real = 1); out of range exp(+-g_roll) with the stored bootstrap interval; in range from the gate",
           "sources": {"m4f_values.json": {"path": str(Path(a.values).resolve()), "sha256": F.sha256(a.values)}},
           "seeds": {"PT-C": seeds_read["C"], "M": seeds_read["M"], "DINO-WM": base_seeds},
           "rows": {F.ROWS[r]["name"]: {f"{x:g}": v for x, v in sorted(out[r].items())} for r in ("B", "M", "C")},
           "extra": [{k: (v if k != "points" else {f"{x:g}": p for x, p in v.items()}) for k, v in e.items()} for e in extras]}
    F.save(fig, a.out, rec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
