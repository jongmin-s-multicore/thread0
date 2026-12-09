"""Paper figure 1 v2: fig_size_readout.py (passed, not changed) plus the R-TF row (R1, one seed) (Paper 2026-12-08; Coder2). R-TF is drawn dashed with open
diamonds (one seed, not a mean; the label says seed 0), with the bootstrap interval of the other rows' seeds; in range it has no interval. R-TF values and
their checks: r1row.py. Outputs <out>.png, <out>.pdf, <out>.json (never overwritten).
usage: python results/paper_figures/mid4/fig_size_readout_v2.py --out results/paper_figures/mid4/out/fig_size_readout_v2
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figcommon as F  # noqa: E402
import fig_size_readout as FS  # noqa: E402
import r1row as R1  # noqa: E402


def add_r1(ax, pts):
    xs = sorted(pts)
    for x in xs:
        p = pts[x]
        if p["lo"] is not None:
            ax.plot([x, x], [p["lo"], p["hi"]], color=R1.STYLE["color"], lw=0.5, zorder=2)
    ax.plot(xs, [pts[x]["value"] for x in xs], color=R1.STYLE["color"], lw=0.9, ls=R1.STYLE["ls"], marker=R1.STYLE["marker"], ms=2.8, mfc="white",
            mew=0.7, zorder=5, label=R1.LABEL)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output stem (no suffix)")
    ap.add_argument("--values", default=str(FS.VALUES))
    a = ap.parse_args(argv)
    V = json.load(open(a.values))
    out, seeds_read, base_seeds = FS.collect(V)
    inputs = R1.checked_files()
    D, R, RF = R1.load_data()
    pts, check = R1.size_points(D, R, RF, V)
    fig = FS.draw(out, [])
    ax = fig.axes[0]
    add_r1(ax, pts)
    ax.get_legend().remove()
    ax.legend(loc="upper right", handlelength=2.2, borderaxespad=0.4, fontsize=6.5)
    src = {"m4f_values.json": {"path": str(Path(a.values).resolve()), "sha256": F.sha256(a.values)},
           "R1_s0_eval.sha256": {"path": str(R1.SHALIST), "sha256": F.sha256(R1.SHALIST)}}
    rec = {"figure": "cloth mid4: cloth size read from the rollout, with R-TF (v2)", "script": str(Path(__file__).resolve()),
           "script_sha256": F.sha256(__file__), "modules_sha256": {n: F.sha256(m.__file__) for n, m in (("figcommon.py", F), ("fig_size_readout.py", FS), ("r1row.py", R1))},
           "y": "P_roll / P_EncDec over steps 4-12 (Real = 1)", "sources": src, "r1_files_sha256": inputs, "r1_check": check,
           "code_sha256": {"m4_report.py": F.sha256(R.__file__), "m4_report_f.py": F.sha256(RF.__file__)},
           "seeds": {"PT-C": seeds_read["C"], "M": seeds_read["M"], "DINO-WM": base_seeds, "R-TF": ["0"]},
           "rows": {F.ROWS[r]["name"]: {f"{x:g}": v for x, v in sorted(out[r].items())} for r in ("B", "M", "C")},
           R1.LABEL: {f"{x:g}": p for x, p in sorted(pts.items())}}
    F.save(fig, a.out, rec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
