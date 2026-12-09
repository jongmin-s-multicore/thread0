"""Paper figure 3 v2: fig_u_k.py --source mid4 (passed, not changed) plus the R-TF row (R1, one seed) (Paper 2026-12-08; Coder2). R-TF is drawn dashed with open
diamonds, one line (one seed). R-TF values and their checks: r1row.py. mid4 only (the long-rollout report has no R-TF row).
usage: python results/paper_figures/mid4/fig_u_k_v2.py --out results/paper_figures/mid4/out/fig_u_k_v2
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figcommon as F  # noqa: E402
import fig_u_k as FK  # noqa: E402
import r1row as R1  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output stem (no suffix)")
    ap.add_argument("--kmax", type=int, default=9)
    a = ap.parse_args(argv)
    assert 1 <= a.kmax <= 9, "mid4 has k = 1..9"
    inputs = R1.checked_files()
    out, check, src, code = FK.mid4_rows(a.kmax)
    D, R, RF = R1.load_data()
    V = json.load(open(FK.M4F))
    r1u = {k: v[: a.kmax] for k, v in R1.step_u(D, R, V).items()}
    fig = FK.draw(out, a.kmax)
    k = np.arange(1, a.kmax + 1)
    for ax, (_, short, _l) in zip(fig.axes, FK.PANELS):
        ax.plot(k, r1u[short], color=R1.STYLE["color"], lw=0.9, ls=R1.STYLE["ls"], marker=R1.STYLE["marker"], ms=2.8, mfc="white", mew=0.7, label=R1.LABEL)
    ax0 = fig.axes[0]
    if ax0.get_legend() is not None:
        ax0.get_legend().remove()
    h, lb = ax0.get_legend_handles_labels()
    fig.legend(h, lb, loc="lower center", bbox_to_anchor=(0.52, 0.90), ncol=3, handlelength=2.2, columnspacing=1.4, fontsize=6.5)
    rec = {"figure": "u(k) for the 4.2 and 2.48 cloth, with R-TF (v2)", "script": str(Path(__file__).resolve()), "script_sha256": F.sha256(__file__),
           "modules_sha256": {n: F.sha256(m.__file__) for n, m in (("figcommon.py", F), ("fig_u_k.py", FK), ("r1row.py", R1))},
           "kmax": a.kmax, "u": "u(k) = g(k) / d, k = 1..9 = model steps 4..12", "self_fed_line_k": FK.SELF_FED, "g_by_step_check": check,
           "inputs_sha256": {**src, **inputs, str(R1.SHALIST): F.sha256(R1.SHALIST)}, "code_sha256": code,
           "panels": {short: {"rows": {F.ROWS[r]["name"]: v for r, v in out[short]["rows"].items()}, R1.LABEL: r1u[short], "d": out[short]["d"]}
                      for _, short, _l in FK.PANELS}}
    F.save(fig, a.out, rec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
