"""Paper figure 3, long version: u(k) for k = 1..50 on the long-rollout data, the 4.2 and 2.48 cloth (Lab 2026-12-08; Coder2). fig_u_k.py (passed, not changed)
is imported: long_rows and draw. Added: dotted lines at the window boundaries k = 9 and 25 with the window names W1 (1-9), W2 (10-25), W3 (26-50); the
legend above the panels; the caption facts in the json.
Values only from runs/long_rollout/report_v2/values.json (lr_eval_v2.py, d(k) per step), whose sha256 must equal the one in Hardware's list
runs/lab/hardware/pm/lists/lr_post.sha256 (checked by the Engineer, long_rollout record 14). Rows are the means of all three seeds, including seeds that
failed the in-range gate: the curves after W1 are descriptive (the json says which row fails the gate in which window, taken from the report).
usage: python results/paper_figures/mid4/fig_u_k_long.py --out results/paper_figures/mid4/out/fig_u_k_long
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figcommon as F  # noqa: E402
import fig_u_k as FK  # noqa: E402

VALUES = F.ROOT / "runs" / "long_rollout" / "report_v2" / "values.json"
LIST = F.ROOT / "runs" / "lab" / "hardware" / "pm" / "lists" / "lr_post.sha256"
KMAX = 50
BOUNDS = (9, 25)
WINDOWS = {"W1": (1, 9), "W2": (10, 25), "W3": (26, 50)}


def checked(values, shalist):
    want = [l.split()[0] for l in open(shalist) if l.split()[1:] and l.split()[1].endswith("report_v2/values.json")]
    if len(want) != 1 or F.sha256(values) != want[0]:
        raise SystemExit(f"{values}: sha256 differs from {shalist}")


def gates(V):
    """{window: [rows whose seeds leave fewer than two passing the in-range gate]} for B and C, from the report"""
    out = {}
    for w in WINDOWS:
        out[w] = [r for r in ("B", "C") if sum(bool(V["checks"]["G-long"][f"{r}_s{k}"][w]["passed"]) for k in ((1, 2, 3) if r == "B" else (0, 1, 2))) < 2]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output stem (no suffix)")
    ap.add_argument("--values", default=str(VALUES))
    ap.add_argument("--list", default=str(LIST))
    a = ap.parse_args(argv)
    checked(a.values, a.list)
    V = json.load(open(a.values))
    out, _, src, _ = FK.long_rows(a.values, KMAX)
    fig = FK.draw(out, KMAX)
    for ax in fig.axes:
        for b in BOUNDS:
            ax.axvline(b, color="#999999", lw=0.5, ls=(0, (1, 2.5)))
        for name, (lo, hi) in WINDOWS.items():
            ax.text((lo + hi) / 2, 1.01, name, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=6.5, color="#555555")
    ax0 = fig.axes[0]
    if ax0.get_legend() is not None:
        ax0.get_legend().remove()
    h, lb = ax0.get_legend_handles_labels()
    fig.legend(h, lb, loc="lower center", bbox_to_anchor=(0.52, 0.95), ncol=4, handlelength=1.8, columnspacing=1.4, fontsize=6.5)
    g = gates(V)
    name = {"B": "DINO-WM", "C": "PT-C"}
    caption = {w: "".join(f"{name[r]} fails the in-range gate" for r in rows) or "all rows read" for w, rows in g.items()}
    rec = {"figure": "u(k), k = 1..50, long-rollout data (4.2 and 2.48 cloth)", "script": str(Path(__file__).resolve()), "script_sha256": F.sha256(__file__),
           "modules_sha256": {"figcommon.py": F.sha256(F.__file__), "fig_u_k.py": F.sha256(FK.__file__)}, "inputs_sha256": {**src, str(Path(a.list).resolve()): F.sha256(a.list)},
           "windows": WINDOWS, "boundary_lines_k": list(BOUNDS), "self_fed_line_k": FK.SELF_FED, "gate_failed_rows": g, "gate_text": caption,
           "caption_ko": "W2 는 B (DINO-WM), W3 는 C (PT-C) 의 범위 안 gate 를 넘지 못해 판정에 쓰지 않는 서술 곡선이다. 선은 세 seed 의 평균이다.",
           "marks": {s: V["marks"].get(s) for s in ("a420", "a248")},
           "panels": {short: {"rows": {F.ROWS[r]["name"]: v for r, v in out[short]["rows"].items()}} for _, short, _l in FK.PANELS}}
    F.save(fig, a.out, rec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
