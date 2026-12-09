"""Paper figure 3: u(k), the share of the size gap moved toward the training range at rollout step k, for the 4.2 and 2.48 cloth (Paper's request through Lab
2026-12-08; Coder2). numpy + matplotlib, CPU. Two panels (4.2, 2.48), lines PT-C, M (DINO-WM + PT-C recipe), DINO-WM and Real (u = 0), a dotted line at
k = 7 (the self-fed length of PT-C's training).

--source mid4 (default, k = 1..9 = model steps 4..12):
  g(k) is computed from the passed evaluation files runs/cloth_mid4/eval/*.npz with the passed code imported unchanged: m4_report_f.load (the rows
  DINO-WM mid4_s<k>_e14/e15, C_s<k>_e26..30, M_s<k>_e26..30, the tool's enc-dec px from runs/lc6_patch/stage0/vread.npz and Real from
  runs/lehami_cloth/prep/counts.npz) and m4_report.step_g: g(k) = -ln(sum over episodes of rollout px at step k / the same sum of enc-dec px) (large side).
  Seed value = the mean of g(k) over its run-checkpoints; row = the mean over the seeds the follow-up report reads (m4f_values.json: per_seed unread
  None for C and M, base_seeds for DINO-WM). u(k) = g(k) / d with d the size's stored d (m4f_values.json sizes/<s>/d/value, the same d as the verdicts' u).
  Check (always, the script stops if it fails): the g(k) of C seed 0 (C_s0_e26..30) and of every DINO-WM label equal the stored g_by_step of the passed first
  report runs/cloth_mid4/report/m4_values.json within 1e-9.
--source long (the long-rollout report, k = 1..kmax, kmax <= 50): u_k of rows/<ROW>_s<k> from <LR_RUNS>/report_v2/values.json (lr_eval_v2.py; d(k) per
  step there, design 20261208_long_rollout 4 and 15), sizes a420 and a248; row = mean over the seeds present. Used only after that report passes V.
--kmax: the last k drawn (mid4: up to 9).
Outputs <out>.png, <out>.pdf, <out>.json (values drawn, the g_by_step check, sha256 of every input file); never overwritten. Only paths are printed.
usage (dino_wm env):
  python results/paper_figures/mid4/fig_u_k.py --out results/paper_figures/mid4/out/fig_u_k
  python results/paper_figures/mid4/fig_u_k.py --source long --kmax 50 --long-values runs/long_rollout/report_v2/values.json --out ...
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figcommon as F  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

MID4 = F.ROOT / "results" / "cloth_mid4"
EVAL = F.ROOT / "runs" / "cloth_mid4" / "eval"
VREAD = F.ROOT / "runs" / "lc6_patch" / "stage0" / "vread.npz"
COUNTS = F.ROOT / "runs" / "lehami_cloth" / "prep" / "counts.npz"
M4F = F.ROOT / "runs" / "cloth_mid4" / "report_f" / "m4f_values.json"
OLD = F.ROOT / "runs" / "cloth_mid4" / "report" / "m4_values.json"
PANELS = (("pr420/a420", "a420", "4.2"), ("nine/a248", "a248", "2.48"))
SELF_FED = 7
TOL = 1e-9


def mid4_rows(kmax):
    sys.path.insert(0, str(MID4))
    import m4_report as R
    import m4_report_f as RF
    V = json.load(open(M4F))
    D = RF.load(str(EVAL), np.load(VREAD, allow_pickle=False), np.load(COUNTS, allow_pickle=False))
    old = json.load(open(OLD))
    seeds = {r: [k for k in ("0", "1", "2") if V["per_seed"][k][r]["unread"] is None and not V["per_seed"][k][r]["diverged"]] for r in ("C", "M")}
    seeds["B"] = [str(k) for k in V["base_seeds"]]
    labs = {"B": {k: [l for l in D.dlabs if l.startswith(f"mid4_s{k}_")] for k in seeds["B"]},
            "C": {k: [RF.lab_c(k, j) for j in R.KS] for k in seeds["C"]},
            "M": {k: [RF.lab_m(k, j) for j in R.KS] for k in seeds["M"]}}
    out, check = {}, {}
    for s, short, _ in PANELS:
        d = V["sizes"][s]["d"]["value"]
        g_lab = {lab: R.step_g(D, s, lab)["roll"] for r in labs for ls in labs[r].values() for lab in ls}
        # the stored first report: PTC_e<j> (C seed 0) and the DINO-WM labels
        st = old["sizes"][s]["g_by_step"]
        assert st["steps"] == list(R.STEPS)
        pairs = [(RF.lab_c("0", j), f"PTC_e{j}") for j in R.KS] + [(l, l) for l in D.dlabs]
        diffs = [max(abs(a - b) for a, b in zip(g_lab[mine] if mine in g_lab else R.step_g(D, s, mine)["roll"], st[theirs]["roll"])) for mine, theirs in pairs]
        check[short] = {"labels": [p[0] for p in pairs], "max_abs_diff": float(max(diffs)), "tol": TOL, "passed": bool(max(diffs) <= TOL)}
        if not check[short]["passed"]:
            raise SystemExit(f"{s}: g(k) here differs from the stored g_by_step (runs/cloth_mid4/report/m4_values.json)")
        out[short] = {"d": d, "rows": {}}
        for r in ("B", "M", "C"):
            per = {k: (np.mean([g_lab[l] for l in ls], 0) / d)[:kmax] for k, ls in labs[r].items()}
            out[short]["rows"][r] = {"seeds": {k: [float(x) for x in v] for k, v in per.items()}, "mean": [float(x) for x in np.mean(list(per.values()), 0)],
                                     "labels": labs[r]}
    files = sorted({p for p in D.files.values() if Path(p).exists()} | {str(EVAL / "dino_mid4.npz"), str(EVAL / "dino_mid4.json")})
    src = {str(p): F.sha256(p) for p in files + [str(VREAD), str(COUNTS), str(M4F), str(OLD)]}
    code = {"m4_report.py": F.sha256(R.__file__), "m4_report_f.py": F.sha256(RF.__file__)}
    return out, check, src, code


def long_rows(path, kmax):
    V = json.load(open(path))
    out = {}
    for _, short, _ in PANELS:
        rows = V["sizes"][short]["rows"]
        out[short] = {"rows": {}}
        for r in ("B", "M", "C"):
            per = {lab.split("_s")[1]: [float("nan") if x is None else float(x) for x in v["u_k"][:kmax]] for lab, v in rows.items() if lab.startswith(f"{r}_s")}
            if per:
                out[short]["rows"][r] = {"seeds": per, "mean": [float(x) for x in np.nanmean(np.array(list(per.values())), 0)]}
    return out, {}, {str(Path(path).resolve()): F.sha256(path)}, {}


def draw(out, kmax):
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.5), sharey=True)
    fig.subplots_adjust(wspace=0.06)
    k = np.arange(1, kmax + 1)
    for ax, (_, short, label) in zip(axes, PANELS):
        ax.axhline(0.0, color=F.ROWS["Real"]["color"], lw=0.9, label="Real")
        if SELF_FED <= kmax:
            ax.axvline(SELF_FED, color="#555555", lw=0.6, ls=(0, (1.5, 2)))
        for r in ("B", "M", "C"):
            if r not in out[short]["rows"]:
                continue
            st, rec = F.ROWS[r], out[short]["rows"][r]
            for v in rec["seeds"].values():
                ax.plot(k[: len(v)], v, color=st["color"], lw=0.5, alpha=0.55)
            ax.plot(k[: len(rec["mean"])], rec["mean"], color=st["color"], lw=1.1, marker=st["marker"] if kmax <= 12 else None, ms=2.8, label=st["name"])
        ax.set_xlim(0.6, kmax + 0.4)
        ticks = list(range(1, kmax + 1)) if kmax <= 12 else [1] + list(range(10, kmax + 1, 10))
        ax.set_xticks(ticks)
        ax.set_xlabel("rollout step $k$")
        ax.text(0.5, -0.25, f"({'ab'[axes.tolist().index(ax)]}) size {label}", transform=ax.transAxes, ha="center", va="top", fontsize=8)
    axes[0].set_ylabel("$u(k)$")
    axes[0].legend(loc="upper left", handlelength=1.6, borderaxespad=0.4)
    return fig


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output stem (no suffix)")
    ap.add_argument("--source", choices=("mid4", "long"), default="mid4")
    ap.add_argument("--kmax", type=int, default=None)
    ap.add_argument("--long-values", default=str(F.ROOT / "runs" / "long_rollout" / "report_v2" / "values.json"))
    a = ap.parse_args(argv)
    kmax = a.kmax or (9 if a.source == "mid4" else 50)
    if a.source == "mid4":
        assert 1 <= kmax <= 9, "mid4 has k = 1..9"
        out, check, src, code = mid4_rows(kmax)
        what = "u(k) = g(k) / d, g(k) from the passed evaluation files by m4_report.step_g (k = 1..9 = model steps 4..12)"
    else:
        assert 1 <= kmax <= 50, "the long rollout has k = 1..50"
        out, check, src, code = long_rows(a.long_values, kmax)
        what = "u_k of the long-rollout report (lr_eval_v2.py, d(k) per step)"
    fig = draw(out, kmax)
    rec = {"figure": "u(k) for the 4.2 and 2.48 cloth", "script": str(Path(__file__).resolve()), "script_sha256": F.sha256(__file__),
           "figcommon_sha256": F.sha256(F.__file__), "source": a.source, "kmax": kmax, "u": what, "self_fed_line_k": SELF_FED,
           "g_by_step_check": check, "inputs_sha256": src, "code_sha256": code,
           "panels": {short: {"rows": {F.ROWS[r]["name"]: v for r, v in out[short]["rows"].items()}, **({"d": out[short]["d"]} if "d" in out[short] else {})}
                      for _, short, _ in PANELS}}
    F.save(fig, a.out, rec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
