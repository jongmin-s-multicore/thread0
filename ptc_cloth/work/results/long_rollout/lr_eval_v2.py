"""Long rollout report, version 2 (design results/lab/design/20261208_long_rollout/design.md 4, after the Engineer's note of 2026-12-08 on d(k); Coder0).
Prepared before the Designer's answer; it is used only when the Designer changes R_s(k) from the episode sum to the episode mean.

lr_eval.py (SHA256SUMS_lr_eval dbec2615, passed) is imported unchanged; only its quantities() is replaced, and the report is written to <LR_RUNS>/report_v2/:
  P_roll(k) = sum px_roll / sum px_EncDec over the episodes of one set (unchanged: both sums run over the same episodes)
  R_s(k)    = the MEAN over the episodes of px_Real(k) (version 1: the sum). In every bootstrap draw the mean is (W @ px) / sum(W), sum(W) = n of the set.
  d(k)      = |ln(R_s(k) / R_edge(k))|: with equal episode numbers this is version 1's d; with n_s != n_e version 1 adds ln(n_s / n_e).
Every other rule (windows, G-long, V-read-long, V-real, marks, V-cont, copy) is version 1's. values.json gets "version" and "d_rule" and the sha256 of both files.
prep, eval and video are version 1's (python lr_eval.py prep|eval|video); this file has the report only.
usage (cwd thread0-clothsize, env sourced): CUDA_VISIBLE_DEVICES= python $DINO_WORK/results/long_rollout/lr_eval_v2.py report
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lr_eval as E  # noqa: E402  (passed, unchanged)

REAL_RUNS = E.LR_RUNS


class RunsV2(type(REAL_RUNS)):
    """LR_RUNS for version 1's report: "<runs>/report" becomes "<runs>/report_v2"; every other path (eval/, prep.json) is the real one"""

    def __truediv__(self, x):
        return Path(REAL_RUNS) / ("report_v2" if str(x) == "report" else x)


def quantities(px_roll_s, px_ed_s, real_s, real_e, Ws, We):
    """version 1's quantities with R as the episode mean of each draw"""
    sl = slice(E.C4, E.C4 + E.H)
    num = Ws @ np.nan_to_num(px_roll_s[:, sl])
    den = Ws @ px_ed_s[:, sl]
    Rs = (Ws @ real_s[:, sl]) / Ws.sum(1, keepdims=True)
    Re = (We @ real_e[:, sl]) / We.sum(1, keepdims=True)
    return num / den, np.abs(np.log(Rs / Re))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv != ["report"]:
        raise SystemExit("usage: lr_eval_v2.py report")
    E.quantities = quantities
    E.LR_RUNS = RunsV2(REAL_RUNS)
    rc = E.main(["report"])
    p = Path(REAL_RUNS) / "report_v2" / "values.json"
    V = json.load(open(p))
    V["version"], V["d_rule"] = "lr_eval_v2", "R_s(k) = the episode mean (design 4 as changed by the Designer after the Engineer's note)"
    V["code_sha256"]["lr_eval_v2.py"] = E._sha(__file__)
    p.write_text(json.dumps(V, indent=1, ensure_ascii=False))
    return rc


if __name__ == "__main__":
    sys.exit(main())
