#!/usr/bin/env python3
"""gen_acwm_v8.py: gen_acwm_v7.py (SHA256SUMS_gen_acwm_v7 da159c07, imported unchanged) with the paired comparison of design 20261209_sand_acwm_match 30.2 (a) changed (Designer, the Engineer's V of v7,
sand_acwm.md 19; Coder0 2026-12-09). The 20 calibration episodes are the same original episodes with the same actions, so their differences are paired:
  d_i = (our contact mark of episode i) - (the original's) for E_c (0 / 1 per episode), d_i = (our contact frame share) - (the original's) for F_c;
  the comparison passes when mean(d_i) >= 0 or |mean(d_i)| <= 2 x sd(d_i) / sqrt(n). An episode that fails in the simulation (not ok) drops out together with its original (the pairs are kept by episode).
(b) (the training and judged amounts against the original 1.0x and 2.2x) keeps the sum of the two standard errors (compare()); C2, the particle agreement, the exit codes are v7's.
usage: as gen_acwm_v7.py (mode --contact_gate)"""
import inspect
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen_acwm_v7 as V7  # noqa: E402
import contact_count as CC  # noqa: E402
from gen_acwm_v7 import (B, REF, TRAIN_AMOUNTS, JUDGED_AMOUNTS, C2_ORIGINAL_RISE, C2_TOL, compare, c2, contact_of, particle_agreement, roundtrip)  # noqa: E402,F401
import json  # noqa: E402,F401
import time  # noqa: E402,F401
import os  # noqa: E402,F401


def paired_compare(rows, orig):
    """rows: our per-episode stats (contact_episode, contact_share) and orig: the original's, in the same order (the kept pairs)"""
    d = {"E_c": np.array([float(r["contact_episode"]) - float(o["contact_episode"]) for r, o in zip(rows, orig)]),
         "F_c": np.array([float(r["contact_share"]) - float(o["contact_share"]) for r, o in zip(rows, orig)])}
    out = {}
    for k, v in d.items():
        n = len(v)
        m = float(v.mean()) if n else float("nan")
        sd = float(v.std(ddof=1)) if n > 1 else 0.0
        tol = 2 * sd / np.sqrt(n) if n else float("nan")
        out[k] = {"pairs": n, "mean_paired_diff": m, "sd": sd, "tolerance": float(tol), "passed": bool(n > 0 and (m >= 0 or abs(m) <= tol)),
                  "ours_mean": float(np.mean([r["contact_episode" if k == "E_c" else "contact_share"] for r in rows])) if n else None,
                  "original_mean": float(np.mean([o["contact_episode" if k == "E_c" else "contact_share"] for o in orig])) if n else None}
    out["passed"] = bool(out["E_c"]["passed"] and out["F_c"]["passed"])
    out["rule"] = "paired: mean(d_i) >= 0 or |mean(d_i)| <= 2 sd(d_i) / sqrt(n)"
    return out


def _source():
    src = inspect.getsource(V7.contact_gate)
    for old, new in (('    rows, recs = [], []\n    for e in ref["calib20"]["episodes"][: a.n_cal]:', '    rows, recs, kept = [], [], []\n    for e in ref["calib20"]["episodes"][: a.n_cal]:'),
                     ('        rows.append(contact_of(fr, e["poses"]))\n        recs.append(rec)\n    s = CC.summary(rows)', '        rows.append(contact_of(fr, e["poses"]))\n        recs.append(rec)\n        kept.append(e)\n    s = CC.summary(rows)'),
                     ('"compare": compare(s, r["E_c"], r["E_c_se"], r["F_c"], r["F_c_se"]),', '"compare": paired_compare(rows, kept),'),
                     ('"code_sha256": B.sha256(__file__),', '"code_sha256": B.sha256(__file__), "gen_acwm_v7_sha256": B.sha256(V7.__file__),')):
        if old not in src:
            raise RuntimeError(f"the v7 contact gate does not contain {old[:60]}")
        src = src.replace(old, new)
    return src


exec(compile(_source().replace("def contact_gate(a):", "def contact_gate_v8(a):", 1), "gen_acwm_v8_gate", "exec"), globals())
V7.contact_gate = contact_gate_v8


def main(argv=None):
    return V7.main(argv)


if __name__ == "__main__":
    sys.exit(main())
