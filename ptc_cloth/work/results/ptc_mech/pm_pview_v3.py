"""H-pview v3 (design results/lab/design/20261208_ptc_pview/design.md 14, c9472fd0; Engineer 2026-12-08; Coder). pm_pview_v2.py (2ebbd428, passed) and
pm_pview.py are used unchanged; v2's fit runs with its principal-axis function replaced by subspace3:
  1 v2's subspace2 with at most 40 passes; when it has not stopped, the same iteration again from the start with at most 80 passes (design 14: "40 pass 안에
    멈추지 못하면 같은 법으로 80 pass 까지"); if that has not stopped either, the 80th pass's subspace is used and converged is false. The record keeps v2's
    names (passes, min_cos, max_ritz_change, converged) and adds "extended" (true when the 80-pass run was needed) and "pass_limits" [40, 80].
  2 "explained_ratio": the sum of the 64 Ritz values (sum over the axes of |Xc a_i|^2) over the total variance of the centred data (the sum of squares of
    every centred entry), from one more pass over the rows.
probe.json and q4.json gain pm_pview_v3.py in code_sha256. Keys and files are v1's and v2's.
usage (cwd thread0-clothsize, env sourced): CUDA_VISIBLE_DEVICES= python results/ptc_mech/pm_pview_v3.py fit [--threads 8]
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pm_pview_v2 as V2  # noqa: E402

LIMITS = (40, 80)


def explained(blocks, mean, axes):
    top, tot = np.zeros(axes.shape[1]), 0.0
    for X in blocks():
        Xc = np.asarray(X, np.float64) - mean
        top += ((Xc @ axes) ** 2).sum(0)
        tot += float((Xc * Xc).sum())
    return float(top.sum() / tot)


def add_sha(f):
    j = json.load(open(f))
    j["code_sha256"] = dict(j.get("code_sha256", {}), **{"pm_pview_v3.py": V2.sha256(__file__)})
    tmp = Path(str(f) + ".tmp")
    tmp.write_text(json.dumps(j, indent=1) + "\n")
    os.replace(tmp, f)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["fit"]:
        orig = V2.subspace2
        V2.subspace2 = lambda blocks, D, **kw: subspace3(orig, blocks, D)          # v2's fit calls its module name subspace2
        rc = V2.main(argv)
        for f in ("probe.json", "q4.json"):
            add_sha(V2.OUT / f)
        return rc
    return V2.main(argv)


def subspace3(orig, blocks, D):
    """v2's subspace2 (orig) with at most 40 passes, else again with at most 80; then the explained ratio"""
    mean, axes, rec = orig(blocks, D, max_passes=LIMITS[0])
    rec = dict(rec, extended=False)
    if not rec["converged"]:
        mean, axes, rec2 = orig(blocks, D, max_passes=LIMITS[1])
        rec = dict(rec2, extended=True, first_run={kk: rec.get(kk) for kk in ("passes", "min_cos", "max_ritz_change", "converged")})
    rec.update(pass_limits=list(LIMITS), explained_ratio=explained(blocks, mean, axes),
               explained_rule="sum of the 64 Ritz values / the sum of squares of the centred rows")
    return mean, axes, rec


if __name__ == "__main__":
    sys.exit(main())
