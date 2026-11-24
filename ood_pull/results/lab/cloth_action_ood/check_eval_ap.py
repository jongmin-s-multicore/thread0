"""check_eval_a.py of test A' with the token identity rule of the Engineer's criteria (results/lab/shared/engineer/20261112_cloth_action_ood_prime.md, A'2, "token 식을 지나지 못한 칸"). CPU, numpy.

check_eval_a.py (test A, not changed) is imported and run as it is: the new keys (PC2 of the multisize test), completeness, labels and checkpoints. The only difference is the token identity
|z1 - (z1/copy - 2 zb + zc)| <= 1e-4 z1/copy of check_eval.py: for every cell that does not pass it, this script computes (the same arithmetic as token_identity_cell.py of test A)
  the absolute residual |z1 - (z1/copy - 2 zb + zc)|, the denominator z1/copy, the relative residual, and
  rounding units = absolute residual / (2^-24 x (|z1| + |z1/copy| + 2 |zb| + |zc|))
and writes the cell (part, split, label, episode, step, the four values) to the json (new_keys["token_identity_cells"]). A (label, split) entry whose only false flag is the token identity and whose cells all have at most 4
rounding units ("float32 rounding, the denominator is near 0") does not count as a false flag; one cell above 4 units does, and so does every other false flag. A cell whose residual is not a number
(zb or zc NaN where z1 and z1/copy are defined, z1/copy = 0) is listed with null values and counts as above the rule; a false token identity flag of check_eval.py without any listed cell stays a false flag.
The cells are not removed from any value.
The json keeps check_eval.py's own flags (new_keys.pass_false_count = the strict count with 1e-4; new_keys.sizes[<split>][<label>].token_identity.pass) and adds
  pass_false_count_under_rounding_rule, token_identity_rule, and per entry token_identity.failing_cells, max_rounding_units, pass_under_rounding_rule and pass_under_rounding_rule of the entry.
Exit code 0 when every flag is true under the rule. The arguments are those of check_eval_a.py; without --out the json goes to values/ap2_check.json (not to the a2_check.json of test A).
usage: python results/lab/cloth_action_ood/check_eval_ap.py <part.npz> [...] [--ks 1,3] [--counts ind_n1:100,ind_n3:500,a125_n1:100,a125_n3:450] [--rc_dir <dir>] [--out <json>] [--max_eps N]
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import check_eval_a as CA  # noqa: E402
import token_identity_diag as D  # noqa: E402

TOLERANCE = 1e-4
MAX_UNITS = 4.0


def failing_cells(part_path):
    """the cells of one part with a relative residual above TOLERANCE, and those whose residual is not a number (zb or zc NaN where z1 and z1/copy are defined, z1/copy = 0) -> list of dicts"""
    z = np.load(part_path)
    meta = json.loads(str(z["meta"]))
    cells = []
    for split in sorted({k.split("/")[0] for k in z.files if k.endswith("/kf")}):
        for label in meta["models"]:
            if f"{split}/zb/{label}" not in z.files:
                continue
            z1, cp, zb, zc, m, res, scale, rounding = D.cells_of(z, split, label)
            for e, k in np.argwhere(m & ~(res <= TOLERANCE)):  # not (<=): a NaN or infinite residual is a cell too (its rounding units are NaN: above the rule)
                cells.append({"part": os.path.basename(part_path), "split": split, "label": label, "episode": int(e), "step": int(k + 1), "z1": float(z1[e, k]), "z1_copy": float(cp[e, k]), "zb": float(zb[e, k]),
                              "zc": float(zc[e, k]), "absolute_residual": float(res[e, k] * cp[e, k]), "denominator_z1_copy": float(cp[e, k]), "relative_residual": float(res[e, k]), "rounding_units": float(rounding[e, k])})
    return cells


def other_flags_ok(fam):
    """every flag of check_eval.py's entry except the token identity itself"""
    ti = fam["token_identity"]
    return bool(not fam["missing_keys"] and not fam["wrong_shape_keys"] and all(v["cells_violating_nan_rule"] == 0 for v in fam["rule"].values())
                and all(0 <= v["min"] and v["max"] <= 224 for v in fam["rule"].values()) and all(v.get("nan_at_step_0", True) for v in fam["rule"].values()) and ti["zb_zc_nan_at_step_0"])


def finite_or_none(o):
    """json-safe copy: NaN and infinite floats to None (jq cannot read NaN)"""
    if isinstance(o, dict):
        return {k: finite_or_none(v) for k, v in o.items()}
    if isinstance(o, list):
        return [finite_or_none(v) for v in o]
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def run_new_with_rule(paths, _original=CA.check_eval.run_new):
    keys, bad_strict, extra = _original(paths)
    cells = [c for p in paths for c in failing_cells(p)]
    by_entry = {}
    for c in cells:
        by_entry.setdefault((c["split"], c["label"]), []).append(c)
    bad = 0
    for split, kinds in keys["sizes"].items():
        for label, fam in kinds.items():
            ti = fam.get("token_identity")
            if ti is not None:
                mine = by_entry.get((split, label), [])
                ti["failing_cells"] = len(mine)
                ti["max_rounding_units"] = (None if any(not math.isfinite(c["rounding_units"]) for c in mine) else max((c["rounding_units"] for c in mine), default=None))
                ti["cells_without_a_number"] = int(sum(not math.isfinite(c["relative_residual"]) or not math.isfinite(c["rounding_units"]) for c in mine))
                # a flag of check_eval.py without any cell of ours cannot be explained: it stays a false flag; a NaN rounding unit is above the rule
                ti["pass_under_rounding_rule"] = bool((ti["pass"] or len(mine) > 0) and all(c["rounding_units"] <= MAX_UNITS for c in mine))
            fam["pass_under_rounding_rule"] = bool(fam["pass"] or (ti is not None and ti["pass"] is False and other_flags_ok(fam) and ti["pass_under_rounding_rule"]))
            bad += int(not fam["pass_under_rounding_rule"])
    keys["pass_false_count_under_rounding_rule"] = int(bad)
    keys["token_identity_rule"] = {"relative_tolerance": TOLERANCE, "max_rounding_units": MAX_UNITS, "unit": "absolute residual / (2^-24 x (|z1| + |z1/copy| + 2 |zb| + |zc|))",
                                   "cells_over_the_tolerance": len(cells), "cells_over_the_rounding_rule": int(sum(c["rounding_units"] > MAX_UNITS for c in cells))}
    keys["token_identity_cells"] = finite_or_none(cells)
    for c in cells:
        print(f"token identity cell: {c['part']} {c['split']} {c['label']} episode {c['episode']} step {c['step']}: z1 {c['z1']!r} z1/copy {c['z1_copy']!r} zb {c['zb']!r} zc {c['zc']!r}; "
              f"abs residual {c['absolute_residual']:.4e}, relative {c['relative_residual']:.4e}, rounding units {c['rounding_units']:.4g} ({'within' if c['rounding_units'] <= MAX_UNITS else 'ABOVE'} the rule of {MAX_UNITS:g})", flush=True)
    print(f"false flags: {bad_strict} with the tolerance {TOLERANCE:g}, {bad} under the rounding rule ({MAX_UNITS:g} units)", flush=True)
    return finite_or_none(keys), bad, extra


CA.check_eval.run_new = run_new_with_rule

if __name__ == "__main__":
    if "--out" not in sys.argv:  # the default output of check_eval_a.py is the a2_check.json of test A: not here
        sys.argv += ["--out", f"{HERE}/values/ap2_check.json"]
    sys.exit(CA.main())
