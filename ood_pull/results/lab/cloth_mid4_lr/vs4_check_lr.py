"""VS4: the evaluation repeats (design 20261119_cloth_mid4_lr_schedule, 9.1 VS4; request CS3; Engineer's criterion "VS4 evaluation repeat"; Coder 2026-11-19). CPU, numpy only (the measures are those of the 30-epoch test).
The constant run's epoch-30 checkpoint of a seed is evaluated again on the evaluation GPU of that seed (the label mid4L_s<seed>_e30 in a part of its own, run_eval_lr.sh). This script computes the point values of that label with the
functions of the 30-epoch test (ms_lib.size_error_rows, the same bootstrap weights as analyze_longer_g.py, analyze_b.u_of, so that every number is the one that values/longer.json holds) and compares them
  (a) with the stored values: results/lab/cloth_mid4_longer/values/longer.json, columns[mid4L_s<seed>_e30][size]: P_roll and P_1 at the nine sizes and u_law (rollout and one step) at the four sizes 0.26, 0.40, 2.00, 2.48
  (b) with the same values computed from the stored part of the 30-epoch test (runs/lab/cloth_mid4_longer/leval/eval/part_mid4_s<seed>.npz, label mid4L_s<seed>_e30)
  (c) as information: every array of the label in the two parts (px, ahead1, z1, mmse and the others), equal bit for bit or not, and E1 (not in the rule).
pass = the largest absolute difference of every compared point value (a and b) is at most --tol (1e-6). The json has the differences per measure and size, the largest, the GPU names of the two parts and the sha256 of the files.
Failing is a finding for Lab, not a failure of the chain (design 9.1: the checkpoints of both arms are then evaluated again on one GPU). Exit code 0 when pass, 1 when not.
usage: python vs4_check_lr.py --seed 0 --part <part_vs4_s0.npz> [--stored_part <part_mid4_s0.npz>] [--stored_json <longer.json>] [--tol 1e-6] [--out <json>]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.environ["DINO_WORK"]
MS = f"{ROOT}/results/lab/cloth_multisize"
for p in (MS, f"{ROOT}/results/lab/cloth_mid4_seeds03", f"{ROOT}/results/lab/analysis/loss_table"):
    sys.path.insert(0, p)
import analyze_ms as AM  # noqa: E402
import ms_design as DS  # noqa: E402
import ms_lib as L  # noqa: E402
import analyze_b as AB  # noqa: E402

SIZES = list(L.SIZES)
U_SIZES = ["a026", "a040", "a200", "a248"]
for _s in range(4):
    L.RUNS[f"mid4L_s{_s}"] = ("mid4L", _s)
L.TRAINED["mid4L"] = list(L.TRAINED["mid4"])


def values_of(part_path, label, ref):
    """{measure: {size: point value}} of one label of one part (the measures of the 30-epoch test)"""
    data = L.Data([part_path])
    P = data.label[label]["part"]
    out = {"P_roll": {}, "P_1": {}, "E1": {}, "u_law_roll": {}, "u_law_one": {}}
    for size in P.sizes:
        n = len(P.arr(size, "px/real"))
        W = (L.weights(n, L.B_RATIO, size), L.weights(n, L.B_MEAN, size))
        se = L.size_error_rows(P, size, label, W[0], W[1])
        d = {k: se[k] for k in ("P_roll", "P_1", "E1")}
        out["P_roll"][size], out["P_1"][size], out["E1"][size] = float(d["P_roll"][0]), float(d["P_1"][0]), float(d["E1"][0])
        if size in U_SIZES:
            out["u_law_roll"][size] = float(AB.u_of(d, ref, size, "roll")[0])
            out["u_law_one"][size] = float(AB.u_of(d, ref, size, "one")[0])
    return out, data


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--part", required=True)
    ap.add_argument("--stored_part", default=None)
    ap.add_argument("--stored_json", default=f"{ROOT}/results/lab/cloth_mid4_longer/values/longer.json")
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    label = f"mid4L_s{a.seed}_e30"
    stored_part = a.stored_part or f"{ROOT}/runs/lab/cloth_mid4_longer/leval/eval/part_mid4_s{a.seed}.npz"
    ref = DS.reference_numbers(json.load(open(f"{ROOT}/results/cloth_sim_exp/results_seeds.json")))
    new, dnew = values_of(a.part, label, ref)
    old, dold = values_of(stored_part, label, ref)
    longer = json.load(open(a.stored_json))
    col = longer["columns"][label]
    res = {"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seed": a.seed, "label": label, "tolerance": a.tol, "script": os.path.abspath(__file__),
           "new_part": {"path": os.path.abspath(a.part), "sha256": dnew.parts[0].sha256, "gpu_name": dnew.parts[0].gpu, "checkpoint": dnew.parts[0].meta.get("checkpoints", {}).get(label)},
           "stored_part": {"path": os.path.abspath(stored_part), "sha256": dold.parts[0].sha256, "gpu_name": dold.parts[0].gpu, "checkpoint": dold.parts[0].meta.get("checkpoints", {}).get(label)},
           "stored_json": {"path": a.stored_json, "sha256": L.sha256(a.stored_json)}, "same_gpu_name": bool(dnew.parts[0].gpu == dold.parts[0].gpu), "measures": {}}
    worst_json, worst_part = 0.0, 0.0
    for meas in ("P_roll", "P_1", "u_law_roll", "u_law_one", "E1"):
        rows = {}
        for size, v in new[meas].items():
            sj = col.get(size, {}).get(meas, {}).get("value") if meas != "E1" or size in col else None
            sp = old[meas].get(size)
            rows[size] = {"re_evaluated": v, "stored_longer_json": sj, "stored_part_recomputed": sp, "abs_diff_to_longer_json": (None if sj is None else abs(v - sj)), "abs_diff_to_stored_part": (None if sp is None else abs(v - sp))}
            if meas != "E1":
                worst_json = max(worst_json, rows[size]["abs_diff_to_longer_json"] if sj is not None else float("inf"))
                worst_part = max(worst_part, rows[size]["abs_diff_to_stored_part"] if sp is not None else float("inf"))
        res["measures"][meas] = {"in_the_rule": meas != "E1", "sizes": rows, "largest_abs_diff_to_longer_json": max((r["abs_diff_to_longer_json"] for r in rows.values() if r["abs_diff_to_longer_json"] is not None), default=None),
                                 "largest_abs_diff_to_stored_part": max((r["abs_diff_to_stored_part"] for r in rows.values() if r["abs_diff_to_stored_part"] is not None), default=None)}
    # (c) the raw arrays of the label in the two parts
    raw = {}
    for key in sorted(k for k in dnew.parts[0].z if k.endswith(f"/{label}")):
        if key in dold.parts[0].z:
            x, y = dnew.parts[0].z[key], dold.parts[0].z[key]
            raw[key] = {"bit_equal": bool(x.shape == y.shape and x.dtype == y.dtype and x.tobytes() == y.tobytes()), "max_abs_diff": float(np.nanmax(np.abs(x.astype(np.float64) - y.astype(np.float64)))) if x.shape == y.shape and x.size else None}
        else:
            raw[key] = {"bit_equal": False, "max_abs_diff": None, "note": "not in the stored part"}
    res["raw_arrays"] = {"n_arrays": len(raw), "n_bit_equal": sum(1 for v in raw.values() if v["bit_equal"]), "largest_abs_diff": max((v["max_abs_diff"] for v in raw.values() if v["max_abs_diff"] is not None), default=None),
                         "different": {k: v for k, v in raw.items() if not v["bit_equal"]}}
    res["largest_abs_diff_to_longer_json"], res["largest_abs_diff_to_stored_part"] = worst_json, worst_part
    res["n_values_compared"] = sum(len(res["measures"][m]["sizes"]) for m in ("P_roll", "P_1", "u_law_roll", "u_law_one"))
    res["pass"] = bool(worst_json <= a.tol and worst_part <= a.tol and res["n_values_compared"] == 9 + 9 + 4 + 4)
    print(f"VS4 seed {a.seed}: {res['n_values_compared']} point values compared, largest |difference| to longer.json {worst_json:.3e}, to the stored part {worst_part:.3e}; raw arrays {res['raw_arrays']['n_bit_equal']} of {res['raw_arrays']['n_arrays']} bit-equal; "
          f"GPU {dnew.parts[0].gpu!r} (stored {dold.parts[0].gpu!r}); pass {res['pass']}")
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out + ".tmp", "w"), indent=1)
        os.replace(a.out + ".tmp", a.out)
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
