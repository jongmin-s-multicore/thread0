"""VL4: the evaluation GPU of the 30-epoch runs gives the stored values (design 20261118_cloth_mid4_longer, 9.1 VL4; request CL2 small check). CPU, numpy only. Numbers and pass flags, no verdict.
The six original checkpoints (mid4 seed 0 and 3 epoch 14 and 15, seed 1 and 2 epoch 15) are evaluated again on the new evaluation GPU (the control part, labels mid4_s0_e14 ... mid4_s2_e15). This script computes
P_roll and P_1 (nine sizes), u_law (rollout and one step; sizes 0.26, 0.40, 2.00, 2.48) and the E1 share v (0.26, 0.40, 1.00, 2.00, 2.48) of those labels with the functions of test B (analyze_b.py: the same
bootstrap draws, the same reference numbers) and compares the point values with the stored ones: results/lab/cloth_mid4_seeds03/values/b.json (columns of seeds 0 and 3, reference_columns of seeds 1 and 2;
RTX 3090). pass = every |difference| <= --tol (0.01) for every label, size and measure. E1 is compared too (reported, not a condition). When VL4 does not pass the design moves the evaluation to
GPU 1 (RTX 3090) and Lab is told.
usage: python results/lab/cloth_mid4_longer/vl4_check_l.py [--parts <control part npz>[,<npz>]] [--tol 0.01] [--out results/lab/cloth_mid4_longer/values/vl4.json]
  --parts  the control part (default runs/lab/cloth_mid4_longer/leval/eval/part_ctrl.npz); a test can give part_b03.npz,part_mid4.npz (the stored parts: all differences 0)
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.environ["DINO_WORK"]
sys.path.insert(0, f"{ROOT}/results/lab/cloth_mid4_seeds03")
import analyze_b as AB  # noqa: E402  (imports analyze_ms, ms_design, ms_lib; adds mid4_s0 and mid4_s3 to ms_lib.RUNS)

L, DS = AB.L, AB.DS
CTRL = ["mid4_s0_e14", "mid4_s0_e15", "mid4_s3_e14", "mid4_s3_e15", "mid4_s1_e15", "mid4_s2_e15"]
MEASURES = ("P_roll", "P_1", "u_law_roll", "u_law_one", "v", "E1")
CONDITION = ("P_roll", "P_1", "u_law_roll", "u_law_one", "v")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--parts", default=f"{ROOT}/runs/lab/cloth_mid4_longer/leval/eval/part_ctrl.npz")
    ap.add_argument("--tol", type=float, default=0.01)
    ap.add_argument("--b_json", default=f"{ROOT}/results/lab/cloth_mid4_seeds03/values/b.json")
    ap.add_argument("--out", default=f"{ROOT}/results/lab/cloth_mid4_longer/values/vl4.json")
    a = ap.parse_args()
    parts = a.parts.split(",")
    data = L.Data(parts)
    labels = [l for l in CTRL if l in data.label]
    assert labels, f"none of the control labels in {parts}"
    ref = DS.reference_numbers(json.load(open(f"{ROOT}/results/cloth_sim_exp/results_seeds.json")))
    W = {s: (L.weights(len(data.reference_part(s).arr(s, "px/real")), L.B_RATIO, s), L.weights(len(data.reference_part(s).arr(s, "px/real")), L.B_MEAN, s)) for s in data.sizes}
    draws = AB.collect(data, labels, W)
    cols = {lab: AB.label_columns(draws[lab], ref) for lab in labels}
    b = json.load(open(a.b_json))
    res = {"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "script": os.path.abspath(__file__), "script_sha256": L.sha256(os.path.abspath(__file__)), "tolerance": a.tol,
           "parts": [{"path": p.path, "sha256": p.sha256, "gpu_name": p.gpu} for p in data.parts], "stored": {"b_json": {"path": a.b_json, "sha256": L.sha256(a.b_json)},
           "gpu_name_of_the_stored_values": b["inputs"]["b_part"]["gpu_name"]}, "labels": labels, "labels_missing": [l for l in CTRL if l not in labels], "per_label": {}}
    worst = {"diff": 0.0, "cell": None}
    cells = 0
    for lab in labels:
        stored = b["columns"].get(lab) or b["reference_columns"].get(lab)
        assert stored, f"{lab}: not in b.json columns or reference_columns"
        per = {}
        for meas in MEASURES:
            diffs = {}
            for size, c in cols[lab].items():
                if meas in c and size in stored and meas in stored[size]:
                    diffs[size] = abs(c[meas]["value"] - stored[size][meas]["value"])
            if diffs:
                s_worst = max(diffs, key=diffs.get)
                per[meas] = {"max_abs_diff": diffs[s_worst], "worst_size": s_worst, "sizes_compared": len(diffs), "all_within_tol": bool(max(diffs.values()) <= a.tol), "diff_by_size": diffs}
                cells += len(diffs)
                if meas in CONDITION and diffs[s_worst] > worst["diff"]:
                    worst = {"diff": diffs[s_worst], "cell": f"{lab} {s_worst} {meas}"}
        res["per_label"][lab] = per
    res["cells_compared"] = cells
    res["largest_abs_diff_of_the_condition_measures"] = worst
    res["pass"] = bool(not res["labels_missing"] and all(per[m]["all_within_tol"] for per in res["per_label"].values() for m in CONDITION if m in per) and all(m in per for per in res["per_label"].values() for m in CONDITION))
    for lab, per in res["per_label"].items():
        print(f"{lab}: " + ", ".join(f"{m} {per[m]['max_abs_diff']:.2e} ({per[m]['worst_size']})" for m in MEASURES if m in per))
    print(f"VL4 {'pass' if res['pass'] else 'NOT pass'}: largest |difference| of P_roll, P_1, u_law, v {worst['diff']:.3e} at {worst['cell']} (tolerance {a.tol}); GPU of the control {[p.gpu for p in data.parts]} against {res['stored']['gpu_name_of_the_stored_values']}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(AB.AM.clean(res), open(a.out + ".tmp", "w"), indent=1, allow_nan=False)
    os.replace(a.out + ".tmp", a.out)
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
