"""CC3 small check: cloth_size_eval3.py against cloth_size_eval2.py (design results/lab/design/20261119_size_conservation_law/design.md 11 CC3; Engineer's L0 row "CC3 평가 script"; Coder 2026-11-19).
CPU, numpy only. Numbers and pass flags, no verdict.
Inputs: three npz files of the same checkpoint, split and episodes on the same device: --old (cloth_size_eval2.py), --new0 (cloth_size_eval3.py --start_step 0), --new4 (cloth_size_eval3.py --start_step 4).
Checks:
  EQ  --new0 against --old: the same set of keys, and for every key but `meta` the same dtype and shape, the same values bit for bit (NaN positions equal; max abs difference reported). `meta` (a json string):
      the fields that eval3 adds are listed; the fields that differ in value are listed (script, script_sha256, args, elapsed_s are expected to differ); every other field equals the one of --old. The sha256 of eval2 in
      --old is the one of the design (prefix 55be0000).
  S4  --new4: the same key set as --old; for every rollout key (px, iou, cx, cy, bpx, bx, by, mse, mmse, zr of every label) the steps 0-4 are NaN and the steps 5-12 are not all NaN (px: none NaN);
      the step-5 prediction equals the one-step prediction from the real step-4 frame: px/<m> at step 5 equals ahead1/<m> at step 5 (pixel counts, difference 0) in every episode;
      the keys that do not depend on where the rollout starts are the same arrays as in --new0: px/real, px/recon, iou/recon, cx|cy|bpx|bx|by/{real, recon}, ahead1/<m>, ahead5/<m>, z1/<m>, zb/<m>, zc/<m>, the one-step
      centres, z1/copy; the meta says start_step 4.
usage: python check_cc3.py --old <npz> --new0 <npz> --new4 <npz> [--out <json>]
Exit code 0 when every check passes, 1 otherwise.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROLLOUT = ("px", "iou", "cx", "cy", "bpx", "bx", "by", "mse", "mmse", "zr")
UNCHANGED_PREFIX = ("px/real", "px/recon", "iou/recon", "ahead1/", "ahead5/", "z1/", "zb/", "zc/", "z1/copy", "cx1/", "cy1/", "bpx1/", "bx1/", "by1/")
UNCHANGED_KINDS = ("real", "recon")


def load(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


def meta_of(d):
    return json.loads(str(d["meta"]))


def same_bits(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def max_abs(a, b):
    if a.dtype.kind in "fc" and b.shape == a.shape:
        m = ~(np.isnan(a) & np.isnan(b))
        d = np.abs(a.astype(np.float64) - b.astype(np.float64))
        d = np.where(m, d, 0.0)
        return float(np.nanmax(d)) if d.size else 0.0
    return 0.0 if np.array_equal(a, b) else float("nan")


def is_unchanged(key):
    parts = key.split("/", 2)  # <size>/<family>/<label>
    fam = "/".join(parts[1:])
    if fam in ("px/real", "px/recon", "iou/recon", "z1/copy") or any(fam == f"{k}/{kind}" for k in ("cx", "cy", "bpx", "bx", "by") for kind in UNCHANGED_KINDS):
        return True
    return any(fam.startswith(p) for p in ("ahead1/", "ahead5/", "z1/", "zb/", "zc/", "cx1/", "cy1/", "bpx1/", "bx1/", "by1/")) and fam != "z1/copy"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--old", required=True)
    ap.add_argument("--new0", required=True)
    ap.add_argument("--new4", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--start", type=int, default=4)
    a = ap.parse_args()
    old, n0, n4 = load(a.old), load(a.new0), load(a.new4)
    mo, m0, m4 = meta_of(old), meta_of(n0), meta_of(n4)
    res = {"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "script": os.path.abspath(__file__), "old": a.old, "new0": a.new0, "new4": a.new4, "eq": {}, "s4": {}}
    # EQ
    eq = res["eq"]
    eq["keys_equal"] = bool(set(old) == set(n0))
    eq["keys_only_in_old"], eq["keys_only_in_new"] = sorted(set(old) - set(n0)), sorted(set(n0) - set(old))
    per_key, bad = {}, []
    for k in sorted(set(old) & set(n0)):
        if k == "meta":
            continue
        ok_bits = same_bits(old[k], n0[k])
        ok_eq = bool(old[k].shape == n0[k].shape and np.array_equal(old[k], n0[k], equal_nan=True)) if old[k].dtype.kind in "fc" else bool(np.array_equal(old[k], n0[k]))
        per_key[k] = {"dtype": str(old[k].dtype), "shape": list(old[k].shape), "bit_equal": ok_bits, "equal": ok_eq, "max_abs_difference": max_abs(old[k], n0[k])}
        if not (ok_bits and ok_eq):
            bad.append(k)
    eq["n_keys_compared"] = len(per_key)
    eq["keys_not_equal"] = bad
    eq["largest_max_abs_difference"] = max((v["max_abs_difference"] for v in per_key.values()), default=0.0)
    eq["all_arrays_bit_equal"] = bool(not bad and per_key)
    eq["per_key"] = per_key
    added = sorted(set(m0) - set(mo))
    differ = sorted(k for k in set(m0) & set(mo) if m0[k] != mo[k])
    eq["meta_fields_added_by_eval3"] = added
    eq["meta_fields_with_other_values"] = differ
    eq["meta_other_fields_equal"] = bool(set(differ) <= {"script", "script_sha256", "args", "elapsed_s"} and not (set(mo) - set(m0)))
    eq["meta_checkpoints_equal"] = bool(mo["checkpoints"] == m0["checkpoints"])
    eq["eval2_sha256"] = mo.get("script_sha256")
    eq["eval2_sha256_is_the_designs"] = bool(str(mo.get("script_sha256", "")).startswith("55be0000"))
    eq["eval3_sha256"] = m0.get("script_sha256")
    eq["eval3_imported_scripts"] = m0.get("imported_scripts")
    eq["start_step_of_new0"] = m0.get("start_step")
    eq["pass"] = bool(eq["keys_equal"] and eq["all_arrays_bit_equal"] and eq["meta_other_fields_equal"] and eq["meta_checkpoints_equal"] and eq["eval2_sha256_is_the_designs"] and m0.get("start_step") == 0)
    # S4
    s4 = res["s4"]
    s = a.start
    s4["keys_equal_to_old"] = bool(set(n4) == set(old))
    labels = sorted(m4["models"])
    sizes = m4["sizes"]
    rows, bad_nan, bad_step5, bad_unch, finite_px = [], [], [], [], []
    for size in sizes:
        for lab in labels:
            for fam in ROLLOUT:
                k = f"{size}/{fam}/{lab}"
                arr = n4[k]
                nan_before = bool(np.isnan(arr[:, : s + 1]).all())
                after_has_values = bool(not np.isnan(arr[:, s + 1 :]).all())
                rows.append({"key": k, "steps_0_to_%d_nan" % s: nan_before, "steps_after_not_all_nan": after_has_values})
                if not (nan_before and after_has_values):
                    bad_nan.append(k)
            px = n4[f"{size}/px/{lab}"]
            if np.isnan(px[:, s + 1 :]).any():
                finite_px.append(f"{size}/{lab}")
            a1 = n4[f"{size}/ahead1/{lab}"]
            d5 = np.abs(n4[f"{size}/px/{lab}"][:, s + 1] - a1[:, s + 1])
            s4.setdefault("step5_px_difference", {})[f"{size}/{lab}"] = {"px_rollout_from_step4": n4[f"{size}/px/{lab}"][:, s + 1].tolist(), "px_one_step_ahead1": a1[:, s + 1].tolist(), "max_abs_difference": float(np.max(d5))}
            if float(np.max(d5)) != 0.0:
                bad_step5.append(f"{size}/{lab}")
    for k in sorted(set(n4) & set(n0)):
        if k == "meta" or not is_unchanged(k):
            continue
        if not same_bits(n4[k], n0[k]):
            bad_unch.append(k)
    s4["n_unchanged_keys_compared"] = int(sum(1 for k in set(n4) & set(n0) if k != "meta" and is_unchanged(k)))
    s4["steps_0_to_4_nan_and_5_to_12_not_all_nan"] = bool(not bad_nan)
    s4["keys_failing_the_nan_pattern"] = bad_nan
    s4["px_has_no_nan_at_steps_5_to_12"] = bool(not finite_px)
    s4["step5_prediction_equals_one_step_from_real_step4_px_difference_0"] = bool(not bad_step5)
    s4["keys_that_do_not_depend_on_the_start_are_the_same_as_start_0"] = bool(not bad_unch)
    s4["unchanged_keys_that_differ"] = bad_unch
    s4["meta_start_step"] = m4.get("start_step")
    s4["rollout_key_rows"] = rows
    s4["pass"] = bool(s4["keys_equal_to_old"] and not bad_nan and not finite_px and not bad_step5 and not bad_unch and m4.get("start_step") == s)
    res["pass"] = bool(eq["pass"] and s4["pass"])
    print(f"EQ  keys equal: {eq['keys_equal']}; {eq['n_keys_compared']} arrays compared, bit equal for all: {eq['all_arrays_bit_equal']} (largest max abs difference {eq['largest_max_abs_difference']}); meta: added {added}, other values in {differ}, rest equal {eq['meta_other_fields_equal']}; eval2 sha256 {str(eq['eval2_sha256'])[:12]}... is the design's: {eq['eval2_sha256_is_the_designs']}; pass {eq['pass']}")
    print(f"S4  same keys as eval2: {s4['keys_equal_to_old']}; steps 0-{s} NaN and later steps not all NaN for every rollout key: {s4['steps_0_to_4_nan_and_5_to_12_not_all_nan']}; px finite at steps {s+1}-12: {s4['px_has_no_nan_at_steps_5_to_12']}; step {s+1} prediction = one-step from the real step {s} frame (px difference 0): {s4['step5_prediction_equals_one_step_from_real_step4_px_difference_0']}; start-independent keys equal to start 0: {s4['keys_that_do_not_depend_on_the_start_are_the_same_as_start_0']} ({s4['n_unchanged_keys_compared']} arrays); pass {s4['pass']}")
    print(f"pass: {res['pass']}")
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out + ".tmp", "w"), indent=1)
        os.replace(a.out + ".tmp", a.out)
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
