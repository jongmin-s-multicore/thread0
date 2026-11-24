"""Small checks of repro/eval/cloth_size_eval2.py output (request C2 of results/lab/design/20261112_cloth_multisize/design.md; checks PC1, PC2 and the
cell part of PC7 of results/lab/shared/engineer/20261112_cloth_multisize.md). Coder, 2026-11-12. CPU, numpy only. Numbers and pass flags, no verdict.

usage (from the work root $DINO_WORK; le-wm/.venv/bin/python -I)
  check_eval.py old <new.npz> [<new2.npz> ...] [--old results/cloth_sim_exp/eval_all_seeds.npz] [--out <json>]
      old keys of the new file(s) against the old evaluation: for every size and every ep15 label (<run>_e15 against the old label <run>) the first N episodes of
      the new file (N = episodes in it) against the same episodes of the old file, key family by key family.
        families, exact:  px, ahead1, ahead5, iou (pixel counts and ratios of integer counts), px/real, px/recon, iou/recon
        families, float:  z1, zr, mse, mmse, z1/copy (relative difference <= 1e-5 per cell)
      per size, label and family (Engineer's list): cells, cells whose NaN positions differ, cells that differ, max abs difference, max relative difference, all equal
      (bitwise, NaN equal), tolerance used, pass, GPU name, script commit and sha256. Pass is decided only when the new file was made on the GPU type that made the
      old size (the old evaluation used RTX 3090 for a026-ind and RTX 3090 Ti for a125-a248); otherwise pass is null and the aggregates decide: P_roll, P_1 and E1
      of the same episodes computed from both files by the same formulas, tolerance 2e-4 (PC1-b). A file made on a CPU has pass null everywhere (smoke test only).
  check_eval.py new <new.npz> [<new2.npz> ...] [--out <json>]
      new keys (PC2): names and shapes of the keys of Appendix A.2, NaN at step 0 of the one-step keys, centre NaN exactly where the pixel count is below 6, centres in
      0-224, token identity |z1 - (z1/copy - 2 zb + zc)| <= 1e-4 z1/copy at every defined cell (steps 1-12). The sum of squared real changes is z1/copy itself
      (the file has no second key for it).
Exit code 0 when no pass flag is false, 1 when a pass flag is false (PC1-a cells on the same GPU type, or the new keys), 3 when only the PC1-b aggregates of a size made on
another GPU type differ by more than 2e-4 (the Engineer does not count that as a code error), 2 for an unusable file.
"""
import argparse
import json
import os
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ms_lib as L  # noqa: E402

EXACT = ("px", "ahead1", "ahead5", "iou")
FLOAT = ("z1", "zr", "mse", "mmse")
GPU_OLD = {s: ("RTX 3090" if s in ("a026", "a040", "a060", "a080", "ind") else "RTX 3090 Ti") for s in L.SIZES}
MIN_PX = 6


def gtype(name):
    return None if not name or name == "cpu" else ("RTX 3090 Ti" if "3090 Ti" in name else "RTX 3090" if "3090" in name else name)


def same_nan(a, b):
    return np.isnan(a) == np.isnan(b)


def compare(a, b, exact):
    """cells, nan-position differences, differing cells, max abs, max rel, all equal"""
    nan_diff = int((~same_nan(a, b)).sum())
    m = ~np.isnan(a) & ~np.isnan(b)
    d = np.abs(a[m] - b[m])
    rel = d / np.maximum(np.abs(b[m]), 1e-300)
    differ = int((d > 0).sum()) if exact else int((rel > 1e-5).sum())
    return {"cells": int(a.size), "nan_position_differences": nan_diff, "differing_cells": differ + nan_diff, "max_abs": float(d.max()) if d.size else 0.0, "max_rel": float(rel.max()) if d.size else 0.0,
            "all_equal": bool(np.array_equal(a, b, equal_nan=True)), "tolerance": "identical" if exact else "relative 1e-5"}


def aggregates(z, size, label, n):
    """P_roll, P_1, E1 over the first n episodes of one label of a file (the formulas of analyze_seeds.py)"""
    g = lambda k: z[f"{size}/{k}"].astype(float)[:n]
    real = g("px/real")
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # step 0 of the one-step arrays is NaN in every episode
        pr = np.nanmean(g(f"px/{label}"), 0)[1:13].sum() / np.nanmean(real, 0)[1:13].sum()
        p1 = np.nanmean(g(f"ahead1/{label}"), 0)[2:13].sum() / np.nanmean(real, 0)[2:13].sum()
        e1 = (np.nanmean(g(f"z1/{label}")[:, 1:13], 1) / np.nanmean(g("z1/copy")[:, 1:13], 1)).mean()
    return {"P_roll": float(pr), "P_1": float(p1), "E1": float(e1)}


def run_old(paths, old_path):
    old = np.load(old_path)
    out, bad = {"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "old_file": os.path.abspath(old_path), "old_sha256": L.sha256(old_path), "files": [], "sizes": {}}, 0
    bad_b = 0
    for p in paths:
        part = L.Part(p)
        meta = part.meta
        out["files"].append({"path": part.path, "sha256": part.sha256, "gpu_name": part.gpu, "script": meta.get("script"), "script_sha256": meta.get("script_sha256"), "git_head": meta.get("git_head"),
                             "labels": meta["models"], "checkpoints": meta.get("checkpoints")})
        for size in part.sizes:
            n = len(part.z[f"{size}/kf"])
            S = out["sizes"].setdefault(size, {})
            S["structure"] = {"names_equal_first_n": bool((part.z[f"{size}/names"] == old[f"{size}/names"][:n]).all()), "kf_equal_first_n": bool((part.z[f"{size}/kf"] == old[f"{size}/kf"][:n]).all()), "episodes": n}
            same = gtype(part.gpu) == GPU_OLD[size] if gtype(part.gpu) else None
            for fam in ("px/real", "px/recon", "iou/recon", "z1/copy"):
                c = compare(part.z[f"{size}/{fam}"].astype(float), old[f"{size}/{fam}"].astype(float)[:n], fam != "z1/copy")
                c["pass"] = None if same is None else (bool(c["differing_cells"] == 0) if same else None)
                S.setdefault("shared", {})[fam] = c
            for lab, (name, ep) in meta["models"].items():
                run, ep_ = L.parse_label(lab, meta["models"])
                if ep_ != 15 or run not in L.RUNS:
                    S.setdefault("skipped_labels", []).append({"label": lab, "reason": "the old evaluation has epoch 15 only" if ep_ != 15 else "unknown run"})
                    continue
                fams, missing = {}, []
                for fam in EXACT + FLOAT:
                    if f"{size}/{fam}/{run}" not in old.files:
                        continue
                    if f"{size}/{fam}/{lab}" not in part.z:
                        if not (fam == "ahead5" and meta.get("no_ahead5")):  # --no_ahead5 leaves out ahead5 only
                            missing.append(fam)
                        continue
                    new_a_, old_a_ = part.z[f"{size}/{fam}/{lab}"].astype(float), old[f"{size}/{fam}/{run}"].astype(float)[:n]
                    if new_a_.shape != old_a_.shape:
                        missing.append(f"{fam} (shape {new_a_.shape} against {old_a_.shape})")
                        continue
                    c = compare(new_a_, old_a_, fam in EXACT)
                    c["pass"] = None if same is None else (bool(c["differing_cells"] == 0) if same else None)
                    fams[fam] = c
                bad += len(missing)
                new_a = aggregates(part.z, size, lab, n)
                old_a = aggregates(old, size, run, n)
                agg = {k: {"new": new_a[k], "old": old_a[k], "abs_diff": abs(new_a[k] - old_a[k]), "tolerance": 2e-4, "pass": bool(abs(new_a[k] - old_a[k]) <= 2e-4)} for k in new_a}
                S.setdefault("labels", {})[lab] = {"old_label": run, "same_gpu_type": same, "gpu_name": part.gpu, "families": fams, "missing_old_keys": missing, "aggregates_pc1b": agg}
                for c in fams.values():
                    bad += c["pass"] is False
                if same is False:
                    bad_b += any(not a["pass"] for a in agg.values())
            bad += any(c["pass"] is False for c in S.get("shared", {}).values())
    out["pass_false_count"], out["pc1b_aggregate_fail_count"] = int(bad), int(bad_b)
    return out, bad, bad_b


def run_new(paths):
    out, bad = {"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "files": [], "sizes": {}}, 0
    for p in paths:
        part = L.Part(p)
        out["files"].append({"path": part.path, "sha256": part.sha256, "gpu_name": part.gpu})
        for size in part.sizes:
            n = len(part.z[f"{size}/kf"])
            R = out["sizes"].setdefault(size, {})
            for kind in ["real", "recon"] + part.labels:
                fam = {}
                names = [f"{k}/{kind}" for k in ("cx", "cy", "bpx", "bx", "by")] + ([f"{k}1/{kind}" for k in ("cx", "cy", "bx", "by")] + [f"bpx1/{kind}", f"zb/{kind}", f"zc/{kind}"] if kind in part.labels else [])
                missing = [k for k in names if f"{size}/{k}" not in part.z]
                shape_bad = [k for k in names if f"{size}/{k}" in part.z and part.z[f"{size}/{k}"].shape != (n, 13)]
                fam["missing_keys"], fam["wrong_shape_keys"] = missing, shape_bad
                if not missing:
                    # NaN rule: the centre is NaN exactly where the pixel count is below 6
                    rule = {}
                    pairs = {"cloth": ("px", "cx", "cy"), "blue": ("bpx", "bx", "by")}
                    for obj, (pxk, cxk, cyk) in pairs.items():
                        pxs = {"real": f"px/real", "recon": "px/recon"}.get(kind, f"px/{kind}") if obj == "cloth" else f"bpx/{kind}"
                        cx, cy, px = part.arr(size, f"{cxk}/{kind}"), part.arr(size, f"{cyk}/{kind}"), part.arr(size, pxs)
                        viol = int(((np.isnan(cx) != (px < MIN_PX)) | (np.isnan(cy) != (px < MIN_PX))).sum())
                        rule[f"{obj}_rollout_or_frame"] = {"cells_violating_nan_rule": viol, "min": float(np.nanmin(np.concatenate([cx.ravel(), cy.ravel()]))), "max": float(np.nanmax(np.concatenate([cx.ravel(), cy.ravel()])))}
                        if kind in part.labels:
                            cx1, cy1 = part.arr(size, f"{cxk}1/{kind}"), part.arr(size, f"{cyk}1/{kind}")
                            px1 = part.arr(size, f"ahead1/{kind}") if obj == "cloth" else part.arr(size, f"bpx1/{kind}")
                            k0 = bool(np.isnan(cx1[:, 0]).all() and np.isnan(cy1[:, 0]).all() and np.isnan(px1[:, 0]).all())
                            v1 = int(((np.isnan(cx1[:, 1:]) != (px1[:, 1:] < MIN_PX)) | (np.isnan(cy1[:, 1:]) != (px1[:, 1:] < MIN_PX))).sum())
                            rule[f"{obj}_one_step"] = {"cells_violating_nan_rule": v1, "nan_at_step_0": k0, "min": float(np.nanmin(np.concatenate([cx1.ravel(), cy1.ravel()]))), "max": float(np.nanmax(np.concatenate([cx1.ravel(), cy1.ravel()])))}
                    fam["rule"] = rule
                    ok_range = all(0 <= v["min"] and v["max"] <= 224 for v in rule.values())
                    fam["pass"] = bool(not missing and not shape_bad and all(v["cells_violating_nan_rule"] == 0 for v in rule.values()) and ok_range
                                       and all(v.get("nan_at_step_0", True) for v in rule.values()))
                    if kind in part.labels:
                        z1, cp, zb, zc = part.arr(size, f"z1/{kind}"), part.arr(size, "z1/copy"), part.arr(size, f"zb/{kind}"), part.arr(size, f"zc/{kind}")
                        m = ~np.isnan(z1[:, 1:13]) & ~np.isnan(cp[:, 1:13])
                        res = np.abs(z1[:, 1:13] - (cp[:, 1:13] - 2 * zb[:, 1:13] + zc[:, 1:13]))[m] / cp[:, 1:13][m]
                        fam["token_identity"] = {"cells": int(m.sum()), "max_relative_residual": float(res.max()), "tolerance": 1e-4, "pass": bool(res.max() <= 1e-4), "zb_zc_nan_at_step_0": bool(np.isnan(zb[:, 0]).all() and np.isnan(zc[:, 0]).all())}
                        fam["pass"] = bool(fam["pass"] and fam["token_identity"]["pass"] and fam["token_identity"]["zb_zc_nan_at_step_0"])
                else:
                    fam["pass"] = False
                R[kind] = fam
                bad += fam["pass"] is False
    out["pass_false_count"] = int(bad)
    return out, bad, 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("old", "new"))
    ap.add_argument("files", nargs="+")
    ap.add_argument("--old", default=os.path.join(L.ROOT, "results", "cloth_sim_exp", "eval_all_seeds.npz"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    try:
        out, bad, bad_b = run_old(a.files, a.old) if a.mode == "old" else run_new(a.files)
    except (KeyError, OSError, ValueError) as e:
        print(f"check_eval: unusable file: {type(e).__name__}: {e}", file=sys.stderr)
        sys.exit(2)
    out["script"], out["script_sha256"], out["mode"] = os.path.basename(__file__), L.sha256(os.path.abspath(__file__)), a.mode
    if a.out:
        with open(a.out + ".tmp", "w") as f:
            json.dump(out, f, indent=1, allow_nan=False)
        os.replace(a.out + ".tmp", a.out)
    print(f"check_eval {a.mode}: {sum(len(s.get('labels', s)) for s in out['sizes'].values())} entries, pass false: {bad}, PC1-b aggregate failures: {bad_b}" + (f" -> {a.out}" if a.out else ""))
    sys.exit(1 if bad else 3 if bad_b else 0)


if __name__ == "__main__":
    main()
