"""Completeness of the evaluation part of test B (Engineer's criteria "Checkpoints and evaluation (CB2, B2)": completeness, part and rc, evaluation code). CPU, numpy only. Numbers and pass flags.
  - the part has the six labels mid4_s0_e10, mid4_s0_e14, mid4_s0_e15, mid4_s3_e10, mid4_s3_e14, mid4_s3_e15 and the nine sizes, 100 episodes each (--max_eps for a smoke run)
  - the episode names of every size equal those of the Stage 0 part of the multisize test (the same test episodes)
  - the GPU name is the one that --expect_gpu says (default RTX 3090, the GPU of Stage 0 and of test B's training), the meta holds the table of labels and checkpoint paths (paths, sha256)
  - the rc file next to the npz is 0; the sha256 of cloth_size_eval2.py in the meta is the one of Stage 2 (--expect_sha prefix, default 55be0000)
usage: python check_complete_b.py <part.npz> [--rc <file>] [--out <json>] [--max_eps N]
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.environ["DINO_WORK"]
SIZES = ["a026", "a040", "a060", "a080", "ind", "a125", "a160", "a200", "a248"]
LABELS = [f"mid4_s{s}_e{e}" for s in (0, 3) for e in (10, 14, 15)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("part")
    ap.add_argument("--rc", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--max_eps", type=int, default=100)
    ap.add_argument("--expect_gpu", default="RTX 3090")
    ap.add_argument("--expect_sha", default="55be0000")
    ap.add_argument("--stage0_part", default=f"{ROOT}/runs/lab/cloth_multisize/stage0/eval/part_ind_only.npz")
    a = ap.parse_args()
    z, z0 = np.load(a.part), np.load(a.stage0_part)
    meta = json.loads(str(z["meta"]))
    res = {"part": os.path.abspath(a.part), "labels": sorted(meta["models"]), "labels_expected": LABELS, "sizes": [s for s in SIZES if f"{s}/kf" in z.files]}
    res["labels_ok"] = bool(sorted(meta["models"]) == sorted(LABELS))
    res["sizes_ok"] = bool(res["sizes"] == SIZES)
    res["episodes"] = {s: int(len(z[f"{s}/kf"])) for s in res["sizes"]}
    res["episodes_ok"] = bool(all(n == a.max_eps for n in res["episodes"].values()))
    res["names_equal_stage0"] = {s: bool(f"{s}/names" in z0.files and list(z[f"{s}/names"]) == list(z0[f"{s}/names"])[: len(z[f"{s}/names"])]) for s in res["sizes"]}
    res["names_ok"] = bool(all(res["names_equal_stage0"].values()))
    res["gpu_name"], res["gpu_ok"] = meta.get("gpu_name"), bool(meta.get("gpu_name") and a.expect_gpu in meta["gpu_name"] and "Ti" not in meta["gpu_name"].replace(a.expect_gpu, ""))
    res["checkpoints_in_meta"] = {k: {"path": v.get("path"), "sha256": v.get("sha256")} for k, v in meta.get("checkpoints", {}).items()}
    res["checkpoints_ok"] = bool(sorted(res["checkpoints_in_meta"]) == sorted(LABELS) and all(v["path"] and v["sha256"] for v in res["checkpoints_in_meta"].values()))
    res["script_sha256"] = meta.get("script_sha256")
    res["script_ok"] = bool(res["script_sha256"] and res["script_sha256"].startswith(a.expect_sha))
    rc = open(a.rc).read().strip() if a.rc and os.path.exists(a.rc) else None
    res["rc"], res["rc_ok"] = rc, (None if a.rc is None else bool(rc == "0"))
    res["pass"] = bool(res["labels_ok"] and res["sizes_ok"] and res["episodes_ok"] and res["names_ok"] and res["gpu_ok"] and res["checkpoints_ok"] and res["script_ok"] and res["rc_ok"] is not False)
    for k in ("labels_ok", "sizes_ok", "episodes_ok", "names_ok", "gpu_ok", "checkpoints_ok", "script_ok", "rc_ok", "pass"):
        print(f"{k}: {res[k]}")
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out + ".tmp", "w"), indent=1)
        os.replace(a.out + ".tmp", a.out)
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
