"""Completeness of an evaluation part of the 30-epoch runs (design 20261118_cloth_mid4_longer, request CL2; Engineer's check "Checkpoints and evaluation": completeness, part and rc, evaluation code).
CPU, numpy only. Numbers and pass flags. A new file: check_complete_b.py of test B is not changed (this is that check with the label set of a job as the argument).
  - the part has exactly the labels of the job and the nine sizes, 100 episodes each (--max_eps for a smoke run)
      job mid4:<seed>  mid4L_s<seed>_e<epoch> for epoch 10-15, 20, 25-30 (13)      job all9:<seed>  all9_s<seed>_e<epoch> for the same epochs
      job ctrl         mid4_s0_e14, mid4_s0_e15, mid4_s3_e14, mid4_s3_e15, mid4_s1_e15, mid4_s2_e15 (the original checkpoints, VL4)
  - the episode names of every size equal those of the Stage 0 part of the multisize test (the same test episodes)
  - the GPU name contains --expect_gpu (RTX 3090 Ti for GPU 0, RTX 3090 for GPU 1: "RTX 3090" without "Ti"), the meta holds the table of labels and checkpoint paths (paths, sha256)
  - the rc file next to the npz is 0; the sha256 of cloth_size_eval2.py in the meta is the one of Stage 2 (--expect_sha prefix, default 55be0000)
usage: python check_complete_l.py <part.npz> --job mid4:0|all9:1|ctrl [--rc <file>] [--out <json>] [--max_eps N] [--expect_gpu "RTX 3090 Ti"] [--labels l1,l2,...]
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.environ["DINO_WORK"]
SIZES = ["a026", "a040", "a060", "a080", "ind", "a125", "a160", "a200", "a248"]
EPOCHS = [10, 11, 12, 13, 14, 15, 20, 25, 26, 27, 28, 29, 30]
CTRL = ["mid4_s0_e14", "mid4_s0_e15", "mid4_s3_e14", "mid4_s3_e15", "mid4_s1_e15", "mid4_s2_e15"]


def labels_of(job, epochs=None):
    if job == "ctrl":
        return list(CTRL)
    tag, seed = job.split(":")
    return [f"{'mid4L' if tag == 'mid4' else 'all9'}_s{seed}_e{e}" for e in (epochs or EPOCHS)]


def gpu_ok(name, expect):
    """expect 'RTX 3090' must not be satisfied by 'RTX 3090 Ti'; an empty expectation skips the check (a CPU smoke run)"""
    if not expect:
        return True
    if not name or expect not in name:
        return False
    return bool("Ti" in expect or "Ti" not in name.replace(expect, ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("part")
    ap.add_argument("--job", required=True)
    ap.add_argument("--rc", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--max_eps", type=int, default=100)
    ap.add_argument("--sizes", default=",".join(SIZES), help="the sizes the part must have (a smoke run: fewer than nine)")
    ap.add_argument("--expect_gpu", default="RTX 3090 Ti")
    ap.add_argument("--expect_sha", default="55be0000")
    ap.add_argument("--labels", default=None, help="labels instead of those of the job (a test)")
    ap.add_argument("--epochs", default=None, help="the epochs of a run job (default 10-15, 20, 25-30; a smoke run has fewer)")
    ap.add_argument("--stage0_part", default=f"{ROOT}/runs/lab/cloth_multisize/stage0/eval/part_ind_only.npz")
    a = ap.parse_args()
    z, z0 = np.load(a.part), np.load(a.stage0_part)
    meta = json.loads(str(z["meta"]))
    want = a.labels.split(",") if a.labels else labels_of(a.job, [int(e) for e in a.epochs.split(",")] if a.epochs else None)
    res = {"part": os.path.abspath(a.part), "job": a.job, "labels": sorted(meta["models"]), "labels_expected": want, "sizes": [s for s in SIZES if f"{s}/kf" in z.files]}
    res["labels_ok"] = bool(sorted(meta["models"]) == sorted(want))
    res["sizes_ok"] = bool(res["sizes"] == [s for s in SIZES if s in a.sizes.split(",")])
    res["episodes"] = {s: int(len(z[f"{s}/kf"])) for s in res["sizes"]}
    res["episodes_ok"] = bool(all(n == a.max_eps for n in res["episodes"].values()))
    res["names_equal_stage0"] = {s: bool(f"{s}/names" in z0.files and list(z[f"{s}/names"]) == list(z0[f"{s}/names"])[: len(z[f"{s}/names"])]) for s in res["sizes"]}
    res["names_ok"] = bool(all(res["names_equal_stage0"].values()))
    res["gpu_name"], res["gpu_expected"] = meta.get("gpu_name"), a.expect_gpu
    res["gpu_ok"] = gpu_ok(meta.get("gpu_name"), a.expect_gpu)
    res["checkpoints_in_meta"] = {k: {"path": v.get("path"), "sha256": v.get("sha256")} for k, v in meta.get("checkpoints", {}).items()}
    res["checkpoints_ok"] = bool(sorted(res["checkpoints_in_meta"]) == sorted(want) and all(v["path"] and v["sha256"] for v in res["checkpoints_in_meta"].values()))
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
