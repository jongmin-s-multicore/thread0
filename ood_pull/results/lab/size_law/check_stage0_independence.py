#!/usr/bin/env python3
"""CC2: Stage 0 does not look at the model's predictions (Engineer's criteria "Stage 0 이 model 의 예측을 보지 않음" (b)).
Makes a copy of the checkpoint whose predictor tensors are all zero (the other tensors are those of the original: encoder, decoder, encoders of proprio and action), runs stage0_check.py on the same pilot data with the
original and with the zeroed checkpoint (same device, same arguments) and compares the two stage0.json files: every value must be equal (the time, run time, checkpoint path and sha256 and environment are left out).
usage: python check_stage0_independence.py --root <data root with the pilot splits> --names a020 --pilot_n 2 [--scales f.json] [--device cpu] [--checkpoint train_cloth_sim_h1f5:15] --work <scratch dir> --out <result.json>
(the python of thread0 with `source repro/env.sh`, DINO_TRAIN set.) rc 0 when the two files are equal."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ["DINO_WORK"] + "/thread0")  # the checkpoints hold pickled modules of the repo (models.*, datasets.*)
SKIP = {"time_utc", "seconds", "checkpoint", "environment", "script_sha256"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def leaves(x, path=""):
    if isinstance(x, dict):
        for k, v in x.items():
            if not path and k in SKIP:
                continue
            yield from leaves(v, f"{path}.{k}" if path else k)
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, f"{path}[{i}]")
    else:
        yield path, x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--names", default="a020")
    ap.add_argument("--pilot_n", type=int, default=20)
    ap.add_argument("--scales", default="")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--checkpoint", default="train_cloth_sim_h1f5:15")
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    name, epoch = args.checkpoint.split(":")
    src = Path(os.environ["DINO_TRAIN"]) / "outputs" / name
    work = Path(args.work)
    dst = work / "outputs" / name
    (dst / "checkpoints").mkdir(parents=True, exist_ok=True)
    shutil.copy(src / "hydra.yaml", dst / "hydra.yaml")
    ck = torch.load(src / "checkpoints" / f"model_{epoch}.pth", map_location="cpu", weights_only=False)
    n_pred = sum(p.numel() for p in ck["predictor"].parameters())
    n_nonzero_before = sum(int((p != 0).sum()) for p in ck["predictor"].parameters())
    for p in ck["predictor"].parameters():
        p.data.zero_()
    n_nonzero_after = sum(int((p != 0).sum()) for p in ck["predictor"].parameters())
    zpath = dst / "checkpoints" / f"model_{epoch}.pth"
    torch.save(ck, zpath)
    info = {"original": str(src / "checkpoints" / f"model_{epoch}.pth"), "original_sha256": sha256(src / "checkpoints" / f"model_{epoch}.pth"), "zeroed": str(zpath), "zeroed_sha256": sha256(zpath),
            "predictor_parameters": int(n_pred), "predictor_nonzero_before": n_nonzero_before, "predictor_nonzero_after": n_nonzero_after,
            "other_keys_unchanged": sorted(k for k in ck if k != "predictor")}
    runs = {}
    for tag, dino_train in (("original", os.environ["DINO_TRAIN"]), ("zero_predictor", str(work))):
        out = work / f"stage0_{tag}.json"
        cmd = [sys.executable, os.path.join(HERE, "stage0_check.py"), "--root", args.root, "--names", args.names, "--pilot_n", str(args.pilot_n), "--device", args.device, "--checkpoint", args.checkpoint,
               "--out", str(out)] + (["--scales", args.scales] if args.scales else [])
        cp = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "DINO_TRAIN": dino_train})
        runs[tag] = {"rc": cp.returncode, "out": str(out), "tail": cp.stdout.strip().splitlines()[-2:] if cp.returncode == 0 else cp.stderr[-400:]}
    ok = all(r["rc"] == 0 for r in runs.values())
    diff = []
    if ok:
        a = dict(leaves(json.load(open(runs["original"]["out"]))))
        b = dict(leaves(json.load(open(runs["zero_predictor"]["out"]))))
        diff = [(k, a.get(k, "<absent>"), b.get(k, "<absent>")) for k in sorted(set(a) | set(b)) if a.get(k, "<absent>") != b.get(k, "<absent>")]
        n_leaves = len(a)
    else:
        n_leaves = 0
    res = {"made_by": "check_stage0_independence.py", "checkpoint": info, "runs": runs, "leaves_compared": n_leaves, "differences": [list(map(str, d)) for d in diff[:20]], "n_differences": len(diff),
           "pass": bool(ok and not diff and n_nonzero_before > 0 and n_nonzero_after == 0)}
    json.dump(res, open(args.out, "w"), indent=1)
    print(f"predictor tensors zeroed ({n_pred} parameters, nonzero {n_nonzero_before} -> {n_nonzero_after}); runs rc {[r['rc'] for r in runs.values()]}; {n_leaves} values compared, {len(diff)} differ -> "
          f"{'PASS' if res['pass'] else 'FAIL'}")
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
