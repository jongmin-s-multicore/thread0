"""Check that the Enc->Dec cloth pixels of an evaluation part (px/real and px/recon of cloth_size_eval2.py / cloth_size_eval3.py) are the numbers that results/lab/size_law/stage0_check.py computes (its function
real_and_recon: the dataset transform of the evaluation, encode_obs, decode_obs, cloth(to_u8(.)) of the 13 model frames), on the same episodes (request of the coordinator and the Engineer, 2026-11-19; Coder).
It imports real_and_recon from stage0_check.py (read only; the file is not changed and its outputs are not read) and runs it on a split, then compares with the arrays of the npz: px/real and px/recon (n, 13) bit for bit
(NaN positions equal) and the episode names. CPU; cwd = thread0 with the env sourced (the checkpoints hold pickled modules of the repo).
usage: python check_recon_same.py --npz <eval npz> --size a026 --split a026_test --model train_cloth_sim_h1f5:15 [--root <data root>] [--max_eps 5] [--out <json>]
Exit code 0 when the arrays and the names are equal, 1 otherwise.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "repro", "eval"))
sys.path.insert(0, os.environ["DINO_WORK"] + "/results/lab/size_law")
from cloth_size_eval import load_model  # noqa: E402
import stage0_check as S0  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--npz", required=True)
    ap.add_argument("--size", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--model", required=True, help="<model name>:<epoch>")
    ap.add_argument("--root", default=None)
    ap.add_argument("--max_eps", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    name, ep = a.model.split(":")
    model, cfg = load_model(name, int(ep), a.device)
    root = a.root or cfg.env.dataset.data_path
    with torch.no_grad():
        real, rec, _, names = S0.real_and_recon(model, cfg, root, a.split, a.device, a.max_eps)
    z = np.load(a.npz)
    zr, zc, zn = z[f"{a.size}/px/real"], z[f"{a.size}/px/recon"], [str(x) for x in z[f"{a.size}/names"]]
    res = {"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "npz": a.npz, "size": a.size, "split": a.split, "model": a.model, "root": root, "device": a.device,
           "episodes": len(names), "shape_real_and_recon": list(real.shape), "shape_npz": list(zr.shape),
           "px_real_equal": bool(real.shape == zr.shape and np.array_equal(real, zr, equal_nan=True)), "px_recon_equal": bool(rec.shape == zc.shape and np.array_equal(rec, zc, equal_nan=True)),
           "names_equal": bool(names == zn[: len(names)] and len(zn) == len(names))}
    res["max_abs_difference_real"] = float(np.nanmax(np.abs(real - zr))) if real.shape == zr.shape else None
    res["max_abs_difference_recon"] = float(np.nanmax(np.abs(rec - zc))) if rec.shape == zc.shape else None
    res["pass"] = bool(res["px_real_equal"] and res["px_recon_equal"] and res["names_equal"])
    print(f"{a.size} {a.split}: {res['episodes']} episodes; px/real equal {res['px_real_equal']} (max abs difference {res['max_abs_difference_real']}); px/recon equal {res['px_recon_equal']} "
          f"(max abs difference {res['max_abs_difference_recon']}); names equal {res['names_equal']}; pass {res['pass']}")
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out + ".tmp", "w"), indent=1)
        os.replace(a.out + ".tmp", a.out)
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
