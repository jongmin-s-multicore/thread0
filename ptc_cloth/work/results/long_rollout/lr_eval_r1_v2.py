"""Long rollout: the narrative row R1 for seeds 0, 1, 2 (Lab 2026-12-09; Coder2). dino_wm env, GPU, cwd thread0-clothsize with repro/env.sh sourced.

lr_eval.py (SHA256SUMS_lr_eval) and lr_eval_r1.py (SHA256SUMS_lr_eval_r1 04af9ebd, passed) are imported unchanged. The only changes against lr_eval_r1.py:
  seed    --seed 0, 1 or 2: run train_runs/ptc_mech/R1_s<k> step 61,170, V-repro against runs/ptc_mech/eval/R1_s<k>_e30.npz, output <LR_RUNS>/eval/R1_s<k>.npz
  list    the checkpoint's sha256 must equal Hardware's list runs/lab/hardware/pm/lists/R1_s<k>_train.sha256 (as seed 0; no list: stop). meta
          "checkpoint_record" names the list and its sha256.
--compare NEW REF (CPU, numpy only): a seed-0 file of this code against the stored R1_s0.npz of lr_eval_r1.py. passed = the same keys, names, NaN places and
checkpoint, both V-repro passed, roll_mean within relative 1e-4, video tokens within 1e-3, per set the summed px within relative 1e-3. exact_equal says whether
every array is bit-equal. No value is printed.
usage: python results/long_rollout/lr_eval_r1_v2.py --seed 1 [--sizes ...] [--device cuda] [--workers 8] [--bs 10] [--max_eps 0] [--out ...]
       python results/long_rollout/lr_eval_r1_v2.py --compare NEW REF [--out_json ...]
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lr_eval as E  # noqa: E402  (passed, unchanged)
import lr_eval_r1 as V1  # noqa: E402  (passed, unchanged)

ROOT = E.ROOT
TRAIN = Path(os.environ.get("LR_R1_TRAIN") or ROOT / "train_runs" / "ptc_mech")
EVALS = Path(os.environ.get("LR_R1_EVALS") or ROOT / "runs" / "ptc_mech" / "eval")
LISTS = Path(os.environ.get("LR_R1_LISTS") or ROOT / "runs" / "lab" / "hardware" / "pm" / "lists")
SEEDS = (0, 1, 2)
TOL_ROLL, TOL_VIDEO, TOL_PX = 1e-4, 1e-3, 1e-3


def run_dir(seed):
    return TRAIN / f"R1_s{seed}"


def stored_eval(seed):
    return EVALS / f"R1_s{seed}_e30.npz"


def train_list(seed):
    return LISTS / f"R1_s{seed}_train.sha256"


class R1RowSeed(V1.R1Row):
    """V1.R1Row with the seed's run folder, list and stored evaluation (roll() is E.Row's C path, unchanged)"""

    def __init__(self, row, seed, dev, P, TR, MM, TC):
        import torch
        assert row == "R1" and seed in SEEDS
        self.row, self.seed, self.dev, self.P, self.torch = "C", seed, dev, P, torch          # roll() takes C's lehami path
        sys.path.insert(0, str(ROOT / "results" / "ptc_split"))
        import rs_models
        self.cfg = json.load(open(run_dir(seed) / "config.json"))
        assert (self.cfg["kind"], self.cfg["arm"], self.cfg["seed"]) == ("PT", "TF", seed), "not the R1 run of this seed"
        self.wpath = run_dir(seed) / f"weights_step{E.STEP}.pt"
        self.sha = P.sha256(self.wpath)
        self.record = train_list(seed)
        if not self.record.exists():
            raise SystemExit(f"{self.record} missing")
        if self.sha != V1.listed_sha(self.record, self.wpath.name):
            raise SystemExit(f"{self.wpath}: sha256 differs from {self.record}")
        m = rs_models.build("PT", "TF", None)
        m.load_state_dict(torch.load(self.wpath, map_location="cpu", weights_only=True), strict=True)
        self.model = m.to(dev).eval()
        _, _, rec = TR.action_table()
        if rec["mean"] != self.cfg["action"]["mean"] or rec["std"] != self.cfg["action"]["std"]:
            raise SystemExit("the action statistics differ from the run's config.json record")
        if self.cfg["stats_sha256"] != P.sha256(P.STATS):
            raise SystemExit("the token statistics differ from the run's config.json record")
        self.mean, self.std = torch.tensor(rec["mean"]), torch.tensor(rec["std"])
        self.st = TR.Standardize("PT", dev)
        self.MM = MM
        sys.path.insert(0, str(P.ROOT / "results" / "lehami_cloth"))
        import lc_eval as LE
        self.LE = LE

    def stored_roll_mean(self, n):
        return np.load(stored_eval(self.seed), allow_pickle=False)["roll_mean/pr420/a420"][:n, E.C4:13]


def compare(new, ref):
    """-> record without values of the results (differences are relative sizes of disagreement)"""
    a, b = np.load(new, allow_pickle=False), np.load(ref, allow_pickle=False)
    ma, mb = json.loads(str(a["meta"])), json.loads(str(b["meta"]))
    keys = sorted(k for k in b.files if k != "meta")
    rec = {"new": str(new), "ref": str(ref), "new_sha256": E._sha(new), "ref_sha256": E._sha(ref),
           "card_new": ma["device"].get("gpu"), "card_ref": mb["device"].get("gpu"),
           "keys_equal": sorted(k for k in a.files if k != "meta") == keys,
           "checkpoint_equal": ma["checkpoint_sha256"] == mb["checkpoint_sha256"], "seed_equal": ma["seed"] == mb["seed"],
           "prep_equal": ma["prep_sha256"] == mb["prep_sha256"],
           "vrepro_passed": bool(ma["V-repro"]["passed"] and mb["V-repro"]["passed"])}
    exact, shapes, roll, video, px, pxmax = True, True, 0.0, 0.0, 0.0, 0.0
    if rec["keys_equal"]:
        for k in keys:
            x, y = a[k], b[k]
            if x.shape != y.shape:
                shapes = exact = False
                continue
            if k.startswith("names/"):
                same = bool(np.array_equal(x, y))
                shapes &= same
                exact &= same
                continue
            exact &= bool(np.array_equal(x, y, equal_nan=True))
            x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
            shapes &= bool(np.array_equal(np.isnan(x), np.isnan(y)))
            if k.startswith("roll_mean/"):
                roll = max(roll, E.rel_max(x, y))
            elif k.startswith("video_tokens/"):
                video = max(video, E.rel_max(x, y))
            elif k.startswith("px/"):
                px = max(px, float(abs(np.nansum(x) - np.nansum(y)) / max(abs(np.nansum(y)), 1.0)))
                pxmax = max(pxmax, float(np.nanmax(np.abs(x - y))))
    rec.update(exact_equal=bool(exact and rec["keys_equal"] and shapes), shapes_names_nan_equal=bool(shapes),
               roll_mean_rel_max=roll, video_tokens_rel_max=video, px_set_sum_rel_max=px, px_max_abs_diff=pxmax,
               tol={"roll_mean": TOL_ROLL, "video_tokens": TOL_VIDEO, "px_set_sum": TOL_PX})
    rec["passed"] = bool(rec["keys_equal"] and shapes and rec["checkpoint_equal"] and rec["seed_equal"] and rec["prep_equal"] and rec["vrepro_passed"]
                         and roll <= TOL_ROLL and video <= TOL_VIDEO and px <= TOL_PX)
    return rec


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    ap.add_argument("--seed", type=int, choices=SEEDS)
    ap.add_argument("--sizes", default=",".join(E.SIZES))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--bs", type=int, default=10)
    ap.add_argument("--max_eps", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--compare", nargs=2, metavar=("NEW", "REF"))
    ap.add_argument("--out_json", default="")
    a = ap.parse_args(argv)
    if a.compare:
        rec = compare(Path(a.compare[0]), Path(a.compare[1]))
        if a.out_json:
            Path(a.out_json).write_text(json.dumps(rec, indent=1))
        print(f"compare: passed {rec['passed']} exact_equal {rec['exact_equal']}", flush=True)
        return 0 if rec["passed"] else 1
    if a.seed is None:
        ap.error("--seed or --compare")
    a.row = "R1"
    a.out = a.out or str(E.LR_RUNS / "eval" / f"R1_s{a.seed}.npz")
    E.SEEDS["R1"] = SEEDS
    made = {}

    def row(*args):
        made["row"] = R1RowSeed(*args)
        return made["row"]

    E.Row = row
    sha0 = E.np.savez

    def savez(file, **arr):
        """the file's meta gains the row name R1, this file's and lr_eval_r1.py's sha256, the stored evaluation and the checkpoint list"""
        if "meta" in arr:
            m = json.loads(str(arr["meta"]))
            m["row"] = "R1"
            m["code_sha256"]["lr_eval_r1.py"] = E._sha(V1.__file__)
            m["code_sha256"]["lr_eval_r1_v2.py"] = E._sha(__file__)
            m["stored_eval"] = {"path": str(stored_eval(a.seed)), "sha256": E._sha(stored_eval(a.seed))}
            rec = made["row"].record
            m["checkpoint_record"] = {"path": str(rec), "sha256": E._sha(rec)}
            arr["meta"] = np.array(json.dumps(m))
        return sha0(file, **arr)

    view = type(E.np)("numpy_view")
    view.__dict__.update(E.np.__dict__)
    view.savez = savez
    E.np = view
    return E.cmd_eval(a)


if __name__ == "__main__":
    sys.exit(main())
