"""Long rollout: the narrative row R1 (the long-rollout design results/lab/design/20261208_long_rollout/design.md 3: R1 seed 0, PT-C form trained with teacher
forcing, from the real frames 0-3; Lab through Hardware 2026-12-08; Coder2). dino_wm env, GPU, cwd thread0-clothsize with repro/env.sh sourced.

lr_eval.py (SHA256SUMS_lr_eval dbec2615, passed) is imported unchanged and its eval command runs as for row C, with the row "R1" (seed 0):
  model    train_runs/ptc_mech/R1_s0 step 61,170 (the mid4 token statistics and actions; config arm "TF": rs_models builds lc6p_models' PT-C network for TF,
           loaded strictly), its sha256 equal to Hardware's list runs/lab/hardware/pm/lists/R1_s0_train.sha256
  rollout  lc_eval.forward("lehami") from the real frames 0-3, C's path (the R1 evaluation of the mid4 sets used the same)
  V-repro  the same 5 episodes of pr420/a420, steps 4-12, against the stored R1 evaluation runs/ptc_mech/eval/R1_s0_e30.npz (roll_mean), relative 1e-2
Output <LR_RUNS>/eval/R1_s0.npz (never overwritten), the keys of C's file; meta code_sha256 holds lr_eval.py and this file. The report (lr_eval_v2.py) is not
changed: R1 is narrative and it does not read this file.
usage: python results/long_rollout/lr_eval_r1.py [--sizes ...] [--device cuda] [--workers 8] [--bs 10] [--max_eps 0] [--out ...]
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lr_eval as E  # noqa: E402  (passed, unchanged)

ROOT = E.ROOT
R1_RUN = Path(os.environ.get("LR_R1_RUN") or ROOT / "train_runs" / "ptc_mech" / "R1_s0")
R1_EVAL = Path(os.environ.get("LR_R1_EVAL") or ROOT / "runs" / "ptc_mech" / "eval" / "R1_s0_e30.npz")
R1_LIST = Path(os.environ.get("LR_R1_LIST") or ROOT / "runs" / "lab" / "hardware" / "pm" / "lists" / "R1_s0_train.sha256")


def listed_sha(path, name):
    """the sha256 Hardware listed for the file `name` (the line whose file path ends with /name or is name)"""
    hits = [l.split()[0] for l in open(path) if l.split()[1:] and (l.split()[1] == name or l.split()[1].endswith("/" + name))]
    if len(set(hits)) != 1:
        raise SystemExit(f"{path}: no single line for {name}")
    return hits[0]


class R1Row(E.Row):
    """E.Row's C path with R1's run folder, model module and stored evaluation"""

    def __init__(self, row, seed, dev, P, TR, MM, TC):
        import torch
        assert row == "R1" and seed == 0
        self.row, self.seed, self.dev, self.P, self.torch = "C", seed, dev, P, torch          # roll() takes C's lehami path
        sys.path.insert(0, str(ROOT / "results" / "ptc_split"))
        import rs_models
        self.cfg = json.load(open(R1_RUN / "config.json"))
        assert (self.cfg["kind"], self.cfg["arm"], self.cfg["seed"]) == ("PT", "TF", 0), "not the R1 run"
        self.wpath = R1_RUN / f"weights_step{E.STEP}.pt"
        self.sha = P.sha256(self.wpath)
        if self.sha != listed_sha(R1_LIST, self.wpath.name):
            raise SystemExit(f"{self.wpath}: sha256 differs from {R1_LIST}")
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
        return np.load(R1_EVAL, allow_pickle=False)["roll_mean/pr420/a420"][:n, E.C4:13]


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    ap.add_argument("--sizes", default=",".join(E.SIZES))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--bs", type=int, default=10)
    ap.add_argument("--max_eps", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    a.row, a.seed = "R1", 0
    a.out = a.out or str(E.LR_RUNS / "eval" / "R1_s0.npz")
    E.SEEDS["R1"] = (0,)
    E.Row = R1Row
    sha0 = E.np.savez

    def savez(file, **arr):
        """the file's meta gains the row name R1 and this file's sha256"""
        if "meta" in arr:
            m = json.loads(str(arr["meta"]))
            m["row"] = "R1"
            m["code_sha256"]["lr_eval_r1.py"] = E._sha(__file__)
            m["stored_eval"] = {"path": str(R1_EVAL), "sha256": E._sha(R1_EVAL)}
            arr["meta"] = np.array(json.dumps(m))
        return sha0(file, **arr)

    view = type(E.np)("numpy_view")
    view.__dict__.update(E.np.__dict__)
    view.savez = savez
    E.np = view
    return E.cmd_eval(a)


if __name__ == "__main__":
    sys.exit(main())
