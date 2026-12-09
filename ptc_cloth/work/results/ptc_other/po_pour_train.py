"""PT-C on ACWM-Phys Pour Water: the LC6-patch trainer with the Pour Water inputs (design results/lab/design/20261208_ptc_other_datasets/design.md 16.2 and 3;
Coder 2 2026-12-08). dino_wm env, GPU (CPU for tests). As po_sand_train.py (passed, not changed): results/lc6_patch/lc6p_train.py (passed, unchanged) is run with
its own commands and arguments, and only the data-defined inputs are set before it is imported:
  LC6P_CACHE   -> <PO_POUR_STORE>/cache            (po_pour.py cache: tokens of the baseline's 882 training episodes, 300 frames each)
  LC6P_STATS   -> <PO_POUR_STORE>/token_stats.npz  (lc6p_stats.py stats on that cache, unchanged code: the training list's tokens)
  lc6p_common.TRAIN_H5 / TRAIN_JSON -> <PO_POUR_STORE>/pour_actions.h5 / .json  (po_pour.py actions: raw actions, dims 1 and 3)
  lc6p_models.ACT_IN 30 -> 10: the action embedding's input width is the action width of a model step, 2 dimensions x frameskip 5 for Pour Water; 200 fewer
               parameters than cloth's C (Conv1d (30 - 10) x 10 weights)
  lc6p_train.action_table -> the baseline DINO-WM's normalization: (raw - mean) / std' with split.json's mean and std' = std + 1e-6 over every action of the 980
               ind_train episodes (ACWMPourWaterDataset); lc6p_train's own table would z-score the h5 rows without the 1e-6 and over the training list only
  lc6p_train.STARTS[13] -> PO_POUR_STARTS (required, 1..240): the raw starts per episode that clips of 13 model frames (raw 61) are drawn from. lc6p_train's 5
               (raw 0-4) fits the 64-65-frame cloth and sand episodes; a Pour Water episode is 300 frames and the water reaches the box only after raw ~100,
               so the number is a data cell that the Designer sets (design 16, question Q1, 2026-12-08 12:23Z). 240 = every start lc6p_train's rule
               s + 60 < 300 allows (the baseline DINO-WM's slicer range).
The recipe stays lc6p_train's: PT arm C, clips of 13, 61,170 steps, batch 8, AdamW lr 5e-5 wd 1e-3, warm-up 1 % then cosine, clip 1.0, fp32, dropout 0, weights at
53,014 / 55,053 / 57,092 / 59,131 / 61,170; the clips split 90 / 10 by lh_common.split_clips(n, seed) for training / validation. --out is required.
Before training starts, <out>/pour_inputs.json records the swapped inputs with their sha256, the action rule, ACT_IN, the starts and this file's sha256
(lc6p_train's config.json records the rest; a resumed run must have the same pour_inputs.json, else it stops).
usage (env: FT_REPO_CLOTH / LP_ROOT as for lc6p_train; PO_POUR_STORE; PO_POUR_STARTS):
  PO_POUR_STARTS=N python results/ptc_other/po_pour_train.py train --kind PT --arm C --seed 0 --batch 8 --clip 13 --out train_runs/ptc_other/PTC_pour_s0 [--resume]
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("PO_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
STORE = Path(os.environ.get("PO_POUR_STORE") or ROOT / "data_ssd" / "ptc_other" / "pour")
CACHE, STATS, H5, SPLIT = STORE / "cache", STORE / "token_stats.npz", STORE / "pour_actions.h5", STORE / "split.json"
LC6P = HERE.parent / "lc6_patch"
ACT_IN = 10
T_RAW, FS, CLIP = 300, 5, 13
MAX_STARTS = T_RAW - FS * (CLIP - 1)     # 240: s + 60 < 300


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def starts():
    v = os.environ.get("PO_POUR_STARTS", "")
    if not v.isdigit() or not 1 <= int(v) <= MAX_STARTS:
        raise SystemExit(f"set PO_POUR_STARTS to the raw starts per episode, 1..{MAX_STARTS} (design 16, Q1)")
    return int(v)


def action_table():
    """the baseline's normalization of the raw h5 rows: (raw - mean) / std' (split.json, std' with the 1e-6), (rows, 2) float32, the h5 offsets and the record"""
    import h5py
    import numpy as np
    import torch
    s = json.load(open(SPLIT))
    with h5py.File(H5, "r") as f:
        a = torch.from_numpy(f["action"][:]).float()
        off = f["ep_offset"][:]
    mean, std = torch.tensor(s["action_mean"], dtype=torch.float32), torch.tensor(s["action_std"], dtype=torch.float32)
    ok = ~torch.isnan(a).any(1)
    return ((a - mean) / std).numpy().astype(np.float32), off, {"mean": mean.tolist(), "std": std.tolist(), "rows": int(ok.sum()), "file_sha256": sha256(H5),
                                                                 "rule": s["action_rule"], "split_sha256": sha256(SPLIT)}


def swap():
    """set the LC6-patch inputs to the Pour Water ones; must run before lc6p_common / lc6p_train are imported"""
    if "lc6p_common" in sys.modules or "lc6p_train" in sys.modules:
        raise SystemExit("lc6p_common was imported before the swap")
    n = starts()
    os.environ["LC6P_CACHE"] = str(CACHE)
    os.environ["LC6P_STATS"] = str(STATS)
    sys.path.insert(0, str(LC6P))
    import lc6p_common as P
    import lc6p_models as M
    import lc6p_train as LT
    P.TRAIN_H5, P.TRAIN_JSON = H5, H5.with_suffix(".json")
    M.ACT_IN = ACT_IN
    LT.action_table = action_table
    LT.STARTS = {**LT.STARTS, CLIP: n}
    assert LT.P is P and LT.M is M and P.CACHE == CACHE and P.STATS == STATS and LT.FS == FS
    return P, LT, M


def inputs_record():
    return {"what": "Pour Water inputs of lc6p_train (design 16.2, the data-defined cells)", "cache_index": str(CACHE / "index.json"),
            "cache_index_sha256": sha256(CACHE / "index.json"), "stats": str(STATS), "stats_sha256": sha256(STATS), "actions_h5": str(H5), "actions_h5_sha256": sha256(H5),
            "actions_json_sha256": sha256(H5.with_suffix(".json")), "split": str(SPLIT), "split_sha256": sha256(SPLIT), "act_in": ACT_IN, "starts": starts(),
            "starts_rule": "clips of 13 model frames start at raw 0 .. starts - 1 of every episode (lc6p_train.STARTS[13])",
            "action_rule": json.load(open(SPLIT))["action_rule"], "code_sha256": {"po_pour_train.py": sha256(__file__)},
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


SAME_ON_RESUME = ("cache_index_sha256", "stats_sha256", "actions_h5_sha256", "split_sha256", "act_in", "starts", "code_sha256")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "train":
        if "--out" not in argv:
            raise SystemExit("--out is required")
        out = Path(argv[argv.index("--out") + 1])
        P, LT, _ = swap()
        rec, new = out / "pour_inputs.json", inputs_record()
        if rec.exists():
            old = json.load(open(rec))
            diff = [k for k in SAME_ON_RESUME if old.get(k) != new.get(k)]
            if diff:
                raise SystemExit(f"{rec} differs in {diff}: the run was started with other inputs")
        else:
            P.write_json(rec, new)
        return LT.main(argv)
    _, LT, _ = swap()
    return LT.main(argv)


if __name__ == "__main__":
    sys.exit(main())
