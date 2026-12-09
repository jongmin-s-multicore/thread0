"""PT-C on ACWM-Phys Push Sand: the LC6-patch trainer with the Push Sand inputs (design results/lab/design/20261208_ptc_other_datasets/design.md 3; Coder
2026-12-08). dino_wm env, GPU (CPU for tests). As cloth mid4's m4_train.py: results/lc6_patch/lc6p_train.py (passed, unchanged) is run with its own commands and
arguments, and only the data-defined inputs (design 3, "data 가 정하는 칸") are set before it is imported:
  LC6P_CACHE   -> <PO_SAND_STORE>/cache            (po_sand.py cache: tokens of the baseline's 1,605 training episodes)
  LC6P_STATS   -> <PO_SAND_STORE>/token_stats.npz  (lc6p_stats.py stats on that cache, unchanged code: the training list's tokens)
  lc6p_common.TRAIN_H5 / TRAIN_JSON -> <PO_SAND_STORE>/sand_actions.h5 / .json  (po_sand.py actions: raw pose_next actions)
  lc6p_models.ACT_IN 30 -> 20: the action embedding's input width (DINO-WM's ProprioceptiveEmbedding Conv1d in_chans) is the action width of a model step,
               4 dimensions x frameskip 5 for Push Sand (6 x 5 for cloth); 100 fewer parameters than cloth's C (Conv1d (30 - 20) x 10 weights)
  lc6p_train.action_table -> the baseline DINO-WM's normalization (design 3: "기준 DINO-WM 의 action 을 같은 정규화로"): (raw - mean) / std' with split.json's
               mean and std' = std + 1e-6 over every ind_train action (ACWMPhysDataset); lc6p_train's own table would z-score the h5 rows without the 1e-6 and
               over the training list only
The recipe stays lc6p_train's (design 3, the cells that do not change): PT arm C, clips of 13 (starts raw 0..3 here: lc6p_train's rule s + 60 < 64), 61,170 steps,
batch 8, AdamW lr 5e-5 wd 1e-3, warm-up 1 % then cosine, clip 1.0, fp32, dropout 0, weights at 53,014 / 55,053 / 57,092 / 59,131 / 61,170; the clips of the list
split 90 / 10 by lh_common.split_clips(n, seed) for training / validation, as in cloth mid4's C. --out is required.
Before training starts, <out>/sand_inputs.json records the swapped inputs with their sha256, the action rule, ACT_IN and this file's sha256 (lc6p_train's
config.json records the rest).
usage (env: FT_REPO_CLOTH / LC6P_REPO paths as for lc6p_train; PO_SAND_STORE):
  python results/ptc_other/po_sand_train.py train --kind PT --arm C --seed 0 --batch 8 --clip 13 --out train_runs/ptc_other/PTC_sand_s0 [--resume]
  python results/ptc_other/po_sand_train.py bench --batch 8 --clip 13 --steps 500 --out runs/ptc_other/sand/bench.json
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("PO_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
STORE = Path(os.environ.get("PO_SAND_STORE") or ROOT / "data_ssd" / "ptc_other" / "sand")
CACHE, STATS, H5, SPLIT = STORE / "cache", STORE / "token_stats.npz", STORE / "sand_actions.h5", STORE / "split.json"
LC6P = HERE.parent / "lc6_patch"
ACT_IN = 20


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def action_table():
    """the baseline's normalization of the raw h5 rows: (raw - mean) / std' (split.json, std' with the 1e-6), (rows, 4) float32, the h5 offsets and the record"""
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
    """set the LC6-patch inputs to the Push Sand ones; must run before lc6p_common / lc6p_train are imported"""
    if "lc6p_common" in sys.modules or "lc6p_train" in sys.modules:
        raise SystemExit("lc6p_common was imported before the swap")
    os.environ["LC6P_CACHE"] = str(CACHE)
    os.environ["LC6P_STATS"] = str(STATS)
    sys.path.insert(0, str(LC6P))
    import lc6p_common as P
    import lc6p_models as M
    import lc6p_train as LT
    P.TRAIN_H5, P.TRAIN_JSON = H5, H5.with_suffix(".json")
    M.ACT_IN = ACT_IN
    LT.action_table = action_table
    assert LT.P is P and LT.M is M and P.CACHE == CACHE and P.STATS == STATS
    return P, LT, M


def inputs_record():
    return {"what": "Push Sand inputs of lc6p_train (design 3, the data-defined cells)", "cache_index": str(CACHE / "index.json"),
            "cache_index_sha256": sha256(CACHE / "index.json"), "stats": str(STATS), "stats_sha256": sha256(STATS), "actions_h5": str(H5), "actions_h5_sha256": sha256(H5),
            "actions_json_sha256": sha256(H5.with_suffix(".json")), "split": str(SPLIT), "split_sha256": sha256(SPLIT), "act_in": ACT_IN,
            "action_rule": json.load(open(SPLIT))["action_rule"], "code_sha256": {"po_sand_train.py": sha256(__file__)},
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "train":
        if "--out" not in argv:
            raise SystemExit("--out is required")
        out = Path(argv[argv.index("--out") + 1])
        P, LT, _ = swap()
        rec = out / "sand_inputs.json"
        if not rec.exists():
            P.write_json(rec, inputs_record())
        return LT.main(argv)
    _, LT, _ = swap()
    return LT.main(argv)


if __name__ == "__main__":
    sys.exit(main())
