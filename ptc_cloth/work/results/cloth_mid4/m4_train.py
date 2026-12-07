"""cloth mid4 PT-C: the LC6-patch trainer on the mid4 list (design results/lab/design/20261206_cloth_mid4_ptc/design.md, 61d991a2, 4; Coder 2026-12-06).
dino_wm env, GPU (CPU for tests).

results/lc6_patch/lc6p_train.py (passed, unchanged) is run with its own commands and arguments. Only the three inputs that hold the training list are swapped before
it is imported (design 4: "목록과 통계만 바꿈"):
  LC6P_CACHE   -> <M4_DATA>/cache            (m4_prep.py cache; tokens of the 3,800 mid4 episodes)
  LC6P_STATS   -> <M4_DATA>/token_stats.npz  (lc6p_stats.py stats on that cache, unchanged code)
  lc6p_common.TRAIN_H5 / TRAIN_JSON -> <M4_DATA>/mid4_actions.h5 / .json (m4_prep.py actions; lc6p_train.action_table z-scores these raw rows)
The recipe is lc6p_train's: PT arm C, clips of 13 starting at raw 0..4, 61,170 steps, batch 8, AdamW lr 5e-5 wd 1e-3, warm-up 1 % then cosine, clip 1.0, fp32,
weights at 53,014 / 55,053 / 57,092 / 59,131 / 61,170. --out is required (lc6p_train's default would be the nine-size run's folder).
Before training starts, <out>/mid4_inputs.json records the swapped paths with their sha256 and this file's sha256 (lc6p_train's config.json records the rest).
usage (cwd thread0-clothsize, env sourced):
  python results/cloth_mid4/m4_train.py train --kind PT --arm C --seed 0 --batch 8 --clip 13 --out train_runs/cloth_mid4/PTC_s0 [--resume]
  python results/cloth_mid4/m4_train.py bench --batch 8 --clip 13 --steps 500 --out runs/cloth_mid4/stage1/bench.json
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
M4_DATA = Path(os.environ.get("M4_DATA") or ROOT / "data_ssd" / "cloth_mid4")
CACHE = Path(os.environ.get("M4_CACHE") or M4_DATA / "cache")
STATS = Path(os.environ.get("M4_STATS") or M4_DATA / "token_stats.npz")
H5 = Path(os.environ.get("M4_ACTIONS") or M4_DATA / "mid4_actions.h5")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def swap():
    """set the LC6-patch inputs to the mid4 ones; must run before lc6p_common / lc6p_train are imported"""
    if "lc6p_common" in sys.modules:
        raise SystemExit("lc6p_common was imported before the swap")
    for p in (CACHE / "index.json", CACHE / "train_tokens.npy", CACHE / "CACHE_DONE", STATS, H5, H5.with_suffix(".json")):
        if not p.exists():
            raise SystemExit(f"missing input {p}")
    os.environ["LC6P_CACHE"] = str(CACHE)
    os.environ["LC6P_STATS"] = str(STATS)
    sys.path.insert(0, str(ROOT / "results" / "lc6_patch"))
    import lc6p_common as P
    P.TRAIN_H5, P.TRAIN_JSON = H5, H5.with_suffix(".json")
    import lc6p_train as LT
    assert LT.P is P and P.CACHE == CACHE and P.STATS == STATS
    return P, LT


def inputs_record():
    idx = json.load(open(CACHE / "index.json"))
    return {"cache": str(CACHE), "cache_index_sha256": sha256(CACHE / "index.json"), "train_list": idx.get("train_list"), "V-list": idx.get("V-list"),
            "stats": str(STATS), "stats_sha256": sha256(STATS), "actions_h5": str(H5), "actions_h5_sha256": sha256(H5),
            "actions_json_sha256": sha256(H5.with_suffix(".json")), "m4_train_sha256": sha256(__file__),
            "lc6p_train_sha256": sha256(ROOT / "results" / "lc6_patch" / "lc6p_train.py"), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "train":
        if "--out" not in argv:
            raise SystemExit("--out is required")
        out = Path(argv[argv.index("--out") + 1])
        P, LT = swap()
        rec = out / "mid4_inputs.json"
        if not rec.exists():
            P.write_json(rec, inputs_record())
        elif "--resume" not in argv:
            raise SystemExit(f"{rec} exists: use --resume or another --out")
        return LT.main(argv)
    if argv and argv[0] in ("bench", "tier"):
        _, LT = swap()
        return LT.main(argv)
    raise SystemExit("commands: train, bench, tier (lc6p_train's)")


if __name__ == "__main__":
    sys.exit(main())
