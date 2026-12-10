"""path_stats_gen.py: the V-action quantities of the board paths of generated ACWM-matched sand episodes (Coder0 2026-12-09; CPU, reads only the .meta json files; no model value).
For each split given and for all of them together: start radius median, push distance median, straight speed median and the share of episodes whose board centre leaves the table
(|x| or |z| > 3), as gen_acwm.stats_of_paths computes them for the smoke, with the binomial standard error of the share and the ACWM values (survey 2).
usage: python path_stats_gen.py <data dir> [--splits a075_train,a100_train,a150_train] [--out file.json]   (default splits: every *_train)"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen_acwm as B  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--splits", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    splits = a.splits.split(",") if a.splits else sorted(os.path.basename(p) for p in glob.glob(os.path.join(a.data, "*_train")))
    res, allp = {}, []
    for s in splits:
        files = sorted(glob.glob(os.path.join(a.data, s, ".meta", "episode_*.json")))
        P = np.array([json.load(open(f))["poses"] for f in files])
        if len(P) == 0:
            res[s] = None
            continue
        st = B.stats_of_paths(P)
        st.update(episodes=len(P), outside_table_share_se=float(np.sqrt(st["outside_table_share"] * (1 - st["outside_table_share"]) / len(P))))
        res[s] = st
        allp.append(P)
    if allp:
        P = np.concatenate(allp)
        st = B.stats_of_paths(P)
        st.update(episodes=len(P), outside_table_share_se=float(np.sqrt(st["outside_table_share"] * (1 - st["outside_table_share"]) / len(P))))
        res["all"] = st
    res["acwm"] = B.ACWM_V
    print(json.dumps(res, indent=1))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
