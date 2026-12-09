"""Long rollout: the clip recount with the generator's rule (Engineer record 12 of 20261208_long_rollout; Lab 2026-12-08; Coder0). numpy, CPU.
lr_eval.py (SHA256SUMS_lr_eval dbec2615) and runs/long_rollout/prep.json are not changed; this file writes prep_clip_v2.json beside them.

Rule (gen_long.clipped): step t is clipped when any of the six numbers (dims 0, 1, 2, 4, 5, 6) of the stored actions and commanded_actions, read as float64,
differs by more than 1e-12. The stored numbers are float32 values written to json, so a float64 read is exact.
Windows: the raw action steps lr_eval.CLIP_STEPS (W1 15-59, W2 60-139, W3 140-264); per episode the clipped share of the window's steps; per size the median.
Episodes: exactly those of the size's <LR_STORE>/prep_<size>.npz (names), whose json are <LR_DATA>/<size>_long/.meta/<name>.json.
Per size: episodes, names, numbers, clipped (episodes x 275, 0 / 1), recount_equals_json (true when every episode's count = its clipped_steps; the same meaning as prep.json's), recount_per_episode,
  raw_steps, tol, dtype, window_share {W: per episode}, median_share {W}. Top level: rule, raw_steps, sizes, data, code_sha256, prep_sha256, utc.
Output (never overwritten): <LR_RUNS>/prep_clip_v2.json. Exit 1 when a recount differs from the json (the file is still written).
usage: CUDA_VISIBLE_DEVICES= python $DINO_WORK/results/long_rollout/lr_clip_v2.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lr_eval as E  # noqa: E402  (passed, unchanged: SIZES, CLIP_STEPS, WINDOWS, LR_DATA, LR_STORE, LR_RUNS)

ATOL = 1e-12
DIMS = [0, 1, 2, 4, 5, 6]


def clipped(j):
    """(n_steps,) bool of one episode json"""
    a = np.asarray(j["actions"], np.float64)
    c = np.asarray(j["commanded_actions"], np.float64)
    return (np.abs(a - c)[:, DIMS] > ATOL).any(1)


def one_size(metas):
    cl = np.stack([clipped(j) for j in metas])
    eq = [bool(int(cl[i].sum()) == int(j["clipped_steps"])) for i, j in enumerate(metas)]
    share = {w: [float(cl[i, lo: hi + 1].mean()) for i in range(len(metas))] for w, (lo, hi) in E.CLIP_STEPS.items()}
    return {"episodes": len(metas), "names": [j["video_path"] for j in metas], "numbers": [int(j["number"]) for j in metas], "clipped": cl.astype(int).tolist(),
            "recount_equals_json": all(eq), "recount_per_episode": eq, "raw_steps": E.CLIP_STEPS, "tol": ATOL, "dtype": "float64", "window_share": share, "median_share": {w: float(np.median(v)) for w, v in share.items()}}


def main(argv=None):
    out = E.LR_RUNS / "prep_clip_v2.json"
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    res = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "rule": "float64 of the stored actions and commanded_actions, |difference| > 1e-12 on any of dims 0,1,2,4,5,6",
           "raw_steps": E.CLIP_STEPS, "data": str(E.LR_DATA), "sizes": {}, "prep_sha256": {}}
    for s in E.SIZES:
        p = E.LR_STORE / f"prep_{s}.npz"
        if not p.exists():
            continue
        names = [str(x) for x in np.load(p, allow_pickle=False)["names"]]
        metas = [json.load(open(E.LR_DATA / f"{s}_long" / ".meta" / f"{Path(n).stem}.json")) for n in names]
        res["sizes"][s] = one_size(metas)
        res["prep_sha256"][s] = E._sha(p)
    res["code_sha256"] = {"lr_clip_v2.py": E._sha(__file__), "lr_eval.py": E._sha(E.__file__)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False))
    ok = all(v["recount_equals_json"] for v in res["sizes"].values())
    print(f"wrote {out} (sizes {len(res['sizes'])}, recount all true: {ok})", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
