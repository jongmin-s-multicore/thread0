"""Long rollout: the V-gen px note of design 15 (sha256 ca8271ae; Designer 2026-12-08; Coder0). numpy, CPU; after lr_eval.py prep (passed, not changed).

For every size with <LR_STORE>/prep_<size>.npz it writes, beside lr_eval's V-gen px (prep.json), the sampling scale of that check:
  ratio          mean Real px of model frames 0-12 of the new set / the same of the current evaluation set (lr_eval.CUR_SET, counts.npz px) (= prep.json's ratio)
  passed         |ratio - 1| <= 0.10 (lr_eval's rule; when false the sentence gets "생성 설정의 차", design 5, unchanged)
  cv_current     std / mean over the current set's episodes of the per-episode mean Real px of frames 0-12 (numpy std, ddof 0)
  cv_over_sqrtN  cv_current / sqrt(N), N = the new set's made episodes (the scale of the sampling error of the new mean)
  ratio_equals_prep_json  the ratio recomputed here equals prep.json's (relative 1e-12), when prep.json is there
Output (never overwritten): <LR_RUNS>/vgen_note.json.
usage: CUDA_VISIBLE_DEVICES= python $DINO_WORK/results/long_rollout/lr_vgen_note.py
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lr_eval as E  # noqa: E402  (passed, unchanged: paths, CUR_SET, SIZES, TOL_GEN)

COUNTS = Path(os.environ.get("LR_COUNTS") or E.ROOT / "runs" / "lehami_cloth" / "prep" / "counts.npz")


def note(px_new, px_cur):
    """px_new (N, >= 13), px_cur (n, >= 13) Real px -> the note of one size"""
    new_m = np.asarray(px_new, np.float64)[:, :13].mean(1)
    cur_m = np.asarray(px_cur, np.float64)[:, :13].mean(1)
    ratio = float(np.asarray(px_new, np.float64)[:, :13].mean() / np.asarray(px_cur, np.float64)[:, :13].mean())
    cv = float(cur_m.std() / cur_m.mean())
    return {"N": int(len(new_m)), "ratio": ratio, "passed": bool(abs(ratio - 1) <= E.TOL_GEN), "cv_current": cv, "cv_over_sqrtN": cv / float(np.sqrt(len(new_m)))}


def main(argv=None):
    out = E.LR_RUNS / "vgen_note.json"
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    counts = np.load(COUNTS, allow_pickle=False)
    pj = json.load(open(E.LR_RUNS / "prep.json")) if (E.LR_RUNS / "prep.json").exists() else None
    res = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "design": "long rollout 15 (ca8271ae)", "sizes": {}}
    for s in E.SIZES:
        p = E.LR_STORE / f"prep_{s}.npz"
        if not p.exists():
            continue
        r = note(np.load(p, allow_pickle=False)["px_real"], counts[f"px/{E.CUR_SET[s]}"])
        r["current_set"] = E.CUR_SET[s]
        if pj and s in pj.get("sizes", {}) and "V-gen_px" in pj["sizes"][s]:
            r["ratio_equals_prep_json"] = bool(abs(r["ratio"] - pj["sizes"][s]["V-gen_px"]["ratio_new_over_current"]) <= 1e-12 * abs(r["ratio"]))
        res["sizes"][s] = r
    res["code_sha256"] = {"lr_vgen_note.py": E._sha(__file__), "lr_eval.py": E._sha(E.__file__)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
