"""LC6-patch, before the first arm: the data checks of design 14, 3 with the Engineer's tolerances (criteria file, addition 3; Coder 2026-11-30). CPU, dino_wm env.
  pairing  lc6p_train.check_action_pairing: every training-list episode and step, the cache's actions back to raw = the h5 raw actions within 1e-4 x std per dimension,
           and the pairing shifted by one frame at least 100 times that bound
  plans    for seeds 0 and 1 with the chosen tier's batch and clip (tier.json): the batches 1-2,000 and the last 200 of the 61,170 of lh_common.StepBatchSampler over the
           seed's training clips (lh_common.split_clips): the actions of every clip of those batches have no NaN or inf in the steps the loss uses (3 .. T-4), and none at
           all after prepare's NaN -> 0
  tokens   the whole token cache (train_tokens.npy) has no NaN or inf (one scan covers the tokens of every batch)
Writes <out> (json; never overwritten). Exit 1 when a check fails.
usage (cwd thread0-clothsize, env sourced): CUDA_VISIBLE_DEVICES= python results/lc6_patch/lc6p_check_plan.py --tier runs/lc6_patch/stage1/tier.json --out runs/lc6_patch/stage1/plan_check.json
         [--first 2000] [--last 200] [--batch B --clip T instead of --tier]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lc6p_train as TR  # noqa: E402

P, C = TR.P, TR.C


def plan_check(ds, seed, batch, first, last, steps=TR.STEPS):
    tr, _ = C.split_clips(len(ds), seed)
    T = ds.T
    n_bad_loss, n_bad_all, clips, nb = 0, 0, 0, 0
    sampler = C.StepBatchSampler(tr, batch, seed, 0, steps)
    for k, b in enumerate(sampler):
        if first <= k < steps - last:
            continue
        nb += 1
        for i in b:
            a = action_only(ds, i)
            n_bad_loss += int((~np.isfinite(a[3: T - 3])).sum())
            n_bad_all += int((~np.isfinite(np.nan_to_num(a, nan=0.0))).sum())
            clips += 1
    return {"seed": seed, "batches_checked": nb, "clips": clips, "nonfinite_in_loss_steps": n_bad_loss, "nonfinite_after_prepare": n_bad_all,
            "passed": n_bad_loss == 0 and n_bad_all == 0}


def action_only(ds, i):
    """the clip's actions as Clips.__getitem__ builds them, without reading the tokens"""
    e, s = ds.clips[i]
    a0 = int(ds.aoff[ds.h5ep[e]]) + s
    raw = ds.act[a0: a0 + TR.FS * (ds.T - 1)]
    out = np.full((ds.T, TR.FS * raw.shape[1]), np.nan, np.float32)
    out[: ds.T - 1] = raw.reshape(ds.T - 1, -1)
    return out


def token_scan(chunk=4096):
    tok = np.load(P.CACHE / "train_tokens.npy", mmap_mode="r")
    bad = 0
    for s in range(0, tok.shape[0], chunk):
        bad += int((~np.isfinite(np.asarray(tok[s:s + chunk], np.float32))).sum())
    return {"frames": int(tok.shape[0]), "nonfinite": bad, "passed": bad == 0}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--clip", type=int, default=None)
    ap.add_argument("--first", type=int, default=2000)
    ap.add_argument("--last", type=int, default=200)
    ap.add_argument("--steps", type=int, default=TR.STEPS)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    if a.tier:
        ch = json.load(open(a.tier))["chosen"]
        batch, clip = ch["batch"], ch["clip"]
    else:
        batch, clip = a.batch, a.clip
    t0 = time.time()
    ds = TR.Clips(clip)
    rec = {"batch": batch, "clip": clip, "first": a.first, "last": a.last, "steps": a.steps, "pairing": TR.check_action_pairing(ds),
           "plans": [plan_check(ds, s, batch, a.first, a.last, a.steps) for s in (0, 1)], "tokens": token_scan()}
    rec["passed"] = bool(rec["pairing"]["passed"] and all(p["passed"] for p in rec["plans"]) and rec["tokens"]["passed"])
    rec["code_sha256"] = {"lc6p_check_plan.py": P.sha256(__file__), "lc6p_train.py": P.sha256(TR.__file__)}
    rec["seconds"] = round(time.time() - t0, 1)
    P.write_json(out, rec)
    print(f"wrote {out}", flush=True)
    return 0 if rec["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
