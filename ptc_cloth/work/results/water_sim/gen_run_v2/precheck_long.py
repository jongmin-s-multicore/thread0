"""Check a few long (276-frame) episodes of every amount before the long run (Lab 2026-12-09; Coder1).
usage: python precheck_long.py <data of the precheck> <out json> --n N     (PYTHONPATH: gen_v5 and the pybullet files)
Per amount: invalid attempts (gen_log_*.jsonl); per episode (particles/ and .meta): particles that left the table (below its top at the last frame), the most
of them inside the screen at any frame (projection only, occlusion not considered), their largest |x| or |z|, poured and spilled particles and the water
pixels outside the box rectangle and the cup outline at the last frame.
Exit 1 when an attempt was invalid or an amount has fewer than N episodes; the fallen water is written, not judged."""
import argparse
import glob
import json
import os

import numpy as np

import water_env as W

LOW = W.TABLE_H - 0.05


def fallen(pos):
    """pos (frames, particles, 3) -> (ids below the table top at the last frame, the most of them on the screen in one frame, largest |x| or |z|)"""
    ids = np.where(pos[-1, :, 1] < LOW)[0]
    if not len(ids):
        return 0, 0, 0.0
    on = 0
    for q in pos[:, ids]:
        q = q[(q[:, 1] < LOW) & (W.CAM_POS[2] - q[:, 2] > 0.1)]
        if len(q):
            uv = W.project(q)
            on = max(on, int(np.all((uv >= 0) & (uv < W.IMG), 1).sum()))
    return len(ids), on, float(np.abs(pos[-1, ids][:, [0, 2]]).max())


def episode(d, i):
    m = json.load(open(os.path.join(d, ".meta", f"episode_{i:05d}.json")))
    pos = np.load(os.path.join(d, "particles", f"episode_{i:05d}.npz"))["positions"].astype(np.float32)
    n, on, away = fallen(pos)
    return {"episode": i, "seed": m["seed"], "attempts": m["n_attempts"], "frames": m["length"], "fallen": n, "fallen_on_screen_max": on, "fallen_away_max": round(away, 2),
            "n_pour": m["n_pour"], "poured_last": m["poured"][-1], "spilled_last": m["spilled"][-1],
            "px_outside_last": m["water_px"][-1] - m["box_px"][-1] - m["cup_px"][-1]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, required=True)
    a = ap.parse_args(argv)
    logs = [json.loads(x) for f in sorted(glob.glob(os.path.join(a.data, "gen_log_*.jsonl"))) for x in open(f) if x.strip()]
    res, ok = {}, True
    for amount in W.AMOUNT_LAYERS:
        split = f"{amount}_test"
        bad = [r for r in logs if r["split"] == split and r["failed"]]
        eps = [episode(os.path.join(a.data, split), i) for i in range(a.n) if os.path.exists(os.path.join(a.data, split, ".meta", f"episode_{i:05d}.json"))]
        res[amount] = {"invalid_attempts": len(bad), "reasons": [r["reason"] for r in bad], "episodes": eps}
        ok &= not bad and len(eps) == a.n
        print(f"{split}: {len(eps)}/{a.n} episodes, invalid attempts {len(bad)}, fallen {[e['fallen'] for e in eps]}, on screen {[e['fallen_on_screen_max'] for e in eps]}, "
              f"away {[e['fallen_away_max'] for e in eps]}", flush=True)
    with open(a.out, "w") as f:
        json.dump({"passed": bool(ok), "n": a.n, "per_amount": res}, f, indent=1)
    print(f"precheck passed {bool(ok)} -> {a.out}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
