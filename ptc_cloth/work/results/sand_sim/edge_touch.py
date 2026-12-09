"""sand_sim: how often the real sand mask reaches the image border (design results/lab/design/20261209_multi_amount, 18; Designer 2026-12-08; Coder0). CPU.

Per test episode and per window the share of the window's model frames whose sand mask (gen_sand.sand_mask, design 12.5) has a pixel in the outer 2 px band of the
512 x 512 frame. Model frames are raw frames 5 (3 + k): W1 k 1-9 (raw 20-60), W2 k 10-25 (65-140), W3 k 26-50 (145-265) (frameskip 5, real frames 0-3 before k = 1).
Per amount and window the median over episodes; note = true when the median is over 0.50 ("화면 끝에 닿은 모래가 많다"; for W1 of 1.0 or 2.0 also in the verdict
sentence). The evaluation code imports edge_shares(); this command writes the table of a data folder.
Output (never overwritten): <--out> {sizes: {<size>: {episodes, per_episode {W: [..]}, median {W}, note {W}}}, rule, data, code_sha256, utc}.
usage: python results/sand_sim/edge_touch.py <data dir> --out <json> [--sizes a100,...] [--max_eps N]
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen_sand as G  # noqa: E402  (sand_mask, AMOUNTS)

WINDOWS = {"W1": (1, 9), "W2": (10, 25), "W3": (26, 50)}
BAND = 2
FS = 5


def raw_frames(w):
    lo, hi = WINDOWS[w]
    return [FS * (3 + k) for k in range(lo, hi + 1)]


def touches_edge(mask, band=BAND):
    return bool(mask[:band].any() or mask[-band:].any() or mask[:, :band].any() or mask[:, -band:].any())


def edge_shares(frames_of):
    """frames_of(raw_index) -> RGB uint8 frame; -> {W: share of the window's frames whose mask touches the border}"""
    return {w: float(np.mean([touches_edge(G.sand_mask(frames_of(t))) for t in raw_frames(w)])) for w in WINDOWS}


def size_record(per):
    med = {w: float(np.median([p[w] for p in per])) for w in WINDOWS}
    return {"episodes": len(per), "per_episode": {w: [p[w] for p in per] for w in WINDOWS}, "median": med, "note": {w: bool(med[w] > 0.50) for w in WINDOWS}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    ap.add_argument("data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sizes", default=",".join(n for n, _, _ in G.AMOUNTS))
    ap.add_argument("--max_eps", type=int, default=0)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    import decord
    res = {"sizes": {}, "rule": "share of the window's real model frames with a sand-mask pixel in the outer 2 px; median over episodes; note when > 0.50",
           "raw_frames": {w: [raw_frames(w)[0], raw_frames(w)[-1]] for w in WINDOWS}, "data": a.data}
    for s in [x for x in a.sizes.split(",") if x]:
        files = sorted((Path(a.data) / f"{s}_test").glob("episode_*.mp4"))
        if a.max_eps:
            files = files[: a.max_eps]
        if not files:
            continue
        per = []
        for f in files:
            vr = decord.VideoReader(str(f), num_threads=1)
            if len(vr) <= max(raw_frames("W3")):
                raise SystemExit(f"{f}: {len(vr)} frames, fewer than {max(raw_frames('W3')) + 1}")
            idx = sorted({t for w in WINDOWS for t in raw_frames(w)})
            batch = vr.get_batch(idx)
            batch = np.asarray(batch.asnumpy() if hasattr(batch, "asnumpy") else batch)
            at = {t: batch[i] for i, t in enumerate(idx)}
            per.append(edge_shares(at.__getitem__))
        res["sizes"][s] = size_record(per)
        print(f"{s}: {len(per)} episodes", flush=True)
    res["code_sha256"] = {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in ("edge_touch.py", "gen_sand.py")}
    res["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False))
    print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
