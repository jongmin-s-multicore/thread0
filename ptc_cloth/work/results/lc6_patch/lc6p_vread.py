"""LC6-patch Stage 0: V-read-D, the decoder pair on real tokens (design 5.3, 5.4 G1; Engineer S4; Coder 2026-11-30). dino_wm env, cwd = thread0-clothsize; decoding on
the GPU (or CPU), counting on the CPU.

For every set of lc_common.SETS (the nine in-range test sets, bn1/a026, the out-of-range sets and their 2.48x partner sets; counts.npz episodes, model frames raw 5k
= k 0..12) and each decoder D_p: the real tokens (lc6p_evaltok) drawn by D_p (VQVAE forward), to uint8 by cloth_size_eval.to_u8, cloth pixels counted by
cloth_size_eval2.objects (the size test's measure, unchanged).
  Which episodes a decoder draws: the sets D_p did not learn from at all (the nine test sets, bn1/a026): all 100; the lc_common.OOR_FIT sets: the episodes D_p did not
  learn, n mod 2 = p (V-leak).
  px_D<p>/<set> (episodes, 13): NaN where D_p does not draw; px_pair/<set>: episode n drawn by D_(n mod 2) (the reading the report uses).
  P_EncDec(set, D_p) = sum over its episodes and steps 4..12 of px_D<p> / the same sum of the counted real px (counts.npz px/<set>); P_EncDec(set, pair) likewise.
  V-read-D: each decoder's and the pair's value in [0.90, 1.10] (bounds included); the stop rule (design 8) reads the nine in-range sets.
Outputs (never overwritten): <RUNS>/stage0/vread.npz (px_D0, px_D1, px_pair per set), vread.json (the values, the flags, the episodes drawn, decoders' sha256, device).
usage (cwd thread0-clothsize, env sourced): python results/lc6_patch/lc6p_vread.py [--device cuda] [--workers 8] [--max_eps N (tests)] [--out DIR]
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lc6p_common as P  # noqa: E402

LO, HI = 0.90, 1.10
STEPS = list(range(4, 13))
_OBJ = None


def _count(u8):
    global _OBJ
    if _OBJ is None:
        from cloth_size_eval2 import objects
        _OBJ = objects
    return np.asarray(_OBJ(np.ascontiguousarray(u8))[0]["px"], float)


def count(u8, pool, chunk=64):
    parts = [u8[s:s + chunk] for s in range(0, len(u8), chunk)]
    if not parts:
        return np.zeros(0)
    return np.concatenate(list(pool.map(_count, parts)) if pool is not None else [_count(p) for p in parts])


def draw(dec, tok, dev, bs=64):
    """float16 tokens (n, 196, 384) -> uint8 frames (n, 224, 224, 3), cloth_size_eval.to_u8 of the decoded [-1, 1] frame"""
    import torch
    from cloth_size_eval import to_u8
    out = []
    with torch.no_grad():
        for s in range(0, len(tok), bs):
            x = torch.as_tensor(np.asarray(tok[s:s + bs], np.float32), device=dev)
            rec, _ = dec(x[:, None])
            out.append(to_u8(rec))
    return np.concatenate(out) if out else np.zeros((0, 224, 224, 3), np.uint8)


def ratio(px, real, rows):
    p, r = px[rows][:, STEPS], np.asarray(real, np.float64)[rows][:, STEPS]
    return float(p.sum() / r.sum()) if len(rows) and np.isfinite(p).all() else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(P.RUNS / "stage0"))
    ap.add_argument("--dec_dir", default=str(P.DEC))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max_eps", type=int, default=0)
    a = ap.parse_args(argv)
    import torch
    out = Path(a.out)
    for f in ("vread.npz", "vread.json"):
        if (out / f).exists():
            raise SystemExit(f"{out / f} exists: never overwritten")
    out.mkdir(parents=True, exist_ok=True)
    P.dino_env()
    import lc6p_decoder as D
    t0 = time.time()
    dev = torch.device(a.device)
    decs = {p: D.load_decoder(Path(a.dec_dir) / f"D{p}" / "decoder.pt", dev) for p in (0, 1)}
    ev = json.load(open(P.EVTOK / "index.json"))
    counts = np.load(P.COUNTS, allow_pickle=False)
    pool = ProcessPoolExecutor(a.workers) if a.workers > 1 else None
    arrs, res = {}, {}
    try:
        for key in P.L.SETS:
            rec = ev["sets"][key]
            n = len(rec["names"]) if not a.max_eps else min(a.max_eps, len(rec["names"]))
            assert rec["names"][:n] == [str(x) for x in counts[f"names/{key}"]][:n], key
            tok = np.load(P.EVTOK / rec["file"], mmap_mode="r")
            num = np.array(rec["numbers"][:n])
            real = counts[f"px/{key}"][:n]
            drawn = {}
            for p in (0, 1):
                rows = np.arange(n) if key not in P.L.OOR_FIT else np.flatnonzero(num % 2 == p)
                px = np.full((n, 13), np.nan)
                if len(rows):
                    tk = np.asarray(tok[rows][:, P.L.RAW5]).reshape(-1, P.N_PATCH, P.VIS)
                    px[rows] = count(draw(decs[p], tk, dev), pool).reshape(len(rows), 13)
                arrs[f"px_D{p}/{key}"] = px
                drawn[p] = rows
            pair = np.full((n, 13), np.nan)
            for p in (0, 1):
                m = num % 2 == p
                pair[m] = arrs[f"px_D{p}/{key}"][m]
            arrs[f"px_pair/{key}"] = pair
            vals = {f"D{p}": ratio(arrs[f"px_D{p}/{key}"], real, drawn[p]) for p in (0, 1)}
            vals["pair"] = ratio(pair, real, np.arange(n))
            res[key] = {"P_EncDec": vals, "in_band": {k: bool(v is not None and LO <= v <= HI) for k, v in vals.items()},
                        "episodes_drawn": {f"D{p}": int(len(drawn[p])) for p in (0, 1)}, "episodes": n}
            print(f"{key} ({time.time() - t0:.0f} s)", flush=True)
    finally:
        if pool is not None:
            pool.shutdown()
    nine = [k for k in P.L.SETS if k.startswith("nine/")]
    stop = [k for k in nine if not all(res[k]["in_band"].values())]
    info = {"design": P.DESIGN, "band": [LO, HI], "steps": STEPS, "sets": res, "in_range_all_pass": not stop, "in_range_failing": stop,
            "stop_rule": "design 8: a failing in-range set stops the arm training (Lab is told)" if stop else None,
            "decoders_sha256": {p: P.sha256(Path(a.dec_dir) / f"D{p}" / "decoder.pt") for p in (0, 1)}, "evtok_index_sha256": P.sha256(P.EVTOK / "index.json"),
            "counts_sha256": P.sha256(P.COUNTS), "device": P.FC.device_record(a.device), "max_eps": a.max_eps,
            "code_sha256": {"lc6p_vread.py": P.sha256(__file__), "lc6p_decoder.py": P.sha256(D.__file__), "lc6p_common.py": P.sha256(P.__file__)}, "seconds": round(time.time() - t0, 1)}
    np.savez(out / "vread.npz", **arrs)
    P.write_json(out / "vread.json", info)
    print(f"wrote {out / 'vread.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
