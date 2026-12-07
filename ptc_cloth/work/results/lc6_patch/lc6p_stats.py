"""LC6-patch Stage 0: the standardization statistics of the token cache and the V-cache sample check (design 3.1, 5.3, 13 (2), (3); Engineer S1, S2 and addition 2;
Coder 2026-11-30). dino_wm env; stats on the CPU, the V-cache re-encode on the GPU (the cache's card kind for a bit check).

stats   from <CACHE>/train_tokens.npy (float16): per dimension (384) the mean and the standard deviation (population, ddof 0) over every frame and every patch position,
        accumulated in float64 (sum and sum of squares per chunk of frames, chunk sums added in float64); the same for the mean tokens (lc6p_common.mean_token: the
        float16 tokens cast to float32 and averaged over the 196 positions, then float64). Written to <STATS> (token_mean, token_std, mean_mean, mean_std, frames, the
        cache index sha256) with a json record next to it. Never overwritten.
V-cache the Engineer's sample (addition 2): for each of the nine sizes, episodes 0 and len // 2 of that size in the cache's training list, all 65 raw frames (1,170
        frames): encoded again by the evaluation path (lc6p_common.eval path = the cache's: dataset transform, Resize 196, the config's encoder, float16) and compared
        with the cache rows: cells that differ, the largest |difference|, the device; the sample list is written.
usage (cwd thread0-clothsize, env sourced): python results/lc6_patch/lc6p_stats.py stats [--chunk 2048]
                                           python results/lc6_patch/lc6p_stats.py vcache --out runs/lc6_patch/stage0/v_cache.json [--device cuda]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lc6p_common as P  # noqa: E402


def stats(a):
    out = Path(a.out or P.STATS)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    import torch
    tok = np.load(P.CACHE / "train_tokens.npy", mmap_mode="r")
    n = tok.shape[0]
    s1, s2 = np.zeros(P.VIS), np.zeros(P.VIS)
    m1, m2 = np.zeros(P.VIS), np.zeros(P.VIS)
    t0 = time.time()
    for s in range(0, n, a.chunk):
        x = np.asarray(tok[s:s + a.chunk], np.float64).reshape(-1, P.VIS)
        s1 += x.sum(0)
        s2 += (x * x).sum(0)
        m = P.mean_token(torch.from_numpy(np.array(tok[s:s + a.chunk]))).numpy().astype(np.float64)
        m1 += m.sum(0)
        m2 += (m * m).sum(0)
    rows = n * P.N_PATCH
    mu, mmu = s1 / rows, m1 / n
    sd, msd = np.sqrt(np.maximum(s2 / rows - mu * mu, 0.0)), np.sqrt(np.maximum(m2 / n - mmu * mmu, 0.0))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(out) + ".tmp.npz", token_mean=mu, token_std=sd, mean_mean=mmu, mean_std=msd, frames=np.array(n))
    os.replace(str(out) + ".tmp.npz", out)
    rec = {"file": str(out), "sha256": P.sha256(out), "frames": int(n), "token_rows": int(rows), "accumulation": "float64 sums of float16 values, population std",
           "mean_token": "float16 -> float32, mean over 196 positions, then float64", "cache_index_sha256": P.sha256(P.CACHE / "index.json"),
           "cache_tokens_shape": list(tok.shape), "seconds": round(time.time() - t0, 1), "code_sha256": P.sha256(__file__)}
    P.write_json(str(out) + ".json", rec)
    print(f"wrote {out}", flush=True)
    return 0


def vcache(a):
    import torch
    TC = P.dino_env()
    from predictor_long import Frames
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    dev = torch.device(a.device)
    S, cfg = TC.load_cfg()
    base = TC.make_dataset(cfg, "ind_train")
    stats_ = (base.action_mean, base.action_std)
    idx = json.load(open(P.CACHE / "index.json"))
    eps = idx["sets"]["train"]["episodes"]
    by_size = {}
    for e in eps:
        by_size.setdefault(e["size"], []).append(e)
    sample = []
    for size in sorted(by_size):
        lst = by_size[size]
        sample += [lst[0], lst[len(lst) // 2]]
    enc, resize = P.encoder_and_resize(cfg, dev)
    tok = np.load(P.CACHE / "train_tokens.npy", mmap_mode="r")
    dsets, diff_cells, max_abs, frames = {}, 0, 0.0, 0
    for e in sample:
        if e["split"] not in dsets:
            dsets[e["split"]] = TC.make_dataset(cfg, e["split"], stats_)
        d = dsets[e["split"]]
        _, vis = next(iter(torch.utils.data.DataLoader(Frames([(d, d.video_names.index(e["name"]))]), batch_size=None, shuffle=False, num_workers=0)))
        z = P.encode(enc, resize, vis, dev).numpy()
        c = np.asarray(tok[e["offset"]: e["offset"] + e["n_obs"]])
        diff_cells += int((z != c).sum())
        max_abs = max(max_abs, float(np.abs(z.astype(np.float32) - c.astype(np.float32)).max()))
        frames += len(z)
    rec = {"sample": [{"split": e["split"], "name": e["name"], "size": e["size"]} for e in sample], "frames": frames, "cells_differ": diff_cells, "max_abs": max_abs,
           "bit_equal": diff_cells == 0, "device": P.FC.device_record(a.device), "cache_device": idx.get("device"), "code_sha256": P.sha256(__file__)}
    P.write_json(out, rec)
    print(f"wrote {out}", flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stats")
    s.add_argument("--chunk", type=int, default=2048)
    s.add_argument("--out", default=None)
    v = sub.add_parser("vcache")
    v.add_argument("--out", required=True)
    v.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    return stats(a) if a.cmd == "stats" else vcache(a)


if __name__ == "__main__":
    sys.exit(main())
