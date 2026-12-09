"""PushT planning: PT-C's standardization statistics (design 4, 15.4 d; Coder 2026-12-06). dino_wm env, CPU.

Frames: every cached frame (raw 0, 5, 10, ...) of the trajectories used for training (pp_common.used_trajectories, 18,382).
  token_mean, token_std (384): per dimension over every frame and patch position, float64 sums of the float16 values, population std (lc6p_stats.py's way)
  prop_mean, prop_std (10): per dimension of the public proprio encoder's embedding of the normalized proprio of the same frames (float32 embedding, float64 sums)
Written to <STATS> (npz) with a json record next to it. Never overwritten.
usage (cwd anywhere): CUDA_VISIBLE_DEVICES= python results/pusht_planning_ptc/pp_stats.py [--out FILE] [--chunk 4096] [--max_traj N (tests)]
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pp_common as P  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("--out", default=str(P.STATS))
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--max_traj", type=int, default=0)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    import torch
    t0 = time.time()
    cache, tr = P.Cache("train"), P.Traj("train")
    assert (cache.seq_len == tr.seq_len).all(), "cache index and dataset lengths differ"
    used = P.used_trajectories(tr.seq_len)
    if a.max_traj:
        used = used[: a.max_traj]
    rows = np.concatenate([np.arange(cache.start[i], cache.start[i] + cache.n_frames[i]) for i in used])
    prop = np.concatenate([tr.proprios[i, 0: int(tr.seq_len[i]): P.FS] for i in used])
    assert len(prop) == len(rows)
    enc = P.fixed_proprio_encoder("cpu")
    s1, s2 = np.zeros(P.VIS), np.zeros(P.VIS)
    tok = cache.tok
    for s in range(0, len(rows), a.chunk):
        r = rows[s: s + a.chunk]
        x = np.asarray(tok[r[0]: r[-1] + 1] if (np.diff(r) == 1).all() else tok[r], np.float64).reshape(-1, P.VIS)
        s1 += x.sum(0)
        s2 += (x * x).sum(0)
    n_tok = len(rows) * P.N_PATCH
    mu = s1 / n_tok
    sd = np.sqrt(np.maximum(s2 / n_tok - mu * mu, 0.0))
    with torch.no_grad():
        pe = torch.cat([enc(torch.from_numpy(prop[s: s + 65536])[:, None])[:, 0] for s in range(0, len(prop), 65536)]).numpy().astype(np.float64)
    pmu, psd = pe.mean(0), pe.std(0)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(out) + ".tmp.npz", token_mean=mu, token_std=sd, prop_mean=pmu, prop_std=psd, frames=np.array(len(rows)), trajectories=np.array(len(used)))
    os.replace(str(out) + ".tmp.npz", out)
    rec = {"file": str(out), "sha256": P.sha256(out), "frames": int(len(rows)), "trajectories": int(len(used)), "min_len": P.MIN_LEN, "max_traj": a.max_traj,
           "token": "float64 sums of the float16 cache values, population std", "proprio": "public proprio encoder of the normalized proprio, float64, population std",
           "cache": str(cache.dir), "cache_index_sha256": P.sha256(cache.dir / "index.npz"), "proprio_encoder": str(P.PUB / "checkpoints" / "model_latest.pth"),
           "public_checkpoint_sha256": P.sha256(P.PUB / "checkpoints" / "model_latest.pth"), "code_sha256": P.sha256(__file__), "seconds": round(time.time() - t0, 1)}
    P.write_json(str(out) + ".json", rec)
    print(f"wrote {out} ({len(rows)} frames, {len(used)} trajectories, {time.time() - t0:.0f} s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
