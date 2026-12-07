"""LC6-patch Stage 0: tokens of the evaluation sets (design 5.1, 5.2; Coder 2026-11-30). dino_wm env, cwd = thread0-clothsize, GPU.

Sets: every lc_common.SETS key (the nine in-range test sets, ln1/a020, a015, a010, bn1/a026, pr350/a350, a248, pr420/a420, a248), the episodes of
runs/lehami_cloth/prep/counts.npz names/<set> in that order (the first 100 of each set, the LC evaluation's), all 65 raw frames: the token path of the cache
(lc6p_common: the all9-lr dataset transform, Resize 196, the config's DINOv2, float16; train_cloth.py's Frames loader).
Writes <EVTOK>/<set with / as __>_tokens.npy (episodes, 65, 196, 384) float16 and index.json (names, episode numbers, device, code and counts sha256). A set whose
file exists is skipped; index.json is written at the end.
usage (cwd thread0-clothsize, env sourced): python results/lc6_patch/lc6p_evaltok.py [--device cuda] [--workers 4] [--max_eps N (tests)] [--out DIR]
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lc6p_common as P  # noqa: E402


def set_file(out, key):
    return Path(out) / f"{key.replace('/', '__')}_tokens.npy"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(P.EVTOK))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max_eps", type=int, default=0)
    a = ap.parse_args(argv)
    import torch
    TC = P.dino_env()
    from predictor_long import Frames
    out = Path(a.out)
    if (out / "index.json").exists():
        raise SystemExit(f"{out}/index.json exists: never overwritten")
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    S, cfg = TC.load_cfg()
    base = TC.make_dataset(cfg, "ind_train")
    stats = (base.action_mean, base.action_std)
    enc, resize = P.encoder_and_resize(cfg, dev)
    counts = np.load(P.COUNTS, allow_pickle=False)
    index = {"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "device": P.FC.device_record(a.device), "sets": {}, "max_eps": a.max_eps,
             "counts_sha256": P.sha256(P.COUNTS), "code_sha256": {"lc6p_evaltok.py": P.sha256(__file__), "lc6p_common.py": P.sha256(P.__file__)}}
    t0 = time.time()
    for key in P.L.SETS:
        names = [str(x) for x in counts[f"names/{key}"]]
        if a.max_eps:
            names = names[: a.max_eps]
        f = set_file(out, key)
        index["sets"][key] = {"file": f.name, "names": names, "numbers": [int(P.L.ep_number(n)) for n in names]}
        if f.exists():
            continue
        d = P.eval_dataset(cfg, key, stats)
        eps = [(d, d.video_names.index(n)) for n in names]
        mm = np.lib.format.open_memmap(str(f) + ".tmp.npy", mode="w+", dtype=np.float16, shape=(len(eps), P.T_RAW, P.N_PATCH, P.VIS))
        loader = torch.utils.data.DataLoader(Frames(eps), batch_size=None, shuffle=False, num_workers=a.workers)
        for k, vis in loader:
            assert vis.shape[0] == P.T_RAW, (key, k, vis.shape)
            mm[k] = P.encode(enc, resize, vis, dev).numpy()
        mm.flush()
        del mm
        os.replace(str(f) + ".tmp.npy", f)
        print(f"{key}: {len(eps)} episodes ({time.time() - t0:.0f} s)", flush=True)
    for key in index["sets"]:
        index["sets"][key]["sha256"] = P.sha256(set_file(out, key))
    P.write_json(out / "index.json", index)
    print(f"wrote {out / 'index.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
