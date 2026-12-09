"""sand_sim videos, step 1: the drawn frames of one row (Lab 2026-12-09, the user's request; Coder2). dino_wm env, cwd thread0-clothsize with repro/env.sh
sourced, GPU, on the host that evaluated seed 0 (its token cache, checkpoints and measurement decoder).

The rollout is the evaluation's own: ma_eval.py (the file the row files name, imported unchanged) loads the row's last judged checkpoint (PT-C e30, DINO-WM
e15) and rolls the batch of 4 that holds the episode; frames 4.. are drawn by the same decoder (sha256 e0be6c8f..). Episodes, fixed before looking: a100 0,
a200 0 and 1, a300 0 and 1 (the first by number). Model frames 0..53: 0-3 the real frames, 4-53 rollout steps k = 1..50.
GT = the dataset's frames (to_u8), not drawn by a decoder; the model frames 0-3 are the real tokens drawn by the decoder.
Check against the stored row file <MA_RUNS>/eval/<ROW>_<ckpt>.npz (design 34's limits, ma_vdecode_v2.cell_of): GT counts against px/real, frames 0-3 against
px/encdec, rollout frames 4-53 against px/roll. The checkpoint, decoder, token statistics, ma_eval.py and sand_train.py must have the sha256 the file records.
-> <out>/frames_<ROW>.npz + .sha256 (never overwritten). A failed check writes <out>/check_failed_<ROW>.json and exits 3.
usage: python results/multi_amount/ma_video_frames.py --row PTC_multi --out <MA_RUNS>/videos/frames [--device cuda]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ma_eval as M  # noqa: E402  (passed, unchanged: the code of the stored rows)
import ma_vdecode_v2 as V  # noqa: E402  (cell_of, design 34)

CKPT = {"PTC": "e30", "DINOWM": "e15"}
EPISODES = (("a100", 0), ("a200", 0), ("a200", 1), ("a300", 0), ("a300", 1))
BS = 4                       # the evaluation's batch
K = 50                       # rollout steps shown
DECODER = "e0be6c8f"


def check_sources(meta, row_w, dec_path, st_path):
    """the files used now are those the stored row file names"""
    want = {"checkpoint": (meta["checkpoint"]["sha256"], row_w), "decoder": (meta["decoder"]["sha256"], dec_path),
            "statistics": (meta["statistics"]["sha256"], st_path), "ma_eval.py": (meta["code_sha256"]["ma_eval.py"], M.__file__),
            "sand_train.py": (meta["code_sha256"]["sand_train.py"], M.ST_FILE)}
    got = {k: M.sha256(p) for k, (_, p) in want.items()}
    bad = [k for k, (w, _) in want.items() if got[k] != w]
    if bad:
        raise SystemExit(f"not the files of the stored evaluation: {bad}")
    if not got["decoder"].startswith(DECODER):
        raise SystemExit(f"the decoder is not {DECODER}: {got['decoder'][:8]}")
    return got


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--row", required=True, choices=M.ROWS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args(argv)
    import torch
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    kind, cell = a.row.split("_")
    ckpt = CKPT[kind]
    out = Path(a.out)
    npz = M.fresh(out / f"frames_{a.row}.npz")
    row = (M.PTC if kind == "PTC" else M.DINOWM)(cell, ckpt, dev)      # first: PT-C swaps the lc6p inputs before any lab import
    P, G, E = M.lab_env()
    import lc6p_decoder as D
    from cloth_size_eval import to_u8
    ev = np.load(M.RUNS / "eval" / f"{a.row}_{ckpt}.npz", allow_pickle=False)
    meta = json.loads(str(ev["meta"]))
    assert (meta["row"], meta["ckpt"]) == (a.row, ckpt) and meta["decoder"] is not None, "not the row file"
    st_path = M.STORE / cell / "token_stats.npz"
    sources = check_sources(meta, row.w, M.DEC, st_path)
    dec = D.load_decoder(str(M.DEC), dev)
    s = np.load(st_path)
    mu = torch.as_tensor(s["token_mean"], dtype=torch.float32, device=dev)
    sd = torch.as_tensor(s["token_std"], dtype=torch.float32, device=dev)
    n_frames = M.C4 + K
    gt, model, names, cells, rolled = [], [], [], [], {}
    for x, i in EPISODES:
        ds = M.dataset(f"{x}_test")
        eps = [str(v) for v in ev[f"episodes/{x}"]]
        assert list(ds.video_names[:len(eps)]) == eps, f"{x}: not the evaluated episodes"
        tok = np.load(M.RUNS / "prep" / f"tok_{x}.npy", mmap_mode="r")
        s0 = i // BS * BS
        ii = list(range(s0, min(s0 + BS, len(eps))))
        if (x, s0) not in rolled:
            tk = torch.from_numpy(np.array(tok[ii]))
            raw = torch.stack([M.raw_actions(ds, j) for j in ii])
            rolled[(x, s0)] = row.run(tk, raw, mu, sd)[0]
        roll = rolled[(x, s0)][i - s0].float().cpu().numpy()                 # frames 4-54
        real = to_u8(ds.get_frames(i, M.RAW)[0]["visual"])
        head = M.draw(dec, np.array(tok[i, :M.C4]), dev)
        body = M.draw(dec, roll, dev)
        for what, ref, got in (("gt", ev[f"px/real/{x}"][i], M.count_u8(G, real)), ("input", ev[f"px/encdec/{x}"][i, :M.C4], M.count_u8(G, head)),
                               ("roll", ev[f"px/roll/{x}"][i, M.C4:], M.count_u8(G, body))):
            cells.append({"amount": x, "index": i, "what": what, **V.cell_of(np.asarray(ref, np.float64), got)})
        gt.append(real[:n_frames])
        model.append(np.concatenate([head, body[:K]]))
        names.append(eps[i])
        print(f"{a.row} {x} episode {i}", flush=True)
    info = {"row": a.row, "ckpt": ckpt, "sources_sha256": sources, "eval_file_sha256": M.sha256(M.RUNS / "eval" / f"{a.row}_{ckpt}.npz"),
            "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu", "eval_device": meta["device"], "k": K,
            "check": {"passed": all(c["passes"] for c in cells), "rule": {"design": 34, "max_frame_diff_px": V.MAX_FRAME_PX, "max_rel_sum_diff": V.MAX_REL_SUM},
                      "cells": cells},
            "code_sha256": {"ma_video_frames.py": M.sha256(__file__), "ma_eval.py": sources["ma_eval.py"]}, "utc": M.utc()}
    if not info["check"]["passed"]:
        (out / f"check_failed_{a.row}.json").write_text(json.dumps(info, indent=1))
        print(f"check against the stored row file failed: {out}/check_failed_{a.row}.json", flush=True)
        return 3
    tmp = str(npz) + ".tmp.npz"
    np.savez_compressed(tmp, gt=np.stack(gt), model=np.stack(model), amount=np.array([x for x, _ in EPISODES]), index=np.array([i for _, i in EPISODES]),
                        episode=np.array(names), meta=np.array(json.dumps(info)))
    Path(tmp).replace(npz)
    Path(str(npz) + ".sha256").write_text(f"{M.sha256(npz)}  {npz.name}\n")
    print(f"wrote {npz} (check passed)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
