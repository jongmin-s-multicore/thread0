"""Checks of the LH-P data path: clips, split, batch order and resume, GPU normalization against the CPU transform of the
LeWM runs, the DataLoader with workers. CPU by default; `--device cuda` repeats the normalization check on the GPU
(a few MB, needed once on the machine that trains: the values must be equal to the CPU transform).

usage: le-wm/.venv/bin/python -I results/lehami_phyworld/test_lehami_data.py [--device cuda]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import lh_common as C  # noqa: E402

N_OK = N_BAD = 0


def ok(cond, msg):
    global N_OK, N_BAD
    N_OK += bool(cond)
    N_BAD += not cond
    print(("ok   " if cond else "FAIL ") + msg, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    dev = torch.device(a.device)

    ds_raw = C.load_clip_dataset(transform=None)
    n = len(ds_raw)
    ok(n == 30000 * (32 - 14 + 1) == 570000, f"clips: {n} (30,000 videos x 19 starts of a 14-frame clip)")
    item = ds_raw[0]
    ok(item["pixels"].shape == (14, 3, 224, 224) and item["pixels"].dtype == torch.uint8, f"clip pixels {tuple(item['pixels'].shape)} {item['pixels'].dtype}")
    ok(item["action"].shape == (14, 1) and float(item["action"].abs().sum()) == 0.0, "clip action (14, 1), all zero")
    last_clip = ds_raw[n - 1]
    ok(ds_raw.clip_indices[0] == (0, 0) and ds_raw.clip_indices[18] == (0, 18) and ds_raw.clip_indices[19] == (1, 0), "clip order: 19 clips per video, video after video")

    # split
    tr, va = C.split_clips(n, 3)
    tr2, va2 = C.split_clips(n, 3)
    tr3, _ = C.split_clips(n, 4)
    ok(len(tr) == 513000 and len(va) == 57000 and len(set(tr) | set(va)) == n and not (set(tr) & set(va)), "split: 513,000 train and 57,000 val clips, disjoint, all clips")
    ok(tr == tr2 and va == va2 and tr != tr3, "split: same seed same split, another seed another split")

    # sampler
    S = lambda **k: C.StepBatchSampler(tr[:1000], 32, 3, **k)  # noqa: E731  (31 batches per epoch)
    full = list(S(max_steps=80))
    ok(len(full) == 80 and all(len(b) == 32 for b in full), "sampler: 80 batches of 32")
    e0 = [i for b in full[:31] for i in b]
    ok(len(set(e0)) == 31 * 32 and set(e0) <= set(tr[:1000]), "sampler: an epoch has no repeated clip")
    e1 = [i for b in full[31:62] for i in b]
    ok(e1 != e0 and len(set(e1)) == 31 * 32, "sampler: epoch 1 has another order than epoch 0 and no repeated clip")
    tail = list(S(start_step=45, max_steps=80))
    ok(tail == full[45:80], "sampler: resume at step 45 gives the same batches as the uninterrupted run")
    tail2 = list(S(start_step=62, max_steps=80))
    ok(tail2 == full[62:80], "sampler: resume at the start of epoch 2")
    ok(list(S(max_steps=80)) == full, "sampler: deterministic")

    # normalization: GPU ops against the CPU transform of the LeWM runs
    ds_cpu = C.load_clip_dataset(transform=C.cpu_transform())
    norm = C.GpuNormalizer()
    worst = 0.0
    for i in (0, 12345, 400000, n - 1):
        ref = ds_cpu[i]["pixels"]
        raw = ds_raw[i]["pixels"].unsqueeze(0).to(dev)
        mine = norm(raw)[0].cpu()
        worst = max(worst, float((ref - mine).abs().max()))
        ok(ref.dtype == mine.dtype == torch.float32 and ref.shape == mine.shape, f"clip {i}: shape {tuple(mine.shape)}, float32")
    ok(worst == 0.0, f"normalization on {dev}: GPU-style ops equal the CPU transform of the LeWM runs, max |diff| {worst}")
    ref = ds_cpu[7]["pixels"]
    ok(-2.2 < float(ref.min()) < 0 < float(ref.max()) < 2.7, f"normalized range [{float(ref.min()):.2f}, {float(ref.max()):.2f}] (ImageNet statistics)")

    # loader with workers
    from train_lehami import make_loader

    class A:
        batch, seed, workers, prefetch = 4, 3, 2, 2

    loader, _ = make_loader(ds_raw, tr[:64], A, 0, 3, dev=torch.device("cpu"))
    batches = list(loader)
    ok(len(batches) == 3 and batches[0]["pixels"].shape == (4, 14, 3, 224, 224) and batches[0]["pixels"].dtype == torch.uint8 and batches[0]["action"].shape == (4, 14, 1),
       f"loader with 2 workers: 3 batches, pixels {tuple(batches[0]['pixels'].shape)} uint8, action {tuple(batches[0]['action'].shape)}")
    ref_idx = list(C.StepBatchSampler(tr[:64], 4, 3, 0, 3))
    ok(torch.equal(batches[1]["pixels"][2], ds_raw[ref_idx[1][2]]["pixels"]), "loader: the batch holds the clips the sampler named, in order")
    print(f"\n{N_OK} ok, {N_BAD} failed")
    sys.exit(1 if N_BAD else 0)


if __name__ == "__main__":
    main()
