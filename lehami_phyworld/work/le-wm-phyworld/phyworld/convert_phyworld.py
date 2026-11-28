"""PhyWorld parabola videos (Kang et al., ICML 2025; HF magicr/phyworld id_ood_data) to the stable-worldmodel HDF5 layout
of LeWM, as acwm/convert_acwm.py does for ACWM-Phys.

  pixels  (N, 224, 224, 3) uint8: decord frames (256 px), torchvision resize on [0, 1] floats (antialias), round(255 x).
          These are the 224 px frames of the DINO-WM PhyWorld runs (thread0 branch hanbin5/phyworld,
          datasets/phyworld_dset.py with default_transform). gzip level 1, one frame per chunk: a red ball on white takes
          3.6 KB per frame instead of 147 KB, so the training file stays in the page cache.
  action  (N, 1) float32 zeros. The videos have no actions (DINO-WM got zero actions as well). The z-score of train.py
          gives 0 / 0 there and lejepa_forward turns the NaN into 0, so the action input is always 0.
  ep_idx, step_idx (N,), ep_len, ep_offset (videos,)
Video k is the k-th video when the groups of the source file are read in sorted order (PhyWorldVideos). <out>.npz keeps
params (videos, 2) = (radius, velocity) and positions (videos, 32, 2) = world xy of the ball per frame.

usage (any python with decord, torchvision, h5py; e.g. envs/dino_wm):
  python -I convert_phyworld.py <phyworld .hdf5> <out .h5> [--workers 12] [--max-videos 0]
"""
import argparse
import io
import os
import time
from multiprocessing import Pool

import h5py
import numpy as np
import torch
import torchvision.transforms.functional as TF

IMG = 224


def decode(raw):
    import decord
    torch.set_num_threads(1)
    vr = decord.VideoReader(io.BytesIO(raw), num_threads=1)
    u8 = vr.get_batch(list(range(len(vr)))).asnumpy()  # (32, 256, 256, 3)
    x = torch.as_tensor(u8).permute(0, 3, 1, 2).float() / 255.0
    x = TF.center_crop(TF.resize(x, IMG, antialias=True), IMG)
    return (x * 255).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--max-videos", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    with h5py.File(a.src, "r") as f:
        groups = sorted(f["video_streams"].keys())
        params = np.concatenate([f["init_streams"][g][:] for g in groups])
        positions = np.concatenate([f["position_streams"][g][:] for g in groups])
        raws = [f["video_streams"][g][i].tobytes() for g in groups for i in range(len(f["video_streams"][g]))]
    if a.max_videos:
        params, positions, raws = params[: a.max_videos], positions[: a.max_videos], raws[: a.max_videos]
    E, T = positions.shape[:2]
    N = E * T
    ep_len = np.full(E, T, np.int32)
    ep_offset = (np.arange(E, dtype=np.int64) * T)
    tmp = a.out + ".tmp"
    with h5py.File(tmp, "w") as h:
        pix = h.create_dataset("pixels", (N, IMG, IMG, 3), np.uint8, chunks=(1, IMG, IMG, 3), compression="gzip",
                               compression_opts=1)
        with Pool(a.workers) as pool:
            for e, x in enumerate(pool.imap(decode, raws, chunksize=8)):
                assert len(x) == T, (e, len(x))
                pix[e * T : (e + 1) * T] = x
                if e % 2000 == 0:
                    print(f"{e}/{E} videos {time.time() - t0:.0f} s", flush=True)
        cols = (("action", np.zeros((N, 1), np.float32)), ("ep_idx", np.repeat(np.arange(E, dtype=np.int32), T)),
                ("step_idx", np.tile(np.arange(T, dtype=np.int64), E)), ("ep_len", ep_len), ("ep_offset", ep_offset))
        for k, v in cols:
            h.create_dataset(k, data=v, chunks=(min(1000 if v.ndim > 1 or k in ("ep_idx", "step_idx") else 1024, len(v)),) + v.shape[1:])
    os.replace(tmp, a.out)
    np.savez(os.path.splitext(a.out)[0] + ".npz", params=params, positions=positions, groups=np.array(groups))
    print(f"{a.src}: {E} videos, {N} rows -> {a.out} ({os.path.getsize(a.out) / 2**30:.2f} GiB, {time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
