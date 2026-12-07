"""Uncompressed PNG frames next to the experiment videos (Lab / Designer / Analyst rule, 2026-12-05: every video also saves the frames of steps 4, 8, 12 as
lossless PNG, the same panel layout as the video frame (the one-step version with its second row); the PNG pixels equal the array given to the mp4 writer; the
sha256 of every PNG is recorded). Coder 2026-12-05.

tap(MV, steps=(4, 8, 12)) wraps MV.write_mp4 (results/lehami_phyworld/videos/make_videos.py, imported by every video script) in this process only: after the mp4 is
written, a call with repeat == 1 whose file is not grid.mp4 also writes <mp4 dir>/png/<stem>_step<kk>.png for each step (frame index = model step), reads every PNG
back and checks it equals the array bit for bit. Half-speed and grid files get no PNG. The returned dict collects {relative path: {"sha256", "equal"}}; write(out, rec)
puts it in <out>/pngs.json (never overwritten).
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

STEPS = (4, 8, 12)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def save_png(arr, path):
    """uint8 (H, W, 3) RGB -> lossless PNG; returns True when the file read back equals arr"""
    from PIL import Image
    a = np.ascontiguousarray(arr, dtype=np.uint8)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if os.path.exists(path):
        raise SystemExit(f"{path} exists: never overwritten")
    Image.fromarray(a, "RGB").save(path, format="PNG", compress_level=6)
    back = np.asarray(Image.open(path).convert("RGB"))
    return bool(back.shape == a.shape and np.array_equal(back, a))


def tap(MV, steps=STEPS, root=None):
    """wrap MV.write_mp4; returns the record dict (filled as videos are written)"""
    rec = {}
    orig = MV.write_mp4

    def write_mp4(frames, path, repeat=1):
        orig(frames, path, repeat=repeat)
        p = Path(path)
        if repeat != 1 or p.name == "grid.mp4" or "half_speed" in p.parts:
            return
        for k in steps:
            q = p.parent / "png" / f"{p.stem}_step{k:02d}.png"
            eq = save_png(frames[k], q)
            rel = str(q.relative_to(root)) if root else str(q)
            rec[rel] = {"sha256": sha256(q), "equal": eq, "step": k, "video": p.name}

    MV.write_mp4 = write_mp4
    return rec


def write(out, rec, extra=None):
    f = Path(out) / "pngs.json"
    if f.exists():
        raise SystemExit(f"{f} exists: never overwritten")
    res = {"pngs": rec, "all_equal": bool(rec) and all(v["equal"] for v in rec.values()), "steps": list(STEPS),
           "rule": "frames of model steps 4, 8, 12, lossless PNG, read back equal to the array given to the mp4 writer", "code_sha256": {"vt_png.py": sha256(__file__)}}
    res.update(extra or {})
    tmp = str(f) + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(res, fh, indent=1)
    os.replace(tmp, f)
    return res
