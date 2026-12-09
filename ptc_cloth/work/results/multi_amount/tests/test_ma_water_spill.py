"""CPU test of ma_water_spill.py: its camera and colour rule against gen_v5/water_env, made frames and particles, one made video (decord). Coder1 2026-12-09."""
import json
import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "water_sim" / "gen_v5"))
sys.modules["kuka_scene"] = types.ModuleType("kuka_scene")
import ma_water_spill as S  # noqa: E402
import water_env as W  # noqa: E402

FAILS, N = [], [0]


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-300:]})" if not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


pts = np.random.default_rng(0).uniform([-2, 0, -2], [3, 3, 2], (50, 3))
img = np.random.default_rng(1).integers(0, 256, (32, 32, 3)).astype(np.uint8)
check("camera, table and colour rule are the generator's", np.allclose(S.project(pts), W.project(pts)) and S.TABLE_H == W.TABLE_H and S.IMG == W.IMG
      and np.array_equal(S.CAM_POS, W.CAM_POS) and np.array_equal(S.water_mask(img), W.water_mask(img)))
BLUE, GREY = np.array([135, 206, 250], np.uint8), np.array([128, 128, 128], np.uint8)
floor = np.array([[0.5, 0.01, -6.0]], np.float32)
u, v = np.floor(S.project(floor)[0]).astype(int)
check("the made floor point is on the screen", 10 <= u < 500 and 10 <= v < 500, (u, v))
frame = np.tile(GREY, (512, 512, 1))
frame[v - 2:v + 2, u - 2:u + 2] = BLUE  # 16 px of fallen water
frame[20:30, 20:30] = BLUE  # 100 px of water elsewhere
high = np.array([[0.5, 1.5, -6.0]], np.float32)
check("water at a fallen particle counts, water elsewhere does not", S.fallen_pixels([frame], [floor]) == (16, 116), S.fallen_pixels([frame], [floor]))
check("a particle on or above the table is not fallen", S.fallen_pixels([frame], [high]) == (0, 116))
check("a fallen particle with no water drawn there (hidden) adds nothing", S.fallen_pixels([np.tile(GREY, (512, 512, 1))], [floor]) == (0, 0))
check("particles outside the screen or behind the camera add nothing", S.fallen_pixels([frame], [np.array([[30.0, 0.01, 0], [0, 0.01, 9.0]], np.float32)]) == (0, 116))
with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR") or None) as td:
    d = Path(td) / "a200_test"
    (d / "particles").mkdir(parents=True)
    fr = np.tile(frame, (276, 1, 1, 1))
    subprocess.run([os.environ.get("FFMPEG", "ffmpeg"), "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "512x512", "-r", "16", "-i", "-", "-c:v",
                    "libx264", "-crf", "10", "-pix_fmt", "yuv420p", str(d / "episode_00000.mp4")], input=fr.tobytes(), check=True)
    np.savez_compressed(d / "particles" / "episode_00000.npz", positions=np.tile(floor, (276, 1, 1)).astype(np.float16))
    S.main([td, td + "/spill.json"])
    r = json.load(open(td + "/spill.json"))["per_amount"]["a200"]
    # yuv420p spreads the colour of the small square by a pixel or two: 16 px become about 24
    check("a video split: one episode, 55 frames, the square at the particle counted, the other water not", r["episodes"] == 1 and 55 * 16 <= r["fallen_px"] <= 55 * 40
          and 55 * 95 <= r["water_px"] - r["fallen_px"] <= 55 * 130, r)
    try:
        S.main([td, td + "/spill.json"])
        check("never overwritten", False)
    except SystemExit:
        check("never overwritten", True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
raise SystemExit(1 if FAILS else 0)
