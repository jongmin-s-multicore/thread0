"""Test of edge_touch.py (design 18; Coder0 2026-12-08). CPU, made-up frames and one made-up mp4.
  1 SHA256SUMS_edge_touch holds the two files
  2 windows: raw frames W1 20..60 (9), W2 65..140 (16), W3 145..265 (25); the 2 px band: a pixel at column 1 touches, at column 2 does not
  3 main() on a made-up a100_test mp4 of 276 frames whose sand reaches the border from raw frame 145 on: W1 0, W2 0, W3 1, note only W3; a second run stops
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/sand_sim/tests/test_edge_touch.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SS = HERE.parent
ROOT = SS.parents[1]
PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="edge_touch_", dir=base))
FAILS, N = [], [0]
sys.path.insert(0, str(SS))


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-500:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_edge_touch"], cwd=SS, capture_output=True, text=True)
    check("1 SHA256SUMS_edge_touch", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(SS / "SHA256SUMS_edge_touch") if l.strip()}
    check("1 files", names == {"edge_touch.py", "tests/test_edge_touch.py"}, names)


def t2():
    import edge_touch as E
    r = {w: E.raw_frames(w) for w in E.WINDOWS}
    check("2 raw frames", (r["W1"][0], r["W1"][-1], len(r["W1"])) == (20, 60, 9) and (r["W2"][0], r["W2"][-1], len(r["W2"])) == (65, 140, 16)
          and (r["W3"][0], r["W3"][-1], len(r["W3"])) == (145, 265, 25), r)
    m = np.zeros((512, 512), bool)
    m[100, 2] = True
    a = E.touches_edge(m)
    m[100, 1] = True
    check("2 the 2 px band", a is False and E.touches_edge(m) is True)


def t3():
    d = TD / "data" / "a100_test"
    d.mkdir(parents=True)
    sand = (165, 156, 124)
    frames = np.full((276, 512, 512, 3), 220, np.uint8)
    frames[:, 200:300, 200:300] = sand
    frames[145:, 200:300, 0:40] = sand
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "512x512", "-r", "16", "-i", "-", "-c:v", "libx264", "-crf", "18",
           "-pix_fmt", "yuv420p", str(d / "episode_00000.mp4")]
    subprocess.run(cmd, input=frames.tobytes(), check=True)
    out = TD / "edge.json"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    args = [str(PY), str(SS / "edge_touch.py"), str(TD / "data"), "--out", str(out)]
    p = subprocess.run(args, capture_output=True, text=True, env=env)
    check("3 exit 0 and the file", p.returncode == 0 and out.exists(), p.stderr[-500:])
    if out.exists():
        j = json.load(open(out))["sizes"]["a100"]
        check("3 W1 0, W2 0, W3 1; note only W3", j["median"] == {"W1": 0.0, "W2": 0.0, "W3": 1.0} and j["note"] == {"W1": False, "W2": False, "W3": True}, j)
    p2 = subprocess.run(args, capture_output=True, text=True, env=env)
    check("3 a second run stops", p2.returncode != 0 and "never overwritten" in p2.stderr)


try:
    for t in (t1, t2, t3):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
