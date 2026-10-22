"""One row per generated size (episode <k> of <size>_test), columns = frames. Panels butted together, row names and frame numbers only.
  python sizes_figure.py <dataset root> <out.png> [--episode 0] [--frames 0,3,8,16,32,48,64]"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_figure import draw, read_video  # noqa: E402

SIZE_ORDER = ["a026", "a040", "a060", "a080", "ind", "a125", "a160", "a200", "a248"]
LABEL = {"a026": "0.26", "a040": "0.40", "a060": "0.60", "a080": "0.80", "ind": "1 (ind)", "a125": "1.25", "a160": "1.60", "a200": "2.00", "a248": "2.48"}

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("out")
ap.add_argument("--episode", type=int, default=0)
ap.add_argument("--frames", default="0,3,8,16,32,48,64")
ap.add_argument("--split", default="test")
args = ap.parse_args()
rows = [(LABEL[s], read_video(os.path.join(args.root, f"{s}_{args.split}", f"episode_{args.episode:05d}.mp4"))) for s in SIZE_ORDER]
draw(rows, [int(v) for v in args.frames.split(",")], args.out, px=170)
print("saved", args.out)
