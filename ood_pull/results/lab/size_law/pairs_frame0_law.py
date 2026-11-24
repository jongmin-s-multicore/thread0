#!/usr/bin/env python3
"""Decoded frame 0 of the pairs (n1, n3) of the size ladder. Choice C32 of the analysis specification results/lab/size_law/ANALYSIS_SPEC.md v2.6 (sections 0, 1.3, 11.4 and 16). Coder, 2026-11-20 (UTC).

Why: the design (section 7) and the Engineer's criterion S3 ("Encoding gap of the pairs") ask for the difference of the decoded first frames of the two mp4 files of a pair, written beside the condition
differences. The evaluation parts do not hold it. This script reads the mp4 files of the ladder data and writes values/pairs_frame0.json. analyze_law.py and recompute_law_independent.py read that file
(--frame0_json, optional) and write five numbers per size into conditions.delta0.<size>.decoded_frame0_difference. law_report.py prints them. Without the file the analysis runs as before and those cells are null.

Input (read only)
  <root>/<size>_test_n1/episode_NNNNN.mp4 and <root>/<size>_test_n3/episode_NNNNN.mp4 (root default $DATASET_DIR/cloth_sim_ladder). Other entries of the folders (.frame0, .meta, .status.json) are not read.
  n is the number of files episode_*.mp4 in the n1 folder. The n3 folder must have the same number. The names must be episode_00000.mp4 ... episode_<n-1>.mp4 in both, so that the number i of a pair is the episode number.
  Sizes: --sizes a020,a026,ind,a248 (the given order, a name is aNNN or ind), default every size that has both folders, in the order of SIZE_ORDER of the specification (2.1).
Output: --out (default the real values folder, results/lab/size_law/values/pairs_frame0.json: a test must give its own --out). One json, indent 1, written to <out>.tmp and moved with os.replace.
  {"made_by": "pairs_frame0_law.py", "root": <absolute root>, "opencv": <cv2 version>,
   "pairs": {<size>: {"n1_split": "<size>_test_n1", "n3_split": "<size>_test_n3", "n_pairs": n, "max_abs_diff": [n integers], "mean_abs_diff": [n floats]}, ...}}
  For the pair i of a size: the first frame of both videos is decoded with cv2.VideoCapture (a read), converted from BGR to RGB and cast to int (int64, so that no unsigned byte wraps), d = |frame n1 - frame n3|.
  max_abs_diff[i] = int(d.max()) and mean_abs_diff[i] = float(d.mean()) over all pixels and all three channels, on the scale 0-255 of the bytes. The json has no time and no path of a file, so a second run on the same
  data is the same file byte for byte. The videos are lossy (h264), so the values are those of the decoded frames, not of the rendered ones.
Exit code: 0 the json was written. 2 an input error with one line on stderr (a folder is missing or cannot be read, the numbers of episodes differ, a name is missing, a video cannot be decoded, the two first
  frames differ in shape, no size has both folders, a bad --sizes, cv2 cannot be imported, the output cannot be written): nothing is written, an existing --out stays as it is. A size whose two folders hold no
  episode gives n_pairs 0 and empty lists (the analysis writes null cells for it).
Run it apart from the analysis (the 800 videos of a020, a026, ind and a248 take about 7 seconds). run_values_law.sh does it at its step v0b.
Usage
  python pairs_frame0_law.py [--root $DATASET_DIR/cloth_sim_ladder] [--sizes a020,a026,ind,a248] [--out <values_dir>/pairs_frame0.json]
  python pairs_frame0_law.py --selftest [--tmp_dir <folder>] [--keep]
--selftest: hand arrays (identical frames give exactly 0 and 0.0, one pixel changed by 7 gives 7 and 7 / (H W 3), no wrap of unsigned bytes, BGR to RGB), a small synthetic ladder written with cv2.VideoWriter (mp4v, lossy:
  the expected numbers are those of a second, independent decode of the same files, and the pairs with the same first frame give exactly 0), the choice of the sizes, the error cases (exit 2, one line, nothing written)
  and two runs that give the same bytes. The temporary files go to --tmp_dir (default pairs_frame0_selftest_tmp next to this script, never /tmp) and are removed at the end (--keep keeps them). The selftest never reads the
  real ladder data.
The script needs numpy and cv2 (OpenCV with FFMPEG, 5.0.0 in le-wm/.venv). OPENCV_FFMPEG_LOGLEVEL is set to -8 before cv2 is imported (the messages of ffmpeg about a broken file would be extra lines beside the one-line
  message) unless the shell has set it.
"""
import argparse
import fnmatch
import json
import os
import re
import shutil
import subprocess
import sys

os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")
import numpy as np

try:
    import cv2
    CV2_ERROR = None
except Exception as exc:  # reported as an input error by main() (exit code 2)
    cv2 = None
    CV2_ERROR = f"{type(exc).__name__}: {exc}"

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ["DINO_WORK"]
LADDER_ROOT = os.environ.get("DATASET_DIR", os.environ["DINO_WORK"] + "/data") + "/cloth_sim_ladder"
DEFAULT_OUT = f"{ROOT}/results/lab/size_law/values/pairs_frame0.json"
MADE_BY = "pairs_frame0_law.py"
SIZE_ORDER = ["a010", "a012", "a015", "a020", "a026", "a040", "a060", "a080", "ind", "a125", "a160", "a200", "a248", "a300", "a350", "a420", "a500"]  # spec 2.1
SIZE_RE = re.compile(r"a\d{3}|ind")
EPISODE_GLOB = "episode_*.mp4"
MARKER = ".pairs_frame0_selftest"


class PairsError(Exception):
    """an input problem. The message is one line and the exit code is 2"""


# ------------------------------------------------------------------ pure functions ------------------------------------------------------------------
def to_rgb_int(frame_bgr):
    """a decoded frame (H, W, 3) of unsigned bytes in the channel order of OpenCV (blue, green, red) as an int64 array in the order red, green, blue"""
    return frame_bgr[:, :, ::-1].astype(np.int64)


def frame_difference(a, b):
    """(maximum, mean) of |a - b| over all pixels and all channels of two arrays of the same shape. Both are cast to int64 first, so an unsigned byte does not wrap (3 - 250 is -247, not 9)"""
    if a.shape != b.shape:
        raise PairsError(f"the shapes {a.shape} and {b.shape} differ")
    d = np.abs(a.astype(np.int64) - b.astype(np.int64))
    return int(d.max()), float(d.mean())


def parse_sizes(text):
    """the sizes of --sizes in the given order. A name is aNNN or ind, none twice"""
    sizes = [s.strip() for s in text.split(",")]
    bad = [s for s in sizes if not SIZE_RE.fullmatch(s)]
    if bad:
        raise PairsError(f"--sizes: {', '.join(repr(s) for s in bad)} is not a size name (aNNN or ind)")
    if len(set(sizes)) != len(sizes):
        raise PairsError("--sizes: a size is given twice")
    return sizes


def default_sizes(root):
    """every size with both folders <size>_test_n1 and <size>_test_n3, in the order of SIZE_ORDER"""
    sizes = [s for s in SIZE_ORDER if os.path.isdir(os.path.join(root, f"{s}_test_n1")) and os.path.isdir(os.path.join(root, f"{s}_test_n3"))]
    if not sizes:
        raise PairsError(f"no size has both folders <size>_test_n1 and <size>_test_n3 in {root}")
    return sizes


# ------------------------------------------------------------------ the data ------------------------------------------------------------------
def decode_first_frame(path):
    """the first frame of an mp4 as an int64 array (H, W, 3) in the order red, green, blue"""
    if not os.path.isfile(path):
        raise PairsError(f"missing video {path}")
    try:
        cap = cv2.VideoCapture(path)
        try:
            ok, frame = cap.read() if cap.isOpened() else (False, None)
        finally:
            cap.release()
    except Exception as exc:
        raise PairsError(f"cannot decode the first frame of {path} ({type(exc).__name__})")
    if not ok or frame is None or frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
        raise PairsError(f"cannot decode the first frame of {path}")
    return to_rgb_int(frame)


def episode_names(folder):
    """the files episode_*.mp4 of a folder in name order (the hidden entries .frame0, .meta and .status.json do not match)"""
    return sorted(n for n in os.listdir(folder) if fnmatch.fnmatchcase(n, EPISODE_GLOB) and os.path.isfile(os.path.join(folder, n)))


def pairs_of_size(root, size):
    """the entry of one size: the pair i is episode_<i>.mp4 of the n1 folder and of the n3 folder"""
    n1, n3 = f"{size}_test_n1", f"{size}_test_n3"
    for name in (n1, n3):
        if not os.path.isdir(os.path.join(root, name)):
            raise PairsError(f"missing folder {os.path.join(root, name)}")
    have1, have3 = episode_names(os.path.join(root, n1)), episode_names(os.path.join(root, n3))
    if len(have1) != len(have3):
        raise PairsError(f"{size}: {n1} has {len(have1)} files episode_*.mp4 and {n3} has {len(have3)}")
    n = len(have1)
    want = [f"episode_{i:05d}.mp4" for i in range(n)]
    for name, have in ((n1, have1), (n3, have3)):
        if have != want:
            odd = sorted(set(have) ^ set(want))[:3]
            raise PairsError(f"{size}: the files of {name} are not episode_00000.mp4 to episode_{max(n - 1, 0):05d}.mp4 ({', '.join(odd)})")
    mx, mn = [], []
    for fname in want:
        a = decode_first_frame(os.path.join(root, n1, fname))
        b = decode_first_frame(os.path.join(root, n3, fname))
        if a.shape != b.shape:
            raise PairsError(f"{size} {fname}: the first frames have the shapes {a.shape} (n1) and {b.shape} (n3)")
        m, v = frame_difference(a, b)
        mx.append(m)
        mn.append(v)
    return {"n1_split": n1, "n3_split": n3, "n_pairs": n, "max_abs_diff": mx, "mean_abs_diff": mn}


def collect(root, sizes_text=None, progress=None):
    """the dict of the output file. progress(size, entry) is called after every size"""
    if CV2_ERROR is not None:
        raise PairsError(f"cv2 cannot be imported ({CV2_ERROR})")
    if not os.path.isdir(root):
        raise PairsError(f"missing folder {root}")
    sizes = parse_sizes(sizes_text) if sizes_text is not None else default_sizes(root)
    pairs = {}
    for size in sizes:
        pairs[size] = pairs_of_size(root, size)
        if progress:
            progress(size, pairs[size])
    return {"made_by": MADE_BY, "root": os.path.abspath(root), "opencv": cv2.__version__, "pairs": pairs}


def write_json(path, doc):
    """indent 1, a final newline, <path>.tmp moved with os.replace"""
    text = json.dumps(doc, indent=1, allow_nan=False) + "\n"
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(path + ".tmp", path)
    except OSError as exc:
        raise PairsError(f"cannot write {path} ({type(exc).__name__}: {exc.strerror or exc})")


def summary(size, entry):
    mx, mn = entry["max_abs_diff"], entry["mean_abs_diff"]
    if not mx:
        return f"{size}: 0 pairs"
    return f"{size}: {entry['n_pairs']} pairs, max_of_max {max(mx)}, mean_of_max {sum(mx) / len(mx):.3f}, mean_of_mean {sum(mn) / len(mn):.4f}, max_of_mean {max(mn):.4f}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=LADDER_ROOT, help="the ladder data folder (default %(default)s)")
    ap.add_argument("--sizes", default=None, help="comma list, default every size with both folders <size>_test_n1 and <size>_test_n3, in the order of SIZE_ORDER")
    ap.add_argument("--out", default=DEFAULT_OUT, help="the json to write (default the REAL values folder: a test gives its own, %(default)s)")
    ap.add_argument("--selftest", action="store_true", help="run the selftest (fake data under --tmp_dir, the real ladder data is not read)")
    ap.add_argument("--tmp_dir", default=None, help="selftest only: the folder for the fake videos (default pairs_frame0_selftest_tmp next to this script, removed at the end)")
    ap.add_argument("--keep", action="store_true", help="selftest only: keep the fake data")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest(a.tmp_dir, a.keep)
    try:
        doc = collect(a.root, a.sizes, progress=lambda s, e: print(summary(s, e), flush=True))
        write_json(a.out, doc)
    except PairsError as exc:
        print(f"{MADE_BY}: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:  # a folder that cannot be listed or read
        print(f"{MADE_BY}: {type(exc).__name__}: {exc.strerror or exc} ({exc.filename})", file=sys.stderr)
        return 2
    print(f"{MADE_BY}: wrote {a.out}: {len(doc['pairs'])} sizes, {sum(e['n_pairs'] for e in doc['pairs'].values())} pairs, opencv {doc['opencv']}")
    return 0


# ------------------------------------------------------------------ selftest ------------------------------------------------------------------
H, W = 48, 64  # the size of the fake frames (even, as mp4v wants)


def _base_frame(seed):
    """a smooth fake frame (H, W, 3) of bytes between 10 and 200"""
    y, x = np.mgrid[0:H, 0:W]
    off = np.random.default_rng(seed).uniform(0.0, 20.0, 3)
    chans = [40.0 + 30.0 * c + off[c] + 60.0 * x / (W - 1) + 30.0 * y / (H - 1) for c in range(3)]
    return np.clip(np.stack(chans, axis=-1), 0, 255).astype(np.uint8)


def _video_frames(seed, n=4):
    """n fake frames that change from frame to frame"""
    base = _base_frame(seed).astype(np.int64)
    return [np.clip(base + 12 * t, 0, 255).astype(np.uint8) for t in range(n)]


def _perturbed(frame):
    """the frame with a block of 40 more (rows 8-23, columns 8-31) and a block of 30 less (rows 28-43, columns 36-59)"""
    f = frame.astype(np.int64).copy()
    f[8:24, 8:32] += 40
    f[28:44, 36:60] -= 30
    return np.clip(f, 0, 255).astype(np.uint8)


def _write_video(path, frames):
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 16.0, (w, h))
    if not vw.isOpened():
        raise RuntimeError(f"cv2.VideoWriter (mp4v) cannot open {path}")
    for f in frames:
        vw.write(f)
    vw.release()


def _split(root, name, videos=None):
    """a split folder with the entries of the real folders (.frame0, .status.json) and the given {file name: frames, or bytes for a file that is not a video}"""
    d = os.path.join(root, name)
    os.makedirs(os.path.join(d, ".frame0"), exist_ok=True)
    with open(os.path.join(d, ".status.json"), "w") as f:
        f.write('{"merged_episodes": %d}\n' % len(videos or {}))
    for fname, content in (videos or {}).items():
        if isinstance(content, bytes):
            with open(os.path.join(d, fname), "wb") as f:
                f.write(content)
        else:
            _write_video(os.path.join(d, fname), content)


def _all_frames(path):
    """a second decode of a file, independent of decode_first_frame: every frame is read in turn until a read fails, as int16 in the order red, green, blue (the channels are taken one by one)"""
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(np.stack([fr[:, :, 2], fr[:, :, 1], fr[:, :, 0]], axis=-1).astype(np.int16))
    cap.release()
    return frames


def _expected(root, size, n):
    """(max list, mean list) of the pairs of a size by the second decode: the first frame of each file, the sum of |difference| over all values divided by H W 3"""
    mx, mn = [], []
    for i in range(n):
        a = _all_frames(os.path.join(root, f"{size}_test_n1", f"episode_{i:05d}.mp4"))[0]
        b = _all_frames(os.path.join(root, f"{size}_test_n3", f"episode_{i:05d}.mp4"))[0]
        d = np.abs(a - b)
        mx.append(int(d.max()))
        mn.append(float(int(d.astype(np.int64).sum())) / float(a.shape[0] * a.shape[1] * 3))
    return mx, mn


def _run_cli(*args, cwd=None):
    p = subprocess.run([sys.executable, os.path.abspath(__file__), *args], capture_output=True, text=True, cwd=cwd)
    return p.returncode, p.stdout, p.stderr


def prepare_tmp(tmp):
    """make the empty folder of the selftest, with a marker file. A folder that exists and holds anything but the marker of an earlier selftest is not touched (PairsError): the selftest removes this folder at the end"""
    if os.path.exists(tmp):
        if not os.path.isdir(tmp) or (os.listdir(tmp) and not os.path.exists(os.path.join(tmp, MARKER))):
            raise PairsError(f"--tmp_dir {tmp} exists and is not a folder of an earlier selftest: it is not touched")
        shutil.rmtree(tmp)
    os.makedirs(tmp)
    with open(os.path.join(tmp, MARKER), "w") as f:
        f.write("temporary folder of the selftest of pairs_frame0_law.py\n")


def selftest(tmp_dir=None, keep=False):
    tmp = os.path.abspath(tmp_dir or os.path.join(HERE, "pairs_frame0_selftest_tmp"))
    try:
        prepare_tmp(tmp)
    except PairsError as exc:
        print(f"{MADE_BY}: {exc}", file=sys.stderr)
        return 2
    results = []

    def check(name, cond, detail=""):
        results.append(bool(cond))
        print(("ok   " if cond else "FAIL ") + name + ("" if cond else (f": {detail}" if detail else "")), flush=True)

    try:
        _selftest_body(tmp, check)
    finally:
        if not keep:
            shutil.rmtree(tmp, ignore_errors=True)
    failed = results.count(False)
    print(f"{MADE_BY} --selftest: {len(results)} checks, {failed} failed")
    return 1 if failed or not results else 0


def _selftest_arithmetic(check):
    """the arithmetic of one pair on hand arrays (no video)"""
    N = H * W * 3
    a = np.random.default_rng(7).integers(0, 200, (H, W, 3), dtype=np.uint8)
    same = frame_difference(a, a.copy())
    check("identical frames give exactly 0 and 0.0", same == (0, 0.0) and type(same[0]) is int and type(same[1]) is float, str(same))
    for chan in (0, 1, 2):
        b = a.copy()
        b[3, 5, chan] += 7
        res = frame_difference(a, b)
        check(f"one value changed by 7 (channel {chan}) gives max 7 and mean 7 / (H W 3), in both orders", res == (7, 7 / N) and frame_difference(b, a) == res, str(res))
    z = np.zeros((H, W, 3), dtype=np.uint8)
    y = z.copy()
    y[0, 0, 0], y[1, 2, 1], y[5, 7, 2] = 1, 2, 9
    check("three values changed by 1, 2 and 9 give max 9 and mean 12 / (H W 3)", frame_difference(z, y) == (9, 12 / N), str(frame_difference(z, y)))
    p, q = z.copy(), z.copy()
    p[2, 2, 1], q[2, 2, 1] = 3, 250
    check("no wrap of unsigned bytes: 3 and 250 differ by 247 in both orders", frame_difference(p, q) == (247, 247 / N) and frame_difference(q, p) == (247, 247 / N), f"{frame_difference(p, q)} {frame_difference(q, p)}")
    c = z.copy()
    c[:, :, 0] = 3
    check("the mean is over all pixels and all three channels (one channel changed by 3 everywhere gives 1.0)", frame_difference(z, c) == (3, 1.0), str(frame_difference(z, c)))
    bgr = np.zeros((2, 2, 3), dtype=np.uint8)
    bgr[0, 0] = (1, 2, 3)
    bgr[1, 1] = (10, 20, 30)
    rgb = to_rgb_int(bgr)
    check("BGR to RGB: (1, 2, 3) becomes (3, 2, 1), (10, 20, 30) becomes (30, 20, 10), the array holds integers, the input is not changed",
          list(rgb[0, 0]) == [3, 2, 1] and list(rgb[1, 1]) == [30, 20, 10] and rgb.dtype == np.int64 and list(bgr[0, 0]) == [1, 2, 3])
    check("the channel reversal is the conversion of cv2", cv2 is not None and np.array_equal(to_rgb_int(a), cv2.cvtColor(a, cv2.COLOR_BGR2RGB).astype(np.int64)))
    try:
        frame_difference(z, z[:, :-2])
        check("frames of two shapes are refused", False)
    except PairsError:
        check("frames of two shapes are refused", True)
    check("--sizes: the given order is kept, a size is aNNN or ind", parse_sizes("ind, a020") == ["ind", "a020"])


def _selftest_ladder(tmp, check):
    """a ladder of three sizes (made in a scrambled order), a size with one folder only and pilot folders. The pairs by the episode number e: e % 3 == 0 two identical videos, e % 3 == 1 the same first frame
    and other later frames, e % 3 == 2 another first frame and the same later frames"""
    root = os.path.join(tmp, "ladder")
    spec = {"a248": 5, "a020": 4, "ind": 3}
    for size, n in spec.items():
        _split(root, f"{size}_test_n1")
        _split(root, f"{size}_test_n3")
        for e in range(n):
            f = _video_frames(100 * len(size) + 10 * n + e)
            later = [255 - fr for fr in f[1:]]
            n3 = (f, [f[0]] + later, [_perturbed(f[0])] + f[1:])[e % 3]
            _write_video(os.path.join(root, f"{size}_test_n1", f"episode_{e:05d}.mp4"), f)
            _write_video(os.path.join(root, f"{size}_test_n3", f"episode_{e:05d}.mp4"), n3)
    _split(root, "a010_test_n1", {"episode_00000.mp4": _video_frames(1)})
    _split(root, "a015_test_n3", {"episode_00000.mp4": _video_frames(2)})
    _split(root, "a020_pilot_n1", {"episode_00000.mp4": _video_frames(3)})
    _split(root, "a020_pilot_n3", {"episode_00000.mp4": _video_frames(4)})
    out1, out2 = os.path.join(tmp, "out1.json"), os.path.join(tmp, "out2.json")
    rc, so, se = _run_cli("--root", root, "--out", out1)
    check("default run: exit code 0 and nothing on stderr", rc == 0 and se.strip() == "", f"rc {rc} {se[:300]!r}")
    doc = json.load(open(out1)) if os.path.exists(out1) else {}
    pairs = doc.get("pairs", {})
    check("default sizes: those with both folders, in the order of SIZE_ORDER (a020, ind, a248); a size with one folder and the pilot folders are not read", list(pairs) == ["a020", "ind", "a248"], str(list(pairs)))
    check("the top level has made_by, root, opencv and pairs in this order", list(doc) == ["made_by", "root", "opencv", "pairs"] and doc.get("made_by") == MADE_BY and doc.get("root") == os.path.abspath(root)
          and doc.get("opencv") == cv2.__version__, str(list(doc)))
    check("each size has n1_split, n3_split, n_pairs, max_abs_diff and mean_abs_diff in this order, the names of the folders", all(list(e) == ["n1_split", "n3_split", "n_pairs", "max_abs_diff", "mean_abs_diff"]
          and e["n1_split"] == f"{s}_test_n1" and e["n3_split"] == f"{s}_test_n3" for s, e in pairs.items()) and bool(pairs))
    check("n_pairs is the number of episodes, max_abs_diff holds ints and mean_abs_diff floats, both of the length n_pairs", all(e["n_pairs"] == spec[s] and len(e["max_abs_diff"]) == len(e["mean_abs_diff"]) == spec[s]
          and all(type(x) is int for x in e["max_abs_diff"]) and all(type(x) is float for x in e["mean_abs_diff"]) for s, e in pairs.items()) and bool(pairs))
    text = open(out1).read() if os.path.exists(out1) else ""
    check("the file is json with indent 1 and a final newline", text.startswith('{\n "made_by": "pairs_frame0_law.py",\n "root": ') and text == json.dumps(doc, indent=1) + "\n")
    check("no .tmp file is left", not os.path.exists(out1 + ".tmp"))
    for size, n in spec.items():
        mx, mn = _expected(root, size, n)
        got = pairs.get(size, {"max_abs_diff": [], "mean_abs_diff": []})
        check(f"{size}: max_abs_diff and mean_abs_diff are those of the second decode, bit for bit", got["max_abs_diff"] == mx and got["mean_abs_diff"] == mn, f"{got['max_abs_diff']} {mx} {got['mean_abs_diff']} {mn}")
        same = [i for i in range(n) if i % 3 != 2]
        check(f"{size}: identical videos (episodes 0, 3) and videos with the same first frame and other later frames (episodes 1, 4) give exactly 0 and 0.0",
              all(got["max_abs_diff"][i] == 0 and got["mean_abs_diff"][i] == 0.0 for i in same), f"{got['max_abs_diff']} {got['mean_abs_diff']}")
        check(f"{size}: the pair with another first frame and the same later frames (episode 2: a block of 40 more, a block of 30 less, then the codec) differs",
              25 <= got["max_abs_diff"][2] <= 55 and 0.5 < got["mean_abs_diff"][2] < 20.0, f"{got['max_abs_diff'][2]} {got['mean_abs_diff'][2]}")
    rc, so, se = _run_cli("--root", root, "--out", out2)
    check("a second run gives the same file byte for byte", rc == 0 and open(out1, "rb").read() == open(out2, "rb").read())
    out3 = os.path.join(tmp, "new_folder", "out3.json")
    rc, so, se = _run_cli("--root", root, "--sizes", "ind,a020", "--out", out3)
    d3 = json.load(open(out3)) if os.path.exists(out3) else {"pairs": {}}
    check("--sizes ind,a020: the given order, the same entries as the default run, the folder of --out is made", rc == 0 and list(d3["pairs"]) == ["ind", "a020"] and d3["pairs"].get("ind") == pairs.get("ind")
          and d3["pairs"].get("a020") == pairs.get("a020"))
    check("the last line of stdout names the file, the number of sizes and of pairs", so.strip().splitlines()[-1].startswith(f"{MADE_BY}: wrote {out3}: 2 sizes, 7 pairs") if so.strip() else False, so[-200:])
    out4 = os.path.join(tmp, "out4.json")
    rc, so, se = _run_cli("--root", "ladder", "--sizes", "a248", "--out", out4, cwd=tmp)
    d4 = json.load(open(out4)) if os.path.exists(out4) else {}
    check("a relative --root is written as an absolute path, and the entry is that of the absolute run", rc == 0 and d4.get("root") == os.path.abspath(root) and d4.get("pairs", {}).get("a248") == pairs.get("a248"), f"rc {rc} {d4.get('root')}")
    empty = os.path.join(tmp, "empty_ladder")
    _split(empty, "a026_test_n1")
    _split(empty, "a026_test_n3")
    out5 = os.path.join(tmp, "out5.json")
    rc, so, se = _run_cli("--root", empty, "--out", out5)
    d5 = json.load(open(out5)) if os.path.exists(out5) else {}
    check("folders without an episode give n_pairs 0 and empty lists (the analysis turns that entry into null cells), exit code 0",
          rc == 0 and d5.get("pairs", {}).get("a026") == {"n1_split": "a026_test_n1", "n3_split": "a026_test_n3", "n_pairs": 0, "max_abs_diff": [], "mean_abs_diff": []}, f"rc {rc} {se[:200]!r} {d5}")


def _selftest_errors(tmp, check):
    """exit code 2, one line on stderr that starts with the script name, nothing written, an existing output stays"""
    ep = ["episode_00000.mp4", "episode_00001.mp4"]

    def mini(n1=None, n3=None, garbage_last=False, n3_shape=None):
        def build(case):
            r = os.path.join(case, "root")
            frames = _video_frames(5)
            if n1 is not None:
                _split(r, "a020_test_n1", {nm: frames for nm in n1})
            if n3 is not None:
                vids = {nm: ([np.zeros(n3_shape, np.uint8)] * 3 if n3_shape else frames) for nm in n3}
                if garbage_last:
                    vids[n3[-1]] = b"not a video" * 50
                _split(r, "a020_test_n3", vids)
        return build

    def case(name, args, build=None):
        d = os.path.join(tmp, "err_" + re.sub(r"\W+", "_", name))
        os.makedirs(d)
        if build:
            build(d)
        out = os.path.join(d, "out.json")
        with open(out, "w") as f:
            f.write("sentinel\n")
        rc, so, se = _run_cli(*[x.replace("@", d) for x in args], "--out", out)
        lines = [x for x in se.splitlines() if x.strip()]
        check(f"error case, {name}: exit code 2, one line on stderr, the existing output is untouched, no .tmp", rc == 2 and len(lines) == 1 and lines[0].startswith(MADE_BY + ": ") and open(out).read() == "sentinel\n"
              and not os.path.exists(out + ".tmp"), f"rc {rc} stderr {se[:300]!r}")
        return lines[0] if lines else ""

    case("the root is missing", ["--root", "@/no_such_root"])
    msg = case("the n3 folder is missing", ["--root", "@/root", "--sizes", "a020"], mini(ep, None))
    check("  the message names the folder", "a020_test_n3" in msg, msg)
    msg = case("the numbers of episodes differ", ["--root", "@/root", "--sizes", "a020"], mini(ep, ep[:1]))
    check("  the message gives 2 and 1", "has 2" in msg and "has 1" in msg, msg)
    msg = case("a name is missing and the numbers are equal", ["--root", "@/root", "--sizes", "a020"], mini(ep, [ep[0], "episode_00005.mp4"]))
    check("  the message names the file", "episode_00001.mp4" in msg or "episode_00005.mp4" in msg, msg)
    msg = case("a video cannot be decoded", ["--root", "@/root", "--sizes", "a020"], mini(ep, ep, garbage_last=True))
    check("  the message names the file", "a020_test_n3" in msg and "episode_00001.mp4" in msg, msg)
    msg = case("the first frames have two shapes", ["--root", "@/root", "--sizes", "a020"], mini(ep, ep, n3_shape=(48, 80, 3)))
    check("  the message gives the file and both shapes", "episode_00000.mp4" in msg and "(48, 64, 3)" in msg and "(48, 80, 3)" in msg, msg)
    if os.geteuid() != 0:  # root can read any folder
        def unreadable(d):
            mini(ep, ep)(d)
            os.chmod(os.path.join(d, "root", "a020_test_n3"), 0)
        msg = case("a folder cannot be read", ["--root", "@/root", "--sizes", "a020"], unreadable)
        os.chmod(os.path.join(tmp, "err_a_folder_cannot_be_read", "root", "a020_test_n3"), 0o755)
        check("  the message names the folder", "a020_test_n3" in msg and "Permission" in msg, msg)
    msg = case("no size has both folders", ["--root", "@/root"], mini(ep, None))
    check("  the message says no size has both folders", "no size has both folders" in msg, msg)
    msg = case("a bad size name", ["--root", "@/root", "--sizes", "a020,zzz"], mini(ep, ep))
    check("  the message names the size", "'zzz'" in msg and "not a size name" in msg, msg)
    msg = case("a size is given twice", ["--root", "@/root", "--sizes", "a020,a020"], mini(ep, ep))
    check("  the message says twice", "twice" in msg, msg)
    msg = case("an empty size list", ["--root", "@/root", "--sizes", ""], mini(ep, ep))
    check("  the message says it is not a size name", "not a size name" in msg, msg)
    blocker = os.path.join(tmp, "a_file")
    with open(blocker, "w") as f:
        f.write("x")
    rc, so, se = _run_cli("--root", os.path.join(tmp, "ladder"), "--sizes", "a020", "--out", os.path.join(blocker, "sub", "x.json"))
    check("error case, the output cannot be written (a file where a folder is needed): exit code 2, one line on stderr", rc == 2 and len([x for x in se.splitlines() if x.strip()]) == 1 and "cannot write" in se,
          f"rc {rc} {se[:200]!r}")
    d = os.path.join(tmp, "err_tmp_is_a_folder")
    os.makedirs(os.path.join(d, "out.json.tmp"))
    with open(os.path.join(d, "out.json"), "w") as f:
        f.write("sentinel\n")
    rc, so, se = _run_cli("--root", os.path.join(tmp, "ladder"), "--sizes", "a020", "--out", os.path.join(d, "out.json"))
    check("error case, <out>.tmp is a folder (the json goes to <out>.tmp first): exit code 2, one line on stderr, the existing output is untouched",
          rc == 2 and len([x for x in se.splitlines() if x.strip()]) == 1 and "cannot write" in se and open(os.path.join(d, "out.json")).read() == "sentinel\n", f"rc {rc} {se[:200]!r}")
    foreign = os.path.join(tmp, "foreign")
    os.makedirs(foreign)
    with open(os.path.join(foreign, "keep.txt"), "w") as f:
        f.write("mine\n")
    try:  # in this process: a nested --selftest would nest without end if the guard were broken
        prepare_tmp(foreign)
        refused = False
    except PairsError:
        refused = True
    check("--selftest does not remove or use a --tmp_dir that holds other files (prepare_tmp refuses it): the file is still there", refused and os.path.exists(os.path.join(foreign, "keep.txt")))
    with open(os.path.join(foreign, MARKER), "w") as f:
        f.write("x\n")
    os.remove(os.path.join(foreign, "keep.txt"))
    try:
        prepare_tmp(foreign)
        again = os.path.isdir(foreign) and os.listdir(foreign) == [MARKER]
    except PairsError:
        again = False
    check("a --tmp_dir that holds only the marker of an earlier selftest is emptied and used again", again)


def _selftest_body(tmp, check):
    _selftest_arithmetic(check)
    if cv2 is None:
        check("cv2 can be imported", False, CV2_ERROR)
        return
    _selftest_ladder(tmp, check)
    _selftest_errors(tmp, check)


if __name__ == "__main__":
    sys.exit(main())
