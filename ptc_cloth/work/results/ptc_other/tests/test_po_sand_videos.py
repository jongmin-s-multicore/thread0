"""Test of the Push Sand videos (po_sand_vframes.py, po_sand_videos.py, run_po_sand_vframes.sh; design 7; Lab 2026-12-08; Coder2). CPU, made-up sand statistics
(zeros and ones) and a made-up PT-C run (initial weights of seed 0) with --bs 5, temporary folder. No result value is printed.
  1 SHA256SUMS_po_sand_videos holds the new files; the passed po_sand sets unchanged; bash -n
  2 vframes after a stored evaluation (po_sand_eval.py eval, --eps 5, bs 5, DINOWM and the made-up PT-C as e30): the px check passes; keys, shapes (8, 13,
    224, 224, 3), groups 3 ind then 5 ood, the first episodes of each split, context frames 0-3 of rollout and one-step equal; the .sha256 beside
  3 a stored npz whose px differs by 10 pixels in one frame: exit 3, nothing written
  4 videos from the frames: rollout/ and one_step/ with 8 mp4 each, half_speed/, grid.mp4, png; a frame of grid.mp4 has width 3 x 224 and height 8 x 224;
    a changed .sha256 stops; a second run stops
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/ptc_other/tests/test_po_sand_videos.py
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
PO = HERE.parent
ROOT = PO.parents[1]
PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
REPO = ROOT / "thread0-clothsize"
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="po_sand_videos_", dir=base))
STORE, RUNS = TD / "store", TD / "runs"
FAILS, N = [], [0]
CPU = ["--device", "cpu", "--threads", "4"]


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-500:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def sourced_env():
    p = subprocess.run(["bash", "-c", "source repro/env.sh >/dev/null 2>&1; env -0"], cwd=REPO, capture_output=True)
    env = dict(kv.split("=", 1) for kv in p.stdout.decode().split("\0") if "=" in kv)
    env.update(CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), PO_ROOT=str(ROOT), OMP_NUM_THREADS="4", PO_SAND_STORE=str(STORE), PO_RUNS=str(RUNS))
    return env


ENV = sourced_env()


def run(args, code=None, env=None):
    cmd = [str(PY)] + (["-c", code] if code else []) + [str(x) for x in args]
    return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, env=env or ENV)


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_po_sand_videos", "SHA256SUMS_po_sand_eval", "SHA256SUMS_po_sand", "SHA256SUMS_po_sand_v2"],
                       cwd=PO, capture_output=True, text=True)
    check("1 sha256 of the video set and the passed po_sand sets", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(PO / "SHA256SUMS_po_sand_videos") if l.strip()}
    check("1 SHA256SUMS_po_sand_videos files",
          names == {"po_sand_vframes.py", "po_sand_videos.py", "run_po_sand_vframes.sh", "tests/test_po_sand_videos.py"}, names)
    check("1 bash -n", subprocess.run(["bash", "-n", str(PO / "run_po_sand_vframes.sh")]).returncode == 0)


MAKE = r'''
import json, sys, torch
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import po_sand_train as PT
PT.swap()
import lc6p_train as TR
run = Path(sys.argv[2]); run.mkdir(parents=True)
m = TR.M.build("PT", "C", 0)
torch.save(m.state_dict(), run / "weights_step61170.pt")
(run / "config.json").write_text(json.dumps({"kind": "PT", "arm": "C", "seed": 0}))
print("RESULT ok")
'''


def t2_4():
    STORE.mkdir(parents=True)
    np.savez(STORE / "token_stats.npz", token_mean=np.zeros(384), token_std=np.ones(384), mean_mean=np.zeros(384), mean_std=np.ones(384))
    run_dir = TD / "ptc_run"
    p = run([PO, run_dir], MAKE)
    check("2 made-up PT-C run", p.returncode == 0, p.stderr[-300:])
    for extra in (["--row", "DINOWM"], ["--row", "PTC", "--run", run_dir, "--step", 61170]):
        p = run([PO / "po_sand_eval.py", "eval"] + extra + ["--eps", 5, "--bs", 5] + CPU)
        check(f"2 stored evaluation {extra[1]}", p.returncode == 0, p.stderr[-300:])
    f = TD / "frames.npz"
    p = run([PO / "po_sand_vframes.py", "--run", run_dir, "--bs", 5, "--out", f] + CPU)
    ok = p.returncode == 0 and f.exists() and Path(str(f) + ".sha256").exists()
    check("2 vframes written with the px check passed and .sha256", ok, (p.returncode, p.stdout[-300:], p.stderr[-300:]))
    if not ok:
        return
    z = np.load(f)
    ev = np.load(RUNS / "sand" / "eval" / "DINOWM_sand.npz")
    good = all(z[k].shape == (8, 13, 224, 224, 3) and z[k].dtype == np.uint8 for k in ("gt", "dino_roll", "ptc_roll", "dino_one", "ptc_one"))
    good &= [str(x) for x in z["group"]] == ["ind"] * 3 + ["ood"] * 5
    good &= [str(x) for x in z["episode"]] == [str(x) for x in ev["episodes/ind"][:3]] + [str(x) for x in ev["episodes/ood"][:5]]
    good &= np.array_equal(z["dino_roll"][:, :4], z["dino_one"][:, :4]) and np.array_equal(z["ptc_roll"][:, :4], z["ptc_one"][:, :4])
    check("2 keys, shapes, groups, episodes, context frames", bool(good))
    dino = RUNS / "sand" / "eval" / "DINOWM_sand.npz"
    keep = TD / "keep.npz"
    shutil.copy(dino, keep)
    d = dict(np.load(dino))
    d["px/roll/ood"] = d["px/roll/ood"].copy()
    d["px/roll/ood"][1, 7] += 10
    np.savez(dino, **d)
    p = run([PO / "po_sand_vframes.py", "--run", run_dir, "--bs", 5, "--out", TD / "bad.npz"] + CPU)
    check("3 a changed stored px: exit 3, nothing written", p.returncode == 3 and not (TD / "bad.npz").exists(), (p.returncode, p.stderr[-300:]))
    shutil.copy(keep, dino)
    out = TD / "videos"
    p = run([PO / "po_sand_videos.py", "--frames", f, "--out", out])
    ok = p.returncode == 0 and all(len(list((out / b).glob("*.mp4"))) == 9 and len(list((out / b / "half_speed").glob("*.mp4"))) == 9
                                   and len(list((out / b / "png").glob("*.png"))) == 24 for b in ("rollout", "one_step")) and (out / "videos.json").exists()
    check("4 videos: 8 mp4 and grid per board, half_speed, 24 png, videos.json", ok, (p.returncode, p.stderr[-300:]))
    if ok:
        q = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,nb_frames", "-of", "csv=p=0",
                            str(out / "rollout" / "grid.mp4")], capture_output=True, text=True)
        check("4 grid.mp4: 672 x 1792, 16 frames", q.stdout.strip() == "672,1792,16", q.stdout)
    side = Path(str(f) + ".sha256")
    good_side = side.read_text()
    side.write_text("0" * 64 + "  frames.npz\n")
    p = run([PO / "po_sand_videos.py", "--frames", f, "--out", TD / "v2"])
    check("4 a changed .sha256 stops", p.returncode != 0 and not (TD / "v2" / "videos.json").exists(), p.returncode)
    side.write_text(good_side)
    p = run([PO / "po_sand_videos.py", "--frames", f, "--out", out])
    check("4 a second run stops (never overwritten)", p.returncode != 0, p.returncode)


try:
    for t in (t1, t2_4):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
