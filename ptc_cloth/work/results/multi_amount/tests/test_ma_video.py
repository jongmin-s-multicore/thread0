"""CPU test of ma_video_frames.py, ma_video.py and run_ma_video.sh (Coder2 2026-12-09). The row models, the dataset, the decoder and the lab modules are
stand-ins; ma_eval.py's own helpers (paths, sha256, raw_actions' shape is stubbed) and the pixel check are real. No result value is printed.
  1 SHA256SUMS_ma_video holds the new files; the ma_eval, ma_vdecode_v2 and po_sand_videos sets unchanged; bash -n
  2 frames: for each of the four rows, a made run folder whose stored counts are those of the stand-in -> check passed, 5 episodes of 54 frames in the order
    a100 0, a200 0 1, a300 0 1; frames 0-3 of the model panel are the decoded real tokens and frame 4 on the rollout; the batch of 4 holds the episode
  3 frames stops: another checkpoint, another decoder, a decoder whose sha256 does not start e0be6c8f; stored counts 11 px off -> exit 3, no frames file
  4 video: five mp4 (1120 x 224), grid.mp4 (1120 x 1120), half speed (every frame twice at 3 fps), png at k = 9, 25, 50, videos.json; the labels
  5 video stops: a row missing, a changed frames file, a second run
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/multi_amount/tests/test_ma_video.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
MA = HERE.parent
ROOT = MA.parents[1]
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="ma_video_", dir=base))
FAILS, N = [], [0]
os.environ.update(LP_ROOT=str(ROOT), MA_RUNS=str(TD / "runs"), SAND_STORE=str(TD / "store"), SAND_RAW=str(TD / "raw"), MA_DEC=str(TD / "decoder.pt"),
                  MA_TRAIN=str(TD / "train"))


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-600:]})" if not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def mod(name, **kw):
    m = types.ModuleType(name)
    m.__dict__.update(kw)
    sys.modules[name] = m


sys.path.insert(0, str(MA))
import torch  # noqa: E402
import ma_eval as M  # noqa: E402
import ma_video_frames as F  # noqa: E402

# a "token" here is (196, 384) filled with one number v; the decoder paints v pixels white-ish rows: the count of a frame is v
def painted(v):
    img = np.zeros((224, 224, 3), np.uint8)
    img.reshape(-1, 3)[: int(v)] = 200
    return img


def draw(dec, tok, dev):
    return np.stack([painted(round(float(t[0, 0]))) for t in np.asarray(tok, np.float32)])


mod("lc6p_decoder", load_decoder=lambda p, dev: "dec")
mod("cloth_size_eval", to_u8=lambda vis: np.stack([painted(v) for v in vis]))
M.lab_env = lambda: (None, types.SimpleNamespace(sand_mask=lambda f: f[..., 0] > 0), None)
M.draw = draw
M.raw_actions = lambda ds, i: torch.zeros(275, 3)
BATCHES = []
SHIFT = {"DINOWM_single": 1, "DINOWM_multi": 2, "PTC_single": 3, "PTC_multi": 4}


def amount_base(x):
    return {"a100": 200, "a200": 700, "a300": 1200}[x]          # every value stays below 2048: exact in float16


def values(x, i):
    return amount_base(x) + 100 * i + np.arange(55)


class DS:
    def __init__(self, split):
        self.x = split.split("_")[0]
        self.video_names = [f"episode_{i:05d}.mp4" for i in range(6)]

    def get_frames(self, i, raw):
        return ({"visual": values(self.x, i)},)


M.dataset = DS


class Row:
    def __init__(self, kind, cell):
        self.name = f"{kind}_{cell}"
        self.w = TD / "train" / f"{self.name}.pt"

    def run(self, tok, raw, mu, sd):
        BATCHES.append((self.name, tok.shape[0], int(tok[0, 0, 0, 0]), int(raw.shape[0])))
        roll = tok[:, M.C4:].float() + SHIFT[self.name]            # (b, 51, 4 patches, 4): a "prediction" = real + the row's shift
        return roll, None, None


M.PTC = lambda cell, ckpt, dev: Row("PTC", cell)
M.DINOWM = lambda cell, ckpt, dev: Row("DINOWM", cell)

(TD / "train").mkdir(parents=True)
(TD / "runs" / "prep").mkdir(parents=True)
(TD / "runs" / "eval").mkdir()
(TD / "decoder.pt").write_bytes(b"decoder")
for r in SHIFT:
    (TD / "train" / f"{r}.pt").write_bytes(r.encode())
for cell in ("single", "multi"):
    (TD / "store" / cell).mkdir(parents=True)
    np.savez(TD / "store" / cell / "token_stats.npz", token_mean=np.zeros(4, np.float32), token_std=np.ones(4, np.float32))
for x in ("a100", "a200", "a300"):
    np.save(TD / "runs" / "prep" / f"tok_{x}.npy", np.stack([np.repeat(values(x, i)[:, None, None], 4 * 4, 1).reshape(55, 4, 4) for i in range(6)]).astype(np.float16))
DEC_SHA = M.sha256(TD / "decoder.pt")


def make_eval(row, off=0, ck=None, dec=None):
    kind, cell = row.split("_")
    ckpt = F.CKPT[kind]
    arr = {}
    for x in ("a100", "a200", "a300"):
        v = np.stack([values(x, i) for i in range(6)]).astype(np.float64)
        arr[f"episodes/{x}"] = np.array([f"episode_{i:05d}.mp4" for i in range(6)])
        arr[f"px/real/{x}"] = v
        arr[f"px/encdec/{x}"] = v.copy()
        roll = v + SHIFT[row]
        roll[:, :4] = np.nan
        roll[:, 30] += off
        arr[f"px/roll/{x}"] = roll
    meta = {"row": row, "ckpt": ckpt, "checkpoint": {"sha256": ck or M.sha256(TD / "train" / f"{row}.pt")}, "decoder": {"sha256": dec or DEC_SHA},
            "statistics": {"sha256": M.sha256(TD / "store" / cell / "token_stats.npz")}, "device": "cpu",
            "code_sha256": {"ma_eval.py": M.sha256(M.__file__), "sand_train.py": M.sha256(M.ST_FILE)}}
    np.savez(TD / "runs" / "eval" / f"{row}_{ckpt}.npz", meta=np.array(json.dumps(meta)), **arr)


def frames(row, out):
    try:
        return F.main(["--row", row, "--out", str(out), "--device", "cpu"]), ""
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 1, str(e.code)


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_ma_video", "SHA256SUMS_ma_eval", "SHA256SUMS_ma_vdecode_v2"], cwd=MA, capture_output=True, text=True)
    q = subprocess.run(["sha256sum", "-c", "SHA256SUMS_po_sand_videos"], cwd=ROOT / "results" / "ptc_other", capture_output=True, text=True)
    check("1 sha256 of the new set and the passed sets", p.returncode == 0 and q.returncode == 0, p.stdout + q.stdout)
    names = {l.split()[1] for l in open(MA / "SHA256SUMS_ma_video") if l.strip()}
    check("1 SHA256SUMS_ma_video files",
          names == {"ma_video_frames.py", "ma_video.py", "run_ma_video.sh", "tests/test_ma_video.py", "README_ma_video.md"}, names)
    check("1 bash -n", subprocess.run(["bash", "-n", str(MA / "run_ma_video.sh")]).returncode == 0)


OUT = TD / "videos"


def t2():
    check("2 the real decoder sha prefix is e0be6c8f", F.DECODER == "e0be6c8f" and F.CKPT == {"PTC": "e30", "DINOWM": "e15"} and F.K == 50 and F.BS == 4)
    F.DECODER = DEC_SHA[:8]          # the stand-in decoder
    for row in SHIFT:
        make_eval(row)
        BATCHES.clear()
        rc, msg = frames(row, OUT / "frames")
        p = OUT / "frames" / f"frames_{row}.npz"
        ok = rc == 0 and p.exists() and Path(str(p) + ".sha256").exists()
        check(f"2 {row}: written, check passed", ok, (rc, msg))
        if not ok:
            continue
        z = np.load(p)
        count = lambda u: (u[..., 0] > 0).sum((-2, -1))  # noqa: E731
        want_gt = np.stack([values(x, i)[:54] for x, i in F.EPISODES])
        want_model = want_gt.copy()
        want_model[:, 4:] += SHIFT[row]
        check(f"2 {row}: order, shapes, GT, inputs 0-3 real, rollout from 4",
              list(zip(z["amount"], z["index"])) == [("a100", 0), ("a200", 0), ("a200", 1), ("a300", 0), ("a300", 1)] and z["model"].shape == (5, 54, 224, 224, 3)
              and np.array_equal(count(z["gt"]), want_gt) and np.array_equal(count(z["model"]), want_model))
        check(f"2 {row}: one batch of 4 per amount (episodes 0-3)", [b[1:] for b in BATCHES] == [(4, amount_base(x), 4) for x in ("a100", "a200", "a300")], BATCHES)


def t3():
    for name, kw, word in (("another checkpoint", {"ck": "0" * 64}, "checkpoint"), ("another decoder", {"dec": "0" * 64}, "decoder")):
        make_eval("PTC_multi", **kw)
        rc, msg = frames("PTC_multi", TD / "bad")
        check(f"3 {name} stops", rc != 0 and word in msg and not (TD / "bad" / "frames_PTC_multi.npz").exists(), (rc, msg))
    make_eval("PTC_multi")
    keep, F.DECODER = F.DECODER, "e0be6c8f"
    rc, msg = frames("PTC_multi", TD / "bad")
    check("3 a decoder that is not e0be6c8f stops", rc != 0 and "the decoder is not" in msg, (rc, msg))
    F.DECODER = keep
    make_eval("PTC_multi", off=11)
    rc, msg = frames("PTC_multi", TD / "bad")
    check("3 stored counts 11 px off: exit 3, check file, no frames", rc == 3 and (TD / "bad" / "check_failed_PTC_multi.json").exists()
          and not (TD / "bad" / "frames_PTC_multi.npz").exists(), (rc, msg))
    make_eval("PTC_multi")


def probe(p):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries", "stream=width,height,nb_read_frames,r_frame_rate",
                        "-of", "json", str(p)], capture_output=True, text=True)
    s = json.loads(r.stdout)["streams"][0]
    return s["width"], s["height"], int(s["nb_read_frames"]), s["r_frame_rate"]


def video(frames_dir, out):
    return subprocess.run([sys.executable, str(MA / "ma_video.py"), "--frames", str(frames_dir), "--out", str(out)], capture_output=True, text=True, timeout=900)


def t4_5():
    p = video(OUT / "frames", OUT)
    mp4 = sorted(OUT.glob("a*.mp4"))
    check("4 five mp4 and grid.mp4", p.returncode == 0 and len(mp4) == 5 and (OUT / "grid.mp4").exists(), p.stderr[-600:])
    n = (54 + 3) * 2
    check("4 sizes, half speed: 3 fps, every frame twice, the last held", probe(mp4[0]) == (1120, 224, n, "3/1") and probe(OUT / "grid.mp4") == (1120, 1120, n, "3/1"),
          (probe(mp4[0]), probe(OUT / "grid.mp4")))
    check("4 png at k = 9, 25, 50 and videos.json with five videos", len(list((OUT / "png").glob("*.png"))) == 15
          and len(json.load(open(OUT / "videos.json"))["videos"]) == 5 and (OUT / "README.md").exists())
    import ma_video as MV
    check("4 labels", [MV.gt_label("a200", t) for t in (0, 3, 4, 12, 13, 28, 29, 53)]
          == ["GT 2.0x input", "GT 2.0x input", "GT 2.0x k=1 W1", "GT 2.0x k=9 W1", "GT 2.0x k=10 W2", "GT 2.0x k=25 W2", "GT 2.0x k=26 W3", "GT 2.0x k=50 W3"]
          and [lab for _, lab in MV.PANELS] == ["DINO-WM single", "DINO-WM multi", "PT-C single", "PT-C multi"])
    p = video(OUT / "frames", OUT)
    check("5 a second run stops", p.returncode != 0 and "never overwritten" in p.stderr, p.stderr[-300:])
    bad = TD / "frames_bad"
    shutil.copytree(OUT / "frames", bad)
    (bad / "frames_PTC_single.npz").unlink()
    p = video(bad, TD / "v2")
    check("5 a missing row stops", p.returncode != 0 and not (TD / "v2" / "videos.json").exists(), p.stderr[-300:])
    shutil.copy(OUT / "frames" / "frames_PTC_multi.npz", bad / "frames_PTC_single.npz")
    p = video(bad, TD / "v3")
    check("5 a frames file that does not match its sha256 stops", p.returncode != 0 and "sha256" in p.stderr, p.stderr[-300:])


try:
    for t in (t1, t2, t3, t4_5):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
