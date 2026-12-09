"""Test of the water_sim measurement decoder (water_decoder.py, run_water_decoder.sh; Coder2 2026-12-09). CPU, dino_wm env: made-up water decoder splits
(7 amounts x 1 episode of 65 frames 64 x 64, with n_pour), the real DINOv2 encoder on CPU, 6 training steps of batch 2. No result value is printed.
  1 SHA256SUMS_water_decoder holds the new files; the sand_decoder, sand_prep and lc6_patch sets unchanged; bash -n
  2 water_mask of ma_eval_v2 = water_env.water_mask of gen_v5 on random images (the pixel rule the decoder's output is counted with)
  3 the runner: cache (the sand layout, 91 rows, only <a>_dec) then 6 steps -> decoder.pt, DECODER_DONE; train.json says water, has utc and both code sha256;
    lc6p_decoder.load_decoder and lc6p_vread.draw read decoder.pt (the way ma_eval_v2 uses it); the frames of the cache are the dataset's frames
  4 a second run of the runner changes nothing; the defaults are ma_eval_v2's water paths
  5 stops: splits without n_pour (sand_sim has the same split names), a wrong episode count, a cache made from other raw splits, a cache episode that is not
    from a _dec split, MA_ENV=sand, --store
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/multi_amount/tests/test_water_decoder.py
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
MA = HERE.parent
ROOT = MA.parents[1]
PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
REPO = ROOT / "thread0-clothsize"
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="water_dec_", dir=base))
FAILS, N = [], [0]
SPLITS = [f"a{x:03d}_dec" for x in (50, 75, 100, 125, 150, 200, 300)]


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-700:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def sourced_env():
    p = subprocess.run(["bash", "-c", "source repro/env.sh >/dev/null 2>&1; env -0"], cwd=REPO, capture_output=True)
    env = dict(kv.split("=", 1) for kv in p.stdout.decode().split("\0") if "=" in kv)
    env.update(CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), OMP_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1")
    return env


ENV = sourced_env()
RAW, STORE, TRAIN = TD / "water_sim", TD / "water_store", TD / "train"
WENV = dict(ENV, MA_RAW=str(RAW), MA_STORE=str(STORE), MA_TRAIN=str(TRAIN))
RENV = dict(WENV, WD_NO_ENV="1", WD_PY=str(PY), WD_CACHE_ARGS="--device cpu --workers 0 --n_dec 1",
            WD_ARGS="--device cpu --steps 6 --batch 2 --workers 0")


def run(args, code=None, env=None, timeout=1200):
    cmd = [str(PY)] + (["-c", code] if code else []) + [str(x) for x in args]
    return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, env=env or WENV, timeout=timeout)


def runner(env=None, args=()):
    return subprocess.run(["bash", str(MA / "run_water_decoder.sh"), *args], cwd=REPO, capture_output=True, text=True, env=env or RENV, timeout=1500)


def res(p):
    line = [l for l in p.stdout.split("\n") if l.startswith("RESULT ")]
    return json.loads(line[-1][7:]) if line else {"rc": p.returncode, "stderr": p.stderr[-600:]}


MAKE = r'''
import subprocess, sys
from pathlib import Path
import numpy as np
import torch
raw, water, seed = Path(sys.argv[1]), sys.argv[2] == "1", int(sys.argv[3])
rng = np.random.default_rng(seed)
for split in sys.argv[4].split(","):
    d = raw / split
    d.mkdir(parents=True)
    base = rng.integers(0, 255, (1, 64, 64, 3), dtype=np.uint8)
    fr = np.stack([np.roll(base[0], t, 1) for t in range(65)])
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "64x64", "-r", "16", "-i", "-", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", str(d / "episode_00000.mp4")], input=fr.tobytes(), check=True)
    r = {"video_path": "episode_00000.mp4", "actions": torch.from_numpy(rng.normal(size=(64, 3)).astype(np.float32) * 0.05), "length": 65,
         "amount": int(split.split("_")[0][1:]) / 100, "n_particles": 100, "seed": 1}
    if water:
        r["n_pour"] = 100
    torch.save([r], d / "metadata.pt")
'''


def make_raw(root, water=True, seed=0):
    p = run([root, "1" if water else "0", seed, ",".join(SPLITS)], MAKE)
    assert p.returncode == 0, p.stderr[-600:]


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_water_decoder", "SHA256SUMS_sand_decoder"], cwd=MA, capture_output=True, text=True)
    check("1 sha256 of the new set and the sand decoder set", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(MA / "SHA256SUMS_water_decoder") if l.strip()}
    check("1 SHA256SUMS_water_decoder files",
          names == {"water_decoder.py", "run_water_decoder.sh", "tests/test_water_decoder.py", "README_water_decoder.md"}, names)
    a = subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS_sand_prep"], cwd=ROOT / "results" / "sand_sim", capture_output=True)
    b = subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS_stage0", "SHA256SUMS_stage3_v3"], cwd=ROOT / "results" / "lc6_patch", capture_output=True)
    check("1 sand_prep and lc6_patch sets unchanged", a.returncode == 0 and b.returncode == 0)
    check("1 bash -n", subprocess.run(["bash", "-n", str(MA / "run_water_decoder.sh")]).returncode == 0)


MASK = r'''
import ast, json, sys
import numpy as np
def fn(path):
    for n in ast.parse(open(path).read()).body:
        if isinstance(n, ast.FunctionDef) and n.name == "water_mask":
            ns = {"np": np}
            exec(compile(ast.Module([n], []), path, "exec"), ns)
            return ns["water_mask"]
a, b = fn(sys.argv[1]), fn(sys.argv[2])
img = np.random.default_rng(0).integers(0, 256, (400, 400, 3), dtype=np.uint8)
print("RESULT " + json.dumps({"ok": bool(np.array_equal(a(img), b(img)) and 0 < a(img).sum() < img[..., 0].size)}))
'''


def t2():
    r = res(run([MA / "ma_eval_v2.py", ROOT / "results" / "water_sim" / "gen_v5" / "water_env.py"], MASK))
    check("2 ma_eval_v2.water_mask = gen_v5 water_env.water_mask", r.get("ok") is True, r)


READ = r'''
import json, sys
from pathlib import Path
import numpy as np
ma, root, store, out, raw = (Path(x) for x in sys.argv[1:6])
sys.path.insert(0, str(root / "results" / "lc6_patch"))
sys.path.insert(0, str(root / "results" / "sand_sim"))
import lc6p_common as P
TC = P.dino_env()
import lc6p_decoder as D
import lc6p_vread as VR
import sand_prep as SP
from cloth_size_eval import to_u8
S, cfg = TC.load_cfg()
tok, fr = np.load(store / "dec" / "dec_tokens.npy"), np.load(store / "dec" / "dec_frames.npy")
d = SP.dataset(cfg, raw, "a300_dec")
vis = d.get_frames(0, SP.FRAMES_DEC)[0]["visual"]
u = VR.draw(D.load_decoder(str(out / "decoder.pt"), "cpu"), np.asarray(tok[:2], np.float16), "cpu")
print("RESULT " + json.dumps({"shape": [list(tok.shape), list(fr.shape)], "frames": bool(np.array_equal(fr[-13:], to_u8(vis))),
                              "draw": bool(u.shape == (2, 224, 224, 3) and u.dtype == np.uint8)}))
'''


def t3_4():
    make_raw(RAW)
    p = runner()
    out = TRAIN / "water_decoder"
    ok = p.returncode == 0 and all((out / f).exists() for f in ("decoder.pt", "train.json", "train_frames.json", "DECODER_DONE")) and not (out / "STOP").exists()
    check("3 runner: cache and 6 steps -> decoder.pt, train.json, DECODER_DONE", ok, (p.returncode, p.stdout[-300:], p.stderr[-700:]))
    if not ok:
        return
    idx = json.load(open(STORE / "dec" / "index.json"))
    check("3 cache: DEC_DONE, 7 episodes, only <a>_dec, 91 rows, metadata sha of the seven",
          (STORE / "dec" / "DEC_DONE").exists() and [e["split"] for e in idx["episodes"]] == SPLITS and sorted(idx["metadata_sha256"]) == sorted(SPLITS))
    t = json.load(open(out / "train.json"))
    check("3 train.json: water, utc, code sha256 of the three files, cache checked against the raw splits",
          t["env"] == "water" and t["what"].startswith("water_sim") and len(t["utc"]) == 20 and t["cache_check"] == "checked against the raw splits"
          and set(t["code_sha256"]) == {"sand_decoder.py", "lc6p_decoder.py", "water_decoder.py"} and t["steps"] == 6, sorted(t))
    r = res(run([MA, ROOT, STORE, out, RAW], READ))
    check("3 load_decoder and draw read it; the cached frames are the dataset's",
          r.get("shape") == [[91, 196, 384], [91, 224, 224, 3]] and r.get("frames") is True and r.get("draw") is True, r)
    before = {f: (out / f).stat().st_mtime_ns for f in ("decoder.pt", "train.json", "DECODER_DONE")}
    before["dec"] = (STORE / "dec" / "dec_tokens.npy").stat().st_mtime_ns
    p = runner()
    after = {f: (out / f).stat().st_mtime_ns for f in ("decoder.pt", "train.json", "DECODER_DONE")}
    after["dec"] = (STORE / "dec" / "dec_tokens.npy").stat().st_mtime_ns
    check("4 a second run changes nothing", p.returncode == 0 and before == after, p.stdout[-300:])
    clean = {k: v for k, v in ENV.items() if not k.startswith(("MA_", "SAND_", "LP_ROOT"))}
    code = ("import json, sys; sys.path.insert(0, sys.argv[1]); import water_decoder as W, os; os.environ['MA_ENV']='water'; import ma_eval_v2 as M; "
            "print('RESULT ' + json.dumps({'ok': [str(W.RAW), str(W.STORE), str(W.OUT / 'decoder.pt')] == [str(M.RAW_DIR), str(M.STORE), str(M.DEC)]}))")
    r = res(run([MA], code, env=dict(clean, SAND_RAW="/nowhere", SAND_STORE="/nowhere")))
    check("4 defaults are ma_eval_v2's water paths; SAND_* are not read", r.get("ok") is True, r)


def t5():
    cache = lambda env, *x: run([MA / "water_decoder.py", "cache", "--device", "cpu", "--workers", 0, *x], env=env)  # noqa: E731
    train = lambda env: run([MA / "water_decoder.py", "train", "--device", "cpu", "--steps", 2, "--batch", 2, "--workers", 0], env=env)  # noqa: E731
    sandlike = TD / "sandlike"
    make_raw(sandlike, water=False)
    p = cache(dict(WENV, MA_RAW=str(sandlike), MA_STORE=str(TD / "s1")), "--n_dec", 1)
    check("5 splits without n_pour stop", p.returncode != 0 and "no n_pour" in p.stderr and not (TD / "s1").exists(), p.stderr[-300:])
    p = cache(dict(WENV, MA_STORE=str(TD / "s2")))
    check("5 a wrong episode count stops", p.returncode != 0 and "150 expected" in p.stderr and not (TD / "s2").exists(), p.stderr[-300:])
    other = TD / "other"
    make_raw(other, seed=5)
    p = train(dict(WENV, MA_RAW=str(other), MA_TRAIN=str(TD / "t3")))
    check("5 a cache made from other raw splits stops", p.returncode != 0 and "made from another" in p.stderr and not (TD / "t3").exists(), p.stderr[-300:])
    bad = TD / "bad_store"
    shutil.copytree(STORE, bad)
    idx = json.load(open(bad / "dec" / "index.json"))
    idx["episodes"][0]["split"] = "a050_train"
    (bad / "dec" / "index.json").write_text(json.dumps(idx))
    p = train(dict(WENV, MA_STORE=str(bad), MA_TRAIN=str(TD / "t4")))
    check("5 an episode outside the decoder splits stops", p.returncode != 0 and "not a decoder-split episode" in p.stderr and not (TD / "t4").exists(), p.stderr[-300:])
    p = runner(env=dict(RENV, MA_ENV="sand", MA_TRAIN=str(TD / "t5")))
    check("5 MA_ENV=sand stops the runner", p.returncode == 2 and not (TD / "t5").exists(), p.returncode)
    p = run([MA / "water_decoder.py", "train", "--store", TD / "x"])
    check("5 --store is refused", p.returncode != 0 and "set MA_STORE" in p.stderr, p.stderr[-300:])


try:
    for t in (t1, t2, t3_4, t5):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
