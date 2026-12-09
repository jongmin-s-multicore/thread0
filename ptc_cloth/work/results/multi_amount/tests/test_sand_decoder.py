"""Test of the sand_sim measurement decoder (sand_decoder.py, run_sand_decoder.sh; design 20261209_multi_amount 19.2; Coder2 2026-12-08). CPU, a made-up
cache in Coder0's layout (7 amounts x 2 episodes x 13 frames of random tokens and frames), 12 steps of batch 2. No result value is printed.
  1 SHA256SUMS_sand_decoder holds the new files; lc6_patch sets unchanged; bash -n
  2 the batch plan: amounts drawn uniformly (counts of 20,000 draws within 5 % of 1/7 each), every row of the chosen amount
  3 a run of 12 steps writes decoder.pt, train.json, train_frames.json, DECODER_DONE; lc6p_decoder.load_decoder and lc6p_vread.draw read it (uint8 224 frames)
  4 a run stopped at step 6 and resumed gives the same weights as the unbroken run, bit for bit
  5 a missing amount, a missing DEC_DONE and a second run on a finished folder stop
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/multi_amount/tests/test_sand_decoder.py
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
TD = Path(tempfile.mkdtemp(prefix="sand_dec_", dir=base))
FAILS, N = [], [0]
AMOUNTS = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0)


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-600:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def sourced_env():
    p = subprocess.run(["bash", "-c", "source repro/env.sh >/dev/null 2>&1; env -0"], cwd=REPO, capture_output=True)
    env = dict(kv.split("=", 1) for kv in p.stdout.decode().split("\0") if "=" in kv)
    env.update(CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), OMP_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1")
    return env


ENV = sourced_env()


def run(args, code=None, timeout=900):
    cmd = [str(PY)] + (["-c", code] if code else []) + [str(x) for x in args]
    return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, env=ENV, timeout=timeout)


def res(p):
    line = [l for l in p.stdout.split("\n") if l.startswith("RESULT ")]
    return json.loads(line[-1][7:]) if line else {"rc": p.returncode, "stderr": p.stderr[-600:]}


def make_cache(store, drop=None, done=True):
    d = store / "dec"
    d.mkdir(parents=True)
    rng = np.random.default_rng(1)
    eps, off = [], 0
    for a in AMOUNTS:
        if a == drop:
            continue
        for i in range(2):
            eps.append({"split": f"a{int(a * 100):03d}_dec", "name": f"episode_{i:05d}.mp4", "amount": a, "offset": off, "n_frames": 13})
            off += 13
    np.save(d / "dec_tokens.npy", rng.standard_normal((off, 196, 384)).astype(np.float16))
    np.save(d / "dec_frames.npy", rng.integers(0, 256, (off, 224, 224, 3), dtype=np.uint8))
    (d / "index.json").write_text(json.dumps({"frames_raw": list(range(0, 65, 5)), "episodes": eps}))
    if done:
        (d / "DEC_DONE").write_text("x\n")


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_sand_decoder"], cwd=MA, capture_output=True, text=True)
    check("1 sha256 of the new set", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(MA / "SHA256SUMS_sand_decoder") if l.strip()}
    check("1 SHA256SUMS_sand_decoder files", names == {"sand_decoder.py", "run_sand_decoder.sh", "tests/test_sand_decoder.py", "README_sand_decoder.md"}, names)
    p = subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS_stage0", "SHA256SUMS_stage3_v3"], cwd=ROOT / "results" / "lc6_patch", capture_output=True, text=True)
    check("1 lc6_patch sets unchanged", p.returncode == 0, p.stdout[-300:])
    check("1 bash -n", subprocess.run(["bash", "-n", str(MA / "run_sand_decoder.sh")]).returncode == 0)


PLAN = r'''
import json, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import sand_decoder as S
f = S.Frames(sys.argv[2], S.AMOUNTS)
amount_of = {r: a for a, rows in f.by_size.items() for r in rows}
draws = [r for b in S.LD.Batches(f, 100, 200, [0, 0]).plan() for r in b]
c = np.array([sum(amount_of[r] == a for r in draws) for a in S.AMOUNTS]) / len(draws)
print("RESULT " + json.dumps({"uniform": bool(np.all(np.abs(c - 1 / 7) < 0.05 / 7)), "all_rows": len(set(draws)) == f.n_rows}))
'''

DRAW = r'''
import json, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import sand_decoder as S
S.P.dino_env()
import lc6p_vread as VR
dec = S.LD.load_decoder(sys.argv[2], "cpu")
u = VR.draw(dec, np.zeros((2, 196, 384), np.float16), "cpu")
print("RESULT " + json.dumps({"ok": bool(u.shape == (2, 224, 224, 3) and u.dtype == np.uint8)}))
'''

SAME = r'''
import json, sys
import torch
a = torch.load(sys.argv[1], map_location="cpu", weights_only=False)["state"]
b = torch.load(sys.argv[2], map_location="cpu", weights_only=False)["state"]
print("RESULT " + json.dumps({"ok": set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)}))
'''


def train(store, out, extra=()):
    return run([MA / "sand_decoder.py", "--store", store, "--out", out, "--device", "cpu", "--steps", 12, "--batch", 2, "--workers", 0] + list(extra))


def t2_5():
    store = TD / "store"
    make_cache(store)
    r = res(run([MA, store], PLAN))
    check("2 batch plan: amounts uniform, all rows reachable", r.get("uniform") is True and r.get("all_rows") is True, r)
    p = train(store, TD / "full")
    ok = p.returncode == 0 and all((TD / "full" / f).exists() for f in ("decoder.pt", "train.json", "train_frames.json", "DECODER_DONE"))
    check("3 12 steps: decoder.pt, train.json, train_frames.json, DECODER_DONE", ok, p.stderr[-600:])
    r = res(run([MA, TD / "full" / "decoder.pt"], DRAW))
    check("3 load_decoder and draw read it", r.get("ok") is True, r)
    p = train(store, TD / "parts", ["--stop_at", 6])
    stopped = p.returncode == 0 and (TD / "parts" / "last.pt").exists() and not (TD / "parts" / "decoder.pt").exists()
    p = train(store, TD / "parts", ["--resume"])
    r = res(run([TD / "full" / "decoder.pt", TD / "parts" / "decoder.pt"], SAME))
    check("4 stopped at 6 and resumed = the unbroken run, bit for bit", stopped and p.returncode == 0 and r.get("ok") is True, (stopped, p.stderr[-400:], r))
    make_cache(TD / "short", drop=3.0)
    p = train(TD / "short", TD / "s")
    check("5 a missing amount stops", p.returncode != 0 and not (TD / "s" / "decoder.pt").exists(), p.returncode)
    make_cache(TD / "undone", done=False)
    p = train(TD / "undone", TD / "u")
    check("5 no DEC_DONE stops", p.returncode != 0, p.returncode)
    p = train(store, TD / "full")
    check("5 a second run on a finished folder stops", p.returncode != 0, p.returncode)


try:
    for t in (t1, t2_5):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
