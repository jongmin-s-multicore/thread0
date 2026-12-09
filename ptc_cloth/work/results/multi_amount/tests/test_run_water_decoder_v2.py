"""Test of run_water_decoder_v2.sh (Coder2 2026-12-09). CPU, dino_wm env: made-up water decoder splits (7 x 1 episode of 65 frames 64 x 64), the cache made by
Coder0's water_prep.py dec (the real step), then the runner with 6 training steps of batch 2. No result value is printed.
  1 SHA256SUMS_water_decoder_v2 holds the new files; the first water set and the sand sets unchanged; bash -n
  2 without DEC_DONE the runner stops and makes no cache
  3 on water_prep's cache: decoder.pt, train.json (checked against the raw splits), DECODER_DONE; the cache files are not touched
  4 stops: another episode count than WD_N_DEC; WATER_STORE other than MA_STORE
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/multi_amount/tests/test_run_water_decoder_v2.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MA = HERE.parent
ROOT = MA.parents[1]
PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
REPO = ROOT / "thread0-clothsize"
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="water_dec2_", dir=base))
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
    env.pop("WATER_STORE", None)
    return env


ENV = sourced_env()
RAW, STORE, TRAIN = TD / "water_sim", TD / "water_store", TD / "train"
RENV = dict(ENV, MA_RAW=str(RAW), MA_STORE=str(STORE), MA_TRAIN=str(TRAIN), WD_NO_ENV="1", WD_PY=str(PY), WD_N_DEC="1",
            WD_ARGS="--device cpu --steps 6 --batch 2 --workers 0")


def runner(env):
    return subprocess.run(["bash", str(MA / "run_water_decoder_v2.sh")], cwd=REPO, capture_output=True, text=True, env=env, timeout=1500)


def make_raw():
    sys.dont_write_bytecode = True
    src = (HERE / "test_water_decoder.py").read_text()
    code = src.split("MAKE = r'''", 1)[1].split("'''", 1)[0]          # the same made-up splits as the first test
    p = subprocess.run([str(PY), "-c", code, str(RAW), "1", "0", ",".join(SPLITS)], cwd=REPO, capture_output=True, text=True, env=ENV, timeout=600)
    assert p.returncode == 0, p.stderr[-600:]


def stamp():
    return {f.name: (f.stat().st_mtime_ns, f.stat().st_size) for f in sorted((STORE / "dec").iterdir())}


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_water_decoder_v2", "SHA256SUMS_water_decoder", "SHA256SUMS_sand_decoder"], cwd=MA, capture_output=True, text=True)
    check("1 sha256 of the new set, the first water set and the sand decoder set", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(MA / "SHA256SUMS_water_decoder_v2") if l.strip()}
    check("1 SHA256SUMS_water_decoder_v2 files",
          names == {"run_water_decoder_v2.sh", "tests/test_run_water_decoder_v2.py", "README_water_decoder_v2.md"}, names)
    check("1 bash -n", subprocess.run(["bash", "-n", str(MA / "run_water_decoder_v2.sh")]).returncode == 0)


def t2_4():
    make_raw()
    out = TRAIN / "water_decoder"
    p = runner(RENV)
    check("2 no DEC_DONE: stop, no cache made", p.returncode == 3 and "no " in (out / "STOP").read_text() and not (STORE / "dec").exists(), (p.returncode, p.stdout[-300:]))
    (out / "STOP").unlink()
    env = dict(ENV, WATER_RAW=str(RAW), WATER_STORE=str(STORE))
    p = subprocess.run([str(PY), str(ROOT / "results" / "water_sim" / "water_prep.py"), "dec", "--device", "cpu", "--workers", "0"], cwd=REPO, capture_output=True,
                       text=True, env=env, timeout=1200)
    check("3 water_prep.py dec made the cache", p.returncode == 0 and (STORE / "dec" / "DEC_DONE").exists(), p.stderr[-700:])
    before = stamp()
    p = runner(RENV)
    ok = p.returncode == 0 and all((out / f).exists() for f in ("decoder.pt", "train.json", "DECODER_DONE")) and not (out / "STOP").exists()
    check("3 runner on it: decoder.pt, train.json, DECODER_DONE", ok, (p.returncode, p.stdout[-300:], p.stderr[-700:]))
    if ok:
        t = json.load(open(out / "train.json"))
        check("3 train.json: water, checked against the raw splits", t["env"] == "water" and t["cache_check"] == "checked against the raw splits", t.get("cache_check"))
    check("3 the cache files are not touched", stamp() == before)
    p = runner(dict(RENV, WD_N_DEC="150", MA_TRAIN=str(TD / "t150")))
    check("4 another episode count stops", p.returncode == 3 and not (TD / "t150" / "water_decoder" / "decoder.pt").exists(), (p.returncode, p.stdout[-300:]))
    p = runner(dict(RENV, WATER_STORE=str(TD / "elsewhere"), MA_TRAIN=str(TD / "tw")))
    check("4 WATER_STORE other than MA_STORE stops", p.returncode == 2 and not (TD / "tw").exists(), (p.returncode, p.stdout[-300:]))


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
