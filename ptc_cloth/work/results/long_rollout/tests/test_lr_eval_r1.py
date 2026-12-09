"""Test of the long-rollout R1 row (lr_eval_r1.py; Coder2 2026-12-08). CPU, the real prep files and R1 checkpoint, the first 2 episodes of two sizes, temporary
output. No result value is printed.
  1 SHA256SUMS_lr_eval_r1 holds the new files; the passed lr_eval set unchanged
  2 eval R1 on CPU (--sizes a420,ind --max_eps 2 --bs 2): the file has the keys and shapes of C_s0.npz for those sizes, meta row R1, seed 0, the checkpoint
    of Hardware's list, V-repro against R1_s0_e30 passed within 1e-2 (CPU against the GPU values), code_sha256 of both files
  3 the rows are the same path as C: the rollout of R1 differs from C seed 0's stored rollout (another model), and a changed checkpoint list stops
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/long_rollout/tests/test_lr_eval_r1.py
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
LR = HERE.parent
ROOT = LR.parents[1]
PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
REPO = ROOT / "thread0-clothsize"
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="lr_eval_r1_", dir=base))
FAILS, N = [], [0]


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


def run(args, env=None):
    return subprocess.run([str(PY)] + [str(x) for x in args], cwd=REPO, capture_output=True, text=True, env=env or ENV, timeout=1500)


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_lr_eval_r1", "SHA256SUMS_lr_eval"], cwd=LR, capture_output=True, text=True)
    check("1 sha256 of the new set and the passed lr_eval set", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(LR / "SHA256SUMS_lr_eval_r1") if l.strip()}
    check("1 SHA256SUMS_lr_eval_r1 files", names == {"lr_eval_r1.py", "tests/test_lr_eval_r1.py"}, names)


def t2_3():
    out = TD / "R1_s0.npz"
    p = run([LR / "lr_eval_r1.py", "--device", "cpu", "--sizes", "a420,ind", "--max_eps", 2, "--bs", 2, "--workers", 1, "--out", out])
    ok = p.returncode == 0 and out.exists()
    check("2 eval R1 written", ok, (p.returncode, p.stdout[-300:], p.stderr[-600:]))
    if not ok:
        return
    z, c = np.load(out), np.load(ROOT / "runs" / "long_rollout" / "eval" / "C_s0.npz")
    good = all(z[f"{k}/{s}"].shape[1:] == c[f"{k}/{s}"].shape[1:] and z[f"{k}/{s}"].shape[0] == 2 for k in ("px/roll", "roll_mean", "names") for s in ("a420", "ind")
               if z[f"{k}/{s}"].ndim > 1) and z["names/a420"].shape == (2,)
    good &= bool(np.isfinite(z["px/roll/a420"][:, 4:54]).all() and np.isnan(z["px/roll/a420"][:, :4]).all())
    good &= {k for k in z.files if k.startswith("video_tokens/")} == {f"video_tokens/{s}/{i}" for s in ("a420", "ind") for i in (0, 1)}
    check("2 keys and shapes as C's file", good, z.files)
    m = json.loads(str(z["meta"]))
    check("2 meta: row R1 seed 0, listed checkpoint, V-repro passed, both code sha256",
          m["row"] == "R1" and m["seed"] == 0 and m["checkpoint"].endswith("R1_s0/weights_step61170.pt") and m["checkpoint_sha256"].startswith("cb70032b")
          and m["V-repro"]["passed"] is True and {"lr_eval.py", "lr_eval_r1.py"} <= set(m["code_sha256"]), {k: m.get(k) for k in ("row", "seed", "V-repro")})
    check("3 the rollout differs from C seed 0's (another model)", not np.allclose(z["roll_mean/a420"][:, 4:54], c["roll_mean/a420"][:2, 4:54], rtol=1e-3, atol=0))
    bad = TD / "bad.sha256"
    bad.write_text(open(ROOT / "runs" / "lab" / "hardware" / "pm" / "lists" / "R1_s0_train.sha256").read().replace("cb70032b", "cb70032c"))
    p = run([LR / "lr_eval_r1.py", "--device", "cpu", "--sizes", "ind", "--max_eps", 1, "--out", TD / "x.npz"], env=dict(ENV, LR_R1_LIST=str(bad)))
    check("3 a changed list stops", p.returncode != 0 and not (TD / "x.npz").exists(), p.returncode)


try:
    for t in (t1, t2_3):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
