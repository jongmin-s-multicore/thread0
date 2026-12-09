"""Test of lr_eval_r1_v2.py and run_lr_eval_r1_v2.sh (Coder2 2026-12-09). CPU, the real prep files and R1 checkpoints, the first 2 episodes of two sizes,
temporary output. No result value is printed.
  1 SHA256SUMS_lr_eval_r1_v2 holds the new files; the passed lr_eval and lr_eval_r1 sets unchanged
  2 seed 0: v1 (lr_eval_r1.py) and v2 on CPU write bit-equal arrays and the same meta except code, record and times; --compare of the two passes with
    exact_equal; v2 against the stored GPU file R1_s0.npz on the same episodes: roll_mean within relative 1e-2
  3 seeds 1, 2: files written, meta seed k, checkpoint R1_s<k>, Hardware's list of the seed, its own V-repro passed; rollouts differ between seeds
  4 stops: a changed list, a missing list, --compare of a changed array (exit 1); with another seed's stored evaluation V-repro is false
  5 the runner with a stub python: seed 0, compare, seeds 1, 2 in that order; a failed compare stops before seed 1
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/long_rollout/tests/test_lr_eval_r1_v2.py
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
TD = Path(tempfile.mkdtemp(prefix="lr_eval_r1_v2_", dir=base))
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


SMALL = ["--device", "cpu", "--sizes", "a420,ind", "--max_eps", 2, "--bs", 2, "--workers", 1]


def meta(p):
    return json.loads(str(np.load(p)["meta"]))


def t1():
    ok = all(subprocess.run(["sha256sum", "-c", s], cwd=LR, capture_output=True).returncode == 0
             for s in ("SHA256SUMS_lr_eval_r1_v2", "SHA256SUMS_lr_eval_r1", "SHA256SUMS_lr_eval"))
    check("1 sha256 of the new set and the passed sets", ok)
    names = {l.split()[1] for l in open(LR / "SHA256SUMS_lr_eval_r1_v2") if l.strip()}
    check("1 SHA256SUMS_lr_eval_r1_v2 files",
          names == {"lr_eval_r1_v2.py", "run_lr_eval_r1_v2.sh", "tests/test_lr_eval_r1_v2.py", "README_lr_eval_r1_v2.md"}, names)


def t2():
    o1, o2 = TD / "v1_s0.npz", TD / "v2_s0.npz"
    p1 = run([LR / "lr_eval_r1.py", *SMALL, "--out", o1])
    p2 = run([LR / "lr_eval_r1_v2.py", "--seed", 0, *SMALL, "--out", o2])
    ok = p1.returncode == 0 and p2.returncode == 0 and o1.exists() and o2.exists()
    check("2 v1 and v2 written", ok, (p1.stderr[-400:], p2.stderr[-600:]))
    if not ok:
        return
    a, b = np.load(o1), np.load(o2)
    same = sorted(a.files) == sorted(b.files) and all(
        np.array_equal(a[k], b[k], equal_nan=a[k].dtype.kind == "f") and a[k].dtype == b[k].dtype for k in a.files if k != "meta")
    check("2 v2 arrays bit-equal v1's", same, (sorted(a.files), sorted(b.files)))
    ma, mb = meta(o1), meta(o2)
    skip = {"code_sha256", "seconds", "utc", "device", "checkpoint_record"}
    diff = [k for k in set(ma) | set(mb) if k not in skip and ma.get(k) != mb.get(k)]
    check("2 meta equal except code, record, times", not diff, diff)
    check("2 meta: record is Hardware's list; code sha256 of the three files",
          mb["checkpoint_record"]["path"].endswith("lists/R1_s0_train.sha256") and {"lr_eval.py", "lr_eval_r1.py", "lr_eval_r1_v2.py"} <= set(mb["code_sha256"]))
    j = TD / "cmp.json"
    p = run([LR / "lr_eval_r1_v2.py", "--compare", o2, o1, "--out_json", j])
    r = json.loads(j.read_text()) if j.exists() else {}
    check("2 --compare v2 with v1: passed and exact_equal", p.returncode == 0 and r.get("passed") is True and r.get("exact_equal") is True, (p.stdout, p.stderr[-400:]))
    ref = np.load(ROOT / "runs" / "long_rollout" / "eval" / "R1_s0.npz")
    close = True
    for s in ("a420", "ind"):
        x, y = b[f"roll_mean/{s}"], ref[f"roll_mean/{s}"][:2]
        close &= bool(np.nanmax(np.abs(x - y)) / np.nanmax(np.abs(y)) <= 1e-2) and list(b[f"names/{s}"]) == list(ref[f"names/{s}"][:2])
    check("2 CPU v2 near the stored GPU R1_s0.npz (same episodes)", close)
    bad = TD / "changed.npz"
    arr = {k: b[k] for k in b.files}
    arr["roll_mean/ind"] = arr["roll_mean/ind"] * np.float32(1.01)
    np.savez(bad, **arr)
    p = run([LR / "lr_eval_r1_v2.py", "--compare", bad, o2])
    check("4 --compare of a changed array exits 1", p.returncode == 1 and "passed False" in p.stdout, (p.returncode, p.stdout, p.stderr[-300:]))


def t3():
    got = {}
    for k in (1, 2):
        out = TD / f"R1_s{k}.npz"
        p = run([LR / "lr_eval_r1_v2.py", "--seed", k, *SMALL, "--out", out])
        ok = p.returncode == 0 and out.exists()
        check(f"3 seed {k} written", ok, (p.returncode, p.stdout[-300:], p.stderr[-600:]))
        if not ok:
            continue
        m = meta(out)
        check(f"3 seed {k} meta: run, list, V-repro",
              m["row"] == "R1" and m["seed"] == k and m["checkpoint"].endswith(f"R1_s{k}/weights_step61170.pt")
              and m["stored_eval"]["path"].endswith(f"R1_s{k}_e30.npz") and m["checkpoint_record"]["path"].endswith(f"lists/R1_s{k}_train.sha256")
              and m["V-repro"]["passed"] is True, {x: m.get(x) for x in ("row", "seed", "V-repro")})
        got[k] = np.load(out)["roll_mean/a420"][:, 4:54]
    if os.path.exists(TD / "v2_s0.npz"):
        got[0] = np.load(TD / "v2_s0.npz")["roll_mean/a420"][:, 4:54]
    pairs = [(i, j) for i in got for j in got if i < j]
    check("3 rollouts differ between seeds", len(pairs) == 3 and all(not np.allclose(got[i], got[j], rtol=1e-4, atol=0) for i, j in pairs))


def t4():
    x = ["--device", "cpu", "--sizes", "ind", "--max_eps", 1, "--workers", 1, "--out", TD / "x.npz"]
    lists = TD / "lists"
    lists.mkdir()
    src = ROOT / "runs" / "lab" / "hardware" / "pm" / "lists" / "R1_s1_train.sha256"
    (lists / src.name).write_text(src.read_text().replace("5f3f918b", "5f3f918c"))
    p = run([LR / "lr_eval_r1_v2.py", "--seed", 1, *x], env=dict(ENV, LR_R1_LISTS=str(lists)))
    check("4 a changed list stops", p.returncode != 0 and "sha256 differs" in p.stderr and not (TD / "x.npz").exists(), p.stderr[-300:])
    (lists / src.name).unlink()
    p = run([LR / "lr_eval_r1_v2.py", "--seed", 1, *x], env=dict(ENV, LR_R1_LISTS=str(lists)))
    check("4 a missing list stops", p.returncode != 0 and "missing" in p.stderr and not (TD / "x.npz").exists(), p.stderr[-300:])
    evals = TD / "evals"
    evals.mkdir()
    shutil.copy(ROOT / "runs" / "ptc_mech" / "eval" / "R1_s2_e30.npz", evals / "R1_s1_e30.npz")
    p = run([LR / "lr_eval_r1_v2.py", "--seed", 1, *x], env=dict(ENV, LR_R1_EVALS=str(evals)))
    check("4 another seed's stored evaluation: V-repro false", p.returncode == 0 and meta(TD / "x.npz")["V-repro"]["passed"] is False, p.stderr[-300:])


def t5():
    out = TD / "runs"
    (out / "eval").mkdir(parents=True)
    shutil.copy(ROOT / "runs" / "long_rollout" / "eval" / "R1_s0.npz", out / "eval" / "R1_s0.npz")
    stub, calls = TD / "stubpy", TD / "calls"
    stub.write_text('#!/bin/bash\nshift\necho "$*" >> "$CALLS"\ncase "$1" in --compare) exit ${CMP_RC:-0};; esac\nexit 0\n')
    stub.chmod(0o755)
    env = dict(os.environ, LR_RUNS=str(out), LR_PY=str(stub), LR_SKIP_ENV="1", CALLS=str(calls))
    p = subprocess.run(["bash", str(LR / "run_lr_eval_r1_v2.sh")], capture_output=True, text=True, env=env, timeout=120)
    got = [" ".join(l.split()[:2]) for l in calls.read_text().splitlines()] if calls.exists() else []
    check("5 order: seed 0, compare, seed 1, seed 2; DONE", p.returncode == 0 and got[0:1] == ["--seed 0"] and got[1].startswith("--compare")
          and got[2:] == ["--seed 1", "--seed 2"] and (out / "R1V2_DONE").exists(), (p.returncode, got, p.stdout[-300:]))
    calls.unlink()
    (out / "R1V2_DONE").unlink()
    p = subprocess.run(["bash", str(LR / "run_lr_eval_r1_v2.sh")], capture_output=True, text=True, env=dict(env, CMP_RC="1"), timeout=120)
    got = calls.read_text().splitlines() if calls.exists() else []
    check("5 a failed compare stops before seed 1", p.returncode == 3 and not any(l.startswith(("--seed 1", "--seed 2")) for l in got)
          and (out / "R1V2_FAILED").exists() and not (out / "R1V2_DONE").exists(), (p.returncode, got, p.stdout[-300:]))


try:
    for t in (t1, t2, t3, t4, t5):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
