"""run_ma_motion.sh with a recording stand-in for python. No data, no GPU, no result values. Coder1 2026-12-09."""
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
N = [0, 0]


def check(name, ok):
    N[0] += bool(ok)
    N[1] += 1
    print(("ok   " if ok else "FAIL ") + name)


def main():
    tmp = Path(tempfile.mkdtemp())
    try:
        fake = tmp / "fakepy"
        fake.write_text('#!/bin/bash\necho "$MA_RUNS|$MA_ENV|$*" >> "$CALLS"\nexit ${FAKE_RC:-0}\n')
        fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
        runs, train = tmp / "runs", tmp / "train"
        for cell in ("single", "multi"):
            (train / f"PTC_sand_{cell}_s0").mkdir(parents=True)
            (train / f"PTC_sand_{cell}_s0" / "TRAIN_DONE").write_text("")
        (runs / "eval").mkdir(parents=True)
        (runs / "eval" / "PTC_multi_e30.npz").write_text("verdict file")
        env = dict(os.environ, LP_ROOT=str(tmp), MA_RUNS=str(runs), MA_TRAIN=str(train), MA_PY=str(fake), CALLS=str(tmp / "calls"), MA_ENV="water")

        def run(**extra):
            (tmp / "calls").unlink(missing_ok=True)
            rc = subprocess.run(["bash", str(HERE / "run_ma_motion.sh")], env=dict(env, **extra), capture_output=True, text=True).returncode
            return rc, ((tmp / "calls").read_text().splitlines() if (tmp / "calls").exists() else [])

        rc, calls = run()
        check("without the seed-0 prep it stops before python", rc == 1 and not calls and "no " in (runs / "motion_FAILED").read_text())
        (runs / "prep").mkdir()
        (runs / "decoder").mkdir()
        rc, calls = run()
        got = {(c.split()[c.split().index("--row") + 1], c.split()[c.split().index("--ckpt") + 1]) for c in calls}
        check("ten calls of ma_eval_v3: PT-C multi and single, e26-e30, into motion/, env sand", rc == 0 and got == {(f"PTC_{c}", f"e{k}") for c in ("multi", "single") for k in range(26, 31)}
              and all(c.startswith(f"{runs}/motion|sand|") and "ma_eval_v3.py eval" in c and "--seed 0" in c for c in calls) and (runs / "motion_DONE").exists())
        check("prep and decoder linked, the verdict file untouched", all((runs / "motion" / d).is_symlink() and os.readlink(runs / "motion" / d) == f"../{d}" for d in ("prep", "decoder"))
              and (runs / "eval" / "PTC_multi_e30.npz").read_text() == "verdict file")
        (runs / "motion" / "eval" / "PTC_multi_e30.npz").write_text("")
        rc, calls = run()
        check("an existing second-run file is skipped", rc == 0 and len(calls) == 9)
        rc, calls = run(FAKE_RC="3")
        check("a failing call: exit 3, motion_FAILED, stops there", rc == 3 and len(calls) == 1 and "motion rc 3" in (runs / "motion_FAILED").read_text())
    finally:
        shutil.rmtree(tmp)
    print(f"{N[0]}/{N[1]}")
    sys.exit(0 if N[0] == N[1] else 1)


if __name__ == "__main__":
    main()
