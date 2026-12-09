"""run_ma_eval_v5.sh with a recording stand-in for python, called directly and behind results/ptc_other/py_with_stubs.sh. No data, no GPU, no result values.
usage: python tests/test_run_ma_eval_v5.py"""
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
RUNNER = HERE / "run_ma_eval_v5.sh"
WRAP = HERE.parent / "ptc_other" / "py_with_stubs.sh"
N = [0, 0]


def check(name, ok):
    N[0] += bool(ok)
    N[1] += 1
    print(("ok   " if ok else "FAIL ") + name)


def run(tmp, stage, wrapped, fail=False, fail_at=1):
    log = tmp / "calls.txt"
    log.unlink(missing_ok=True)
    fake = tmp / "fakepy"
    fake.write_text('#!/bin/bash\necho "$PYTHONDONTWRITEBYTECODE|$*" >> "$CALLS"\n[ $(wc -l < "$CALLS") -ge $FAIL_AT ] && exit $FAKE_RC\nexit 0\n')
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    env = dict(os.environ, LP_ROOT=str(tmp), MA_RUNS=str(tmp / "runs"), MA_TRAIN=str(tmp / "train"), CALLS=str(log), FAKE_RC="3" if fail else "0", FAIL_AT=str(fail_at))
    env["MA_PY"] = str(WRAP) if wrapped else str(fake)
    env["PO_STUB_REAL_PY"] = str(fake)
    rc = subprocess.run(["bash", str(RUNNER), stage], env=env, capture_output=True, text=True).returncode
    return rc, (log.read_text().splitlines() if log.exists() else [])


def main():
    tmp = Path(tempfile.mkdtemp())
    try:
        (tmp / "train" / "PTC_sand_multi_s0").mkdir(parents=True)
        (tmp / "train" / "PTC_sand_multi_s0" / "TRAIN_DONE").write_text("")
        for wrapped in (False, True):
            tag = "wrapper" if wrapped else "python"
            for stage, script, n in (("prep", "ma_eval.py", 1), ("encdec", "ma_eval.py", 1), ("rows", "ma_eval.py", 5), ("tokens", "ma_eval.py", 5),
                                     ("report", "ma_report_v3.py", 1)):
                rc, calls = run(tmp, stage, wrapped)
                args = [c.split("|", 1)[1].split() for c in calls]
                i = 1 if wrapped else 0
                good = rc == 0 and len(args) == n and all(a[i] == str(HERE / script) and (not wrapped or a[0].endswith("/run_with_stubs.py")) for a in args)
                check(f"{tag} {stage}: calls and order of arguments", good)
                check(f"{tag} {stage}: DONE marker, no bytecode", (tmp / "runs" / f"{stage}_DONE").exists() and all(c.startswith("1|") for c in calls))
        for stage, at in (("prep", 1), ("encdec", 1), ("rows", 1), ("rows", 3), ("tokens", 1), ("tokens", 5), ("report", 1)):
            shutil.rmtree(tmp / "runs", ignore_errors=True)
            rc, calls = run(tmp, stage, True, fail=True, fail_at=at)
            mark = tmp / "runs" / f"{stage}_FAILED"
            check(f"{stage} failure at call {at}: exit 3, no DONE, stops there", rc == 3 and not (tmp / "runs" / f"{stage}_DONE").exists() and len(calls) == at)
            check(f"{stage} failure at call {at}: FAILED marker with stage and rc", mark.exists() and f"stage {stage} rc 3" in mark.read_text())
        shutil.rmtree(tmp / "runs", ignore_errors=True)
        for stage in ("prep", "rows"):
            rc, _ = run(tmp, stage, True)
            check(f"{stage} success: no FAILED marker", rc == 0 and not (tmp / "runs" / f"{stage}_FAILED").exists())
        rc, _ = run(tmp, "nosuch", True)
        check("unknown stage: FAILED marker with the reason", rc == 1 and "rc 1 unknown stage" in (tmp / "runs" / "nosuch_FAILED").read_text())
    finally:
        shutil.rmtree(tmp)
    print(f"{N[0]}/{N[1]}")
    sys.exit(0 if N[0] == N[1] else 1)


if __name__ == "__main__":
    main()
